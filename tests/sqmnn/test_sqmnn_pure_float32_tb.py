"""The ``pure_float32`` option of the tight-binding models: GFN-xTB and DFTB in float32 at every step.

Each model runs under the float64 guard on its reference and CPU fast paths (molecules, cells with stress and
k-points), in its training double backward, its Hessian and its TorchScript export, and is compared with the float64
model. The float32 forms of the DFTB gamma functions and of the table interpolation are checked on their own.
"""
import os

import numpy as np
import pytest
import torch

from float64_guard import assert_no_float64, float64_ops
from test_sqmnn_dftb import _PLUS_U, DIAMOND, GRID, H2S, LMAX, ONSITE, SPIN_W, THIOFORMALDEHYDE, _model, _skf_text
from test_sqmnn_pure_float32 import (  # noqa: F401
    CONSTANTS,
    EPS,
    FORMAMIDE,
    WATER,
    _batch,
    _check_float32,
    _default_dtype,
    _graph,
    numpy_float64,
)
from xnn.common.data.elements import CHEMICAL_SYMBOLS
from xnn.common.models import ForceStressOutput, hessian
from xnn.common.models.base import set_pure_float32
from xnn.sqmnn.common.constants import BOHR, HARTREE
from xnn.sqmnn.models import DFTB1, DFTB2, DFTB3, GFN0, GFN1, GFN2
from xnn.sqmnn.models import dftb as D
from xnn.sqmnn.models import tightbinding as TB
from xnn.sqmnn.models.tightbinding_export import TightBindingExport

XTB_METHODS = (GFN0, GFN1, GFN2)
TIGHT = 1e-6
D3_ZERO = {"model": "d3", "damping": "zero", "rs6": 1.25, "alp": 29.61, "s8": 0.49, "hh_repulsion": True}
D3_BJ = {"model": "d3", "damping": "bj", "s8": 0.5, "a1": 0.5, "a2": 4.0}
D4 = {"model": "d4", "s8": 0.66, "s9": 1.0, "a1": 0.55, "a2": 4.35}
# the synthetic set gives thioformaldehyde nearly degenerate frontier levels: the density terms run with smearing
MOLECULE_OPTIONS = [
    (DFTB1, {}), (DFTB2, {}), (DFTB3, {}), (DFTB2, {"shell_resolved": True}),
    (DFTB2, {"h5": True, "dispersion": D3_ZERO}), (DFTB3, {"damping_exponent": None, "dispersion": D4}),
    (DFTB2, {"range_separation": 0.3}),
    (DFTB2, {"onsite_correction": ONSITE, "electronic_temperature": 1000.0}),
    (DFTB2, {"spin_constants": SPIN_W, "orbital_potential": dict(_PLUS_U, functional="fll")})]
# a crystal, and for the long-range exchange a molecule in a cell
CELL_OPTIONS = [(DFTB2, {}, False), (DFTB3, {}, False), (DFTB2, {"kpoints": (2, 1, 1)}, False),
                (DFTB2, {"dispersion": D3_ZERO}, False), (DFTB2, {"range_separation": 0.3}, True)]
# a float32 table row of half a hartree is rounded by EPS / 2 of it, and its slope divides that by the grid step
FORCE_ROUND_OFF = 0.5 * EPS * HARTREE / (GRID * BOHR)


@pytest.fixture(scope="module")
def skset(tmp_path_factory):
    """The synthetic Slater-Koster set of the DFTB tests."""
    folder = tmp_path_factory.mktemp("skf")
    for a in LMAX:
        for b in LMAX:
            (folder / f"{a}-{b}.skf").write_text(_skf_text(a, b))
    return folder


def _structure(symbols, pos, dtype=torch.float32, cell=None, charge=0.0, mult=None):
    return _batch(_graph(pos, [CHEMICAL_SYMBOLS.index(s) for s in symbols], dtype, charge, mult, cell))


def _crystal(dtype=torch.float32, molecular=False):
    if molecular:
        symbols, pos = THIOFORMALDEHYDE
        return _structure(symbols, pos + 2.5, dtype, np.array([[7.0, 0.0, 0.0], [0.5, 7.5, 0.0], [0.0, 0.3, 8.0]]))
    rng = np.random.default_rng(7)
    cell = np.eye(3) * 5.6 + 0.1 * rng.normal(size=(3, 3))
    pos = DIAMOND @ cell + 0.1 * rng.normal(size=(8, 3))
    return _structure(["C", "S", "C", "S", "H", "H", "H", "H"], pos, dtype, cell)


def _pure(model, stress=False):
    return ForceStressOutput(set_pure_float32(model.float()), compute_stress=stress).eval()


@pytest.mark.parametrize("use_fast", [False, True])
@pytest.mark.parametrize("cls", XTB_METHODS)
def test_xtb_runs_in_float32(cls, use_fast):
    """A pure float32 GFN-xTB model makes no float64 tensor or host array once its constant tables exist, and
    agrees with the float64 model to a few units of round-off of the total energy (both converged alike)."""
    pos, z = FORMAMIDE
    ref = ForceStressOutput(cls(use_fast=use_fast, accuracy=TIGHT), compute_stress=False)(_graph(pos, z, torch.float64))
    wrapped = _pure(cls(use_fast=use_fast, accuracy=TIGHT))
    # the first call makes the tables of the basis (float64 before their cast)
    wrapped(_graph(pos + 0.01, z))
    out, found = numpy_float64(assert_no_float64, wrapped, _graph(pos, z))
    assert not found
    _check_float32(out)
    assert bool(out["scf_converged"].all())
    assert wrapped.model.computes_in_float64 is False and wrapped._model_dtype() == torch.float32
    tol = 4.0 * EPS * abs(float(ref["energy"]))
    assert abs(float(out["energy"]) - float(ref["energy"])) < tol
    # the forces sum many terms of either sign, so their round-off depends more on the summation order of the CPU
    assert float((out["forces"].double() - ref["forces"]).abs().max()) < 2.0 * tol
    assert float((out["charges"].double() - ref["charges"]).abs().max()) < 2e-5


@pytest.mark.parametrize("cls", XTB_METHODS)
def test_xtb_float32_training_double_backward(cls):
    """The loss on energies and forces of a trainable pure float32 model backpropagates in float32 (the density
    response included), to the float64 parameter gradients within the float32 round-off of the response."""
    def gradients(model, dtype, guard):
        wrapped = ForceStressOutput(model, compute_stress=False).train()
        graphs = lambda: _batch(_graph(*WATER, dtype), _graph(*FORMAMIDE, dtype))  # noqa: E731

        def step(g):
            out = wrapped(g)
            loss = out["forces"].pow(2).sum() + out["energy"].sum()
            return torch.autograd.grad(loss, list(model.parameters()), allow_unused=True)
        step(graphs())
        return assert_no_float64(step, graphs()) if guard else step(graphs())

    ref = gradients(cls(accuracy=TIGHT, trainable=True), torch.float64, False)
    got = gradients(set_pure_float32(cls(accuracy=TIGHT, trainable=True).float()), torch.float32, True)
    for a, b in zip(ref, got):
        if a is not None:
            assert b.dtype == torch.float32
            torch.testing.assert_close(b.double(), a, rtol=2e-3, atol=2e-3 * float(a.abs().max()) + 1e-5)


@pytest.mark.parametrize("cls", XTB_METHODS)
def test_xtb_float32_export(cls, tmp_path):
    """The TorchScript export of a pure float32 GFN-xTB model computes in float32 and agrees with the eager model."""
    from xnn.common.deploy import export_torchscript_potential
    pos, z = FORMAMIDE
    eager = _pure(cls(accuracy=TIGHT))(_graph(pos, z))
    path = export_torchscript_potential(set_pure_float32(cls(accuracy=TIGHT).float()).eval(), cutoff=10.0,
                                        path=str(tmp_path / "pure.pt"))
    scripted = torch.jit.load(path)
    x, zz = torch.tensor(pos, dtype=torch.float32), torch.tensor(z)
    with torch.jit.optimized_execution(False):
        out = assert_no_float64(scripted, x, zz)
        default = export_torchscript_potential(cls().float().eval(), cutoff=10.0, path=str(tmp_path / "default.pt"))
        assert float64_ops(torch.jit.load(default), x, zz)[1]
    assert out["energy"].dtype == out["forces"].dtype == torch.float32
    tol = 4.0 * EPS * abs(float(eager["energy"]))
    assert abs(float(out["energy"]) - float(eager["energy"])) < tol
    # the forces sum many terms of either sign, so their round-off depends more on the summation order of the CPU
    assert float((out["forces"] - eager["forces"]).abs().max()) < 2.0 * tol


def test_tight_binding_float32_hessians(skset):
    """The Hessians of pure float32 models are float32 and agree with float64 to the round-off of their second
    derivatives (for DFTB, of the slopes of its float32 table rows over the grid step)."""
    for make, graph, tol in ((lambda: GFN2(accuracy=TIGHT), lambda dtype: _graph(*WATER, dtype), 1e-3),
                             (lambda: _model(DFTB3, skset), lambda dtype: _structure(*THIOFORMALDEHYDE, dtype), 2e-2)):
        (ref,) = hessian(make(), graph(torch.float64))
        model = set_pure_float32(make().float())
        hessian(model, graph(torch.float32))
        (H,) = assert_no_float64(hessian, model, graph(torch.float32))
        assert H.dtype == torch.float32
        assert float((H.double() - ref).abs().max()) < tol * float(ref.abs().max())


def test_xtb_option_and_float32_cast():
    """Switched off, the option gives the float64 numbers again; a model cast to float32 computes in float64 by
    default (GFN0 with its charge model and dispersion tables included)."""
    pos, z = WATER
    model = GFN2().float()
    before = model(_graph(pos, z))
    assert before["energy"].dtype == torch.float64 and model.computes_in_float64
    set_pure_float32(model)
    assert model(_graph(pos, z))["energy"].dtype == torch.float32 and not model.computes_in_float64
    set_pure_float32(model, False)
    assert torch.equal(model(_graph(pos, z))["energy"], before["energy"])
    double = set_pure_float32(GFN2())
    assert double.work_dtype() == torch.float64
    assert double(_graph(pos, z, torch.float64))["energy"].dtype == torch.float64
    for cls in XTB_METHODS:
        ref = ForceStressOutput(cls(), compute_stress=False)(_graph(pos, z, torch.float64))
        out = ForceStressOutput(cls().float(), compute_stress=False)(_graph(pos, z))
        assert out["energy"].dtype == torch.float64
        # the parameters and positions rounded to float32, the arithmetic in float64
        assert abs(float(out["energy"]) - float(ref["energy"])) < 4.0 * EPS * abs(float(ref["energy"]))
        assert float((out["forces"] - ref["forces"]).abs().max()) < 1e-4


def test_cycle_thresholds_of_float32():
    """In float32 the cycle converges at its float32 threshold however small the requested one, in as many
    iterations as float64 at a threshold both reach; close levels count as equal from 1e-4 hartree and the
    regularizing floors sit at float32 round-off."""
    pos, z = FORMAMIDE
    model = set_pure_float32(GFN2(accuracy=1e-6).float())
    assert model._scc_threshold() < model.float32_scc_threshold == 5e-6
    out = model(_graph(pos, z))
    assert bool(out["scf_converged"].all()) and model.last_scf["iterations"] < 40
    double, single = GFN2(), set_pure_float32(GFN2().float())
    assert double._scc_threshold() > single.float32_scc_threshold
    double(_graph(pos, z, torch.float64))
    single(_graph(pos, z))
    assert abs(single.last_scf["iterations"] - double.last_scf["iterations"]) <= 1
    single, double = torch.zeros(1, dtype=torch.float32), torch.zeros(1, dtype=torch.float64)
    assert TB._near(single) == TB._NEAR_FLOAT32 == 1e-4 and TB._near(double) == TB._NEAR == 1e-8
    assert TB._round_off_floor(torch.float32) == 5e-6 and TB._round_off_floor(torch.float64) == 1e-14
    assert TB.FLOAT32_RESPONSE_TOLERANCE == 1e-5 and D.DFTB.float32_scc_threshold == 1e-5


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_fermi_level_in_the_levels_dtype(dtype):
    """The Fermi level of a half-filled level between far levels is found by bisection, without overflow, to
    four units of round-off of the electron count in the dtype of the levels."""
    eps = torch.tensor([[-1.0, 0.0, 1.0]], dtype=dtype)
    n = torch.tensor([1.5], dtype=dtype)
    with np.errstate(over="raise"):
        f, mu = TB._fermi_channels(eps, n, n, 1e-3, [3])
    assert f.dtype == mu.dtype == dtype
    assert float((f.sum(-1) - 1.5).abs().max()) <= 4.0 * float(torch.finfo(dtype).eps) * 1.5
    assert float(mu.abs().max()) < 1e-6


@pytest.mark.parametrize("use_fast", [False, True])
@pytest.mark.parametrize("cls, options", MOLECULE_OPTIONS)
def test_dftb_runs_in_float32(skset, cls, options, use_fast):
    """A pure float32 DFTB model makes no float64 tensor once its tables exist, and agrees with the float64
    model: the energy to a few units of its round-off, the forces to the round-off of the table slopes."""
    ref = ForceStressOutput(_model(cls, skset, use_fast=use_fast, **options), compute_stress=False)(
        _structure(*THIOFORMALDEHYDE, torch.float64))
    wrapped = _pure(_model(cls, skset, use_fast=use_fast, **options))
    symbols, pos = THIOFORMALDEHYDE
    # the first call makes the tables of the set (float64 before their cast)
    wrapped(_structure(symbols, pos + 0.01))
    out = assert_no_float64(wrapped, _structure(symbols, pos))
    _check_float32(out)
    assert bool(out["scf_converged"].all()) and wrapped.model.last_scf["iterations"] < 60
    assert wrapped.model.computes_in_float64 is False
    assert abs(float(out["energy"]) - float(ref["energy"])) < 8.0 * EPS * abs(float(ref["energy"]))
    assert float((out["forces"].double() - ref["forces"]).abs().max()) < FORCE_ROUND_OFF
    # the charges to a few times the float32 threshold of the cycle
    assert float((out["charges"].double() - ref["charges"]).abs().max()) < 3e-5


@pytest.mark.parametrize("use_fast", [False, True])
def test_dftb_host_code_in_float32(skset, use_fast):
    """The host code of a pure float32 DFTB model (Fermi levels with smearing) binds no float64 array."""
    wrapped = _pure(_model(DFTB3, skset, use_fast=use_fast, electronic_temperature=1000.0))
    symbols, pos = THIOFORMALDEHYDE
    wrapped(_structure(symbols, pos + 0.01))
    out, found = numpy_float64(assert_no_float64, wrapped, _structure(symbols, pos))
    assert not found and bool(out["scf_converged"].all())


@pytest.mark.parametrize("use_fast", [False, True])
@pytest.mark.parametrize("cls, options, molecular", CELL_OPTIONS)
def test_dftb_cell_runs_in_float32(skset, cls, options, molecular, use_fast):
    """A cell in pure float32 (Ewald sums, k-points, dispersion, long-range exchange): energy, forces and stress
    without a float64 tensor, agreeing with float64 (the stress to the virial of the force criterion: a bond
    length times it per atom, over the volume)."""
    ref = ForceStressOutput(_model(cls, skset, use_fast=use_fast, **options), compute_stress=True)(
        _crystal(torch.float64, molecular))
    wrapped = _pure(_model(cls, skset, use_fast=use_fast, **options), stress=True)
    wrapped(_crystal(molecular=molecular))
    out, found = numpy_float64(assert_no_float64, wrapped, _crystal(molecular=molecular))
    assert not found
    _check_float32(out)
    assert bool(out["scf_converged"].all())
    assert abs(float(out["energy"]) - float(ref["energy"])) < 8.0 * EPS * abs(float(ref["energy"]))
    assert float((out["forces"].double() - ref["forces"]).abs().max()) < FORCE_ROUND_OFF
    cell = _crystal(torch.float64, molecular)
    virial = FORCE_ROUND_OFF * 1.5 * cell.pos.shape[0] / float(cell.cell.reshape(3, 3).det().abs())
    assert float((out["stress"].double() - ref["stress"]).abs().max()) < virial


@pytest.mark.parametrize("trainable, names", [(("hubbard", "repulsive"), ("hubbard", "spline_1_6")),
                                              (True, ("hubbard", "onsite", "H_6_16", "S_1_6"))])
def test_dftb_float32_training_double_backward(skset, trainable, names):
    """The force loss of a trainable pure float32 DFTB model (trained tables included, whose float32 rows take no
    tail correction) backpropagates in float32, to the float64 gradients within the round-off of the response."""
    def gradients(model, dtype, guard):
        wrapped = ForceStressOutput(model, compute_stress=False).train()

        def step(g):
            out = wrapped(g)
            loss = out["forces"].pow(2).sum() + out["energy"].sum()
            return torch.autograd.grad(loss, [model.params[n] for n in names])
        step(_structure(*THIOFORMALDEHYDE, dtype))
        g = _structure(*THIOFORMALDEHYDE, dtype)
        return assert_no_float64(step, g) if guard else step(g)

    ref = gradients(_model(DFTB3, skset, trainable=trainable), torch.float64, False)
    got = gradients(set_pure_float32(_model(DFTB3, skset, trainable=trainable).float()), torch.float32, True)
    for name, a, b in zip(names, ref, got):
        assert b.dtype == torch.float32 and float(a.abs().max()) > 1e-4, name
        torch.testing.assert_close(b.double(), a, rtol=5e-3, atol=5e-3 * float(a.abs().max()), msg=name)


@pytest.mark.parametrize("cls, options, periodic", [
    (DFTB3, {}, False), (DFTB2, {"h5": True, "dispersion": D3_ZERO}, False), (DFTB2, {"shell_resolved": True}, True),
    (DFTB2, {"kpoints": (2, 1, 1), "dispersion": D3_BJ}, True)])
def test_dftb_float32_export(skset, tmp_path, cls, options, periodic):
    """The TorchScript export of a pure float32 DFTB model computes in float32 and agrees with the eager model."""
    from xnn.common.deploy import export_torchscript_potential
    graph = _crystal if periodic else lambda: _structure(*THIOFORMALDEHYDE)  # noqa: E731
    g = graph()
    eager = _pure(_model(cls, skset, **options), stress=periodic)(graph())
    path = export_torchscript_potential(set_pure_float32(_model(cls, skset, **options).float()).eval(), cutoff=10.0,
                                        path=str(tmp_path / "pure.pt"))
    scripted = torch.jit.load(path)
    args = (g.pos, g.atomic_numbers) + ((g.cell.reshape(3, 3), torch.ones(3, dtype=torch.bool)) if periodic else ())
    with torch.jit.optimized_execution(False):
        out = assert_no_float64(scripted, *args)
    for key in ("energy", "forces", "charges") + (("stress",) if periodic else ()):
        assert out[key].dtype == torch.float32
    assert abs(float(out["energy"]) - float(eager["energy"])) < 8.0 * EPS * abs(float(eager["energy"]))
    assert float((out["forces"] - eager["forces"]).abs().max()) < FORCE_ROUND_OFF
    assert float((out["charges"] - eager["charges"]).abs().max()) < 3e-5


def test_dftb_default_export_keeps_dispersion_in_float64(skset, tmp_path):
    """The export of a model cast to float32 computes its D3 term in float64, as the eager model does."""
    from xnn.common.deploy import export_torchscript_potential
    model = _model(DFTB2, skset, dispersion=D3_BJ).float()
    core = model.export_core()
    assert core.single is False
    assert all(t.dtype == torch.float64 for t in core.dispersion.buffers() if t.is_floating_point())
    g = _structure(*THIOFORMALDEHYDE, torch.float64)
    eager = ForceStressOutput(model, compute_stress=False)(_structure(*THIOFORMALDEHYDE, torch.float64))
    path = export_torchscript_potential(model.eval(), cutoff=10.0, path=str(tmp_path / "cast.pt"))
    with torch.jit.optimized_execution(False):
        out = torch.jit.load(path)(g.pos, g.atomic_numbers)
    assert float(out["energy"]) == pytest.approx(float(eager["energy"]), abs=1e-9)
    torch.testing.assert_close(out["forces"], eager["forces"], rtol=0.0, atol=1e-8)


def test_dftb_without_tensors_follows_the_positions(skset):
    """An untrained DFTB model without dispersion holds no floating tensor: with the option it computes in the
    dtype of the positions, and switched off it gives its float64 numbers whatever they are."""
    model = _model(DFTB2, skset)
    assert not any(t.is_floating_point() for t in list(model.parameters()) + list(model.buffers()))
    ref = model(_structure(*THIOFORMALDEHYDE, torch.float64))["energy"]
    set_pure_float32(model)
    assert model.work_dtype(torch.float32) == torch.float32 and model.work_dtype(torch.float64) == torch.float64
    assert torch.equal(model(_structure(*THIOFORMALDEHYDE, torch.float64))["energy"], ref)
    model(_structure(*THIOFORMALDEHYDE))
    assert assert_no_float64(model, _structure(*THIOFORMALDEHYDE))["energy"].dtype == torch.float32
    set_pure_float32(model, False)
    assert model.computes_in_float64 and model(_structure(*THIOFORMALDEHYDE))["energy"].dtype == torch.float64


def test_host_copy_follows_the_option(skset):
    """The copy of a model that serves small GPU batches on the host is made again when the option is switched."""
    for model in (GFN2().float(), _model(DFTB2, skset, dispersion=D3_BJ).float()):
        default = model._host_model()
        assert model._host_model() is default and default.work_dtype() == torch.float64
        pure = set_pure_float32(model)._host_model()
        assert pure is not default and pure.work_dtype() == torch.float32


def test_float32_mixing_keeps_the_newest_residuals():
    """Anderson mixing of residuals that shrink by orders of magnitude: float32 regularizes its equations
    relative to each residual and gives the float64 iterate; float64 keeps its form."""
    rng = np.random.default_rng(4)
    xs = [torch.tensor(rng.normal(size=12)) for _ in range(5)]
    rs = [torch.tensor(rng.normal(size=12)) * 10.0 ** -k for k in range(5)]
    ref = TB._anderson(xs, rs, 0.4)
    R = torch.stack(rs)
    A = R @ R.T
    eye = torch.eye(5, dtype=torch.float64)
    w = torch.linalg.solve(A + eye * 1e-14 * A.diagonal().max(), torch.ones(5, dtype=torch.float64))
    assert torch.equal(ref, ((w / w.sum())[:, None] * (torch.stack(xs) + 0.4 * R)).sum(0))
    single = ([x.float() for x in xs], [r.float() for r in rs], 0.4)
    got = assert_no_float64(TB._anderson, *single)
    assert got.dtype == torch.float32
    torch.testing.assert_close(got.double(), ref, rtol=0.0, atol=1e-4)
    # the exported loop mixes with the same equations
    exported = assert_no_float64(TightBindingExport.anderson, None, *single)
    torch.testing.assert_close(exported, got, rtol=0.0, atol=1e-6)
    torch.testing.assert_close(TightBindingExport.anderson(None, xs, rs, 0.4), ref, rtol=0.0, atol=1e-12)
    # residuals of zero leave float64 equations without a solution: the newest iterate
    none = [torch.zeros(12, dtype=torch.float64)] * 2
    assert torch.equal(TB._anderson(xs[:2], none, 0.4), xs[1])
    assert torch.equal(TightBindingExport.anderson(None, xs[:2], none, 0.4), xs[1])


def test_dftb_far_hydrogens_in_float32(skset, tmp_path):
    """The hydrogen-hydrogen repulsion of the D3 term takes the exponent of the pairs within its cutoff only:
    hydrogens far apart, whose exponential overflows float32, leave finite forces, eager and exported."""
    from xnn.common.deploy import export_torchscript_potential
    symbols, pos = H2S
    far = (list(symbols) * 2, np.concatenate([pos, pos + np.array([20.0, 0.3, 0.2])]))
    options = {"dispersion": D3_ZERO}
    ref = ForceStressOutput(_model(DFTB2, skset, **options), compute_stress=False)(_structure(*far, torch.float64))
    out = _pure(_model(DFTB2, skset, **options))(_structure(*far))
    assert float(ref["hh_repulsion_energy"].abs().max()) > 0.0
    assert float((out["forces"].double() - ref["forces"]).abs().max()) < FORCE_ROUND_OFF
    path = export_torchscript_potential(set_pure_float32(_model(DFTB2, skset, **options).float()).eval(), cutoff=10.0,
                                        path=str(tmp_path / "far.pt"))
    g = _structure(*far)
    with torch.jit.optimized_execution(False):
        exported = torch.jit.load(path)(g.pos, g.atomic_numbers)
    assert float((exported["forces"] - out["forces"]).abs().max()) < FORCE_ROUND_OFF


def test_dftb_kernels_interpreted_in_float32(skset):
    """The fast path's Triton kernels, run by Triton's interpreter in float32, make no float64 tensor and give
    the float64 forces and trained-table gradients to the criteria of the reference path."""
    if os.environ.get("TRITON_INTERPRET") != "1":
        pytest.skip("runs where Triton's interpreter is on (no CUDA device)")
    if torch.get_default_dtype() != torch.float64:
        pytest.skip("run once, under the default dtype whose tensors the guard would find")

    def fused(model):
        model._fused_integrals = lambda basis, pos: True
        return model

    ref = ForceStressOutput(_model(DFTB3, skset), compute_stress=False)(_structure(*THIOFORMALDEHYDE, torch.float64))
    wrapped = _pure(fused(_model(DFTB3, skset)))
    wrapped(_structure(*THIOFORMALDEHYDE))
    out = assert_no_float64(wrapped, _structure(*THIOFORMALDEHYDE))
    assert abs(float(out["energy"]) - float(ref["energy"])) < 8.0 * EPS * abs(float(ref["energy"]))
    assert float((out["forces"].double() - ref["forces"]).abs().max()) < FORCE_ROUND_OFF

    def gradients(model, dtype, guard):
        wrapped = ForceStressOutput(model, compute_stress=False).train()

        def step(g):
            out = wrapped(g)
            loss = out["forces"].pow(2).sum() + out["energy"].sum()
            return torch.autograd.grad(loss, [model.params[n] for n in ("H_6_16", "S_1_6")])
        step(_structure(*THIOFORMALDEHYDE, dtype))
        g = _structure(*THIOFORMALDEHYDE, dtype)
        return assert_no_float64(step, g) if guard else step(g)

    want = gradients(_model(DFTB3, skset, trainable="tables"), torch.float64, False)
    got = gradients(set_pure_float32(fused(_model(DFTB3, skset, trainable="tables")).float()), torch.float32, True)
    for a, b in zip(want, got):
        torch.testing.assert_close(b.double(), a, rtol=5e-3, atol=5e-3 * float(a.abs().max()))


def test_float32_gamma_forms():
    """The gamma forms compute in float32 for float32 arguments, with no float64 step, also where the widths of
    the Yukawa gamma equal its ``omega``; both ranges of the exponential tails join smoothly, and so do the
    series and the recurrence of the divided differences of the Yukawa gamma."""
    r = torch.linspace(0.6, 30.0, 39, dtype=torch.float32)[None, :].expand(5, -1)
    ta = torch.tensor([1.344, 1.344, 0.6, 1.1, 0.3], dtype=torch.float32)[:, None].expand(-1, 39)
    tb = torch.tensor([1.344, 1.3446, 0.62, 1.9, 0.3], dtype=torch.float32)[:, None].expand(-1, 39)
    for value in (assert_no_float64(D.gamma_short, tb, ta, r), assert_no_float64(D.gamma_short_slope, ta, tb, r),
                  assert_no_float64(D.gamma_yukawa, tb, ta, r, 0.3),
                  assert_no_float64(D.gamma_yukawa_onsite, ta[:, 0], 0.3)):
        assert value.dtype == torch.float32 and bool(torch.isfinite(value).all())
    y = torch.tensor([-8.0 - 1e-3, -8.0 + 1e-3], dtype=torch.float64)
    for t in D._exponential_tails(y):
        assert float(t[0]) == pytest.approx(float(t[1]), rel=2e-3)
    # runs of two to five nodes that span 3 in r x, a hair below (series) and above (recurrence)
    r = torch.ones(2, dtype=torch.float64)
    for step in (3.0, 1.5, 1.0, 0.75):
        nodes = step * torch.arange(5, dtype=torch.float64)[:, None] * torch.tensor([1.0 - 1e-7, 1.0 + 1e-7])
        for p in D._decay_differences(nodes, r):
            assert float(p[0]) == pytest.approx(float(p[1]), rel=1e-5)


def test_float32_interpolation_sums_about_a_row():
    """The float32 interpolation sums the differences from one row (the weights sum to one): its slope keeps
    more digits than the slope of the direct sum, which cancels among nearly equal rows; float64 keeps the
    direct sum."""
    rng = np.random.default_rng(2)
    t = torch.tensor(3.0 + rng.random(64)).float().double()
    rows = 0.3 * torch.exp(-0.015 * (300.0 + torch.arange(8.0, dtype=torch.float64)))
    values = (rows[None, :, None] * torch.tensor(1.0 + 0.1 * rng.random((64, 1, 3)))).float().double()

    def value_and_slope(t, values, centered):
        t = t.clone().requires_grad_(True)
        w = D._lagrange8(t)
        out = D._interpolant(w, values) if centered else (w[..., None] * values).sum(1)
        return out.detach(), torch.autograd.grad(out.sum(), t)[0]

    value, slope = value_and_slope(t, values, False)
    assert torch.equal(value_and_slope(t, values, True)[0], value)
    got, got_slope = assert_no_float64(value_and_slope, t.float(), values.float(), True)
    _, direct_slope = value_and_slope(t.float(), values.float(), False)
    assert float((got.double() - value).abs().max()) < EPS * float(value.abs().max())
    assert float((got_slope.double() - slope).abs().max()) < 0.1 * float((direct_slope.double() - slope).abs().max())


def test_host_copy_of_a_batch_moves_float32_fields():
    """The host copy of a batch for a float32 model moves its floating fields (a float64 charge) as float32."""
    data = _graph(*FORMAMIDE, torch.float32, charge=1.0)
    data.total_charge = data.total_charge.double()
    host = assert_no_float64(TB._host_graph, data, torch.float32)
    assert host.pos.dtype == host.total_charge.dtype == torch.float32 and host.atomic_numbers.dtype == torch.long
    assert torch.equal(host.pos, data.pos) and float(host.total_charge) == 1.0
    kept = TB._host_graph(data, torch.float64)
    assert kept.total_charge.dtype == torch.float64 and torch.equal(kept.edge_index, data.edge_index)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("use_fast", [False, True])
def test_tight_binding_float32_on_a_gpu(skset, use_fast):
    """Pure float32 GFN-xTB and DFTB models moved to a GPU (a float64 charge in the batch) make no float64 tensor
    and agree with their float64 models."""
    pos, z = FORMAMIDE
    symbols, tpos = THIOFORMALDEHYDE
    cases = [(lambda: GFN1(use_fast=use_fast, accuracy=TIGHT), lambda dtype: _graph(pos, z, dtype), 4.0, None),
             (lambda: _model(DFTB2, skset, use_fast=use_fast), lambda dtype: _structure(symbols, tpos, dtype), 8.0,
              FORCE_ROUND_OFF)]
    for make, graph, k, force_tol in cases:
        ref = ForceStressOutput(make(), compute_stress=False)(graph(torch.float64))
        wrapped = _pure(make()).to("cuda")
        data = graph(torch.float32)
        data.total_charge = torch.zeros(1, dtype=torch.float64)
        data = data.to("cuda")
        wrapped(data)                            # the tables
        out = assert_no_float64(wrapped, data)
        _check_float32(out)
        tol = k * EPS * abs(float(ref["energy"]))
        assert abs(float(out["energy"]) - float(ref["energy"])) < tol
        # as in test_xtb_runs_in_float32: the forces sum many terms of either sign
        assert float((out["forces"].double().cpu() - ref["forces"]).abs().max()) < (force_tol or 2.0 * tol)
