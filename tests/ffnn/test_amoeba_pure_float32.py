"""The ``pure_float32`` option of AMOEBA and HIPPO: every step of a float32 model in float32.

Eight waters and the 64-water box of the periodic tests are run under the float64 guard on the reference path and
on the CPU kernels (forward, forces, stress, a training double backward, steps on a plan) and compared with the
float64 model and with the default float32 one.
"""
import copy

import numpy as np
import pytest
import torch

from float64_guard import assert_no_float64
from test_amoeba import ALA_WATER_XYZ, _interpreted_valence, _protein
from test_amoeba_periodic import BOX, CELL, Z, _box, _topology
from xnn.common import cpu_kernels
from xnn.common.data import structure_to_graph
from xnn.common.models import ForceStressOutput
from xnn.common.models.base import set_pure_float32
from xnn.ffnn.models import Amoeba, Hippo
from xnn.ffnn.models import amoeba as am

EPS = float(torch.finfo(torch.float32).eps)
PATHS = [pytest.param(False, id="reference"),
         pytest.param(True, id="cpu_kernels", marks=pytest.mark.skipif(
             not cpu_kernels.available(), reason="the CPU kernels need a C++ compiler"))]


@pytest.fixture(autouse=True)
def _f64():
    """A float64 default dtype: a tensor made without a dtype then shows up under the guard."""
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(prev)


def _graph(periodic, dtype=torch.float32):
    pos = BOX if periodic else BOX[:24] - BOX[:24].mean(0)
    s = {"pos": torch.as_tensor(pos, dtype=dtype), "atomic_numbers": Z[:len(pos)]}
    if periodic:
        s["cell"] = torch.as_tensor(CELL, dtype=dtype)
    return structure_to_graph(s, cutoff=6.3 if periodic else 30.0)


def _model(cls, periodic, dtype=torch.float32, pure=True, **kw):
    """The model of the box (coarse meshes) or of eight waters, built in float64 and cast to ``dtype``."""
    if periodic:
        model = _box(cls, pme_grid=16, dpme_grid=16, **kw)
    else:
        model = cls("amoeba-water-2003" if cls is Amoeba else "hippo-water-2021", _topology(8), cutoff=30.0, **kw)
    return set_pure_float32(model.to(dtype), pure)


def _evaluate(cls, periodic, dtype=torch.float32, pure=True, guard=False, **kw):
    model = ForceStressOutput(_model(cls, periodic, dtype, pure, **kw), compute_stress=periodic).eval()
    graph = _graph(periodic, dtype)
    out = assert_no_float64(model, graph) if guard else model(graph)
    return {k: out[k].detach() for k in ("energy", "forces", "node_energy") + (("stress",) if periodic else ())}


@pytest.mark.parametrize("use_fast", PATHS)
@pytest.mark.parametrize("periodic", [False, True], ids=["molecule", "cell"])
@pytest.mark.parametrize("cls", [Amoeba, Hippo])
def test_pure_float32_makes_no_float64_and_matches_float64(cls, periodic, use_fast):
    """Energy, forces and stress come from float32 steps alone and agree with the float64 model to round-off."""
    kw = dict(use_fast=use_fast, polar_eps=1e-8)
    pure = _evaluate(cls, periodic, guard=True, **kw)
    assert all(v.dtype == torch.float32 for v in pure.values())
    exact = _evaluate(cls, periodic, torch.float64, pure=False, **kw)
    default = _evaluate(cls, periodic, pure=False, **kw)
    # float32 round-off of the summed per-atom energies and of the largest force; no worse than a few times
    # the default float32 model, which keeps its sums and radial factors in float64
    scales = {"energy": float(exact["node_energy"].abs().sum()), "forces": float(exact["forces"].abs().max())}
    for key, scale in scales.items():
        error = float((pure[key].double() - exact[key]).abs().max())
        yardstick = float((default[key].double() - exact[key]).abs().max())
        assert error <= 3.0 * yardstick + 16.0 * EPS * scale, (key, error, yardstick)
    if periodic:
        # the stress is small against the sums that make it, so it gets the same yardstick
        error = float((pure["stress"].double() - exact["stress"]).abs().max())
        yardstick = float((default["stress"].double() - exact["stress"]).abs().max())
        assert error <= 3.0 * yardstick + 16.0 * EPS * float(exact["stress"].abs().max()), (error, yardstick)


def test_pure_float32_leaves_a_float64_model_alone():
    """With the option on, a float64 model gives the numbers of the default float64 model."""
    on = _evaluate(Hippo, True, torch.float64, pure=True, polar_eps=1e-8)
    off = _evaluate(Hippo, True, torch.float64, pure=False, polar_eps=1e-8)
    assert all(torch.equal(on[key], off[key]) for key in on)


def _force_loss(model, graph, weights):
    graph.pos.requires_grad_(True)
    out = model(graph)
    forces = -torch.autograd.grad(out["energy"].sum(), graph.pos, create_graph=True)[0]
    model.zero_grad()
    (out["energy"].sum() ** 2 + (forces * weights).sum()).backward()
    return {k: p.grad.clone() for k, p in model.ff.params.items() if p.grad is not None}


@pytest.mark.parametrize("cls,use_fast", [(Amoeba, False), (Hippo, False),
                                          pytest.param(Amoeba, True, marks=PATHS[1].marks)],
                         ids=["amoeba", "hippo", "amoeba_cpu_kernels"])
def test_training_double_backward_stays_in_float32(cls, use_fast):
    """A loss on the energy and the forces reaches the parameters through float32 steps alone."""
    weights = torch.tensor(np.random.default_rng(9).normal(size=(24, 3)))
    kw = dict(use_fast=use_fast, polar_eps=1e-9, trainable="all")
    grads = assert_no_float64(_force_loss, _model(cls, False, **kw).train(), _graph(False), weights.float())
    default = _force_loss(_model(cls, False, pure=False, **kw).train(), _graph(False), weights.float())
    exact = _force_loss(_model(cls, False, torch.float64, pure=False, **kw).train(), _graph(False, torch.float64),
                        weights)
    assert grads.keys() == exact.keys() and grads
    for key, want in exact.items():
        assert grads[key].dtype == torch.float32
        # float32 second derivatives: no worse than a few times the default float32 model's, group by group
        error = float((grads[key].double() - want).abs().max())
        yardstick = float((default[key].double() - want).abs().max())
        assert error <= 3.0 * yardstick + 64.0 * EPS * float(want.abs().max()), (key, error, yardstick)


@pytest.mark.parametrize("use_fast", PATHS)
@pytest.mark.parametrize("cls", [Amoeba, Hippo])
def test_steps_on_a_plan_solve_and_check_in_float32(cls, use_fast):
    """A plan of a pure float32 model keeps its fixed-length solves, their counts and its checks in float32."""
    model = _model(cls, True, use_fast=use_fast, polar_eps=1e-8).eval()
    graph = _graph(True)
    plan = assert_no_float64(model.plan_step, graph, 0.3)
    assert plan.needed.dtype == torch.float32

    def step(fixed):
        plan.solve_iterations = fixed
        model.set_dipole_predictor(None)
        model._adjoints.clear()
        graph.pos = graph.pos.detach().requires_grad_(True)
        out = model(graph, plan)
        forces = -torch.autograd.grad(out["energy"].sum(), graph.pos)[0]
        return out["energy"].detach(), forces, plan.checks(graph.pos, graph.pos.detach().clone())

    tested = assert_no_float64(step, None)
    counts = [float(model.solver_stats[phase]) for phase in ("forward", "adjoint")]
    fixed = assert_no_float64(step, {"forward": 40, "adjoint": 40})
    assert bool(plan.converged) and plan.needed.tolist() == counts
    assert fixed[2].dtype == torch.float32 and fixed[2].tolist() == [0.0, 0.0, 1.0, *counts]
    # the same iterations: equal up to the order of the kernels' float32 sums
    assert torch.allclose(fixed[0], tested[0], rtol=64.0 * EPS)
    assert torch.allclose(fixed[1], tested[1], rtol=0.0, atol=64.0 * EPS * float(tested[1].abs().max()))
    # the valence terms alone (an inner step of a split integrator)
    plan.terms = "valence"
    inner = assert_no_float64(model, graph, plan)
    assert inner["energy"].dtype == inner["e_bond"].dtype == torch.float32
    assert torch.allclose(inner["energy"], sum(inner[k] for k in inner if k.startswith("e_")), rtol=64.0 * EPS)


def test_pure_solve_stops_at_the_float32_tolerance():
    """A pure float32 solve asked for 1e-10 Debye stops at 1e-6 with the dipoles of the tighter float32 solve."""
    kw = dict(use_fast=False, polar_eps=1e-10)
    found = {}
    for name, dtype, pure in (("exact", torch.float64, False), ("default", torch.float32, False),
                              ("pure", torch.float32, True)):
        model = _model(Amoeba, True, dtype, pure, **kw).eval()
        model(_graph(True, dtype))
        found[name] = (model.intermediates["induced"].double(), model.solver_stats["forward"])
    assert found["pure"][1] < found["default"][1]

    def rms(name):
        return float(((found[name][0] - found["exact"][0]) ** 2).sum(1).mean().sqrt()) * am._DEBYE
    # the float32 dipoles sit a few 1e-7 Debye from the converged ones whatever the tolerance below 1e-6
    assert rms("pure") < 1.5 * rms("default") < 1.5 * am.PURE_FLOAT32_POLAR_EPS
    model = _model(Amoeba, True, torch.float32, True, **kw)
    assert model._solve_tolerance(torch.float32) == am.PURE_FLOAT32_POLAR_EPS
    assert model._solve_tolerance(torch.float64) == 1e-10
    assert _model(Amoeba, True, torch.float32, True, polar_eps=1e-4)._solve_tolerance(torch.float32) == 1e-4
    assert _model(Amoeba, True, torch.float32, False, **kw)._solve_tolerance(torch.float32) == 1e-10


def test_dipole_predictor_stays_in_float32():
    """The predictor's weights and the predicted start of the solve are float32."""
    model = _model(Amoeba, True, use_fast=False, polar_eps=1e-6, predictor="aspc").eval()
    graph = _graph(True)
    first = assert_no_float64(model, graph)["energy"]
    again = assert_no_float64(model, graph)["energy"]
    assert model.predictor._weights.dtype == torch.float32
    assert float((again - first).abs()) <= 16.0 * EPS * float(first.abs()) + 1e-5


def test_valence_kernels_compute_in_the_dtype_of_a_pure_model(tmp_path, monkeypatch):
    """The valence kernels of a pure float32 model read float32 constants and give the valence block's terms."""
    kv = _interpreted_valence(monkeypatch, "cpu")
    model0, pos, z, lib = _protein(tmp_path, ALA_WATER_XYZ)
    lib = copy.deepcopy(lib)
    lib.pitors_types = {}
    model = Amoeba(lib, model0.topology, cutoff=6.3, ewald_cutoff=6.0, vdw_cutoff=6.0, taper=5.4, pme_grid=24,
                   dpme_grid=24)
    model = set_pure_float32(model.float()).eval()
    s = {"pos": torch.as_tensor(np.asarray(pos), dtype=torch.float32),
         "atomic_numbers": torch.as_tensor(np.asarray(z)), "cell": 18.0 * torch.eye(3, dtype=torch.float32),
         "pbc": torch.ones(3, dtype=torch.bool)}
    graph = structure_to_graph(s, cutoff=6.8)
    plan = model.plan_step(graph, 0.5, capacity=None)
    N = graph.num_nodes
    table = model._valence_table(plan, 1, N)
    assert table.scalars.dtype == torch.float32
    rows = assert_no_float64(model._valence_kernel_rows, graph, plan, table, None)
    want = model._valence(graph, None, plan.shifts, 1, N, plan.image_pairs[:plan.energy_calls], None, False,
                          None)["terms"]
    want = torch.stack([want[k] for k in kv.TERMS])
    assert torch.allclose(rows, want, rtol=2e-5, atol=2e-5 * float(want.abs().max()))
    out = assert_no_float64(model._direct_valence, graph, plan, table)
    assert all(out[key].dtype == torch.float32 for key in ("energy", "forces", "stress", "e_bond"))
    assert torch.allclose(out["e_bond"], want[0].sum().reshape(1), rtol=1e-4)


def test_ladders_keep_the_dtype_of_their_inputs():
    """HIPPO's radial ladders (closed, deferred and near-equal forms, deficits) stay float32 and match float64."""
    gen = torch.Generator().manual_seed(3)
    R = 1.5 + 4.0 * torch.rand(40, generator=gen)
    zi = 3.0 + torch.rand(40, generator=gen)
    # equal exponents on every other pair, well separated ones elsewhere
    zk = torch.where(torch.arange(40) % 2 == 0, zi, zi + 1.5)

    def ladders(dtype):
        r, a, b = R.to(dtype), zi.to(dtype), zk.to(dtype)
        return (am.two_center_ladder(r, a, b, 3, am.overlap_coulomb_kernel, True, True)
                + am.two_center_ladder(r, a, b, 3, am.squared_overlap, False, True)
                + am.derivative_ladder(am.core_valence_kernel(b).ladder(), r, a, b, 2, False, True)
                + am.derivative_ladder(am.slater_overlap(a, a + 1.5, False), r, a, a + 1.5, 2, True, True))

    found = assert_no_float64(ladders, torch.float32)
    for got, want in zip(found, ladders(torch.float64)):
        assert got.dtype == torch.float32
        # float32 round-off of a few dozen terms of either sign
        assert torch.allclose(got.double(), want, rtol=256.0 * EPS, atol=256.0 * EPS * float(want.abs().max()))


def test_parameter_gradient_of_no_pairs_follows_the_scalars():
    """Without pairs the HIPPO pair kernels' parameter gradient is a zero table made in the scalars' dtype."""
    from xnn.ffnn.models import amoeba_kernels as km
    index, flat = torch.zeros(0, dtype=torch.long), torch.zeros(0, dtype=torch.float32)
    atoms = torch.zeros(3, dtype=torch.float32)
    scalars = torch.zeros(len(km.SCALARS), dtype=torch.float32)
    grad = assert_no_float64(km.pairs_param_grad, index, index, flat, flat, None, None, flat, atoms, atoms, atoms,
                             atoms, scalars, True, False, (0, 0, 0), atoms)
    assert grad.dtype == torch.float32 and grad.shape == (3, km.NP) and not grad.any()


def test_step_kernels_follow_float32_buffers(monkeypatch):
    """The plan-checks and cell-gradient kernels (Triton's interpreter on a CPU) compute in their float32 buffers."""
    import os
    if os.environ.get("TRITON_INTERPRET") != "1":
        pytest.skip("runs where Triton's interpreter is on (no CUDA device)")
    from xnn.ffnn.models import amoeba_kernels as km
    monkeypatch.setattr(km.cpu_kernels, "available", lambda: False)
    gen = torch.Generator().manual_seed(6)
    reference = 10 * torch.rand(300, 3, dtype=torch.float32, generator=gen)
    pos = reference + 0.01 * torch.randn(300, 3, dtype=torch.float32, generator=gen)
    pos[7, 1] += 0.6
    last = pos - 0.02 * torch.randn(300, 3, dtype=torch.float32, generator=gen)
    needed, skin = torch.tensor([5.0, 0.0], dtype=torch.float32), 1.0
    moved = ((pos - reference) ** 2).sum(-1)
    stride = ((pos - last) ** 2).sum(-1).sqrt()
    want = [float(moved.max() > (0.5 * skin) ** 2), float((moved.sqrt() + 3 * stride).max() > 0.5 * skin), 1.0, 5.0,
            0.0]

    for dtype in (torch.float32, torch.float64):
        kept = last.clone()
        out = km.plan_checks(pos, reference, kept, torch.ones(1, dtype=torch.bool), needed.to(dtype), skin, 2)
        assert out.dtype == dtype and out.tolist() == want and torch.equal(kept, pos)
    shift = torch.randint(-1, 2, (300, 3), generator=gen).to(torch.float32)
    g = torch.randn(300, 3, generator=gen, dtype=torch.float32)
    count = torch.tensor([250], dtype=torch.int32)
    acc = torch.zeros(3, 3, dtype=torch.float32)
    km._shift_cell_grad[(2,)](shift, g, acc, count, 2, BLOCK=64)
    want = shift[:250].double().T @ g[:250].double()
    assert torch.allclose(acc.double(), want, rtol=1e-5, atol=1e-5)
    kept = assert_no_float64(km.shift_cell_gradient, shift, g, count, keep_dtype=True)
    assert kept.dtype == torch.float32 and torch.allclose(kept.double(), want, rtol=1e-5, atol=1e-5)
    assert km.shift_cell_gradient(shift, g, count).dtype == torch.float64
