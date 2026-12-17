"""The ``pure_float32`` option of PM6-ML: PM6, the D3 term and the correction of a float32 model in float32.

The model runs under the float64 guard in its forward and forces, its training double backward and its TorchScript
export, and is compared with the float64 model; by default the export keeps PM6's atomic energies in float64.
"""
import numpy as np
import pytest
import torch

from float64_guard import assert_no_float32, assert_no_float64, float64_ops
from test_pm6ml import AMMONIUM, _correction, _graph
from test_pm6ml_periodic import CELL, DIMER, SHORT_D3
from test_pm6ml_periodic import _graph as _cell_graph
from test_sqmnn_pure_float32 import EPS, _default_dtype, _magnitude, numpy_float32, numpy_float64  # noqa: F401
from xnn.common.models import ForceStressOutput
from xnn.common.models.base import set_pure_float32
from xnn.hybnn.models import PM6ML
from xnn.sqmnn.models import PM6

Z = AMMONIUM[0]
POS = np.asarray(AMMONIUM[1]) + 0.02 * np.sin(np.arange(15.0)).reshape(5, 3)


def _model(**pm6_options):
    """A PM6-ML model with a small random correction, built in float64 whatever the default dtype."""
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        return PM6ML(_correction(7), PM6(**pm6_options))
    finally:
        torch.set_default_dtype(previous)


def _pure(model, cast_first):
    """A pure float32 model, the option set after or before its cast."""
    return set_pure_float32(model.float()) if cast_first else set_pure_float32(model).float()


def _cation(dtype=torch.float32, shift=0.0):
    return _graph((Z, POS + shift), 5.0, 1.0, dtype)


def _reference():
    return ForceStressOutput(_model().eval(), compute_stress=False).eval()(_cation(torch.float64))


def _tolerance(ref) -> float:
    """Round-off of the terms the heat of formation is the small difference of: two units of the float32
    epsilon of the electronic and core-core energies (eV), which the correction and D3 stay far below."""
    return 2.0 * EPS * float(ref["electronic_energy"].abs().max() + ref["core_core_energy"].abs().max())


@pytest.mark.parametrize("cast_first", [True, False])
def test_pm6ml_runs_in_float32(cast_first):
    """A pure float32 PM6-ML model makes no float64 tensor or host array, forces included, and agrees with the
    float64 model; cast with the option on, the tables of PM6 are float32, else they stay stored in float64."""
    ref = _reference()
    model = _pure(_model(), cast_first).eval()
    assert model.pm6.element_table.dtype == (torch.float64 if cast_first else torch.float32)
    assert model.pm6.work_dtype() == torch.float32
    wrapped = ForceStressOutput(model, compute_stress=False).eval()
    assert wrapped._model_dtype() == torch.float32
    # the first call makes the constant tables (float64 before their cast)
    wrapped(_cation(shift=0.01))
    model.pm6._warm.clear()
    out, found = numpy_float64(assert_no_float64, wrapped, _cation())
    assert not found
    for key, value in out.items():
        if isinstance(value, torch.Tensor) and value.is_floating_point():
            assert value.dtype == torch.float32, key
    tol = _tolerance(ref)
    assert abs(float(out["energy"]) - float(ref["energy"])) < tol
    assert float((out["forces"].double() - ref["forces"]).abs().max()) < tol
    assert float((out["charges"].double() - ref["charges"]).abs().max()) < 1e-5


def test_pm6ml_float32_training_double_backward():
    """The force loss of a pure float32 model with a trained PM6 parameter backpropagates in float32, to the
    float64 gradients within the float32 round-off of the density response; both orders of cast and option
    give the same numbers, a parameter kept in float64 taking its gradient in float64."""
    def gradients(model, dtype):
        wrapped = ForceStressOutput(model, compute_stress=False).train()

        def step(g):
            out = wrapped(g)
            loss = out["forces"].pow(2).sum() + out["energy"].sum()
            return torch.autograd.grad(loss, [model.correction.layers[0].q_proj.weight, model.pm6.params["BETAS"]])
        step(_cation(dtype))
        return float64_ops(step, _cation(dtype))

    options = {"trainable": ["BETAS"], "reuse_density": False}
    ref, _ = gradients(_model(**options), torch.float64)
    got, found = gradients(_pure(_model(**options), False), torch.float32)
    assert not found
    for a, b in zip(ref, got):
        assert b.dtype == torch.float32 and float(a.abs().max()) > 1e-3
        torch.testing.assert_close(b.double(), a, rtol=2e-3, atol=2e-4)
    kept, found = gradients(_pure(_model(**options), True), torch.float32)
    # the cast of the gradient to the float64 parameter
    assert found == ["aten._to_copy.default"] and kept[1].dtype == torch.float64
    assert torch.equal(kept[0], got[0]) and torch.equal(kept[1], got[1].double())


def test_pm6ml_float32_export(tmp_path):
    """The TorchScript export of a pure float32 model computes in float32 and agrees with the eager model."""
    from xnn.common.deploy import export_torchscript_potential
    eager = ForceStressOutput(_pure(_model(reuse_density=False), True).eval(), compute_stress=False).eval()(_cation())
    model = _pure(_model(reuse_density=False), True).eval()
    path = export_torchscript_potential(model, cutoff=model.cutoff, path=str(tmp_path / "pure.pt"), total_charge=1.0)
    scripted = torch.jit.load(path)
    x, z = torch.tensor(POS, dtype=torch.float32), torch.tensor(Z)
    with torch.jit.optimized_execution(False):
        scripted(x + 0.01, z)
        out = assert_no_float64(scripted, x, z)
    assert out["energy"].dtype == out["forces"].dtype == out["charges"].dtype == torch.float32
    tol = _tolerance(_reference())
    assert abs(float(out["energy"]) - float(eager["energy"])) < tol
    assert float((out["forces"] - eager["forces"]).abs().max()) < tol


def test_default_export_keeps_pm6_energies_in_float64():
    """The export core of a model cast to float32 returns PM6's atomic energies in float64, as the eager model
    does; with ``pure_float32`` they are float32."""
    model = _model(reuse_density=False).float().eval()
    g = _cation()
    inner = model.model(g)
    assert inner["node_energy"].dtype == torch.float64
    args = (torch.tensor(Z), g.edge_index, g.edge_vectors(), g.pos, torch.zeros((3, 3), dtype=torch.float32),
            torch.zeros(3, dtype=torch.bool), 1.0, 1.0)
    core = model.model.export_core()
    _, node_energy, charges = core.node_features_energy_charges(*args)
    assert core.pm6_double and node_energy.dtype == torch.float64 and charges.dtype == torch.float32
    torch.testing.assert_close(node_energy, inner["node_energy"].detach(), rtol=0.0, atol=1e-10)
    pure = set_pure_float32(model).model.export_core()
    assert not pure.pm6_double and pure.node_features_energy_charges(*args)[1].dtype == torch.float32


def test_pm6_is_told_the_dtype_of_the_correction():
    """PM6 takes the model's dtype from the first floating tensor of the correction, float64 without one."""
    from xnn.hybnn.models.pm6ml import _floating_dtype
    assert _floating_dtype(torch.nn.Identity()) == torch.float64
    assert _model().model._pm6().model_dtype == torch.float64
    assert _model().float().model._pm6().model_dtype == torch.float32


def _cell_model(lattice_sum, pure):
    """A PM6-ML cell model with a small random correction (built in float64), pure float32 or float64."""
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        model = PM6ML(_correction(8), PM6(lattice_sum=lattice_sum, lattice_cutoff=9.0), **SHORT_D3)
    finally:
        torch.set_default_dtype(previous)
    if pure:
        model = set_pure_float32(model.float())
    return ForceStressOutput(model, compute_stress=True).eval()


def _cell(dtype):
    return _cell_graph(*DIMER, CELL, max(SHORT_D3["cutoff_pair"], SHORT_D3["cutoff_cn"]), dtype)


@pytest.mark.parametrize("lattice_sum", ["cutoff", "ewald"])
def test_pm6ml_cell_runs_in_float32(lattice_sum):
    """A pure float32 PM6-ML cell makes no float64 tensor or host array in its energy, forces and stress, which
    agree with the float64 cell within the round-off of the summed terms."""
    wrapped = _cell_model(lattice_sum, True)
    wrapped(_cell(torch.float32))                                        # the constant tables
    out, found = numpy_float64(assert_no_float64, wrapped, _cell(torch.float32))
    assert not found
    for key, value in out.items():
        if isinstance(value, torch.Tensor) and value.is_floating_point():
            assert value.dtype == torch.float32, key
    ref = _cell_model(lattice_sum, False)(_cell(torch.float64))
    tol = 50.0 * EPS * _magnitude(ref)
    assert abs(float(out["energy"][0]) - float(ref["energy"][0])) < tol
    assert float((out["forces"].double() - ref["forces"]).abs().max()) < tol
    volume = abs(float(np.linalg.det(CELL)))
    edge = float(np.linalg.norm(CELL, axis=1).max())
    assert float((out["stress"].double() - ref["stress"]).abs().max()) * volume < tol * edge


@pytest.mark.parametrize("lattice_sum", ["cutoff", "ewald"])
def test_pm6ml_cell_runs_in_float64(lattice_sum):
    """A float64 PM6-ML cell makes no tensor or host array of a narrower precision in its energy, forces and
    stress, whatever the default dtype."""
    wrapped = _cell_model(lattice_sum, False)
    wrapped(_cell(torch.float64))                                        # the constant tables
    out, found = numpy_float32(assert_no_float32, wrapped, _cell(torch.float64))
    assert not found
    for key, value in out.items():
        if isinstance(value, torch.Tensor) and value.is_floating_point():
            assert value.dtype == torch.float64, key

