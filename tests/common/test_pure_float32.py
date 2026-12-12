"""The shared ``pure_float32`` option: config key, checkpoints, energy sums, export and deploy geometry."""
import numpy as np
import pytest
import torch
from torch import nn

from float64_guard import (
    NARROW,
    Float64Recorder,
    assert_no_float32,
    assert_no_float64,
    dtype_ops,
    float32_ops,
    float64_ops,
)
from xnn.common.config import from_dict
from xnn.common.data import structure_to_graph
from xnn.common.deploy import TorchScriptPotential
from xnn.common.models import ForceStressOutput, build_model
from xnn.common.models.base import is_pure_float32, set_pure_float32
from xnn.common.models.ops import structure_sum, structure_sums
from xnn.common.models.registry import prepare_model

SCHNET = {"name": "schnet", "cutoff": 4.0, "n_interactions": 1, "n_rbf": 6, "n_features": 8}
WATER = np.array([[0.0, 0.0, 0.119262], [0.0, 0.763239, -0.477047], [0.0, -0.763239, -0.477047]])


def _schnet(**extra):
    torch.manual_seed(0)
    return build_model(from_dict({"model": {**SCHNET, "extra": extra}}).model).float()


def _graph(dtype=torch.float32):
    return structure_to_graph({"pos": torch.tensor(WATER, dtype=dtype), "atomic_numbers": np.array([8, 1, 1])},
                              SCHNET["cutoff"])


def test_structure_sums_keep_the_dtype_on_request():
    """structure_sum(s) return float64 totals by default and the input dtype with keep_dtype."""
    src = torch.arange(6, dtype=torch.float32)
    index = torch.tensor([0, 0, 1, 1, 1, 2])
    assert structure_sum(src, index, 3).dtype == torch.float64
    kept = structure_sum(src, index, 3, keep_dtype=True)
    assert kept.dtype == torch.float32 and kept.tolist() == [1.0, 9.0, 5.0]
    rows = torch.stack([src, 2 * src])
    assert structure_sums(rows, index, 3).dtype == torch.float64
    assert structure_sums(rows, index, 3, keep_dtype=True).tolist() == [[1.0, 9.0, 5.0], [2.0, 18.0, 10.0]]
    one = structure_sums(rows, torch.zeros(6, dtype=torch.long), 1, keep_dtype=True)
    assert one.dtype == torch.float32 and one.tolist() == [[15.0], [30.0]]


def test_set_pure_float32_reaches_every_module():
    """set_pure_float32 switches the option of the model inside its wrappers, and is_pure_float32 reads it."""
    wrapped = ForceStressOutput(_schnet())
    assert not is_pure_float32(wrapped)
    assert set_pure_float32(wrapped) is wrapped and wrapped.model.pure_float32 is True
    assert is_pure_float32(wrapped) and not is_pure_float32(nn.Linear(2, 2))
    set_pure_float32(wrapped, False)
    assert not is_pure_float32(wrapped)


def test_pure_model_sums_its_energies_in_float32():
    """A pure float32 model gives float32 structure energies and no float64 op in its forward or forces."""
    model = ForceStressOutput(_schnet())
    assert model(_graph())["energy"].dtype == torch.float64
    set_pure_float32(model)
    out = assert_no_float64(model, _graph())
    assert out["energy"].dtype == torch.float32 and out["forces"].dtype == torch.float32


def test_recorder_names_the_float64_ops():
    """The recorder lists the ops with a float64 output and passes over allowed prefixes."""
    x = torch.ones(3)
    _, found = float64_ops(lambda t: (t.double() * 2).sum(), x)
    assert "aten.mul.Tensor" in found and "aten._to_copy.default" in found
    _, found = float64_ops(lambda t: t.double(), x, allow=("aten._to_copy",))
    assert found == []
    with pytest.raises(AssertionError, match="float64 operations"):
        assert_no_float64(lambda t: t.double(), x)
    with Float64Recorder() as rec:
        (x * 2).sum()
    assert rec.found == []


def test_recorder_names_the_ops_of_any_dtypes():
    """The same recorder lists the ops with an output of any given dtypes: those narrower than float64 in a
    float64 computation (float32, float16 and bfloat16), with allowed prefixes passed over."""
    x = torch.ones(3, dtype=torch.float64)
    _, found = float32_ops(lambda t: (t.float() * 2).sum(), x)
    assert "aten.mul.Tensor" in found and "aten._to_copy.default" in found
    for narrow in (torch.float16, torch.bfloat16):
        assert float32_ops(x.to, narrow)[1] == ["aten._to_copy.default"]
    assert float32_ops(lambda t: t.float(), x, allow=("aten._to_copy",))[1] == []
    with pytest.raises(AssertionError, match="float32 operations"):
        assert_no_float32(lambda t: t.float(), x)
    assert float(assert_no_float32(lambda t: (t * 2).sum(), x)) == 6.0
    _, found = dtype_ops((torch.int64,), lambda t: t.long() + 1, x)
    assert "aten._to_copy.default" in found and any(name.startswith("aten.add") for name in found)
    # an output without values holds no arithmetic
    assert float32_ops(lambda t: t[:0].float(), x)[1] == []
    assert set(NARROW) == {torch.float32, torch.float16, torch.bfloat16}


def test_config_key_is_recorded_and_applied():
    """pure_float32 in a model config is applied to the built model and recorded in the resolved config."""
    model, cfg = prepare_model(from_dict({"model": {**SCHNET, "extra": {"pure_float32": True}}}).model)
    assert model.pure_float32 is True and cfg.extra["pure_float32"] is True
    model, cfg = prepare_model(from_dict({"model": SCHNET}).model)
    assert model.pure_float32 is False and cfg.extra["pure_float32"] is False


def test_checkpoints_keep_the_option_and_configs_override_it(tmp_path):
    """A saved pure model loads pure, and a pretrained config may turn the option on or off."""
    from xnn.common.models.hub import from_pretrained, save_pretrained

    model, cfg = prepare_model(from_dict({"model": {**SCHNET, "extra": {"pure_float32": True}}}).model)
    save_pretrained(ForceStressOutput(model), tmp_path / "pure", config=cfg)
    assert is_pure_float32(from_pretrained(str(tmp_path / "pure")))
    off, resolved = prepare_model(from_dict({"model": {**SCHNET, "extra": {
        "pretrained": str(tmp_path / "pure"), "pure_float32": False}}}).model)
    assert not is_pure_float32(off) and resolved.extra["pure_float32"] is False

    plain, cfg = prepare_model(from_dict({"model": SCHNET}).model)
    save_pretrained(ForceStressOutput(plain), tmp_path / "plain", config=cfg)
    on, resolved = prepare_model(from_dict({"model": {**SCHNET, "extra": {
        "pretrained": str(tmp_path / "plain"), "pure_float32": True}}}).model)
    assert is_pure_float32(on) and resolved.extra["pure_float32"] is True


@pytest.mark.parametrize("pure", [False, True])
def test_export_sums_in_the_model_dtype_when_pure(pure):
    """The TorchScript export sums a pure model's energies in float32 and the others' in float64."""
    model = set_pure_float32(_schnet(), pure)
    eager = TorchScriptPotential(model, SCHNET["cutoff"]).eval()
    scripted = torch.jit.script(eager)
    pos, z = torch.tensor(WATER, dtype=torch.float32), torch.tensor([8, 1, 1])
    assert eager.pure_float32 is pure
    for module in (eager, scripted):
        out, found = float64_ops(module, pos, z, None, torch.zeros(3, dtype=torch.bool))
        assert any(name.startswith("aten.sum") for name in found) is not pure
        assert out["energy"].dtype == (torch.float32 if pure else torch.float64)
    ref = ForceStressOutput(model)(_graph())
    assert float(out["energy"]) == pytest.approx(float(ref["energy"].sum()), abs=1e-5)


class _Probe(nn.Module):
    """A model that records the dtype of the positions it is given."""

    pure_float32 = False

    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.ones((), dtype=torch.float32))
        self.cutoff = 3.0
        self.seen = []

    def forward(self, data):
        self.seen.append((data.pos.dtype, None if data.cell is None else data.cell.dtype))
        pos = data.pos.to(self.w.dtype)
        return {"energy": (self.w * pos.sum()).reshape(1).double(), "forces": torch.zeros_like(pos)}


@pytest.mark.parametrize("pure", [False, True])
def test_ase_geometry_follows_the_option(pure):
    """The ASE calculator passes float64 positions and cell, or float32 ones to a pure float32 model."""
    ase = pytest.importorskip("ase")
    from xnn.common.deploy import XNNCalculator

    probe = set_pure_float32(_Probe(), pure)
    atoms = ase.Atoms("OH2", positions=WATER, cell=np.eye(3) * 8.0, pbc=True)
    atoms.calc = XNNCalculator(probe, cutoff=probe.cutoff)
    atoms.get_potential_energy()
    want = torch.float32 if pure else torch.float64
    assert probe.seen[-1] == (want, want)


@pytest.mark.parametrize("pure", [False, True])
def test_mdi_geometry_follows_the_option(pure):
    """The MDI engine passes float64 positions, or float32 ones to a pure float32 model."""
    from xnn.common.deploy.mdi_engine import BOHR_TO_ANGSTROM, MDIEngine

    probe = set_pure_float32(_Probe(), pure)
    engine = MDIEngine(probe, cutoff=probe.cutoff)
    engine.natoms = 3
    engine.atomic_numbers = np.array([8, 1, 1])
    engine.coords_bohr = WATER / BOHR_TO_ANGSTROM
    engine.calculate()
    assert probe.seen[-1][0] == (torch.float32 if pure else torch.float64)


def test_e3nn_shape_scratch_follows_no_default_dtype():
    """Under a float64 default dtype, float32 e3nn tensor products and linears (copies too) make no float64 tensor."""
    import copy

    o3 = pytest.importorskip("e3nn.o3")
    from xnn.common._torch_compat import e3nn_shape_scratch
    e3nn_shape_scratch()                         # applied at import; a second call changes nothing
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        torch.manual_seed(0)
        tp = o3.FullyConnectedTensorProduct("2x0e+1x1o", "1x0e+1x1o", "2x0e+1x1o").float()
        lin = o3.Linear("2x0e+1x1o", "3x0e+1x1o").float()
        x, y = torch.randn(5, 5, dtype=torch.float32), torch.randn(5, 4, dtype=torch.float32)
        for module, args in ((tp, (x, y)), (lin, (x,)), (copy.deepcopy(tp), (x, y))):
            out = assert_no_float64(module, *args)
            assert out.dtype == torch.float32
        assert torch.equal(copy.deepcopy(tp)(x, y), tp(x, y))
    finally:
        torch.set_default_dtype(prev)
    ref = o3.FullyConnectedTensorProduct("2x0e+1x1o", "1x0e+1x1o", "2x0e+1x1o").float()
    ref.load_state_dict(tp.state_dict())
    assert torch.allclose(ref(x, y), tp(x, y), rtol=0, atol=0)
