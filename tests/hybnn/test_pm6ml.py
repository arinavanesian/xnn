"""PM6-ML: the sum of PM6, D3 and the correction, its derivatives, checkpoint conversion and configs."""
import os
import warnings
from pathlib import Path

import numpy as np
import pytest
import torch

from xnn.common.config.options import IgnoredOptionWarning
from xnn.common.config.schema import ModelConfig
from xnn.common.data import structure_to_graph
from xnn.common.models import ForceStressOutput, build_model
from xnn.common.models.d3 import D3Dispersion
from xnn.common.models.hub.formats import get_format
from xnn.hybnn.models import PM6ML
from xnn.hybnn.models import pm6ml as mod
from xnn.sqmnn.common.constants import EV_TO_KCAL
from xnn.sqmnn.models import PM6
from xnn.trfnn.models.et import EquivariantTransformer

HERE = Path(__file__).resolve().parent
WATER = ([8, 1, 1], [[0.0, 0.0, 0.117], [0.0, 0.757, -0.469], [0.0, -0.757, -0.469]])
AMMONIUM = ([7, 1, 1, 1, 1], [[0.0, 0.0, 0.0], [0.59, 0.59, 0.59], [-0.59, -0.59, 0.59], [-0.59, 0.59, -0.59],
                              [0.59, -0.59, -0.59]])
BROMOMETHANE = ([6, 35, 1, 1, 1], [[0.0, 0.0, 0.0], [0.0, 0.0, 1.94], [1.03, 0.0, -0.36], [-0.51, 0.89, -0.36],
                                   [-0.51, -0.89, -0.36]])


@pytest.fixture(autouse=True)
def _f64():
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(prev)


def _correction(seed=0, **kw):
    torch.manual_seed(seed)
    options = dict(n_features=16, n_interactions=2, n_rbf=8, num_heads=2, trainable_rbf=True,
                   n_elements=max(mod.ELEMENTS) + 1, species=mod.ELEMENTS)
    options.update(kw)
    model = EquivariantTransformer(**options)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if not name.startswith("atom_ref"):
                p.add_(0.1 * torch.randn_like(p))
    return model.eval()


def _graph(structure, cutoff, charge=0.0, dtype=torch.float64):
    z, pos = structure
    s = {"pos": torch.tensor(np.asarray(pos), dtype=dtype), "atomic_numbers": np.asarray(z),
         "total_charge": float(charge)}
    return structure_to_graph(s, cutoff)


def test_energy_is_the_sum_of_pm6_d3_and_the_correction():
    """The energy and heat of formation are PM6 plus D3 plus the correction."""
    correction = _correction()
    model = PM6ML(correction).eval()
    for structure, charge in ((WATER, 0.0), (AMMONIUM, 1.0)):
        g = _graph(structure, model.cutoff, charge)
        out = model(g)
        e_pm6 = PM6()(g)["energy"]
        e_d3 = D3Dispersion(None, **mod.D3_PARAMETERS)(g)["energy"]
        e_ml = correction(_graph(structure, correction.cutoff, charge))["energy"]
        torch.testing.assert_close(out["energy_pm6"], e_pm6, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(out["energy_disp"], e_d3, rtol=1e-12, atol=1e-14)
        torch.testing.assert_close(out["energy_ml"], e_ml, rtol=1e-12, atol=1e-14)
        torch.testing.assert_close(out["energy"], e_pm6 + e_d3 + e_ml, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(out["heat_of_formation"], out["energy"] * EV_TO_KCAL, rtol=1e-12, atol=1e-10)
        torch.testing.assert_close(out["node_energy"].sum(), out["energy"].sum(), rtol=1e-12, atol=1e-12)
        assert out["energy_3body"].abs().sum() > 0 and "charges" in out
    scaled = PM6ML(correction, correction_scale=0.25).eval()(_graph(AMMONIUM, model.cutoff, 1.0))
    e_ml = correction(_graph(AMMONIUM, correction.cutoff, 1.0))["energy"]
    torch.testing.assert_close(scaled["energy_ml"], 0.25 * e_ml, rtol=1e-12, atol=1e-14)


def test_forces_match_finite_differences():
    """The gradient of the PM6-ML energy agrees with central differences."""
    model = PM6ML(_correction(1)).eval()
    z, pos = AMMONIUM
    # off the tetrahedral point, where the norm of the central atom's vector features has a kink
    pos = np.asarray(pos) + 0.02 * np.sin(np.arange(15.0)).reshape(5, 3)

    def energy(p):
        return model(_graph((z, p), model.cutoff, 1.0))["energy"].sum()

    g = _graph((z, pos), model.cutoff, 1.0)
    g.pos.requires_grad_(True)
    (grad,) = torch.autograd.grad(model(g)["energy"].sum(), g.pos)
    h = 1e-4
    for i, k in ((0, 0), (1, 2), (3, 1)):
        plus, minus = pos.copy(), pos.copy()
        plus[i, k] += h
        minus[i, k] -= h
        fd = (energy(plus) - energy(minus)) / (2 * h)
        assert abs(float(grad[i, k]) - float(fd)) < 2e-6


def test_unsupported_element():
    """Elements outside the correction raise."""
    model = PM6ML(_correction()).eval()
    silane = ([14, 1, 1, 1, 1], [[0, 0, 0], [0.85, 0.85, 0.85], [-0.85, -0.85, 0.85], [-0.85, 0.85, -0.85],
                                 [0.85, -0.85, -0.85]])
    with pytest.raises(ValueError, match="Z = \\[14\\]"):
        model(_graph(silane, model.cutoff))


def test_periodic_cell_is_refused():
    """A structure with a periodic cell raises: the correction has no lattice sums."""
    model = PM6ML(_correction()).eval()
    z, pos = WATER
    s = {"pos": torch.tensor(np.asarray(pos)), "atomic_numbers": np.asarray(z), "total_charge": 0.0,
         "cell": torch.eye(3, dtype=torch.float64) * 12.0, "pbc": torch.ones(3, dtype=torch.bool)}
    with pytest.raises(ValueError, match="periodic cells are not supported"):
        model(structure_to_graph(s, model.cutoff))


def test_float32_cast_keeps_pm6_in_float64():
    """A float32 model casts the correction and D3 but keeps PM6's tables exact."""
    model = PM6ML(_correction()).eval()
    table = model.pm6.element_table.clone()
    model = model.float()
    assert model.pm6.element_table.dtype == torch.float64
    assert torch.equal(model.pm6.element_table, table)
    assert model.correction.embedding.weight.dtype == torch.float32
    assert model.d3.c6ref.dtype == torch.float32
    out = model(_graph(WATER, model.cutoff, dtype=torch.float32))
    ref = PM6ML(_correction()).eval()(_graph(WATER, model.cutoff))
    torch.testing.assert_close(out["energy"], ref["energy"], rtol=1e-6, atol=1e-6)
    trained = PM6ML(_correction(), PM6(trainable=["BETAS"]))
    betas = trained.pm6.params["BETAS"].detach().clone()
    trained = trained.float()
    assert trained.pm6.params["BETAS"].dtype == torch.float64 and torch.equal(trained.pm6.params["BETAS"], betas)


def test_force_output_serves_a_float32_model_with_trainable_pm6():
    """Trainable PM6 parameters stay float64, yet the wrapper serves a float32 model in float32."""
    ref_model = PM6ML(_correction(), PM6(trainable=["BETAS"])).eval()
    ref = ForceStressOutput(ref_model)(_graph(WATER, ref_model.cutoff))
    model = ForceStressOutput(PM6ML(_correction(), PM6(trainable=["BETAS"])).eval().float())
    assert model._model_dtype() == torch.float32
    out = model(_graph(WATER, ref_model.cutoff, dtype=torch.float32))
    assert out["forces"].dtype == torch.float32
    torch.testing.assert_close(out["energy"], ref["energy"], rtol=1e-6, atol=1e-5)
    torch.testing.assert_close(out["forces"].double(), ref["forces"], rtol=1e-4, atol=1e-4)


def test_default_correction_has_the_published_architecture():
    """Without a correction the model builds the published (untrained) architecture."""
    model = PM6ML()
    c = model.correction
    assert (c.n_features, c.n_interactions, c.num_heads, c.rbf.n_rbf, c.cutoff) == (128, 6, 8, 64, 5.0)
    assert isinstance(c.rbf.means, torch.nn.Parameter) and model.elements == mod.ELEMENTS
    assert model.cutoff == pytest.approx(model.d3.cutoff)
    assert float(model.d3.s8) == 0.3908 and float(model.d3.s9) == 1.0


def _upstream_checkpoint(net, dest, new_format=False, **hp_changes):
    """A TorchMD-Net Lightning checkpoint holding the weights of ``net`` (an xnn ET)."""
    sd = net.state_dict()
    out = {"model.mean": torch.zeros(1), "model.std": torch.ones(1),
           "model.representation_model.distance.box": torch.zeros(3, 3)}
    n_types = 28
    for key, value in sd.items():
        if key in ("energy_scale", "energy_shift", "atom_ref.weight"):
            continue
        if key.startswith("readout."):
            continue
        if key in ("embedding.weight", "neighbor_embedding.embedding.weight"):
            rows = value.new_zeros((n_types, value.shape[1]))
            for z, t in mod.ATOM_TYPES.items():
                rows[t] = value[z]
            value = rows
        name = key.replace("rbf.", "distance_expansion.").replace("layers.", "attention_layers.")
        out[f"model.representation_model.{name}"] = value
    for i, block in enumerate(net.readout.blocks):
        w = block.lin_v.weight
        out[f"model.output_model.output_network.{i}.vec1_proj.weight"] = w[:block.n_norm]
        out[f"model.output_model.output_network.{i}.vec2_proj.weight"] = w[block.n_norm:]
        for j in (0, 2):
            mid = f"update_net.layers.{j}" if new_format else f"update_net.{j}"
            for kind in ("weight", "bias"):
                out[f"model.output_model.output_network.{i}.{mid}.{kind}"] = getattr(block.net[j], kind)
    hp = {"model": "equivariant-transformer", "output_model": "Scalar", "prior_model": None, "charge": False,
          "spin": False, "embedding_dimension": net.n_features, "num_layers": net.n_interactions,
          "num_rbf": net.rbf.n_rbf, "cutoff_lower": 0.0, "cutoff_upper": net.cutoff,
          "num_heads": net.num_heads, "rbf_type": "expnorm", "trainable_rbf": True, "activation": "silu",
          "attn_activation": "silu", "neighbor_embedding": True, "distance_influence": "both",
          "vector_cutoff": True, "max_z": n_types}
    hp.update(hp_changes)
    torch.save({"hyper_parameters": hp, "state_dict": {k: v.detach().clone() for k, v in out.items()}}, dest)
    return dest


@pytest.mark.parametrize("new_format", [False, True])
def test_checkpoint_conversion(tmp_path, new_format):
    """A TorchMD-Net checkpoint converts to the same correction."""
    original = _correction(2)
    path = _upstream_checkpoint(original, tmp_path / "c.ckpt", new_format)
    converted = mod.correction_from_checkpoint(path)
    assert tuple(converted.species) == mod.ELEMENTS
    for structure in (WATER, BROMOMETHANE):
        a = original(_graph(structure, original.cutoff))["energy"]
        b = converted(_graph(structure, converted.cutoff))["energy"]
        torch.testing.assert_close(b, a, rtol=1e-12, atol=1e-14)


def test_checkpoint_conversion_errors(tmp_path):
    """Checkpoints that are not PM6-ML corrections are refused."""
    original = _correction(3)
    for change, error in (({"model": "tensornet"}, ValueError), ({"output_model": "Dipole"}, ValueError),
                          ({"charge": True}, ValueError), ({"cutoff_lower": 0.5}, ValueError),
                          ({"num_rbf": 9}, ValueError)):
        path = _upstream_checkpoint(original, tmp_path / "x.ckpt", **change)
        with pytest.raises(error):
            mod.correction_from_checkpoint(path)
    path = _upstream_checkpoint(original, tmp_path / "m.ckpt")
    ckpt = torch.load(path, weights_only=True)
    ckpt["state_dict"]["model.mean"] = torch.ones(1)
    torch.save(ckpt, path)
    with pytest.raises(ValueError, match="mean"):
        mod.correction_from_checkpoint(path)
    ckpt["state_dict"]["model.mean"] = torch.zeros(1)
    ckpt["state_dict"]["model.extra_head.weight"] = torch.zeros(2)
    torch.save(ckpt, path)
    with pytest.raises(KeyError, match="extra_head"):
        mod.correction_from_checkpoint(path)
    del ckpt["state_dict"]["model.extra_head.weight"]
    ckpt["state_dict"]["model.representation_model.gate.weight"] = torch.zeros(2)
    torch.save(ckpt, path)
    with pytest.raises(KeyError, match="without an xnn counterpart"):
        mod.correction_from_checkpoint(path)


def test_hub_format_converts_and_rebuilds(tmp_path):
    """The hub's pm6ml format converts a checkpoint into a model its config rebuilds."""
    path = _upstream_checkpoint(_correction(4), tmp_path / "c.ckpt")
    fmt = get_format("pm6ml")
    assert fmt.detect(path) and not fmt.detect(tmp_path / "missing.ckpt")
    model, cfg = fmt.convert(path, None)
    assert isinstance(model, PM6ML) and cfg.name == "pm6_ml" and model.model.scale == mod.KJ_MOL_TO_EV
    rebuilt = build_model(cfg)
    rebuilt.load_state_dict(model.state_dict())
    g = _graph(WATER, model.cutoff)
    torch.testing.assert_close(rebuilt.eval()(g)["energy"], model.eval()(g)["energy"].double(), rtol=1e-6,
                               atol=1e-6)


def test_from_config_and_ignored_options():
    """Nested PM6 and D3 options reach their terms; unknown ones warn."""
    cfg = ModelConfig(name="pm6_ml", cutoff=4.0, n_features=16, n_interactions=1, n_rbf=8,
                      extra={"num_heads": 2, "pm6": {"max_iter": 200, "scf_stability": True, "bogus": 1},
                             "d3": {"s9": 0.0, "wrong": 2}, "correction_scale": 0.5})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = build_model(cfg)
    messages = [str(w.message) for w in caught if issubclass(w.category, IgnoredOptionWarning)]
    assert any("bogus" in m for m in messages) and any("wrong" in m for m in messages)
    assert isinstance(model, PM6ML) and model.pm6.max_iter == 200 and float(model.d3.s9) == 0.0
    assert model.pm6.scf_stability
    assert model.model.scale == 0.5
    assert model.correction.cutoff == 4.0 and model.correction.n_features == 16
    assert isinstance(model.correction.rbf.means, torch.nn.Parameter) and model.elements == mod.ELEMENTS


def test_model_config_file():
    """The shipped config builds the published architecture with the paper's D3 parameters."""
    import yaml

    from xnn.common.config.loaders import from_dict
    cfg = from_dict({"model": yaml.safe_load((HERE.parents[1] / "configs" / "model" / "pm6_ml.yaml").read_text())})
    model = build_model(cfg.model)
    assert isinstance(model, PM6ML) and model.correction.n_features == 128 and model.correction.rbf.n_rbf == 64
    assert model.model.scale == pytest.approx(mod.KJ_MOL_TO_EV, rel=1e-15)
    for key, value in mod.D3_PARAMETERS.items():
        if key != "damping":
            assert float(getattr(model.d3, key)) == value


def test_ase_calculator_and_saved_model(tmp_path):
    """The model runs as an ASE calculator of a charged molecule, and a saved model loads back."""
    from ase import Atoms

    from xnn.common.config import from_dict
    from xnn.common.deploy import XNNCalculator
    from xnn.common.models import ForceStressOutput, from_pretrained, save_pretrained

    cfg = from_dict({"model": {"name": "pm6_ml", "cutoff": 4.0, "n_features": 16, "n_interactions": 1, "n_rbf": 8,
                               "extra": {"num_heads": 2, "correction_scale": 0.5}}})
    model = build_model(cfg.model).eval()
    z, pos = AMMONIUM
    atoms = Atoms(numbers=z, positions=pos, info={"charge": 1})
    atoms.calc = XNNCalculator(ForceStressOutput(model).eval(), cutoff=model.cutoff)
    out = ForceStressOutput(model)(_graph(AMMONIUM, model.cutoff, 1.0))
    assert abs(atoms.get_potential_energy() - float(out["energy"][0])) < 1e-8
    assert np.allclose(atoms.get_forces(), out["forces"].detach().numpy(), atol=1e-8)
    loaded = from_pretrained(save_pretrained(model, tmp_path / "pm6ml", config=cfg), wrap=False)
    assert loaded.model.scale == 0.5
    energy = float(loaded.eval()(_graph(AMMONIUM, model.cutoff, 1.0))["energy"][0])
    assert energy == pytest.approx(float(out["energy"][0]), abs=1e-9)


def test_force_loss_parameter_gradients_match_finite_differences():
    """A force-loss training step gives the gradients of the correction's and PM6's parameters."""
    model = PM6ML(_correction(5), PM6(trainable=["BETAS"], reuse_density=False)).train()
    z, pos = AMMONIUM
    pos = np.asarray(pos) + 0.03 * np.cos(np.arange(15.0)).reshape(5, 3)

    def loss(create_graph=False):
        g = _graph((z, pos), model.cutoff, 1.0)
        g.pos.requires_grad_(True)
        e = model(g)["energy"].sum()
        (grad,) = torch.autograd.grad(e, g.pos, create_graph=create_graph)
        return e + (grad * grad).sum()

    model.zero_grad()
    loss(create_graph=True).backward()
    weight = model.correction.layers[0].q_proj.weight
    betas = model.pm6.params["BETAS"]
    h = 1e-5
    for param, index in ((weight, (1, 2)), (betas, (1,))):
        analytic = float(param.grad[index])
        with torch.no_grad():
            param[index] += h
        plus = float(loss())
        with torch.no_grad():
            param[index] -= 2 * h
        minus = float(loss())
        with torch.no_grad():
            param[index] += h
        assert analytic == pytest.approx((plus - minus) / (2 * h), rel=1e-5, abs=1e-8)


def test_torchscript_export_matches_eager(tmp_path):
    """The exported TorchScript potential gives the eager model's energy, forces and charges of a charged
    molecule, in float64 and float32."""
    from xnn.common.deploy import export_torchscript_potential
    from xnn.common.models import ForceStressOutput

    z, pos = AMMONIUM
    pos = np.asarray(pos) + 0.02 * np.sin(np.arange(15.0)).reshape(5, 3)
    model = PM6ML(_correction(7), PM6(reuse_density=False)).eval()
    eager = ForceStressOutput(model).eval()
    path = export_torchscript_potential(model, cutoff=model.cutoff, path=str(tmp_path / "m.pt"), total_charge=1.0)
    scripted = torch.jit.load(path)
    with torch.jit.optimized_execution(False):
        for step in range(2):
            p = torch.tensor(pos + 0.01 * step)
            out = scripted(p, torch.tensor(z))
            ref = eager(_graph((z, p.numpy()), model.cutoff, 1.0))
            assert abs(float(out["energy"]) - float(ref["energy"].sum())) < 1e-9
            assert torch.allclose(out["forces"], ref["forces"], atol=1e-8, rtol=0.0)
            assert torch.allclose(out["charges"], ref["charges"], atol=1e-8, rtol=0.0)
        single = PM6ML(_correction(7), PM6(reuse_density=False)).float().eval()
        path32 = export_torchscript_potential(single, cutoff=single.cutoff, path=str(tmp_path / "m32.pt"),
                                              total_charge=1.0)
        out32 = torch.jit.load(path32)(torch.tensor(pos + 0.01, dtype=torch.float32), torch.tensor(z))
        assert out32["forces"].dtype == torch.float32
        assert abs(float(out32["energy"]) - float(ref["energy"].sum())) < 1e-4
        assert torch.allclose(out32["forces"].double(), ref["forces"], atol=1e-4, rtol=0.0)
    # the core run eagerly (the lines TorchScript hides from coverage)
    core = model.model.export_core()
    g = _graph((z, pos), model.correction.cutoff, 1.0)
    args = (g.edge_index, g.edge_vectors(), g.pos, torch.zeros((3, 3)), torch.zeros(3, dtype=torch.bool), 1.0, 1.0)
    features, node_energy, charges = core.node_features_energy_charges(torch.tensor(z), *args)
    inner = model.model(g)
    assert features.shape == inner["node_features"].shape
    torch.testing.assert_close(node_energy, inner["node_energy"].detach(), rtol=0.0, atol=1e-10)
    torch.testing.assert_close(charges, inner["charges"].detach(), rtol=0.0, atol=1e-8)
    for bad in (14, 60):
        with pytest.raises(ValueError, match="does not cover"):
            core.node_features_energy_charges(torch.tensor([bad, 1, 1, 1, 1]), *args)


def test_mdi_engine_serves_a_charged_molecule():
    """The MDI engine passes the net charge to PM6 and returns the model's energy and forces."""
    from xnn.common.deploy.mdi_engine import BOHR_TO_ANGSTROM, HARTREE_TO_EV, MDIEngine
    from xnn.common.models import ForceStressOutput

    model = ForceStressOutput(PM6ML(_correction(6))).eval()
    z, pos = AMMONIUM
    engine = MDIEngine(model, cutoff=model.model.cutoff, total_charge=1.0)
    engine.natoms = 5
    engine.atomic_numbers = np.asarray(z)
    engine.coords_bohr = np.asarray(pos) / BOHR_TO_ANGSTROM
    engine.calculate()
    out = model(_graph(AMMONIUM, model.model.cutoff, 1.0))
    assert engine.energy * HARTREE_TO_EV == pytest.approx(float(out["energy"][0]), abs=1e-9)
    forces = out["forces"].detach().numpy() / (HARTREE_TO_EV / BOHR_TO_ANGSTROM)
    assert np.allclose(engine.forces, forces, atol=1e-10)


@pytest.mark.skipif(not os.environ.get("PM6ML_CHECKPOINT"), reason="set PM6ML_CHECKPOINT to a published checkpoint")
@pytest.mark.parametrize("dtype,tol", [(torch.float64, 1e-12), (torch.float32, 2e-5)])
def test_fidelity_vs_torchmdnet(dtype, tol):
    """The converted correction reproduces TorchMD-Net on the published checkpoint."""
    pytest.importorskip("torchmdnet")
    from pm6ml_fidelity import compare
    for name, (de, df) in compare(os.environ["PM6ML_CHECKPOINT"], dtype).items():
        assert de < tol and df < tol, (name, de, df)


@pytest.mark.skipif(not (os.environ.get("PM6ML_CHECKPOINT") and os.environ.get("XNN_MOPAC_ML")),
                    reason="set PM6ML_CHECKPOINT and XNN_MOPAC_ML (the MOPAC-ML executable)")
def test_fidelity_vs_mopac_ml():
    """PM6-ML reproduces the heats of formation and gradients of the MOPAC-ML program."""
    from pm6ml_fidelity import compare_mopac_ml
    for nomm in (False, True):
        for name, (_, d_hof, d_grad) in compare_mopac_ml(os.environ["XNN_MOPAC_ML"], os.environ["PM6ML_CHECKPOINT"],
                                                         nomm).items():
            assert abs(d_hof) < 2e-5 and d_grad < 5e-4, (name, nomm, d_hof, d_grad)
