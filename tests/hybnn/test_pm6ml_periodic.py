"""PM6-ML on periodic cells at the Gamma point: PM6 with its lattice sums, D3 and the correction over the periodic
images within their cutoffs.

The energy of a cell is the sum of the three parts, the correction and D3 see the images within their cutoffs and
nothing beyond, both are extensive over supercells, forces and stress are derivatives of the energy, lattice
translations change nothing, a batch may mix molecules and cells, a stress loss reaches every parameter, and the
MDI engine serves a cell.
"""
import numpy as np
import pytest
import torch

from xnn.common.data import collate, structure_to_graph
from xnn.common.models import ForceStressOutput
from xnn.common.models.d3 import D3Dispersion
from xnn.hybnn.models import PM6ML
from xnn.hybnn.models import pm6ml as mod
from xnn.sqmnn.common.constants import EV_TO_KCAL
from xnn.sqmnn.models import PM6
from xnn.trfnn.models.et import EquivariantTransformer

WATER = (np.array([[0.0, 0.0, 0.12], [0.0, 0.76, -0.47], [0.05, -0.75, -0.49]]), [8, 1, 1])
# two waters above each other
DIMER = (np.vstack([WATER[0], WATER[0] + np.array([0.4, 0.3, 2.9])]), WATER[1] * 2)
CELL = np.array([[6.2, 0.0, 0.0], [0.4, 6.6, 0.0], [-0.3, 0.5, 7.1]])
# a cell in which every atom sees its own images within the correction's cutoff
SMALL = np.array([[4.1, 0.0, 0.0], [0.3, 4.4, 0.0], [-0.2, 0.4, 4.7]])
LATTICE = dict(lattice_cutoff=9.0)
TIGHT = dict(reuse_density=False, tol_density=1e-11, tol_energy=1e-13)
# shorter D3 ranges (Angstrom) keep the many evaluations of the derivative checks quick; the switches make the
# energy continuous where pairs cross the pair and three-body cutoffs, and the hard cutoff of the coordination
# number (a step of 1e-7 per pair) holds no pair of these cells within the strain steps
SHORT_D3 = dict(cutoff_pair=15.0, cutoff_triple=10.0, cutoff_cn=20.0, switch_width_pair=1.0,
                switch_width_triple=1.0)


@pytest.fixture(autouse=True)
def _f64():
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(prev)


def _correction(seed=0):
    torch.manual_seed(seed)
    model = EquivariantTransformer(n_features=16, n_interactions=2, n_rbf=8, num_heads=2, trainable_rbf=True,
                                   n_elements=max(mod.ELEMENTS) + 1, species=mod.ELEMENTS)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if not name.startswith("atom_ref"):
                p.add_(0.1 * torch.randn_like(p))
    return model.eval()


def _model(seed=0, pm6=None, **d3):
    return PM6ML(_correction(seed), pm6 if pm6 is not None else PM6(**LATTICE, **TIGHT), **d3).eval()


def _structure(pos, z, cell, cutoff, dtype=torch.float64):
    s = {"pos": torch.as_tensor(np.asarray(pos), dtype=dtype), "atomic_numbers": np.asarray(z), "total_charge": 0.0}
    if cell is not None:
        s["cell"] = torch.as_tensor(np.asarray(cell, dtype=float), dtype=dtype)
        s["pbc"] = torch.tensor([True, True, True])
    return structure_to_graph(s, cutoff)


def _graph(pos, z, cell, cutoff, dtype=torch.float64):
    return collate([_structure(pos, z, cell, cutoff, dtype)])


def _energy(model, pos, z, cell) -> float:
    with torch.no_grad():
        return float(model(_graph(pos, z, cell, model.cutoff))["energy"][0])


@pytest.mark.parametrize("structure, cell", [(DIMER, CELL), (WATER, SMALL)], ids=["dimer", "small"])
def test_cell_energy_is_the_sum_of_pm6_d3_and_the_correction(structure, cell):
    """The energy of a cell is PM6 with its lattice sums plus D3 and the correction over the images."""
    pos, z = structure
    model = _model(**SHORT_D3)
    g = _graph(pos, z, cell, model.cutoff)
    out = model(g)
    e_pm6 = PM6(**LATTICE, **TIGHT)(g)["energy"]
    e_d3 = D3Dispersion(None, **mod.D3_PARAMETERS, **SHORT_D3)(g)["energy"]
    e_ml = model.correction(_graph(pos, z, cell, model.correction.cutoff))["energy"]
    torch.testing.assert_close(out["energy_pm6"], e_pm6, rtol=1e-10, atol=1e-9)
    torch.testing.assert_close(out["energy_disp"], e_d3, rtol=1e-12, atol=1e-14)
    torch.testing.assert_close(out["energy_ml"], e_ml, rtol=1e-12, atol=1e-14)
    torch.testing.assert_close(out["energy"], out["energy_pm6"] + e_d3 + e_ml, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(out["heat_of_formation"], out["energy"] * EV_TO_KCAL, rtol=1e-12, atol=1e-10)
    torch.testing.assert_close(out["node_energy"].sum(), out["energy"].sum(), rtol=1e-12, atol=1e-12)
    # the images change the correction and D3
    molecule = _graph(pos, z, None, model.cutoff)
    assert abs(float(out["energy_ml"] - model.correction(molecule)["energy"])) > 1e-4
    assert abs(float(out["energy_disp"] - D3Dispersion(None, **mod.D3_PARAMETERS, **SHORT_D3)(molecule)["energy"])) \
        > 1e-4


def test_cell_beyond_every_range_gives_the_molecular_correction_and_dispersion():
    """In a cell wider than the D3 and correction ranges, the correction and D3 are those of the molecule."""
    pos, z = DIMER
    model = _model(pm6=PM6(**TIGHT))
    cell = np.diag([45.0, 46.0, 47.0])
    out = model(_graph(pos, z, cell, model.cutoff))
    mol = model(_graph(pos, z, None, model.cutoff))
    torch.testing.assert_close(out["energy_ml"], mol["energy_ml"], rtol=1e-12, atol=1e-14)
    torch.testing.assert_close(out["energy_disp"], mol["energy_disp"], rtol=1e-12, atol=1e-14)


def test_correction_and_dispersion_are_extensive_over_supercells():
    """A supercell of two cells has twice the correction and twice the dispersion energy of the cell."""
    pos, z = DIMER
    correction = _correction(2)
    d3 = D3Dispersion(None, **mod.D3_PARAMETERS, **SHORT_D3)
    super_pos = np.vstack([pos, pos + CELL[0]])
    super_cell = CELL * np.array([[2.0], [1.0], [1.0]])
    for term, cutoff in ((correction, correction.cutoff), (d3, d3.cutoff)):
        one = term(_graph(pos, z, CELL, cutoff))["energy"]
        two = term(_graph(super_pos, z * 2, super_cell, cutoff))["energy"]
        torch.testing.assert_close(two, 2.0 * one, rtol=1e-11, atol=1e-13)


def test_forces_and_stress_are_derivatives_of_the_energy():
    """Forces are the negative position gradient of the cell's energy, the stress its symmetric-strain
    derivative per volume."""
    pos, z = DIMER
    pos = pos + np.array([1.3, 2.1, 0.7])
    model = _model(3, **SHORT_D3)
    out = ForceStressOutput(model, compute_stress=True)(_graph(pos, z, CELL, model.cutoff))
    forces = out["forces"].detach().numpy()
    virial = out["stress"][0].detach().numpy() * abs(np.linalg.det(CELL))
    assert np.allclose(virial, virial.T, atol=1e-10)
    h = 1e-4
    for atom, c in ((0, 0), (2, 1), (4, 2)):
        e = []
        for s in (1, -1):
            p = pos.copy()
            p[atom, c] += s * h
            e.append(_energy(model, p, z, CELL))
        assert forces[atom, c] == pytest.approx(-(e[0] - e[1]) / (2 * h), abs=2e-6)
    for i, j in ((0, 0), (2, 2), (0, 1), (1, 2)):
        e = []
        for s in (1, -1):
            strain = np.zeros((3, 3))
            strain[i, j] += 0.5 * s * h
            strain[j, i] += 0.5 * s * h
            e.append(_energy(model, pos + pos @ strain, z, CELL + CELL @ strain))
        assert virial[i, j] == pytest.approx((e[0] - e[1]) / (2 * h), abs=1e-5)


def test_lattice_translations_leave_the_energy():
    """Moving every atom together, or single atoms by lattice vectors, changes neither energy nor forces."""
    pos, z = DIMER
    model = ForceStressOutput(_model(4, **SHORT_D3))
    ref = model(_graph(pos, z, CELL, model.model.cutoff))
    moved = pos + np.array([0.37, -0.21, 0.55])
    moved[1] += CELL[0]
    moved[4] -= CELL[1] - CELL[2]
    out = model(_graph(moved, z, CELL, model.model.cutoff))
    torch.testing.assert_close(out["energy"], ref["energy"], rtol=1e-11, atol=1e-9)
    torch.testing.assert_close(out["forces"], ref["forces"], rtol=1e-7, atol=1e-7)


def test_batch_mixes_molecules_and_cells():
    """A batch of a molecule and a cell gives each structure's own energy and forces."""
    model = ForceStressOutput(_model(5, **SHORT_D3))
    cutoff = model.model.cutoff
    mol = _structure(*WATER, None, cutoff)
    cell = _structure(*DIMER, CELL, cutoff)
    both = model(collate([mol, cell]))
    alone = [model(collate([s])) for s in (mol, cell)]
    torch.testing.assert_close(both["energy"], torch.cat([a["energy"] for a in alone]), rtol=1e-11, atol=1e-9)
    torch.testing.assert_close(both["forces"], torch.cat([a["forces"] for a in alone]), rtol=1e-7, atol=1e-7)


def test_stress_loss_gradients_match_finite_differences():
    """An energy and stress loss on a cell reaches the correction and a trained PM6 parameter, with the gradients
    of its finite differences."""
    pos, z = DIMER
    model = _model(6, pm6=PM6(trainable=("ZS",), **LATTICE, **TIGHT), **SHORT_D3)
    wrapped = ForceStressOutput(model, compute_stress=True).train()
    g = _graph(pos, z, CELL, model.cutoff)

    def loss():
        out = wrapped(g)
        return out["energy"].sum() + 100.0 * (out["stress"] ** 2).sum()

    params = {"correction": next(model.correction.readout.parameters()), "pm6": model.pm6.params["ZS"]}
    grads = torch.autograd.grad(loss(), list(params.values()))
    h = 1e-5
    for (name, p), grad in zip(params.items(), grads):
        assert torch.isfinite(grad).all() and float(grad.abs().max()) > 0, name
        index = tuple(int(k) for k in torch.nonzero(grad.abs() == grad.abs().max())[0])
        values = []
        for s in (1, -1):
            with torch.no_grad():
                p[index] += s * h
            values.append(float(loss()))
            with torch.no_grad():
                p[index] -= s * h
        fd = (values[0] - values[1]) / (2 * h)
        assert float(grad[index]) == pytest.approx(fd, rel=1e-4, abs=1e-6), name


def test_mdi_engine_serves_a_cell():
    """The MDI engine evaluates a PM6-ML cell: the model's energy, forces and stress (pressure sign) in atomic
    units."""
    from xnn.common.deploy.mdi_engine import BOHR_TO_ANGSTROM, HARTREE_TO_EV, MDIEngine

    pos, z = DIMER
    model = ForceStressOutput(_model(7, **SHORT_D3), compute_stress=True).eval()
    engine = MDIEngine(model, cutoff=model.model.cutoff)
    engine.natoms = len(z)
    engine.atomic_numbers = np.asarray(z)
    engine.coords_bohr = np.asarray(pos) / BOHR_TO_ANGSTROM
    engine.cell_bohr = CELL / BOHR_TO_ANGSTROM
    engine.calculate()
    out = model(_graph(pos, z, CELL, model.model.cutoff))
    assert engine.energy * HARTREE_TO_EV == pytest.approx(float(out["energy"][0]), abs=1e-9)
    forces = out["forces"].detach().numpy() / (HARTREE_TO_EV / BOHR_TO_ANGSTROM)
    assert np.allclose(engine.forces, forces, atol=1e-10)
    stress = -out["stress"][0].detach().numpy() / (HARTREE_TO_EV / BOHR_TO_ANGSTROM ** 3)
    assert engine.stress is not None and np.allclose(engine.stress, stress, atol=1e-12)
