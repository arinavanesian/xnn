"""Periodic cells of the NDDO methods (PM3, PM6, PM6-ORG, PM7) at the Gamma point.

The image sums of :mod:`xnn.sqmnn.models.periodic` are checked through the models: a cell larger than the range
of the sums gives the molecule unless the method has a form of its own for cells with three periodic axes, forces
and stress are the derivatives of the energy, the energy does not change when atoms move by lattice vectors, a
batch may mix molecules and cells, a crystal has one energy per formula unit in every cell, and the parameters
receive gradients.
"""
import itertools
import math

import numpy as np
import pytest
import torch

import sqmnn_mopac_periodic_fidelity as stored
from xnn.common.data import collate, structure_to_graph
from xnn.common.models import ForceStressOutput
from xnn.common.models.base import set_pure_float32
from xnn.sqmnn.models import PM3, PM6, PM6ORG, PM7, periodic, scf

WATER = (np.array([[0.0, 0.0, 0.12], [0.0, 0.76, -0.47], [0.05, -0.75, -0.49]]), [8, 1, 1])
FORMALDEHYDE = (np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.21], [0.94, 0.0, -0.54], [-0.94, 0.0, -0.54]]),
                [6, 8, 1, 1])
ACETYLENE = (np.array([[0.02, 0.0, -1.695], [0.0, 0.0, -0.635], [0.0, 0.01, 0.635], [0.0, 0.0, 1.695]]),
             [1, 6, 6, 1])
# two waters above each other
DIMER = (np.vstack([WATER[0], WATER[0] + np.array([0.4, 0.3, 2.9])]), WATER[1] * 2)
# a skewed cell smaller than the range of the sums below
CELL = np.array([[6.2, 0.0, 0.0], [0.4, 6.6, 0.0], [-0.3, 0.5, 7.1]])
CUTOFF = 9.0
TIGHT = dict(corrections=False, reuse_density=False, tol_density=1e-11, tol_energy=1e-13)
EPS = float(torch.finfo(torch.float32).eps)


@pytest.fixture(autouse=True)
def _f64():
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(prev)


def _structure(pos, z, cell=None, pbc=None, dtype=torch.float64):
    s = {"pos": torch.as_tensor(np.asarray(pos), dtype=dtype), "atomic_numbers": np.asarray(z), "total_charge": 0.0}
    if cell is not None:
        s["cell"] = torch.as_tensor(np.asarray(cell, dtype=float), dtype=dtype)
        s["pbc"] = torch.tensor([True, True, True] if pbc is None else pbc)
    return structure_to_graph(s, 0.1)


def _graph(pos, z, cell=None, pbc=None, dtype=torch.float64):
    return collate([_structure(pos, z, cell, pbc, dtype)])


def _energy(model, pos, z, cell=None, pbc=None) -> float:
    with torch.no_grad():
        return float(model(_graph(pos, z, cell, pbc))["energy"][0])


def test_image_translations_cover_the_reach():
    """Every lattice vector within the reach is listed, along the periodic axes only."""
    cell = torch.tensor([[3.1, 0.0, 0.0], [2.4, 2.9, 0.0], [0.0, 0.0, 0.0]])
    pbc = torch.tensor([True, True, False])
    reach = 7.5
    listed = {tuple(n) for n in periodic.image_translations(cell, pbc, reach).tolist()}
    assert all(n[2] == 0 for n in listed)
    for n in itertools.product(range(-9, 10), range(-9, 10)):
        length = float((n[0] * cell[0] + n[1] * cell[1]).norm())
        if length <= reach:
            assert (n[0], n[1], 0) in listed


def test_nearest_images_of_a_skewed_cell():
    """The nearest image is the shortest of all translations, also where rounding the fractional separation is
    not."""
    cell = torch.tensor([[[4.0, 0.0, 0.0], [3.4, 2.1, 0.0], [0.3, 1.9, 5.0]]])
    lattice = periodic.Lattice(cell, torch.tensor([[True, True, True]]), 10.0)
    gen = torch.Generator().manual_seed(3)
    vec = (torch.rand(40, 3, generator=gen) - 0.5) * 14.0
    struct = torch.zeros(40, dtype=torch.long)
    n = periodic.nearest_images(vec, struct, lattice)
    found = (vec + n.to(vec.dtype) @ cell[0]).norm(dim=-1)
    every = torch.cartesian_prod(*[torch.arange(-6, 7)] * 3).to(vec.dtype) @ cell[0]
    best = (vec[:, None, :] + every[None]).norm(dim=-1).min(1).values
    assert torch.allclose(found, best, atol=1e-12)
    # no translation along an aperiodic axis, none at all for a molecule
    chain = periodic.Lattice(cell, torch.tensor([[True, False, False]]), 10.0)
    assert bool((periodic.nearest_images(vec, struct, chain)[:, 1:] == 0).all())
    molecule = periodic.Lattice(torch.zeros(1, 3, 3), torch.tensor([[False, False, False]]), 10.0)
    assert bool((periodic.nearest_images(vec, struct, molecule) == 0).all())


def test_image_pairs_of_a_cubic_cell():
    """Two atoms in a cubic cell: the pair's images within the cutoff and one of each two opposite own images."""
    a, cutoff = 4.0, 4.5
    pos = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    lattice = periodic.Lattice(torch.eye(3)[None] * a, torch.tensor([[True, True, True]]), cutoff)
    zero, one = torch.tensor([0]), torch.tensor([1])
    images = periodic.image_pairs(pos, lattice, zero, one, torch.zeros(2, dtype=torch.long))
    pair = ~images.own
    every = torch.cartesian_prod(*[torch.arange(-3, 4)] * 3).to(pos.dtype) * a
    within = int(((pos[1] - pos[0] + every).norm(dim=-1) < cutoff).sum())
    assert int(pair.sum()) == within and int(images.nearest.sum()) == 1
    assert bool((images.shift[images.nearest] == 0).all())
    # the six own images at the cell length, three of them listed per atom
    assert int(images.own.sum()) == 2 * 3
    assert bool((images.atom_a[images.own] == images.atom_b[images.own]).all())


@pytest.mark.parametrize("cls, pbc", [(PM3, [True, True, True]), (PM6, [True, True, True]),
                                      (PM7, [True, True, True]), (PM6ORG, [True, True, False])])
def test_cell_beyond_the_cutoff_is_the_molecule(cls, pbc):
    """No image within the range of the sums: energy, forces and charges of the molecule (PM6-ORG in a layer: its
    form for three periodic axes also acts within a molecule)."""
    pos, z = WATER
    model = ForceStressOutput(cls(lattice_cutoff=CUTOFF, **TIGHT), compute_stress=True)
    ref = model(_graph(pos, z))
    out = model(_graph(pos, z, np.eye(3) * 13.0, pbc))
    assert float(out["energy"][0]) == pytest.approx(float(ref["energy"][0]), abs=1e-9)
    assert torch.allclose(out["forces"], ref["forces"], atol=1e-8)
    assert torch.allclose(out["charges"], ref["charges"], atol=1e-8)
    assert out["stress"].shape == (1, 3, 3) and bool(torch.isfinite(out["stress"]).all())
    # the default range, and a molecule across the faces of the periodic axes
    wide = ForceStressOutput(cls(**TIGHT))
    moved = pos + np.array([[0.0, 0.0, 0.0], [40.0, 0.0, 0.0], [0.0, -40.0, 40.0]]) * np.array(pbc)
    got = wide(_graph(moved, z, np.eye(3) * 40.0, pbc))
    assert float(got["energy"][0]) == pytest.approx(float(ref["energy"][0]), abs=1e-9)
    assert torch.allclose(got["forces"], ref["forces"], atol=1e-8)


@pytest.mark.parametrize("cls, same", [(PM3, False), (PM6, False), (PM6ORG, False), (PM7, True)])
def test_three_periodic_axes_take_the_form_of_the_method(cls, same):
    """Two molecules in a cell wider than the sums: the molecules with one or two periodic axes, and with three
    unless the method has a form of its own for such cells."""
    pos, z = DIMER
    model = cls(**TIGHT)
    ref = _energy(model, pos, z)
    cell = np.eye(3) * 40.0
    assert _energy(model, pos, z, cell, [True, False, False]) == pytest.approx(ref, abs=1e-9)
    assert _energy(model, pos, z, cell, [True, True, False]) == pytest.approx(ref, abs=1e-9)
    change = abs(_energy(model, pos, z, cell) - ref)
    assert change < 1e-9 if same else change > 1e-6


@pytest.mark.parametrize("cls", [PM3, PM7])
def test_images_change_the_energy(cls):
    """A cell smaller than the range of the sums differs from the molecule and converges."""
    pos, z = WATER
    model = cls(lattice_cutoff=CUTOFF, **TIGHT)
    out = model(_graph(pos, z, CELL))
    assert bool(out["scf_converged"].all())
    assert abs(float(out["energy"][0]) - _energy(model, pos, z)) > 1e-4
    assert float(out["node_energy"].sum()) == pytest.approx(float(out["energy"][0]), abs=1e-9)
    assert abs(float(out["charges"].sum())) < 1e-9


@pytest.mark.parametrize("cls, cutoff", [(PM3, CUTOFF), (PM7, CUTOFF), (PM3, periodic.LATTICE_CUTOFF)])
def test_forces_match_finite_differences(cls, cutoff):
    """Forces of a cell are the negative gradient of its energy, also with the default range of the sums."""
    pos, z = WATER
    model = cls(lattice_cutoff=cutoff, **TIGHT)
    forces = ForceStressOutput(model)(_graph(pos, z, CELL))["forces"].detach().numpy()
    h = 1e-4
    for atom, c in ((0, 0), (1, 1), (2, 2)):
        e = []
        for s in (1, -1):
            p = pos.copy()
            p[atom, c] += s * h
            e.append(_energy(model, p, z, CELL))
        assert forces[atom, c] == pytest.approx(-(e[0] - e[1]) / (2 * h), abs=2e-6)


@pytest.mark.parametrize("cls", [PM3, PM7])
def test_stress_matches_strain_finite_differences(cls):
    """The stress of a cell is the derivative of its energy with respect to a symmetric strain, per volume."""
    pos, z = WATER
    pos = pos + np.array([1.3, 2.1, 0.7])
    model = cls(lattice_cutoff=CUTOFF, **TIGHT)
    out = ForceStressOutput(model, compute_stress=True)(_graph(pos, z, CELL))
    virial = out["stress"][0].detach().numpy() * abs(np.linalg.det(CELL))
    assert np.allclose(virial, virial.T, atol=1e-10)
    h = 1e-4
    for i, j in ((0, 0), (2, 2), (0, 1), (1, 2)):
        e = []
        for s in (1, -1):
            strain = np.zeros((3, 3))
            strain[i, j] += 0.5 * s * h
            strain[j, i] += 0.5 * s * h
            e.append(_energy(model, pos + pos @ strain, z, CELL + CELL @ strain))
        assert virial[i, j] == pytest.approx((e[0] - e[1]) / (2 * h), abs=1e-5)


@pytest.mark.parametrize("cls", [PM3, PM7])
def test_translations_and_lattice_vectors_leave_the_energy(cls):
    """Moving every atom together, or single atoms by lattice vectors, changes neither energy nor forces."""
    pos, z = WATER
    model = ForceStressOutput(cls(lattice_cutoff=CUTOFF, **TIGHT))
    ref = model(_graph(pos, z, CELL))
    moved = pos + np.array([0.37, -0.21, 0.55])
    moved[1] += CELL[0]
    moved[2] += CELL[2] - CELL[1]
    out = model(_graph(moved, z, CELL))
    assert float(out["energy"][0]) == pytest.approx(float(ref["energy"][0]), abs=1e-8)
    assert torch.allclose(out["forces"], ref["forces"], atol=1e-7)


def test_batch_of_a_molecule_and_cells():
    """A batch mixing a molecule and cells gives each structure what it gets alone."""
    model = ForceStressOutput(PM3(lattice_cutoff=CUTOFF, **TIGHT), compute_stress=True)
    def parts():
        return [_structure(*FORMALDEHYDE), _structure(*WATER, CELL), _structure(*WATER, np.eye(3) * 6.4)]
    out = model(collate(parts()))
    start = 0
    for i, part in enumerate(parts()):
        alone = model(collate([part]))
        n = int(part.pos.shape[0])
        assert float(out["energy"][i]) == pytest.approx(float(alone["energy"][0]), abs=1e-8)
        assert torch.allclose(out["forces"][start:start + n], alone["forces"], atol=1e-7)
        if i > 0:
            assert torch.allclose(out["stress"][i], alone["stress"][0], atol=1e-9)
        start += n
    assert float(out["stress"][0].abs().max()) == 0.0


@pytest.mark.parametrize("pbc, vacuum", [([True, False, False], [[0.0, 31.0, 0.0], [0.0, 0.0, 31.0]]),
                                         ([True, True, False], [[0.4, 6.6, 0.0], [0.0, 0.0, 31.0]])])
def test_one_and_two_periodic_axes(pbc, vacuum):
    """A chain or a layer of a method without a form for three periodic axes equals the cell with vacuum beyond
    the range of the sums along its other axes, whatever its lattice vectors along them; PM3 has such a form."""
    pos, z = WATER
    model = PM7(lattice_cutoff=CUTOFF, **TIGHT)
    cell = np.array([[6.2, 0.0, 0.0]] + vacuum)
    full = _energy(model, pos, z, cell)
    assert abs(full - _energy(model, pos, z)) > 1e-5
    assert _energy(model, pos, z, cell, pbc) == pytest.approx(full, abs=1e-9)
    # the lattice vectors of the aperiodic axes do not enter
    other = cell.copy()
    other[2] = [1.0, 2.0, 9.0]
    if not pbc[1]:
        other[1] = [0.5, 8.0, -1.0]
    assert _energy(model, pos, z, other, pbc) == pytest.approx(full, abs=1e-9)
    out = ForceStressOutput(model)(_graph(pos, z, other, pbc))
    assert bool(torch.isfinite(out["forces"]).all())
    # a range whose real-space switch (two thirds of it) lies beyond the image pairs of the chain at 6.2 Angstrom:
    # beyond the switch every form takes point-charge values alone
    blended = PM3(lattice_cutoff=12.0, **TIGHT)
    assert abs(_energy(blended, pos, z, cell, pbc) - _energy(blended, pos, z, cell)) > 1e-5
    assert _energy(blended, pos, z, other, pbc) == pytest.approx(_energy(blended, pos, z, cell, pbc), abs=1e-9)


def test_parameter_gradients():
    """Trained parameters receive finite gradients from energy, forces and stress of a cell; that of the energy
    equals a finite difference."""
    pos, z = WATER
    model = PM3(trainable=("USS", "BETAS", "ZS", "FN11", "ALP"), lattice_cutoff=CUTOFF, **TIGHT)
    wrapped = ForceStressOutput(model, compute_stress=True)
    model.train()
    out = wrapped(_graph(pos, z, CELL))
    loss = out["energy"].sum() + out["forces"].pow(2).sum() + out["stress"].pow(2).sum()
    loss.backward()
    grads = {name: p.grad for name, p in model.params.items()}
    assert all(g is not None and bool(torch.isfinite(g).all()) for g in grads.values())
    assert all(float(grads[name].abs().max()) > 0.0 for name in ("USS", "BETAS", "ZS"))
    model.eval()
    model.zero_grad()
    model(_graph(pos, z, CELL))["energy"].sum().backward()
    analytic = float(model.params["USS"].grad[8])
    h = 1e-4
    e = []
    for s in (1, -1):
        with torch.no_grad():
            model.params["USS"][8] += s * h
            e.append(float(model(_graph(pos, z, CELL))["energy"][0]))
            model.params["USS"][8] -= s * h
    assert analytic == pytest.approx((e[0] - e[1]) / (2 * h), abs=1e-6)


@pytest.mark.parametrize("cls", [PM3, PM7])
def test_float32(cls):
    """A float32 batch, and a pure float32 model, agree with float64 within the round-off of the summed terms."""
    pos, z = WATER
    options = dict(corrections=False, reuse_density=False, lattice_cutoff=CUTOFF)
    ref = ForceStressOutput(cls(**options), compute_stress=True)(_graph(pos, z, CELL))
    tol = 50.0 * EPS * float(ref["electronic_energy"].abs().max() + ref["core_core_energy"].abs().max())
    single = ForceStressOutput(cls(**options).float(), compute_stress=True)(_graph(pos, z, CELL, dtype=torch.float32))
    pure = ForceStressOutput(set_pure_float32(cls(**options).float()), compute_stress=True)(
        _graph(pos, z, CELL, dtype=torch.float32))
    assert pure["energy"].dtype == torch.float32 and pure["forces"].dtype == torch.float32
    for out in (single, pure):
        assert abs(float(out["energy"][0]) - float(ref["energy"][0])) < tol
        assert float((out["forces"].double() - ref["forces"]).abs().max()) < tol
        assert bool(torch.isfinite(out["stress"]).all())


@pytest.mark.parametrize("cls", [PM3, PM7])
def test_pair_groups_match_one_padded_group(cls, monkeypatch):
    """Image sums of pairs grouped by their atoms' orbital counts equal those of one padded group."""
    def batch():
        return collate([_structure(*FORMALDEHYDE, CELL), _structure(*WATER, np.eye(3) * 6.4)])
    monkeypatch.setattr(scf, "GROUP_MIN_PAIRS", 0)
    grouped = ForceStressOutput(cls(lattice_cutoff=CUTOFF, **TIGHT), compute_stress=True)(batch())
    monkeypatch.setattr(scf, "GROUP_MIN_PAIRS", 10 ** 9)
    padded = ForceStressOutput(cls(lattice_cutoff=CUTOFF, **TIGHT), compute_stress=True)(batch())
    assert torch.allclose(grouped["energy"], padded["energy"], rtol=0.0, atol=1e-8)
    assert torch.allclose(grouped["forces"], padded["forces"], rtol=0.0, atol=1e-7)
    assert torch.allclose(grouped["stress"], padded["stress"], rtol=0.0, atol=1e-9)


@pytest.mark.parametrize("cls", [PM6, PM7])
def test_d_orbitals_in_a_cell(cls):
    """A cell with d orbitals (and the integral balance of PM7): converged, and unchanged when atoms move by
    lattice vectors."""
    t = np.array([[1, 1, 1], [-1, -1, 1], [-1, 1, -1], [1, -1, -1]]) / np.sqrt(3.0) * 2.17
    pos = np.vstack([[0, 0, 0], t + np.array([[0.02, 0, 0], [0, 0, 0], [0, 0.01, 0], [0, 0, 0]])])
    z, cell = [22, 17, 17, 17, 17], np.array([[8.0, 0.0, 0.0], [0.3, 8.2, 0.0], [0.0, -0.2, 8.4]])
    model = ForceStressOutput(cls(lattice_cutoff=CUTOFF, **TIGHT))
    out = model(_graph(pos, z, cell))
    assert bool(out["scf_converged"].all())
    assert abs(float(out["energy"][0]) - _energy(model.model, pos, z)) > 1e-5
    moved = pos + np.array([0.4, 0.1, -0.3])
    moved[0] += cell[1]
    moved[3] -= cell[0] + cell[2]
    again = model(_graph(moved, z, cell))
    assert float(again["energy"][0]) == pytest.approx(float(out["energy"][0]), abs=1e-7)
    assert torch.allclose(again["forces"], out["forces"], atol=1e-6)


def test_bond_order_and_resonance_overlap_terms_across_a_cell_face():
    """The bond-order and resonance-overlap terms of a molecule across a cell face are those of the molecule."""
    pos, z = ACETYLENE
    model = PM7(yne_switch="off", bond_order_terms={"C-C": [1.0, 2.2, 2.6]}, resonance_overlap={"C-C": [0.05, 0.02]},
                lattice_cutoff=CUTOFF, **TIGHT)
    wrapped = ForceStressOutput(model)
    ref = wrapped(_graph(pos, z))
    cell = np.eye(3) * 14.0
    moved = pos.copy()
    moved[:2] += cell[2]
    out = wrapped(_graph(moved, z, cell))
    assert float(out["energy"][0]) == pytest.approx(float(ref["energy"][0]), abs=1e-8)
    assert torch.allclose(out["forces"], ref["forces"], atol=1e-7)
    plain = PM7(yne_switch="off", lattice_cutoff=CUTOFF, **TIGHT)
    assert abs(float(ref["energy"][0]) - _energy(plain, pos, z)) > 1e-6


def test_one_atom_cell():
    """A cell of one atom has no pairs: its own images alone, with no force on it."""
    model = PM6(lattice_cutoff=6.0, **TIGHT)
    if 10 not in model.supported:
        pytest.skip("no neon parameters")
    wrapped = ForceStressOutput(model, compute_stress=True)
    pos, cell = np.array([[0.3, 0.1, -0.2]]), np.eye(3) * 3.9
    out = wrapped(_graph(pos, [10], cell))
    assert bool(torch.isfinite(out["energy"]).all()) and bool(torch.isfinite(out["stress"]).all())
    assert float(out["forces"].abs().max()) < 1e-8
    assert abs(float(out["energy"][0]) - _energy(model, pos, [10])) > 1e-8
    assert _energy(model, pos + 1.7, [10], cell) == pytest.approx(float(out["energy"][0]), abs=1e-9)


def test_point_values_of_the_real_space_sum():
    """Beyond the switch the point-charge values are those of the reduced distance, which stays at the mean of
    the switch and the end of the sums from the end, with zero slope there."""
    r = torch.tensor([17.0, 17.5, 18.0, 20.0, 30.0, 60.0], requires_grad=True)
    values = periodic._point_values(r, 17.0, 30.0)
    reduced = periodic._COULOMB / values.detach()
    expected = torch.tensor([17.0, 17.5 - 0.25 / 26.0, 18.0 - 1.0 / 26.0, 20.0 - 9.0 / 26.0, 23.5, 23.5])
    assert torch.allclose(reduced, expected, rtol=0.0, atol=1e-12)
    (slope,) = torch.autograd.grad(values.sum(), r)
    assert float(slope[-2:].abs().max()) == 0.0
    assert float(slope[3]) == pytest.approx(-float(values[3]) / float(reduced[3]) * (10.0 / 13.0), rel=1e-12)
    # a shorter range moves the switch to two thirds of it
    short = periodic._point_values(torch.tensor([6.0, 9.0, 12.0]), 6.0, 9.0)
    assert torch.allclose(periodic._COULOMB / short, torch.tensor([6.0, 7.5, 7.5]), rtol=0.0, atol=1e-12)


def test_cell_forms_weigh_the_molecular_terms():
    """The forms of a cell with three periodic axes: the molecular terms decay beyond 3 Angstrom, or end at 7
    Angstrom, in the image pairs of such cells alone."""
    r = torch.tensor([2.0, 3.0, 5.0, 7.0, 12.0])
    three = torch.ones(5, dtype=torch.bool)
    assert periodic._share(r, "molecular", three) is None
    assert periodic._share(r, "blend_beyond", ~three) is None and periodic._share(r, "blend_within", None) is None
    beyond = periodic._share(r, "blend_beyond", three)
    assert torch.allclose(beyond, torch.tensor([1.0, 1.0, math.exp(-0.1), math.exp(-0.4), math.exp(-2.025)]),
                          rtol=0.0, atol=1e-14)
    within = periodic._share(r, "blend_within", three)
    expected = [1.0 - math.exp(-0.22 * 25.0), 1.0 - math.exp(-0.22 * 16.0), 1.0 - math.exp(-0.22 * 4.0), 0.0, 0.0]
    assert torch.allclose(within, torch.tensor(expected), rtol=0.0, atol=1e-14)
    some = periodic._share(r, "blend_within", torch.tensor([True, False, True, False, False]))
    assert some.tolist() == [float(within[0]), 1.0, float(within[2]), 1.0, 1.0]
    assert PM3.cell_forms["PM3"] == PM6.cell_forms["PM6"] == "blend_beyond"
    assert PM6ORG.cell_forms["PM6-ORG"] == "blend_within" and "PM7" not in PM7.cell_forms
    with pytest.raises(ValueError, match="form"):
        periodic.lattice_of(_graph(*WATER, CELL), torch.float64, CUTOFF, False, "other")


def _rocksalt(a, shift=(0.0, 0.0, 0.0)):
    """The primitive cell of rocksalt (lattice constant ``a``), its second atom moved by ``shift``, and the
    cubic cell of four formula units of the same crystal."""
    primitive = 0.5 * a * np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]])
    pos = np.array([[0.0, 0.0, 0.0], [0.5 * a, 0.5 * a, 0.5 * a]]) + np.array([[0.0, 0.0, 0.0], list(shift)])
    cubic = np.vstack([pos + t for t in np.vstack([np.zeros((1, 3)), primitive])])
    return (pos, primitive), (cubic, np.eye(3) * a)


def test_crystal_without_resonance_has_one_energy_per_formula_unit():
    """A rocksalt crystal held by its Coulomb terms: the real-space sums give the primitive cell and the cubic
    cell the same energy per formula unit, although other images are the nearest ones there."""
    model = PM7(trainable=("BETAS", "BETAP"), **TIGHT)
    if not {3, 9} <= set(model.supported):
        pytest.skip("no lithium or fluorine parameters")
    with torch.no_grad():
        for name in ("BETAS", "BETAP"):
            model.params[name].zero_()
            model.params[name].requires_grad_(False)
    (pos, cell), (cubic_pos, cubic_cell) = _rocksalt(4.03, (0.05, -0.03, 0.02))
    out = model(_graph(pos, [3, 9], cell))
    assert bool(out["scf_converged"].all())
    assert _energy(model, cubic_pos, [3, 9] * 4, cubic_cell) / 4.0 == pytest.approx(float(out["energy"][0]), abs=1e-8)


@pytest.mark.parametrize("method", [PM3, PM6, PM7])
def test_energy_does_not_depend_on_the_orientation_of_the_cell(method):
    """A rigid rotation of a crystal, a chain or a skewed cell, leaves its energy in the real-space sums."""
    q, _ = np.linalg.qr(np.random.default_rng(5).normal(size=(3, 3)))
    rotation = q * np.sign(np.linalg.det(q))
    nitrogen = (np.array([[0.0, -0.55, 0.0], [0.0, 0.55, 0.0]]), [7, 7])
    model = method(**TIGHT)
    for pos, z, cell, pbc in ((*nitrogen, np.eye(3) * 6.0, [True, False, False]), (*WATER, CELL, None)):
        before = _energy(model, pos, z, cell, pbc)
        assert _energy(model, pos @ rotation.T, z, cell @ rotation.T, pbc) == pytest.approx(before, abs=1e-9)


def test_mopac_count_of_the_own_images_doubles_their_off_diagonal_integrals():
    """MOPAC's count of the integrals of an atom with its own images, taken by the comparisons with MOPAC, adds
    those of two different orbitals on each side once more."""
    pos, z = np.array([[0.0, -0.55, 0.0], [0.0, 0.55, 0.0]]), [7, 7]
    model, chain = PM3(**TIGHT), (np.eye(3) * 10.0, [True, False, False])
    once = _energy(model, pos, z, *chain)
    with stored.mopac_own_count():
        assert _energy(model, pos, z, *chain) - once > 1e-4
    W = torch.randn(3, 4, 4, 4, 4, dtype=torch.float64)
    off = (1.0 - torch.eye(4, dtype=torch.float64))[:, :, None, None] * (1.0 - torch.eye(4, dtype=torch.float64))
    torch.testing.assert_close(stored._mopac_own_integrals(W), periodic._own_integrals(W) * (1.0 + off))


def test_refusals(monkeypatch):
    """A charged cell, corrections that do not cover cells and unknown lattice sums are refused."""
    pos, z = WATER
    charged = _structure(pos, z, CELL)
    charged.total_charge = torch.ones_like(charged.total_charge)
    with pytest.raises(ValueError, match="neutral"):
        PM3(lattice_cutoff=CUTOFF, **TIGHT)(collate([charged]))
    monkeypatch.setattr(PM3, "periodic_corrections", False)
    with pytest.raises(NotImplementedError, match="corrections"):
        PM3(lattice_cutoff=CUTOFF)(_graph(pos, z, CELL))
    with pytest.raises(ValueError, match="lattice_sum"):
        PM3(lattice_sum="sphere")
    with pytest.raises(ValueError, match="lattice_cutoff"):
        PM3(lattice_cutoff=0.0)


def test_mdi_engine_serves_a_periodic_cell():
    """The MDI engine evaluates an NDDO cell: the model's energy, forces and stress (pressure sign) in atomic units."""
    from xnn.common.deploy.mdi_engine import BOHR_TO_ANGSTROM, HARTREE_TO_EV, MDIEngine

    pos, z = DIMER
    model = ForceStressOutput(PM7(**TIGHT), compute_stress=True).eval()
    engine = MDIEngine(model, cutoff=model.model.cutoff)
    engine.natoms = len(z)
    engine.atomic_numbers = np.asarray(z)
    engine.coords_bohr = np.asarray(pos) / BOHR_TO_ANGSTROM
    engine.cell_bohr = CELL / BOHR_TO_ANGSTROM
    engine.calculate()
    out = model(_graph(pos, z, CELL))
    assert engine.energy * HARTREE_TO_EV == pytest.approx(float(out["energy"][0]), abs=1e-9)
    forces = out["forces"].detach().numpy() / (HARTREE_TO_EV / BOHR_TO_ANGSTROM)
    assert np.allclose(engine.forces, forces, atol=1e-10)
    stress = -out["stress"][0].detach().numpy() / (HARTREE_TO_EV / BOHR_TO_ANGSTROM ** 3)
    assert engine.stress is not None and np.allclose(engine.stress, stress, atol=1e-12)
