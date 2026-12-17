"""Ewald sums of the periodic NDDO methods (``lattice_sum="ewald"``) and the image sums of large cells.

The Ewald sums of :mod:`xnn.sqmnn.models.periodic` give the Madelung constant of rocksalt; through the models, a
cell and its supercell agree where they do not couple by resonance, a crystal without resonance has one energy per
formula unit in every cell and at every cutoff, a molecule in a wide cell feels the dipoles of its images, the
energy does not depend on the splitting of the sums, and forces, stress and parameter gradients are the
derivatives of the energy. The sums of image pairs that the derivative pass forms again equal those kept in the
graph, at every order of derivative, and so do the sums over the translations and the core-core function of the
image pairs.
"""
import math

import numpy as np
import pytest
import torch

from xnn.common.data import collate, structure_to_graph
from xnn.common.models import ForceStressOutput
from xnn.common.models.base import set_pure_float32
from xnn.sqmnn.models import PM3, PM6, PM7, periodic, scf
from xnn.sqmnn.models.dftb import ewald_matrix

WATER = (np.array([[0.0, 0.0, 0.12], [0.0, 0.76, -0.47], [0.05, -0.75, -0.49]]), [8, 1, 1])
FORMALDEHYDE = (np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.21], [0.94, 0.0, -0.54], [-0.94, 0.0, -0.54]]),
                [6, 8, 1, 1])
# two waters above each other
DIMER = (np.vstack([WATER[0], WATER[0] + np.array([0.4, 0.3, 2.9])]), WATER[1] * 2)
# a skewed cell smaller than the range of the sums below
CELL = np.array([[6.2, 0.0, 0.0], [0.4, 6.6, 0.0], [-0.3, 0.5, 7.1]])
# a cell whose first lattice vector, normal to the others, exceeds the range of the overlaps by more than the
# extent of the two waters: its copies along that vector do not couple by resonance
LONG_CELL = np.array([[17.0, 0.0, 0.0], [0.0, 5.0, 0.4], [0.0, -0.3, 6.0]])
CUTOFF = 9.0
TIGHT = dict(corrections=False, reuse_density=False, tol_density=1e-11, tol_energy=1e-13)
EWALD = dict(lattice_sum="ewald", lattice_cutoff=CUTOFF, **TIGHT)
COULOMB = 14.399645478456
MADELUNG = 1.7475645946331822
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


def _rocksalt(a, shift=(0.0, 0.0, 0.0)):
    """The primitive cell of rocksalt (lattice constant ``a``), its second atom moved by ``shift``, and the
    cubic cell of four formula units of the same crystal."""
    primitive = 0.5 * a * np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]])
    pos = np.array([[0.0, 0.0, 0.0], [0.5 * a, 0.5 * a, 0.5 * a]]) + np.array([[0.0, 0.0, 0.0], list(shift)])
    cubic = np.vstack([pos + t for t in np.vstack([np.zeros((1, 3)), primitive])])
    return (pos, primitive), (cubic, np.eye(3) * a)


def _repeated(pos, cell, counts):
    """The supercell of ``counts`` copies of a cell along its lattice vectors."""
    steps = [np.array(n) @ cell for n in np.ndindex(*counts)]
    return np.vstack([pos + t for t in steps]), cell * np.array(counts)[:, None]


def _without_resonance(cls, **options):
    """A model with zero resonance integrals: its atoms interact by their Coulomb and core-core terms alone."""
    model = cls(trainable=("BETAS", "BETAP"), **options)
    with torch.no_grad():
        for name in ("BETAS", "BETAP"):
            model.params[name].zero_()
            model.params[name].requires_grad_(False)
    return model


def test_ewald_sums_give_the_madelung_constant():
    """Unit charges on the rocksalt sites have the Madelung energy, in the primitive and in the cubic cell."""
    a = 5.0
    for (pos, cell), units in zip(_rocksalt(a), (1, 4)):
        n = len(pos)
        charge = torch.tensor([1.0, -1.0] * (n // 2))
        pa, pb = torch.triu_indices(n, n, 1)
        lattice = periodic.Lattice(torch.as_tensor(cell)[None], torch.tensor([[True, True, True]]), CUTOFF, True)
        pairs, atoms = periodic._ewald_sums(torch.as_tensor(pos), lattice, pa, pb, torch.zeros(n, dtype=torch.long))
        energy = float((charge[pa] * charge[pb] * pairs).sum() + 0.5 * (charge * charge * atoms).sum())
        assert energy == pytest.approx(-units * MADELUNG * COULOMB / (0.5 * a), rel=1e-9)


def test_supercell_doubles_the_energy():
    """Two copies of a cell that do not couple by resonance have twice its energy, the same forces and stress."""
    pos, z = DIMER
    # every pair of the two copies within the range of the sums, as the images of the cell are
    model = ForceStressOutput(PM7(lattice_sum="ewald", lattice_cutoff=20.0, **TIGHT), compute_stress=True)
    one = model(_graph(pos, z, LONG_CELL))
    double_pos, double_cell = _repeated(pos, LONG_CELL, (2, 1, 1))
    two = model(_graph(double_pos, z * 2, double_cell))
    assert bool(one["scf_converged"].all()) and bool(two["scf_converged"].all())
    assert float(two["energy"][0]) == pytest.approx(2.0 * float(one["energy"][0]), abs=1e-8)
    assert torch.allclose(two["forces"], torch.cat([one["forces"], one["forces"]]), atol=1e-7)
    assert torch.allclose(two["stress"], one["stress"], atol=1e-9)
    assert float(one["forces"].abs().max()) > 1e-3


def test_crystal_without_resonance_has_one_energy_per_formula_unit():
    """A rocksalt crystal held by its Coulomb terms: the same energy per formula unit in the primitive cell, the
    cubic cell and a supercell, at any cutoff beyond the method's own terms."""
    model = _without_resonance(PM7, **EWALD)
    if not {3, 9} <= set(model.supported):
        pytest.skip("no lithium or fluorine parameters")
    (pos, cell), (cubic_pos, cubic_cell) = _rocksalt(4.03, (0.05, -0.03, 0.02))
    z = [3, 9]
    out = model(_graph(pos, z, cell))
    assert bool(out["scf_converged"].all())
    energy = float(out["energy"][0])
    assert _energy(model, cubic_pos, z * 4, cubic_cell) / 4.0 == pytest.approx(energy, abs=1e-8)
    wide_pos, wide_cell = _repeated(pos, cell, (2, 2, 2))
    assert _energy(model, wide_pos, z * 8, wide_cell) / 8.0 == pytest.approx(energy, abs=1e-8)
    longer = _without_resonance(PM7, lattice_sum="ewald", lattice_cutoff=12.0, **TIGHT)
    assert _energy(longer, pos, z, cell) == pytest.approx(energy, abs=1e-6)


def test_molecule_in_a_wide_cell_feels_its_dipole_images():
    """A molecule in a cubic cell beyond the range of its terms: the Ewald sum adds the energy of its dipole in
    the lattice of its images, ``-2 pi D^2 / (3 V)``, within a tenth (the higher moments and the response of
    the charges)."""
    pos, z = WATER
    a = 16.0
    out = PM7(**TIGHT)(_graph(pos, z))
    dipole = (out["charges"].detach()[:, None] * torch.as_tensor(pos)).sum(0)
    lattice_term = 2.0 * math.pi * COULOMB * float(dipole.pow(2).sum()) / (3.0 * a ** 3)
    assert lattice_term > 1e-5
    change = _energy(PM7(**EWALD), pos, z, np.eye(3) * a) - float(out["energy"][0])
    assert change == pytest.approx(-lattice_term, rel=0.1)


def test_blended_terms_end_within_the_range():
    """PM3 in a cell with three periodic axes: what its terms add to the Ewald sums decays, so a longer range of
    the image sums gives the same energy."""
    pos, z = WATER
    energies = [_energy(PM3(lattice_sum="ewald", lattice_cutoff=cutoff, **TIGHT), pos, z, CELL)
                for cutoff in (26.0, 32.0)]
    assert energies[1] == pytest.approx(energies[0], abs=1e-6)


def test_energy_does_not_depend_on_the_splitting(monkeypatch):
    """Another splitting parameter or a looser truncation of the Ewald sums gives the same energy and forces."""
    pos, z = WATER
    model = ForceStressOutput(PM7(**EWALD))
    ref = model(_graph(pos, z, CELL))
    for split in (3.0, 7.0):
        monkeypatch.setattr(periodic, "_EWALD_SPLIT", split)
        out = model(_graph(pos, z, CELL))
        assert float(out["energy"][0]) == pytest.approx(float(ref["energy"][0]), abs=1e-9)
        assert torch.allclose(out["forces"], ref["forces"], atol=1e-8)
    monkeypatch.setattr(periodic, "_EWALD_ACCURACY", 1e-10)
    assert _energy(model.model, pos, z, CELL) == pytest.approx(float(ref["energy"][0]), abs=1e-6)


@pytest.mark.parametrize("cls", [PM3, PM7])
def test_forces_match_finite_differences(cls):
    """Forces of a cell with Ewald sums are the negative gradient of its energy."""
    pos, z = WATER
    model = cls(**EWALD)
    out = ForceStressOutput(model)(_graph(pos, z, CELL))
    assert bool(out["scf_converged"].all())
    forces = out["forces"].detach().numpy()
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
    """The stress of a cell with Ewald sums is the derivative of its energy with respect to a symmetric strain,
    per volume."""
    pos, z = WATER
    pos = pos + np.array([1.3, 2.1, 0.7])
    model = cls(**EWALD)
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


def test_translations_and_lattice_vectors_leave_the_energy():
    """Moving every atom together, or single atoms by lattice vectors, changes neither energy nor forces."""
    pos, z = WATER
    model = ForceStressOutput(PM3(**EWALD))
    ref = model(_graph(pos, z, CELL))
    moved = pos + np.array([0.37, -0.21, 0.55])
    moved[1] += CELL[0]
    moved[2] += CELL[2] - CELL[1]
    out = model(_graph(moved, z, CELL))
    assert float(out["energy"][0]) == pytest.approx(float(ref["energy"][0]), abs=1e-8)
    assert torch.allclose(out["forces"], ref["forces"], atol=1e-7)


def test_batch_of_a_molecule_and_cells():
    """A batch mixing a molecule and cells gives each structure what it gets alone; the molecule has no Ewald
    sum."""
    model = ForceStressOutput(PM3(**EWALD), compute_stress=True)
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
    plain = PM3(lattice_cutoff=CUTOFF, **TIGHT)
    assert float(out["energy"][0]) == pytest.approx(_energy(plain, *FORMALDEHYDE), abs=1e-8)


def test_parameter_gradients():
    """Trained parameters receive finite gradients from energy, forces and stress of a cell with Ewald sums; that
    of the energy equals a finite difference."""
    pos, z = WATER
    model = PM3(trainable=("USS", "BETAS", "ZS", "FN11", "ALP"), **EWALD)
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
    options = dict(corrections=False, reuse_density=False, lattice_sum="ewald", lattice_cutoff=CUTOFF)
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


def test_refusals():
    """An Ewald sum needs three periodic axes and a neutral cell."""
    pos, z = WATER
    model = PM3(**EWALD)
    assert model.lattice_sum == "ewald"
    with pytest.raises(ValueError, match="three periodic axes"):
        model(_graph(pos, z, CELL, [True, True, False]))
    charged = _structure(pos, z, CELL)
    charged.total_charge = torch.ones_like(charged.total_charge)
    with pytest.raises(ValueError, match="neutral"):
        model(collate([charged]))


def _count_recomputed(monkeypatch):
    """The number of chunks of image pairs handed to the sums that the derivative pass forms again."""
    calls = []
    made = periodic._image_sums

    def counted(*args):
        calls.append(1)
        return made(*args)

    monkeypatch.setattr(periodic, "_image_sums", counted)
    return calls


@pytest.mark.parametrize("lattice_sum, grouped, factors", [("cutoff", False, False), ("ewald", True, False),
                                                           ("cutoff", True, True), ("ewald", False, True)])
def test_recomputed_image_sums_match_the_kept_ones(monkeypatch, lattice_sum, grouped, factors):
    """Image sums that the derivative pass forms again give the energy, forces, stress and parameter gradients of
    those whose operations stay in the graph, also with the factors of the resonance-overlap term."""
    monkeypatch.setattr(scf, "GROUP_MIN_PAIRS", 0 if grouped else 10 ** 9)
    calls = _count_recomputed(monkeypatch)
    kept = periodic._KEPT_INTEGRALS
    options = dict(trainable=("USS", "BETAS", "ZS", "FN11", "ALP"), lattice_sum=lattice_sum, lattice_cutoff=CUTOFF,
                   **TIGHT)
    if factors:
        options["resonance_overlap"] = {"C-O": [0.05, 0.02], "O-O": [0.03, 0.01]}

    def batch():
        return collate([_structure(*WATER), _structure(*FORMALDEHYDE, CELL), _structure(*WATER, np.eye(3) * 6.4)])

    def run(budget):
        monkeypatch.setattr(periodic, "_KEPT_INTEGRALS", budget)
        model = PM3(**options)
        wrapped = ForceStressOutput(model, compute_stress=True)
        # a first derivative alone, then one that is differentiated again
        wrapped.eval()
        first = wrapped(batch())
        with torch.no_grad():
            plain = model(batch())["energy"]
        wrapped.train()
        out = wrapped(batch())
        loss = out["energy"].sum() + out["forces"].pow(2).sum() + out["stress"].pow(2).sum()
        loss.backward()
        return first, plain, {name: p.grad.clone() for name, p in model.params.items()}

    ref, ref_plain, ref_grads = run(kept)
    assert len(calls) == 0
    out, plain, grads = run(0)
    assert len(calls) > 0
    assert torch.allclose(plain, ref_plain, rtol=0.0, atol=1e-9)
    assert torch.allclose(out["energy"], ref["energy"], rtol=0.0, atol=1e-9)
    assert torch.allclose(out["forces"], ref["forces"], rtol=0.0, atol=1e-7)
    assert torch.allclose(out["stress"], ref["stress"], rtol=0.0, atol=1e-9)
    for name, g in ref_grads.items():
        assert torch.allclose(grads[name], g, rtol=1e-6, atol=1e-7), name
    assert float(ref_grads["ZS"].abs().max()) > 0.0


@pytest.mark.parametrize("lattice_sum", ["cutoff", "ewald"])
def test_chunks_of_image_pairs_leave_the_results(monkeypatch, lattice_sum):
    """Image pairs passed to the pair kernel in chunks of a few give the energy, forces and stress of the
    default chunks."""
    model = ForceStressOutput(PM3(lattice_sum=lattice_sum, lattice_cutoff=CUTOFF, **TIGHT), compute_stress=True)
    assert periodic._pair_chunk(4, 4) == 20000 and periodic._pair_chunk(9, 9) == 1250
    assert periodic._pair_chunk(1, 1) == periodic._CHUNK_MOST and periodic._pair_chunk(4, 1) > 20000

    def run():
        return model.eval()(collate([_structure(*FORMALDEHYDE, CELL), _structure(*WATER, np.eye(3) * 6.4)]))

    ref = run()
    monkeypatch.setattr(periodic, "_CHUNK_LEAST", 37)
    monkeypatch.setattr(periodic, "_CHUNK_MOST", 37)
    out = run()
    for key, tol in (("energy", 1e-9), ("forces", 1e-8), ("stress", 1e-9)):
        assert torch.allclose(out[key], ref[key], rtol=0.0, atol=tol), key


@pytest.mark.parametrize("cls", [PM6, PM7])
def test_d_orbitals_with_ewald_sums(cls, monkeypatch):
    """A cell with d orbitals and Ewald sums: converged, unchanged when atoms move by lattice vectors, and the
    same with the image sums that the derivative pass forms again."""
    t = np.array([[1, 1, 1], [-1, -1, 1], [-1, 1, -1], [1, -1, -1]]) / np.sqrt(3.0) * 2.17
    pos = np.vstack([[0, 0, 0], t + np.array([[0.02, 0, 0], [0, 0, 0], [0, 0.01, 0], [0, 0, 0]])])
    z, cell = [22, 17, 17, 17, 17], np.array([[8.0, 0.0, 0.0], [0.3, 8.2, 0.0], [0.0, -0.2, 8.4]])
    model = ForceStressOutput(cls(**EWALD)).eval()
    out = model(_graph(pos, z, cell))
    assert bool(out["scf_converged"].all())
    moved = pos + np.array([0.4, 0.1, -0.3])
    moved[0] += cell[1]
    moved[3] -= cell[0] + cell[2]
    again = model(_graph(moved, z, cell))
    assert float(again["energy"][0]) == pytest.approx(float(out["energy"][0]), abs=1e-7)
    assert torch.allclose(again["forces"], out["forces"], atol=1e-6)
    monkeypatch.setattr(periodic, "_KEPT_INTEGRALS", 0)
    recomputed = model(_graph(pos, z, cell))
    assert float(recomputed["energy"][0]) == pytest.approx(float(out["energy"][0]), abs=1e-8)
    assert torch.allclose(recomputed["forces"], out["forces"], atol=1e-7)


def test_recomputed_functions_keep_no_graph_at_any_order():
    """A function whose graph is not kept has the first, second and third derivatives of the function in the
    graph. Its gradients are recomputed functions themselves, an input that no output depends on has none, and
    neither have the inputs of outputs that depend on none of them."""
    torch.manual_seed(0)
    x = torch.randn(5, 3, requires_grad=True)
    w = torch.randn(3, requires_grad=True)
    idle = torch.randn(2, requires_grad=True)
    fixed = torch.randn(5, 3)
    weights = torch.randn(3)

    def run(x_, w_, idle_, fixed_):
        return (torch.sin(x_ * w_) * fixed_).sum(0), (x_ ** 3).sum(-1) * w_.sum(), fixed_.sum(0)

    def value(outs):
        return (outs[0] * weights).sum() + outs[1].pow(2).sum()

    def derivatives(outs):
        first = torch.autograd.grad(value(outs), [x, w], create_graph=True)
        second = torch.autograd.grad(first[0].pow(2).sum() + (first[1] * w).sum(), [x, w], create_graph=True)
        third = torch.autograd.grad(second[0].sum() + second[1].pow(2).sum(), [x, w])
        return first, second, third

    made = periodic._Recomputed.apply(run, x, w, idle, fixed)
    assert all(torch.equal(a, b) for a, b in zip(made, run(x, w, idle, fixed)))
    plain = torch.autograd.grad(value(made), [x, w, idle], allow_unused=True)
    assert plain[2] is None
    got = derivatives(periodic._Recomputed.apply(run, x, w, idle, fixed))
    ref = derivatives(run(x, w, idle, fixed))
    assert all(type(g.grad_fn).__name__ == "_RecomputedBackward" for g in got[0])
    for mine, theirs in zip(got, ref):
        for a, b in zip(mine, theirs):
            assert float(b.abs().max()) > 1e-3
            assert torch.allclose(a, b, rtol=1e-10, atol=1e-10)
    assert torch.allclose(plain[0], ref[0][0], rtol=1e-12, atol=1e-12)
    assert torch.allclose(plain[1], ref[0][1], rtol=1e-12, atol=1e-12)
    # an input the outputs do not depend on, where the gradients are differentiated again
    idle_grad = torch.autograd.grad(value(periodic._Recomputed.apply(run, x, w, idle, fixed)), idle,
                                    create_graph=True)[0]
    assert float(idle_grad.abs().max()) == 0.0
    # outputs that depend on no input with a gradient
    apart = periodic._Recomputed.apply(lambda x_, fixed_: (2.0 * fixed_,), x, fixed)
    assert torch.autograd.grad(apart[0].sum(), x, allow_unused=True)[0] is None


def test_translation_sums_are_formed_again_in_the_derivative_pass():
    """The sums over the translations keep no graph: their values and their first and second derivatives in the
    positions and the cell are those of the sums in the graph."""
    (pos, cell), _ = _rocksalt(5.0, (0.3, -0.2, 0.1))
    n = len(pos)
    pa, pb = torch.triu_indices(n, n, 1)
    bohr = periodic._BOHR

    def derivatives(direct):
        x = torch.as_tensor(pos).clone().requires_grad_(True)
        c = torch.as_tensor(cell).clone().requires_grad_(True)
        if direct:
            sums = ewald_matrix(x / bohr, c / bohr, periodic._EWALD_ACCURACY, periodic._EWALD_SPLIT) * (COULOMB / bohr)
            pairs, atoms = sums[pa, pb], torch.diagonal(sums)
        else:
            lattice = periodic.Lattice(c[None], torch.tensor([[True, True, True]]), CUTOFF, True)
            pairs, atoms = periodic._ewald_sums(x, lattice, pa, pb, torch.zeros(n, dtype=torch.long))
        value = pairs.sum() + (atoms * torch.tensor([0.5, -1.5])).sum()
        first = torch.autograd.grad(value, [x, c], create_graph=True)
        second = torch.autograd.grad(first[0].pow(2).sum() + first[1].pow(2).sum(), [x, c])
        return (value,) + first + second

    got, ref = derivatives(False), derivatives(True)
    assert float(got[0]) == pytest.approx(float(ref[0]), rel=1e-13)
    for a, b in zip(got[1:], ref[1:]):
        assert bool(torch.isfinite(b).all()) and float(b.abs().max()) > 1e-6
        assert torch.allclose(a, b, rtol=1e-9, atol=1e-10)


def test_core_core_function_is_formed_again(monkeypatch):
    """With Ewald sums the core-core function of the image pairs keeps no graph, whole or in pieces, unless it has
    trained parameters of its own; energy, forces and stress are those of the function in the graph. The
    real-space sum keeps the function in the graph."""
    pos, z = WATER
    routes = []
    made = periodic._core_energies

    def recorded(core_core, stream, *args):
        out = made(core_core, stream, *args)
        routes.append((stream, out[1]))
        return out

    monkeypatch.setattr(periodic, "_core_energies", recorded)

    def run(model):
        routes.clear()
        out = ForceStressOutput(model, compute_stress=True).eval()(_graph(pos, z, CELL))
        assert bool(out["scf_converged"].all())
        return out, list(routes)

    ref, kept = run(PM3(trainable=("ALP",), **EWALD))
    assert (True, False) in kept and (False, False) in kept and (True, True) not in kept
    whole, streamed = run(PM3(**EWALD))
    assert len(streamed) > 1 and all(route == (True, True) for route in streamed)
    monkeypatch.setattr(periodic, "_CORE_CHUNK", 7)
    pieces, _ = run(PM3(**EWALD))
    for out in (whole, pieces):
        assert float(out["energy"][0]) == pytest.approx(float(ref["energy"][0]), abs=1e-9)
        assert torch.allclose(out["forces"], ref["forces"], rtol=0.0, atol=1e-8)
        assert torch.allclose(out["stress"], ref["stress"], rtol=0.0, atol=1e-10)
    assert float(ref["forces"].abs().max()) > 1e-3
    _, real_space = run(PM3(lattice_cutoff=CUTOFF, **TIGHT))
    assert len(real_space) > 1 and all(route == (False, False) for route in real_space)

