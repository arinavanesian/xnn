"""NDDO corrections of periodic cells (sqmnn): every term of a crystal counted once per cell.

A molecule in a cell larger than the terms' reach keeps its molecular corrections; a supercell along an axis longer
than that reach doubles the energy of its cell; translating the crystal or wrapping atoms into other cells leaves
every atom's value unchanged; the atoms of a one-dimensional cell carry the values of the central copy of an
explicit chain; no term joins an atom to its own images, so a cell of one water has no hydrogen bonds;
the hydrogen-bond searches take each acceptor at its image nearest to the donor; the H-H repulsion counts each pair
once at its nearest image; an acetylenic bond across the cell face counts once; forces and stress equal finite
differences; the dispersion is linear in its scale; float32 follows float64; the models evaluate a batch of
molecules and cells as each structure alone; the image pairs of a skewed cell are those of a wide enumeration; the
hydrogen-bond terms evaluated by groups of hydrogens equal those of the whole image cluster; the PM7 dispersion of a
cell follows its switch and MOPAC's stored shifts, in the neighboring cells unless asked otherwise;
and the D3 edges of PM6-ORG take each pair once at its nearest image (or every image with Ewald sums), its
coordination numbers following bonds across the cell faces. The searches of a cell's terms keep to the atoms that
they read: pairs found through boxes are those of a dense search, a search kept to some hydrogens finds their
bonds of the full search, the atoms read grow by three bonds, and the hydrogen-bond, bonded and amide terms on
those atoms equal the terms of the whole image cluster.
"""
import numpy as np
import pytest
import torch

import sqmnn_mopac_periodic_fidelity as stored
from xnn.common.data import collate, structure_to_graph
from xnn.common.data.elements import atomic_number
from xnn.common.models.electrostatics import all_pairs
from xnn.sqmnn.models import PM6ORG, PM7, methods
from xnn.sqmnn.models import corrections as cr

BARRIER = 7.1853
PBC = torch.tensor([True, True, True])
WATER = ([8, 1, 1], [[0.0, 0.0, 0.0], [0.96, 0.08, 0.05], [-0.25, 0.93, 0.0]])
FORMAMIDE = ([6, 8, 7, 1, 1, 1], [[0, 0.42, 0], [1.2, 0.5, 0.02], [-0.72, -0.73, 0], [-0.55, 1.36, 0.01],
                                  [-1.73, -0.69, 0.05], [-0.27, -1.63, -0.03]])
# an imide (one nitrogen shared by two carbonyls), slightly twisted
DIFORMAMIDE = ([7, 1, 6, 8, 1, 6, 8, 1],
               [[0, 0, 0], [0, -1.0, 0.25], [1.2, 0.7, 0], [2.25, 0.1, 0.05], [1.2, 1.79, 0], [-1.2, 0.7, 0],
                [-2.25, 0.1, -0.05], [-1.2, 1.79, 0]])
SILANOL = ([14, 8, 1, 1, 1, 1], [[0, 0, 0], [1.65, 0, 0], [2.05, 0.87, 0], [-0.5, 1.39, 0], [-0.5, -0.69, 1.2],
                                 [-0.5, -0.69, -1.2]])
ACETYLENE = ([1, 6, 6, 1], [[0, 0, -1.695], [0, 0, -0.635], [0, 0, 0.635], [0, 0, 1.695]])
# formamide and a water in a cell small enough for hydrogen bonds and dispersion across every face
CRYSTAL_CELL = np.diag([6.2, 5.8, 6.5])
# the same with a second axis longer than the reach of every term, so that no atom meets its own images along it
LONG_B_CELL = np.diag([6.2, 14.0, 6.5])


@pytest.fixture(autouse=True)
def _f64():
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(prev)


def _join(*parts):
    """Molecules ``(z, pos)`` moved by the given offsets, as one ``(z, pos)``."""
    z, pos = [], []
    for (mz, mp), offset in parts:
        z += mz
        pos += list(np.asarray(mp, dtype=np.float64) + np.asarray(offset, dtype=np.float64))
    return z, np.asarray(pos)


def _crystal():
    return _join((FORMAMIDE, (0.0, 0.0, 0.0)), (WATER, (3.1, 2.9, 3.2)))


def _tables(dtype=torch.float64):
    return cr.correction_tables(torch.device("cpu"), dtype)


def _cell_terms(kind, z, pos, cell, pbc=(True, True, True), dtype=torch.float64, **options):
    p = torch.as_tensor(np.asarray(pos), dtype=dtype)
    c = torch.as_tensor(np.asarray(cell), dtype=dtype)
    return cr.periodic_corrections(kind, list(z), p, c, torch.tensor(pbc), _tables(dtype), BARRIER, **options)


def _grad(e, p):
    g = torch.autograd.grad(e.sum(), p, allow_unused=True)[0] if e.requires_grad else None
    return torch.zeros_like(p) if g is None else g


@pytest.mark.parametrize("kind", [0, 1, 2, 3])
def test_molecule_in_a_large_cell_keeps_its_corrections(kind):
    """Molecules in a cell whose images lie beyond every term keep their values and forces (PM7 dispersion off)."""
    z, pos = _join((DIFORMAMIDE, (0, 0, 0)), (SILANOL, (6, 0, 0)), (ACETYLENE, (0, 6, 0)), (WATER, (6, 6, 0)),
                   (FORMAMIDE, (3, 3, 4)))
    hh = torch.tensor(cr.HH_SHORT)
    p = torch.tensor(pos, requires_grad=True)
    off = torch.tensor([0.0, cr.DISPERSION[1], cr.DISPERSION[2]])
    mol = cr.structure_corrections(kind, z, p, _tables(), BARRIER, dispersion=off, hh_short=hh)
    q = torch.tensor(pos, requires_grad=True)
    per = cr.periodic_corrections(kind, z, q, 50.0 * torch.eye(3), PBC, _tables(), BARRIER, dispersion=off,
                                  hh_short=hh)
    torch.testing.assert_close(per, mol, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(_grad(per, q), _grad(mol, p), rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("kind", [0, 1, 2, 3])
def test_supercell_doubles_the_energy_of_its_cell(kind):
    """A 1x2x1 supercell along an axis longer than every term's reach gives twice the corrections of its cell."""
    z, pos = _crystal()
    one = _cell_terms(kind, z, pos, LONG_B_CELL)
    two = _cell_terms(kind, z + z, np.concatenate([pos, pos + LONG_B_CELL[1]]),
                      LONG_B_CELL * np.array([[1.0], [2.0], [1.0]]))
    assert float(one.abs().sum()) > 0.0
    torch.testing.assert_close(two.sum(), 2.0 * one.sum(), rtol=1e-10, atol=1e-10)
    if kind >= 2:
        alone = cr.structure_corrections(kind, z, torch.tensor(pos), _tables(), BARRIER)
        assert abs(float(one.sum() - alone.sum())) > 1e-6


@pytest.mark.parametrize("kind", [1, 2, 3])
def test_translation_and_wrapping_leave_every_atom_unchanged(kind):
    """Moving the crystal, or atoms by lattice vectors, keeps every atom's corrections."""
    z, pos = _crystal()
    ref = _cell_terms(kind, z, pos, CRYSTAL_CELL)
    moved = _cell_terms(kind, z, pos + np.array([0.37, -1.21, 2.55]), CRYSTAL_CELL)
    wrapped = pos.copy()
    wrapped[6] += CRYSTAL_CELL[1]                           # the water's oxygen into the next cell along b
    wrapped[2] -= CRYSTAL_CELL[0] + CRYSTAL_CELL[2]         # the amide nitrogen apart from its molecule
    other = _cell_terms(kind, z, wrapped, CRYSTAL_CELL)
    torch.testing.assert_close(moved, ref, rtol=1e-9, atol=1e-10)
    torch.testing.assert_close(other, ref, rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("kind", [2, 3])
def test_chain_cell_carries_the_values_of_an_explicit_chain(kind):
    """A chain cell of five waters, whose partners within the hydrogen-bond reach are their nearest images, carries
    the values of the central cell of an explicit chain (dispersion off; the H-H repulsion, nearest image only,
    apart)."""
    a = 2.95
    z, pos = _join(*[(WATER, (k * a, 0.0, 0.0)) for k in range(5)])
    cell, pbc = np.diag([5 * a, 0.0, 0.0]), (True, False, False)
    off = torch.tensor([0.0, cr.DISPERSION[1], cr.DISPERSION[2]])
    per = _cell_terms(kind, z, pos, cell, pbc=pbc, dispersion=off)
    chain = torch.tensor(np.concatenate([pos + k * cell[0] for k in range(5)]))
    mol = cr.structure_corrections(kind, z * 5, chain, _tables(), BARRIER, dispersion=off)[30:45]
    if kind == 3:
        per = per - cr._lattice_hh(z, torch.tensor(pos), torch.tensor(cell), torch.tensor(pbc))
        mol = mol - cr.hh_repulsion(z * 5, chain, _tables())[30:45]
    assert float(per.abs().sum()) > 1e-3
    torch.testing.assert_close(per, mol, rtol=1e-10, atol=1e-12)


def test_layer_of_one_water_per_cell_has_no_hydrogen_bonds_and_its_supercell_binds():
    """A water layer with one molecule per cell has no hydrogen bonds (each would join the water to its own
    image); its 1x2 supercell, where half of those images become other atoms, binds."""
    z, pos = WATER[0], np.asarray(WATER[1])
    cell = np.array([[2.95, 0.0, 0.0], [0.4, 3.3, 0.0], [0.0, 0.0, 0.0]])
    pbc = (True, True, False)
    off = torch.tensor([0.0, cr.DISPERSION[1], cr.DISPERSION[2]])
    no_dispersion = _cell_terms(2, z, pos, cell, pbc=pbc, dispersion=off)
    free = cr.structure_corrections(2, z, torch.tensor(pos), _tables(), BARRIER, dispersion=off)
    torch.testing.assert_close(no_dispersion, free, rtol=1e-12, atol=1e-12)
    one = _cell_terms(2, z, pos, cell, pbc=pbc)
    two = _cell_terms(2, z + z, np.concatenate([pos, pos + cell[1]]), cell * np.array([[1.0], [2.0], [1.0]]),
                      pbc=pbc)
    assert float(two.sum()) < 2.0 * float(one.sum()) - 1e-3


@pytest.mark.parametrize("kind", [2, 3])
def test_water_chain_of_one_molecule_per_cell_keeps_the_molecule(kind):
    """A hydrogen-bonded water chain with one molecule per cell has no hydrogen bonds (each would join a water to
    its own image) and keeps the free molecule's corrections; two molecules per cell have hydrogen bonds."""
    a = 2.95
    z, pos = WATER[0], np.asarray(WATER[1])
    off = torch.tensor([0.0, cr.DISPERSION[1], cr.DISPERSION[2]])
    pbc = (True, False, False)
    one = _cell_terms(kind, z, pos, np.diag([a, 0.0, 0.0]), pbc=pbc, dispersion=off)
    free = cr.structure_corrections(kind, z, torch.tensor(pos), _tables(), BARRIER, dispersion=off)
    torch.testing.assert_close(one, free, rtol=1e-12, atol=1e-12)
    z2, pos2 = _join((WATER, (0.0, 0.0, 0.0)), (WATER, (a, 0.0, 0.0)))
    cell2 = np.diag([2 * a, 0.0, 0.0])
    two = _cell_terms(kind, z2, pos2, cell2, pbc=pbc, dispersion=off)
    if kind == 3:
        # the hydrogen bonds alone, without the H-H repulsion of the cell's hydrogens
        two = two - cr._lattice_hh(z2, torch.tensor(pos2), torch.tensor(cell2), torch.tensor(pbc))
        one = one - cr._lattice_hh(z, torch.tensor(pos), torch.tensor(np.diag([a, 0.0, 0.0])), torch.tensor(pbc))
    assert float(two.sum()) < 2.0 * float(one.sum()) - 1e-3


def test_hydrogen_bond_searches_take_each_acceptor_at_its_nearest_image():
    """With the cell atom of every image, the PM7 and H4 searches keep the bonds whose acceptor is the image of its
    atom nearest to the donor (a tie each), none between images of one atom, on the host and in PyTorch alike."""
    a = 2.7
    z, pos = _join(*[(WATER, (k * a, 0.0, 0.0)) for k in range(7)])
    x = torch.tensor(pos)
    D = cr.distances(x)
    for r_xh, cutoff, heavy in [(1.4, 7.0, [7, 8]), (1.15, 5.5, [7, 8, 16])]:
        every = cr._hbond_candidates(z, x, D, r_xh, cutoff, heavy)
        one = [t for k in range(7) for t in (0, 1, 2)]
        assert every.shape[0] > 0 and cr._hbond_candidates(z, x, D, r_xh, cutoff, heavy, one).shape[0] == 0
        two = [3 * (k % 2) + t for k in range(7) for t in (0, 1, 2)]
        kept = cr._hbond_candidates(z, x, D, r_xh, cutoff, heavy, two)
        nearest = [float(D[i, k]) <= min(float(D[i, m]) for m in range(len(z)) if two[m] == two[k]) + 1e-6
                   for i, k in zip(every[:, 0].tolist(), every[:, 2].tolist())]
        assert 0 < kept.shape[0] < every.shape[0]
        assert torch.equal(kept, every[torch.tensor(nearest)])
        assert all(two[i] != two[k] for i, k in zip(kept[:, 0].tolist(), kept[:, 2].tolist()))
        host = cr._np_hbond_triples(z, pos, D.numpy(), r_xh, cutoff, heavy=tuple(heavy), ids=two)
        assert np.array_equal(host, kept.numpy())


def test_float32_hydrogen_bond_searches_keep_the_ties_of_float64():
    """Far from the origin, where float32 distances round at 1e-6 Angstrom, a float32 search keeps the same tied
    acceptor images as float64, on the host and in PyTorch alike."""
    a = 2.7
    z, pos = _join(*[(WATER, (k * a, 0.0, 0.0)) for k in range(7)])
    pos = pos + np.array([23.1, 27.3, 31.7])
    two = [3 * (k % 2) + t for k in range(7) for t in (0, 1, 2)]
    for r_xh, cutoff, heavy in [(1.4, 7.0, [7, 8]), (1.15, 5.5, [7, 8, 16])]:
        kept = {}
        for dtype in (torch.float64, torch.float32):
            x = torch.tensor(pos, dtype=dtype)
            D = cr.distances(x)
            kept[dtype] = cr._hbond_candidates(z, x, D, r_xh, cutoff, heavy, two)
            host = cr._np_hbond_triples(z, x.numpy(), D.numpy(), r_xh, cutoff, heavy=tuple(heavy), ids=two)
            assert np.array_equal(host, kept[dtype].numpy())
        assert kept[torch.float64].shape[0] > 0 and torch.equal(kept[torch.float32], kept[torch.float64])


def test_h_h_repulsion_of_a_cell_counts_each_pair_once_at_its_nearest_image():
    """Two hydrogen molecules in a chain cell of 4.4 Angstrom: each pair of different hydrogens once at its nearest
    image (a tie once), none of a hydrogen with its own images."""
    s = 2.2
    z, pos = [1, 1, 1, 1], np.array([[0.0, -0.37, 0.0], [0.0, 0.37, 0.0], [s, -0.37, 0.0], [s, 0.37, 0.0]])
    cell, pbc = np.diag([2 * s, 0.0, 0.0]), (True, False, False)
    per = _cell_terms(3, z, pos, cell, pbc=pbc).sum()
    expect = 0.0
    for p in range(4):
        for q in range(p + 1, 4):
            r = min(float(np.linalg.norm(pos[q] + k * cell[0] - pos[p])) for k in range(-2, 3))
            expect += float(cr.hh_repulsion([1, 1], torch.tensor([[0.0, 0.0, 0.0], [r, 0.0, 0.0]]), _tables()).sum())
    torch.testing.assert_close(per, torch.tensor(expect), rtol=1e-12, atol=1e-14)


def test_acetylenic_bond_across_the_face_counts_once():
    """A carbon chain with C-C bonds of 1.25 and 1.30 Angstrom (one across the face) counts each bond once."""
    cell = np.diag([2.55, 0.0, 0.0])
    pbc = (True, False, False)
    pos = np.array([[0.0, 0.0, 0.0], [1.25, 0.0, 0.0]])
    per = _cell_terms(1, [6, 6], pos, cell, pbc=pbc)
    bonds = [cr.yne_correction([6, 6], torch.tensor([[0.0, 0.0, 0.0], [r, 0.0, 0.0]]), [[1], [0]]).sum()
             for r in (1.25, 1.30)]
    torch.testing.assert_close(per.sum(), bonds[0] + bonds[1])
    wrapped = pos - np.array([[0.0, 0.0, 0.0], [2.55, 0.0, 0.0]])
    torch.testing.assert_close(_cell_terms(1, [6, 6], wrapped, cell, pbc=pbc), per)


@pytest.mark.parametrize("kind", [2, 3])
def test_forces_and_stress_equal_finite_differences(kind):
    """Position and strain derivatives of the cell's corrections equal central differences."""
    z, pos = _crystal()
    cell = torch.tensor(CRYSTAL_CELL)
    options = dict(smooth_hbond=True, smooth_torsion=True) if kind == 2 else {}

    def energy(x, c):
        return cr.periodic_corrections(kind, z, x, c, PBC, _tables(), BARRIER, **options).sum()

    x = torch.tensor(pos, requires_grad=True)
    eps = torch.zeros(3, 3, requires_grad=True)
    deform = torch.eye(3) + eps
    g_x, g_eps = torch.autograd.grad(energy(x @ deform, cell @ deform), (x, eps))
    # the steep H-H repulsion of PM6-ORG loses digits to round-off below this step
    x0, h = torch.tensor(pos), 1e-5
    for i, k in [(0, 0), (2, 1), (3, 2), (5, 0), (6, 1), (7, 2)]:
        d = torch.zeros_like(x0)
        d[i, k] = h
        fd = float(energy(x0 + d, cell) - energy(x0 - d, cell)) / (2.0 * h)
        assert abs(fd - float(g_x[i, k])) < 1e-6 * max(1.0, abs(fd))
    for a, b in [(0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (0, 2)]:
        d = torch.zeros(3, 3)
        d[a, b] = h
        plus, minus = torch.eye(3) + d, torch.eye(3) - d
        fd = float(energy(x0 @ plus, cell @ plus) - energy(x0 @ minus, cell @ minus)) / (2.0 * h)
        assert abs(fd - float(g_eps[a, b])) < 1e-6 * max(1.0, abs(fd))


def test_dispersion_is_linear_in_its_scale():
    """The derivative of a cell's PM7 corrections in the dispersion scale times the scale is the dispersion."""
    z, pos = _crystal()
    c = torch.tensor(cr.DISPERSION, requires_grad=True)
    e = _cell_terms(2, z, pos, CRYSTAL_CELL, dispersion=c).sum()
    g = torch.autograd.grad(e, c)[0]
    off = torch.tensor([0.0, cr.DISPERSION[1], cr.DISPERSION[2]])
    e0 = _cell_terms(2, z, pos, CRYSTAL_CELL, dispersion=off).sum()
    assert float(g[0]) != 0.0
    torch.testing.assert_close(g[0] * cr.DISPERSION[0], e.detach() - e0, rtol=1e-10, atol=1e-12)


def test_float32_cell_follows_float64():
    """The PM7 corrections of a cell in float32 equal those in float64 to single precision."""
    z, pos = _crystal()
    e64 = _cell_terms(2, z, pos, CRYSTAL_CELL)
    e32 = _cell_terms(2, z, pos, CRYSTAL_CELL, dtype=torch.float32)
    assert e32.dtype == torch.float32
    torch.testing.assert_close(e32.double(), e64, rtol=1e-4, atol=1e-4)


def _graph(z, pos, cell=None):
    s = {"pos": torch.as_tensor(np.asarray(pos, dtype=np.float64)), "atomic_numbers": np.asarray(z),
         "total_charge": 0.0}
    if cell is not None:
        s["cell"] = torch.as_tensor(np.asarray(cell, dtype=np.float64))
        s["pbc"] = np.array([True, True, True])
    return structure_to_graph(s, 0.1)


@pytest.mark.parametrize("cls", [PM7, PM6ORG])
def test_models_evaluate_molecules_and_cells_of_a_batch_as_each_alone(cls):
    """A batch of a molecule and a cell gets each structure's corrections; PM7's cell those of the function."""
    model = cls()
    model.lattice_cutoff = 9.0
    z, pos = _crystal()
    molecule, crystal = _graph(*FORMAMIDE), _graph(z, pos, CRYSTAL_CELL)
    both = collate([molecule, crystal])
    alone = [collate([g]) for g in (molecule, crystal)]
    out = model.corrections(both, both.pos)
    torch.testing.assert_close(out, torch.cat([model.corrections(g, g.pos) for g in alone]), rtol=1e-12, atol=1e-12)
    if cls is PM7:
        ref = cr.periodic_corrections(2, z, torch.tensor(pos), torch.tensor(CRYSTAL_CELL), PBC, _tables(),
                                      model.peptide_barrier)
        torch.testing.assert_close(out[len(FORMAMIDE[0]):], ref, rtol=1e-12, atol=1e-12)


def test_pm6_org_molecule_in_a_large_cell_keeps_its_d3_and_corrections():
    """PM6-ORG (D3, H4 and H-H terms) of molecules in a large cell equals their molecular corrections."""
    model = PM6ORG()
    model.lattice_cutoff = 20.0
    z, pos = _crystal()
    mol, big = collate([_graph(z, pos)]), collate([_graph(z, pos, 40.0 * np.eye(3))])
    torch.testing.assert_close(model.corrections(big, big.pos), model.corrections(mol, mol.pos), rtol=1e-12,
                               atol=1e-12)


def test_lattice_pairs_list_every_pair_within_the_reach():
    """The pairs of a skewed cell equal those of a wide enumeration of translations, each once."""
    cell = torch.tensor([[4.1, 0.0, 0.0], [1.3, 3.7, 0.0], [-0.9, 0.8, 4.4]])
    x = torch.tensor([[0.1, 0.2, 0.3], [1.9, 0.4, 2.2], [3.5, 3.1, 0.7], [-0.6, 2.4, 5.1]])
    reach = 7.5
    i, j, n = cr.lattice_pairs(x, cell, PBC, reach)
    listed = [(a, b, tuple(m)) for a, b, m in zip(i.tolist(), j.tolist(), n.tolist())]
    wide = torch.cartesian_prod(*[torch.arange(-8, 9)] * 3)
    v = x[None, None, :, :] + (wide.to(x.dtype) @ cell)[:, None, None, :] - x[None, :, None, :]
    k, a, b = ((v * v).sum(-1) < reach * reach).nonzero().unbind(1)
    every = {(p, q, tuple(m)) for p, q, m in zip(a.tolist(), b.tolist(), wide[k].tolist()) if p != q or any(m)}
    assert len(listed) == len(set(listed))
    assert set(listed) == every


def _water_supercell(m=3, a=4.0, seed=0):
    """An ``m x m x m`` supercell of a cubic cell of edge ``a`` with one water, each copy turned and moved at
    random."""
    rng = np.random.default_rng(seed)
    z, pos = [], []
    for n in np.ndindex(m, m, m):
        q, r = np.linalg.qr(rng.normal(size=(3, 3)))
        turn = q * np.sign(np.diag(r))
        z += WATER[0]
        pos += list(np.asarray(WATER[1]) @ turn.T + a * np.asarray(n) + rng.normal(scale=0.2, size=3))
    return z, np.asarray(pos), a * m * np.eye(3)


# formic acid with a water that donates to its carbonyl oxygen: a carboxyl group, whose H4 scaling reads the atoms
# three bonds from the acceptor
FORMIC = ([6, 8, 8, 1, 1], [[0, 0.42, 0], [1.2, 0.5, 0.02], [-0.72, -0.73, 0], [-1.65, -0.60, 0.03],
                            [-0.55, 1.36, 0.01]])
DONOR_WATER = ([8, 1, 1], [[0.0, 0.0, 0.0], [-0.96, 0.08, 0.05], [0.25, 0.93, 0.0]])


def _acid_crystal():
    z, pos = _join((FORMIC, (0.0, 0.0, 0.0)), (DONOR_WATER, (4.0, 0.5, 0.0)))
    return z, pos, np.diag([7.5, 5.0, 4.5])


@pytest.mark.parametrize("system, kind, options", [
    (_water_supercell, 2, {}), (_water_supercell, 2, dict(smooth_hbond=True, smooth_torsion=True)),
    (_water_supercell, 3, {}), (_acid_crystal, 2, {}), (_acid_crystal, 3, {})])
def test_hydrogen_groups_equal_the_whole_image_cluster(system, kind, options, monkeypatch):
    """The hydrogen-bond terms of a cell (waters; a carboxylic acid and a water) by groups of hydrogens, each on
    the atoms that its search reads, equal those of the whole image cluster: one hydrogen per group, a few, and
    all of them, which read fewer atoms than the cluster holds."""
    z, pos, cell = system()
    c = torch.tensor(cell)
    p = torch.tensor(pos)
    radius = cr._cluster_radii(kind, z)[1]
    atom, move, _ = cr._image_cluster(p, c, PBC, radius)
    xs = (p[atom] + move.to(p.dtype) @ c).requires_grad_()
    ids = atom.tolist()
    zs = [z[k] for k in ids]
    own = (move == 0).all(-1).nonzero().squeeze(-1)
    smooth, torsion = options.get("smooth_hbond", False), options.get("smooth_torsion", False)
    if kind == 2:
        whole = cr.pm7_hbond(zs, xs, _tables(), None, smooth, torsion, ids)[own]
    else:
        whole = cr.h4_hbond(zs, xs, _tables(), ids)[own]
    assert float(whole.abs().sum()) > 1e-3
    force = _grad(whole, xs)
    bonded = [k for k, v in enumerate(whole.tolist()) if v != 0.0]
    for size in (1, 150, cr._GROUP_ATOMS):
        monkeypatch.setattr(cr, "_GROUP_ATOMS", size)
        groups = cr._hbond_groups(kind, zs, xs, own, smooth, _tables())
        slots = sorted(s for members, _ in groups for s in members.tolist())
        assert len(slots) == len(set(slots)) and set(bonded) <= set(slots)
        assert all(z[s] == 1 for s in slots)
        assert all(np.all(np.diff(sub) > 0) and len(sub) < len(zs) for _, sub in groups)
        if size == 1:
            assert len(groups) == len(slots) > 1
        grouped = cr._cluster_hbonds(kind, zs, xs, own, ids, _tables(), None, smooth, torsion)
        torch.testing.assert_close(grouped, whole, rtol=1e-14, atol=1e-14)
        torch.testing.assert_close(_grad(grouped, xs), force, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("budget", [2, 50, 1000])
def test_image_searches_in_small_steps_list_the_same(budget, monkeypatch):
    """Image searches split over translations, atoms and partners give the same pairs and images in the same order."""
    z, pos = _crystal()
    x, cell = torch.tensor(pos), torch.tensor(CRYSTAL_CELL)
    pairs, cluster = cr.lattice_pairs(x, cell, PBC, 9.5), cr._image_cluster(x, cell, PBC, 8.0)
    monkeypatch.setattr(cr, "_IMAGE_BUDGET", budget)
    for a, b in zip(cr.lattice_pairs(x, cell, PBC, 9.5) + cr._image_cluster(x, cell, PBC, 8.0), pairs + cluster):
        assert torch.equal(a, b)


# a cell with an imide (NSP2), acetylene (YNE), silanol (Si-O-H), a water and a hydrogen molecule (short H-H)
BONDED_CELL = 9.0 * np.eye(3)
H2 = ([1, 1], [[-0.37, 0.0, 0.0], [0.37, 0.0, 0.0]])


def _kept_grad(e, x):
    """The gradient of the sum of ``e`` in ``x``, keeping the graph (the terms of a group share their inputs)."""
    return torch.autograd.grad(e.sum(), x, retain_graph=True)[0]


def _bonded_crystal():
    return _join((DIFORMAMIDE, (2.0, 2.0, 2.0)), (ACETYLENE, (6.5, 6.5, 2.0)), (SILANOL, (2.0, 6.5, 6.0)),
                 (WATER, (6.5, 2.0, 6.5)), (H2, (6.5, 6.5, 6.5)))


@pytest.mark.parametrize("kind", [1, 2, 3])
def test_atom_groups_equal_the_whole_cluster_for_bonded_terms(kind, monkeypatch):
    """The bonded terms of a cell by groups of atoms, each on the atoms that its terms read, equal those of the
    whole near cluster, as do the corrections: one atom per group, a few, and all of them."""
    z, pos = _bonded_crystal()
    p, c = torch.tensor(pos), torch.tensor(BONDED_CELL)
    hh = torch.tensor(cr.HH_SHORT)
    near_radius, wide_radius = cr._cluster_radii(kind, z)
    atom, move, dist = cr._image_cluster(p, c, PBC, wide_radius)
    inner = (dist <= near_radius).nonzero().squeeze(-1)
    xn = (p[atom] + move.to(p.dtype) @ c)[inner].requires_grad_()
    zn = [z[k] for k in atom[inner].tolist()]
    own = (move[inner] == 0).all(-1).nonzero().squeeze(-1)
    bonds = cr.bond_topology(zn, xn, _tables())
    whole = [cr.yne_correction(zn, xn, bonds)[own], cr.hh_short_correction(zn, xn, hh)[own]]
    if kind == 1:
        whole.append(cr.nsp2_correction(zn, xn, bonds)[own])
    if kind == 2:
        whole.append(cr.si_o_h_correction(zn, xn, bonds)[own])
    assert all(float(e.abs().sum()) > 1e-6 for e in whole)
    counts = [len(bonds[k]) for k in own.tolist()]
    forces = [_kept_grad(e, xn) for e in whole]
    ref = _cell_terms(kind, z, pos, BONDED_CELL, hh_short=hh)
    for size in (1, 10, cr._GROUP_ATOMS):
        monkeypatch.setattr(cr, "_GROUP_ATOMS", size)
        groups = cr._bonded_groups(zn, xn, own, _tables(), True)
        assert sorted(s for members, _ in groups for s in members.tolist()) == list(range(len(z)))
        assert all(len(sub) < len(zn) for _, sub in groups)
        if size == 1:
            assert len(groups) == len(z)
        triple, extra, short, n_bonds = cr._cluster_bonded(kind, zn, xn, own, _tables(), None, False, hh)
        grouped = [triple, short] + ([extra] if kind in (1, 2) else [])
        assert n_bonds == counts
        for e, w, g in zip(grouped, whole, forces):
            torch.testing.assert_close(e, w, rtol=1e-14, atol=1e-14)
            torch.testing.assert_close(_kept_grad(e, xn), g, rtol=1e-10, atol=1e-12)
        torch.testing.assert_close(_cell_terms(kind, z, pos, BONDED_CELL, hh_short=hh), ref, rtol=1e-14, atol=1e-14)


def test_close_pairs_equal_a_dense_search():
    """The pairs of atoms closer than a reach found through boxes are those of the dense distance matrix, ordered
    by row and then by column, for rows and columns that are parts of the atoms, boxes smaller and larger than the
    structure, and no rows."""
    rng = np.random.default_rng(3)
    x = rng.uniform(-6.0, 9.0, size=(300, 3))
    rows, cols = np.sort(rng.choice(300, 120, replace=False)), np.sort(rng.choice(300, 200, replace=False))
    d = np.linalg.norm(x[rows][:, None, :] - x[cols][None, :, :], axis=-1)
    for reach in (0.7, 2.5, 40.0):
        a, b, r = cr._np_close(x, rows, cols, reach)
        p, q = np.nonzero(d < reach)
        assert len(a) > 0 and np.array_equal(a, p) and np.array_equal(b, q)
        np.testing.assert_allclose(r, d[p, q], rtol=0.0, atol=1e-12)
    assert all(len(v) == 0 for v in cr._np_close(x, rows[:0], cols, 2.5))
    assert all(len(v) == 0 for v in cr._np_close(x, rows, cols[:0], 2.5))


def test_reads_grow_by_three_bonds_and_groups_keep_to_their_size(monkeypatch):
    """In a chain of atoms 1 Angstrom apart a center reads the atoms within three bonds of its own; centers share
    a group while its atoms fit the size, a center that reads nothing is left out, and no pairs give no groups."""
    x = np.array([[float(i), 0.0, 0.0] for i in range(9)])
    radius = np.full(9, 0.55)
    g, atom = cr._np_reads(x, np.array([0, 1]), np.array([0, 7]), radius, 0.01)
    assert atom[g == 0].tolist() == [0, 1, 2, 3] and atom[g == 1].tolist() == [4, 5, 6, 7, 8]
    centers = np.array([0, 7, 8])
    monkeypatch.setattr(cr, "_GROUP_ATOMS", 9)
    (members, sub), = cr._np_groups(x, centers, g, atom)
    assert members.tolist() == [0, 1] and sub.tolist() == list(range(9))
    monkeypatch.setattr(cr, "_GROUP_ATOMS", 8)
    first, second = cr._np_groups(x, centers, g, atom)
    assert first[0].tolist() == [0] and first[1].tolist() == [0, 1, 2, 3]
    assert second[0].tolist() == [1] and second[1].tolist() == [4, 5, 6, 7, 8]
    none = cr._np_reads(x, g[:0], atom[:0], radius, 0.01)
    assert len(none[0]) == 0 and cr._np_groups(x, centers, *none) == []


def test_search_kept_to_some_hydrogens_finds_their_bonds_of_the_full_search():
    """The PM7 and H4 searches kept to some hydrogens of a water chain give the candidates of the full search that
    hold one of them, in its order, with and without the cell atoms of the images, on the host and in PyTorch."""
    a = 2.7
    z, pos = _join(*[(WATER, (k * a, 0.0, 0.0)) for k in range(7)])
    x = torch.tensor(pos)
    D = cr.distances(x)
    some = [4, 5, 10]
    two = [3 * (k % 2) + t for k in range(7) for t in (0, 1, 2)]
    for r_xh, cutoff, heavy in [(1.4, 7.0, [7, 8]), (1.15, 5.5, [7, 8, 16])]:
        for ids in (None, two):
            every = cr._hbond_candidates(z, x, D, r_xh, cutoff, heavy, ids)
            kept = cr._hbond_candidates(z, x, D, r_xh, cutoff, heavy, ids, some)
            listed = torch.isin(every[:, 1], torch.tensor(some))
            assert 0 < kept.shape[0] < every.shape[0]
            assert torch.equal(kept, every[listed])
            host = cr._np_hbond_triples(z, pos, D.numpy(), r_xh, cutoff, heavy=tuple(heavy), ids=ids, hydrogens=some)
            assert np.array_equal(host, kept.numpy())
        assert cr._hbond_candidates(z, x, D, r_xh, cutoff, heavy, None, []).shape[0] == 0


def test_amide_torsions_on_the_atoms_they_read_equal_the_whole_cluster():
    """The amide torsions of a cell with an imide, evaluated on the atoms of the image cluster that the term reads,
    are those of the whole cluster (values and forces); a cluster without amides and a zero barrier give none."""
    z, pos = _bonded_crystal()
    p, c = torch.tensor(pos), torch.tensor(BONDED_CELL)
    near_radius = cr._cluster_radii(2, z)[0]
    atom, move, _ = cr._image_cluster(p, c, PBC, near_radius)
    xn = (p[atom] + move.to(p.dtype) @ c).requires_grad_()
    zn = [z[k] for k in atom.tolist()]
    own = (move == 0).all(-1).nonzero().squeeze(-1)
    whole = cr.peptide_torsion(zn, xn, BARRIER)[own]
    read = cr._amide_atoms(zn, xn)
    part = cr._cluster_torsions(zn, xn, own, BARRIER)
    assert float(whole.abs().sum()) > 1e-6 and 0 < len(read) < len(zn) and bool(np.all(np.diff(read) > 0))
    torch.testing.assert_close(part, whole, rtol=1e-14, atol=1e-14)
    torch.testing.assert_close(_kept_grad(part, xn), _kept_grad(whole, xn), rtol=1e-12, atol=1e-12)
    assert float(cr._cluster_torsions(zn, xn, own, 0.0).abs().sum()) == 0.0
    rest = [k for k, v in enumerate(zn) if v in (1, 8)]
    alone = cr._cluster_torsions([zn[k] for k in rest], xn[rest], torch.arange(3), BARRIER)
    assert len(cr._amide_atoms([zn[k] for k in rest], xn[rest])) == 0 and float(alone.abs().sum()) == 0.0


# the stored MOPAC shifts that the PM7 dispersion alone decides: pairs in chains of 100 Angstrom, whose images lie
# beyond every image term of the NDDO part
ISOLATED_PM7 = ("argon pair 5.5, chain 100", "argon pair 6.0, chain 100", "argon pair 6.4, chain 100",
                "argon pair 7.0, chain 100", "neon pair 6.0, chain 100")


@pytest.mark.parametrize("name", ISOLATED_PM7)
def test_pm7_cell_dispersion_equals_stored_mopac_shifts(name):
    """The PM7 corrections of a pair in a long chain cell minus those of the free pair equal MOPAC's shift."""
    _, symbols, xyz, cell, pbc, kind, values = next(c for c in stored.references() if c[0] == name)
    assert kind == "shift"
    z = [atomic_number(s) for s in symbols]
    in_cell = _cell_terms(2, z, xyz, cell, pbc=pbc).sum()
    free = cr.structure_corrections(2, z, torch.tensor(np.asarray(xyz, dtype=np.float64)), _tables(), BARRIER).sum()
    assert abs(float(in_cell - free) - values["PM7"]) < 1e-6


@pytest.mark.parametrize("r", [3.8, 5.5, 6.2, 6.6, 8.0])
def test_cell_dispersion_is_the_molecular_pair_times_the_switch(r):
    """A pair in a large cell has its molecular dispersion times 1 - exp(-(R - 6.5)^2), none from 6.5 Angstrom."""
    z, pos = [18, 18], [[0.0, 0.0, 0.0], [r, 0.0, 0.0]]
    mol = cr.structure_corrections(2, z, torch.tensor(pos), _tables(), BARRIER).sum()
    per = _cell_terms(2, z, pos, 50.0 * np.eye(3)).sum()
    factor = 1.0 - np.exp(-(r - 6.5) ** 2) if r < 6.5 else 0.0
    assert float(mol) < 0.0
    torch.testing.assert_close(per, mol * factor, rtol=1e-12, atol=1e-15)
    torch.testing.assert_close(cr.cell_dispersion_switch(torch.tensor([5.5, 6.5, 7.0])),
                               torch.tensor([1.0 - np.exp(-1.0), 0.0, 0.0]))


def test_cell_dispersion_skips_own_images_and_counts_every_image_of_a_pair():
    """Two argon atoms in a chain cell of 6 Angstrom count both images of their pair within 6.5 Angstrom (2.22 and
    3.78), none of an atom with its own images at 6 Angstrom; one argon alone has no dispersion."""
    chain, pbc = np.diag([6.0, 0.0, 0.0]), (True, False, False)
    two = _cell_terms(2, [18, 18], [[0.0, 0.0, 0.0], [2.22, 0.0, 0.0]], chain, pbc=pbc).sum()
    expect = 0.0
    for r in (2.22, 3.78):
        pair = cr.structure_corrections(2, [18, 18], torch.tensor([[0.0, 0.0, 0.0], [r, 0.0, 0.0]]), _tables(),
                                        BARRIER).sum()
        expect = expect + pair * (1.0 - np.exp(-(r - 6.5) ** 2))
    torch.testing.assert_close(two, expect, rtol=1e-12, atol=1e-15)
    alone = _cell_terms(2, [18], [[0.0, 0.0, 0.0]], np.diag([4.0, 0.0, 0.0]), pbc=pbc)
    assert float(alone.abs().sum()) == 0.0


def test_cell_dispersion_keeps_to_the_neighboring_cells_unless_asked():
    """In a chain of 2.5 Angstrom the pair of two argon atoms (1.0 apart) counts at its nearest image and in the
    cells next to it (1.0, 1.5, 3.5), also when one atom is given three cells away; every image within 6.5
    Angstrom adds two more (4.0, 6.0)."""
    chain, pbc = np.diag([2.5, 0.0, 0.0]), (True, False, False)
    z, pos = [18, 18], [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]

    def pairs(rs):
        e = 0.0
        for r in rs:
            pair = cr.structure_corrections(2, z, torch.tensor([[0.0, 0.0, 0.0], [r, 0.0, 0.0]]), _tables(),
                                            BARRIER).sum()
            e = e + pair * (1.0 - np.exp(-(r - 6.5) ** 2))
        return e

    near = _cell_terms(2, z, pos, chain, pbc=pbc).sum()
    wide = _cell_terms(2, z, pos, chain, pbc=pbc, adjacent_cells=False).sum()
    torch.testing.assert_close(near, pairs((1.0, 1.5, 3.5)), rtol=1e-12, atol=1e-15)
    torch.testing.assert_close(wide, pairs((1.0, 1.5, 3.5, 4.0, 6.0)), rtol=1e-12, atol=1e-15)
    drifted = _cell_terms(2, z, [[0.0, 0.0, 0.0], [1.0 + 3 * 2.5, 0.0, 0.0]], chain, pbc=pbc).sum()
    torch.testing.assert_close(drifted, near, rtol=1e-12, atol=1e-15)


def test_nearest_pairs_take_each_pair_once_at_its_nearest_image():
    """Every ordered pair of different atoms once at its shortest image, the reverse pair at the opposite one, and
    a tie once."""
    cell = torch.tensor([[4.1, 0.0, 0.0], [1.3, 3.7, 0.0], [-0.9, 0.8, 4.4]])
    x = torch.tensor([[0.1, 0.2, 0.3], [1.9, 0.4, 2.2], [3.5, 3.1, 0.7], [-0.6, 2.4, 5.1], [9.0, -4.0, 1.0]])
    i, j, n = cr.nearest_pairs(x, cell, PBC)
    assert sorted(zip(i.tolist(), j.tolist())) == [(a, b) for a in range(5) for b in range(5) if a != b]
    r = (x[j] + n.to(x.dtype) @ cell - x[i]).norm(dim=-1)
    wide = torch.cartesian_prod(*[torch.arange(-6, 7)] * 3).to(x.dtype) @ cell
    shortest = (x[j][:, None, :] + wide[None, :, :] - x[i][:, None, :]).norm(dim=-1).min(-1).values
    torch.testing.assert_close(r, shortest, rtol=0.0, atol=1e-12)
    move = {(a, b): tuple(m) for a, b, m in zip(i.tolist(), j.tolist(), n.tolist())}
    assert all(move[(b, a)] == tuple(-v for v in m) for (a, b), m in move.items())
    i, j, n = cr.nearest_pairs(torch.tensor([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]]), torch.diag(torch.tensor([6.0, 0, 0])),
                               torch.tensor([True, False, False]))
    assert i.tolist() == [0, 1] and j.tolist() == [1, 0] and torch.equal(n[0], -n[1])


@pytest.mark.parametrize("ewald", [False, True])
def test_d3_edges_of_a_cell(ewald):
    """PM6-ORG's D3 edges: a molecule keeps its pairs; a cell has one edge per pair of different atoms at its nearest
    image and none of an atom with its own images, or (Ewald) every image within the reach of the D3 cutoffs, own
    images included."""
    z, pos = _crystal()
    data = collate([_graph(*FORMAMIDE), _graph(z, pos, CRYSTAL_CELL)])
    src, dst = all_pairs(data.batch)
    reach = methods._d3_reach(PM6ORG().d3)
    edges, vec = methods._d3_edges(data, data.pos, src, dst, methods._periodic_structures(data), ewald, reach)
    m = len(FORMAMIDE[0])
    molecule = edges[0] < m
    assert int(molecule.sum()) == m * (m - 1) and bool((edges[1][molecule] < m).all())
    a, b, v = edges[0][~molecule] - m, edges[1][~molecule] - m, vec[~molecule]
    x, cell = torch.tensor(pos), torch.tensor(CRYSTAL_CELL)
    if ewald:
        i, j, n = cr.lattice_pairs(x, cell, PBC, reach)
        assert a.shape[0] == i.shape[0] and bool((a == b).any())
        torch.testing.assert_close(v, x[j] + n.to(x.dtype) @ cell - x[i])
    else:
        assert bool((a != b).all())
        assert sorted(zip(a.tolist(), b.tolist())) == [(p, q) for p in range(len(z)) for q in range(len(z)) if p != q]
        i, j, n = cr.lattice_pairs(x, cell, PBC, 12.0)
        r = (x[j] + n.to(x.dtype) @ cell - x[i]).norm(dim=-1)
        for p, q, length in zip(a.tolist(), b.tolist(), v.norm(dim=-1).tolist()):
            assert abs(length - float(r[(i == p) & (j == q)].min())) < 1e-12


def test_pm6_org_d3_of_a_cell_follows_the_lattice_sum():
    """PM6-ORG's corrections of a small cell differ between the nearest-image D3 and the sum over every image."""
    z, pos = _crystal()
    g = collate([_graph(z, pos, CRYSTAL_CELL)])
    near = PM6ORG().corrections(g, g.pos).sum()
    every = PM6ORG(lattice_sum="ewald").corrections(g, g.pos).sum()
    assert bool(torch.isfinite(every)) and abs(float(every - near)) > 1e-4


@pytest.mark.parametrize("lattice_sum", ["cutoff", "ewald"])
def test_pm6_org_cell_corrections_keep_bonds_across_a_face(lattice_sum):
    """PM6-ORG's corrections (D3 with its coordination numbers, H4, H-H) of a cell stay when atoms move by lattice
    vectors, bonds then crossing the cell faces."""
    model = PM6ORG(lattice_sum=lattice_sum)
    z, pos = _crystal()
    moved = pos.copy()
    moved[3] += CRYSTAL_CELL[0]                             # the formyl hydrogen into the next cell
    moved[7] -= CRYSTAL_CELL[1] + CRYSTAL_CELL[2]           # a water hydrogen apart from its oxygen
    energies = []
    for p in (pos, moved):
        g = collate([_graph(z, p, CRYSTAL_CELL)])
        energies.append(model.corrections(g, g.pos).sum())
    torch.testing.assert_close(energies[1], energies[0], rtol=1e-10, atol=1e-10)
