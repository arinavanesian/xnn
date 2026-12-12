"""NDDO SCF (sqmnn): integrals with separate Coulomb and exchange copies.

A periodic cell sums different images of a pair into its Coulomb and exchange terms, so the one- and
two-center integrals may carry the two copies on a leading axis. Two equal copies give exactly the
unsplit results; different copies route each copy to its own term, in every form the SCF accepts.
"""
import numpy as np
import pytest
import torch

from xnn.common.data import collate, structure_to_graph
from xnn.sqmnn.models import PM6, nddo, scf

# formaldehyde and a water dimer: s and p shells, more than one structure, pairs of mixed orbital counts
FORMALDEHYDE = ([[0.0, 0.0, 0.0], [0.0, 0.0, 1.21], [0.94, 0.0, -0.54], [-0.94, 0.0, -0.54]], [6, 8, 1, 1])
WATER_DIMER = ([[0.0, 0.0, 0.12], [0.0, 0.76, -0.47], [0.05, -0.75, -0.49], [2.9, 0.1, 0.0], [3.4, 0.8, 0.3],
                [3.3, -0.7, 0.2]], [8, 1, 1, 8, 1, 1])


@pytest.fixture(autouse=True)
def _f64():
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(prev)


def _structure(pos, z):
    return {"pos": torch.as_tensor(np.asarray(pos, dtype=np.float64)), "atomic_numbers": np.asarray(z),
            "total_charge": 0.0}


def _inputs(monkeypatch):
    """Layout, core Hamiltonian, one- and two-center integrals and electron counts of a two-structure batch."""
    calls = []

    def record(*args, **kwargs):
        calls.append(args)
        return scf.run_scf(*args, **kwargs)
    graph = collate([structure_to_graph(_structure(*FORMALDEHYDE), 0.1),
                     structure_to_graph(_structure(*WATER_DIMER), 0.1)])
    with monkeypatch.context() as m:
        m.setattr(nddo, "run_scf", record)
        PM6(reuse_density=False)(graph)
    layout, H, W1, W2, n_alpha, n_beta, uhf, guess = calls[0][:8]
    return layout, H.detach(), W1.detach(), W2.detach(), n_alpha, n_beta, uhf, guess


def _grouped(layout, W2):
    """The 1-D grouped form of padded two-center integrals ``(P, k, k, k, k)``."""
    return torch.cat([W2[rows, :ka, :ka, :kb, :kb].reshape(-1) for ka, kb, rows, _, _ in layout.pair_groups()])


def _density(layout, seed=0):
    """A symmetric density ``(1, B, n, n)`` on the real basis functions."""
    g = torch.Generator().manual_seed(seed)
    n = layout.n_basis
    P = torch.rand(layout.n_struct, n, n, generator=g)
    P = P + P.transpose(-1, -2)
    mask = layout.valid[:, :, None] & layout.valid[:, None, :]
    return torch.where(mask, P, torch.zeros_like(P)).unsqueeze(0)


def _fock(layout, W1, W2, P):
    return scf.two_electron_fock(layout, scf.pack_one_center(W1), scf.pack_pairs(layout, W2), P, False)


def test_split_detection():
    """Only the shapes of the split forms count as split."""
    assert not scf.is_split(torch.zeros(3, 4, 4, 4, 4), True)
    assert scf.is_split(torch.zeros(2, 3, 4, 4, 4, 4), True)
    assert not scf.is_split(torch.zeros(5, 4, 4, 4, 4), False)
    assert not scf.is_split(torch.zeros(10), False)
    assert scf.is_split(torch.zeros(2, 5, 4, 4, 4, 4), False)
    assert scf.is_split(torch.zeros(2, 10), False)


def test_equal_copies_pack_exactly_as_unsplit(monkeypatch):
    """Two equal copies pack to the same Coulomb and exchange matrices as one tensor, bit for bit."""
    layout, _, W1, W2, *_ = _inputs(monkeypatch)
    one, one_split = scf.pack_one_center(W1), scf.pack_one_center(torch.stack([W1, W1]))
    for key in ("coulomb", "exchange"):
        assert torch.equal(one[key], one_split[key])
    for W in (W2, _grouped(layout, W2)):
        for (ka, kb, _, c, x), (ka2, kb2, _, c2, x2) in zip(scf.pack_pairs(layout, W),
                                                            scf.pack_pairs(layout, torch.stack([W, W]))):
            assert (ka, kb) == (ka2, kb2)
            assert torch.equal(c, c2) and torch.equal(x, x2)


def test_each_copy_feeds_its_own_term(monkeypatch):
    """The Coulomb copy alone and the exchange copy alone add up to the split Fock matrix, and equal copies
    give the unsplit one; for the padded and the grouped two-center forms."""
    layout, _, W1, W2, *_ = _inputs(monkeypatch)
    P = _density(layout)
    g = torch.Generator().manual_seed(1)
    W1x = W1 * (1.0 + torch.rand(W1.shape, generator=g))
    W2x = W2 * (1.0 + torch.rand(W2.shape, generator=g))
    zero1, zero2 = torch.zeros_like(W1), torch.zeros_like(W2)
    ref = _fock(layout, W1, W2, P)
    for form in (lambda W: W, lambda W: _grouped(layout, W)):
        same = _fock(layout, torch.stack([W1, W1]), torch.stack([form(W2), form(W2)]), P)
        assert torch.allclose(same, ref, rtol=0.0, atol=1e-13)
        both = _fock(layout, torch.stack([W1, W1x]), torch.stack([form(W2), form(W2x)]), P)
        coulomb = _fock(layout, torch.stack([W1, zero1]), torch.stack([form(W2), form(zero2)]), P)
        exchange = _fock(layout, torch.stack([zero1, W1x]), torch.stack([form(zero2), form(W2x)]), P)
        assert torch.allclose(both, coulomb + exchange, rtol=0.0, atol=1e-12)
        # the exchange copy changes the result, so the copies are not mixed up
        assert not torch.allclose(both, same, rtol=0.0, atol=1e-6)


def test_coulomb_copy_only_reaches_diagonal_blocks(monkeypatch):
    """A Coulomb copy with a zero exchange copy leaves the off-diagonal atom blocks of the Fock matrix zero."""
    layout, _, W1, W2, *_ = _inputs(monkeypatch)
    P = _density(layout, seed=3)
    G = _fock(layout, torch.stack([W1, torch.zeros_like(W1)]), torch.stack([W2, torch.zeros_like(W2)]), P)[0]
    atom_of = torch.full((layout.n_struct, layout.n_basis), -1, dtype=torch.long)
    for a in range(layout.ao.shape[0]):
        for orb in layout.ao[a].tolist():
            if orb < layout.n_basis:
                atom_of[layout.atom_struct[a], orb] = a
    off = (atom_of[:, :, None] != atom_of[:, None, :]) & (atom_of[:, :, None] >= 0) & (atom_of[:, None, :] >= 0)
    assert float(G[off].abs().max()) == 0.0
    assert float(G[~off].abs().max()) > 0.0


def test_restrict_keeps_both_copies(monkeypatch):
    """Restricting the split integrals to some structures restricts each copy as the unsplit form would."""
    layout, H, W1, W2, *_ = _inputs(monkeypatch)
    W1x, W2x = 2.0 * W1, 3.0 * W2
    idx = torch.tensor([1, 0, 1])
    _, _, w1, w2, _ = scf.restrict(layout, idx, H, W1, W2)
    _, _, w1x, w2x, _ = scf.restrict(layout, idx, H, W1x, W2x)
    for W2form, W2xform in ((W2, W2x), (_grouped(layout, W2), _grouped(layout, W2x))):
        _, _, s1, s2, _ = scf.restrict(layout, idx, H, torch.stack([W1, W1x]), torch.stack([W2form, W2xform]))
        assert torch.equal(s1[0], w1) and torch.equal(s1[1], w1x)
        assert torch.equal(s2[0], w2) and torch.equal(s2[1], w2x)


def test_scf_with_equal_copies_matches_unsplit(monkeypatch):
    """A full SCF on equal copies converges to the unsplit density and energy."""
    layout, H, W1, W2, n_alpha, n_beta, uhf, guess = _inputs(monkeypatch)
    ref = scf.run_scf(layout, H, W1, W2, n_alpha, n_beta, uhf, guess)
    out = scf.run_scf(layout, H, torch.stack([W1, W1]), torch.stack([W2, W2]), n_alpha, n_beta, uhf, guess)
    assert bool(out.converged.all())
    assert torch.allclose(out.densities, ref.densities, rtol=0.0, atol=1e-10)
    assert torch.allclose(out.electronic, ref.electronic, rtol=0.0, atol=1e-10)
    F_ref = scf.fock_matrices(layout, H, W1, W2, ref.densities, uhf)
    F_out = scf.fock_matrices(layout, H, torch.stack([W1, W1]), torch.stack([W2, W2]), out.densities, uhf)
    assert torch.allclose(scf.electronic_energy(H, F_out, out.densities, uhf),
                          scf.electronic_energy(H, F_ref, ref.densities, uhf), rtol=0.0, atol=1e-10)


def test_split_packing_is_scriptable():
    """The packing functions keep their TorchScript form."""
    torch.jit.script(scf.is_split)
    scripted = torch.jit.script(scf.pack_one_center)
    W1 = torch.rand(3, 4, 4, 4, 4)
    for W in (W1, torch.stack([W1, 2.0 * W1])):
        for key in ("coulomb", "exchange"):
            assert torch.equal(scripted(W)[key], scf.pack_one_center(W)[key])
