"""Self-consistent field of the NDDO Hamiltonian, batched over structures.

The basis is orthonormal (zero differential overlap), so the Roothaan-Hall
equations are ordinary eigenvalue problems ``F C = C e``. A batch of
structures is solved together: every structure's matrices are padded to the
largest basis, padding orbitals get a large diagonal so they stay empty, and
the Fock matrix is assembled from atom blocks:

* one-center: ``F_mu nu += sum_la si P_la si [(mu nu|la si) - 1/2 (mu la|nu si)]``
  over the atom's own orbitals, plus the Coulomb term ``sum_B (mu nu|la si)_AB
  P_la si`` of every other atom;
* two-center: ``F_mu la -= 1/2 sum_nu si (mu nu|la si)_AB P_nu si``;

(spin-unrestricted: the Coulomb term from the total density and the
exchange terms, without the factor 1/2, from each spin density).
Convergence is accelerated with Pulay's DIIS on the commutator ``FP - PF``. A run that stops improving goes
on with plain level-shifted iterations (see :func:`solve_scf`).

:class:`SCFDensity` returns the converged densities as a differentiable
function of the core Hamiltonian and the two-electron integrals: its
backward pass solves the coupled-perturbed (linear-response) equations, so
properties that depend on the density (dipole moments, charges, forces of
force-trained parameters) have exact parameter gradients.
"""
import warnings
import weakref
from typing import Callable, Dict, List, NamedTuple, Optional, Tuple, Union

import torch
from torch import Tensor

from xnn.common.models.fast import graph_capture

from . import compiled_cpu, scf_cpp, scf_host
from .bond_order import (
    BondOrder,
    cloned,
    fock_host,
    kernel,
    kernel_at,
    kernel_host,
    linearized,
    linearized_host,
    total_density,
    with_values,
)
from .bond_order import fock as bond_order_fock
from .bond_order import index as bond_order_index
from .bond_order import load as load_bond_order
from .graphed import GraphedFunction, synchronizes
from .scf_host import energy_round_off, gradient_tolerance, guarded_density

PAD_ENERGY = 1.0e4   # diagonal of the padding orbitals (eV)
# below this many pairs, all pairs form one group padded to the largest orbital count (fewer, larger operations),
# per device type (measured crossovers; a GPU is bound by kernel launches longer), and on a CPU with one or two
# threads, where the padding's arithmetic weighs sooner (see group_min_pairs)
GROUP_MIN_PAIRS = {"cpu": 1500, "cuda": 15000}
GROUP_MIN_PAIRS_THREADS = {1: 300, 2: 900}
# below this basis size the iterations diagonalize in full (cheaper than the orbital rotations), per device type
PSEUDO_MIN_BASIS = {"cpu": 110, "cuda": 48}
# below this largest density change the iterations rotate the previous orbitals (on a GPU a full diagonalization
# costs several rotated iterations, so it rotates earlier)
PSEUDO_THRESHOLD = {"cpu": 0.05, "cuda": 0.5}
# the same for the quasi-Newton rotations (``quasi_newton``), whose extrapolated steps stay stable further from
# convergence
QUASI_NEWTON_THRESHOLD = {"cpu": 0.2, "cuda": 0.5}
# whether a warm start (the previous geometry's orbitals given) rotates them from its first iteration instead of
# first diagonalizing the Fock matrix of the previous density
WARM_ORBITALS = {"cpu": False, "cuda": True}
# evaluations of a batch composition launched before its CUDA graphs are captured (a capture costs about as much
# as ten replays save, so compositions met once or twice never pay for one)
CAPTURE_AFTER = 2
# iterations without a new smallest density change (after the smeared ones) after which a run counts as stalled and
# goes on with level-shifted iterations (see solve_scf); 0 never
STALL_PATIENCE = 40
# the shift (eV) of the virtual orbitals in those iterations
LEVEL_SHIFT = 1.0
# the density change below which those iterations hand the run back to extrapolated (DIIS) ones
STALL_SETTLED = 1e-4
# the stability check of a converged solution (see stabilize): the lowest orbital-Hessian eigenvalue (eV) below
# which it counts as unstable, the residual norms (eV) at which that eigenvalue has converged (above it, and below it
# where the eigenvector is followed), the most Davidson iterations and subspace vectors, the rounds of following,
# the line step's grid (steps of STABILITY_STEP along the unit rotation) and the most descent steps after it
STABILITY_THRESHOLD = 1e-2
STABILITY_RESIDUAL = 1e-2
STABILITY_REFINED = 1e-4
STABILITY_ITERATIONS = 60
STABILITY_SUBSPACE = 16
STABILITY_ROUNDS = 3
STABILITY_STEP = 0.1
STABILITY_STEPS = 20
STABILITY_DESCENT = 30
#: Fraction of a GPU's memory that the CUDA graphs of one model may hold (see :class:`SCFGraphCache`); compositions
#: met when it is taken run launched.
GRAPH_MEMORY = 0.2


def _host_eigh(n: int, count: int = 1) -> bool:
    """Whether ``count`` eigenvalue problems of ``n`` basis functions on a GPU are solved on the host: one or two
    small matrices (LAPACK, with the two transfers, is faster there than the GPU solver; a batch is not)."""
    return count <= 2 and count * n <= 200


def eigh(A: Tensor) -> Tuple[Tensor, Tensor]:
    """``torch.linalg.eigh`` of symmetric matrices; on a GPU one or two small ones on the host (see
    :func:`_host_eigh`; never inside a CUDA graph)."""
    count = 1
    for d in A.shape[:-2]:
        count *= d
    if A.is_cuda and _host_eigh(A.shape[-1], count):
        if not torch.jit.is_scripting():
            return _eigh_on_host(A)
        e, v = torch.linalg.eigh(A.cpu())
        return e.to(A.device), v.to(A.device)
    return torch.linalg.eigh(A)


def _eigh_on_host(A: Tensor) -> Tuple[Tensor, Tensor]:
    """``torch.linalg.eigh`` of ``A`` on the host, or with the solver of its own device where LAPACK reports that
    it did not converge, so that one rare solver failure does not stop the SCF."""
    try:
        e, v = torch.linalg.eigh(A.cpu())
    except torch.linalg.LinAlgError:
        return torch.linalg.eigh(A)
    return e.to(A.device), v.to(A.device)


def _per_device(limit, device: torch.device) -> int:
    return limit.get(device.type, limit["cuda"]) if isinstance(limit, dict) else limit


def _pseudo_min_basis(H: Tensor) -> int:
    """The basis size from which the iterations on ``H`` rotate the orbitals: :data:`PSEUDO_MIN_BASIS` of the
    device, or the host's own where they run on the host (see :mod:`.scf_host`) and it is smaller."""
    limit = _per_device(PSEUDO_MIN_BASIS, H.device)
    if not torch.jit.is_scripting():
        if scf_host.fits(H):
            return min(limit, scf_host.HOST_PSEUDO_MIN_BASIS)
    return limit


def group_min_pairs(device: torch.device) -> int:
    """The pair count below which the pairs on ``device`` form one padded group (:data:`GROUP_MIN_PAIRS`, or
    :data:`GROUP_MIN_PAIRS_THREADS` on a CPU with that many threads)."""
    if isinstance(GROUP_MIN_PAIRS, dict) and device.type == "cpu":
        threads = torch.get_num_threads()
        if threads in GROUP_MIN_PAIRS_THREADS:
            return GROUP_MIN_PAIRS_THREADS[threads]
    return _per_device(GROUP_MIN_PAIRS, device)


class Layout:
    """Index maps between atom blocks and the padded dense matrices.

    Attributes
    ----------
    n_struct, n_basis : int
        Structures in the batch and the padded basis size.
    k : int
        Orbitals per atom block (1, 4 or 9).
    atom_struct : Tensor
        Structure of every atom ``(N,)``.
    ao : Tensor
        Basis index of every atom orbital ``(N, k)``; ``n_basis`` (the sink
        row) for the orbitals an atom does not have.
    pair_a, pair_b : Tensor
        Atoms of every pair ``(P,)``.
    valid : Tensor
        Real (non-padding) basis functions ``(B, n_basis)``.
    group_min_pairs : int
        Below this many pairs, one padded group of all pairs (:meth:`pair_groups`); by default
        :data:`GROUP_MIN_PAIRS` of the device (see :func:`group_min_pairs`).
    """

    def __init__(self, n_struct: int, n_basis: int, k: int, atom_struct: Tensor, ao: Tensor, pair_a: Tensor,
                 pair_b: Tensor, valid: Tensor, group_min_pairs: int = -1):
        self.n_struct = n_struct
        self.n_basis = n_basis
        self.k = k
        self.atom_struct = atom_struct
        self.ao = ao
        self.pair_a = pair_a
        self.pair_b = pair_b
        self.valid = valid
        self.group_min_pairs = group_min_pairs
        self.padded_pairs = False
        # one padded group of all pairs whatever the orbital counts (the shapes of a bucket, see layout_tensors)
        self.fixed = False
        # caches (typed for TorchScript, which takes attribute types from these values)
        self._groups = torch.jit.annotate(Optional[List[Tuple[int, int, Tensor, Tensor, Tensor]]], None)
        self._group_maps = torch.jit.annotate(Optional[List[Dict[str, Tensor]]], None)
        self._dense_grouped = torch.jit.annotate(Optional[Tensor], None)
        self._dense_padded = torch.jit.annotate(Optional[Tensor], None)
        self._atom_index = torch.jit.annotate(Optional[Tensor], None)

    def flat(self, struct: Tensor, rows: Tensor, cols: Tensor) -> Tensor:
        n = self.n_basis + 1
        return (struct * n + rows) * n + cols

    def gather_atom(self, M: Tensor, with_sink: bool = False) -> Tensor:
        """Diagonal atom blocks ``(N, k, k)`` of padded matrices ``(B, n, n)`` (``(B, n + 1, n + 1)`` with the
        sink row and column of :meth:`_with_sink` when ``with_sink``)."""
        full = (M if with_sink else self._with_sink(M)).reshape(-1)
        return full.index_select(0, self.atom_index()).reshape(-1, self.k, self.k)

    def atom_index(self) -> Tensor:
        """Flat indices of the diagonal atom blocks in the matrices with the sink row and column."""
        idx = self._atom_index
        if idx is None:
            idx = self.flat(self.atom_struct[:, None, None], self.ao[:, :, None], self.ao[:, None, :]).reshape(-1)
            self._atom_index = idx
        return idx

    def gather_pair(self, M: Tensor) -> Tensor:
        """Off-diagonal blocks ``(P, k, k)`` (rows on atom A, columns on atom B)."""
        full = self._with_sink(M).reshape(-1)
        s = self.atom_struct[self.pair_a]
        idx = self.flat(s[:, None, None], self.ao[self.pair_a][:, :, None],
                        self.ao[self.pair_b][:, None, :])
        return full.index_select(0, idx.reshape(-1)).reshape(idx.shape)

    def scatter(self, atom_blocks: Tensor, pair_blocks: Tensor) -> Tensor:
        """Padded symmetric matrices from atom blocks ``(N, k, k)`` and (A, B) pair blocks ``(P, k, k)``."""
        src = torch.cat([atom_blocks.reshape(-1), pair_blocks.reshape(-1), atom_blocks.new_zeros(1)])
        out = src.index_select(0, self._dense_map(False))
        return out.reshape(self.n_struct, self.n_basis, self.n_basis)

    def _dest(self, s: Tensor, rows: Tensor, cols: Tensor) -> Tensor:
        # flat index of (s, rows, cols), -1 for the sink of the orbitals an atom does not have
        nb = self.n_basis
        return torch.where((rows < nb) & (cols < nb), (s * nb + rows) * nb + cols, -1).reshape(-1)

    def _dense_map(self, grouped: bool) -> Tensor:
        """For every element of the dense matrices, its entry in the concatenated atom and pair blocks of
        :meth:`scatter` (the trailing zero where no block reaches). Each element has at most one: the atom blocks
        sit on the diagonal, a pair's blocks (A, B) and (B, A) off it."""
        cached = self._dense_grouped if grouped else self._dense_padded
        if cached is not None:
            return cached
        nb, device = self.n_basis, self.ao.device
        blocks: List[Tuple[Tensor, Tensor, int, int]] = []
        if grouped:
            for ka, kb, _, ia, ib in self.pair_groups():
                blocks.append((ia, ib, ka, kb))
        else:
            blocks.append((self.pair_a, self.pair_b, self.k, self.k))
        d_atom = self._dest(self.atom_struct[:, None, None], self.ao[:, :, None], self.ao[:, None, :])
        d_ab, d_ba = [d_atom], [torch.full_like(d_atom, -1)]
        for ia, ib, ka, kb in blocks:
            s = self.atom_struct[ia][:, None, None]
            ra, rb = self.ao[ia, :ka], self.ao[ib, :kb]
            d_ab.append(self._dest(s, ra[:, :, None], rb[:, None, :]))
            d_ba.append(self._dest(s, rb[:, None, :], ra[:, :, None]))
        total = 0
        for d in d_ab:
            total += d.shape[0]
        src = torch.arange(total, device=device)
        m = torch.full((self.n_struct * nb * nb,), total, dtype=torch.long, device=device)
        for d in (torch.cat(d_ab), torch.cat(d_ba)):
            keep = d >= 0
            m[d[keep]] = src[keep]
        if grouped:
            self._dense_grouped = m
        else:
            self._dense_padded = m
        return m

    def _with_sink(self, M: Tensor) -> Tensor:
        return torch.nn.functional.pad(M, [0, 1, 0, 1])

    def pair_groups(self) -> List[Tuple[int, int, Tensor, Tensor, Tensor]]:
        """The pairs by the orbital counts of their atoms: ``(ka, kb, rows, atoms A, atoms B)`` per group; below
        :attr:`group_min_pairs` pairs one group of all, padded to ``k`` (:attr:`padded_pairs`)."""
        groups = self._groups
        if groups is None and self.fixed:
            self.padded_pairs = True
            rows = torch.arange(self.pair_a.shape[0], device=self.pair_a.device)
            made_fixed: List[Tuple[int, int, Tensor, Tensor, Tensor]] = [(self.k, self.k, rows, self.pair_a,
                                                                           self.pair_b)]
            self._groups = made_fixed
            return made_fixed
        if groups is None:
            n_orb = (self.ao < self.n_basis).sum(1)
            key = n_orb[self.pair_a] * 16 + n_orb[self.pair_b]
            codes = torch.jit.annotate(List[int], torch.unique(key).tolist())
            limit = self.group_min_pairs
            if limit < 0:
                limit = 15000 if key.is_cuda else 1500            # GROUP_MIN_PAIRS
            self.padded_pairs = len(codes) > 1 and self.pair_a.shape[0] < limit
            made: List[Tuple[int, int, Tensor, Tensor, Tensor]] = []
            if self.padded_pairs:
                rows = torch.arange(self.pair_a.shape[0], device=key.device)
                made.append((self.k, self.k, rows, self.pair_a, self.pair_b))
            else:
                for code in codes:
                    rows = (key == code).nonzero().squeeze(-1)
                    made.append((code // 16, code % 16, rows, self.pair_a[rows], self.pair_b[rows]))
            self._groups = made
            return made
        return groups

    def pair_group_maps(self) -> List[Dict[str, Tensor]]:
        """Per group of :meth:`pair_groups`, flat indices into the dense matrices of the blocks ``(A, A)``,
        ``(B, B)`` and ``(A, B)`` of its pairs, and into the atom blocks ``(N, k, k)`` of ``(A, A)`` and
        ``(B, B)``. A padded group indexes matrices with the sink row and column (:meth:`_with_sink`)."""
        maps = self._group_maps
        if maps is None:
            groups = self.pair_groups()
            nb, k = self.n_basis + (1 if self.padded_pairs else 0), self.k
            made: List[Dict[str, Tensor]] = []
            for ka, kb, _, ia, ib in groups:
                s = self.atom_struct[ia][:, None, None]
                oa, ob = self.ao[ia, :ka], self.ao[ib, :kb]
                ra, rb = torch.arange(ka, device=s.device), torch.arange(kb, device=s.device)
                m: Dict[str, Tensor] = {
                    "aa": ((s * nb + oa[:, :, None]) * nb + oa[:, None, :]).reshape(-1),
                    "bb": ((s * nb + ob[:, :, None]) * nb + ob[:, None, :]).reshape(-1),
                    "ab": ((s * nb + oa[:, :, None]) * nb + ob[:, None, :]).reshape(-1),
                    "acc_a": ((ia[:, None, None] * k + ra[:, None]) * k + ra[None, :]).reshape(-1),
                    "acc_b": ((ib[:, None, None] * k + rb[:, None]) * k + rb[None, :]).reshape(-1)}
                made.append(m)
            self._group_maps = made
            return made
        return maps


PackedPairs = List[Tuple[int, int, Dict[str, Tensor], Tensor, Tensor]]

_MAP_KEYS = ("aa", "bb", "ab", "acc_a", "acc_b")


def layout_tensors(layout: Layout) -> List[Tensor]:
    """Every index tensor of a layout of fixed shapes (:attr:`Layout.fixed`), its maps included: the inputs of
    the graphs of a bucket, which replay for any batch of its shapes (see :func:`layout_from_tensors`)."""
    group = layout.pair_groups()[0]
    maps = layout.pair_group_maps()[0]
    if layout._atom_index is None:
        layout._atom_index = layout.flat(layout.atom_struct[:, None, None], layout.ao[:, :, None],
                                         layout.ao[:, None, :]).reshape(-1)
    return ([layout.atom_struct, layout.ao, layout.pair_a, layout.pair_b, layout.valid, layout._atom_index,
             layout._dense_map(True), group[2]] + [maps[key] for key in _MAP_KEYS])


def layout_from_tensors(n_struct: int, n_basis: int, k: int, tensors: List[Tensor]) -> Layout:
    """A layout of fixed shapes on the tensors of :func:`layout_tensors` (nothing derived from their values, so
    that it works inside a CUDA graph capture)."""
    atom_struct, ao, pair_a, pair_b, valid, atom_index, dense, rows = tensors[:8]
    layout = Layout(n_struct, n_basis, k, atom_struct, ao, pair_a, pair_b, valid)
    layout.fixed = True
    layout.padded_pairs = True
    layout._groups = [(k, k, rows, pair_a, pair_b)]
    layout._group_maps = [dict(zip(_MAP_KEYS, tensors[8:]))]
    layout._atom_index = atom_index
    layout._dense_grouped = layout._dense_padded = dense
    return layout


IndexSpec = List[Tuple[int, int, List[int], torch.dtype]]


def pack_index(tensors: List[Tensor]) -> Tuple[Tensor, IndexSpec]:
    """Tensors in one byte buffer (the wider types first, so that every one stays aligned) and the offsets,
    sizes, shapes and types of :func:`unpack_index`: one copy moves them all."""
    spec: IndexSpec = [(0, 0, [], torch.uint8) for _ in tensors]
    parts: List[Tensor] = []
    offset = 0
    for i in sorted(range(len(tensors)), key=lambda j: -tensors[j].element_size()):
        t = tensors[i]
        raw = t.contiguous().reshape(-1).view(torch.uint8)
        spec[i] = (offset, int(raw.numel()), list(t.shape), t.dtype)
        parts.append(raw)
        offset += int(raw.numel())
    return torch.cat(parts), spec


def unpack_index(buffer: Tensor, spec: IndexSpec) -> List[Tensor]:
    """The tensors of :func:`pack_index` as views of ``buffer``."""
    return [buffer[o:o + n].view(dtype).view(shape) for o, n, shape, dtype in spec]


def static_layout(layout: Layout) -> Layout:
    """A copy of a fixed-shape layout on buffers of its own (filled by :func:`load_layout`)."""
    return layout_from_tensors(layout.n_struct, layout.n_basis, layout.k,
                               [t.clone() for t in layout_tensors(layout)])


def load_layout(dst: Layout, src: Layout) -> None:
    """Copy the index tensors of ``src`` into the buffers of ``dst`` (layouts of the same shapes)."""
    for a, b in zip(layout_tensors(dst), layout_tensors(src)):
        a.copy_(b)


def _fixed_shapes(layout: Layout, H: Tensor, filled: int,
                  blocks: List[Optional[int]]) -> Tuple[int, List[Optional[int]]]:
    """The occupied orbital count and the per-spin shared counts of an SCF; for a fixed-shape layout (a bucket)
    every orbital and no shared count, so that nothing depends on the batch's electrons."""
    if not layout.fixed:
        return filled, blocks
    shared = torch.jit.annotate(List[Optional[int]], [])
    for _ in blocks:
        shared.append(None)
    return int(H.shape[-1]), shared


def _group_sizes(layout: Layout) -> List[int]:
    """The number of two-center integrals of each group of :meth:`Layout.pair_groups` at its own size."""
    sizes: List[int] = []
    for ka, kb, rows, _, _ in layout.pair_groups():
        sizes.append(int(rows.shape[0]) * ka * ka * kb * kb)
    return sizes


def is_split(W: Tensor, one_center: bool) -> bool:
    """Whether integrals carry separate Coulomb and exchange copies on a leading axis of two: one-center
    ``(2, N, k, k, k, k)``, two-center ``(2, P, k, k, k, k)`` or, grouped, ``(2, L)``. A periodic cell uses
    the split form, since its Coulomb and exchange terms sum different images of each pair."""
    if one_center:
        return W.dim() == 6
    return W.dim() == 6 or W.dim() == 2


def _pair_group_blocks(layout: Layout, W2: Tensor) -> List[Tensor]:
    """The integrals ``(P_g, ka, ka, kb, kb)`` of each pair group from one unsplit form of :func:`pack_pairs`."""
    groups = layout.pair_groups()
    pieces = torch.jit.annotate(List[Tensor], [])
    if W2.dim() == 1:
        pieces = W2.split(_group_sizes(layout))
    out: List[Tensor] = []
    for g in range(len(groups)):
        ka, kb, rows = groups[g][0], groups[g][1], groups[g][2]
        if len(pieces) > 0:
            Wg = pieces[g].view(-1, ka, ka, kb, kb)
        # one group of all pairs in order (the padded form) is a view
        elif layout.padded_pairs:
            Wg = W2[:, :ka, :ka, :kb, :kb]
        elif W2.is_cuda:
            # index_select: its backward adds atomically (that of indexing sorts the indices)
            Wg = W2[:, :ka, :ka, :kb, :kb].index_select(0, rows)
        else:
            Wg = W2[rows, :ka, :ka, :kb, :kb]
        out.append(Wg)
    return out


def pack_pairs(layout: Layout, W2: Tensor) -> PackedPairs:
    """The two-center integrals of each pair group at its own size, as ``(ka, kb, maps, coulomb, exchange)``:
    the Coulomb form ``(P_g, ka * ka, kb * kb)`` of ``(mu nu | la si)`` and the exchange form
    ``(P_g, ka * kb, ka * kb)`` (rows ``mu la``, columns ``nu si``), with the index maps of
    :meth:`Layout.pair_group_maps`. ``W2`` holds the integrals ``(P, k, k, k, k)`` of every pair, or (a 1-D
    tensor) the groups' own blocks concatenated in group order; in the split form of :func:`is_split` the
    Coulomb form comes from the first copy and the exchange form from the second."""
    out: PackedPairs = []
    groups, group_maps = layout.pair_groups(), layout.pair_group_maps()
    split = is_split(W2, False)
    coulomb = _pair_group_blocks(layout, W2[0] if split else W2)
    exchange = _pair_group_blocks(layout, W2[1]) if split else coulomb
    for g in range(len(groups)):
        ka, kb, maps = groups[g][0], groups[g][1], group_maps[g]
        out.append((ka, kb, maps, coulomb[g].reshape(-1, ka * ka, kb * kb),
                    exchange[g].permute(0, 1, 3, 2, 4).reshape(-1, ka * kb, ka * kb)))
    return out


def pack_one_center(W1: Tensor) -> Dict[str, Tensor]:
    """The one-center integrals ``(N, k, k, k, k)`` as the matrices ``(N, k * k, k * k)`` of the Coulomb
    term ``(mu nu | la si)`` (rows ``mu nu``) and of the exchange term ``(mu la | nu si)``; in the split form
    of :func:`is_split` each from its own copy."""
    Wc, Wx = W1, W1
    if is_split(W1, True):
        Wc, Wx = W1[0], W1[1]
    n, k = Wc.shape[0], Wc.shape[1]
    out: Dict[str, Tensor] = {"coulomb": Wc.reshape(n, k * k, k * k),
                              "exchange": Wx.permute(0, 1, 3, 2, 4).reshape(n, k * k, k * k)}
    return out


def two_electron(layout: Layout, one: Dict[str, Tensor], groups: PackedPairs, P_total: Tensor, P_spin: Tensor,
                 exchange: float, closed: bool) -> Tensor:
    """Two-electron part ``G`` of the Fock matrix (padded ``(B, n, n)``).

    Parameters
    ----------
    one : dict
        One-center integrals of every atom packed by :func:`pack_one_center` (the closed-shell matrix is kept
        in it as ``"closed"``).
    groups : list
        Two-center integrals of every pair packed by :func:`pack_pairs`.
    P_total : Tensor
        Total density ``(B, n, n)`` (Coulomb term).
    P_spin : Tensor
        Density of the exchange term ``(B, n, n)``.
    exchange : float
        Weight of the exchange term: 1/2 for the closed-shell Fock matrix with
        ``P_spin = P_total``, 1 for one spin of the unrestricted one.
    closed : bool
        Whether ``P_spin`` is ``P_total`` (the closed-shell form).
    """
    if closed and "closed" not in one:
        # closed shell: one matrix of the Coulomb and exchange terms (kept for the calls of an SCF)
        one["closed"] = one["coulomb"] - exchange * one["exchange"]
    has_pairs = layout.pair_a.shape[0] > 0
    # the pair blocks of padded pairs index the matrices with the sink row and column
    with_sink = layout.padded_pairs and has_pairs
    atom_index, dense = layout.atom_index(), layout._dense_map(True)
    if not torch.jit.is_scripting():
        # the SCF iterations (the Fock matrix of the energy and its derivatives stays on the PyTorch path)
        if compiled_cpu.active() and not torch.is_grad_enabled():
            return compiled_cpu.two_electron(groups, closed, with_sink, has_pairs)(
                one, groups, P_total, P_spin, atom_index, dense, layout.n_struct, layout.n_basis, exchange, closed,
                with_sink, has_pairs)
    return two_electron_blocks(one, groups, P_total, P_spin, atom_index, dense, layout.n_struct, layout.n_basis,
                               exchange, closed, with_sink, has_pairs)


def two_electron_blocks(one: Dict[str, Tensor], groups: PackedPairs, P_total: Tensor, P_spin: Tensor,
                        atom_index: Tensor, dense: Tensor, n_struct: int, n_basis: int, exchange: float,
                        closed: bool, with_sink: bool, has_pairs: bool) -> Tensor:
    """:func:`two_electron` from the layout's index maps: ``atom_index`` (:meth:`Layout.atom_index`) and ``dense``
    (the dense map of the grouped pairs); ``with_sink``: the pair maps index the matrices with the sink row and
    column; ``has_pairs``: the batch has atom pairs."""
    n_atoms, kk = one["coulomb"].shape[0], one["coulomb"].shape[1]
    P_sink = torch.nn.functional.pad(P_total, [0, 1, 0, 1])
    S_sink = P_sink if closed else torch.nn.functional.pad(P_spin, [0, 1, 0, 1])
    if with_sink:
        P_total, P_spin = P_sink, S_sink
    Paa = P_sink.reshape(-1).index_select(0, atom_index).reshape(n_atoms, kk, 1)
    if closed:
        atom = torch.bmm(one["closed"], Paa)
    else:
        Xaa = S_sink.reshape(-1).index_select(0, atom_index).reshape(n_atoms, kk, 1)
        atom = torch.bmm(one["coulomb"], Paa) - exchange * torch.bmm(one["exchange"], Xaa)
    flat = atom.reshape(-1)
    parts: List[Tensor] = []
    if has_pairs:
        Pt, Ps = P_total.reshape(-1), P_spin.reshape(-1)
        # each group at the orbital counts of its atoms
        for ka, kb, maps, Wc, Wx in groups:
            coul_a = _pair_matvec(Wc, Pt.index_select(0, maps["bb"]).reshape(-1, kb * kb, 1))
            coul_b = _pair_vecmat(Pt.index_select(0, maps["aa"]).reshape(-1, ka * ka, 1), Wc)
            flat = (flat.index_add(0, maps["acc_a"], coul_a.reshape(-1))
                    .index_add(0, maps["acc_b"], coul_b.reshape(-1)))
            X = Ps.index_select(0, maps["ab"]).reshape(-1, ka * kb, 1)
            parts.append((-exchange * _pair_matvec(Wx, X)).reshape(-1))
    # each off-diagonal block goes to (A,B) and its transpose to (B,A); the atom blocks are symmetric already
    out = torch.cat([flat] + parts + [flat.new_zeros(1)]).index_select(0, dense)
    return out.reshape(n_struct, n_basis, n_basis)


def _pair_matvec(W: Tensor, x: Tensor) -> Tensor:
    """``W x`` of each pair, ``W`` ``(P, m, n)`` and ``x`` ``(P, n, 1)``: a plain product where ``n`` is 1 (a
    batch of products of one element runs slowly as matrix products on a CPU)."""
    if W.shape[-1] == 1:
        return W * x
    return torch.bmm(W, x)


def _pair_vecmat(y: Tensor, W: Tensor) -> Tensor:
    """``y^T W`` of each pair, ``y`` ``(P, m, 1)`` and ``W`` ``(P, m, n)``; shape ``(P, n)``: on a CPU as products
    summed over ``m`` (faster there than a batch of row-times-matrix products)."""
    if W.is_cuda:
        return torch.bmm(y.transpose(-1, -2), W).squeeze(-2)
    return (y * W).sum(-2)


def _occupations(eps: Tensor, n_occ: Tensor, weight: float) -> Tensor:
    """Aufbau occupation numbers ``(B, n)``: ``weight`` for the lowest ``n_occ``."""
    n = eps.shape[-1]
    rank = torch.arange(n, device=eps.device).expand_as(eps)
    return torch.where(rank < n_occ.unsqueeze(-1), torch.full_like(eps, weight),
                       torch.zeros_like(eps))


def degenerate_boundary(eps: Tensor, n_occ: Tensor) -> Tensor:
    """Where the highest occupied and the lowest empty orbital of the aufbau occupations are degenerate to
    round-off ``(S, B)``: there the occupied orbitals of the eigenvalue solver are one arbitrary choice among
    others."""
    n = eps.shape[-1]
    k = n_occ.to(torch.long).clamp(1, max(n - 1, 1)).unsqueeze(-1)
    below = eps.gather(-1, k - 1).squeeze(-1)
    above = eps.gather(-1, k.clamp(max=n - 1)).squeeze(-1)
    tol = _degenerate(eps.dtype) * (1.0 + below.abs() + above.abs())
    return (above - below <= tol) & (n_occ > 0) & (n_occ < n)


def _degenerate(dtype: torch.dtype) -> float:
    """Relative spacing below which two orbital energies count as one: 1024 units of round-off of ``dtype``."""
    return 1024.0 * (2.220446049250313e-16 if dtype == torch.float64 else 1.1920928955078125e-07)


def degenerate_mean(eps: Tensor) -> Tensor:
    """The orbital energies ``eps`` (ascending in the last dimension) with each run of energies degenerate to
    round-off replaced by its mean: their smeared occupations are then equal, as they are in exact arithmetic, so
    the density keeps the symmetry of the degenerate orbitals instead of breaking it by amplified round-off (no
    host synchronization)."""
    if not torch.jit.is_scripting():
        if not eps.is_cuda and not eps.requires_grad:
            # a few PyTorch operations cost more than the arithmetic on a CPU
            host = eps.numpy()
            mean = scf_host.degenerate_mean(host)
            return eps if mean is host else torch.from_numpy(mean)
    gap = eps[..., 1:] - eps[..., :-1]
    tol = _degenerate(eps.dtype) * (1.0 + eps[..., 1:].abs() + eps[..., :-1].abs())
    start = torch.cat([torch.ones_like(eps[..., :1], dtype=torch.bool), gap > tol], -1)
    ids = torch.cumsum(start.to(torch.long), -1) - 1
    sums = torch.zeros_like(eps).scatter_add(-1, ids, eps)
    counts = torch.zeros_like(eps).scatter_add(-1, ids, torch.ones_like(eps))
    return (sums / counts.clamp(min=1.0)).gather(-1, ids)


def canonical_orbitals(eps: Tensor, C: Tensor, n_occ: Tensor, rows: Optional[Tensor] = None) -> Optional[Tensor]:
    """The orbitals ``C`` ``(S, B, n, n)`` with each cluster of degenerate orbitals across the aufbau boundary
    replaced by a basis of the same space that depends on that space only (its projector's columns, pivoted by
    their norms with the lowest basis function first among equal ones), so that the occupied orbitals are the
    same whatever basis the eigenvalue solver returned (another batch, padding, library or device); None where
    there is no such cluster. ``rows`` ``(B,)`` limits it to the structures just diagonalized."""
    if not torch.jit.is_scripting():
        if not eps.is_cuda:
            # the check on the host arrays (a few PyTorch operations cost more than the arithmetic on a CPU)
            boundary = scf_host.AufbauBoundary(n_occ.detach().numpy(), eps.shape[-1])
            if not boundary.split(eps.detach().numpy(), None if rows is None else rows.numpy()):
                return None
    flagged = degenerate_boundary(eps, n_occ)
    if rows is not None:
        flagged = flagged & rows
    if not bool(flagged.any()):
        return None
    C = C.clone()
    n = eps.shape[-1]
    spacing = _degenerate(eps.dtype)
    tie = (spacing / 1024.0) ** 0.5             # projector norms equal to this relative difference
    for row in torch.jit.annotate(List[List[int]], flagged.nonzero().tolist()):
        s, b = row[0], row[1]
        e = torch.jit.annotate(List[float], eps[s, b].tolist())
        k = int(n_occ[s, b])
        lo, hi = k - 1, k
        while lo > 0 and e[lo] - e[lo - 1] <= spacing * (1.0 + abs(e[lo]) + abs(e[lo - 1])):
            lo -= 1
        while hi < n - 1 and e[hi + 1] - e[hi] <= spacing * (1.0 + abs(e[hi]) + abs(e[hi + 1])):
            hi += 1
        cluster = C[s, b, :, lo:hi + 1]
        left = (cluster * cluster).sum(-1)       # the projector's diagonal less the vectors taken
        taken = torch.jit.annotate(List[Tensor], [])
        for _ in range(hi + 1 - lo):
            pivot = int(torch.nonzero(left >= left.max() * (1.0 - tie))[0, 0])
            v = cluster @ cluster[pivot]
            for u in taken:
                v = v - u * (u @ v)
            v = v / v.norm()
            taken.append(v)
            left = left - v * v
        C[s, b, :, lo:hi + 1] = torch.stack(taken, -1)
    return C


def _fermi_occupations(eps: Tensor, n_occ: Tensor, weight: float, kt: float) -> Tensor:
    """Fermi-Dirac occupations at temperature ``kt`` (eV) holding ``n_occ * weight`` electrons."""
    return _fermi_occupations_at(eps, n_occ, weight, eps.new_full([eps.shape[1]], kt))


def _fermi_occupations_at(eps: Tensor, n_occ: Tensor, weight: float, kt: Tensor, sections: int = 32,
                          steps: int = 13) -> Tensor:
    """:func:`_fermi_occupations` at a temperature ``kt`` ``(B,)`` (eV, positive) per structure.

    The Fermi level comes from a section search: each of ``steps`` steps tries ``sections - 1`` levels evenly
    spaced in the bracket and keeps the part between the two around the electron count, so the defaults narrow it
    by 2**65 (past the last bit of a float64), with a fixed number of operations and no host synchronization.
    Orbitals degenerate to round-off get the same occupation (see :func:`degenerate_mean`).
    """
    eps = degenerate_mean(eps)
    target = (n_occ.to(eps.dtype) * weight).unsqueeze(-1)
    lo = eps.amin(-1) - 50.0 * kt - 1.0
    hi = eps.amax(-1) + 50.0 * kt + 1.0
    t = kt[None, :, None, None]
    frac = torch.arange(1, sections, dtype=eps.dtype, device=eps.device) / sections
    for _ in range(steps):
        lo, hi = lo.unsqueeze(-1), hi.unsqueeze(-1)
        mu = lo + (hi - lo) * frac
        f = weight * torch.sigmoid((mu.unsqueeze(-1) - eps.unsqueeze(-2)) / t)
        below = (f.sum(-1) <= target).sum(-1, keepdim=True)
        levels = torch.cat([lo, mu, hi], -1)
        lo, hi = levels.gather(-1, below).squeeze(-1), levels.gather(-1, below + 1).squeeze(-1)
    mu = 0.5 * (lo + hi)
    return weight * torch.sigmoid((mu.unsqueeze(-1) - eps) / kt[None, :, None])


def _bmm(a: Tensor, b: Tensor) -> Tensor:
    """``a @ b`` over the same leading dimensions as one batched product: what ``torch.matmul`` computes, without
    its extra operations per call, which the SCF of a small system feels."""
    return torch.bmm(a.flatten(0, -3), b.flatten(0, -3)).unflatten(0, a.shape[:-2])


#: Rows per block of :func:`symmetric_product`; smaller matrices take one product.
SYMMETRIC_BLOCK = 512


def symmetric_product(Y: Tensor) -> Tensor:
    """``Y Y^T`` (any leading dimensions). On a CPU without gradients, with more than :data:`SYMMETRIC_BLOCK`
    rows, each block of rows takes the products up to the diagonal and the upper blocks are their transposes:
    about two thirds of the work of one product, the same values to round-off."""
    n = Y.shape[-2]
    block = 512                                                       # SYMMETRIC_BLOCK
    if Y.is_cuda or Y.requires_grad or n <= block:
        return torch.matmul(Y, Y.transpose(-1, -2))
    count = (n + block - 1) // block
    size = (n + count - 1) // count                                   # blocks of equal size
    shape = [d for d in Y.shape[:-1]]
    shape.append(n)
    P = Y.new_empty(shape)
    for s in range(0, n, size):
        e = min(s + size, n)
        P[..., s:e, :e] = torch.matmul(Y[..., s:e, :], Y[..., :e, :].transpose(-1, -2))
        if s > 0:
            P[..., :s, s:e] = P[..., s:e, :s].transpose(-1, -2)
    return P


def density(C: Tensor, occ: Tensor, m: Optional[int] = None) -> Tensor:
    """``P = C diag(occ) C^T`` (any leading dimensions), over the first ``m`` orbitals when only those can be
    occupied."""
    if m is None:
        # only the orbitals some structure occupies (the lowest ones of an aufbau occupation)
        filled = (occ != 0).reshape(-1, occ.shape[-1]).any(0).nonzero()
        m = int(filled.max()) + 1 if filled.numel() > 0 else 0
    C = C[..., :m]
    if C.shape[-2] > 512 and not C.is_cuda and not (C.requires_grad or occ.requires_grad):   # SYMMETRIC_BLOCK
        # occupations are never negative: C diag(occ) C^T = Y Y^T with Y = C diag(occ)^(1/2)
        return symmetric_product(C * occ[..., :m].sqrt().unsqueeze(-2))
    return _bmm(C * occ[..., :m].unsqueeze(-2), C.transpose(-1, -2))


class DIIS:
    """Pulay extrapolation of the Fock matrices of a batch: a ring of the last ``size`` Fock matrices and errors
    and their overlap matrix. With ``static`` the count stays on the device and the subspace is the whole ring
    with the empty slots decoupled (no host synchronization, fixed shapes: capturable in a CUDA graph; the form
    of every GPU run); otherwise the count is a host number and the subspace the filled slots. Both solve the
    same equations. The device form keeps a count per structure, so that :meth:`reset_rows` can restart some
    and :meth:`extrapolate` can take the matrices of some only.
    """

    def __init__(self, nb: int, fock_shape: List[int], n_error: int, size: int, dtype: torch.dtype,
                 device: torch.device, static: bool = False):
        self.size = size
        self.static = static
        self.n = 0
        self.focks = torch.zeros([nb, size] + fock_shape, dtype=dtype, device=device)
        self.errors = torch.zeros([nb, size, n_error], dtype=dtype, device=device)
        self.gram = torch.zeros([nb, size, size], dtype=dtype, device=device)
        self.count = torch.zeros([nb], dtype=torch.long, device=device)
        self.eye = torch.eye(size, dtype=dtype, device=device)
        self.slots = torch.arange(size, device=device)
        self.rows = torch.arange(nb, device=device)

    def reset(self) -> None:
        self.n = 0
        if self.static:
            self.count.zero_()
            self.gram.zero_()
            self.focks.zero_()
            self.errors.zero_()

    def reset_rows(self, rows: Tensor) -> None:
        """Forget the history of the structures ``rows`` (a mask; the device form)."""
        self.count.masked_fill_(rows, 0)
        self.gram.masked_fill_(rows[:, None, None], 0.0)

    def extrapolate(self, F: Tensor, err: Tensor, rows: Optional[Tensor] = None) -> Tensor:
        """The extrapolated Fock matrices after taking ``F`` and ``err`` ``(B, ...)`` into the history (of the
        structures ``rows`` only where given, the device form; the others' history stays as it is)."""
        if self.static:
            return self._static(F, err, rows)
        nb = F.shape[0]
        e = err.reshape(nb, -1)
        slot = self.n % self.size
        self.n += 1
        m = min(self.n, self.size)
        self.errors[:, slot] = e
        self.focks[:, slot] = F
        # the overlaps of the new error with the stored ones (the rest of the Gram matrix is kept)
        row = torch.bmm(self.errors[:, :m], e.unsqueeze(-1)).squeeze(-1)       # (B, m)
        self.gram[:, slot, :m] = row
        self.gram[:, :m, slot] = row
        if m < 2:
            return F
        Bm = self.gram[:, :m, :m]
        scale = Bm.diagonal(dim1=1, dim2=2).abs().amax(-1).clamp(min=1e-30)
        Bm = Bm / scale[:, None, None] + 1e-12 * self.eye[:m, :m]
        # min c^T B c with sum(c) = 1: c = B^-1 1 / (1^T B^-1 1), the solution of the bordered system
        y, info = torch.linalg.solve_ex(Bm, Bm.new_ones((nb, m)))
        c = y / y.sum(-1, keepdim=True)
        out = torch.bmm(c.unsqueeze(1), self.focks[:, :m].reshape(nb, m, -1)).reshape(F.shape)
        solved = info == 0
        if not solved.is_cuda and bool(solved.all()):
            return out
        return torch.where(solved.reshape([-1] + [1] * (F.dim() - 1)), out, F)

    def _static(self, F: Tensor, err: Tensor, rows: Optional[Tensor] = None) -> Tensor:
        nb = F.shape[0]
        e = err.reshape(nb, -1)
        slot = self.count % self.size                                        # (B,)
        at = torch.jit.annotate(List[Optional[Tensor]], [self.rows, slot])
        F_in = F
        if rows is None:
            self.count.add_(1)
        else:
            # the other structures write back what their slot holds
            self.count.add_(rows.to(self.count.dtype))
            e = torch.where(rows.unsqueeze(-1), e, self.errors[self.rows, slot])
            F = torch.where(rows.reshape([-1] + [1] * (F.dim() - 1)), F, self.focks[self.rows, slot])
        valid = self.slots.unsqueeze(0) < self.count.unsqueeze(1)            # the stored slots (B, size)
        self.errors.index_put_(at, e)
        self.focks.index_put_(at, F)
        # the overlaps of the new error with the stored ones (the rest of the Gram matrix is kept)
        row = torch.where(valid, torch.bmm(self.errors, e.unsqueeze(-1)).squeeze(-1), 0.0)   # (B, size)
        hit = self.slots.unsqueeze(0) == slot.unsqueeze(1)
        if rows is not None:
            hit = hit & rows.unsqueeze(-1)
        gram = torch.where(hit.unsqueeze(-1), row.unsqueeze(1), self.gram)
        self.gram.copy_(torch.where(hit.unsqueeze(1), row.unsqueeze(2), gram))
        pair = valid.unsqueeze(-1) & valid.unsqueeze(-2)
        scale = torch.where(valid, self.gram.diagonal(dim1=1, dim2=2).abs(), 0.0).amax(-1).clamp(min=1e-30)
        # min c^T B c with sum(c) = 1: c = B^-1 1 / (1^T B^-1 1), the solution of the bordered system; the slots
        # not yet filled are decoupled identity rows with a zero right-hand side
        Bm = torch.where(pair, self.gram / scale[:, None, None] + 1e-12 * self.eye, self.eye)
        y, info = torch.linalg.solve_ex(Bm, valid.to(F.dtype))
        c = y / y.sum(-1, keepdim=True)
        out = torch.bmm(c.unsqueeze(1), self.focks.reshape(nb, self.size, -1)).reshape(F.shape)
        use = (self.count >= 2) & (info == 0)
        return torch.where(use.reshape([-1] + [1] * (F.dim() - 1)), out, F_in)


class RotationDIIS:
    """Pulay extrapolation of the orbital rotations of rotated SCF iterations (``scf_rotations="quasi_newton"``).

    It keeps the orbital gradients ``G`` (the occupied-virtual blocks of the Fock matrix in the orbitals of their
    iteration) of the last ``size`` iterations and the rotations ``X`` accumulated since the first one, where
    they were taken. A step goes to ``sum_i c_i (X_i + G_i / gap)`` with the coefficients that minimize
    ``|sum_i c_i G_i|`` (``sum_i c_i = 1``) per structure: Pulay's DIIS on the gradient in rotation coordinates,
    whose first step is the plain one ``G / gap``. Gradients come as one tensor per block (one per spin where the
    spins' occupied counts differ). :meth:`reset_rows` restarts the history of some structures: their next step
    is a first one.
    """

    def __init__(self, size: int):
        self.size = size
        self.X = torch.jit.annotate(List[List[Tensor]], [])
        self.G = torch.jit.annotate(List[List[Tensor]], [])
        self.Xk = torch.jit.annotate(Optional[List[Tensor]], None)
        # the steps taken into the history, and the first of them in each structure's
        self.n = 0
        self.first = torch.jit.annotate(Optional[Tensor], None)

    def reset(self) -> None:
        self.X = torch.jit.annotate(List[List[Tensor]], [])
        self.G = torch.jit.annotate(List[List[Tensor]], [])
        self.Xk = None
        self.n = 0
        self.first = None

    def started(self) -> bool:
        return self.Xk is not None

    def reset_rows(self, rows: Tensor) -> None:
        """Restart the structures ``rows`` (a mask): their rotations count from their current orbitals."""
        Xk, first = self.Xk, self.first
        if Xk is None or first is None:
            return
        restarted = torch.jit.annotate(List[Tensor], [])
        for x in Xk:
            restarted.append(torch.where(rows.reshape(1, -1, 1, 1), torch.zeros_like(x), x))
        self.Xk = restarted
        self.first = torch.where(rows, torch.full_like(first, self.n), first)

    def step(self, G: List[Tensor], gap: List[Tensor]) -> List[Tensor]:
        """The rotations ``K`` of this iteration (one per block of ``G``, shapes ``(S, B, o, v)`` or the masked
        ``(S, B, n, n)``), from the gradients ``G`` and the orbital energy differences ``gap``."""
        Xk = self.Xk
        K = torch.jit.annotate(List[Tensor], [])
        nb = G[0].shape[1]
        if Xk is None:
            for j in range(len(G)):
                K.append(G[j] / gap[j])
            self.Xk = K
            self.n = 0
            self.first = torch.zeros([nb], dtype=torch.long, device=G[0].device)
            return K
        first = self.first
        assert first is not None
        self.X.append(Xk)
        self.G.append(G)
        self.n += 1
        if len(self.G) > self.size:
            self.X.pop(0)
            self.G.pop(0)
        m = len(self.G)
        rows = torch.jit.annotate(List[Tensor], [])
        for Gi in self.G:
            parts = torch.jit.annotate(List[Tensor], [])
            for g in Gi:
                parts.append(g.transpose(0, 1).reshape(nb, -1))
            rows.append(torch.cat(parts, -1))
        E = torch.stack(rows, 1)                                                  # (B, m, N)
        # the steps of each structure's history since its restart; the others are decoupled identity rows with a
        # zero right-hand side
        taken = torch.arange(self.n - m, self.n, device=first.device)
        valid = taken.unsqueeze(0) >= first.unsqueeze(1)                          # (B, m)
        pair = valid.unsqueeze(-1) & valid.unsqueeze(-2)
        Bm = torch.bmm(E, E.transpose(1, 2))
        scale = torch.where(valid, Bm.diagonal(dim1=1, dim2=2).abs(), torch.zeros_like(E[:, :, 0]))
        scale = scale.amax(-1).clamp(min=1e-30)
        eye = torch.eye(m, dtype=Bm.dtype, device=Bm.device)
        Bm = torch.where(pair, Bm / scale[:, None, None] + 1e-12 * eye, eye)
        y, info = torch.linalg.solve_ex(Bm, valid.to(Bm.dtype))
        c = y / y.sum(-1, keepdim=True)
        # an unsolvable system takes the plain step (all weight on the last iteration)
        c = torch.where((info == 0)[:, None], c, eye[m - 1].expand(nb, m))
        Xn = torch.jit.annotate(List[Tensor], [])
        for j in range(len(G)):
            target = torch.zeros_like(G[j])
            for i in range(m):
                # the steps before a restart left out (their weights are zero, their terms need not be finite)
                term = torch.where(valid[:, i].reshape(1, nb, 1, 1), self.X[i][j] + self.G[i][j] / gap[j],
                                   torch.zeros_like(target))
                target = target + c[:, i].reshape(1, nb, 1, 1) * term
            K.append(target - Xk[j])
            Xn.append(target)
        self.Xk = Xn
        return K


class SCFResult(NamedTuple):
    """Converged SCF quantities (detached)."""

    densities: Tensor          # (S, B, n, n): one total density (RHF) or alpha, beta (UHF)
    orbitals: Tensor           # (S, B, n, n)
    energies: Tensor           # (S, B, n) orbital energies, eV
    occupations: Tensor        # (S, B, n)
    iterations: int
    converged: Tensor          # (B,) bool
    electronic: Tensor         # (B,) electronic energy, eV


class SCFLoop:
    """The SCF iteration of a batch as stages on one state, without host synchronization or data-dependent
    shapes (so that a stage can be captured in a CUDA graph and replayed on the same buffers):

    * :meth:`fock_step`: Fock matrices, electronic energy, its change, DIIS extrapolation ``Fx``;
    * :meth:`rotate_step`: the orbitals of ``Fx`` by rotation of the previous ones, the density and its change
      (and the structures with a near-degenerate occupied-virtual pair, which need a diagonalization instead);
    * :meth:`diagonalize` (eigenvectors, outside any graph) and :meth:`occupy`: aufbau occupations, density
      and its change;
    * :meth:`commit`: the new density, orbitals and occupations become the state.

    With ``static`` the stages write into fixed buffers (copies), otherwise they rebind the attributes. With
    ``quasi_newton`` the rotated iterations after the first take the Fock matrix of the current density and
    extrapolate the rotations instead (:class:`RotationDIIS`); not with ``static``. An iteration where some
    structures rotate and the others diagonalize runs both, :meth:`hold` keeping the rotated state and
    :meth:`merge` taking it back for the rotated structures.
    """

    def __init__(self, layout: Layout, H: Tensor, W1: Dict[str, Tensor], W2: PackedPairs, n_occ: Tensor,
                 weight: float, unrestricted: bool, diis_size: int, filled: int, blocks: List[Optional[int]],
                 static: bool = False, bond_order: Optional[BondOrder] = None, quasi_newton: bool = False):
        self.layout = layout
        self.bond_order = bond_order
        self.H = H
        self.W1 = W1
        self.W2 = W2
        self.n_occ = n_occ
        self.weight = weight
        self.unrestricted = unrestricted
        self.filled = filled
        self.blocks = blocks
        self.static = static
        S = 2 if unrestricted else 1
        B, n = H.shape[0], H.shape[-1]
        z = H.new_zeros([S, B, n, n])
        self.P = z
        self.C = z.clone()
        self.Fx = z.clone()
        self.P_new = z.clone()
        self.C_new = z.clone()
        self.occ = H.new_zeros([S, B, n])
        self.occ_new = self.occ.clone()
        self.eps = self.occ.clone()
        self.aufbau = torch.jit.annotate(Optional[Tensor], None)
        self.e_old = H.new_full([B], float("inf"))
        self.dP = H.new_zeros([B])
        self.dE = H.new_zeros([B])
        self.flag = torch.zeros([B], dtype=torch.bool, device=H.device)
        # the structures still iterating: one that converges (after the smeared iterations) keeps its state
        self.active = torch.ones([B], dtype=torch.bool, device=H.device)
        # whether converged structures stop (not during smeared iterations), and the tolerances (density, energy)
        self.settling = torch.zeros([B], dtype=torch.bool, device=H.device)
        self.tol = H.new_zeros([3])
        # per structure a looser density tolerance where larger than the run's (see set_loose)
        self.loose = H.new_zeros([B])
        # the largest orbital gradient (F P - P F) of every structure, and the structures whose density and energy
        # stopped changing away from a stationary point (a stagnant extrapolation: they take a plain step)
        self.dG = H.new_zeros([B])
        self.stuck = torch.zeros([B], dtype=torch.bool, device=H.device)
        # smearing per structure (initial temperatures, smeared iterations and their distinct counts); None: the
        # run's own
        self.schedule = torch.jit.annotate(Optional[Tuple[Tensor, Tensor, List[int]]], None)
        # the level shift of the virtual orbitals (eV): a stalled run's continuation, see solve_scf
        self.shift = 0.0
        # on a GPU the device-side form (that of the graphs), so that replays and launches compute the same numbers
        # (and with quasi_newton, whose structures restart their histories one by one)
        self.diis = DIIS(B, [S, n, n], S * n * n, diis_size, H.dtype, H.device, static or H.is_cuda or quasi_newton)
        self.quasi_newton = quasi_newton
        self.rotations = RotationDIIS(diis_size)
        # with quasi_newton the structures whose last iteration was a rotation (they take the Fock matrix of the
        # current density), and whether that is all of them or any
        self.on = torch.zeros([B], dtype=torch.bool, device=H.device)
        self.on_all = False
        self.on_any = False
        # whether a rotated state is held (see hold): the diagonalization in between keeps the histories
        self.holding = False
        # whether eps holds orbital energies of a diagonalization (the occupied ones are the rotations' denominators)
        self.eps_valid = False

    def _put(self, buffer: Tensor, value: Tensor) -> Tensor:
        """The new value of a state tensor: copied into its buffer when static (and the buffer returned)."""
        if self.static:
            buffer.copy_(value)
            return buffer
        return value

    def start(self, P: Tensor, C: Optional[Tensor] = None, occ: Optional[Tensor] = None) -> None:
        """Start from the density ``P``, and from the orbitals ``C`` with occupations ``occ`` where given."""
        self.P = self._put(self.P, P)
        if C is not None and occ is not None:
            self.C = self._put(self.C, C)
            self.occ = self._put(self.occ, occ)
        self.e_old.fill_(float("inf"))
        self.active.fill_(True)
        self.stuck.fill_(False)
        self.diis.reset()
        self.rotations.reset()
        self._set_on(torch.zeros_like(self.on))
        self.eps_valid = False

    def _set_on(self, on: Tensor) -> None:
        self.on = on
        self.on_all = self.quasi_newton and bool(on.all())
        self.on_any = self.quasi_newton and bool(on.any())

    def settle_rows(self, rows: Tensor) -> None:
        """:meth:`settle` per structure (a mask; tolerances as set)."""
        self.settling.copy_(rows)

    def set_loose(self, loose: Tensor) -> None:
        """A density tolerance per structure ``(B,)`` that holds where larger than the run's (0: the run's)."""
        self.loose.copy_(loose.to(self.loose.dtype))

    def settle(self, on: bool, tol_density: float, tol_energy: float) -> None:
        """Whether structures that meet the tolerances stop from the next commit on (in place: graphs read it);
        the orbital gradient's tolerance is that of :func:`~.scf_host.gradient_tolerance` (eV)."""
        tol_gradient = gradient_tolerance(tol_density, self.tol.dtype == torch.float32)
        self.tol.copy_(torch.cat([torch.full([1], tol_density, dtype=self.tol.dtype, device=self.tol.device),
                                  torch.full([1], tol_energy, dtype=self.tol.dtype, device=self.tol.device),
                                  torch.full([1], tol_gradient, dtype=self.tol.dtype, device=self.tol.device)]))
        self.settling.fill_(on)

    def fock_step(self) -> None:
        F, energy = _fock_energy(self.layout, self.H, self.W1, self.W2, self.P, self.unrestricted, self.bond_order)
        if self.shift > 0.0:
            # the virtual orbitals of the current density raised (the same solutions, smaller steps)
            F = F + self.shift * _projectors(self.P, self.layout.valid, self.unrestricted)[1]
        rotating = self.quasi_newton and self.shift == 0.0
        if rotating and self.on_all:
            # the rotation extrapolates and gives the orbital gradient
            self.Fx = self._put(self.Fx, F)
        else:
            # F and P are symmetric: P F = (F P)^T
            FP = _bmm(F, self.P)
            err = FP - FP.transpose(-1, -2)
            # err is antisymmetric to the bit, so its largest entry is its largest magnitude (no abs pass)
            grad = torch.where(self.active, err.amax(dim=(0, 2, 3)), torch.zeros_like(self.dG))
            some = rotating and self.on_any
            rows = torch.jit.annotate(Optional[Tensor], None)
            if some:
                # the structures still rotating keep their rotation's gradient and take no extrapolation
                rows = ~self.on
                grad = torch.where(self.on & self.active, self.dG, grad)
            self.dG = self._put(self.dG, grad)
            Fx = self.diis.extrapolate(F.transpose(0, 1), err.transpose(0, 1), rows).transpose(0, 1)
            plain = self.stuck | self.on if some else self.stuck
            if self._every(~plain):
                self.Fx = Fx
            else:
                self.Fx = self._put(self.Fx, torch.where(plain[None, :, None, None], F, Fx))
        # changes within the round-off of the energy (16 units in its last place) count as none
        de = (energy - self.e_old).abs() - energy_round_off(energy.dtype == torch.float32) * energy.abs()
        self.dE = self._put(self.dE, torch.where(self.active, de.clamp(min=0.0), torch.zeros_like(de)))
        self.e_old.copy_(energy)

    def _changes(self, C: Tensor, occ: Tensor, m: Optional[int]) -> None:
        P_new = density(C, occ, m)
        self.C_new = self._put(self.C_new, C)
        self.occ_new = self._put(self.occ_new, occ)
        self.P_new = self._put(self.P_new, P_new)
        change = (P_new - self.P).abs().amax(dim=(0, 2, 3))
        self.dP = self._put(self.dP, torch.where(self.active, change, torch.zeros_like(change)))

    def rotate_step(self, rows: Optional[Tensor] = None) -> None:
        """The rotated orbitals of the structures ``rows`` (a mask, default all; with ``quasi_newton`` the others
        restart their histories as a diagonalization does)."""
        if self.quasi_newton and self.shift == 0.0:
            if not self.eps_valid:
                # orbitals given without their energies (a warm start)
                self.eps = self._put(self.eps, orbital_energies(self.Fx, self.C))
                self.eps_valid = True
            C, flag, grad = quasi_newton_rotation(self.Fx, self.C, self.eps, self.occ, self.blocks, self.rotations)
            took = torch.ones_like(self.on) if rows is None else rows
            # the gradient of the rotation where the last iteration rotated too
            self.dG = self._put(self.dG, torch.where(self.on & took & self.active, grad, self.dG))
            if rows is not None:
                self.diis.reset_rows(self.on & ~rows)
                self.rotations.reset_rows(~rows)
            self._set_on(took)
        else:
            C, flag = _pseudo_diagonalize(self.Fx, self.C, self.occ > 0, self.blocks)
        self.flag.copy_(flag)
        self._changes(C, self.occ, self.filled)

    def hold(self) -> List[Tensor]:
        """The rotated state (new orbitals, occupations, densities, density changes, orbital energies) before a
        diagonalization of the same iteration, for :meth:`merge`."""
        self.holding = True
        return [self.C_new.clone(), self.occ_new.clone(), self.P_new.clone(), self.dP.clone(), self.eps.clone()]

    def merge(self, keep: Tensor, held: List[Tensor]) -> None:
        """The state of :meth:`hold` for the structures ``keep`` (a mask), the diagonalized one for the others
        (with ``quasi_newton`` they restart their histories)."""
        k4 = keep[None, :, None, None]
        self.C_new = self._put(self.C_new, torch.where(k4, held[0], self.C_new))
        self.occ_new = self._put(self.occ_new, torch.where(keep[None, :, None], held[1], self.occ_new))
        self.P_new = self._put(self.P_new, torch.where(k4, held[2], self.P_new))
        self.dP = self._put(self.dP, torch.where(keep, held[3], self.dP))
        self.eps = self._put(self.eps, torch.where(keep[None, :, None], held[4], self.eps))
        self.holding = False
        if self.on_any:
            self.diis.reset_rows(self.on & ~keep)
            self.rotations.reset_rows(~keep)
            self._set_on(self.on & keep)

    def progress(self) -> Tuple[List[float], List[bool]]:
        """The density change of each structure in the last iteration and whether it still iterates."""
        both = torch.jit.annotate(List[float], torch.cat([self.dP, self.active.to(self.dP.dtype)]).tolist())
        nb = self.dP.shape[0]
        return both[:nb], [x > 0.5 for x in both[nb:]]

    def diagonalize(self) -> None:
        if self.on_any and not self.holding:
            # the rotations' history and the Fock matrices extrapolated before them are of other orbitals
            self.diis.reset_rows(self.on)
            self.rotations.reset()
            self._set_on(torch.zeros_like(self.on))
        self.eps_valid = True
        if not self.static and not self.Fx.is_cuda:
            # on a CPU only the structures still iterating (a GPU solves a batch at about the cost of one)
            idx = self.active.nonzero().squeeze(-1)
            if idx.numel() < self.active.numel():
                if idx.numel() > 0:
                    eps, C = eigh(self.Fx.index_select(1, idx))
                    self.eps = self.eps.index_copy(1, idx, eps)
                    self.C_new = self.C_new.index_copy(1, idx, C)
                    self._canonical(self.active)
                return
        eps, C = eigh(self.Fx)
        self.eps = self._put(self.eps, eps)
        self.C_new = self._put(self.C_new, C)
        self._canonical(None)

    def _canonical(self, rows: Optional[Tensor]) -> None:
        # the same occupied orbitals where the aufbau boundary splits degenerate ones (see canonical_orbitals)
        C = canonical_orbitals(self.eps, self.C_new, self.n_occ, rows)
        if C is not None:
            self.C_new = self._put(self.C_new, C)

    def occupy(self, kt: float = 0.0) -> None:
        if kt > 0.0:
            self._changes(self.C_new, _fermi_occupations(self.eps, self.n_occ, self.weight, kt), self._smeared())
            return
        # the eigenvalues come in ascending order, so the aufbau occupations are the same at every iteration
        occ = self.aufbau
        if occ is None:
            occ = _occupations(self.eps, self.n_occ, self.weight)
            self.aufbau = occ
        self._changes(self.C_new, occ, self.filled)

    def occupy_at(self, kt: Tensor) -> None:
        """Fermi occupations at the temperatures ``kt`` ``(B,)`` where positive, aufbau ones elsewhere."""
        smeared = kt > 0
        fermi = _fermi_occupations_at(self.eps, self.n_occ, self.weight,
                                      torch.where(smeared, kt, torch.ones_like(kt)))
        occ = torch.where(smeared[None, :, None], fermi, _occupations(self.eps, self.n_occ, self.weight))
        self._changes(self.C_new, occ, self._smeared())

    def _smeared(self) -> Optional[int]:
        # on fixed buffers every orbital (no search of the occupied ones, a shape the graphs cannot hold)
        return self.eps.shape[-1] if self.static else None

    def _every(self, mask: Tensor) -> bool:
        """Whether ``mask`` is set for every structure, asked only where that needs no device synchronization
        (a whole-batch update then takes the new values as they are instead of selecting per structure)."""
        return not self.static and not mask.is_cuda and bool(mask.all())

    def commit(self) -> None:
        a = self.active
        if self._every(a):
            self.P, self.C, self.occ = self.P_new, self.C_new, self.occ_new
        else:
            self.P = self._put(self.P, torch.where(a[None, :, None, None], self.P_new, self.P))
            self.C = self._put(self.C, torch.where(a[None, :, None, None], self.C_new, self.C))
            self.occ = self._put(self.occ, torch.where(a[None, :, None], self.occ_new, self.occ))
        # the structures converged in this iteration stop here; those whose density and energy no longer change
        # while the orbital gradient stays take a plain step next (the density change by the guard of
        # :func:`~.scf_host.guarded_density` without a density criterion)
        settled = (self.dE < self.tol[1]) & self.settling
        done = settled & (self.dP < torch.maximum(self.loose, self.tol[0])) & (self.dG < self.tol[2])
        guard = torch.where(self.tol[0] < float("inf"), self.tol[0], torch.full_like(self.tol[0], 1e-5))
        self.stuck.copy_(settled & (self.dP < guard) & ~done & a)
        self.active.copy_(a & ~done)

    def changes(self) -> List[float]:
        """The largest density and energy changes and orbital gradient of the last iteration, on the host."""
        return torch.jit.annotate(List[float], torch.stack([self.dP.max(), self.dE.max(), self.dG.max()]).tolist())


class SCFGraphs:
    """CUDA graphs of the stages of :class:`SCFLoop` for one batch composition (shapes, layout, electrons).

    The loop runs on fixed buffers; :meth:`load` copies a new evaluation's core Hamiltonian, integrals and guess
    into them and :meth:`run` replays a stage instead of launching its kernels, so an iteration costs a few
    replays and one host synchronization. The eigenvalue problem (not capturable) runs between the replays.
    Replays compute exactly what the stages compute when launched. ``occupy_commit`` (aufbau occupations, the
    new state and the largest changes in :attr:`check`) is the end of a diagonalizing iteration in one replay, and
    ``occupy_at_commit`` that of a smeared one at the temperatures in :attr:`kt` (recorded at its first use); the
    eigenvalue problems the host solves (:func:`eigh`) go through pinned host buffers. :attr:`check` also holds
    the density change and whether it still iterates of each structure.
    """

    STAGES = ("fock_step", "rotate_step", "occupy", "commit", "occupy_commit")

    def __init__(self, layout: Layout, H: Tensor, W1: dict, W2: PackedPairs, n_occ: Tensor, weight: float,
                 unrestricted: bool, diis_size: int, filled: int, blocks, bond_order: Optional[BondOrder] = None):
        self.H = H.clone()
        self.W1 = {key: v.clone() for key, v in W1.items()}
        # a layout of fixed shapes (a bucket) is read from buffers that each evaluation fills
        self.layout = static_layout(layout) if layout.fixed else None
        maps = self.layout.pair_group_maps() if self.layout is not None else [m for _, _, m, _, _ in W2]
        self.W2 = [(ka, kb, mg, Wc.clone(), Wx.clone()) for (ka, kb, _, Wc, Wx), mg in zip(W2, maps)]
        self.bond_order = cloned(bond_order) if bond_order is not None else None
        self.loop = SCFLoop(self.layout if self.layout is not None else layout, self.H, self.W1, self.W2,
                            n_occ.clone(), weight, unrestricted, diis_size, filled, blocks, static=True,
                            bond_order=self.bond_order)
        self.check = H.new_zeros([3 + 2 * H.shape[0]])
        self.host_check = torch.empty(self.check.shape[0], dtype=H.dtype, pin_memory=True)
        # the energy changes of an iteration, kept when the next Fock step runs ahead (see _GraphedLoop)
        self.dE_kept = self.loop.dE.clone()
        self.host: Optional[Tuple[Tensor, Tensor, Tensor]] = None
        if _host_eigh(H.shape[-1], self.loop.Fx.shape[0] * self.loop.Fx.shape[1]):
            self.host = tuple(torch.empty(x.shape, dtype=x.dtype, pin_memory=True)
                              for x in (self.loop.Fx, self.loop.eps, self.loop.C_new))
        self.host_n_occ = self.loop.n_occ.cpu()
        # the temperatures of the smeared iterations per structure, read by the occupy_at_commit stage
        self.kt = H.new_zeros([H.shape[0]])
        stages = {stage: getattr(self.loop, stage) for stage in self.STAGES[:-1]}
        stages["occupy_commit"] = self._occupy_commit
        self.graphs: Dict[str, torch.cuda.CUDAGraph] = {}
        self.pool = torch.cuda.graph_pool_handle()
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            # warm-up launches on a side stream before the capture
            self.loop.start(self.loop.P)
            for run in stages.values():
                run()
        torch.cuda.current_stream().wait_stream(side)
        for stage, run in stages.items():
            g = torch.cuda.CUDAGraph()
            with graph_capture(g, pool=self.pool):
                run()
            self.graphs[stage] = g

    def _occupy_commit(self) -> None:
        self.loop.occupy()
        self.loop.commit()
        self._check()

    def _occupy_at_commit(self) -> None:
        self.loop.occupy_at(self.kt)
        self.loop.commit()
        self._check()

    def _check(self) -> None:
        loop = self.loop
        self.check.copy_(torch.cat([torch.stack([loop.dP.max(), loop.dE.max(), loop.dG.max()]), loop.dP,
                                    loop.active.to(loop.dP.dtype)]))
        self.dE_kept.copy_(loop.dE)

    def diagonalize(self, prefetched: bool = False) -> None:
        """The eigenpairs of the loop's ``Fx`` into its buffers: on the host through the pinned buffers (one
        synchronization, none where ``Fx`` is already there; the copies back are asynchronous, and the next use
        of the buffers follows the next synchronization), else on the GPU."""
        if self.host is None:
            self.loop.diagonalize()
            return
        F, e, v = self.host
        if not prefetched:
            F.copy_(self.loop.Fx, non_blocking=True)
            if self.loop.Fx.is_cuda:
                torch.cuda.current_stream().synchronize()
        torch.linalg.eigh(F, out=(e, v))
        C = canonical_orbitals(e, v, self.host_n_occ)
        if C is not None:
            v.copy_(C)
        self.loop.eps.copy_(e, non_blocking=True)
        self.loop.C_new.copy_(v, non_blocking=True)

    def load(self, H: Tensor, W1: dict, W2: PackedPairs, P: Tensor, C: Optional[Tensor] = None,
             occ: Optional[Tensor] = None, layout: Optional[Layout] = None, n_occ: Optional[Tensor] = None,
             bond_order: Optional[BondOrder] = None) -> SCFLoop:
        """Copy the inputs of a new evaluation into the buffers and start the loop from the density ``P`` (and
        the orbitals ``C`` with occupations ``occ`` where given); a bucket's graphs also take its ``layout`` and
        electron counts ``n_occ``, and the pairs of the bond-order term."""
        if self.layout is not None and layout is not None:
            load_layout(self.layout, layout)
        if bond_order is not None and self.bond_order is not None:
            load_bond_order(self.bond_order, bond_order)
        if n_occ is not None:
            loop = self.loop
            loop.n_occ.copy_(n_occ)
            self.host_n_occ = n_occ.cpu()
            # the occupy graph reads the aufbau occupations of the electron counts from this buffer
            if loop.aufbau is not None:
                loop.aufbau.copy_(_occupations(loop.eps, loop.n_occ, loop.weight))
        self.H.copy_(H)
        for key, v in self.W1.items():
            if key in W1:
                v.copy_(W1[key])
            else:
                # the cached closed-shell matrix of two_electron
                v.copy_(W1["coulomb"] - 0.5 * W1["exchange"])
        for (_, _, _, Wc, Wx), (_, _, _, nc, nx) in zip(self.W2, W2):
            Wc.copy_(nc)
            Wx.copy_(nx)
        self.loop.start(P, C, occ)
        return self.loop

    def run(self, stage: str) -> None:
        g = self.graphs.get(stage)
        if g is not None:
            g.replay()
            return
        # the end of a smeared iteration (only runs with smearing need it): its first run on a side stream is
        # this iteration's (and the warm-up), then the recording, which does not execute
        run = self._occupy_at_commit
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            run()
        torch.cuda.current_stream().wait_stream(side)
        g = torch.cuda.CUDAGraph()
        with graph_capture(g, pool=self.pool):
            run()
        self.graphs[stage] = g


class SCFGraphCache:
    """:class:`SCFGraphs` per batch composition, captured after :data:`CAPTURE_AFTER` launched evaluations of a
    composition and kept for the ``capacity`` most recent ones.

    It also keeps the account of the device memory taken by the captures of a model (its own entries and those
    charged to it with :meth:`charged`): no new capture starts while they hold ``memory`` (a fraction of the
    GPU's memory, :data:`GRAPH_MEMORY`); the memory of evicted graphs is free again once they are released.
    """

    def __init__(self, capacity: int = 8, memory: Optional[float] = None):
        self.capacity = capacity
        self.memory = GRAPH_MEMORY if memory is None else memory
        self.entries: Dict[tuple, SCFGraphs] = {}
        self.seen: Dict[tuple, int] = {}
        self.held: "weakref.WeakKeyDictionary[object, int]" = weakref.WeakKeyDictionary()

    def room(self) -> bool:
        """Whether the graphs held leave room for another capture on the current GPU."""
        total = torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory
        return sum(self.held.values()) < self.memory * total

    def charged(self, work: Callable[[], object], owner: Optional[object] = None):
        """``work()`` (a capture), with the device memory it takes charged to ``owner`` (else to its result)."""
        before = torch.cuda.memory_allocated()
        out = work()
        target = out if owner is None else owner
        self.held[target] = self.held.get(target, 0) + max(0, torch.cuda.memory_allocated() - before)
        return out

    def get(self, key: tuple, build) -> Optional[SCFGraphs]:
        if key in self.entries:
            self.entries[key] = self.entries.pop(key)        # most recent last
            return self.entries[key]
        # counted among the recent compositions only: one that recurs only after many others (a data set cycled
        # through in training) is never captured, since it would be evicted before its next use
        self.seen[key] = self.seen.pop(key, 0) + 1
        while len(self.seen) > 2 * self.capacity:
            self.seen.pop(next(iter(self.seen)))
        if self.seen[key] <= CAPTURE_AFTER or not self.room():
            return None
        graphs = self.charged(build)
        self.entries[key] = graphs
        while len(self.entries) > self.capacity:
            self.entries.pop(next(iter(self.entries)))
        return graphs

    def clear(self) -> None:
        self.entries.clear()
        self.seen.clear()

    # graphs belong to one process and device: copies and pickles of a model start with an empty cache
    def __getstate__(self):
        return {"capacity": self.capacity, "memory": self.memory}

    def __setstate__(self, state):
        self.__init__(state["capacity"], state.get("memory"))

    def __deepcopy__(self, memo):
        return SCFGraphCache(self.capacity, self.memory)


class _GraphedLoop:
    """The stages of an :class:`SCFLoop` replayed from its :class:`SCFGraphs` (the state is the loop's).

    The end of a diagonalizing iteration (occupations, new state, changes) is one replay, and the next
    iteration's Fock step runs right after it: its Fock matrices travel to the host with the changes, so that an
    iteration waits for the device once. The step runs ahead also after the last iteration, where it changes only
    what the converged quantities do not read but the energy changes, kept for them (:attr:`dE`). An iteration
    where some structures rotate and the others diagonalize (:meth:`hold`, :meth:`merge`) launches its
    occupations on the graphs' buffers.
    """

    def __init__(self, graphs: "SCFGraphs"):
        self.graphs = graphs
        self.loop = graphs.loop
        # whether the last occupy replay committed the new state too (and left the changes in graphs.check)
        self.committed = False
        # whether the next Fock step ran already, and whether its Fock matrices are on the host
        self.ahead = False
        self.prefetched = False
        # whether graphs.host_check holds this iteration's changes, and whether a rotated state is held
        self.checked = False
        self.mixing = False

    def __getattr__(self, name):
        return getattr(self.loop, name)

    @property
    def dE(self) -> Tensor:
        return self.graphs.dE_kept if self.ahead else self.loop.dE

    def fock_step(self) -> None:
        self.checked = False
        if self.ahead:
            self.ahead = False
            return
        self.prefetched = False
        self.graphs.run("fock_step")

    def rotate_step(self, rows: Optional[Tensor] = None) -> None:
        self.graphs.run("rotate_step")

    def hold(self) -> List[Tensor]:
        self.mixing = True
        return self.loop.hold()

    def merge(self, keep: Tensor, held: List[Tensor]) -> None:
        self.loop.merge(keep, held)
        self.mixing = False

    def progress(self) -> Tuple[List[float], List[bool]]:
        if not self.checked:
            return self.loop.progress()
        # read with the changes (after their synchronization)
        values = self.graphs.host_check[3:].tolist()
        nb = len(values) // 2
        return values[:nb], [x > 0.5 for x in values[nb:]]

    def diagonalize(self) -> None:
        self.graphs.diagonalize(self.prefetched)
        self.prefetched = False

    def occupy(self, kt: float = 0.0) -> None:
        if self.mixing:
            self.loop.occupy(kt)
            return
        if kt > 0.0:
            # one temperature for all: the Fermi occupations of occupy_at
            self.graphs.kt.fill_(kt)
            self._end("occupy_at_commit")
            return
        # aufbau occupations, then the commit that follows them in every iteration, in one replay
        self._end("occupy_commit")

    def occupy_at(self, kt: Tensor) -> None:
        if self.mixing:
            self.loop.occupy_at(kt)
            return
        self.graphs.kt.copy_(kt)
        self._end("occupy_at_commit")

    def _end(self, stage: str) -> None:
        g = self.graphs
        g.run(stage)
        self.committed = self.checked = True
        # not after a smeared iteration: the next one may restart the extrapolation's history first
        if g.host is not None and stage == "occupy_commit":
            g.run("fock_step")
            g.host[0].copy_(self.loop.Fx, non_blocking=True)
            self.ahead = self.prefetched = True
        g.host_check.copy_(g.check, non_blocking=True)

    def changes(self) -> List[float]:
        if self.committed:
            if self.graphs.check.is_cuda:
                torch.cuda.current_stream().synchronize()
            return self.graphs.host_check[:3].tolist()
        return self.loop.changes()

    def commit(self) -> None:
        if self.committed:
            self.committed = False
        else:
            self.graphs.run("commit")


def run_scf(layout: Layout, H: Tensor, W1: Tensor, W2: Union[Tensor, PackedPairs], n_alpha: Tensor, n_beta: Tensor,
            unrestricted: bool, guess: Tensor, max_iter: int = 300, tol_density: float = 1e-9,
            tol_energy: float = 1e-10, diis_size: int = 8, smearing: float = 2.0,
            smear_steps: int = 25, spin_guess: Optional[Tensor] = None,
            pseudo_diagonalization: Optional[float] = None, graph_cache: Optional[SCFGraphCache] = None,
            graph_key: tuple = (), orbitals: Optional[Tensor] = None,
            occupations: Optional[Tensor] = None, bond_order: Optional[BondOrder] = None,
            schedule: Optional[Tuple[Tensor, Tensor]] = None, kernels: bool = True,
            quasi_newton: bool = False, closed_tol_density: float = 0.0) -> SCFResult:
    """Solve the SCF equations of a batch (no gradient tracking).

    Parameters
    ----------
    layout : Layout
        Index maps of the batch.
    H : Tensor
        Core Hamiltonian ``(B, n, n)`` (padding orbitals on a large diagonal).
    W1, W2 : Tensor
        One- and two-center integrals (``W2`` also packed by :func:`pack_pairs`).
    n_alpha, n_beta : Tensor
        Electrons of each spin ``(B,)``.
    unrestricted : bool
        UHF (two spin densities) instead of closed-shell RHF.
    guess : Tensor
        Initial total density ``(B, n, n)``.
    max_iter, tol_density, tol_energy, diis_size
        Iteration limit, convergence thresholds (largest density change,
        energy change in eV) and DIIS subspace size.
    smearing, smear_steps
        The first ``smear_steps`` iterations use Fermi-Dirac occupations
        with a temperature falling linearly from ``smearing`` (eV) to zero,
        which steers the aufbau occupation to the ground state (open shells,
        near-degenerate frontier orbitals); the converged density has integer
        occupations.
    spin_guess : Tensor, optional
        Initial spin densities ``(2, B, n, n)`` of an unrestricted calculation
        (in place of the split of ``guess``).
    pseudo_diagonalization : float, optional
        Below this largest density change (and with integer occupations) the
        iterations rotate the previous orbitals by first-order occupied-virtual
        mixing in place of a full diagonalization (by default
        :data:`PSEUDO_THRESHOLD` of the device, :data:`QUASI_NEWTON_THRESHOLD` with
        ``quasi_newton``; 0 disables; small bases, below :data:`PSEUDO_MIN_BASIS`,
        or the host's own for iterations on the host, always diagonalize). The converged
        density is checked against the aufbau occupation of a full
        diagonalization, and the iterations go on with full ones if they differ.
    graph_cache, graph_key : optional
        CUDA graphs of the iteration stages (see :class:`SCFGraphs`), looked up by ``graph_key`` (the batch
        composition) in ``graph_cache`` for a run on a GPU; the stages are replayed instead of launched, with the
        same results.
    orbitals, occupations : Tensor, optional
        The converged orbitals ``(S, B, n, n)`` and occupations ``(S, B, n)`` of the previous geometry of a warm
        start (``guess`` its density): where :data:`WARM_ORBITALS` of the device allows, without smeared
        iterations and with pseudo-diagonalization on, the iterations rotate them from the first one.
    bond_order : BondOrder, optional
        The pairs of the bond-order term (:mod:`~.bond_order`), whose energy and Fock matrices enter the SCF.
    schedule : tuple of Tensor, optional
        Smearing per structure, ``(smearing (B,), smear_steps (B,))``, in place of ``smearing`` and
        ``smear_steps``: runs of several schedules in one batch.
    kernels : bool, optional
        Whether the C++ kernels (:mod:`~.scf_cpp`) may run the iterations (default). Their float32 form sums
        in float64, so a ``pure_float32`` model turns them off.
    quasi_newton : bool, optional
        The rotated iterations after the first extrapolate the orbital rotations (:class:`RotationDIIS`) and take
        the Fock matrix of the current density, in place of the DIIS extrapolation of the Fock matrices: fewer
        matrix products per iteration, the same converged solution. It runs without the C++ kernels and graphs.
    closed_tol_density : float, optional
        The density threshold of the closed shells (as many electrons of each spin), where larger than
        ``tol_density``; 0 (default): ``tol_density`` for every structure (see :func:`loose_rows`).

    Returns
    -------
    SCFResult
    """
    if pseudo_diagonalization is None:
        threshold = QUASI_NEWTON_THRESHOLD if quasi_newton else PSEUDO_THRESHOLD
        pseudo_diagonalization = float(_per_device(threshold, H.device))
    with torch.no_grad():
        H = H.detach()
        W1p = pack_one_center(W1.detach()) if isinstance(W1, Tensor) else W1
        W2p = pack_pairs(layout, W2.detach()) if isinstance(W2, Tensor) else W2
        P, n_occ, weight, filled, blocks = scf_start(guess, n_alpha, n_beta, unrestricted, spin_guess)
        filled, blocks = _fixed_shapes(layout, H, filled, blocks)
        min_basis = _per_device(PSEUDO_MIN_BASIS, H.device)
        rotate = pseudo_diagonalization if H.shape[-1] >= min_basis else 0.0
        if not (_per_device(WARM_ORBITALS, H.device) and smear_steps == 0 and rotate > 0.0):
            orbitals = occupations = None
        graphs = None
        if graph_cache is not None and H.is_cuda and not quasi_newton:
            key = (graph_key, tuple(H.shape), H.dtype, unrestricted, diis_size, filled, tuple(blocks),
                   tuple(tuple(Wc.shape) for _, _, _, Wc, _ in W2p),
                   None if bond_order is None else (tuple(bond_order.gather.shape), bond_order.masked))
            graphs = graph_cache.get(key, lambda: SCFGraphs(layout, H, W1p, W2p, n_occ, weight, unrestricted,
                                                            diis_size, filled, blocks, bond_order))
        if graphs is None:
            return scf_solve(layout, H, W1p, W2p, n_alpha, n_beta, unrestricted, guess, max_iter, tol_density,
                             tol_energy, diis_size, smearing, smear_steps, spin_guess, pseudo_diagonalization,
                             _pseudo_min_basis(H), orbitals, occupations, bond_order,
                             STALL_PATIENCE, LEVEL_SHIFT, schedule, kernels, quasi_newton, closed_tol_density)
        loop = graphs.load(H, W1p, W2p, P, orbitals, occupations, layout, n_occ, bond_order)
        loop.schedule = None
        if schedule is not None:
            # the graphs' DIIS is the device form, whose history restarts per structure
            smear_steps = _smear_per_structure(loop, schedule)
        return solve_scf(_GraphedLoop(graphs), layout, H, W1p, W2p, n_occ, weight, unrestricted, diis_size, filled,
                         blocks, max_iter, tol_density, tol_energy, smearing, smear_steps, rotate,
                         orbitals is not None, STALL_PATIENCE, LEVEL_SHIFT, STALL_SETTLED, min_basis,
                         loose_rows(n_occ, unrestricted, closed_tol_density, H))


def scf_solve(layout: Layout, H: Tensor, W1: Dict[str, Tensor], W2: PackedPairs, n_alpha: Tensor, n_beta: Tensor,
              unrestricted: bool, guess: Tensor, max_iter: int, tol_density: float, tol_energy: float,
              diis_size: int, smearing: float, smear_steps: int, spin_guess: Optional[Tensor],
              pseudo_diagonalization: float, min_basis: int, orbitals: Optional[Tensor] = None,
              occupations: Optional[Tensor] = None, bond_order: Optional[BondOrder] = None,
              patience: int = 40, shift: float = 1.0,
              schedule: Optional[Tuple[Tensor, Tensor]] = None, kernels: bool = True,
              quasi_newton: bool = False, closed_tol_density: float = 0.0) -> SCFResult:
    """:func:`run_scf` on packed integrals without graphs (detached inputs); pseudo-diagonalization from
    ``min_basis`` basis functions on, rotating the given ``orbitals`` (with their ``occupations``) from the
    first iteration where it is on and nothing is smeared; ``patience`` and ``shift`` as in :func:`solve_scf`
    (defaults :data:`STALL_PATIENCE`, :data:`LEVEL_SHIFT`); ``kernels``, ``quasi_newton`` and
    ``closed_tol_density`` as in :func:`run_scf`."""
    P, n_occ, weight, filled, blocks = scf_start(guess, n_alpha, n_beta, unrestricted, spin_guess)
    loose = loose_rows(n_occ, unrestricted, closed_tol_density, H)
    filled, blocks = _fixed_shapes(layout, H, filled, blocks)
    rotate = pseudo_diagonalization if H.shape[-1] >= min_basis else 0.0
    if smear_steps != 0 or rotate == 0.0:
        orbitals = occupations = None
    if not torch.jit.is_scripting():
        if schedule is None and orbitals is None and scf_host.fits(H):
            # small arrays on the CPU: the same stages in NumPy (in C++ where those kernels are on), without the
            # cost of a PyTorch operation per step
            if kernels and not (quasi_newton and rotate > 0.0) and scf_cpp.supports(layout, H):
                host = scf_cpp.CppLoop(layout, H, W1, W2, n_occ, weight, unrestricted, diis_size, filled, blocks,
                                       bond_order)
            else:
                host = scf_host.HostLoop(layout, H, W1, W2, n_occ, weight, unrestricted, diis_size, filled,
                                         blocks, bond_order, quasi_newton)
            host.start(P)
            with scf_host.one_blas_thread():
                return solve_scf(host, layout, H, W1, W2, n_occ, weight, unrestricted, diis_size, filled,
                                 blocks, max_iter, tol_density, tol_energy, smearing, smear_steps, rotate, False,
                                 patience, shift, STALL_SETTLED, min_basis, loose)
    loop = SCFLoop(layout, H, W1, W2, n_occ, weight, unrestricted, diis_size, filled, blocks, False, bond_order,
                   quasi_newton)
    if schedule is not None:
        # the device form of DIIS, whose history restarts per structure
        smear_steps = _smear_per_structure(loop, schedule)
        S, n = P.shape[0], H.shape[-1]
        loop.diis = DIIS(H.shape[0], [S, n, n], S * n * n, diis_size, H.dtype, H.device, True)
    loop.start(P, orbitals, occupations)
    return solve_scf(loop, layout, H, W1, W2, n_occ, weight, unrestricted, diis_size, filled, blocks, max_iter,
                     tol_density, tol_energy, smearing, smear_steps, rotate,
                     orbitals is not None and occupations is not None, patience, shift,
                     1e-4, min_basis, loose)                                      # STALL_SETTLED


def scf_with_starts(layout: Layout, H: Tensor, W1: Dict[str, Tensor], W2: PackedPairs, n_alpha: Tensor,
                    n_beta: Tensor, unrestricted: bool, guess: Tensor, max_iter: int, tol_density: float,
                    tol_energy: float, starts: List[Tuple[float, int]], restart_gap: float,
                    pseudo_diagonalization: float, min_basis: int, search: int = 0,
                    bond_order: Optional[BondOrder] = None, quasi_newton: bool = False,
                    stability: bool = False, closed_tol_density: float = 0.0) -> SCFResult:
    """The SCF from each start ``(smearing, smeared iterations)`` where the first may have settled in an
    excited aufbau state (:func:`needs_restart`), then from ``search`` perturbed starts (:func:`search_guess`),
    per structure the converged result of lowest energy (:func:`lowest`) after each run's solution is followed from
    saddle points where ``stability`` (:func:`stabilize`); the rule of :class:`~.nddo.NDDO` (``quasi_newton`` and
    ``closed_tol_density`` as in :func:`run_scf`)."""
    results = [scf_solve(layout, H, W1, W2, n_alpha, n_beta, unrestricted, guess, max_iter, tol_density,
                         tol_energy, 8, starts[0][0], starts[0][1], None, pseudo_diagonalization, min_basis,
                         None, None, bond_order, quasi_newton=quasi_newton,
                         closed_tol_density=closed_tol_density)]
    if len(starts) > 1 and needs_restart(results[0], unrestricted, restart_gap):
        for kt, steps in starts[1:]:
            results.append(scf_solve(layout, H, W1, W2, n_alpha, n_beta, unrestricted, guess, max_iter,
                                     tol_density, tol_energy, 8, kt, steps, None, pseudo_diagonalization,
                                     min_basis, None, None, bond_order, quasi_newton=quasi_newton,
                                     closed_tol_density=closed_tol_density))
    for i in range(search):
        start, spin = search_guess(guess, layout, n_alpha, n_beta, unrestricted, i)
        kt, steps = search_schedule(i)
        results.append(scf_solve(layout, H, W1, W2, n_alpha, n_beta, unrestricted, start, max_iter, tol_density,
                                 tol_energy, 8, kt, steps, spin, pseudo_diagonalization, min_basis, None, None,
                                 bond_order, quasi_newton=quasi_newton, closed_tol_density=closed_tol_density))
    if stability:
        for i in range(len(results)):
            results[i] = stabilize(layout, H, W1, W2, results[i], n_alpha, n_beta, unrestricted, max_iter,
                                   tol_density, tol_energy, bond_order, quasi_newton, pseudo_diagonalization)
    return lowest(results)


def scf_start(guess: Tensor, n_alpha: Tensor, n_beta: Tensor, unrestricted: bool,
              spin_guess: Optional[Tensor]) -> Tuple[Tensor, Tensor, float, int, List[Optional[int]]]:
    """The starting densities ``(S, B, n, n)``, the electrons of each spin ``(S, B)``, the occupation weight,
    the highest occupied orbital count and, per spin, the count shared by all structures (``None`` where they
    differ; the aufbau orbitals of a spin are its first ``n_occ``, so a shared count allows the block form of
    the orbital rotations)."""
    if unrestricted:
        na = n_alpha.to(guess.dtype)
        nb = n_beta.to(guess.dtype)
        tot = (na + nb).clamp(min=1e-12)
        P = torch.stack([guess * (na / tot)[:, None, None], guess * (nb / tot)[:, None, None]])
        if spin_guess is not None:
            P = spin_guess.detach().clone()
        n_occ = torch.stack([n_alpha, n_beta])
        weight = 1.0
    else:
        P = guess.unsqueeze(0)
        n_occ = n_alpha.unsqueeze(0)
        weight = 2.0
    counts = torch.jit.annotate(List[List[int]], n_occ.tolist())
    filled = 0
    blocks: List[Optional[int]] = []
    for c in counts:
        same = True
        for x in c:
            filled = max(filled, x)
            same = same and x == c[0]
        if len(c) > 0 and same:
            blocks.append(c[0])
        else:
            blocks.append(None)
    return P, n_occ, weight, filled, blocks


def loose_rows(n_occ: Tensor, unrestricted: bool, closed_tol_density: float, H: Tensor) -> Optional[Tensor]:
    """The density tolerance per structure ``(B,)`` that holds where larger than a run's: ``closed_tol_density``
    for the closed shells (as many electrons of each spin, from the electrons per spin ``n_occ`` ``(S, B)``), 0
    for the others; ``None`` where ``closed_tol_density`` is 0."""
    if closed_tol_density <= 0.0:
        return None
    closed = n_occ[0] == n_occ[1] if unrestricted else torch.ones_like(n_occ[0], dtype=torch.bool)
    return torch.where(closed, torch.full(closed.shape, closed_tol_density, dtype=H.dtype, device=H.device),
                       torch.zeros(closed.shape, dtype=H.dtype, device=H.device))


def _smear_per_structure(loop: SCFLoop, schedule: Tuple[Tensor, Tensor]) -> int:
    """Smearing per structure on ``loop``: the initial temperatures and the numbers of smeared iterations of
    ``schedule``; the largest number."""
    steps = schedule[1].to(torch.long)
    ends = torch.jit.annotate(List[int], torch.unique(steps).tolist())
    loop.schedule = (schedule[0], steps, ends)
    return max(ends)


def float32_tolerance(H: Tensor, tol_density: float) -> float:
    """The density tolerance of an SCF on float32 core Hamiltonians ``H``: ``tol_density``
    (:func:`~.scf_host.guarded_density`, so a float32 SCF keeps a density criterion), or where larger the round-off
    level of float32 iterations, ``0.4 eps`` times the largest element of ``H`` in eV (``eps`` of float32: 5e-6
    at 100 eV). The orbital gradient's tolerance is then at least ``16 eps`` times that element
    (:func:`~.scf_host.gradient_tolerance`), and an energy change counts from 16 units in the last place of the
    float32 energy on. The padding orbitals' diagonal does not count."""
    tol = guarded_density(tol_density)
    if H.numel() == 0:
        return tol
    real = torch.where(H.abs() < 0.5e4, H.abs(), torch.zeros_like(H))         # PAD_ENERGY
    return max(tol, 0.4 * 1.1920928955078125e-07 * float(real.max()))


def _iterate(loop: SCFLoop, max_iter: int, smear_steps: int, smearing: float, rotate: float, tol_density: float,
             tol_energy: float, seeded: bool = False, patience: int = 0, single: bool = False,
             settled: float = 0.0, budget: Optional[List[int]] = None,
             eligible: Optional[List[bool]] = None) -> Tuple[int, bool, List[int], List[int]]:
    """The SCF iterations on a started :class:`SCFLoop` (or the same replayed from graphs).

    Each structure takes the steps it takes alone, whatever the others in the batch: after its smeared iterations
    and below the density change ``rotate`` it rotates its orbitals (where ``eligible``, one flag per structure,
    default all) else diagonalizes, and it stops when it stalls (no new smallest density change for ``patience``
    iterations after its smeared ones; 0 never), when its density change falls below ``settled`` (0 never) or
    after its ``budget`` of iterations (one count per structure, default ``max_iter``). A loop ``seeded`` with
    orbitals rotates them from the first iteration; ``single`` tells a loop on float32 matrices (the orbital
    gradient's tolerance).

    Returns the iteration count, whether the last iteration rotated orbitals, and per structure the iterations it
    took and why it stopped: 0 converged (or not started), 1 stalled, 2 settled, 3 out of iterations."""
    it, have_orbitals, rotated = 0, seeded, False
    change, de_max, dg_max = 0.0 if seeded else float("inf"), float("inf"), float("inf")
    tol_gradient = gradient_tolerance(tol_density, single)
    loop.settle(False, tol_density, tol_energy)
    # the choices per structure on the host (a few scalars each)
    active = loop.progress()[1]
    nb = len(active)
    device = loop.flag.device
    last = [0.0 if seeded else float("inf")] * nb
    count = [0] * nb
    reason = [0] * nb
    best = [float("inf")] * nb
    best_it = [0] * nb
    cap = [max_iter] * nb if budget is None else budget
    can = [True] * nb if eligible is None else eligible
    end = [smear_steps] * nb
    schedule = loop.schedule
    ends = torch.jit.annotate(List[int], [])
    if schedule is not None:
        ends = schedule[2]
        smear_steps = max(ends)
        end = torch.jit.annotate(List[int], schedule[1].tolist())
    while it < max_iter and any(active):
        it += 1
        kt_at = torch.jit.annotate(Optional[Tensor], None)
        if schedule is not None:
            kt0, steps = schedule[0], schedule[1]
            for e in ends:
                if it == e:
                    loop.diis.reset_rows(steps == e)
            loop.settle_rows(steps.clamp(min=1) <= it)
            if it < smear_steps:
                kt_at = torch.where(steps > it, kt0 * (1.0 - it / steps.clamp(min=1).to(kt0.dtype)),
                                    torch.zeros_like(kt0))
        else:
            if it == smear_steps:
                loop.diis.reset()       # forget the fractional-occupation history
            if it == max(smear_steps, 1):
                loop.settle(True, tol_density, tol_energy)
        loop.fock_step()
        kt = smearing * (1.0 - it / smear_steps) if it < smear_steps else 0.0
        # 0 every structure diagonalizes, 1 every one rotates, 2 some rotate and the others diagonalize
        step = 0
        keep = [False] * nb
        if rotate > 0.0 and have_orbitals:
            rows = [active[b] and can[b] and end[b] < it and last[b] < rotate for b in range(nb)]
            if any(rows):
                # the structures that stopped go along with the rotated ones
                along = [rows[b] or not active[b] for b in range(nb)]
                loop.rotate_step(None if all(along) else torch.tensor(along, device=device))
                read = torch.jit.annotate(List[float], torch.cat([
                    torch.stack([loop.dP.max(), loop.dE.max(), loop.dG.max()]),
                    loop.flag.to(loop.dP.dtype)]).tolist())
                change, de_max, dg_max = read[0], read[1], read[2]
                # those with a near-degenerate pair diagonalize instead
                keep = [rows[b] and read[3 + b] == 0.0 for b in range(nb)]
                if not any([active[b] and not keep[b] for b in range(nb)]):
                    step = 1
                elif any(keep):
                    step = 2
        if step != 1:
            held = loop.hold() if step == 2 else torch.jit.annotate(List[Tensor], [])
            loop.diagonalize()
            if kt_at is not None:
                loop.occupy_at(kt_at)
            else:
                loop.occupy(kt)
            if step == 2:
                loop.merge(torch.tensor([keep[b] or not active[b] for b in range(nb)], device=device), held)
            values = loop.changes()
            change, de_max, dg_max = values[0], values[1], values[2]
        rotated = step > 0
        loop.commit()
        have_orbitals = True
        last, live = loop.progress()
        for b in range(nb):
            if active[b]:
                count[b] += 1
        # every structure is converged when the largest changes are below the thresholds
        if change < tol_density and de_max < tol_energy and dg_max < tol_gradient and it >= smear_steps:
            return it, rotated, count, reason
        stopped = False
        for b in range(nb):
            if not live[b]:
                continue
            why = 0
            if settled > 0.0 and last[b] < settled:
                why = 2
            elif patience > 0 and end[b] < it:
                if last[b] < best[b]:
                    best[b] = last[b]
                    best_it[b] = it
                elif it - best_it[b] >= patience:
                    why = 1
            if why == 0 and count[b] >= cap[b]:
                why = 3
            if why > 0:
                reason[b] = why
                live[b] = False
                stopped = True
        if stopped:
            loop.active.copy_(loop.active & torch.tensor(live, device=device))
        active = live
    # those still iterating at max_iter are out of iterations too
    for b in range(nb):
        if active[b]:
            reason[b] = 3
    return it, rotated, count, reason


def solve_scf(loop: SCFLoop, layout: Layout, H: Tensor, W1: Dict[str, Tensor], W2: PackedPairs, n_occ: Tensor,
              weight: float, unrestricted: bool, diis_size: int, filled: int, blocks: List[Optional[int]],
              max_iter: int, tol_density: float, tol_energy: float, smearing: float, smear_steps: int,
              rotate: float, seeded: bool = False, patience: int = 0, shift: float = 0.0,
              settled: float = STALL_SETTLED, min_basis: int = 0, loose: Optional[Tensor] = None) -> SCFResult:
    """The iterations of a started loop and the converged quantities: after rotations the eigenpairs from the
    occupied and virtual blocks, and a check of the density against the aufbau occupation of the converged Fock
    matrix (a rotated solution with another occupation goes on with full diagonalizations). Structures with
    fewer than ``min_basis`` basis functions always diagonalize.

    A structure that stalls (no new smallest density change for ``patience`` iterations: DIIS wandering between
    nearby solutions, or over an energy far from quadratic in the density) goes on from its last density with
    plain iterations (no extrapolation) on the Fock matrices with the virtual orbitals raised by ``shift`` eV
    (level shifting: the same solutions, smaller steps that lower the energy), full diagonalizations and the
    aufbau check. Once its density changes by less than ``settled``, extrapolated iterations on the shifted
    matrices converge it (plain ones again if those stall too). Every structure has ``max_iter`` iterations in
    all, and takes the steps it takes alone.

    On float32 matrices (a float32 model with ``pure_float32``) a density tolerance below their round-off is
    raised to it (:func:`float32_tolerance`). ``loose``: a density tolerance per structure that holds where
    larger (:func:`loose_rows`)."""
    single = H.dtype == torch.float32
    if loose is not None:
        loop.set_loose(loose)
    if single:
        tol_density = float32_tolerance(H, tol_density)
    eligible = torch.jit.annotate(Optional[List[bool]], None)
    if rotate > 0.0:
        eligible = torch.jit.annotate(List[bool], (layout.valid.sum(-1) >= min_basis).tolist())
    it, rotated, used, reason = _iterate(loop, max_iter, smear_steps, smearing, rotate, tol_density, tol_energy,
                                         seeded, patience, single, 0.0, None, eligible)
    nb = len(used)
    check = rotate
    # the structures that stopped without converging, and those that go on
    open_ = [r > 0 for r in reason]
    go = [reason[b] == 1 and used[b] < max_iter for b in range(nb)]
    if shift > 0.0 and any(go):
        shifted = SCFLoop(layout, H, W1, W2, n_occ, weight, unrestricted, 1, filled, blocks, False,
                          loop.bond_order)
        shifted.shift = shift
        if loose is not None:
            shifted.set_loose(loose)
        shifted.start(loop.P.clone())
        shifted.active.copy_(torch.tensor(go, device=H.device))          # the others stay as they are
        _, rotated, more, why = _iterate(shifted, max_iter, 0, smearing, 0.0, tol_density, tol_energy, False, 0,
                                         single, settled, [max_iter - u for u in used])
        _account(go, used, open_, more, why)
        loop, check = shifted, 1.0
        go = [go[b] and why[b] == 2 and used[b] < max_iter for b in range(nb)]
        for size in [diis_size, 1]:
            if not any(go):
                break
            # settled near a solution: extrapolated iterations converge it, plain ones where those stall again
            again = SCFLoop(layout, H, W1, W2, n_occ, weight, unrestricted, size, filled, blocks, False,
                            loop.bond_order)
            again.shift = shift
            if loose is not None:
                again.set_loose(loose)
            again.start(loop.P.clone())
            again.active.copy_(torch.tensor(go, device=H.device))
            _, rotated, more, why = _iterate(again, max_iter, 0, smearing, 0.0, tol_density, tol_energy, False,
                                             patience if size > 1 else 0, single, 0.0, [max_iter - u for u in used])
            _account(go, used, open_, more, why)
            loop = again
            go = [go[b] and why[b] == 1 and used[b] < max_iter for b in range(nb)]
    total = max(used) if nb > 0 else it
    result, P_aufbau = _converged(loop, layout, H, W1, W2, n_occ, weight, unrestricted, filled, blocks, total,
                                  rotated, smear_steps, max_iter, tol_density, tol_energy, check, loose)
    if P_aufbau is not None:
        # a rotated solution with another occupation goes on with full diagonalizations (those structures, and
        # the ones stopped with iterations left)
        moved = (P_aufbau - result.densities).abs().amax(dim=(0, 2, 3)) > max(1e3 * guarded_density(tol_density), 1e-6)
        shifts = torch.jit.annotate(List[bool], moved.tolist())
        still = [(shifts[b] or open_[b]) and used[b] < max_iter for b in range(nb)]
        if any(still):
            loop = SCFLoop(layout, H, W1, W2, n_occ, weight, unrestricted, diis_size, filled, blocks, False,
                           loop.bond_order)
            if loose is not None:
                loop.set_loose(loose)
            loop.start(torch.where(moved[None, :, None, None], P_aufbau, result.densities))
            loop.active.copy_(torch.tensor(still, device=H.device))
            _, _, more, why = _iterate(loop, max_iter, 0, smearing, 0.0, tol_density, tol_energy, False, 0, single,
                                       0.0, [max_iter - u for u in used])
            _account(still, used, open_, more, why)
            total = max(used)
            result, _ = _converged(loop, layout, H, W1, W2, n_occ, weight, unrestricted, filled, blocks, total,
                                   False, 0, max_iter, tol_density, tol_energy, 0.0, loose)
    converged = result.converged
    if any(open_):
        converged = converged & ~torch.tensor(open_, device=converged.device)
    return SCFResult(result.densities, result.orbitals, result.energies, result.occupations, total, converged,
                     result.electronic)


def _account(rows: List[bool], used: List[int], open_: List[bool], more: List[int], why: List[int]) -> None:
    """Add the iterations ``more`` of the structures ``rows`` of a follow-up to ``used``, and whether they stopped
    without converging (``why``) to ``open_``."""
    for b in range(len(rows)):
        if rows[b]:
            used[b] += more[b]
            open_[b] = why[b] > 0


def _converged(loop: SCFLoop, layout: Layout, H: Tensor, W1: Dict[str, Tensor], W2: PackedPairs, n_occ: Tensor,
               weight: float, unrestricted: bool, filled: int, blocks: List[Optional[int]], it: int, rotated: bool,
               smear_steps: int, max_iter: int, tol_density: float, tol_energy: float,
               rotate: float, loose: Optional[Tensor] = None) -> Tuple[SCFResult, Optional[Tensor]]:
    """The converged quantities of the iterations of :func:`_iterate`, and the aufbau density of the converged
    Fock matrix where a rotated solution has another occupation (else ``None``); ``loose`` as in
    :func:`solve_scf`."""
    dP = loop.dP
    if loose is not None:
        converged = (dP < torch.clamp(loose.to(dP.dtype), min=tol_density)) & (loop.dE < tol_energy)
    else:
        converged = (dP < tol_density) & (loop.dE < tol_energy)
    if it < smear_steps:
        # not "& (it >= smear_steps)": TorchScript makes the flags integers with a Python bool
        converged = torch.zeros_like(converged)
    P = loop.P.clone()
    kernel = torch.jit.annotate(Optional[Tuple[Tensor, Tensor]], None)
    if not torch.jit.is_scripting():
        if isinstance(loop, scf_cpp.CppLoop) and loop.bond_order is None:
            kernel = loop.fock_energy()             # the same matrices in the loop's kernel
    if kernel is not None:
        F, e_el = kernel
    else:
        F, e_el = _fock_energy(layout, H, W1, W2, P, unrestricted, loop.bond_order)
    # and a stationary point: the orbital gradient of the final density
    FP = _bmm(F, P)
    tol_gradient = gradient_tolerance(tol_density, F.dtype == torch.float32)
    converged = converged & ((FP - FP.transpose(-1, -2)).amax(dim=(0, 2, 3)) < tol_gradient)
    # after rotations the converged orbitals separate the occupied and virtual spaces of F (to the SCF
    # tolerance): the eigenpairs from the two smaller blocks, a full diagonalization otherwise
    pairs = _block_eigenpairs(F, loop.C, blocks) if rotated and it < max_iter else None
    if pairs is not None:
        eps, C = pairs
    else:
        eps, C = eigh(F)
        canonical = canonical_orbitals(eps, C, n_occ)
        if canonical is not None:
            C = canonical
    occ = _occupations(eps, n_occ, weight)
    restart = torch.jit.annotate(Optional[Tensor], None)
    if pairs is None and rotate > 0.0 and it < max_iter:
        P_aufbau = density(C, occ, filled)
        if float((P_aufbau - P).abs().max()) > max(1e3 * guarded_density(tol_density), 1e-6):
            restart = P_aufbau
    return SCFResult(P, C, eps, occ, it, converged, e_el), restart


def _block_eigenpairs(F: Tensor, C: Tensor, blocks: List[Optional[int]]) -> Optional[Tuple[Tensor, Tensor]]:
    """Eigenvalues and orbitals of the Fock matrices ``F`` ``(S, B, n, n)`` from the occupied (the first ``o`` of
    each spin, ``blocks``) and virtual blocks of the orbitals ``C`` that separate them: ``None`` where the blocks
    are not those of every structure, or where an occupied eigenvalue is not below every virtual one (then the
    aufbau occupation needs a full diagonalization)."""
    n = F.shape[-1]
    sizes: List[int] = []
    for o in blocks:
        if o is None or o == 0 or o == n:
            return None
        sizes.append(o)
    eps: List[Tensor] = []
    orbitals: List[Tensor] = []
    for s in range(len(sizes)):
        o = sizes[s]
        Fs, Cs = F[s], C[s]
        O, V = Cs[..., :o], Cs[..., o:]
        eo, Uo = eigh(torch.matmul(O.transpose(-1, -2), torch.matmul(Fs, O)))
        ev, Uv = eigh(torch.matmul(V.transpose(-1, -2), torch.matmul(Fs, V)))
        eps.append(torch.cat([eo, ev], -1))
        orbitals.append(torch.cat([torch.matmul(O, Uo), torch.matmul(V, Uv)], -1))
        if not bool((eo.amax(-1) < ev.amin(-1)).all()):
            return None
    return torch.stack(eps), torch.stack(orbitals)


def _pseudo_diagonalize(F: Tensor, C: Tensor, occupied: Tensor, blocks: Optional[List[Optional[int]]] = None,
                        min_gap: float = 0.5) -> Tuple[Tensor, Tensor]:
    """Orbitals of ``F`` ``(S, B, n, n)`` from the previous ones ``C`` by first-order occupied-virtual mixing,
    ``C (1 + K - K^T)`` with ``K_ia = F_ia / (F_aa - F_ii)`` in the basis of ``C``, orthonormalized (the occupied
    and the virtual spaces stay apart), and the structures ``(B,)`` with an occupied and a virtual orbital closer
    than ``min_gap`` (eV), which need a full diagonalization instead. ``blocks`` (per spin, optional) gives the
    count of leading occupied orbitals shared by all structures, which allows the block form."""
    if blocks is not None:
        sizes: List[int] = []
        for o in blocks:
            if o is not None:
                sizes.append(o)
        if len(sizes) == len(blocks):
            if len(sizes) == 1 or sizes[0] == sizes[1]:
                return _pseudo_diagonalize_blocks(F, C, sizes[0], min_gap)
            c0, f0 = _pseudo_diagonalize_blocks(F[0:1], C[0:1], sizes[0], min_gap)
            c1, f1 = _pseudo_diagonalize_blocks(F[1:2], C[1:2], sizes[1], min_gap)
            return torch.cat([c0, c1]), f0 | f1
    Fm = torch.matmul(C.transpose(-1, -2), torch.matmul(F, C))
    d = Fm.diagonal(dim1=-2, dim2=-1)
    ov = occupied.unsqueeze(-1) & ~occupied.unsqueeze(-2)              # i occupied (rows), a virtual (columns)
    gap = d.unsqueeze(-2) - d.unsqueeze(-1)                            # F_aa - F_ii
    flag = _any_per_structure(ov & (gap < min_gap))
    K = torch.where(ov, Fm / torch.where(ov, gap, torch.ones_like(gap)), torch.zeros_like(Fm))
    C = C + torch.matmul(C, K - K.transpose(-1, -2))
    L = torch.linalg.cholesky_ex(torch.matmul(C.transpose(-1, -2), C))[0]
    return torch.linalg.solve_triangular(L, C.transpose(-1, -2), upper=False).transpose(-1, -2), flag


def _any_per_structure(mask: Tensor) -> Tensor:
    """Whether any element of each structure of ``mask`` ``(S, B, i, j)`` is set: ``(B,)``."""
    return mask.any(-1).any(-1).any(0)


def orbital_energies(F: Tensor, C: Tensor) -> Tensor:
    """The diagonal ``C^T F C`` ``(S, B, n)``: the energies of the orbitals ``C`` in the Fock matrices ``F``."""
    return (C * torch.matmul(F, C)).sum(-2)


def _orthonormal_with(X: Tensor, gram: Tensor) -> Tensor:
    """``X L^-T`` with ``L L^T = gram``, the Gram matrix of ``X`` given."""
    L = torch.linalg.cholesky_ex(gram)[0]
    return torch.linalg.solve_triangular(L.transpose(-1, -2), X, upper=True, left=False)


def _rotated_blocks(F: Tensor, C: Tensor, e_occ: Tensor, o: int,
                    min_gap: float) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """The occupied and virtual blocks ``O``, ``V`` of ``C`` (the first ``o`` orbitals occupied), the gradient
    ``O^T F V``, the energy differences (virtual ones from ``F``, occupied ones ``e_occ``) and the structures with a
    pair closer than ``min_gap``."""
    O, V = C[..., :o], C[..., o:]
    FV = torch.matmul(F, V)
    gap = (V * FV).sum(-2).unsqueeze(-2) - e_occ.unsqueeze(-1)
    return O, V, torch.matmul(O.transpose(-1, -2), FV), gap, _any_per_structure(gap < min_gap)


def _rotate_blocks(O: Tensor, V: Tensor, K: Tensor) -> Tensor:
    """The orbitals ``[O - V K^T, V + O K]`` orthonormalized, their Gram matrices ``1 + K K^T`` and
    ``1 + K^T K`` (exact for orthonormal ``[O, V]``)."""
    Kt = K.transpose(-1, -2)
    eye_o = torch.eye(K.shape[-2], dtype=K.dtype, device=K.device)
    eye_v = torch.eye(K.shape[-1], dtype=K.dtype, device=K.device)
    return torch.cat([_orthonormal_with(O - torch.matmul(V, Kt), eye_o + symmetric_product(K)),
                      _orthonormal_with(V + torch.matmul(O, K), eye_v + symmetric_product(Kt))], dim=-1)


def quasi_newton_rotation(F: Tensor, C: Tensor, eps: Tensor, occ: Tensor, blocks: List[Optional[int]],
                          history: RotationDIIS, min_gap: float = 0.5) -> Tuple[Tensor, Tensor, Tensor]:
    """Orbitals of ``F`` ``(S, B, n, n)`` from the previous ones ``C`` by the extrapolated rotation of
    ``history`` (:class:`RotationDIIS`), the structures ``(B,)`` with an occupied and a virtual orbital closer
    than ``min_gap`` (eV), and the largest orbital gradient of each structure ``(B,)`` (occupation times the
    occupied-virtual element of ``F`` in the orbitals ``C``).

    Where every structure has the same occupied count per spin (``blocks``) the products run on the occupied and
    virtual blocks, with the occupied orbital energies ``eps`` of the last diagonalization in the denominators;
    otherwise on the whole matrices with the occupied-virtual elements masked."""
    sizes: List[int] = []
    for o in blocks:
        if o is not None:
            sizes.append(o)
    if len(sizes) == len(blocks) and len(sizes) > 0:
        same = len(sizes) == 1 or sizes[0] == sizes[1]
        spins: List[Tuple[int, int, int]] = []
        if same:
            spins.append((0, F.shape[0], sizes[0]))
        else:
            spins.append((0, 1, sizes[0]))
            spins.append((1, 2, sizes[1]))
        Os: List[Tensor] = []
        Vs: List[Tensor] = []
        Gs: List[Tensor] = []
        gaps: List[Tensor] = []
        flag = torch.zeros([F.shape[1]], dtype=torch.bool, device=F.device)
        grad = torch.zeros([F.shape[1]], dtype=F.dtype, device=F.device)
        for a, b, o in spins:
            O, V, G, gap, f = _rotated_blocks(F[a:b], C[a:b], eps[a:b, :, :o], o, min_gap)
            Os.append(O)
            Vs.append(V)
            Gs.append(G)
            gaps.append(gap)
            flag = flag | f
            if G.shape[-2] > 0 and G.shape[-1] > 0:
                # a spin without virtual (or occupied) orbitals has no gradient
                w = occ[a:b, :, :o].amax(-1)
                grad = torch.maximum(grad, (G.abs().amax(dim=(-2, -1)) * w).amax(0))
        K = history.step(Gs, gaps)
        parts: List[Tensor] = []
        for j in range(len(K)):
            parts.append(_rotate_blocks(Os[j], Vs[j], K[j]))
        return torch.cat(parts), flag, grad
    occupied = occ > 0
    Fm = torch.matmul(C.transpose(-1, -2), torch.matmul(F, C))
    d = Fm.diagonal(dim1=-2, dim2=-1)
    ov = occupied.unsqueeze(-1) & ~occupied.unsqueeze(-2)              # i occupied (rows), a virtual (columns)
    gap = d.unsqueeze(-2) - d.unsqueeze(-1)                            # F_aa - F_ii
    flag = _any_per_structure(ov & (gap < min_gap))
    G = torch.where(ov, Fm, torch.zeros_like(Fm))
    grad = (G.abs() * occ.unsqueeze(-1)).amax(dim=(-2, -1)).amax(0)
    K = history.step([G], [torch.where(ov, gap, torch.ones_like(gap))])[0]
    C = C + torch.matmul(C, K - K.transpose(-1, -2))
    return _orthonormal(C), flag, grad


def _orthonormal(X: Tensor) -> Tensor:
    """``X L^-T`` with ``L L^T = X^T X``."""
    L = torch.linalg.cholesky_ex(torch.matmul(X.transpose(-1, -2), X))[0]
    return torch.linalg.solve_triangular(L.transpose(-1, -2), X, upper=True, left=False)


def _pseudo_diagonalize_blocks(F: Tensor, C: Tensor, o: int, min_gap: float) -> Tuple[Tensor, Tensor]:
    """:func:`_pseudo_diagonalize` where the occupied orbitals are the first ``o`` of every structure: the
    products run on the occupied and virtual blocks ``O``, ``V`` only, ``O - V K^T`` and ``V + O K``."""
    O, V = C[..., :o], C[..., o:]
    FC = torch.matmul(F, C)
    FO, FV = FC[..., :o], FC[..., o:]
    gap = (V * FV).sum(-2).unsqueeze(-2) - (O * FO).sum(-2).unsqueeze(-1)        # F_aa - F_ii, (S, B, o, v)
    flag = _any_per_structure(gap < min_gap)
    K = torch.matmul(O.transpose(-1, -2), FV) / gap
    O, V = O - torch.matmul(V, K.transpose(-1, -2)), V + torch.matmul(O, K)
    return torch.cat([_orthonormal(O), _orthonormal(V)], dim=-1), flag


def frontier_gap(result: SCFResult) -> Tensor:
    """The HOMO-LUMO gap ``(B,)`` (eV) of each structure, the smaller of the two spins of an unrestricted
    result (a structure without a virtual orbital gets the padding's distance)."""
    occupied = result.occupations > 0.0
    eps = result.energies
    pad = 1.0e4                                                          # PAD_ENERGY
    homo = torch.where(occupied, eps, torch.full_like(eps, -pad)).amax(-1)
    lumo = torch.where(occupied | (eps > 0.5 * pad), torch.full_like(eps, pad), eps).amin(-1)
    return (lumo - homo).amin(0)


def homo_orbitals(result: SCFResult) -> Tuple[Tensor, Tensor]:
    """The highest occupied orbital ``(B, n)`` of each structure and its spin ``(B,)``: of an unrestricted
    result the higher of the two spins' highest occupied orbitals (a structure without electrons gets zeros)."""
    occupied = result.occupations > 0.0
    eps = torch.where(occupied, result.energies, torch.full_like(result.energies, -1.0e30))
    e_top, i_top = eps.max(-1)                                            # (S, B)
    spin = e_top.argmax(0)
    b = torch.arange(spin.shape[0], device=spin.device)
    vec = result.orbitals[spin, b, :, i_top[spin, b]]
    has = occupied.any(-1).any(0)
    return torch.where(has[:, None], vec, torch.zeros_like(vec)), spin


def search_schedule(index: int) -> Tuple[float, int]:
    """Fermi temperature (eV) and annealing iterations of search start ``index`` (:func:`search_guess`): the
    occupation kicks anneal, the density kicks run plain."""
    return (1.0, 80) if index % 2 == 0 else (0.0, 0)


def _hash_noise(seed: int, salt: float, numel: int, like: Tensor) -> Tensor:
    """``numel`` values in [-1, 1): the fractional part of a scaled sine of the index, the same on every device."""
    i = torch.arange(numel, dtype=torch.float64, device=like.device)
    x = torch.sin(i * 12.9898 + float(seed) * 78.233 + salt) * 43758.5453
    return ((x - torch.floor(x)) * 2.0 - 1.0).to(like.dtype)


def _kicked_occupations(d: Tensor, valid: Tensor, count: Tensor, seed: int, salt: float) -> Tensor:
    """Orbital occupations ``d`` ``(B, n)`` scaled by ``1 + u`` (``u`` of :func:`_hash_noise`) and renormalized to
    ``count`` electrons per structure."""
    u = _hash_noise(seed, salt, d.shape[0] * d.shape[1], d).reshape(d.shape)
    k = d * (1.0 + u) * valid
    total = k.sum(-1, keepdim=True)
    return k * (count.to(d.dtype)[:, None] / torch.where(total > 0.0, total, torch.ones_like(total)))


def search_guess(guess: Tensor, layout: Layout, n_alpha: Tensor, n_beta: Tensor, unrestricted: bool,
                 index: int) -> Tuple[Tensor, Optional[Tensor]]:
    """The starting densities of search start ``index`` (seed ``index // 2``), deterministic: an even start scales
    each orbital's occupation of ``guess`` by a factor in [0, 2) and renormalizes to the electron count (an
    unrestricted one then scales each spin's share of it again, the two spins apart), an odd one adds symmetric
    noise of amplitude 0.3 to ``guess``. Returns the total density and, of an unrestricted even start, the spin
    densities (else ``None``: the split of the total)."""
    B, n = guess.shape[0], guess.shape[-1]
    seed = index // 2
    valid = layout.valid.to(guess.dtype)
    if index % 2 == 1:
        N = _hash_noise(seed, 0.0, B * n * n, guess).reshape(B, n, n)
        N = 0.5 * (N + N.transpose(-1, -2)) * valid[:, :, None] * valid[:, None, :]
        return guess + 0.3 * N, None
    d = _kicked_occupations(torch.diagonal(guess, dim1=-2, dim2=-1) * valid, valid, n_alpha + n_beta, seed, 0.0)
    if not unrestricted:
        return torch.diag_embed(d), None
    # each spin kicked again from the kicked total: the wider spread reaches more open-shell states
    a = _kicked_occupations(d, valid, n_alpha, seed, 17.0)
    b = _kicked_occupations(d, valid, n_beta, seed, 18.0)
    return torch.diag_embed(a + b), torch.stack([torch.diag_embed(a), torch.diag_embed(b)])


def restart_mask(first: SCFResult, open_shell: Tensor, restart_gap: float) -> Tensor:
    """The structures ``(B,)`` whose cold start runs its further starts after ``first``: the open shells
    (``open_shell``, those solved unrestricted), those not converged, and those with a frontier gap below
    ``restart_gap`` (eV), where the first run may have settled in an excited aufbau state."""
    return open_shell | (~first.converged) | (frontier_gap(first) < restart_gap)


def needs_restart(first: SCFResult, unrestricted: bool, restart_gap: float) -> bool:
    """Whether a batch solved unrestricted, or any of its structures, needs the further starts
    (:func:`restart_mask`)."""
    return unrestricted or bool(restart_mask(first, torch.zeros_like(first.converged), restart_gap).any())


def restrict(layout: Layout, idx: Tensor, H: Tensor, W1: Tensor, W2: Tensor,
             bond_order: Optional[BondOrder] = None) -> Tuple[Layout, Tensor, Tensor, Tensor, Optional[BondOrder]]:
    """The SCF inputs of the structures ``idx`` of a batch, in that order (a structure may come more than once):
    their layout (same basis size), core Hamiltonians, one- and two-center integrals (``(N, ...)`` and
    ``(P, ...)``, after a leading axis of two in the split form of :func:`is_split`) and bond-order pairs. Atoms
    without orbitals (the ghosts of a bucket) and their pairs are left out."""
    device = H.device
    keep = (layout.ao < layout.n_basis).any(1)
    struct = torch.where(keep, layout.atom_struct, torch.full_like(layout.atom_struct, -1))
    # the position of every kept atom among the kept atoms of its structure
    onehot = (struct.unsqueeze(1) == torch.arange(layout.n_struct, device=device).unsqueeze(0)).to(torch.long)
    local = (onehot.cumsum(0) - onehot).gather(1, layout.atom_struct.clamp(min=0).unsqueeze(1)).squeeze(1)
    pair_struct = torch.where(keep[layout.pair_a] & keep[layout.pair_b], layout.atom_struct[layout.pair_a],
                              torch.full_like(layout.pair_a, -1))
    atoms, owner, pairs, pa, pb = [], [], [], [], []
    bo_rows, bo_a, bo_b = [], [], []
    bo_struct = torch.full([0], -1, dtype=torch.long, device=device)
    if bond_order is not None:
        bo_struct = torch.where(keep[bond_order.atom_a] & keep[bond_order.atom_b], bond_order.struct,
                                torch.full_like(bond_order.struct, -1))
    offset = 0
    for j, s in enumerate(torch.jit.annotate(List[int], idx.tolist())):
        a = (struct == s).nonzero().squeeze(-1)
        atoms.append(a)
        owner.append(torch.full_like(a, j))
        p = (pair_struct == s).nonzero().squeeze(-1)
        pairs.append(p)
        pa.append(offset + local[layout.pair_a[p]])
        pb.append(offset + local[layout.pair_b[p]])
        if bond_order is not None:
            q = (bo_struct == s).nonzero().squeeze(-1)
            bo_rows.append(q)
            bo_a.append(offset + local[bond_order.atom_a[q]])
            bo_b.append(offset + local[bond_order.atom_b[q]])
        offset += int(a.numel())
    atom_idx, pair_idx = torch.cat(atoms), torch.cat(pairs)
    n_sub = int(idx.numel())
    sub = Layout(n_sub, layout.n_basis, layout.k, torch.cat(owner), layout.ao[atom_idx], torch.cat(pa),
                 torch.cat(pb), layout.valid[idx], layout.group_min_pairs)
    bo: Optional[BondOrder] = None
    if bond_order is not None:
        rows = torch.cat(bo_rows)
        if rows.numel() > 0:
            bo = bond_order_index(sub.atom_struct, sub.ao, torch.cat(bo_a), torch.cat(bo_b), n_sub, layout.n_basis,
                                  bond_order.coef[rows], bond_order.lower[rows], bond_order.width[rows])
    W2p = padded_pair_integrals(layout, W2)
    if is_split(W1, True):
        # the split form keeps its Coulomb and exchange copies on the leading axis
        return sub, H[idx], W1[:, atom_idx], W2p[:, pair_idx], bo
    return sub, H[idx], W1[atom_idx], W2p[pair_idx], bo


def padded_pair_integrals(layout: Layout, W2: Tensor) -> Tensor:
    """The two-center integrals ``(P, k, k, k, k)`` of every pair from either form of :func:`pack_pairs`
    (``(2, P, k, k, k, k)`` from the split forms of :func:`is_split`)."""
    if W2.dim() == 2:
        return torch.stack([_padded_pairs(layout, W2[0]), _padded_pairs(layout, W2[1])])
    if W2.dim() != 1:
        return W2
    return _padded_pairs(layout, W2)


def _padded_pairs(layout: Layout, W2: Tensor) -> Tensor:
    """:func:`padded_pair_integrals` of the 1-D grouped form."""
    k = layout.k
    out = W2.new_zeros([int(layout.pair_a.shape[0]), k, k, k, k])
    pieces = W2.split(_group_sizes(layout))
    groups = layout.pair_groups()
    for g in range(len(groups)):
        ka, kb, rows = groups[g][0], groups[g][1], groups[g][2]
        block = pieces[g].view(-1, ka, ka, kb, kb)
        out = out.index_copy(0, rows, torch.nn.functional.pad(block, [0, k - kb, 0, k - kb, 0, k - ka, 0, k - ka]))
    return out


def take_structures(result: SCFResult, idx: Tensor) -> SCFResult:
    """The structures ``idx`` of a result."""
    return SCFResult(result.densities[:, idx], result.orbitals[:, idx], result.energies[:, idx],
                     result.occupations[:, idx], result.iterations, result.converged[idx], result.electronic[idx])


def put_structures(result: SCFResult, part: SCFResult, idx: Tensor) -> SCFResult:
    """``result`` with the structures ``idx`` replaced by those of ``part`` (of the same spin form)."""
    return SCFResult(result.densities.index_copy(1, idx, part.densities),
                     result.orbitals.index_copy(1, idx, part.orbitals),
                     result.energies.index_copy(1, idx, part.energies),
                     result.occupations.index_copy(1, idx, part.occupations),
                     max(result.iterations, part.iterations), result.converged.index_copy(0, idx, part.converged),
                     result.electronic.index_copy(0, idx, part.electronic))


def unrestricted_form(result: SCFResult) -> SCFResult:
    """A closed-shell (RHF) result as the equal-spin solution of the unrestricted equations."""
    if result.densities.shape[0] == 2:
        return result
    return SCFResult(torch.cat([0.5 * result.densities] * 2), torch.cat([result.orbitals] * 2),
                     torch.cat([result.energies] * 2), torch.cat([0.5 * result.occupations] * 2),
                     result.iterations, result.converged, result.electronic)


def empty_result(B: int, like: SCFResult) -> SCFResult:
    """A result of ``B`` structures of the shapes of ``like`` (filled by :func:`put_structures`)."""
    S, n = like.densities.shape[0], like.densities.shape[-1]
    z = like.densities.new_zeros([S, B, n, n])
    e = like.energies.new_zeros([S, B, n])
    return SCFResult(z, z.clone(), e, e.clone(), 0, like.converged.new_zeros([B]), like.electronic.new_zeros([B]))


def lowest(results: List[SCFResult]) -> SCFResult:
    """Per structure, the converged result of lowest electronic energy (any if none converged)."""
    best = results[0]
    for r in results[1:]:
        e_best = torch.where(best.converged, best.electronic, torch.full_like(best.electronic, float("inf")))
        e_new = torch.where(r.converged, r.electronic, torch.full_like(r.electronic, float("inf")))
        take = (e_new < e_best - 1e-9) | (~best.converged & r.converged)
        if not bool(take.any()):
            continue
        t2 = take[None, :, None, None]
        best = SCFResult(torch.where(t2, r.densities, best.densities), torch.where(t2, r.orbitals, best.orbitals),
                         torch.where(take[None, :, None], r.energies, best.energies),
                         torch.where(take[None, :, None], r.occupations, best.occupations),
                         max(best.iterations, r.iterations), torch.where(take, r.converged, best.converged),
                         torch.where(take, r.electronic, best.electronic))
    return best


def _dot(x: Tensor, y: Tensor) -> Tensor:
    """Per structure ``(B,)``, the inner product of rotations ``(S, B, n, n)`` over both spins."""
    return (x * y).sum((0, 2, 3))


def _per_structure(x: Tensor) -> Tensor:
    return x[None, :, None, None]


def rotation_mask(result: SCFResult, unrestricted: bool) -> Tensor:
    """The occupied-virtual orbital pairs ``(S, B, n, n)`` of a result whose rotations :func:`stabilize` checks:
    those of the structures with whole occupations (none of a fractionally occupied one), without the padding
    orbitals."""
    weight = 1.0 if unrestricted else 2.0
    occupations = result.occupations
    occupied = occupations > 0.5 * weight
    whole = (occupations - torch.where(occupied, torch.full_like(occupations, weight),
                                       torch.zeros_like(occupations))).abs() < 1e-6
    real = result.energies < 0.5e4                                       # PAD_ENERGY
    pairs = occupied.unsqueeze(-1) & (~occupied & real).unsqueeze(-2)
    return pairs & _per_structure(whole.all(-1).all(0))


def rotation_block(result: SCFResult, unrestricted: bool) -> Tuple[int, int]:
    """The block of a result's orbital-rotation matrices that holds every occupied-virtual pair: its rows, the first
    ``o`` orbitals, and its columns, the orbitals from ``v`` on, as ``(o, v)``: the most and the fewest occupied
    orbitals of any spin and structure where the occupied orbitals come first (aufbau order), else the whole
    matrix."""
    weight = 1.0 if unrestricted else 2.0
    occupied = result.occupations > 0.5 * weight
    counts = occupied.sum(-1)
    n = occupied.shape[-1]
    first = torch.arange(n, device=counts.device) < counts.unsqueeze(-1)
    if bool((first == occupied).all()):
        return int(counts.max()), int(counts.min())
    return n, 0


def hessian_product(layout: Layout, W1: Dict[str, Tensor], W2: PackedPairs, C: Tensor, F: Tensor, pairs: Tensor,
                    unrestricted: bool, bond_order: Optional[BondOrder], P_total: Tensor, K: Tensor,
                    first_virtual: int) -> Tensor:
    """The orbital Hessian of the energy times rotations ``K`` ``(S, B, o, v)``, a block of occupied rows (the first
    ``o`` orbitals) and virtual columns (from ``first_virtual`` on) whose pairs ``pairs`` mark, at orbitals ``C``
    with molecular-orbital Fock matrices ``F``: the second derivative of the energy of the orbitals
    ``C exp(K - K^T)``, ``2 w (K F - F K) - 2 w C^T dF[dP] C`` with the first-order density change
    ``dP = -w C (K + K^T) C^T`` and ``w`` the occupation weight (the bond-order term's response from the total
    density ``P_total``)."""
    weight = 1.0 if unrestricted else 2.0
    o = K.shape[-2]
    C_o, C_v = C[..., :o], C[..., first_virtual:]
    X = _bmm(_bmm(C_o, K), C_v.transpose(-1, -2))
    dP = -weight * (X + X.transpose(-1, -2))
    dF = two_electron_fock(layout, W1, W2, dP, unrestricted)
    if bond_order is not None:
        dF = dF + kernel(bond_order, P_total, dP.sum(0)).unsqueeze(0)
    product = 2.0 * weight * (_bmm(K, F[..., first_virtual:, first_virtual:]) - _bmm(F[..., :o, :o], K)
                              - _bmm(_bmm(C_o.transpose(-1, -2), dF), C_v))
    return torch.where(pairs, product, torch.zeros_like(product))


def _overlaps(V: Tensor, t: Tensor) -> Tensor:
    """Per structure, the inner products ``(B, m)`` of the stacked vectors ``V`` ``(m, S, B, o, v)`` with ``t``."""
    return torch.einsum("msbia,sbia->bm", V, t)


def _combined(Y: Tensor, V: Tensor) -> Tensor:
    """Per structure, the combinations ``sum_m Y[b, m] V[m]`` of the stacked vectors."""
    return torch.einsum("bm,msbia->sbia", Y, V)


def _orthogonalized(t: Tensor, V: Tensor) -> Tensor:
    """``t`` orthogonalized against the orthonormal stacked vectors ``V`` (twice) and normalized, per structure; zero
    where nothing of it is left."""
    size = _dot(t, t).sqrt()
    if V.shape[0] > 0:
        for _ in range(2):
            t = t - _combined(_overlaps(V, t), V)
    norm = _dot(t, t).sqrt()
    keep = norm > 1e-8 * size
    return torch.where(_per_structure(keep), t / _per_structure(torch.where(keep, norm, torch.ones_like(norm))),
                       torch.zeros_like(t))


def _grown(M: Tensor, V: Tensor, AV: Tensor, v: Tensor, av: Tensor) -> Tensor:
    """The projected Hessian ``(B, m + 1, m + 1)`` of the stacked subspace ``V`` with ``v`` (its product ``av``)
    added; a vector with nothing left for a structure gets a diagonal far above any orbital-Hessian eigenvalue, out
    of its subspace."""
    empty = _dot(v, v) < 0.5
    corner = torch.where(empty, torch.full_like(empty, 1e6, dtype=M.dtype), _dot(v, av))
    if V.shape[0] == 0:
        return corner[:, None, None]
    c = 0.5 * (_overlaps(V, av) + _overlaps(AV, v))
    return torch.cat([torch.cat([M, c.unsqueeze(-1)], -1), torch.cat([c, corner.unsqueeze(-1)], -1).unsqueeze(-2)],
                     -2)


def lowest_rotation(layout: Layout, W1: Dict[str, Tensor], W2: PackedPairs, C: Tensor, F: Tensor, pairs: Tensor,
                    unrestricted: bool, bond_order: Optional[BondOrder], P_total: Tensor, first_virtual: int,
                    iterations: int = STABILITY_ITERATIONS, subspace: int = STABILITY_SUBSPACE,
                    residual: float = STABILITY_RESIDUAL, threshold: float = STABILITY_THRESHOLD,
                    refined: float = STABILITY_REFINED) -> Tuple[Tensor, Tensor]:
    """The lowest eigenvalue ``(B,)`` (eV) of each structure's orbital Hessian (:func:`hessian_product`, on the block
    of ``pairs``) and its unit eigenvector ``(S, B, o, v)``, by Davidson iterations from a fixed pseudo-random
    rotation divided by the orbital-energy differences (dense, so it has a part in every symmetry block and is no
    eigenvector of degenerate orbitals); ``+inf`` where a structure has no rotations. At most ``iterations``
    iterations and ``subspace`` vectors (then a restart from the Ritz vector). Converged at a residual norm of
    ``residual`` (eV) where the eigenvalue is above ``-threshold``, and of ``refined`` where it is below (a solution
    followed along the eigenvector)."""
    weight = 1.0 if unrestricted else 2.0
    S, B, o, v = pairs.shape[0], pairs.shape[1], pairs.shape[2], pairs.shape[3]
    eps = torch.diagonal(F, dim1=-2, dim2=-1)
    diag = 2.0 * weight * (eps[..., first_virtual:].unsqueeze(-2) - eps[..., :o].unsqueeze(-1))
    hashed = torch.sin(torch.arange(S * o * v, dtype=C.dtype, device=C.device) * 12.9898 + 78.233) * 43758.5453
    start = (hashed - hashed.floor() - 0.5).reshape(S, 1, o, v) / (diag.abs() + 1.0)
    V = torch.zeros([subspace + 1, S, B, o, v], dtype=C.dtype, device=C.device)
    AV = torch.zeros_like(V)
    x = _orthogonalized(torch.where(pairs, start, torch.zeros_like(diag)), V[:0])
    ax = hessian_product(layout, W1, W2, C, F, pairs, unrestricted, bond_order, P_total, x, first_virtual)
    M = _grown(torch.zeros(B, 0, 0, dtype=C.dtype, device=C.device), V[:0], AV[:0], x, ax)
    V[0] = x
    AV[0] = ax
    m = 1
    theta = torch.full([B], float("inf"), dtype=C.dtype, device=C.device)
    for _ in range(iterations):
        values, Y = torch.linalg.eigh(M)
        empty = values[:, 0] > 1e5
        theta = torch.where(empty, torch.full_like(theta, float("inf")), values[:, 0])
        x = _combined(Y[:, :, 0], V[:m])
        ax = _combined(Y[:, :, 0], AV[:m])
        value = torch.where(empty, torch.zeros_like(theta), theta)
        r = ax - _per_structure(value) * x
        norm = _dot(r, r).sqrt()
        done = ((norm < residual) & (value >= -threshold)) | (norm < refined) | empty
        if bool(done.all()):
            break
        shifted = diag - _per_structure(value)
        shifted = torch.where(shifted >= 0, shifted.clamp(min=1e-2), shifted.clamp(max=-1e-2))
        t = torch.where(pairs & ~_per_structure(done), r / shifted, torch.zeros_like(r))
        if m >= subspace:
            # restart from the Ritz vector
            x = _orthogonalized(x, V[:0])
            ax = hessian_product(layout, W1, W2, C, F, pairs, unrestricted, bond_order, P_total, x, first_virtual)
            M = _grown(torch.zeros(B, 0, 0, dtype=C.dtype, device=C.device), V[:0], AV[:0], x, ax)
            V[0] = x
            AV[0] = ax
            m = 1
        t = _orthogonalized(t, V[:m])
        at = hessian_product(layout, W1, W2, C, F, pairs, unrestricted, bond_order, P_total, t, first_virtual)
        M = _grown(M, V[:m], AV[:m], t, at)
        V[m] = t
        AV[m] = at
        m += 1
    return theta, x


def _rotated(C: Tensor, K: Tensor) -> Tensor:
    return _bmm(C, torch.linalg.matrix_exp(K - K.transpose(-1, -2)))


def descend(layout: Layout, H: Tensor, W1: Dict[str, Tensor], W2: PackedPairs, C: Tensor, occupations: Tensor,
            pairs: Tensor, unrestricted: bool, bond_order: Optional[BondOrder], iterations: int) -> Tensor:
    """Orbitals ``C`` after up to ``iterations`` steps down the energy: rotations along the orbital gradient
    ``-2 w F_ia`` divided by the orbital-energy differences (at least 1 eV), each halved until the
    energy falls (or left out); every step lowers the energy of every structure or leaves it."""
    weight = 1.0 if unrestricted else 2.0
    for _ in range(iterations):
        F, energy = _fock_energy(layout, H, W1, W2, density(C, occupations), unrestricted, bond_order)
        F_mo = _bmm(_bmm(C.transpose(-1, -2), F), C)
        eps = torch.diagonal(F_mo, dim1=-2, dim2=-1)
        diag = (2.0 * weight * (eps.unsqueeze(-2) - eps.unsqueeze(-1))).clamp(min=1.0)
        direction = torch.where(pairs, 2.0 * weight * F_mo / diag, torch.zeros_like(F_mo))
        if float(direction.abs().max()) < 1e-6:
            break
        found = torch.zeros_like(energy, dtype=torch.bool)
        C_next = C
        for j in range(8):
            trial = _rotated(C, (0.5 ** j) * direction)
            e = _fock_energy(layout, H, W1, W2, density(trial, occupations), unrestricted, bond_order)[1]
            take = (e < energy) & ~found
            C_next = torch.where(_per_structure(take), trial, C_next)
            found = found | take
        if not bool(found.any()):
            break
        C = C_next
    return C


def _choose(take: Tensor, a: SCFResult, b: SCFResult) -> SCFResult:
    """Per structure, ``a`` where ``take`` ``(B,)``, else ``b``."""
    t4, t3 = take[None, :, None, None], take[None, :, None]
    return SCFResult(torch.where(t4, a.densities, b.densities), torch.where(t4, a.orbitals, b.orbitals),
                     torch.where(t3, a.energies, b.energies), torch.where(t3, a.occupations, b.occupations),
                     max(a.iterations, b.iterations), torch.where(take, a.converged, b.converged),
                     torch.where(take, a.electronic, b.electronic))


def stabilize(layout: Layout, H: Tensor, W1: Dict[str, Tensor], W2: PackedPairs, result: SCFResult,
              n_alpha: Tensor, n_beta: Tensor, unrestricted: bool, max_iter: int, tol_density: float,
              tol_energy: float, bond_order: Optional[BondOrder] = None, quasi_newton: bool = False,
              rotate: float = 0.05, rounds: int = STABILITY_ROUNDS, threshold: float = STABILITY_THRESHOLD,
              step: float = STABILITY_STEP, steps: int = STABILITY_STEPS,
              descent: int = STABILITY_DESCENT) -> SCFResult:
    """Follow the unstable directions of SCF solutions: where the lowest eigenvalue of a structure's orbital
    Hessian (:func:`lowest_rotation`) is below ``-threshold`` (eV), the solution is a saddle point of the energy.
    Its orbitals rotate along that eigenvector, each way to the lowest energy of a line search (``steps``
    multiples of ``step``) and down from there (:func:`descend`), and the SCF converges again from both, rotating
    them from its first iteration (occupations kept) and diagonalizing where the density changes by more than
    ``rotate`` (``pseudo_diagonalization`` of :func:`run_scf`). The next round starts from the lower of the two
    that left the saddle point (a solution may be reached through a higher saddle point); up to ``rounds`` rounds.
    Per structure the converged result of lowest energy (:func:`lowest`). A run that did not converge is checked
    at its last orbitals, as one stalled near a saddle point. Rotations mix occupied and virtual orbitals of the
    same spin, so a restricted solution stays restricted."""
    best = result
    current = result
    active = torch.ones_like(result.converged)
    for _ in range(rounds):
        pairs = rotation_mask(current, unrestricted) & _per_structure(active)
        if not bool(pairs.any()):
            break
        o, first_virtual = rotation_block(current, unrestricted)
        n = pairs.shape[-1]
        C, P, occupations = current.orbitals, current.densities, current.occupations
        F, energy = _fock_energy(layout, H, W1, W2, P, unrestricted, bond_order)
        F_mo = _bmm(_bmm(C.transpose(-1, -2), F), C)
        theta, x = lowest_rotation(layout, W1, W2, C, F_mo, pairs[..., :o, first_virtual:], unrestricted, bond_order,
                                   total_density(P), first_virtual, threshold=threshold)
        x = torch.nn.functional.pad(x, [first_virtual, 0, 0, n - o])
        unstable = theta < -threshold
        if not bool(unstable.any()):
            break
        runs: List[SCFResult] = []
        for sign in [1.0, -1.0]:
            # both ways: the eigenvector's sign is arbitrary, and the energy along it is not even
            lowest_energy = energy
            length = torch.zeros_like(energy)
            for k in range(1, steps + 1):
                t = sign * step * k
                trial = _fock_energy(layout, H, W1, W2, density(_rotated(C, t * x), occupations), unrestricted,
                                     bond_order)[1]
                lower = unstable & (trial < lowest_energy)
                lowest_energy = torch.where(lower, trial, lowest_energy)
                length = torch.where(lower, torch.full_like(length, t), length)
            if not bool((length != 0).any()):
                continue
            C_new = descend(layout, H, W1, W2, _rotated(C, _per_structure(length) * x), occupations,
                            pairs & _per_structure(length != 0), unrestricted, bond_order, descent)
            P_new = density(C_new, occupations)
            guess = P_new.sum(0) if unrestricted else P_new[0]
            spin: Optional[Tensor] = P_new if unrestricted else None
            run = scf_solve(layout, H, W1, W2, n_alpha, n_beta, unrestricted, guess, max_iter, tol_density,
                            tol_energy, 8, 0.0, 0, spin, rotate, 0, C_new, occupations, bond_order,
                            quasi_newton=quasi_newton)
            runs.append(_choose(length != 0, run, current))
        if len(runs) == 0:
            break
        best = lowest([best] + runs)
        # the next round from the lower of the runs that reached another solution; none: this structure is done
        start = current
        moved = torch.zeros_like(active)
        for run in runs:
            away = run.converged & ((run.electronic - start.electronic).abs() > 1e-6)
            take = away & (~moved | (run.electronic < current.electronic))
            current = _choose(take, run, current)
            moved = moved | away
        active = active & moved
    return best


def _fock(layout: Layout, H: Tensor, W1: Dict[str, Tensor], W2: PackedPairs, P: Tensor,
          unrestricted: bool) -> Tensor:
    if unrestricted:
        tot = P[0] + P[1]
        return torch.stack([H + two_electron(layout, W1, W2, tot, P[s], 1.0, False) for s in range(2)])
    p = P[0]
    return (H + two_electron(layout, W1, W2, p, p, 0.5, True)).unsqueeze(0)


def _electronic_energy(H: Tensor, F: Tensor, P: Tensor, unrestricted: bool) -> Tensor:
    if unrestricted:
        tot = P[0] + P[1]
        return 0.5 * ((tot * H).sum((-1, -2)) + (P * F).sum((0, -1, -2)))
    return 0.5 * (P[0] * (H + F[0])).sum((-1, -2))


def _fock_energy(layout: Layout, H: Tensor, W1: Dict[str, Tensor], W2: PackedPairs, P: Tensor, unrestricted: bool,
                 bond_order: Optional[BondOrder]) -> Tuple[Tensor, Tensor]:
    """The Fock matrices and electronic energies of densities ``P``, with the bond-order term where given (its
    derivative in both spins' Fock matrices, its energy added to that of the quadratic Hamiltonian)."""
    F = _fock(layout, H, W1, W2, P, unrestricted)
    energy = _electronic_energy(H, F, P, unrestricted)
    if bond_order is None:
        return F, energy
    if not torch.jit.is_scripting():
        if not P.is_cuda and not P.requires_grad:
            # the iterations on the CPU: the same formulas in NumPy (small arrays, no gradients)
            F_h, E_h = fock_host(bond_order, total_density(P))
            return (F if F_h is None else F + F_h.unsqueeze(0)), energy + E_h
    F_w, E_w = bond_order_fock(bond_order, total_density(P))
    return F + F_w.unsqueeze(0), energy + E_w


def two_electron_fock(layout: Layout, W1: Dict[str, Tensor], W2: PackedPairs, P: Tensor,
                      unrestricted: bool) -> Tensor:
    """The two-electron parts ``G(P)`` ``(S, B, n, n)`` of the Fock matrices of densities ``P`` (linear in ``P``)."""
    if unrestricted:
        tot = P[0] + P[1]
        return torch.stack([two_electron(layout, W1, W2, tot, P[s], 1.0, False) for s in range(2)])
    p = P[0]
    return two_electron(layout, W1, W2, p, p, 0.5, True).unsqueeze(0)


def fock_matrices(layout: Layout, H: Tensor, W1: Tensor, W2: Tensor, P: Tensor,
                  unrestricted: bool, kernels: bool = True) -> Tensor:
    """Fock matrices ``(S, B, n, n)`` of densities ``P`` ``(S, B, n, n)`` (differentiable); ``kernels`` as in
    :func:`run_scf`."""
    W1p, W2p = pack_one_center(W1), pack_pairs(layout, W2)
    if not torch.jit.is_scripting():
        if (kernels and not (W1.requires_grad or W2.requires_grad or P.requires_grad) and scf_host.fits(H)
                and scf_cpp.supports(layout, H)):
            # small arrays on the CPU without gradients: the kernel of the SCF iterations
            return scf_cpp.fock_matrices(layout, H, W1p, W2p, P, unrestricted)
    return _fock(layout, H, W1p, W2p, P, unrestricted)


def electronic_energy(H: Tensor, F: Tensor, P: Tensor, unrestricted: bool) -> Tensor:
    """``E_el = 1/2 sum P (H + F)`` per structure ``(B,)`` (differentiable)."""
    return _electronic_energy(H, F, P, unrestricted)


class CPHFLoop:
    """The coupled-perturbed SCF equations of converged orbitals as stages on one state (see :class:`SCFDensity`):
    :meth:`start` (the occupied-virtual masks, denominators and the first residual of the gradient ``gP``) and
    :meth:`step` (one preconditioned conjugate-gradient iteration, with the largest residual of the structures
    still iterating in ``res``). Without host synchronization or data-dependent shapes; with ``static`` the
    stages write into fixed buffers (the form of :class:`CPHFGraphs`)."""

    def __init__(self, layout: Layout, W1: Dict[str, Tensor], W2: PackedPairs, C: Tensor, eps: Tensor, occ: Tensor,
                 gP: Tensor, unrestricted: bool, static: bool = False, bond_order: Optional[BondOrder] = None):
        self.layout, self.W1, self.W2 = layout, W1, W2
        self.C, self.eps, self.occ, self.gP = C, eps, occ, gP
        self.unrestricted, self.static = unrestricted, static
        # the bond-order term's response at the converged density (pair blocks and factors, set by start)
        self.bond_order = bond_order
        n_bo = bond_order.coef.shape[0] if bond_order is not None else 0
        k_bo = bond_order.k if bond_order is not None else 1
        self.bo_P = C.new_zeros([n_bo, k_bo, k_bo])
        self.bo_a1, self.bo_a2 = C.new_zeros([n_bo]), C.new_zeros([n_bo])
        self.bo_host = None
        self.weight = 1.0 if unrestricted else 2.0
        self.ov = torch.zeros(C.shape, dtype=torch.bool, device=C.device)
        self.D = torch.ones_like(C)
        self.u, self.r, self.p = torch.zeros_like(C), torch.zeros_like(C), torch.zeros_like(C)
        self.rz = C.new_zeros([C.shape[1]])
        self.unstable = torch.zeros([C.shape[1]], dtype=torch.bool, device=C.device)
        self.res = C.new_zeros([])

    def _put(self, buffer: Tensor, value: Tensor) -> Tensor:
        if self.static:
            buffer.copy_(value)
            return buffer
        return value

    def _to_mo(self, X: Tensor) -> Tensor:
        return torch.matmul(self.C.transpose(-1, -2), torch.matmul(X, self.C))

    def from_mo(self, U: Tensor) -> Tensor:
        Uov = torch.where(self.ov, U, torch.zeros_like(U))
        return torch.matmul(self.C, torch.matmul(Uov + Uov.transpose(-1, -2), self.C.transpose(-1, -2)))

    def _G(self, Z: Tensor) -> Tensor:
        G = two_electron_fock(self.layout, self.W1, self.W2, Z, self.unrestricted)
        bo = self.bond_order
        if bo is None:
            return G
        if self.bo_host is not None:
            return G + kernel_host(bo, *self.bo_host, Z.sum(0)).unsqueeze(0)
        return G + kernel_at(bo, self.bo_P, self.bo_a1, self.bo_a2, Z.sum(0)).unsqueeze(0)

    def _A(self, u: Tensor) -> Tensor:
        # A u = (D / w) u + [G(z(u))]_ov with z(u) = from_mo(u)
        return torch.where(self.ov, self.D / self.weight * u + self._to_mo(self._G(self.from_mo(u))),
                           torch.zeros_like(u))

    def start(self) -> None:
        bo = self.bond_order
        if bo is not None:
            P = density(self.C, self.occ, self.C.shape[-1]).sum(0)
            if not P.is_cuda and not torch.is_grad_enabled():
                self.bo_host = linearized_host(bo, P)             # the iterations on the CPU, in NumPy
            else:
                Pab, a1, a2 = linearized(bo, P)
                self.bo_P = self._put(self.bo_P, Pab)
                self.bo_a1 = self._put(self.bo_a1, a1)
                self.bo_a2 = self._put(self.bo_a2, a2)
        gP = 0.5 * (self.gP + self.gP.transpose(-1, -2))
        occ_mask = self.occ > 0
        denom = self.eps.unsqueeze(-1) - self.eps.unsqueeze(-2)              # (S,B,n,n) e_i - e_a
        valid = self.layout.valid.unsqueeze(0)
        ov = occ_mask.unsqueeze(-1) & ~occ_mask.unsqueeze(-2) & valid.unsqueeze(-1) & valid.unsqueeze(-2)
        self.ov = self._put(self.ov, ov)
        self.D = self._put(self.D, torch.where(ov, -denom, torch.ones_like(denom)))   # e_a - e_i > 0
        D = self.D
        # solve (I - R G) z = R g by conjugate gradients on the symmetric form A u = -g_ov
        b = -torch.where(ov, self._to_mo(gP), torch.zeros_like(gP))
        u = torch.where(ov, b * self.weight / D, torch.zeros_like(b))
        r = b - self._A(u)
        zp = torch.where(ov, r * self.weight / D, torch.zeros_like(r))
        self.u = self._put(self.u, u)
        self.r = self._put(self.r, r)
        self.p = self._put(self.p, zp)
        self.rz = self._put(self.rz, (r * zp).sum((0, 2, 3)))
        self.unstable = self._put(self.unstable, torch.zeros_like(self.unstable))

    def step(self) -> None:
        p, rz = self.p, self.rz
        Ap = self._A(p)
        pAp = (p * Ap).sum((0, 2, 3))
        # A is positive definite at an SCF minimum; a non-positive curvature marks a saddle-point solution,
        # whose iteration stops
        unstable = self.unstable | ((pAp <= 0) & (rz > 0))
        step = ~unstable & (pAp > 0)
        alpha = torch.where(step, rz / torch.where(step, pAp, torch.ones_like(pAp)), torch.zeros_like(pAp))
        u = self.u + alpha[None, :, None, None] * p
        r = self.r - alpha[None, :, None, None] * Ap
        # the largest residual of the structures still iterating (0 when none is)
        res = torch.where((~unstable)[None, :, None, None], r.abs(), torch.zeros_like(r)).amax()
        zp = torch.where(self.ov, r * self.weight / self.D, torch.zeros_like(r))
        rz_new = (r * zp).sum((0, 2, 3))
        beta = torch.where(rz > 0, rz_new / torch.where(rz > 0, rz, torch.ones_like(rz)), torch.zeros_like(rz))
        self.u = self._put(self.u, u)
        self.r = self._put(self.r, r)
        self.p = self._put(self.p, zp + beta[None, :, None, None] * p)
        self.rz = self._put(self.rz, rz_new)
        self.unstable = self._put(self.unstable, unstable)
        self.res = self._put(self.res, res)


class CPHFGraphs:
    """CUDA graphs of the stages of :class:`CPHFLoop` for one batch composition; :meth:`load` copies a new
    backward's inputs into the buffers and :meth:`run` replays a stage."""

    STAGES = ("start", "step")

    def __init__(self, layout: Layout, W1: Dict[str, Tensor], W2: PackedPairs, C: Tensor, eps: Tensor,
                 occ: Tensor, gP: Tensor, unrestricted: bool, bond_order: Optional[BondOrder] = None):
        self.W1 = {key: v.clone() for key, v in W1.items()}
        self.W2 = [(ka, kb, maps, Wc.clone(), Wx.clone()) for ka, kb, maps, Wc, Wx in W2]
        self.layout = static_layout(layout) if layout.fixed else None
        if self.layout is not None:
            self.W2 = [(ka, kb, mg, Wc, Wx) for (ka, kb, _, Wc, Wx), mg in zip(self.W2,
                                                                            self.layout.pair_group_maps())]
        self.bond_order = cloned(bond_order) if bond_order is not None else None
        self.loop = CPHFLoop(self.layout if self.layout is not None else layout, self.W1, self.W2, C.clone(),
                             eps.clone(), occ.clone(), gP.clone(),
                             unrestricted, static=True, bond_order=self.bond_order)
        # graphs of the gradients of ResponseSolve.backward per pattern of the inputs that need them (False where
        # they would synchronize), and the pattern a backward pass asked for (captured by the next forward pass)
        self.gradients: Dict[tuple, object] = {}
        self.wanted: Optional[tuple] = None
        # the state a step starts from (see step_pair)
        self.kept_u, self.kept_unstable = self.loop.u.clone(), self.loop.unstable.clone()
        self.kept_res = self.loop.res.clone()
        stages = {"start": self.loop.start, "step": self._step}
        self.graphs: Dict[str, torch.cuda.CUDAGraph] = {}
        pool = torch.cuda.graph_pool_handle()
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for run in stages.values():
                run()
        torch.cuda.current_stream().wait_stream(side)
        for stage, run in stages.items():
            g = torch.cuda.CUDAGraph()
            with graph_capture(g, pool=pool):
                run()
            self.graphs[stage] = g

    def capture_gradient(self, layout: Layout, P: Tensor, W1: Tensor, W2: Tensor, unrestricted: bool) -> None:
        """The graphs of ``<lambda, M X>`` of :class:`ResponseSolve` and of its gradients in the inputs ``F``,
        ``P``, ``W1``, ``W2`` that :attr:`wanted` names (on the calling thread, from a forward pass)."""
        need, self.wanted = self.wanted, None
        lay = self.layout if self.layout is not None else layout

        def fn(F, P, W1, W2, X, lam):
            return ((lam * response_operator(lay, F, P, W1, W2, X, unrestricted)).sum(),)
        inputs = [x.detach().clone().requires_grad_(n) for x, n in zip((P, P, W1, W2), need)]
        inputs += [torch.zeros_like(P), torch.zeros_like(P)]

        def work():
            with torch.enable_grad():
                xs = [x.detach().clone().requires_grad_(x.requires_grad) for x in inputs]
                torch.autograd.grad(fn(*xs)[0], [x for x in xs if x.requires_grad], allow_unused=True)
        self.gradients[need] = False if synchronizes(work) else GraphedFunction(fn, inputs)

    def _step(self) -> None:
        loop = self.loop
        self.kept_u.copy_(loop.u)
        self.kept_unstable.copy_(loop.unstable)
        self.kept_res.copy_(loop.res)
        loop.step()

    def step_pair(self, tol: float) -> bool:
        """Two conjugate-gradient steps and one read of both residuals; whether the iterations stop (where the
        first step met ``tol``, the solution and flags of that step: where a step-by-step loop stops)."""
        self.run("step")
        self.run("step")
        first, second = torch.stack([self.kept_res, self.loop.res]).tolist()
        if first < tol:
            self.loop.u.copy_(self.kept_u)
            self.loop.unstable.copy_(self.kept_unstable)
            return True
        return second < tol

    def load(self, W1: Dict[str, Tensor], W2: PackedPairs, C: Tensor, eps: Tensor, occ: Tensor,
             gP: Tensor, layout: Optional[Layout] = None, bond_order: Optional[BondOrder] = None) -> CPHFLoop:
        if self.layout is not None and layout is not None:
            load_layout(self.layout, layout)
        if bond_order is not None and self.bond_order is not None:
            load_bond_order(self.bond_order, bond_order)
        for key, v in self.W1.items():
            if key in W1:
                v.copy_(W1[key])
            else:
                v.copy_(W1["coulomb"] - 0.5 * W1["exchange"])        # the cached closed-shell matrix
        for (_, _, _, Wc, Wx), (_, _, _, nc, nx) in zip(self.W2, W2):
            Wc.copy_(nc)
            Wx.copy_(nx)
        for buf, x in ((self.loop.C, C), (self.loop.eps, eps), (self.loop.occ, occ), (self.loop.gP, gP)):
            buf.copy_(x)
        return self.loop

    def run(self, stage: str) -> None:
        self.graphs[stage].replay()


def _cphf(layout: Layout, W1: Dict[str, Tensor], W2: PackedPairs, result: SCFResult, gP: Tensor,
          unrestricted: bool, tol: float, graphs: Optional[CPHFGraphs] = None,
          bond_order: Optional[BondOrder] = None) -> CPHFLoop:
    """The coupled-perturbed equations of the converged ``result`` for the density gradient ``gP``, solved by
    :class:`CPHFLoop` (replayed from ``graphs`` when given), with the response of the bond-order term where
    given. In float32 the residual tolerance is at least ``16 eps`` times the largest element of ``gP``."""
    C, eps, occ = result.orbitals, result.energies, result.occupations
    if gP.dtype == torch.float32 and gP.numel() > 0:
        # the round-off level of float32 residuals
        tol = max(tol, 16.0 * 1.1920928955078125e-07 * float(gP.abs().max()))
    if graphs is not None:
        loop = graphs.load(W1, W2, C, eps, occ, gP, layout, bond_order)
        run = graphs.run
    else:
        loop = CPHFLoop(layout, W1, W2, C, eps, occ, gP, unrestricted, False, bond_order)

        def run(stage: str) -> None:
            getattr(loop, stage)()
    run("start")
    if graphs is not None:
        # two replayed steps per read of the residuals (the same solution as one step per read)
        for _ in range(100):
            if graphs.step_pair(tol):
                break
    else:
        for _ in range(200):
            run("step")
            if float(loop.res) < tol:
                break
    unstable = loop.unstable
    if bool(unstable.any()):
        warnings.warn(f"the SCF solution of structure(s) {unstable.nonzero().flatten().tolist()} "
                      "is not a minimum; their density response is incomplete", RuntimeWarning, stacklevel=3)
    return loop


def _projectors(P: Tensor, valid: Tensor, unrestricted: bool) -> Tuple[Tensor, Tensor]:
    """The occupied ``D`` and virtual ``Q = 1 - D`` projectors (on the real basis functions) of converged
    densities ``P`` ``(S, B, n, n)``."""
    D = P if unrestricted else 0.5 * P
    return D, torch.diag_embed(valid.to(P.dtype)).unsqueeze(0) - D


def response_operator(layout: Layout, F: Tensor, P: Tensor, W1: Tensor, W2: Tensor, X: Tensor,
                      unrestricted: bool, bond_order: Optional[BondOrder] = None) -> Tensor:
    """The linearized SCF equations of converged densities as a symmetric operator on ``X`` ``(S, B, n, n)``.

    With the projectors ``D``, ``Q`` of :func:`_projectors` and ``Y = Q X D`` (the occupied-to-virtual part),
    ``M X = Q (F Y - Y F + G(w (Y + Y^T))) D + X - Y``, ``w`` the occupation of an orbital and ``G`` the
    two-electron part of the Fock matrix (with the response of the bond-order term where given, on the total
    density). The first-order density change of a Fock perturbation ``dF`` is ``w (Y + Y^T)`` with
    ``M Y = -Q dF D``. Every input enters differentiably, so solutions of ``M`` can be differentiated again
    (:class:`ResponseSolve`).
    """
    D, Q = _projectors(P, layout.valid, unrestricted)
    Y = torch.matmul(Q, torch.matmul(X, D))
    w = 1.0 if unrestricted else 2.0
    dP = w * (Y + Y.transpose(-1, -2))
    G = two_electron_fock(layout, pack_one_center(W1), pack_pairs(layout, W2), dP, unrestricted)
    if bond_order is not None:
        G = G + kernel(bond_order, total_density(P), dP.sum(0)).unsqueeze(0)
    inner = torch.matmul(F, Y) - torch.matmul(Y, F) + G
    return torch.matmul(Q, torch.matmul(inner, D)) + X - Y


def _alias(t: Tensor, create_graph: bool) -> Tensor:
    """A new node for ``t`` (its partial derivatives exclude the paths that reach ``t`` otherwise), connected to
    ``t``'s graph under ``create_graph``."""
    if create_graph and t.requires_grad:
        return t.view_as(t)
    return t.detach().requires_grad_(True)


def _with_values(bond_order: Optional[BondOrder], values) -> Optional[BondOrder]:
    return None if bond_order is None else with_values(bond_order, values[0], values[1], values[2])


def _bond_order_grads(bond_order: Optional[BondOrder], values, need, P: Tensor, z: Tensor, create_graph: bool):
    """The gradients of ``<z, F_W(P)>`` (the bond-order Fock matrices at fixed densities, summed over the spins of
    ``z``) with respect to the values of the bond-order term that ``need`` them (the source of their response)."""
    grads = [None, None, None]
    if bond_order is None or not any(need):
        return grads
    with torch.enable_grad():
        vs = [_alias(v, create_graph) if n else v.detach() for v, n in zip(values, need)]
        F_w = bond_order_fock(with_values(bond_order, vs[0], vs[1], vs[2]), total_density(P))[0]
        wrt = [v for v, n in zip(vs, need) if n]
        out = iter(torch.autograd.grad((F_w * z.sum(0)).sum(), wrt, create_graph=create_graph, allow_unused=True))
    return [next(out) if n else None for n in need]


class ResponseSolve(torch.autograd.Function):
    """``X = M^-1 b`` for the operator ``M`` of :func:`response_operator`, differentiable to any order.

    The forward pass solves the occupied-virtual part by the conjugate gradients of :class:`CPHFLoop`, replayed
    from ``graphs`` where given (the rest of ``M`` is the identity). ``M`` is symmetric, so the backward pass is
    another solve, ``lambda = M^-1 gX``, and the gradients of ``F``, ``P``, the integrals and the values of the
    bond-order term are those of ``-<lambda, M X>`` at fixed ``lambda`` and ``X``: made of differentiable
    operations, they give the second and higher derivatives of the SCF density (implicit differentiation of the SCF
    equations).
    """

    @staticmethod
    def forward(ctx, b, F, P, W1, W2, result: SCFResult, layout: Layout, unrestricted: bool, tol: float,
                bond_order: Optional[BondOrder] = None, coef=None, lower=None, width=None,
                graphs: Optional[CPHFGraphs] = None):
        D, Q = _projectors(P, layout.valid, unrestricted)
        inside = torch.matmul(Q, torch.matmul(b, D))
        w = 1.0 if unrestricted else 2.0
        # the CPHF loop solves A u = -[C^T sym(g) C]_ov with M = w A; [C^T sym(Q b D) C]_ia = (C^T b C)_ai / 2
        loop = _cphf(layout, pack_one_center(W1), pack_pairs(layout, W2), result, (-2.0 / w) * inside,
                     unrestricted, tol, graphs, bond_order)
        C = result.orbitals
        X = torch.matmul(C, torch.matmul(loop.u.transpose(-1, -2), C.transpose(-1, -2))) + (b - inside)
        ctx.save_for_backward(F, P, W1, W2, X, coef, lower, width)
        ctx.result, ctx.layout, ctx.unrestricted, ctx.tol = result, layout, unrestricted, tol
        ctx.bond_order, ctx.graphs = bond_order, graphs
        return X

    @staticmethod
    def backward(ctx, gX):
        F, P, W1, W2, X, coef, lower, width = ctx.saved_tensors
        bo = ctx.bond_order
        lam = ResponseSolve.apply(gX, F, P, W1, W2, ctx.result, ctx.layout, ctx.unrestricted, ctx.tol,
                                  _with_values(bo, (coef, lower, width)), coef, lower, width, ctx.graphs)
        need = list(ctx.needs_input_grad[1:5]) + (list(ctx.needs_input_grad[10:13]) if bo is not None
                                                  else [False, False, False])
        grads = [None] * 7
        graphs, key = ctx.graphs, tuple(need[:4])
        graphed = None
        if graphs is not None and bo is None and any(need) and not torch.is_grad_enabled():
            graphed = graphs.gradients.get(key)
            if graphed is None:
                graphs.wanted = key                 # captured by the composition's next forward pass
        if graphed:
            out = iter(graphed.gradients([F, P, W1, W2, X, lam.detach()], [torch.ones((), dtype=X.dtype,
                                                                                       device=X.device)]))
            for i, n in enumerate(need[:4]):
                if n:
                    grads[i] = -next(out)
        elif any(need):
            create = torch.is_grad_enabled()
            inputs = (F, P, W1, W2, coef, lower, width)
            with torch.enable_grad():
                xs = [_alias(t, create) if n else (t.detach() if t is not None else None)
                      for t, n in zip(inputs, need)]
                MX = response_operator(ctx.layout, xs[0], xs[1], xs[2], xs[3], X if create else X.detach(),
                                       ctx.unrestricted, _with_values(bo, xs[4:]))
                wrt = [x for x, n in zip(xs, need) if n]
                out = torch.autograd.grad(((lam if create else lam.detach()) * MX).sum(), wrt,
                                          create_graph=create, allow_unused=True)
            it = iter(out)
            for i, n in enumerate(need):
                if n:
                    g = next(it)
                    grads[i] = None if g is None else -g
        return (lam, grads[0], grads[1], grads[2], grads[3], None, None, None, None, None, grads[4], grads[5],
                grads[6], None)


class SCFDensity(torch.autograd.Function):
    """Converged densities as a function of ``H``, ``W1`` and ``W2`` (and of the values of a bond-order term).

    The forward pass returns the densities of a converged :class:`SCFResult`
    (computed outside, passed through ``ctx``); the backward pass solves the
    coupled-perturbed SCF equations in the occupied-virtual space by
    preconditioned conjugate gradients and returns the gradients with respect
    to the core Hamiltonian, the two-electron integrals and the values
    ``coef``, ``lower``, ``width`` of ``bond_order`` (:mod:`~.bond_order`, whose
    Fock matrices and response enter the equations). Under
    ``create_graph`` the backward pass is formed of differentiable operations
    (:class:`ResponseSolve` on the Fock matrix of the returned densities), so
    the densities are differentiable to any order: Hessians of the energy, and
    parameter gradients of Hessians, are exact.
    """

    @staticmethod
    def forward(ctx, H, W1, W2, result: SCFResult, layout: Layout, unrestricted: bool,
                tol: float, graph_cache: Optional[SCFGraphCache] = None, graph_key: tuple = (),
                bond_order: Optional[BondOrder] = None, coef=None, lower=None, width=None):
        P = result.densities.clone()
        ctx.save_for_backward(H, W1, W2, P, coef, lower, width)
        ctx.result, ctx.layout, ctx.unrestricted, ctx.tol = result, layout, unrestricted, tol
        ctx.bond_order = bond_order
        ctx.graphs = None
        C = result.orbitals
        if graph_cache is not None and C.is_cuda:
            # the conjugate-gradient iterations replayed from CUDA graphs of a recurring composition, captured
            # here on the calling thread (a capture in the backward pass could meet autograd's other threads)
            W1p, W2p = pack_one_center(W1.detach()), pack_pairs(layout, W2.detach())
            key = ("cphf", graph_key, tuple(C.shape), C.dtype, unrestricted,
                   tuple(tuple(Wc.shape) for _, _, _, Wc, _ in W2p),
                   None if bond_order is None else (tuple(bond_order.gather.shape), bond_order.masked))
            ctx.graphs = graph_cache.get(key, lambda: CPHFGraphs(layout, W1p, W2p, C, result.energies,
                                                                 result.occupations, torch.zeros_like(C),
                                                                 unrestricted, bond_order))
            graphs = ctx.graphs
            if graphs is not None and graphs.wanted is not None and graph_cache.room():
                # the gradients a backward pass of the response solves asked for, from graphs from now on
                graph_cache.charged(lambda: graphs.capture_gradient(layout, P, W1, W2, unrestricted), graphs)
        return P

    @staticmethod
    def backward(ctx, gP):
        if torch.is_grad_enabled():
            return SCFDensity._differentiable_backward(ctx, gP)
        H, W1, W2, _, coef, lower, width = ctx.saved_tensors
        res, layout, uhf = ctx.result, ctx.layout, ctx.unrestricted
        bo = ctx.bond_order
        values = (coef, lower, width)
        with torch.no_grad():
            W1d, W2d = W1.detach(), W2.detach()
            bo_d = _with_values(bo, [v.detach() for v in values] if bo is not None else values)
            loop = _cphf(layout, pack_one_center(W1d), pack_pairs(layout, W2d), res, gP.detach(), uhf, ctx.tol,
                         ctx.graphs, bo_d)
            z = loop.from_mo(loop.u)          # dL/dF (AO), one per spin
        # dL/dH = sum over spins of z; dL/dW from <z, G_W(P)>
        gH = z.sum(0)
        with torch.enable_grad():
            W1g = W1d.clone().requires_grad_(True)
            W2g = W2d.clone().requires_grad_(True)
            Gs = two_electron_fock(layout, pack_one_center(W1g), pack_pairs(layout, W2g), res.densities, uhf)
            gW1, gW2 = torch.autograd.grad((Gs * z).sum(), (W1g, W2g), allow_unused=True)
        g = _bond_order_grads(bo, values, ctx.needs_input_grad[10:13], res.densities, z, False)
        return gH, gW1, gW2, None, None, None, None, None, None, None, g[0], g[1], g[2]

    @staticmethod
    def _differentiable_backward(ctx, gP):
        """The backward pass under ``create_graph``: ``dL/dF = -sym(Z)`` with ``M Z = 2 w Q sym(gP) D``
        (:func:`response_operator` at the returned densities), in differentiable operations."""
        H, W1, W2, P, coef, lower, width = ctx.saved_tensors
        layout, uhf = ctx.layout, ctx.unrestricted
        values = (coef, lower, width)
        bo = _with_values(ctx.bond_order, values)
        F = H + two_electron_fock(layout, pack_one_center(W1), pack_pairs(layout, W2), P, uhf)
        if bo is not None:
            F = F + bond_order_fock(bo, total_density(P))[0].unsqueeze(0)
        D, Q = _projectors(P, layout.valid, uhf)
        w = 1.0 if uhf else 2.0
        rhs = (2.0 * w) * torch.matmul(Q, torch.matmul(0.5 * (gP + gP.transpose(-1, -2)), D))
        Z = ResponseSolve.apply(rhs, F, P, W1, W2, ctx.result, layout, uhf, ctx.tol, bo, coef, lower, width,
                                ctx.graphs)
        z = -0.5 * (Z + Z.transpose(-1, -2))
        need = ctx.needs_input_grad[:3]
        gH = z.sum(0) if need[0] else None
        gW = [None, None]
        if need[1] or need[2]:
            Ws = [_alias(W, True) if n else W.detach() for W, n in zip((W1, W2), need[1:])]
            Gs = two_electron_fock(layout, pack_one_center(Ws[0]), pack_pairs(layout, Ws[1]), P, uhf)
            wrt = [W for W, n in zip(Ws, need[1:]) if n]
            out = iter(torch.autograd.grad((Gs * z).sum(), wrt, create_graph=True, allow_unused=True))
            gW = [next(out) if n else None for n in need[1:]]
        g = _bond_order_grads(ctx.bond_order, values, ctx.needs_input_grad[10:13], P, z, True)
        return gH, gW[0], gW[1], None, None, None, None, None, None, None, g[0], g[1], g[2]
