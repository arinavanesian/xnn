"""Periodic cells of the NDDO methods at the Gamma point: the sums over the images of every pair of atoms.

A cell repeats its atoms at the translations ``T``, the integer combinations of its lattice vectors along the
periodic axes (one, two or three of them). At the Gamma point one density matrix over the orbitals of the cell
serves every image, and the energy per cell keeps its molecular form, half the trace of the density with the sum
of the core Hamiltonian and the Fock matrix, plus the core-core energy. Every two-center term becomes a sum over
images:

* A pair of different atoms ``A`` and ``B`` keeps its one slot. Its two-center integrals are sums of the
  integrals between ``A`` and the images ``B + T``, one sum for the Coulomb term and one for the exchange term
  (the split form of :func:`~.scf.is_split`). Its resonance block, the attraction of each atom's electrons by
  the other atom's cores and its core-core energy are sums over ``T`` as well. The translations of the pair
  ``(A, B)`` count every interaction of an ``A`` with a ``B`` once.
* An atom and its own images ``A + T`` (``T`` not zero) add to the atom's one-center terms: the sum of their
  two-center integrals to its one-center Coulomb integrals, the attraction of its electrons by the image cores
  and their resonance blocks to its block of the core Hamiltonian, and half the sum of their core-core energies
  to the energy.

Each image pair takes the steps of a pair of a molecule at its own distance ``R`` (the integrals, their blend
into point charges, their balance, the factors of the resonance term and the core-core function of the method)
before the sums. In a cell with three periodic axes a method may have another form of the Coulomb terms (the
two-electron integrals, the attraction of the electrons by the cores and the core-core energy; one of
:data:`CELL_FORMS`). ``"blend_beyond"`` (PM3, PM6) gives the molecular terms the weight
``exp(-0.025 (R - 3)^2)`` beyond 3 Angstrom and their point-charge values (``e^2 / R`` on the integrals
``(mu mu|nu nu)``, the attraction of the diagonal distributions and the core charges) the rest.
``"blend_within"`` (PM6-ORG) gives the molecular terms the weight ``1 - exp(-0.22 (R - 7)^2)`` below 7 Angstrom
and takes the point-charge values alone from there. The resonance term is the molecular one in every form.

The terms take these images. The resonance term: every image of a pair and an atom's own images, as far as the
overlaps reach. The exchange term: the nearest image of a pair alone, with the integrals of its Coulomb term, and
none between an atom and its own images. The Coulomb terms: every image, in one of the two sums of
:class:`Lattice`.

* The real-space sum follows the MOPAC program. With the range ``c`` of the sums (30 Angstrom) and ``s``, the
  shorter of 17 Angstrom and ``2 c / 3``, an image pair up to the distance ``s`` has the terms above. Beyond
  ``s`` it has point-charge values alone, at the reduced distance ``R - (R - s)^2 / (2 (c - s))``, which
  reaches ``(c + s) / 2`` with zero slope at ``c`` and stays there. The nearest image of a pair takes these
  values as they are, at any distance. Every other image and an atom's own images take them less the
  point-charge value at ``(c + s) / 2``, so their terms end at ``c`` with zero slope; these constants cancel in
  a neutral cell. The energy has a step where an image pair crosses ``s`` unless
  the terms of the method are point-charge values there (they are not for PM3 and PM6 with one or two periodic
  axes).
* With the Ewald sum (cells with three periodic axes) the point-charge values ``e^2 / R`` of the Coulomb terms
  are summed over every translation (:func:`~.dftb.ewald_matrix`), and the image pairs within ``c`` add what the
  terms above differ from these values by: nothing from the distance where they are point-charge values. There
  is no reduced distance and no constant.
* In both sums an atom and its own image take their integrals as any other pair does, so the energy does not
  depend on the orientation of the cell (MOPAC counts some of them twice, in its Cartesian frame).

The translations are chosen at the detached geometry and the shifts are formed from the cell, so the derivatives
with respect to the positions and to a strain of the cell follow by autograd.

An image pair without an exchange term enters through sums over the image pairs of its slot alone, and one
without a resonance term needs no overlaps. Where a batch has many of them the graph of their operations is not
kept: the derivative pass forms their terms again, chunk by chunk, and so does every further derivative (the
gradients of a training step on forces). With the Ewald sum every image pair within ``c`` has the terms of the
method, so the same holds for the sums over the translations and for the core-core function of the image pairs,
unless that function has trained parameters of its own.
"""
import math
from typing import Callable, Dict, List, NamedTuple, Optional, Sequence, Tuple

import torch
from torch import Tensor

from .core import (
    _pair,
    feather,
    feather_coulomb,
    padded_blocks,
    periodic_structures,
    pm7_balance,
    pm7_balance_coulomb,
    resonance_overlap,
    table_key,
)
from .dftb import EWALD_SPLIT, ewald_matrix
from .graphed import _alias
from .integrals import take0, take1
from .scf import Layout
from .twocenter import pair_kernel

#: Range (Angstrom) of the image sums by default.
LATTICE_CUTOFF = 30.0
#: The forms of the Coulomb terms of an image pair in a cell with three periodic axes (see the module docstring).
CELL_FORMS = ("molecular", "blend_beyond", "blend_within")
# "blend_beyond": the molecular terms weigh exp(-_BEYOND_WIDTH (R - _BEYOND_FROM)^2) beyond _BEYOND_FROM (Angstrom)
_BEYOND_FROM, _BEYOND_WIDTH = 3.0, 0.025
# "blend_within": they weigh 1 - exp(-_WITHIN_WIDTH (R - _WITHIN_TO)^2) below _WITHIN_TO and nothing from there
_WITHIN_TO, _WITHIN_WIDTH = 7.0, 0.22
# the real-space sums: beyond this distance (Angstrom), or this share of their range where that is shorter, the
# Coulomb terms of an image pair are point-charge values at a reduced distance
_POINT_FROM = 17.0
_POINT_SHARE = 2.0 / 3.0
# from this distance the blended integrals of core.feather are point-charge values exactly, and from the next the
# pair kernel has no overlap
_FEATHER_POINT = 7.0
_OVERLAP_RANGE = 15.0
_COULOMB = 14.399645478456                                               # COULOMB
# distances formed at once when the images are listed
_IMAGE_CHUNK = 2_000_000
_BOHR = 0.529177210903                                                   # BOHR
# the Ewald sums: their truncation error and the splitting parameter in units of the inverse cube root of the volume
_EWALD_ACCURACY = 1e-16
_EWALD_SPLIT = EWALD_SPLIT
# two-electron integrals of the image pairs without an exchange term whose operations a batch keeps for the
# derivatives (the graph of the pair kernel takes several times these values); above it the derivative pass forms
# their terms again
_KEPT_INTEGRALS = 10_000_000
# image pairs through the pair kernel at once: as many as hold this many two-electron integrals (20 000 pairs of
# two atoms with s and p orbitals), at least the chunk of two atoms with d orbitals and at most _CHUNK_MOST
_CHUNK_VALUES = 20000 * 16 * 16
_CHUNK_LEAST, _CHUNK_MOST = 1250, 262144
# image pairs whose core-core function the derivative pass forms again at once
_CORE_CHUNK = 200_000


class Lattice(NamedTuple):
    """The cells of a batch and the sums over their images: the range, whether the point-charge values of the
    Coulomb terms are Ewald sums over every translation, and the form of the Coulomb terms in the cells with three
    periodic axes."""

    cell: Tensor               # (B, 3, 3) lattice vectors as rows, Angstrom; zero for a molecule
    pbc: Tensor                # (B, 3) the periodic axes; none for a molecule
    cutoff: float              # range of the image sums, Angstrom
    ewald: bool = False        # Ewald sums of the point-charge values
    form: str = "molecular"    # one of CELL_FORMS


class Images(NamedTuple):
    """The image pairs of a batch: an atom A and an atom B moved by a translation of its cell."""

    atom_a: Tensor             # (R,)
    atom_b: Tensor             # (R,); atom A itself for an atom and its own image
    slot: Tensor               # (R,) where the terms add: the pair of the layout, or the atom for its own images
    shift: Tensor              # (R, 3) integer translation of atom B
    nearest: Tensor            # (R,) bool: the nearest image of a pair of different atoms
    own: Tensor                # (R,) bool: an atom and its own image


class Assembly(NamedTuple):
    """The image-summed integrals of a batch, in the split form of :func:`~.scf.is_split`."""

    H: Tensor                  # (B, n, n) core Hamiltonian
    W1: Tensor                 # (2, N, k, k, k, k) one-center integrals with the sums over each atom's own images
    W2: Tensor                 # (2, P, k, k, k, k) in a padded layout, else (2, L): two-center integrals of the pairs
    core_pair: Optional[Tensor]            # (P,) core-core energies of the pairs, eV
    core_atom: Optional[Tensor]            # (N,) core-core energies of the atoms with their own images, eV


def lattice_of(data, dtype: torch.dtype, cutoff: float, ewald: bool = False,
               form: str = "molecular") -> Optional[Lattice]:
    """The cells of a batch in ``dtype`` with the range ``cutoff`` of their image sums (``ewald``: with Ewald sums
    of the point-charge values; ``form``: the one of :data:`CELL_FORMS` that the cells with three periodic axes
    take), or ``None`` for a batch of molecules. The molecules of a batch with cells have no periodic axis."""
    if form not in CELL_FORMS:
        raise ValueError(f"the form of a cell is one of {CELL_FORMS}, not {form!r}")
    periodic = periodic_structures(data)
    if periodic is None or not bool(periodic.any()):
        return None
    pbc = data.pbc.reshape(-1, 3).to(periodic.device) & periodic[:, None]
    return Lattice(data.cell.to(dtype), pbc, float(cutoff), bool(ewald), form)


def image_translations(cell: Tensor, pbc: Tensor, reach: float) -> Tensor:
    """Integer translations ``(N_T, 3)`` that include every lattice vector up to the length ``reach`` (Angstrom)
    of a cell (lattice vectors as rows), along its periodic axes ``pbc`` only."""
    axes = [i for i in range(3) if bool(pbc[i])]
    ranges = [torch.zeros(1, dtype=torch.long, device=cell.device) for _ in range(3)]
    if axes:
        # the vectors dual to the periodic lattice vectors: a translation's integers are its products with them
        dual = torch.linalg.pinv(cell.detach()[axes])
        for j, axis in enumerate(axes):
            n = int(math.floor(reach * float(dual[:, j].norm()) + 1e-9))
            ranges[axis] = torch.arange(-n, n + 1, device=cell.device)
    return torch.cartesian_prod(*ranges).reshape(-1, 3)


def _shifts(n: Tensor, cell: Tensor, struct: Tensor) -> Tensor:
    """The lattice vectors ``n @ cell`` of integer translations ``n`` ``(R, 3)`` in the cells of ``struct``."""
    return (n.to(cell.dtype)[:, :, None] * cell.index_select(0, struct)).sum(1)


def nearest_images(vec: Tensor, struct: Tensor, lattice: Lattice) -> Tensor:
    """The integer translations ``(P, 3)`` that take the separations ``vec`` ``(P, 3)`` of pairs in the
    structures ``struct`` to their shortest images; zero along the aperiodic axes."""
    vec = vec.detach()
    device, dtype = vec.device, vec.dtype
    pbc = lattice.pbc.to(device)
    out = torch.zeros(vec.shape, dtype=torch.long, device=device)
    if vec.shape[0] == 0:
        return out
    for s in pbc.any(-1).nonzero().squeeze(-1).tolist():
        rows = (struct == s).nonzero().squeeze(-1)
        if rows.shape[0] == 0:
            continue
        cell = lattice.cell[s].detach().to(dtype) * pbc[s].to(dtype)[:, None]
        v = vec.index_select(0, rows)
        # rounding the fractional separation gives the shortest image in an orthogonal cell; in any cell the
        # shortest one is within twice the length of the rounded one from it
        first = -torch.round(v @ torch.linalg.pinv(cell))
        rounded = v + first @ cell
        steps = image_translations(cell, pbc[s], 2.0 * float(rounded.norm(dim=-1).max())).to(dtype)
        tvec = steps @ cell
        chunk = max(1, _IMAGE_CHUNK // int(steps.shape[0]))
        best = []
        for t in range(0, int(rows.shape[0]), chunk):
            best.append((rounded[t:t + chunk, None, :] + tvec[None]).norm(dim=-1).argmin(1))
        out[rows] = (first + steps[torch.cat(best)]).round().long()
    return out


def nearest_separations(positions: Tensor, lattice: Lattice, pair_a: Tensor, pair_b: Tensor,
                        atom_struct: Tensor) -> Tensor:
    """The separations ``(P, 3)`` of the pairs at their nearest images (chosen at the detached geometry;
    differentiable in the positions and the cell)."""
    struct = atom_struct.index_select(0, pair_a)
    vec = positions.index_select(0, pair_b) - positions.index_select(0, pair_a)
    return vec + _shifts(nearest_images(vec, struct, lattice), lattice.cell.to(vec.dtype), struct)


def image_pairs(positions: Tensor, lattice: Lattice, pair_a: Tensor, pair_b: Tensor, atom_struct: Tensor) -> Images:
    """The image pairs of a batch at the detached geometry: the nearest image of every pair (at any distance),
    its other images within the cutoff, and every atom with its own images within the cutoff, one of each two
    opposite translations (the other is the same pair seen from the image)."""
    pos = positions.detach()
    device, dtype = pos.device, pos.dtype
    cell, pbc, cutoff = lattice.cell.detach().to(dtype), lattice.pbc.to(device), lattice.cutoff
    n_pairs = int(pair_a.shape[0])
    struct = atom_struct.index_select(0, pair_a)
    vec = pos.index_select(0, pair_b) - pos.index_select(0, pair_a)
    first = nearest_images(vec, struct, lattice)
    near = vec + _shifts(first, cell, struct)

    def flags(n: int, value: bool) -> Tensor:
        return torch.full((n,), value, dtype=torch.bool, device=device)

    atoms_a, atoms_b = [pair_a], [pair_b]
    slots, shifts = [torch.arange(n_pairs, device=device)], [first]
    nearest, own = [flags(n_pairs, True)], [flags(n_pairs, False)]
    for s in pbc.any(-1).nonzero().squeeze(-1).tolist():
        pairs = (struct == s).nonzero().squeeze(-1)
        atoms = (atom_struct == s).nonzero().squeeze(-1)
        d0 = near.index_select(0, pairs)
        extent = float(d0.norm(dim=-1).max()) if pairs.shape[0] > 0 else 0.0
        trans = image_translations(cell[s], pbc[s], cutoff + extent)
        trans = trans[(trans != 0).any(-1)]                              # the nearest images are listed
        if trans.shape[0] == 0:
            continue
        tvec = trans.to(dtype) @ cell[s]
        if pairs.shape[0] > 0:
            step = max(1, _IMAGE_CHUNK // int(pairs.shape[0]))
            for t in range(0, int(trans.shape[0]), step):
                dist = (d0[:, None, :] + tvec[None, t:t + step]).norm(dim=-1)
                hit = (dist < cutoff).nonzero()
                if hit.shape[0] == 0:
                    continue
                p = pairs[hit[:, 0]]
                atoms_a.append(pair_a[p])
                atoms_b.append(pair_b[p])
                slots.append(p)
                shifts.append(first[p] + trans[t + hit[:, 1]])
                nearest.append(flags(int(p.shape[0]), False))
                own.append(flags(int(p.shape[0]), False))
        # the first nonzero integer positive: one of each two opposite translations
        width = 2 * int(trans.abs().max()) + 1
        half = ((trans[:, 0] * width + trans[:, 1]) * width + trans[:, 2] > 0) & (tvec.norm(dim=-1) < cutoff)
        half = trans[half]
        if half.shape[0] > 0 and atoms.shape[0] > 0:
            a = atoms.repeat_interleave(half.shape[0])
            atoms_a.append(a)
            atoms_b.append(a)
            slots.append(a)
            shifts.append(half.repeat(int(atoms.shape[0]), 1))
            nearest.append(flags(int(a.shape[0]), False))
            own.append(flags(int(a.shape[0]), True))
    return Images(torch.cat(atoms_a), torch.cat(atoms_b), torch.cat(slots), torch.cat(shifts), torch.cat(nearest),
                  torch.cat(own))


def _pair_chunk(ka: int, kb: int) -> int:
    """The image pairs of atoms with ``ka`` and ``kb`` orbitals that pass the pair kernel at once: pairs of
    small atoms in large chunks, so their many operations stay few."""
    return max(_CHUNK_LEAST, min(_CHUNK_MOST, _CHUNK_VALUES // (ka * kb) ** 2))


def _own_integrals(W: Tensor) -> Tensor:
    """The two-electron integrals ``(R, k, k, k, k)`` of atoms with their own images and with the opposite
    images: the same integrals with the two atoms' roles exchanged, summed."""
    return W + W.permute(0, 3, 4, 1, 2)


def _share(r: Tensor, form: str, three: Optional[Tensor]) -> Optional[Tensor]:
    """The weight of the molecular terms in the Coulomb terms of image pairs at the distances ``r`` (their
    point-charge values take the rest): that of the ``form`` of :data:`CELL_FORMS` for the image pairs marked in
    ``three``, those of the cells with three periodic axes, and 1 for the others. ``None``: the molecular terms
    alone for every image pair."""
    if form == "molecular" or three is None or not bool(three.any()):
        return None
    if form == "blend_beyond":
        x = (r - _BEYOND_FROM).clamp(min=0.0)
        share = torch.exp(-_BEYOND_WIDTH * x * x)
    else:
        x = (r - _WITHIN_TO).clamp(max=0.0)
        share = 1.0 - torch.exp(-_WITHIN_WIDTH * x * x)
    return torch.where(three, share, torch.ones_like(share))


def _blocks(qt: Dict[str, Tensor], tables: Dict[str, Dict[str, Tensor]], c: Dict[str, Tensor], ea: Tensor,
            z: Tensor, n_orb: Tensor, k: int, mask: Tensor, tore: Tensor, a: Tensor, b: Tensor, vec: Tensor,
            ka: int, kb: int, masked: bool, use_feather: bool, balance: bool, occ_d: Tensor,
            overlaps: bool = True, form: str = "molecular",
            three: Optional[Tensor] = None) -> Tuple[Tensor, Dict[str, Tensor]]:
    """The integrals of image pairs of the atoms ``a`` and ``b`` at the separations ``vec``, through the steps
    of :func:`~.core.build_integrals`: the two-electron ones ``(R, ka, ka, kb, kb)`` and the others padded to
    ``k`` orbitals; ``masked``: atoms with fewer than ``ka`` or ``kb`` orbitals are among them; ``overlaps``:
    with the overlaps of the pairs (zero without, for image pairs that have no resonance term); ``form`` and
    ``three``: the form of the two-electron integrals and of the core attractions in the cells with three
    periodic axes and the image pairs of these cells (:func:`_share`; ``gamma`` stays the molecular one)."""
    if overlaps:
        made = _pair(qt, tables, c, ea[a], ea[b], vec, ka, kb, k == 9, False)
    else:
        general = k == 9 and max(ka, kb) == 9
        made = pair_kernel(qt, tables[table_key(ka, kb, general)], c, ea[a], ea[b], vec, ka, kb, general, False,
                           vec.new_zeros(vec.shape[0], ka, kb))
    ma, mb = take0(mask, a), take0(mask, b)
    W = made["W"]
    if masked:
        mAA, mBB = ma[:, :, None] * ma[:, None, :], mb[:, :, None] * mb[:, None, :]
        W = W * (mAA[:, :ka, :ka, None, None] * mBB[:, None, None, :kb, :kb])
    if use_feather:
        W = feather_coulomb(W, made["r"], ma[:, :ka], mb[:, :kb])
    if balance and k == 9 and max(ka, kb) == 9:
        W = pm7_balance_coulomb(torch.nn.functional.pad(W, [0, k - kb, 0, k - kb, 0, k - ka, 0, k - ka]),
                                z[a], z[b], n_orb[a], n_orb[b], occ_d)[:, :ka, :ka, :kb, :kb]
    rest = padded_blocks({key: value for key, value in made.items() if key != "W"}, ka, kb, k)
    if masked:
        rest["S"] = rest["S"] * (ma[:, :, None] * mb[:, None, :])
        rest["VA"] = rest["VA"] * mAA
        rest["VB"] = rest["VB"] * mBB
    if use_feather:
        feather(rest, ma, mb, take0(tore, a), take0(tore, b))
    if balance:
        pm7_balance(rest, z[a], z[b], n_orb[a], n_orb[b], occ_d)
    share = _share(made["r"], form, three)
    if share is not None:
        # the molecular terms at their weight, the point-charge values at the rest
        point = (1.0 - share) * (_COULOMB / made["r"])
        eye_a, eye_b = torch.diag_embed(ma), torch.diag_embed(mb)
        W = (share[:, None, None, None, None] * W
             + point[:, None, None, None, None] * eye_a[:, :ka, :ka, None, None] * eye_b[:, None, None, :kb, :kb])
        rest["VA"] = share[:, None, None] * rest["VA"] - (point * take0(tore, b))[:, None, None] * eye_a
        rest["VB"] = share[:, None, None] * rest["VB"] - (point * take0(tore, a))[:, None, None] * eye_b
    return W, rest


def _resonance_blocks(S: Tensor, beta_a: Tensor, beta_b: Tensor, vec: Tensor, kappa: Optional[Tensor],
                      k: int) -> Tensor:
    """The resonance blocks ``(R, k, k)`` of image pairs from their overlaps, as :func:`~.core.build_integrals`
    forms those of a molecule's pairs."""
    blocks = S * 0.5 * (beta_a[:, :, None] + beta_b[:, None, :])
    if kappa is not None and k >= 4:
        e = vec / vec.norm(p=2, dim=-1, keepdim=True)
        d_pp = resonance_overlap(S[:, 1:4, 1:4], beta_a[:, 1], beta_b[:, 1], e, kappa)
        blocks = blocks + torch.nn.functional.pad(d_pp, [1, k - 4, 1, k - 4])
    return blocks


def _add_rows(total: Tensor, index: Tensor, values: Tensor, keep: Tensor) -> None:
    """Add the rows of ``values`` marked in ``keep`` to the rows ``index`` of ``total`` (in place)."""
    if bool(keep.all()):
        total.index_add_(0, index, values)
        return
    rows = keep.nonzero().squeeze(-1)
    if rows.shape[0] > 0:
        total.index_add_(0, index[rows], values[rows])


def _pullback(run: Callable[..., Tuple[Tensor, ...]],
              need: Sequence[bool]) -> Callable[..., Tuple[Optional[Tensor], ...]]:
    """The gradients of ``run(*inputs)`` as a function of the inputs followed by one cotangent per output: the
    gradient of every input marked in ``need``, ``None`` where the outputs do not depend on it; with
    differentiable operations where gradients are enabled at the call."""
    n = len(need)
    wanted = [i for i, flag in enumerate(need) if flag]

    def pulled(*args: Tensor) -> Tuple[Optional[Tensor], ...]:
        create = torch.is_grad_enabled()
        with torch.enable_grad():
            xs = [_alias(x, flag) for x, flag in zip(args[:n], need)]
            outs = run(*xs)
            live = [j for j, value in enumerate(outs) if value.requires_grad]
            if not live or not wanted:
                return (None,) * len(wanted)
            return torch.autograd.grad([outs[j] for j in live], [xs[i] for i in wanted],
                                       [args[n + j] for j in live], create_graph=create, allow_unused=True)

    return pulled


class _Recomputed(torch.autograd.Function):
    """``run(*inputs)``, a tuple of tensors, without the graph of its operations: the backward pass calls ``run``
    again for the gradients of the inputs. Where that pass is differentiated itself, the gradients are a function
    of this class in turn (:func:`_pullback` of ``run``), so no order of derivative keeps the graph of ``run``.
    ``run`` may come as a pair with its value at the inputs, where that is known."""

    @staticmethod
    def forward(ctx, run, *inputs):
        known = None
        if isinstance(run, tuple):
            run, known = run
        ctx.run = run
        ctx.save_for_backward(*inputs)
        return run(*inputs) if known is None else known

    @staticmethod
    def backward(ctx, *grads):
        inputs = ctx.saved_tensors
        need = ctx.needs_input_grad[1:]
        wanted = [i for i, flag in enumerate(need) if flag]
        pulled = _pullback(ctx.run, need)
        if torch.is_grad_enabled():
            def filled(*args: Tensor) -> Tuple[Tensor, ...]:
                return tuple(torch.zeros_like(args[i]) if g is None else g for i, g in zip(wanted, pulled(*args)))

            got = _Recomputed.apply(filled, *inputs, *grads)
        else:
            got = pulled(*inputs, *grads)
        out: List[Optional[Tensor]] = [None] * len(inputs)
        for i, g in zip(wanted, got):
            out[i] = g
        return (None, *out)


def _image_sums(keys: List[str], tables: Dict[str, Dict[str, Tensor]], c: Dict[str, Tensor], ea: Tensor,
                z: Tensor, n_orb: Tensor, k: int, mask: Tensor, shells: Tensor, a: Tensor, b: Tensor, ka: int,
                kb: int, masked: bool, use_feather: bool, balance: bool, occ_d: Tensor, index: Tensor, count: int,
                resonance: bool, factors: bool, form: str,
                three: Optional[Tensor]) -> Callable[..., Tuple[Tensor, ...]]:
    """The function of :class:`_Recomputed` for image pairs without an exchange term. From their separations,
    their factors of :func:`~.core.resonance_overlap` (if ``factors``) and the derived quantities named in
    ``keys`` it returns the two-electron integrals and the two core attractions of :func:`_blocks`, summed over
    the image pairs of each of ``count`` slots (``index``: the slot of every image pair), ``gamma`` of every
    image pair and, with ``resonance``, the summed resonance blocks."""

    def run(vec: Tensor, *values: Tensor) -> Tuple[Tensor, ...]:
        given = list(values)
        kap = given.pop(0) if factors else None
        qt = dict(zip(keys, given))
        W, rest = _blocks(qt, tables, c, ea, z, n_orb, k, mask, take0(qt["tore"], ea), a, b, vec, ka, kb, masked,
                          use_feather, balance, occ_d, resonance, form, three)
        terms = [W, rest["VA"], rest["VB"]]
        if resonance:
            beta = take1(take0(torch.stack([qt["betas"], qt["betap"], qt["betad"]], -1), ea), shells) * mask
            terms.append(_resonance_blocks(rest["S"], take0(beta, a), take0(beta, b), vec, kap, k))
        sums = [x.new_zeros((count,) + tuple(x.shape[1:])).index_add_(0, index, x) for x in terms]
        return (sums[0], sums[1], sums[2], rest["gab"]) + tuple(sums[3:])

    return run


def _point_values(r: Tensor, switch: float, end: float) -> Tensor:
    """The point-charge values (eV) that the real-space sum gives the Coulomb terms of image pairs at the
    distances ``r`` beyond ``switch``: ``e^2`` over the reduced distance ``R - (R - switch)^2 / (2 (end - switch))``,
    which stays at ``(switch + end) / 2`` from ``end``. An Ewald sum does not take them: it holds ``e^2 / R`` of
    every translation."""
    x = r.clamp(min=switch, max=end)
    return _COULOMB / (x - (x - switch) ** 2 / (2.0 * (end - switch)))


def _core_energies(core_core: Callable[..., Tensor], stream: bool, za: Tensor, zb: Tensor, r: Tensor, gab: Tensor,
                   tore_a: Tensor, tore_b: Tensor) -> Tuple[Tensor, bool]:
    """The core-core energies ``core_core(za, zb, r, gab, tore_a, tore_b)`` of image pairs. With ``stream`` the
    graph of the function is not kept: the derivative pass forms it again (:class:`_Recomputed`), piece by piece.
    That takes a function of its arguments alone. One with trained parameters of its own shows a graph in its
    value at detached arguments: its operations stay in the graph, from the first piece that shows one. Returns
    the energies and whether the image pairs that follow take the route of ``stream``."""
    n = int(r.shape[0])
    if not stream or not torch.is_grad_enabled() or n == 0:
        return core_core(za, zb, r, gab, tore_a, tore_b), stream
    pieces: List[Tensor] = []
    for s in range(0, n, _CORE_CHUNK):
        cut = slice(s, s + _CORE_CHUNK)
        a, b, given = za[cut], zb[cut], (r[cut], gab[cut], tore_a[cut], tore_b[cut])
        values = core_core(a, b, *[x.detach() for x in given])
        if values.requires_grad:
            stream = False
            pieces.append(core_core(za[s:], zb[s:], r[s:], gab[s:], tore_a[s:], tore_b[s:]))
            break

        def run(*args: Tensor, a: Tensor = a, b: Tensor = b) -> Tuple[Tensor, ...]:
            return (core_core(a, b, *args),)

        pieces.append(_Recomputed.apply((run, (values,)), *given)[0])
    return (pieces[0] if len(pieces) == 1 else torch.cat(pieces)), stream


def _ewald_sums(positions: Tensor, lattice: Lattice, pair_a: Tensor, pair_b: Tensor,
                atom_struct: Tensor) -> Tuple[Tensor, Tensor]:
    """``e^2`` times the sums of ``1 / R`` over every translation of the cells (eV), each cell with its neutralizing
    background: those of the pairs ``(P,)`` and those of every atom with its own images ``(N,)``; zero for the
    molecules of the batch. The graph of the sums is not kept: the derivative pass forms them again
    (:class:`_Recomputed`)."""
    device, dtype = positions.device, positions.dtype
    of_pairs = positions.new_zeros(int(pair_a.shape[0]))
    of_atoms = positions.new_zeros(int(atom_struct.shape[0]))
    local = torch.zeros(int(atom_struct.shape[0]), dtype=torch.long, device=device)
    pair_struct = atom_struct.index_select(0, pair_a)
    accuracy, split = _EWALD_ACCURACY, _EWALD_SPLIT

    def run(pos: Tensor, cell: Tensor) -> Tuple[Tensor, ...]:
        # the sums of the tight-binding methods, in bohr
        return (ewald_matrix(pos / _BOHR, cell / _BOHR, accuracy, split) * (_COULOMB / _BOHR),)

    for s in lattice.pbc.any(-1).nonzero().squeeze(-1).tolist():
        atoms = (atom_struct == s).nonzero().squeeze(-1)
        if atoms.shape[0] == 0:
            continue
        sums = _Recomputed.apply(run, positions.index_select(0, atoms), lattice.cell[s].to(dtype))[0]
        local[atoms] = torch.arange(int(atoms.shape[0]), device=device)
        of_atoms = of_atoms.index_add(0, atoms, torch.diagonal(sums))
        pairs = (pair_struct == s).nonzero().squeeze(-1)
        if pairs.shape[0] > 0:
            of_pairs = of_pairs.index_add(0, pairs, sums[local[pair_a[pairs]], local[pair_b[pairs]]])
    return of_pairs, of_atoms


def assemble(qt: Dict[str, Tensor], tables: Dict[str, Dict[str, Tensor]], c: Dict[str, Tensor], layout: Layout,
             positions: Tensor, lattice: Lattice, ea: Tensor, z: Tensor, n_orb: Tensor, k: int, has: Tensor,
             valid: Tensor, use_feather: bool, balance: bool, occ_d: Tensor, shells: Tensor,
             kappa: Optional[Tensor] = None, kappa_own: Optional[Tensor] = None,
             core_core: Optional[Callable[..., Tensor]] = None) -> Assembly:
    """The core Hamiltonian, one- and two-center integrals and core-core energies of a batch with periodic
    cells, the terms of every pair summed over its images (see the module docstring).

    Parameters
    ----------
    qt : dict
        The derived quantities of the elements, as in :func:`~.core.build_integrals`.
    tables : dict
        The pair tables of the layout's pair groups and of two atoms of each orbital count in the batch.
    c : dict
        The constants of :func:`~.integrals.constants`.
    layout : Layout
        The basis layout of the batch.
    positions : Tensor
        Positions ``(N, 3)`` (Angstrom).
    lattice : Lattice
        The cells of the batch, the range of the image sums, whether the point-charge values of the Coulomb
        terms are Ewald sums (cells with three periodic axes only) and the form of the Coulomb terms in the
        cells with three periodic axes.
    ea, z, n_orb : Tensor
        Element index, atomic number and orbital count of every atom ``(N,)``.
    k : int
        Orbitals per atom block.
    has, valid : Tensor
        The orbitals every atom has ``(N, k)`` and the real basis functions ``(B, n)``.
    use_feather, balance : bool
        Blend the integrals into point charges (:func:`~.core.feather`) and balance those of transition metals
        (:func:`~.core.pm7_balance`).
    occ_d, shells : Tensor
        The d electrons by atomic number and the shell of every orbital ``(k,)``.
    kappa, kappa_own : Tensor, optional
        The factors of :func:`~.core.resonance_overlap` of every pair ``(P, 1)`` or ``(P, 2)`` and of every atom
        with its own images ``(N, 1)`` or ``(N, 2)``.
    core_core : callable, optional
        The core-core energies (eV) of pairs from their atomic numbers, distances (Angstrom), ``gamma`` and core
        charges, called as ``core_core(za, zb, r, gab, tore_a, tore_b)``; without it no core-core energy is
        formed.

    Returns
    -------
    Assembly
        The summed integrals, in the split form of :func:`~.scf.is_split`.
    """
    dtype, device = positions.dtype, positions.device
    pa, pb, struct = layout.pair_a, layout.pair_b, layout.atom_struct
    n_atoms, n_pairs = int(ea.shape[0]), int(pa.shape[0])
    ewald, form = lattice.ewald, lattice.form
    axes = lattice.pbc.to(device)
    if ewald and bool((axes.any(-1) & ~axes.all(-1)).any()):
        raise ValueError("lattice_sum='ewald' needs three periodic axes: a cell with one or two periodic axes "
                         "takes lattice_sum='cutoff'")
    images = image_pairs(positions, lattice, pa, pb, struct)
    ia, ib, slot = images.atom_a, images.atom_b, images.slot
    of_struct = struct.index_select(0, ia)
    vec = (positions.index_select(0, ib) - positions.index_select(0, ia)
           + _shifts(images.shift, lattice.cell.to(dtype), of_struct))
    r = vec.norm(p=2, dim=-1)
    r_fixed = r.detach()
    in_cell = axes.any(-1).index_select(0, of_struct)
    # the image pairs of the cells with three periodic axes, where the method has a form of its own there
    three = axes.all(-1).index_select(0, of_struct) if form != "molecular" else None
    in_exchange = images.nearest
    bare = _COULOMB / r
    none = torch.zeros_like(bare)
    if ewald:
        # the sum over every translation holds the bare point-charge value of each image pair of a cell, so an
        # image pair adds what its terms differ from that value by
        far = torch.zeros_like(images.nearest)
        value = bare
        removed = torch.where(in_cell, bare, none)
    else:
        # the real-space sum: point-charge values at the reduced distance beyond the switch, and the value of
        # the end of the sums taken off every image pair but the nearest one of a pair
        switch = min(_POINT_FROM, _POINT_SHARE * lattice.cutoff)
        far = in_cell & (r_fixed > switch)
        value = torch.where(far, _point_values(r, switch, lattice.cutoff), bare)
        removed = torch.where(in_cell & ~images.nearest,
                              torch.full_like(bare, _COULOMB / (0.5 * (switch + lattice.cutoff))), none)
    # the image pairs with a resonance block: it is zero beyond the range of the overlaps
    overlap = (r_fixed < _OVERLAP_RANGE) & ~far
    # the image pairs whose terms are point-charge values: no pair kernel
    point = far
    if use_feather:
        point = far | ((r_fixed >= _FEATHER_POINT) & ~overlap)

    mask = has.to(dtype)
    tore = take0(qt["tore"], ea)
    u = take1(take0(torch.stack([qt["uss"], qt["upp"], qt["udd"]], -1), ea), shells) * mask
    beta = take1(take0(torch.stack([qt["betas"], qt["betap"], qt["betad"]], -1), ea), shells) * mask

    groups = layout.pair_groups()
    masked = layout.padded_pairs
    place = torch.zeros(n_pairs, dtype=torch.long, device=device)
    group_of = torch.zeros(n_pairs, dtype=torch.long, device=device)
    for g, (_, _, rows, _, _) in enumerate(groups):
        place[rows] = torch.arange(int(rows.shape[0]), device=device)
        group_of[rows] = g
    coulomb = [positions.new_zeros(int(rows.shape[0]), ka, ka, kb, kb) for ka, kb, rows, _, _ in groups]
    exchange = [torch.zeros_like(w) for w in coulomb]
    VA, VB = positions.new_zeros(n_pairs, k, k), positions.new_zeros(n_pairs, k, k)
    resonance = positions.new_zeros(n_pairs, k, k)
    core_pair, core_atom = positions.new_zeros(n_pairs), positions.new_zeros(n_atoms)
    # an atom's own images: the sums added to its one-center Coulomb integrals and to its block of the core
    # Hamiltonian
    own_c = positions.new_zeros(n_atoms, k, k, k, k)
    own_h = positions.new_zeros(n_atoms, k, k)

    # the image pairs through the pair kernel: those of each pair group at its orbital counts, an atom's own
    # images at its own count
    full = (~point).nonzero().squeeze(-1)
    full_own = images.own[full]
    pair_rows, own_rows = full[~full_own], full[full_own]
    gid = group_of[slot[pair_rows]]
    parts: List[Tuple[int, int, Tensor, int]] = []
    for g, (ka, kb, _, _, _) in enumerate(groups):
        parts.append((ka, kb, pair_rows[gid == g], g))
    counts = n_orb[ia[own_rows]]
    for count in torch.unique(counts).tolist():
        parts.append((count, count, own_rows[counts == count], -1))
    # each of them in jobs by its terms: with a resonance block or without (the overlaps are formed for the
    # former alone), with an exchange term or without
    jobs: List[Tuple[int, int, Tensor, int, bool, bool]] = []
    summed_values = 0
    for ka, kb, rows, g in parts:
        with_s, with_x = overlap[rows], in_exchange[rows]
        for s_term in (True, False):
            for x_term in (True, False):
                jobs.append((ka, kb, rows[(with_s == s_term) & (with_x == x_term)], g, s_term, x_term))
        summed_values += int((~with_x).sum()) * (ka * kb) ** 2
    # many image pairs without an exchange term: their sums per slot, without the graph of their operations
    recompute = summed_values > _KEPT_INTEGRALS
    q_keys = sorted(qt)
    q_values = [qt[key] for key in q_keys]
    # with an Ewald sum the core-core function of the image pairs leaves no graph (see _core_energies)
    streamed = ewald
    for ka, kb, rows, g, s_term, x_term in jobs:
        chunk = _pair_chunk(ka, kb)
        again = recompute and not x_term
        if again:
            rows = rows[torch.argsort(slot[rows], stable=True)]          # few slots in a chunk
        for s in range(0, int(rows.shape[0]), chunk):
            sub = rows[s:s + chunk]
            a, b, at = ia[sub], ib[sub], slot[sub]
            formed = three[sub] if three is not None else None
            kap = None
            if s_term:
                source = kappa if g >= 0 else kappa_own
                kap = source.index_select(0, at) if source is not None else None
            blocks = None
            if again:
                to, index = torch.unique(at, return_inverse=True)
                run = _image_sums(q_keys, tables, c, ea, z, n_orb, k, mask, shells, a, b, ka, kb,
                                  masked and g >= 0, use_feather, balance, occ_d, index, int(to.shape[0]),
                                  s_term, kap is not None, form, formed)
                made = _Recomputed.apply(run, vec[sub], *([kap] if kap is not None else []), *q_values)
                W, attract_a, attract_b, gab = made[:4]
                if s_term:
                    blocks = made[4]
                dist = r[sub]
            else:
                to = at
                W, rest = _blocks(qt, tables, c, ea, z, n_orb, k, mask, tore, a, b, vec[sub], ka, kb,
                                  masked and g >= 0, use_feather, balance, occ_d, s_term, form, formed)
                gab, dist = rest["gab"], rest["r"]
                attract_a, attract_b = rest["VA"], rest["VB"]
                if s_term:
                    blocks = _resonance_blocks(rest["S"], take0(beta, a), take0(beta, b), vec[sub], kap, k)
            energy = None
            if core_core is not None:
                charges = take0(tore, a) * take0(tore, b)
                energy, streamed = _core_energies(core_core, streamed, z[a], z[b], dist, gab, take0(tore, a),
                                                  take0(tore, b))
                share = _share(dist, form, formed)
                if share is not None:
                    energy = share * energy + (1.0 - share) * charges * (_COULOMB / dist)
                energy = energy - charges * removed[sub]
            if g >= 0:
                coulomb[g].index_add_(0, place[to], W)
                if x_term:
                    exchange[g].index_add_(0, place[at], W)
                VA.index_add_(0, to, attract_a)
                VB.index_add_(0, to, attract_b)
                if blocks is not None:
                    resonance.index_add_(0, to, blocks)
                if energy is not None:
                    core_pair.index_add_(0, at, energy)
            else:
                both = _own_integrals(W)
                own_c.index_add_(0, to, torch.nn.functional.pad(both, [0, k - ka] * 4))
                own_h.index_add_(0, to, attract_a + attract_b)
                if blocks is not None:
                    own_h.index_add_(0, to, blocks + blocks.transpose(1, 2))
                if energy is not None:
                    core_atom.index_add_(0, at, energy)

    # the image pairs without a pair kernel: point charges, and up to the switch of the real-space sum the
    # core-core function of the method at the point-charge value, in the form of the method
    rows = point.nonzero().squeeze(-1)
    if core_core is not None and rows.shape[0] > 0:
        charges = take0(tore, ia[rows]) * take0(tore, ib[rows])
        energy = charges * (value[rows] - removed[rows])
        near = (~far[rows]).nonzero().squeeze(-1)
        if near.shape[0] > 0:
            sub = rows[near]
            a, b = ia[sub], ib[sub]
            mine, streamed = _core_energies(core_core, streamed, z[a], z[b], r[sub], bare[sub], take0(tore, a),
                                            take0(tore, b))
            share = _share(r[sub], form, three[sub] if three is not None else None)
            if share is not None:
                mine = share * mine + (1.0 - share) * charges[near] * bare[sub]
            energy = energy.index_add(0, near, mine - charges[near] * bare[sub])
        is_own = images.own[rows]
        _add_rows(core_pair, slot[rows], energy, ~is_own)
        _add_rows(core_atom, slot[rows], energy, is_own)
    # the point-charge value of every slot. An image pair without a pair kernel adds its own; what a sum takes
    # off an image pair (the constant of the real-space sum, the bare value that an Ewald sum holds) leaves the
    # slot whether the pair kernel has formed the image pair or not
    direct = torch.where(point, value - removed, -removed)
    direct_x = torch.where(point & in_exchange, value, none)
    of_pairs, of_atoms = (~images.own).nonzero().squeeze(-1), images.own.nonzero().squeeze(-1)
    sum_c = positions.new_zeros(n_pairs).index_add_(0, slot[of_pairs], direct[of_pairs])
    sum_x = positions.new_zeros(n_pairs).index_add_(0, slot[of_pairs], direct_x[of_pairs])
    # both of each two opposite translations
    own_sum = 2.0 * positions.new_zeros(n_atoms).index_add_(0, slot[of_atoms], direct[of_atoms])
    if ewald:
        lattice_pairs, lattice_atoms = _ewald_sums(positions, lattice, pa, pb, struct)
        sum_c, own_sum = sum_c + lattice_pairs, own_sum + lattice_atoms
        if core_core is not None:
            core_pair = core_pair + take0(tore, pa) * take0(tore, pb) * lattice_pairs
            core_atom = core_atom + 0.5 * tore * tore * lattice_atoms
    for g, (ka, kb, grows, ga, gb) in enumerate(groups):
        unit = (torch.diag_embed(take0(mask, ga)[:, :ka])[:, :, :, None, None]
                * torch.diag_embed(take0(mask, gb)[:, :kb])[:, None, None, :, :])
        coulomb[g] = coulomb[g] + sum_c[grows][:, None, None, None, None] * unit
        exchange[g] = exchange[g] + sum_x[grows][:, None, None, None, None] * unit
    VA = VA - (sum_c * take0(tore, pb))[:, None, None] * torch.diag_embed(take0(mask, pa))
    VB = VB - (sum_c * take0(tore, pa))[:, None, None] * torch.diag_embed(take0(mask, pb))
    eye = torch.diag_embed(mask)
    own_c = own_c + own_sum[:, None, None, None, None] * (eye[:, :, :, None, None] * eye[:, None, None, :, :])
    own_h = own_h - (own_sum * tore)[:, None, None] * eye

    atom_blocks = torch.diag_embed(u).index_add(0, pa, VA).index_add(0, pb, VB) + own_h
    H = layout.scatter(atom_blocks, resonance)
    diag_pad = torch.where(valid, torch.zeros((), dtype=dtype, device=device),
                           torch.full((), 1.0e4, dtype=dtype, device=device))           # PAD_ENERGY
    H = H + torch.diag_embed(diag_pad)
    W1 = take0(qt["one_center"], ea)[:, :k, :k, :k, :k]
    W1 = (W1 * mask[:, :, None, None, None] * mask[:, None, :, None, None]
          * mask[:, None, None, :, None] * mask[:, None, None, None, :])
    # no exchange between an atom and its own images
    W1 = torch.stack([W1 + own_c, W1])
    if len(groups) == 0:
        W2 = positions.new_zeros(2, 0, k, k, k, k)
    elif masked:
        W2 = torch.stack([coulomb[0], exchange[0]])
    else:
        W2 = torch.stack([torch.cat([w.reshape(-1) for w in coulomb]), torch.cat([w.reshape(-1) for w in exchange])])
    if core_core is None:
        return Assembly(H, W1, W2, None, None)
    return Assembly(H, W1, W2, core_pair, core_atom)
