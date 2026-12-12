"""Molecular-mechanics and post-SCF corrections of the NDDO methods (kcal/mol).

* :func:`bond_topology` -- which atoms are bonded (covalent radii with pair
  safety factors), the connectivity the corrections are defined on;
* :func:`peptide_torsion` -- the ``k sin^2(phi)`` barrier added to every
  ``X-N-C=O`` torsion of an amide (all PM methods except PM6-ORG);
* :func:`yne_correction` -- 12 kcal/mol per acetylenic C-C bond (trainable), switched
  off smoothly between 1.21 and 1.33 Angstrom (PM6, PM7, PM6-ORG), by MOPAC's polynomial
  or by a switch with continuous derivatives of every order;
* :func:`nsp2_correction` -- stabilization of planar secondary and tertiary
  amine nitrogens, ``-0.5 exp(-10 (2 pi - sum of angles))`` (PM6, eq 12 of
  the PM6 paper);
* :func:`si_o_h_correction` -- the Si-O-H bending term of PM7;
* :func:`periodic_corrections` -- the same terms per atom of a periodic cell, each term of the infinite
  crystal counted once.

Discrete choices (bonds, groups) are made on the detached geometry; the
energies are differentiable functions of the positions. The topology searches and
the terms are written in TorchScript-compatible form (the element data in
:func:`correction_tables`): an exported model compiles them against
:class:`~.tape.TorchOps`, while the eager model evaluates the terms on the host
tape (see :func:`~.tape.host_term`).
"""

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import Tensor

from ..common import elements as el
from .periodic import image_translations
from .tape import TorchOps, host_term, safe_acos

# Jurecka-type dispersion of PM7: C6 (J nm^6 / mol), van der Waals radii (pm) and
# Slater-Kirkwood effective electron numbers
_DISP_C6 = {1: 0.16, 2: 0.084, 5: 5.79, 6: 1.65, 7: 1.11, 8: 0.70, 9: 0.57, 10: 0.45, 15: 3.25,
            16: 5.79, 17: 5.97, 18: 3.71, 27: 0.04, 35: 11.60, 36: 4.47, 53: 25.80, 54: 16.50}
_DISP_R = {1: 156.0, 2: 140.0, 5: 180.0, 6: 170.0, 7: 155.0, 8: 152.0, 9: 147.0, 10: 154.0,
           15: 180.0, 16: 180.0, 17: 175.0, 18: 188.0, 27: 140.0, 35: 185.0, 36: 202.0,
           53: 198.0, 54: 216.0}
_DISP_N = {1: 0.80, 2: 1.42, 5: 2.16, 6: 2.50, 7: 2.82, 8: 3.15, 9: 3.48, 10: 3.81, 15: 4.50,
           16: 4.80, 17: 5.10, 18: 5.40, 27: 2.90, 35: 6.00, 36: 6.30, 53: 6.95, 54: 7.25}


# covalent radii (Angstrom) of the hydrogen-bond topology, scaled by 4/3 in use
_HB_RADII = (0.0,
             0.32, 0.46, 1.20, 0.94, 0.77, 0.75, 0.71, 0.63, 0.64, 0.67, 1.40, 1.25, 1.13, 1.04,
             1.10, 1.02, 0.99, 0.96, 1.76, 1.54, 1.33, 1.22, 1.21, 1.10, 1.07, 1.04, 1.00, 0.99,
             1.01, 1.09, 1.12, 1.09, 1.15, 1.10, 1.14, 1.17, 1.89, 1.67, 1.47, 1.39, 1.32, 1.24,
             1.15, 1.13, 1.13, 1.08, 1.15, 1.23, 1.28, 1.26, 1.26, 1.23, 1.32, 1.31, 2.09, 1.76,
             1.62, 1.47, 1.58, 1.57, 1.56, 1.55, 1.51, 1.52, 1.51, 1.50, 1.49, 1.49, 1.48, 1.53,
             1.46, 1.37, 1.31, 1.23, 1.18, 1.16, 1.11, 1.12, 1.13, 1.32, 1.30, 1.30, 1.36, 1.31,
             1.38, 1.42)


# the same radii scaled by 4/3, by atomic number (to the end of the periodic table)
_NP_HB_RADIUS = np.asarray([4.0 / 3.0 * r for r in _HB_RADII] + [0.0] * (el.MAX_Z + 1 - len(_HB_RADII)))
_DEG = math.pi / 180.0
# the PM7 hydrogen-bond angles (shift, shift2, tshift) by kind of end: other, O with one bond, other O, N with two
# bonds, other N; and the scale of a bond end by atomic number
_NP_HB_SHIFTS = np.array([[0.0, 0.0, 0.0], [math.pi, 120.0 * _DEG, 0.0],
                          [109.48 * _DEG, 109.48 * _DEG, 54.74 * _DEG], [120.0 * _DEG, 120.0 * _DEG, 0.0],
                          [109.48 * _DEG, 109.48 * _DEG, 54.74 * _DEG]])
_NP_HB_SCALE = np.where(np.arange(el.MAX_Z + 1) == 7, -0.171271 * 0.529177210903 ** 2,
                        -0.098822 * 0.529177210903 ** 2)


def _host(pos) -> np.ndarray:
    """The positions as a host array (in their dtype)."""
    return pos if isinstance(pos, np.ndarray) else pos.detach().cpu().numpy()


def _distances(pos) -> np.ndarray:
    """The distance matrix of the detached positions (tensor or host array), each entry ``sqrt(dx^2 + dy^2 +
    dz^2)`` in their dtype (the order of operations of a sum over the three components)."""
    xyz = _host(pos)
    d = xyz[:, None, :] - xyz[None, :, :]
    return np.sqrt(d[..., 0] * d[..., 0] + d[..., 1] * d[..., 1] + d[..., 2] * d[..., 2])


def _np_bond_topology(z: Sequence[int], pos: Tensor) -> List[List[int]]:
    """:func:`bond_topology` on the host (NumPy), the form of an eager model.

    Bonded neighbors of every atom of one molecule.

    Two atoms are bonded when closer than ``f (r_i + r_j)`` with the covalent
    radii of :data:`~xnn.sqmnn.common.elements.COVALENT_RADIUS` (alkali and
    alkaline-earth metals count with radius -1) and ``f = 1.1``, except 1.25
    for C-H, 1.0 for B-N, 1.2 for C-C, C-N and S-S; at most 15 bonds per
    atom (pairs taken in order of the first atom, then the second), and a
    hydrogen with several bonds keeps only those to heavy atoms.
    """
    n = len(z)
    bonds: List[List[int]] = [[] for _ in range(n)]
    if n < 2:
        return bonds
    zz = np.asarray(z)
    xyz = _host(pos)
    radius = np.array([(-1.0 if v in el.METALS else (el.COVALENT_RADIUS[v] or 999.0)) for v in z], dtype=xyz.dtype)
    lo, hi = np.minimum.outer(zz, zz), np.maximum.outer(zz, zz)
    f = np.full((n, n), 1.1, dtype=xyz.dtype)
    f[(lo == 1) & (hi == 6)] = 1.25
    f[(lo == 5) & (hi == 7)] = 1.0
    f[(lo == 6) & (hi < 8)] = 1.2
    f[(lo == 16) & (hi == 16)] = 1.2
    d = xyz[:, None, :] - xyz[None, :, :]
    d2 = d[..., 0] ** 2 + d[..., 1] ** 2 + d[..., 2] ** 2
    near = (d2 < (f * (radius[:, None] + radius[None, :])) ** 2) & np.tri(n, n, -1, dtype=bool)
    for i, j in zip(*np.nonzero(near)):
        if len(bonds[i]) < 15 and len(bonds[j]) < 15:
            bonds[i].append(int(j))
            bonds[j].append(int(i))
    for i in range(n):
        if z[i] == 1 and len(bonds[i]) >= 2:
            bonds[i] = [j for j in bonds[i] if z[j] != 1]
    return bonds


#: Distance (Angstrom) within which images of one atom count as equally near to the donor of a hydrogen bond, in
#: float64; float32 distances use ``_NEAREST_SLACK_32``, above their round-off at the lengths of a lattice sum.
_NEAREST_SLACK = 1e-6
_NEAREST_SLACK_32 = 1e-4


def _np_hbond_triples(z: Sequence[int], x: np.ndarray, D: np.ndarray, r_xh: float, cutoff: float,
                      heavy=(7, 8), ids=None, hydrogens=None) -> np.ndarray:
    """:func:`_hbond_candidates` of host arrays ``(T, 3)``."""
    none = np.zeros((0, 3), dtype=np.int64)
    zz = np.asarray(z)
    is_heavy = zz == heavy[0]
    for v in heavy[1:]:
        is_heavy |= zz == v
    acc = np.nonzero(is_heavy)[0]
    is_h = zz == 1
    if hydrogens is not None:
        listed = np.zeros(len(zz), dtype=bool)
        listed[np.asarray(hydrogens, dtype=np.int64)] = True
        is_h &= listed
    if len(acc) == 0:
        return none
    near = (D[acc] < r_xh) & is_h[None, :]                                            # (n_heavy, n)
    claimed = near.any(0)
    first = np.where(claimed, near.argmax(0), len(acc))
    hyd = np.argsort(first, kind="stable")[:int(claimed.sum())]
    if len(hyd) == 0:
        return none
    Da = D[acc]
    pi, pj = np.nonzero(Da[:, hyd] < r_xh)
    close = Da[:, acc] < cutoff
    np.fill_diagonal(close, False)
    p, pk = np.nonzero(close[pi])
    i, j, k = acc[pi[p]], hyd[pj[p]], acc[pk]
    if len(i) == 0:
        return none
    v1, v2 = x[k] - x[j], x[i] - x[j]
    cosang = (v1[:, 0] * v2[:, 0] + v1[:, 1] * v2[:, 1] + v1[:, 2] * v2[:, 2]) / (D[k, j] * D[i, j])
    wide = np.arccos(np.clip(cosang, -1.0, 1.0)) > 0.5 * math.pi
    if ids is not None:
        # the distance of every donor to the nearest image of every atom of the cell (the images of one atom side
        # by side)
        donors, row = np.unique(i, return_inverse=True)
        labels, col = np.unique(np.asarray(ids), return_inverse=True)
        order = np.argsort(col, kind="stable")
        nearest = np.minimum.reduceat(D[donors][:, order], np.searchsorted(col[order], np.arange(len(labels))), 1)
        slack = _NEAREST_SLACK if D.dtype == np.float64 else _NEAREST_SLACK_32
        wide &= D[i, k] <= nearest[row, col[k]] + slack
    i, j, k = i[wide], j[wide], k[wide]
    if len(i) == 0:
        return none
    n = len(zz)
    key, back = (i * n + j) * n + k, (k * n + j) * n + i
    order = np.argsort(key)
    where = np.minimum(np.searchsorted(key[order], back), len(key) - 1)
    earlier = (key[order][where] == back) & (order[where] < np.arange(len(key)))
    keep = ~earlier
    out = np.empty((int(keep.sum()), 3), dtype=np.int64)
    out[:, 0], out[:, 1], out[:, 2] = i[keep], j[keep], k[keep]
    return out


def _np_bonded_lists(D: np.ndarray, rz: np.ndarray, cap: int):
    """:func:`_bonded_lists` of host arrays."""
    n = D.shape[0]
    bonded = D < rz[:, None] + rz[None, :]
    np.fill_diagonal(bonded, False)
    c, j = np.nonzero(bonded)
    count = bonded.sum(1)
    start = np.cumsum(count) - count
    slot = np.arange(len(c)) - start[c]
    full = np.full((n, max(int(count.max()), 1)), -1, dtype=np.int64)
    full[c, slot] = j
    idx = np.lexsort((-j, D[c, j], c))
    rank = np.empty_like(slot)
    rank[idx] = np.arange(len(c)) - start[c[idx]]
    kept = rank < cap
    ck, jk = c[kept], j[kept]
    count_k = np.minimum(count, cap)
    start_k = np.cumsum(count_k) - count_k
    capped = np.full((n, cap), -1, dtype=np.int64)
    capped[ck, np.arange(len(ck)) - start_k[ck]] = jk
    return full, count, capped, count_k


def _np_farthest_of(dh: np.ndarray, cands: np.ndarray) -> np.ndarray:
    valid = cands >= 0
    pos = np.where(valid, dh, -1.0).argmax(-1)
    rows = np.arange(cands.shape[0])[:, None]
    return np.where(valid.any(-1), cands[rows, np.arange(cands.shape[1])[None, :], pos], -1)


def _np_pm7_hbond_tables(z: Sequence[int], x: np.ndarray, smooth: bool = False, ids=None, hydrogens=None):
    """:func:`_pm7_hbond_tables` of the host array ``x`` as host arrays, the form of an eager model."""
    D = _distances(x)
    t = _np_hbond_triples(z, x, D, 1.4, 8.0 if smooth else 7.0, ids=ids, hydrogens=hydrogens)
    if len(t) == 0:
        return None
    zz = np.asarray(z)
    rz = _NP_HB_RADIUS[zz].astype(x.dtype, copy=False)
    full, _, nbr, count = _np_bonded_lists(D, rz, 4)
    A, H, B = t[:, 0], t[:, 1], t[:, 2]
    na, nb = nbr[A], nbr[B]
    common = (na[:, :, None] == nb[:, None, :]) & (na[:, :, None] >= 0) & (na[:, :, None] != H[:, None, None])
    C = t[:, ::2]
    Hc = t[:, 1:2].repeat(2, 1)
    L = nbr[C]
    k = count[C]
    dh = D[Hc[..., None], np.maximum(L, 0)]
    order = np.argsort(np.where(L >= 0, -dh, np.inf), -1, kind="stable")
    far = L[np.arange(len(L))[:, None, None], np.arange(2)[None, :, None], order]
    dhc = D[Hc, C]
    side = np.where(dhc < rz[C] + rz[Hc], Hc, C)
    one = k == 1
    b1 = side
    if one.any():
        second = full[np.maximum(L[..., 0], 0)]
        b1 = _np_farthest_of(D[Hc[..., None], np.maximum(second, 0)], second)
    many = k >= 3
    r1 = np.where(many | (k == 2), far[..., 0], np.where(one, L[..., 0], side))
    r2 = np.where(many, far[..., 1], np.where(k == 2, np.where(L[..., 1] != far[..., 0], L[..., 1], L[..., 0]),
                                              np.where(one, b1, side)))
    r3 = np.where(many, far[..., 2], side)
    # an end without bonded atoms has no frame (its lone-pair angle is undefined): PM7 drops the bond
    keep = ~((na == B[:, None]).any(-1) | common.any((1, 2))) & (np.minimum(np.minimum(r1, r2), r3) >= 0).all(-1) \
        & (r1 != C).all(-1)
    if smooth:
        arrays = (zz, t, D, rz, L, k, full, keep, np.stack([r1, r2, r3], -1), dhc > D[Hc, r1])
        out = _hb_smooth_tables(list(z), *[torch.from_numpy(np.ascontiguousarray(v)) for v in arrays],
                                correction_tables(torch.device("cpu"),
                                                  torch.float32 if x.dtype == np.float32 else torch.float64))
        return None if out is None else {key: v.numpy() for key, v in out.items()}
    if not keep.any():
        return None
    zc = zz[C]
    oxygen, nitrogen = zc == 8, zc == 7
    tcs2 = oxygen & one
    kind = np.where(oxygen, np.where(one, 1, 2), np.where(nitrogen, np.where(k == 2, 3, 4), 0))
    atoms = np.stack([C, r1, r2, r3], -1)
    flags = np.stack([kind == 4, tcs2, (dhc > D[Hc, r1]) & tcs2, (r2 == r3) | (Hc == r3)], -1)
    A, B = A[keep], B[keep]
    scale = _NP_HB_SCALE[zz].astype(x.dtype, copy=False)
    return dict(ahb=t[keep], atoms=atoms[keep], flags=flags[keep],
                shifts=_NP_HB_SHIFTS[kind[keep]].astype(x.dtype, copy=False),
                s_c=0.5 * (scale[A] + scale[B]), oo=(zz[A] == 8) & (zz[B] == 8),
                n_n=(zz[A] == 7).astype(x.dtype) + (zz[B] == 7))


def correction_tables(device: torch.device, dtype: torch.dtype = torch.float64) -> Dict[str, Tensor]:
    """The element data of the corrections by atomic number (``MAX_Z + 1`` entries): bond radii (metals -1,
    none 999), covalent radii (none 0), hydrogen-bond radii (scaled by 4/3) and the PM7 dispersion data
    (``disp_has``, ``disp_c6``, ``disp_r``, ``disp_n``), in ``dtype``."""
    key = (str(device), dtype)
    out = _TABLES.get(key)
    if out is None:
        n = el.MAX_Z + 1
        bond = [(-1.0 if v in el.METALS else (el.COVALENT_RADIUS[v] or 999.0)) for v in range(n)]
        cov = [el.COVALENT_RADIUS[v] or 0.0 for v in range(n)]
        hb = [4.0 / 3.0 * r for r in _HB_RADII] + [0.0] * (n - len(_HB_RADII))
        out = {
            "bond_radius": torch.tensor(bond, dtype=dtype, device=device),
            "covalent": torch.tensor(cov, dtype=dtype, device=device),
            "hb_radius": torch.tensor(hb, dtype=dtype, device=device),
            "hb_angles": torch.tensor(_NP_HB_SHIFTS, dtype=dtype, device=device),
            "hb_scale": torch.tensor(_NP_HB_SCALE, dtype=dtype, device=device),
            "disp_has": torch.tensor([v in _DISP_C6 for v in range(n)], device=device),
            "disp_c6": torch.tensor([_DISP_C6.get(v, 0.0) for v in range(n)], dtype=dtype, device=device),
            "disp_r": torch.tensor([_DISP_R.get(v, 0.0) for v in range(n)], dtype=dtype, device=device),
            "disp_n": torch.tensor([_DISP_N.get(v, 0.0) for v in range(n)], dtype=dtype, device=device),
        }
        _TABLES[key] = out
    return out


_TABLES: Dict[tuple, Dict[str, Tensor]] = {}


def _exact(values: List[float], device: torch.device, dtype: torch.dtype = torch.float64) -> Tensor:
    """``values`` as a tensor of ``dtype`` (in TorchScript ``torch.tensor`` of floats and the assignment of a
    float to an element round through float32; ``torch.full`` keeps the value)."""
    return torch.stack([torch.full((), v, dtype=dtype, device=device) for v in values])


def distances(x: Tensor) -> Tensor:
    """The distance matrix of detached positions, each entry ``sqrt(dx^2 + dy^2 + dz^2)`` in their dtype (the
    order of operations of a sum over the three components)."""
    d = x[:, None, :] - x[None, :, :]
    return torch.sqrt(d[..., 0] * d[..., 0] + d[..., 1] * d[..., 1] + d[..., 2] * d[..., 2])


def _empty_lists(n: int) -> List[List[int]]:
    out: List[List[int]] = []
    for _ in range(n):
        out.append(torch.jit.annotate(List[int], []))
    return out


def bond_topology(z: List[int], pos: Tensor, tables: Dict[str, Tensor]) -> List[List[int]]:
    """Bonded neighbors of every atom of one molecule (:func:`_bond_topology`; on the host in an eager model)."""
    if torch.jit.is_scripting():
        return _bond_topology(z, pos, tables)
    return _host_bonds(z, pos)


@torch.jit.unused
def _host_bonds(z: List[int], pos: Tensor) -> List[List[int]]:
    return _np_bond_topology(z, pos)


def _bond_topology(z: List[int], pos: Tensor, tables: Dict[str, Tensor]) -> List[List[int]]:
    """Bonded neighbors of every atom of one molecule.

    Two atoms are bonded when closer than ``f (r_i + r_j)`` with the covalent
    radii of :data:`~xnn.sqmnn.common.elements.COVALENT_RADIUS` (alkali and
    alkaline-earth metals count with radius -1) and ``f = 1.1``, except 1.25
    for C-H, 1.0 for B-N, 1.2 for C-C, C-N and S-S; at most 15 bonds per
    atom (pairs taken in order of the first atom, then the second), and a
    hydrogen with several bonds keeps only those to heavy atoms.
    """
    n = len(z)
    bonds = _empty_lists(n)
    if n < 2:
        return bonds
    xyz = pos.detach()
    zz = torch.tensor(z, dtype=torch.long, device=xyz.device)
    radius = tables["bond_radius"].to(xyz.device)[zz]
    lo, hi = torch.minimum(zz[:, None], zz[None, :]), torch.maximum(zz[:, None], zz[None, :])
    f = torch.full((n, n), 1.1, dtype=xyz.dtype, device=xyz.device)
    f = torch.where((lo == 1) & (hi == 6), 1.25, f)
    f = torch.where((lo == 5) & (hi == 7), 1.0, f)
    f = torch.where((lo == 6) & (hi < 8), 1.2, f)
    f = torch.where((lo == 16) & (hi == 16), 1.2, f)
    d = xyz[:, None, :] - xyz[None, :, :]
    d2 = d[..., 0] ** 2 + d[..., 1] ** 2 + d[..., 2] ** 2
    below = torch.ones((n, n), dtype=torch.bool, device=xyz.device).tril(-1)
    near = (d2 < (f * (radius[:, None] + radius[None, :])) ** 2) & below
    pairs = torch.jit.annotate(List[List[int]], near.nonzero().tolist())
    for p in pairs:
        i, j = p[0], p[1]
        if len(bonds[i]) < 15 and len(bonds[j]) < 15:
            bonds[i].append(j)
            bonds[j].append(i)
    for i in range(n):
        if z[i] == 1 and len(bonds[i]) >= 2:
            heavy: List[int] = []
            for j in bonds[i]:
                if z[j] != 1:
                    heavy.append(j)
            bonds[i] = heavy
    return bonds


def _distance(pos: Tensor, i: int, j: int) -> Tensor:
    return (pos[i] - pos[j]).norm()


def _angle(pos: Tensor, i: int, j: int, k: int) -> Tensor:
    """Angle ``i-j-k`` (radians) from the three distances, as MOPAC's bangle."""
    d2ij = (pos[i] - pos[j]).pow(2).sum()
    d2jk = (pos[j] - pos[k]).pow(2).sum()
    d2ik = (pos[i] - pos[k]).pow(2).sum()
    c = 0.5 * (d2ij + d2jk - d2ik) / torch.sqrt(d2ij * d2jk)
    return safe_acos(c.clamp(-1.0, 1.0))


def _sin2_dihedral(pos: Tensor, i: int, j: int, k: int, l: int) -> Tensor:
    b1, b2, b3 = pos[j] - pos[i], pos[k] - pos[j], pos[l] - pos[k]
    n1, n2 = torch.cross(b1, b2, dim=0), torch.cross(b2, b3, dim=0)
    cos = (n1 * n2).sum() / (n1.norm() * n2.norm())
    return 1.0 - cos * cos


def _at(out: Tensor, i: int, value: Tensor) -> Tensor:
    return out.index_add(0, torch.tensor([i], device=out.device), value.reshape(1))


def peptide_torsion(z: List[int], pos: Tensor, barrier: float) -> Tensor:
    """Per-atom ``barrier * sin^2`` terms of the amide torsions (kcal/mol).

    Each H-N-C=O group found by distance (C=O <= 1.3, C-N <= 1.6, N-H <= 1.3,
    N-X <= 1.7 Angstrom) contributes the torsions O=C-N-X and O=C-N-H; the
    energy is assigned to the nitrogen.
    """
    out = pos.new_zeros(len(z))
    if barrier == 0.0:
        return out
    xyz = pos.detach()
    n = len(z)
    used_n: List[int] = []
    for j in range(n):
        if z[j] != 6:
            continue
        found = False
        for i in range(n):
            if found or z[i] != 8 or float((xyz[i] - xyz[j]).norm()) > 1.3:
                continue
            for kk in range(n):
                if found or z[kk] != 7 or float((xyz[kk] - xyz[j]).norm()) > 1.6:
                    continue
                for ll in range(n):
                    if found or z[ll] != 1 or float((xyz[kk] - xyz[ll]).norm()) > 1.3:
                        continue
                    for m in range(n):
                        if m == kk or m == ll or m == j or float((xyz[m] - xyz[kk]).norm()) > 1.7:
                            continue
                        if kk in used_n:
                            continue
                        used_n.append(kk)
                        out = _at(out, kk, barrier * (_sin2_dihedral(pos, i, j, kk, m)
                                                      + _sin2_dihedral(pos, i, j, kk, ll)))
                        found = True
                        break
    return out


#: The acetylenic correction of PM6, PM7 and PM6-ORG: energy per bond (kcal/mol) and the distances (Angstrom)
#: where its switch starts and ends.
YNE = (12.0, 1.21, 1.33)
#: The PM7 dispersion constants: the scale and the steepness and radius factor of the damping.
DISPERSION = (2.286419, 15.450118, 1.226593)
#: The PM7 hydrogen-bond constants: the scales of N and O ends (kcal/mol Angstrom^2 / Hartree) and the energy of
#: the short-range O...O term (kcal/mol).
HBOND = (-0.171271 * 0.529177210903 ** 2, -0.098822 * 0.529177210903 ** 2, 2.5)
#: The short-range H-H correction (not part of a published method): its height (kcal/mol), width factor
#: (1/Angstrom^2) and centre (Angstrom); these values give H2 its experimental bond length, heat of formation and
#: harmonic frequency with the PM7 parameters.
HH_SHORT = (32.28, 10.29, 0.780)


def hh_short_correction(z: List[int], pos: Tensor, constants: Tensor) -> Tensor:
    """``A exp(-b (R - R_c)^2) S(R)`` of every H-H pair (``constants`` ``A, b, R_c``, see :data:`HH_SHORT`),
    ``S`` the quintic switch from 1 below 1.1 to 0 above 1.4 Angstrom, so that no nonbonded H...H contact feels
    it; per atom, half to each hydrogen (kcal/mol), differentiable in the positions and the constants."""
    out = pos.new_zeros(len(z))
    hyd: List[int] = []
    for i in range(len(z)):
        if z[i] == 1:
            hyd.append(i)
    if len(hyd) < 2:
        return out
    h = torch.tensor(hyd, dtype=torch.long, device=pos.device)
    iu = torch.triu_indices(len(hyd), len(hyd), 1, device=pos.device)
    a, b = h[iu[0]], h[iu[1]]
    d = pos.detach()[a] - pos.detach()[b]
    near = (d * d).sum(-1) < 1.96
    a, b = a[near], b[near]
    if a.shape[0] == 0:
        return out
    v = pos[a] - pos[b]
    r = torch.sqrt((v * v).sum(-1))
    c = constants.to(pos.dtype)
    t = ((r - 1.1) / 0.3).clamp(0.0, 1.0)
    switch = 1.0 - t * t * t * (10.0 + t * (6.0 * t - 15.0))
    e = c[0] * torch.exp(-c[1] * (r - c[2]) * (r - c[2])) * switch
    return out.index_add(0, a, 0.5 * e).index_add(0, b, 0.5 * e)


def yne_correction(z: List[int], pos: Tensor, bonds: List[List[int]], yne: Optional[Tensor] = None,
                   smooth: bool = False) -> Tensor:
    """``yne[0]`` kcal/mol (12) per C-C bond shorter than ``yne[1]`` Angstrom (1.21), switched to zero at
    ``yne[2]`` (1.33) by a polynomial with continuous first and second derivatives; differentiable in ``yne``
    (default :data:`YNE`). With ``smooth`` the switch is ``1 / (1 + exp(1 / (1 - x) - 1 / x))`` of the fraction
    ``x`` of the range, whose derivatives of every order are continuous and vanish at both ends."""
    out = pos.new_zeros(len(z))
    c = _exact([12.0, 1.21, 1.33], pos.device, pos.dtype) if yne is None else yne      # YNE (no globals in TorchScript)
    c = c.to(pos.dtype)
    height, rmin, rmax = c[0], c[1], c[2]
    lo, hi = float(rmin.detach()), float(rmax.detach())
    for i in range(len(z)):
        if z[i] != 6:
            continue
        for j in bonds[i]:
            if j > i or z[j] != 6:
                continue
            r = _distance(pos, i, j)
            rv = float(r.detach())
            if rv <= lo:
                out = _at(out, i, height.reshape(1))
            elif rv < hi:
                x = (r - rmin) / (rmax - rmin)
                if smooth:
                    f = torch.sigmoid(1.0 / x - 1.0 / (1.0 - x))
                else:
                    f = (1.0 - 10.0 * x ** 3 + 15.0 * x ** 4 - 6.0 * x ** 5
                         + (-5.0 + 25.0 * x) * (x ** 3 - 3.0 * x ** 4 + 3.0 * x ** 5 - x ** 6))
                out = _at(out, i, height * f)
    return out


def nsp2_correction(z: List[int], pos: Tensor, bonds: List[List[int]]) -> Tensor:
    """Planarity stabilization of nitrogens with three ligands, at most one of them H."""
    out = pos.new_zeros(len(z))
    for i in range(len(z)):
        if z[i] != 7 or len(bonds[i]) != 3:
            continue
        a, b, c = bonds[i][0], bonds[i][1], bonds[i][2]
        hydrogens = 0
        for x in (a, b, c):
            if z[x] == 1:
                hydrogens += 1
        if hydrogens >= 2:
            continue
        tot = 2.0 * math.pi - (_angle(pos, b, i, c) + _angle(pos, a, i, c) + _angle(pos, b, i, a))
        out = _at(out, i, -0.5 * torch.exp(-10.0 * tot))
    return out


def si_o_h_correction(z: List[int], pos: Tensor, bonds: List[List[int]]) -> Tensor:
    """PM7 bending term ``15 (theta - 125 deg)^2`` of Si-O-H, damped beyond Si-O 1.7 / O-H 1.0."""
    out = pos.new_zeros(len(z))
    ref = 125.0 * math.pi / 180.0
    for o in range(len(z)):
        if z[o] != 8:
            continue
        si, h = -1, -1
        for k in bonds[o]:
            if z[k] == 14:
                si = k
            if z[k] == 1:
                h = k
        if si < 0 or h < 0:
            continue
        r_si = (pos[o] - pos[si]).pow(2).sum() - 1.7 ** 2
        r_h = (pos[o] - pos[h]).pow(2).sum() - 1.0
        theta = _angle(pos, si, o, h)
        e = (15.0 * (theta - ref) ** 2 * torch.exp(-33.0 * torch.clamp(r_si, min=0.0))
             * torch.exp(-68.0 * torch.clamp(r_h, min=0.0)))
        out = _at(out, o, e)
    return out


def _dispersion_tables(z: List[int], bonds: List[List[int]], tables: Dict[str, Tensor], device: torch.device,
                       dtype: torch.dtype = torch.float64) -> Optional[Tuple[Tensor, Tensor, Tensor, Tensor]]:
    """The atom pairs ``(ia, ib)`` of the elements with dispersion data, their C6 and R0 constants."""
    has = torch.jit.annotate(List[bool], tables["disp_has"].tolist())
    have: List[int] = []
    for i in range(len(z)):
        if has[z[i]]:
            have.append(i)
    if len(have) < 2:
        return None
    zh = torch.tensor([z[i] for i in have], dtype=torch.long, device=device)
    four = torch.tensor([len(bonds[i]) == 4 for i in have], dtype=torch.bool, device=device)
    carbon = _exact([0.95, 1.65], device, dtype)
    c6 = torch.where(zh == 6, torch.where(four, carbon[0], carbon[1]), tables["disp_c6"].to(device)[zh])
    nn_ = tables["disp_n"].to(device)[zh]
    rr = tables["disp_r"].to(device)[zh]
    ab = torch.triu_indices(len(have), len(have), 1, device=device)
    a, b = ab[0], ab[1]
    c6ab = (2.0 * (c6[a] ** 2 * c6[b] ** 2 * nn_[a] * nn_[b]) ** (1.0 / 3.0)
            / ((c6[a] * nn_[b] ** 2) ** (1.0 / 3.0) + (c6[b] * nn_[a] ** 2) ** (1.0 / 3.0)))
    r0 = (rr[a] ** 3 + rr[b] ** 3) / (rr[a] ** 2 + rr[b] ** 2) / 1000.0 * 2.0
    idx = torch.tensor(have, dtype=torch.long, device=device)
    return idx[a], idx[b], r0, c6ab


def dispersion_energy(ops: TorchOps, p: Tensor, ia: Tensor, ib: Tensor, r0: Tensor, c6ab: Tensor, n: int,
                      alpha: float, s: float, scale: float) -> Tensor:
    """The PM7 dispersion per atom of the pairs ``ia``, ``ib`` (a term of :func:`~.tape.host_term`)."""
    ja, jb = ops.array(ia, p), ops.array(ib, p)
    rij = ops.norm(ops.take(p, ja) - ops.take(p, jb))
    e = dispersion_pairs(ops, rij, ops.array(r0, p), ops.array(c6ab, p), alpha, s, scale)
    e = 0.5 * ops.where(ops.value(rij) < 100.0, e, 0.0)
    return ops.index_add(n, ja, e) + ops.index_add(n, jb, e)


def dispersion_pairs(ops: TorchOps, rij: Tensor, r0: Tensor, c6ab: Tensor, alpha: float, s: float,
                     scale: float) -> Tensor:
    """The damped PM7 dispersion energies (kcal/mol) of pairs at the distances ``rij`` (Angstrom) with the
    constants ``r0`` and ``c6ab`` of :func:`_dispersion_pair_constants`."""
    rnm = rij * 0.1
    damp = 1.0 / (1.0 + ops.exp(-alpha * (rnm / (s * r0) - 1.0)))
    r3 = rnm * rnm * rnm
    return -scale * c6ab / (r3 * r3) * damp / (1000.0 * 4.184)


def pm7_dispersion(z: List[int], pos: Tensor, bonds: List[List[int]], tables: Dict[str, Tensor],
                   alpha: float = 15.450118, s: float = 1.226593, scale: float = 2.286419,
                   constants: Optional[Tensor] = None) -> Tensor:
    """PM7 dispersion (Jurecka-type damped C6/R^6, Stewart 2013), per atom (kcal/mol).

    ``E = -scale sum_ij C6_ij / R^6 / (1 + exp(-alpha (R / (s R0) - 1)))`` over
    the pairs of elements with data; carbon's C6 is 0.95 with four bonds and
    1.65 otherwise; Slater-Kirkwood combination of the C6 values. ``constants``
    (``scale``, ``alpha``, ``s``; see :data:`DISPERSION`) replace the three
    numbers, differentiably when they require gradients.
    """
    if constants is not None:
        if not torch.jit.is_scripting() and constants.requires_grad:
            return _trained_dispersion(z, pos, bonds, constants)
        scale, alpha, s = float(constants[0]), float(constants[1]), float(constants[2])
    t = (_dispersion_tables(z, bonds, tables, pos.device, pos.dtype) if torch.jit.is_scripting()
         else _host_dispersion(z, bonds, pos))
    if t is None:
        return pos.new_zeros(len(z))
    ia, ib, r0, c6ab = t
    n = len(z)
    if torch.jit.is_scripting():
        return dispersion_energy(TorchOps(), pos, ia, ib, r0, c6ab, n, alpha, s, scale)
    return _on_host_dispersion(pos, ia, ib, r0, c6ab, n, alpha, s, scale)


@torch.jit.unused
def _trained_dispersion(z: List[int], pos: Tensor, bonds: List[List[int]], constants: Tensor) -> Tensor:
    """:func:`pm7_dispersion` in its PyTorch form, differentiable in the ``constants``."""
    t = _host_dispersion(z, bonds, pos)
    if t is None:
        return pos.new_zeros(len(z))
    ia, ib, r0, c6ab = t
    c = constants.to(pos.dtype)
    return dispersion_energy(TorchOps(), pos, ia, ib, r0, c6ab, len(z), c[1], c[2], c[0])


@torch.jit.unused
def _host_dispersion(z: List[int], bonds: List[List[int]], pos: Tensor
                     ) -> Optional[Tuple[Tensor, Tensor, Tensor, Tensor]]:
    """:func:`_dispersion_tables` on the host (NumPy), the form of an eager model."""
    have = [i for i, v in enumerate(z) if v in _DISP_C6]
    if len(have) < 2:
        return None
    dt = np.float32 if pos.dtype == torch.float32 else np.float64
    c6, nn_, rr = _dispersion_atoms([z[i] for i in have], [len(bonds[i]) for i in have], dt)
    a, b = np.triu_indices(len(have), 1)
    c6ab, r0 = _dispersion_pair_constants(c6, nn_, rr, a, b)
    ia, ib = np.asarray(have)[a], np.asarray(have)[b]
    return tuple(torch.from_numpy(np.ascontiguousarray(v)).to(pos.device) for v in (ia, ib, r0, c6ab))


def _dispersion_atoms(z: List[int], n_bonds: List[int], dt) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The C6, effective electron numbers and radii of atoms with dispersion data (a carbon's C6 by its bonds)."""
    c6 = np.array([(0.95 if k == 4 else 1.65) if v == 6 else _DISP_C6[v] for v, k in zip(z, n_bonds)], dtype=dt)
    return c6, np.array([_DISP_N[v] for v in z], dtype=dt), np.array([_DISP_R[v] for v in z], dtype=dt)


def _dispersion_pair_constants(c6: np.ndarray, nn_: np.ndarray, rr: np.ndarray, a: np.ndarray,
                               b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """The Slater-Kirkwood C6 and the damping radius R0 of the atom pairs ``(a, b)``."""
    c6ab = (2.0 * (c6[a] ** 2 * c6[b] ** 2 * nn_[a] * nn_[b]) ** (1.0 / 3.0)
            / ((c6[a] * nn_[b] ** 2) ** (1.0 / 3.0) + (c6[b] * nn_[a] ** 2) ** (1.0 / 3.0)))
    r0 = (rr[a] ** 3 + rr[b] ** 3) / (rr[a] ** 2 + rr[b] ** 2) / 1000.0 * 2.0
    return c6ab, r0


@torch.jit.unused
def _on_host_dispersion(pos: Tensor, ia: Tensor, ib: Tensor, r0: Tensor, c6ab: Tensor, n: int, alpha: float,
                        s: float, scale: float) -> Tensor:
    # the pair constants on the host, the distances on the tape (see :func:`~.tape.host_term`)
    ia, ib, r0, c6ab = ia.cpu(), ib.cpu(), r0.cpu(), c6ab.cpu()
    return host_term(lambda ops, p: dispersion_energy(ops, p, ia, ib, r0, c6ab, n, alpha, s, scale), pos)


def _hbond_candidates(z: List[int], x: Tensor, D: Tensor, r_xh: float, cutoff: float, heavy: List[int],
                      ids: Optional[List[int]] = None, hydrogens: Optional[List[int]] = None) -> Tensor:
    """Candidate hydrogen bonds ``(donor, H, acceptor)`` ``(T, 3)`` found by distance and angle (``D`` the
    distance matrix of :func:`distances`), in the order of a loop over the heavy atoms, their hydrogens and the
    other heavy atoms; a bond found from both ends (a hydrogen within ``r_xh`` of both) in its first order. With
    ``ids`` (the atom of a periodic cell that each atom is or images) a bond takes its acceptor at the image of that
    atom nearest to the donor (every image at that distance, within ``_NEAREST_SLACK`` or, in float32,
    ``_NEAREST_SLACK_32``), so none joins two images
    of one atom. With ``hydrogens`` the search keeps to the bonds of those hydrogens (atom indices): the candidates
    of the full search that hold one of them, in its order."""
    device = x.device
    none = torch.zeros((0, 3), dtype=torch.long, device=device)
    zz = torch.tensor(z, dtype=torch.long, device=device)
    is_heavy = zz == heavy[0]
    for v in heavy[1:]:
        is_heavy = is_heavy | (zz == v)
    acc = is_heavy.nonzero().squeeze(-1)
    is_h = zz == 1
    if hydrogens is not None:
        listed = torch.tensor(hydrogens, dtype=torch.long, device=device)
        is_h = is_h & (torch.zeros_like(zz).index_add(0, listed, torch.ones_like(listed)) > 0)
    if acc.shape[0] == 0:
        return none
    # the hydrogens in the order the heavy atoms claim them (each by the first heavy atom within r_xh)
    near = (D[acc] < r_xh) & is_h[None, :]                                            # (n_heavy, n)
    claimed = near.any(0)
    first = torch.where(claimed, near.to(torch.long).argmax(0), torch.full_like(zz, acc.shape[0]))
    hyd = torch.argsort(first, stable=True)[:int(claimed.sum())]
    if hyd.shape[0] == 0:
        return none
    # every (i, j, k) in loop order: i heavy, j a claimed hydrogen within r_xh of i, then k heavy (not i) within
    # the cutoff of i; row-major nonzero keeps the order
    pij = (D[acc][:, hyd] < r_xh).nonzero()
    pi, pj = pij[:, 0], pij[:, 1]
    close = D[acc][:, acc] < cutoff
    close.fill_diagonal_(False)
    ppk = close[pi].nonzero()
    p, pk = ppk[:, 0], ppk[:, 1]
    i, j, k = acc[pi[p]], hyd[pj[p]], acc[pk]
    if i.shape[0] == 0:
        return none
    v1, v2 = x[k] - x[j], x[i] - x[j]
    # the angle k-j-i at the hydrogen, the three products summed in order
    cosang = (v1[:, 0] * v2[:, 0] + v1[:, 1] * v2[:, 1] + v1[:, 2] * v2[:, 2]) / (D[k, j] * D[i, j])
    wide = torch.acos(torch.clamp(cosang, -1.0, 1.0)) > 0.5 * 3.141592653589793
    if ids is not None:
        # the acceptor at the image of its atom nearest to the donor (which is the donor itself for its own atom)
        cell_atom = torch.tensor(ids, dtype=torch.long, device=device)
        n_all = D.shape[0]
        nearest = torch.full((n_all, int(cell_atom.max()) + 1), float("inf"), dtype=D.dtype, device=device)
        nearest = nearest.scatter_reduce(1, cell_atom.unsqueeze(0).expand(n_all, n_all), D, "amin")
        # _NEAREST_SLACK and _NEAREST_SLACK_32 as literals, because TorchScript takes no module-level float
        slack = 1e-6 if D.dtype == torch.float64 else 1e-4
        wide = wide & (D[i, k] <= nearest[i, cell_atom[k]] + slack)
    i, j, k = i[wide], j[wide], k[wide]
    if i.shape[0] == 0:
        return none
    # the triples are distinct; one is dropped where its reverse comes earlier
    n = len(z)
    key, back = (i * n + j) * n + k, (k * n + j) * n + i
    order = torch.argsort(key)
    where = torch.searchsorted(key[order], back).clamp(max=key.shape[0] - 1)
    earlier = (key[order][where] == back) & (order[where] < torch.arange(key.shape[0], device=device))
    return torch.stack([i, j, k], 1)[~earlier]


def _hbond_triples(z: List[int], x: Tensor, D: Tensor, r_xh: float, cutoff: float, heavy: List[int],
                   ids: Optional[List[int]] = None, hydrogens: Optional[List[int]] = None) -> List[List[int]]:
    """:func:`_hbond_candidates` as a list."""
    return torch.jit.annotate(List[List[int]],
                              _hbond_candidates(z, x, D, r_xh, cutoff, heavy, ids, hydrogens).tolist())


def _row(D: Tensor, cache: Dict[int, List[float]], i: int) -> List[float]:
    """Row ``i`` of the distance matrix as numbers (read once; the matrix is symmetric)."""
    if i not in cache:
        cache[i] = torch.jit.annotate(List[float], D[i].tolist())
    return cache[i]


def _bonded_lists(D: Tensor, rz: Tensor, cap: int) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """The atoms bonded to every atom (within the sum of the radii ``rz``) in index order, ``(n, m)`` padded
    with -1, and their counts ``(n,)``; then the same capped at ``cap`` (MOPAC's list, which drops the longest
    bond whenever it meets one more: the ``cap`` shortest, the higher index first among equal lengths)."""
    n = D.shape[0]
    device = D.device
    bonded = D < rz[:, None] + rz[None, :]
    bonded.fill_diagonal_(False)
    pairs = bonded.nonzero()
    c, j = pairs[:, 0], pairs[:, 1]
    count = bonded.sum(1)
    start = torch.cumsum(count, 0) - count
    slot = torch.arange(pairs.shape[0], device=device) - start[c]
    full = torch.full((n, max(int(count.max()), 1)), -1, dtype=torch.long, device=device)
    full.index_put_((c, slot), j)
    # rank of every pair in its row by (length, then the higher index first)
    idx = torch.argsort(j, descending=True, stable=True)
    idx = idx[torch.argsort(D[c, j][idx], stable=True)]
    idx = idx[torch.argsort(c[idx], stable=True)]
    rank = torch.empty_like(slot)
    rank[idx] = torch.arange(pairs.shape[0], device=device) - start[c[idx]]
    kept = rank < cap
    ck, jk = c[kept], j[kept]
    count_k = torch.clamp(count, max=cap)
    start_k = torch.cumsum(count_k, 0) - count_k
    capped = torch.full((n, cap), -1, dtype=torch.long, device=device)
    capped.index_put_((ck, torch.arange(ck.shape[0], device=device) - start_k[ck]), jk)
    return full, count, capped, count_k


def _farthest_of(dh: Tensor, cands: Tensor) -> Tensor:
    """Per row, the first of the atoms ``cands`` (-1 padding) farthest by ``dh`` (their distances, same shape),
    -1 where there is none."""
    valid = cands >= 0
    pos = torch.where(valid, dh, torch.full_like(dh, -1.0)).argmax(-1, keepdim=True)
    return torch.where(valid.any(-1), cands.gather(-1, pos).squeeze(-1), torch.full_like(pos.squeeze(-1), -1))


def _pm7_hbond_tables(z: List[int], x: Tensor, tables: Dict[str, Tensor], smooth: bool = False,
                      ids: Optional[List[int]] = None,
                      hydrogens: Optional[List[int]] = None) -> Optional[Dict[str, Tensor]]:
    """The candidate PM7 hydrogen bonds of the positions ``x`` as tables (``None`` if none): atoms ``A, H, B``
    ``(R, 3)``; per end (donor and acceptor side, second axis) the atoms ``center, r1, r2, r3`` ``(R, 2, 4)``
    (MOPAC's DH+ reference atoms), the flags ``tcs, tcs2, zero_t, one_t`` ``(R, 2, 4)`` and the shifts ``shift,
    shift2, tshift`` ``(R, 2, 3)``; the scale ``s_c`` and the O...O flag ``(R,)``. With ``smooth`` the rows are
    the configurations of :func:`_hb_smooth_tables`; ``ids`` and ``hydrogens`` as in :func:`_hbond_candidates`."""
    device = x.device
    D = distances(x)
    t = _hbond_candidates(z, x, D, 1.4, 8.0 if smooth else 7.0, [7, 8], ids, hydrogens)
    if t.shape[0] == 0:
        return None
    zz = torch.tensor(z, dtype=torch.long, device=device)
    rz = tables["hb_radius"].to(device)[zz]
    full, _, nbr, count = _bonded_lists(D, rz, 4)
    A, H, B = t[:, 0], t[:, 1], t[:, 2]
    # no shared neighbor other than the hydrogen
    na, nb = nbr[A], nbr[B]
    common = (na[:, :, None] == nb[:, None, :]) & (na[:, :, None] >= 0) & (na[:, :, None] != H[:, None, None])
    C = torch.stack([A, B], 1)                                                         # (R, 2)
    Hc = torch.stack([H, H], 1)
    L = nbr[C]                                                                         # (R, 2, 4)
    k = count[C]
    dh = D[Hc[..., None], L.clamp(min=0)]
    # the bonded atoms farthest from the hydrogen first (the first among equal distances)
    far = L.gather(-1, torch.argsort(torch.where(L >= 0, -dh, torch.full_like(dh, float("inf"))), stable=True))
    dhc = D[Hc, C]
    side = torch.where(dhc < rz[C] + rz[Hc], Hc, C)
    one = k == 1
    b1 = side
    if bool(one.any()):
        # one bond: the atom bonded to it farthest from the hydrogen
        second = full[L[..., 0].clamp(min=0)]
        b1 = _farthest_of(D[Hc[..., None], second.clamp(min=0)], second)
    many = k >= 3
    r1 = torch.where(many | (k == 2), far[..., 0], torch.where(one, L[..., 0], side))
    r2 = torch.where(many, far[..., 1], torch.where(
        k == 2, torch.where(L[..., 1] != far[..., 0], L[..., 1], L[..., 0]), torch.where(one, b1, side)))
    r3 = torch.where(many, far[..., 2], side)
    # an end without bonded atoms has no frame (its lone-pair angle is undefined): PM7 drops the bond
    keep = ~((na == B[:, None]).any(-1) | common.any(-1).any(-1)) & \
        (torch.minimum(torch.minimum(r1, r2), r3) >= 0).all(-1) & (r1 != C).all(-1)
    r = torch.stack([r1, r2, r3], -1)
    zero_t = dhc > D[Hc, r1]
    if smooth:
        return _hb_smooth_tables(z, zz, t, D, rz, L, k, full, keep, r, zero_t, tables)
    if not bool(keep.any()):
        return None
    rows = keep.nonzero().squeeze(-1)
    return _hb_assemble(zz, t, rows, r[rows], k[rows], zero_t[rows], tables)


def _hb_assemble(zz: Tensor, t: Tensor, rows: Tensor, r: Tensor, k: Tensor, zero_t: Tensor,
                 tables: Dict[str, Tensor]) -> Dict[str, Tensor]:
    """The tables of :func:`_pm7_hbond_tables` for the candidates ``rows`` of ``t`` with, per end, the reference
    atoms ``r1, r2, r3`` ``r``, the length ``k`` of the bonded list and the zero-torsion comparison ``zero_t``."""
    device = t.device
    ahb = t[rows]
    A, H, B = ahb[:, 0], ahb[:, 1], ahb[:, 2]
    C, Hc = torch.stack([A, B], 1), torch.stack([H, H], 1)
    r1, r2, r3 = r[..., 0], r[..., 1], r[..., 2]
    zc = zz[C]
    oxygen, nitrogen, one = zc == 8, zc == 7, k == 1
    tcs2 = oxygen & one
    zero = torch.zeros_like(k)
    # the kind of end, an index into the rows of the angles
    kind = torch.where(oxygen, torch.where(one, zero + 1, zero + 2),
                       torch.where(nitrogen, torch.where(k == 2, zero + 3, zero + 4), zero))
    scale = tables["hb_scale"].to(device)[zz]
    out: Dict[str, Tensor] = {
        "ahb": ahb, "atoms": torch.stack([C, r1, r2, r3], -1),
        "flags": torch.stack([kind == 4, tcs2, zero_t & tcs2, (r2 == r3) | (Hc == r3)], -1),
        "shifts": tables["hb_angles"].to(device)[kind],
        "s_c": 0.5 * (scale[A] + scale[B]), "oo": (zz[A] == 8) & (zz[B] == 8),
        "n_n": (zz[A] == 7).to(scale.dtype) + (zz[B] == 7).to(scale.dtype)}
    return out


def _hb_open(D: Tensor, rz: Tensor, zz: Tensor, t: Tensor, L: Tensor, k: Tensor, full: Tensor) -> Tensor:
    """Which candidates ``t`` have a choice of the smooth PM7 term inside its switch ``(T,)``: an atom pair of
    an end (or of the one neighbor of an end with one bond) within 0.10 Angstrom of its bonding radius, two
    neighbors of an end (``L``, ``k`` of them) within 0.05 Angstrom in their distances from the hydrogen, and for
    an end with one bond the two farthest atoms of its neighbor's list or (oxygen) the end and that neighbor."""
    rho = rz[:, None] + rz[None, :]
    edge = (rho - D).abs() < 0.1
    edge.fill_diagonal_(False)
    edge = edge.any(1)
    C = torch.stack([t[:, 0], t[:, 2]], 1)
    H = t[:, 1]
    out = edge[C]
    valid = L >= 0
    dh = D[H[:, None, None], L.clamp(min=0)]
    pair = valid[..., :, None] & valid[..., None, :] & \
        ~torch.eye(L.shape[-1], dtype=torch.bool, device=L.device)
    close = ((dh[..., :, None] - dh[..., None, :]).abs() < 0.05) & pair
    out = out | ((k >= 2) & close.any(-1).any(-1))
    one = k == 1
    if bool(one.any()):
        L0 = L[..., 0].clamp(min=0)
        second = full[L0]
        ds = torch.where(second >= 0, D[H[:, None, None], second.clamp(min=0)], torch.full_like(dh[..., :1], -1.0))
        tied = torch.zeros_like(one)
        if second.shape[-1] >= 2:
            top = ds.topk(2, -1).values
            tied = (top[..., 1] >= 0.0) & (top[..., 0] - top[..., 1] < 0.05)
        zero_t = (zz[C] == 8) & ((D[H[:, None], C] - D[H[:, None], L0]).abs() < 0.05)
        out = out | (one & (edge[L0] | tied | zero_t))
    return out.any(-1)


def _hb_near_lists(D: Tensor, rz: Tensor) -> List[List[int]]:
    """Per atom, the atoms within 0.10 Angstrom of their bonding radius or closer, in index order."""
    close = rz[:, None] + rz[None, :] - D > -0.1
    close.fill_diagonal_(False)
    out = _empty_lists(D.shape[0])
    for p in torch.jit.annotate(List[List[int]], close.nonzero().tolist()):
        out[p[0]].append(p[1])
    return out


def _hb_list(c: int, rz: List[float], D: Tensor, cache: Dict[int, List[float]], keys: Dict[int, int], bits: int,
             cap: int, near: List[List[int]]) -> List[int]:
    """The bonded list of atom ``c`` with the memberships of the open pairs ``keys`` set by ``bits``: at most
    ``cap`` atoms, the shortest (the higher index first among equal lengths); ``near`` from
    :func:`_hb_near_lists`."""
    row = _row(D, cache, c)
    n = len(row)
    members: List[int] = []
    for j in near[c]:
        key = min(c, j) * n + max(c, j)
        if key in keys:
            inside = (bits >> keys[key]) & 1 == 1
        else:
            inside = row[j] < rz[c] + rz[j]
        if inside:
            members.append(j)
    while len(members) > cap:
        worst = 0
        for i in range(1, len(members)):
            a, b = members[i], members[worst]
            if row[a] > row[b] or (row[a] == row[b] and a < b):
                worst = i
        members.pop(worst)
    return members


def _permutations(k: int) -> List[List[int]]:
    """All orders of ``0 .. k-1``."""
    out: List[List[int]] = [torch.jit.annotate(List[int], [])]
    for i in range(k):
        grown: List[List[int]] = []
        for p in out:
            for s in range(len(p) + 1):
                grown.append(p[:s] + [i] + p[s:])
        out = grown
    return out


def _hb_end(c: int, h: int, members: List[int], z: List[int], rz: List[float], D: Tensor,
            cache: Dict[int, List[float]], keys: Dict[int, int], bits: int,
            near: List[List[int]]) -> Tuple[List[List[int]], List[List[List[int]]]]:
    """The choices of the end ``c`` with the bonded list ``members``: per choice ``r1, r2, r3, k, zero_t`` and
    its switch factors (see :func:`_hb_configurations`)."""
    rowh = _row(D, cache, h)
    n = len(rowh)
    key = min(c, h) * n + max(c, h)
    near_h = ((bits >> keys[key]) & 1 == 1) if key in keys else rowh[c] < rz[c] + rz[h]
    side = h if near_h else c
    k = len(members)
    picks: List[List[int]] = []
    facs: List[List[List[int]]] = []
    if k >= 2:
        # the orders of the neighbors by distance from the hydrogen, the farthest first
        for perm in _permutations(k):
            f: List[List[int]] = []
            ok = True
            for u in range(k):
                for v in range(u + 1, k):
                    i, j = members[perm[u]], members[perm[v]]
                    gap = rowh[i] - rowh[j]
                    if gap <= -0.05:
                        ok = False
                    elif gap < 0.05:
                        f.append([1, h, i, h, j])
            if ok:
                picks.append([members[perm[0]], members[perm[1]], members[perm[2]] if k >= 3 else side, k])
                facs.append(f)
    elif k == 1:
        # the farthest atom from the hydrogen in the list of the one neighbor
        m = members[0]
        second = _hb_list(m, rz, D, cache, keys, bits, n, near)
        for j in second:
            fs: List[List[int]] = []
            ok = True
            for i in second:
                if i != j:
                    gap = rowh[j] - rowh[i]
                    if gap <= -0.05:
                        ok = False
                    elif gap < 0.05:
                        fs.append([1, h, j, h, i])
            if ok:
                picks.append([m, j, side, 1])
                facs.append(fs)
    else:
        picks.append([side, side, side, 0])
        facs.append(torch.jit.annotate(List[List[int]], []))
    out: List[List[int]] = []
    out_f: List[List[List[int]]] = []
    for i in range(len(picks)):
        p, fp = picks[i], facs[i]
        if z[c] != 8 or k != 1:
            out.append(p + [0])
            out_f.append(fp)
            continue
        # the zero-torsion flag of an oxygen end with one bond: the end farther from the hydrogen than r1
        gap = rowh[c] - rowh[p[0]]
        if gap > -0.05:
            out.append(p + [1])
            out_f.append(fp + [[1, h, c, h, p[0]]] if gap < 0.05 else fp)
        if gap < 0.05:
            out.append(p + [0])
            out_f.append(fp + [[1, h, p[0], h, c]] if gap > -0.05 else fp)
    return out, out_f


def _hb_configurations(a: int, h: int, b: int, z: List[int], rz: List[float], D: Tensor,
                       cache: Dict[int, List[float]],
                       near: List[List[int]]) -> Tuple[List[List[int]], List[List[List[int]]]]:
    """The configurations of the hydrogen bond ``a-h...b`` of the smooth PM7 term: per configuration ``r1, r2,
    r3, k, zero_t`` of each end and whether it is dropped (11 numbers), and its switch factors ``[kind, p, q,
    r, s]``, kind 1 for ``d(p, q) > d(r, s)`` (half-width 0.05 Angstrom), 2 for ``p, q`` within their bonding
    radius and 3 for not (half-width 0.10 Angstrom); ``near`` from :func:`_hb_near_lists`."""
    n = len(z)
    keys: Dict[int, int] = {}
    pairs: List[List[int]] = []
    for c in [a, b]:
        row = _row(D, cache, c)
        sure = 0
        for j in near[c]:
            if rz[c] + rz[j] - row[j] >= 0.1:
                sure += 1
        # the pairs of an end, and of its neighbors when it may have one bond
        shells = [c]
        if sure <= 1:
            shells = shells + near[c]
        for m in shells:
            rowm = _row(D, cache, m)
            for j in near[m]:
                key = min(m, j) * n + max(m, j)
                if rz[m] + rz[j] - rowm[j] < 0.1 and key not in keys:
                    keys[key] = len(pairs)
                    pairs.append([min(m, j), max(m, j)])
    if len(pairs) > 10:
        raise RuntimeError("more than 10 bonding radii in their switches around one hydrogen bond")
    rows: List[List[int]] = []
    factors: List[List[List[int]]] = []
    for bits in range(1 << len(pairs)):
        base: List[List[int]] = []
        for p in range(len(pairs)):
            base.append([2 if (bits >> p) & 1 == 1 else 3, pairs[p][0], pairs[p][1], pairs[p][0], pairs[p][1]])
        la = _hb_list(a, rz, D, cache, keys, bits, 4, near)
        lb = _hb_list(b, rz, D, cache, keys, bits, 4, near)
        dead = b in la
        for j in la:
            if j != h and j in lb:
                dead = True
        ea, fa = _hb_end(a, h, la, z, rz, D, cache, keys, bits, near)
        eb, fb = _hb_end(b, h, lb, z, rz, D, cache, keys, bits, near)
        for i in range(len(ea)):
            for j in range(len(eb)):
                frameless = ea[i][0] == a or eb[j][0] == b
                rows.append(ea[i] + eb[j] + [1 if dead or frameless else 0])
                factors.append(base + fa[i] + fb[j])
    return rows, factors


def _hb_factor_values(f: Tensor, rz: Tensor) -> Tuple[Tensor, Tensor]:
    """The atoms ``p, q, r, s`` and the values ``a1, a2, c, w`` of switch factors ``[kind, p, q, r, s]`` (see
    :func:`_hb_configurations`; kind 0 is one): the factor is ``S((a1 d(p, q) + a2 d(r, s) + c + w) / 2w)``."""
    kind, atoms = f[..., 0], f[..., 1:]
    rho = rz[atoms[..., 0]] + rz[atoms[..., 1]]
    one, nil = torch.ones_like(rho), torch.zeros_like(rho)
    a1 = torch.where(kind == 2, -one, torch.where(kind == 0, nil, one))
    a2 = torch.where(kind == 1, -one, nil)
    c = torch.where(kind == 2, rho, torch.where(kind == 3, -rho, torch.where(kind == 0, one, nil)))
    w = torch.where(kind == 1, one * 0.05, one * 0.1)
    return atoms, torch.stack([a1, a2, c, w], -1)


def _hb_smooth_tables(z: List[int], zz: Tensor, t: Tensor, D: Tensor, rz: Tensor, L: Tensor, k: Tensor,
                      full: Tensor, keep: Tensor, r: Tensor, zero_t: Tensor,
                      tables: Dict[str, Tensor]) -> Optional[Dict[str, Tensor]]:
    """The tables of the smooth PM7 term from the choices of PM7 for the candidates ``t`` (``keep``, the reference
    atoms ``r`` and ``zero_t``, from the bonded lists ``L`` of the ends, their lengths ``k`` and the uncapped
    lists ``full``): one row per candidate kept by PM7 without a choice inside its switch, and the configurations
    of :func:`_hb_configurations` of the others. Added to :func:`_hb_assemble`'s: the bond of each row ``bond``,
    whether it takes part ``live`` and its switch factors ``fac_atoms`` ``(R, K, 4)``, ``fac_values``."""
    device = t.device
    opened = _hb_open(D, rz, zz, t, L, k, full)
    rows = (keep & ~opened).nonzero().squeeze(-1)
    rr, kk, zt = r[rows], k[rows], zero_t[rows]
    live = torch.ones_like(rows, dtype=torch.bool)
    tl = torch.jit.annotate(List[List[int]], t.tolist())
    rzl = torch.jit.annotate(List[float], rz.tolist())
    cache: Dict[int, List[float]] = {}
    bonds: List[int] = []
    configs: List[List[int]] = []
    factors: List[List[List[int]]] = []
    open_rows = torch.jit.annotate(List[int], opened.nonzero().squeeze(-1).tolist())
    near = _hb_near_lists(D, rz) if len(open_rows) > 0 else _empty_lists(0)
    for u in open_rows:
        cfg, fac = _hb_configurations(tl[u][0], tl[u][1], tl[u][2], z, rzl, D, cache, near)
        # a bond without a configuration that takes part has no energy
        takes_part = False
        for c in cfg:
            takes_part = takes_part or c[10] == 0
        if not takes_part:
            continue
        for i in range(len(cfg)):
            bonds.append(u)
            configs.append(cfg[i])
            factors.append(fac[i])
    width = 0
    for f in factors:
        width = max(width, len(f))
    A, H = t[rows, 0], t[rows, 1]
    fac_int = torch.stack([torch.zeros_like(A), A, H, A, H], -1)[:, None, :].expand(rows.shape[0], width, 5)
    if len(bonds) > 0:
        flat: List[List[int]] = []
        for i in range(len(bonds)):
            u = bonds[i]
            unit = [0, tl[u][0], tl[u][1], tl[u][0], tl[u][1]]
            for j in range(width):
                flat.append(factors[i][j] if j < len(factors[i]) else unit)
        cfg_t = torch.tensor(configs, dtype=torch.long, device=device)
        rows = torch.cat([rows, torch.tensor(bonds, dtype=torch.long, device=device)])
        rr = torch.cat([rr, torch.stack([cfg_t[:, 0:3], cfg_t[:, 5:8]], 1)])
        kk = torch.cat([kk, torch.stack([cfg_t[:, 3], cfg_t[:, 8]], 1)])
        zt = torch.cat([zt, torch.stack([cfg_t[:, 4], cfg_t[:, 9]], 1) == 1])
        live = torch.cat([live, cfg_t[:, 10] == 0])
        fac_int = torch.cat([fac_int, torch.tensor(flat, dtype=torch.long, device=device).view(len(bonds), width, 5)])
    if rows.shape[0] == 0:
        return None
    out = _hb_assemble(zz, t, rows, rr, kk, zt, tables)
    # the bonds numbered from 0
    used = torch.zeros(t.shape[0], dtype=torch.long, device=device)
    used[rows] = 1
    out["bond"] = (torch.cumsum(used, 0) - 1)[rows]
    out["live"] = live
    out["fac_atoms"], out["fac_values"] = _hb_factor_values(fac_int, rz)
    return out


def _hb_step(ops: TorchOps, x: Tensor) -> Tensor:
    """The quintic smoothstep ``S(x)``: 0 below 0, ``10x^3 - 15x^4 + 6x^5`` between, 1 above 1 (``C^2``)."""
    t = ops.clamp(x, 0.0, 1.0)
    return t * t * t * (10.0 + t * (6.0 * t - 15.0))


def _hb_weights(ops: TorchOps, pos: Tensor, fa: Tensor, fv: Tensor) -> Tensor:
    """The weights of configurations ``(R,)``: the products of their switch factors (see
    :func:`_hb_factor_values`)."""
    d1 = ops.norm(ops.take(pos, fa[..., 0]) - ops.take(pos, fa[..., 1]))
    d2 = ops.norm(ops.take(pos, fa[..., 2]) - ops.take(pos, fa[..., 3]))
    w = fv[..., 3]
    f = _hb_step(ops, (fv[..., 0] * d1 + fv[..., 1] * d2 + fv[..., 2] + w) / (2.0 * w))
    out = f[:, 0]
    for i in range(1, fa.shape[1]):
        out = out * f[:, i]
    return out


def _hb_soft_abs(ops: TorchOps, y: Tensor, d: float) -> Tensor:
    """``|y|`` with a C2 rounding below ``d``: ``d P(y^2 / d^2)``, ``P(q) = 15/8 q - 5/4 q^2 + 3/8 q^3``, an even
    polynomial (0 at 0, curvature 3.75 / d) that meets ``|y|`` with two derivatives at ``|y| = d``."""
    q = y * y / (d * d)
    return ops.where(ops.value(q) < 1.0, d * q * (15.0 / 8.0 - q * (5.0 / 4.0 - q * (3.0 / 8.0))), ops.abs(y))


def _hb_soft_norm(ops: TorchOps, v: Tensor, d: float) -> Tensor:
    """The length of the vectors ``v`` with the rounding of :func:`_hb_soft_abs` (smooth at ``v = 0``)."""
    vv = ops.sum(v * v)
    q = vv / (d * d)
    return ops.where(ops.value(q) < 1.0, d * q * (15.0 / 8.0 - q * (5.0 / 4.0 - q * (3.0 / 8.0))),
                     ops.sqrt(ops.clamp(vv, d * d)))


def _hb_torsion(ops: TorchOps, pos: Tensor, i: Tensor, j: Tensor, k: Tensor,
                l: Tensor) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """Dihedrals ``i-j-k-l`` in ``(-pi, pi]`` (no rounding to 0 near 0), whether they are degenerate (a projection
    of ``i`` or ``l`` perpendicular to the ``j-k`` axis shorter than 1e-6 Angstrom), the lever weights
    ``S(rho_i / 0.1) S(rho_l / 0.1)`` of the two projections' lengths (Angstrom), and the projection of ``l``."""
    pj, pk = ops.take(pos, j), ops.take(pos, k)
    b0, b1, b2 = ops.take(pos, i) - pj, pk - pj, ops.take(pos, l) - pk
    axis = b1 / ops.norm(b1)[..., None]
    v = b0 - ops.sum(b0 * axis)[..., None] * axis
    w = b2 - ops.sum(b2 * axis)[..., None] * axis
    vv, ww = ops.sum(v * v), ops.sum(w * w)
    flat = (ops.value(vv) < 1e-12) | (ops.value(ww) < 1e-12)
    x = ops.sum(v * w)
    y = ops.sum(ops.cross(axis, v) * w)
    phi = ops.atan2(ops.where(flat, 0.0, y), ops.where(flat, 1.0, x))
    lam = _hb_step(ops, ops.sqrt(ops.clamp(vv, 1e-300)) / 0.1) * _hb_step(ops, ops.sqrt(ops.clamp(ww, 1e-300)) / 0.1)
    return phi, flat, lam, w


def _hb_torsion_factors(ops: TorchOps, s: Tensor, tp: Tensor, abs_sin_s: Tensor,
                        wp: Tensor) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """The torsion factors of the ends at the reflected torsions ``tp``: the soft maximum of the two lone-pair
    alternatives (ends without the tcs flag) and its soft magnitude (their acceptors), and for tcs ends the
    blend by ``wp`` of the alternatives (donors) and of their soft magnitudes (acceptors)."""
    minus, plus = ops.cos(ops.wrap(s - tp)), ops.cos(ops.wrap(-s - tp))
    other = 0.5 * (minus + plus) + abs_sin_s * _hb_soft_abs(ops, ops.sin(tp), 0.1)
    donor = wp * plus + (1.0 - wp) * minus
    acceptor = wp * _hb_soft_abs(ops, plus, 0.1) + (1.0 - wp) * _hb_soft_abs(ops, minus, 0.1)
    return other, _hb_soft_abs(ops, other, 0.1), donor, acceptor


def _hb_smooth_torsion(ops: TorchOps, pos: Tensor, center: Tensor, r1: Tensor, r2: Tensor, r3: Tensor, Hc: Tensor,
                       flags: Tensor, shifts: Tensor, last: Tensor) -> Tuple[Tensor, Tensor]:
    """The lone-pair factors ``c2`` and torsion factors ``tcos`` ``(R, 2)`` of the ends with smooth torsions (see
    :func:`pm7_hbond`): every absolute value and sign test of PM7's form rounded within 0.1 (rad or sine), no
    rounding of dihedrals to 0, the dihedral-dependent values blended toward their values for a degenerate
    dihedral as an outer atom approaches the axis (within 0.1 Angstrom), and the sine of the angle at the end from
    the rounded distance of the hydrogen from the axis."""
    pi = 3.141592653589793
    deg = pi / 180.0
    tcs, tcs2, zero_t, one_t = flags[..., 0], flags[..., 1], flags[..., 2], flags[..., 3]
    shift, shift2, tshift = shifts[..., 0], shifts[..., 1], shifts[..., 2]
    tau, flat1, lam1, _ = _hb_torsion(ops, pos, r2, r1, center, r3)
    t, flat2, lam2, rho_h = _hb_torsion(ops, pos, r2, r1, center, Hc)
    # the magnitude of tc (rounded at 0 and pi) and the weight of PM7's "plus" alternative for tcs ends
    tc = ops.reflect(tau)
    abs_tc = ops.where(ops.vabs(ops.value(tc)) <= 0.5 * pi, _hb_soft_abs(ops, tc, 0.1),
                       pi - _hb_soft_abs(ops, tau, 0.1))
    abs_tc = ops.where(flat1, pi, lam1 * abs_tc + (1.0 - lam1) * pi)
    wp = _hb_step(ops, (ops.sin(tc) + 0.1) / 0.2)
    wp = ops.where(flat1, 1.0, lam1 * wp + (1.0 - lam1))
    tcd = abs_tc / deg
    s = ops.where(tcs, tshift + ((54.74 - tcd) / 54.74 * 35.26) * deg, tshift)
    shift = ops.where(tcs, shift - ((54.74 - tcd) / 54.74 * 19.48) * deg, shift)
    shift2 = ops.where(tcs, shift, shift2)
    # c2: the larger of the two lone-pair cosines, as their mean and half their difference
    cos_a = ops.cos_angle(pos, r1, center, Hc)
    sin_a = _hb_soft_norm(ops, rho_h, 0.1) / ops.norm(ops.take(pos, Hc) - ops.take(pos, center))
    mid, half = 0.5 * (shift + shift2), 0.5 * (shift - shift2)
    c2 = 0.5 * ((ops.cos(shift) + ops.cos(shift2)) * cos_a + (ops.sin(shift) + ops.sin(shift2)) * sin_a) \
        + ops.abs(ops.sin(half)) * _hb_soft_abs(ops, sin_a * ops.cos(mid) - cos_a * ops.sin(mid), 0.1)
    # the torsion factors at the torsion and at a degenerate one (t = 0), blended by the lever weight
    flip = ~tcs2 | (ops.vabs(ops.value(t)) / deg > 90.0)
    tp = ops.where(flip, ops.reflect(t), t)
    tp0 = 0.0 * tp + ops.vwhere(tcs2, 0.0 * tshift, 0.0 * tshift + pi)
    abs_sin_s = ops.abs(ops.sin(s))
    at_t = _hb_torsion_factors(ops, s, tp, abs_sin_s, wp)
    at_0 = _hb_torsion_factors(ops, s, tp0, abs_sin_s, wp)
    other = ops.where(flat2, at_0[0], lam2 * at_t[0] + (1.0 - lam2) * at_0[0])
    other_acc = ops.where(flat2, at_0[1], lam2 * at_t[1] + (1.0 - lam2) * at_0[1])
    donor = ops.where(flat2, at_0[2], lam2 * at_t[2] + (1.0 - lam2) * at_0[2])
    acceptor = ops.where(flat2, at_0[3], lam2 * at_t[3] + (1.0 - lam2) * at_0[3])
    tcos = ops.where(tcs, ops.where(last, acceptor, donor), ops.where(last, other_acc, other))
    tcos = ops.where(zero_t, 0.0, tcos)
    tcos = ops.where(one_t, 1.0, tcos)
    return c2, tcos


def pm7_hbond_energy(ops: TorchOps, z: List[int], pos: Tensor, tables: Dict[str, Tensor],
                     constants: Optional[List[float]] = None, smooth: bool = False,
                     torsion: bool = False, ids: Optional[List[int]] = None,
                     hydrogens: Optional[List[int]] = None) -> Optional[Tensor]:
    """The PM7 hydrogen-bond energies per atom (a term of :func:`~.tape.host_term`; ``None`` without bonds),
    with the ``constants`` of :data:`HBOND` when given; ``smooth``, ``torsion``, ``ids`` and ``hydrogens`` as in
    :func:`pm7_hbond`."""
    deg = math.pi / 180.0
    x = ops.host(pos)
    t = _pm7_hbond_tables(z, x, tables, smooth, ids, hydrogens) if torch.jit.is_scripting() \
        else _host_tables(0, z, x, ops.host_arrays, smooth, ids, hydrogens)
    if t is None:
        return None
    ahb, atoms, flags = ops.array(t["ahb"], pos), ops.array(t["atoms"], pos), ops.array(t["flags"], pos)
    shifts, s_c, oo = ops.array(t["shifts"], pos), ops.array(t["s_c"], pos), ops.array(t["oo"], pos)
    n_n = ops.array(t["n_n"], pos)
    share: Optional[Tensor] = None
    if smooth:
        # each configuration's share of its bond: its weight over the sum of the bond's weights
        bond, fa = ops.array(t["bond"], pos), ops.array(t["fac_atoms"], pos)
        if fa.shape[1] > 0:
            w = _hb_weights(ops, pos, fa, ops.array(t["fac_values"], pos))
            share = w / ops.take(ops.index_add(int(bond.max()) + 1, bond, w), bond)
        live = ops.nonzero(ops.array(t["live"], pos))
        ahb, atoms, flags, shifts = ahb[live], atoms[live], flags[live], shifts[live]
        s_c, oo, n_n = s_c[live], oo[live], n_n[live]
        if share is not None:
            share = ops.take(share, live)
    oo_energy = 2.5
    if constants is not None:
        s_c = 0.5 * (constants[0] * n_n + constants[1] * (2.0 - n_n))
        oo_energy = constants[2]
    last = ops.bools([False, True], pos)
    A, H, B = ahb[:, 0], ahb[:, 1], ahb[:, 2]
    cos_hb = -ops.cos_angle(pos, A, H, B)
    keep = ops.value(cos_hb) > 0.0
    center, r1, r2, r3 = atoms[..., 0], atoms[..., 1], atoms[..., 2], atoms[..., 3]           # (R, 2)
    Hc = H[:, None] + 0 * center
    if torsion:
        c2, tcos = _hb_smooth_torsion(ops, pos, center, r1, r2, r3, Hc, flags, shifts, last)
        keep = keep & (ops.value(c2) > 0.0).all(-1) & (ops.value(tcos)[:, 0] >= 0.0)
    else:
        tcs, tcs2, zero_t, one_t = flags[..., 0], flags[..., 1], flags[..., 2], flags[..., 3]
        shift, shift2, tshift = shifts[..., 0], shifts[..., 1], shifts[..., 2]
        # the dihedrals r2-r1-center-r3 and r2-r1-center-H together
        two = 0 * r3[..., None] + ops.longs([0, 0], pos)
        last_atom = ops.vwhere(ops.bools([True, False], pos), r3[..., None] + 0 * two, Hc[..., None] + 0 * two)
        both = ops.dihedral(pos, r2[..., None] + two, r1[..., None] + two, center[..., None] + two, last_atom)
        tc = ops.reflect(ops.wrap(both[..., 0]))
        check = ops.vwhere(tcs, ops.value(tc), 0.0 * ops.value(tc))
        tcd = ops.abs(tc) / deg
        tshift = ops.where(tcs, tshift + ((54.74 - tcd) / 54.74 * 35.26) * deg, tshift)
        shift = ops.where(tcs, shift - ((54.74 - tcd) / 54.74 * 19.48) * deg, shift)
        shift2 = ops.where(tcs, shift, shift2)
        ang2 = ops.angle(pos, r1, center, Hc)
        c2 = ops.maximum(ops.cos(shift - ang2), ops.cos(shift2 - ang2))
        keep = keep & (ops.value(c2) > 0.0).all(-1)
        tcorr = ops.wrap(both[..., 1])
        flip = ~tcs2 | (ops.vabs(ops.value(tcorr)) / deg > 90.0)
        tcorr = ops.where(flip, ops.reflect(tcorr), tcorr)
        minus, plus = ops.cos(ops.wrap(tshift - tcorr)), ops.cos(ops.wrap(-tshift - tcorr))
        tcos = ops.where(check < 0, minus, ops.where(check > 0, plus, ops.maximum(minus, plus)))
        tcos = ops.where(zero_t, 0.0, tcos)
        tcos = ops.where(one_t, 1.0, tcos)
        # the acceptor side takes the magnitude, the donor side must not be negative
        keep = keep & (ops.value(tcos)[:, 0] >= 0.0)
        tcos = ops.where(last, ops.abs(tcos), tcos)
    hartree_kcal = 27.211386245988 * 23.060547830619029
    pa, ph, pb = ops.take(pos, A), ops.take(pos, H), ops.take(pos, B)
    ha, hb = ops.norm(ph - pa), ops.norm(ph - pb)
    xc = ops.minimum(ha, hb)
    asym = 1.0 - 1.0 / (1.0 + ops.exp(-60.0 * (xc / 1.2 - 1.0)))
    if smooth:
        on = _hb_step(ops, (ops.abs(ha - hb) - 0.45) / 0.1)
        damping = on * asym + (1.0 - on)
    else:
        damping = ops.where(ops.vabs(ops.value(ha) - ops.value(hb)) > 0.5, asym, 1.0)
    rab = ops.norm(pa - pb)
    damping = damping / (1.0 + ops.exp(-100.0 * (rab / 2.4 - 1.0)))
    damping = damping * (1.0 - 1.0 / (1.0 + ops.exp(-10.0 * (rab / 7.0 - 1.0))))
    prod = c2[:, 0] * tcos[:, 0] * c2[:, 1] * tcos[:, 1]
    cos2 = cos_hb * cos_hb
    e = s_c / (rab * rab) * cos2 * (1.0 - (1.0 - prod) * (1.0 - prod)) * hartree_kcal * damping
    if smooth:
        x_oo = rab - 2.67
        on = _hb_step(ops, (x_oo + 0.05) / 0.1)
        g_oo = on * ops.exp(-80.0 * (x_oo * x_oo)) + (1.0 - on)
    else:
        short = ops.clamp(rab - 2.67, 0.0)
        g_oo = ops.exp(-80.0 * (short * short))
    e = e - ops.where(oo, oo_energy * g_oo * (cos2 * cos2), 0.0)
    if smooth:
        # the search ends at 8 Angstrom, where the energy has gone to zero from 7 Angstrom on
        e = e * (1.0 - _hb_step(ops, rab - 7.0))
        if share is not None:
            e = e * share
    # only the bonds that take part enter the sum (and its derivatives)
    kept = ops.nonzero(keep)
    if len(kept) == 0:
        return None
    return ops.index_add(len(z), H[kept], e[kept])


def pm7_hbond(z: List[int], pos: Tensor, tables: Dict[str, Tensor], constants: Optional[Tensor] = None,
              smooth: bool = False, torsion: bool = False, ids: Optional[List[int]] = None,
              hydrogens: Optional[List[int]] = None) -> Tensor:
    """PM7 hydrogen-bond correction, per hydrogen atom (kcal/mol).

    The third-generation correction of Korth (J. Chem. Theory Comput. 6, 3808,
    2010) with the PM7 scales and damping (Stewart 2013): for every
    X-H...Y (X, Y = N, O) found by distance (X-H < 1.4, X...Y < 7 Angstrom)
    and angle,

        E = s / R_XY^2 cos^2(theta) [1 - (1 - c_X t_X c_Y t_Y)^2] f_damp

    with ``theta`` the deviation of X-H...Y from linearity and ``c``, ``t``
    the cosines of the deviations of the lone-pair angle and torsion on each
    side from their hybridization targets, plus an extra short-range O...O
    term. The groups and reference atoms are chosen on the detached geometry;
    the energies of all hydrogen bonds are evaluated together (on the host, see
    :func:`~.tape.host_term`). ``constants`` (see :data:`HBOND`) replace the
    scales of the ends and the energy of the O...O term, differentiably when
    they require gradients.

    ``smooth`` removes the term's jumps and kinks with switches that leave
    every value outside them unchanged: the search reaches 8 Angstrom and the
    energy goes to zero from 7 to 8 Angstrom; the O...O term starts within
    0.05 Angstrom of 2.67 Angstrom and the damping branch within 0.05
    Angstrom of its 0.5 Angstrom test; and where a choice of reference atoms
    compares two distances within 0.05 Angstrom (0.10 Angstrom for an atom
    pair against its bonding radius), the energy is the weighted mean over
    the choices, with weights that are products of switches.
    All switches are the quintic smoothstep (continuous second derivatives).

    ``torsion`` makes the lone-pair and torsion factors smooth as well: each
    absolute value and sign test in them is rounded within 0.1 (radians, or
    the sine), dihedrals are used as computed (not set to zero near zero),
    the values that depend on a dihedral go over to those of a degenerate
    dihedral as one of its outer atoms comes within 0.1 Angstrom of the axis,
    and the sine of the lone-pair angle uses the hydrogen's distance from the
    axis, rounded within 0.1 Angstrom. The energy is unchanged outside these
    windows and at exactly planar or linear arrangements.

    ``ids`` (for the images of a periodic cell: the atom of the cell that each atom is or images) keeps the bonds
    whose acceptor is the image of its atom nearest to the donor, so none joins two images of one atom.

    ``hydrogens`` (atom indices) keeps the search to the bonds of those hydrogens: they get the energies of the
    full search, every other atom none.
    """
    if torch.jit.is_scripting():
        c: Optional[List[float]] = None
        if constants is not None:
            c = [float(constants[0]), float(constants[1]), float(constants[2])]
        e = pm7_hbond_energy(TorchOps(), z, pos, tables, c, smooth, torsion, ids, hydrogens)
        return e if e is not None else pos.new_zeros(len(z))
    if constants is None:
        return _on_host(0, z, pos, tables, None, smooth, torsion, ids, hydrogens)
    return _host_hbond(z, pos, tables, constants, smooth, torsion, ids, hydrogens)


@torch.jit.unused
def _host_hbond(z: List[int], pos: Tensor, tables: Dict[str, Tensor], constants: Tensor,
                smooth: bool = False, torsion: bool = False, ids: Optional[List[int]] = None,
                hydrogens: Optional[List[int]] = None) -> Tensor:
    """:func:`pm7_hbond` with ``constants`` on the host tape."""
    if not constants.requires_grad:
        return _on_host(0, z, pos, tables, constants.tolist(), smooth, torsion, ids, hydrogens)
    # the energy is linear in the constants: one evaluation per constant at unit value
    unit = [_on_host(0, z, pos, tables, [1.0 if j == i else 0.0 for j in range(3)], smooth, torsion, ids,
                     hydrogens) for i in range(3)]
    c = constants.to(pos.dtype)
    return c[0] * unit[0] + c[1] * unit[1] + c[2] * unit[2]


@torch.jit.unused
def _on_host(kind: int, z: List[int], pos: Tensor, tables: Dict[str, Tensor],
             constants: Optional[List[float]] = None, smooth: bool = False, torsion: bool = False,
             ids: Optional[List[int]] = None, hydrogens: Optional[List[int]] = None) -> Tensor:
    """A term on the host tape (see :func:`~.tape.host_term`): 0 PM7 hydrogen bonds (with ``constants``, smooth
    or not, smooth torsions or not), 1 H4, 2 H-H repulsion; ``ids`` and ``hydrogens`` as in :func:`pm7_hbond`."""
    if kind == 0:
        return host_term(lambda ops, p: pm7_hbond_energy(ops, z, p, tables, constants, smooth, torsion, ids,
                                                         hydrogens), pos)
    if kind == 1:
        return host_term(lambda ops, p: h4_energy(ops, z, p, tables, ids, hydrogens), pos)
    return host_term(lambda ops, p: hh_energy(ops, z, p), pos)


def _horner(x: Tensor, coefficients: List[float]) -> Tensor:
    """``sum_k c_k x^k`` for the coefficients from the highest power down (Horner's scheme)."""
    out = coefficients[0] * x + coefficients[1]
    for c in coefficients[2:]:
        out = out * x + c
    return out


def _smoothstep7(x: Tensor) -> Tensor:
    x2 = x * x
    return x2 * x2 * _horner(x, [-20.0, 70.0, -84.0, 35.0])


def _h4_tables(z: List[int], x: Tensor, tables: Dict[str, Tensor], ids: Optional[List[int]] = None,
               hydrogens: Optional[List[int]] = None) -> Optional[Dict[str, Tensor]]:
    """The candidate H4 hydrogen bonds of the positions ``x`` as tables (``None`` if none): per bond the atoms
    ``A, B, H, donor, acceptor, C, O2`` (``tab``, the carboxylate carbon and its other oxygen -1 where none),
    the scale ``c`` and the group masks; and the atom pairs of the smooth bond counts (``pa``, ``pb``, their
    radius sums ``lo``, whether within them ``inner``, whether ``pb`` is a hydrogen ``b_h``); ``ids`` and
    ``hydrogens`` as in :func:`_hbond_candidates`."""
    device = x.device
    D = distances(x)
    triples = _hbond_triples(z, x, D, 1.15, 5.5, [7, 8, 16], ids, hydrogens)
    if len(triples) == 0:
        return None
    zz = torch.tensor(z, dtype=torch.long, device=device)
    cov = tables["covalent"].to(device)[zz]
    r0 = cov[:, None] + cov[None, :]
    some = (D > 0.0) & (D < 1.6 * r0)
    some.fill_diagonal_(False)
    ab = some.nonzero()
    a, b = ab[:, 0], ab[:, 1]
    cache: Dict[int, List[float]] = {}
    rows: List[List[int]] = []
    for t in triples:
        i0, h, k0 = t[0], t[1], t[2]
        a_, b_ = k0, i0           # the order of the reference implementation's arguments
        dh = _row(D, cache, h)
        d, acc = (a_, b_) if dh[a_] < dh[b_] else (b_, a_)
        cc = o2 = -1
        if z[acc] == 8:
            # the carbon nearest the acceptor oxygen among its neighbors, and that carbon's other nearest
            # oxygen (the lowest index among equal distances)
            best = 0.0
            da = _row(D, cache, acc)
            for m in torch.jit.annotate(List[int], some[acc].nonzero().squeeze(-1).tolist()):
                if z[m] == 6 and (cc < 0 or da[m] < best):
                    cc, best = m, da[m]
            if cc >= 0:
                dc = _row(D, cache, cc)
                for m in torch.jit.annotate(List[int], some[cc].nonzero().squeeze(-1).tolist()):
                    if m != acc and z[m] == 8 and (o2 < 0 or dc[m] < best):
                        o2, best = m, dc[m]
        rows.append([a_, b_, h, d, acc, cc, o2])
    tab = torch.tensor(rows, dtype=torch.long, device=device)
    carbox = (zz[tab[:, 4]] == 8) & (tab[:, 5] >= 0) & (tab[:, 6] >= 0)
    out: Dict[str, Tensor] = {
        "tab": tab,
        "c": _exact([0.0, 2.32, 3.10, 1.07, 2.01], device, x.dtype)[
            torch.tensor([_h4_code(z[r[3]], z[r[4]]) for r in rows], dtype=torch.long, device=device)],
        "water": (zz[tab[:, 3]] == 8) & (zz[tab[:, 4]] == 8), "ammonium": zz[tab[:, 3]] == 7, "carbox": carbox,
        "cc_safe": torch.where(carbox, tab[:, 5], tab[:, 4]), "o2_safe": torch.where(carbox, tab[:, 6], tab[:, 4]),
        "pa": a, "pb": b, "lo": r0[a, b], "inner": D[a, b] <= r0[a, b], "b_h": zz[b] == 1}
    return out


def _np_h4_tables(z: Sequence[int], x: np.ndarray, ids=None, hydrogens=None):
    """:func:`_h4_tables` on the host (NumPy), the form of an eager model."""
    D = _distances(x)
    triples = _np_hbond_triples(z, x, D, 1.15, 5.5, heavy=(7, 8, 16), ids=ids, hydrogens=hydrogens).tolist()
    if not triples:
        return None
    cov = np.array([el.COVALENT_RADIUS[v] or 0.0 for v in z], dtype=x.dtype)
    r0 = cov[:, None] + cov[None, :]
    some = (D > 0.0) & (D < 1.6 * r0)
    np.fill_diagonal(some, False)
    a, b = np.nonzero(some)
    rows = []
    for (i0, h, k0) in triples:
        a_, b_ = k0, i0           # the order of the reference implementation's arguments
        d, acc = (a_, b_) if D[a_, h] < D[b_, h] else (b_, a_)
        cc = o2 = -1
        if z[acc] == 8:
            cands = [m for m in np.nonzero(some[acc])[0] if z[m] == 6]
            if cands:
                cc = int(min(cands, key=lambda m: (D[acc, m], m)))
                oxy = [m for m in np.nonzero(some[cc])[0] if m != acc and z[m] == 8]
                if oxy:
                    o2 = int(min(oxy, key=lambda m: (D[cc, m], m)))
        rows.append((a_, b_, h, d, acc, cc, o2))
    tab = np.array(rows, dtype=np.int64)
    zz = np.asarray(z)
    carbox = (zz[tab[:, 4]] == 8) & (tab[:, 5] >= 0) & (tab[:, 6] >= 0)
    return dict(tab=tab, c=np.array([_h4_scale(z[r[3]], z[r[4]]) for r in rows], dtype=x.dtype),
                water=(zz[tab[:, 3]] == 8) & (zz[tab[:, 4]] == 8), ammonium=zz[tab[:, 3]] == 7, carbox=carbox,
                cc_safe=np.where(carbox, tab[:, 5], tab[:, 4]), o2_safe=np.where(carbox, tab[:, 6], tab[:, 4]),
                pa=a, pb=b, lo=r0[a, b], inner=D[a, b] <= r0[a, b], b_h=zz[b] == 1)


@torch.jit.unused
def _host_tables(kind: int, z: List[int], x: Tensor, numpy_out: bool, smooth: bool = False,
                 ids: Optional[List[int]] = None,
                 hydrogens: Optional[List[int]] = None) -> Optional[Dict[str, Tensor]]:
    """The tables of a hydrogen-bond term (0 PM7, 1 H4) from the host (NumPy) topology searches, the form of an
    eager model: NumPy arrays for the tape (``numpy_out``), else tensors on the device of ``x``. The tape's
    search is handed, by atoms and exact positions, to the PyTorch form of the same evaluation's second
    derivatives (taken once). ``smooth`` selects the smooth PM7 tables; ``ids`` and ``hydrogens`` as in
    :func:`_hbond_candidates`."""
    xn = _host(x)
    key = (kind, smooth, tuple(z), None if ids is None else tuple(ids),
           None if hydrogens is None else tuple(hydrogens), xn.tobytes())
    t = None if numpy_out else _TABLE_CACHE.pop(key, None)
    if t is None:
        t = _np_pm7_hbond_tables(list(z), xn, smooth, ids, hydrogens) if kind == 0 \
            else _np_h4_tables(list(z), xn, ids, hydrogens)
    if numpy_out:
        _TABLE_CACHE[key] = t
        while len(_TABLE_CACHE) > _TABLE_CACHE_SIZE:
            _TABLE_CACHE.pop(next(iter(_TABLE_CACHE)))
    if t is None or numpy_out:
        return t
    return {k: torch.from_numpy(np.ascontiguousarray(v)).to(x.device) for k, v in t.items()}


_TABLE_CACHE: Dict[tuple, Optional[dict]] = {}
#: Searches kept for the second derivatives: one per group of a periodic cell's atoms, each taken once.
_TABLE_CACHE_SIZE = 256


def _h4_code(zd: int, za: int) -> int:
    """The H4 scale of a donor and acceptor element as an index into (0, 2.32, 3.10, 1.07, 2.01)."""
    if zd == 8 and za == 8:
        return 1
    if zd == 8 and za == 7:
        return 2
    if zd == 7 and za == 8:
        return 3
    if zd == 7 and za == 7:
        return 4
    return 0


def _h4_scale(zd: int, za: int) -> float:
    if zd == 8 and za == 8:
        return 2.32
    if zd == 8 and za == 7:
        return 3.10
    if zd == 7 and za == 8:
        return 1.07
    if zd == 7 and za == 7:
        return 2.01
    return 0.0


def h4_energy(ops: TorchOps, z: List[int], pos: Tensor, tables: Dict[str, Tensor],
              ids: Optional[List[int]] = None, hydrogens: Optional[List[int]] = None) -> Optional[Tensor]:
    """The H4 hydrogen-bond energies per atom (a term of :func:`~.tape.host_term`; ``None`` without bonds);
    ``ids`` and ``hydrogens`` as in :func:`pm7_hbond`."""
    x = ops.host(pos)
    t = _h4_tables(z, x, tables, ids, hydrogens) if torch.jit.is_scripting() \
        else _host_tables(1, z, x, ops.host_arrays, False, ids, hydrogens)
    if t is None:
        return None
    # smooth bond counts per atom: all neighbors, hydrogens and the others (a neighbor counts 1 within the sum
    # of the covalent radii r0, 0 beyond 1.6 r0, 1 - S7((r - r0) / (0.6 r0)) between)
    have_counts = t["pa"].shape[0] > 0
    cv = hyd = oth = t["lo"]                 # (typed placeholders, set below where there are pairs)
    if have_counts:
        ia, ib = ops.array(t["pa"], pos), ops.array(t["pb"], pos)
        r = ops.norm(ops.take(pos, ia) - ops.take(pos, ib))
        lo = ops.array(t["lo"], pos)
        v = ops.where(ops.array(t["inner"], pos), 1.0, 1.0 - _smoothstep7((r - lo) / (0.6 * lo)))
        cv = ops.index_add(len(z), ia, v)
        hyd = ops.index_add(len(z), ia, ops.where(ops.array(t["b_h"], pos), v, 0.0))
        oth = cv - hyd
    tab = t["tab"]
    A, B, H, Dn, Ac = (ops.array(tab[:, 0], pos), ops.array(tab[:, 1], pos), ops.array(tab[:, 2], pos),
                       ops.array(tab[:, 3], pos), ops.array(tab[:, 4], pos))
    c = ops.array(t["c"], pos)
    ph = ops.take(pos, H)
    rda = ops.norm(ops.take(pos, A) - ops.take(pos, B))
    rdh, rah = ops.norm(ops.take(pos, Dn) - ph), ops.norm(ops.take(pos, Ac) - ph)
    ang = math.pi - ops.angle(pos, A, H, B)
    e_rad = _horner(rda, [-0.00303407407407313510, 0.07357629629627092382, -0.70087111111082800452,
                          3.25309629629461749545, -7.20687407406838786983, 5.31754666665572184314,
                          3.40736000001102778967, -4.68512000000450434811])
    s_ang = _smoothstep7(ang / (math.pi / 2.0))
    e_ang = 1.0 - s_ang * s_ang
    far = ops.value(rdh) > 1.15
    sw = ops.where(far, (rdh - 1.15) / (0.5 * rdh + 0.5 * rah - 1.15), 0.0)
    e_sw = ops.where(far, 1.0 - _smoothstep7(sw), 1.0)
    e = c * e_rad * e_ang * e_sw
    if have_counts:
        # water donors and acceptors
        hd, od = ops.take(hyd, Dn), ops.take(oth, Dn)
        hv = ops.value(hd)
        fv = ops.where((hv > 1.0) & (hv <= 2.0), hd - 1.0, ops.where((hv > 2.0) & (hv < 3.0), 3.0 - hd, 0.0))
        water = ops.array(t["water"], pos) & (hv >= 1.0)
        e_w = ops.where(water, 1.0 + (0.42 - 1.0) * fv * ops.clamp(1.0 - od, 0.0), 1.0)
        # ammonium donors
        vd = ops.take(cv, Dn)
        e_chd = ops.where(ops.array(t["ammonium"], pos) & (ops.value(vd) > 3.0),
                          1.0 + (3.61 - 1.0) * ops.clamp(vd - 3.0, 0.0), 1.0)
        # carboxylate acceptors
        has = ops.array(t["carbox"], pos)
        cc_safe, o2_safe = ops.array(t["cc_safe"], pos), ops.array(t["o2_safe"], pos)
        f1 = ops.clamp(1.0 - ops.abs(1.0 - ops.take(cv, Ac)), 0.0)
        f2 = ops.clamp(1.0 - ops.abs(1.0 - ops.take(cv, o2_safe)), 0.0)
        f3 = ops.clamp(1.0 - ops.abs(3.0 - ops.take(cv, cc_safe)), 0.0)
        e_cha = ops.where(has, 1.0 + (1.41 - 1.0) * f1 * f2 * f3, 1.0)
        e = e * e_w * e_chd * e_cha
    return ops.index_add(len(z), H, e)


def h4_hbond(z: List[int], pos: Tensor, tables: Dict[str, Tensor], ids: Optional[List[int]] = None,
             hydrogens: Optional[List[int]] = None) -> Tensor:
    """Hydrogen-bond correction H4 (Rezac & Hobza, J. Chem. Theory Comput. 8,
    141, 2012) as used by PM6-ORG, per hydrogen atom (kcal/mol).

    For every X-H...Y (X, Y = N, O; X-H < 1.15, X...Y < 5.5 Angstrom) the
    energy ``c_XY E_rad(R_XY) E_ang(theta) f_switch f_water f_NR4+ f_COO-``
    with a seventh-order radial polynomial, the angular switch of the
    deviation from linearity, and the scalings of water, ammonium and
    carboxylate groups. The groups are chosen on the detached geometry; the
    energies of all hydrogen bonds are evaluated together (on the host, see
    :func:`~.tape.host_term`). ``ids`` and ``hydrogens`` as in :func:`pm7_hbond`.
    """
    if torch.jit.is_scripting():
        e = h4_energy(TorchOps(), z, pos, tables, ids, hydrogens)
        return e if e is not None else pos.new_zeros(len(z))
    return _on_host(1, z, pos, tables, ids=ids, hydrogens=hydrogens)


def hh_energy(ops: TorchOps, z: List[int], pos: Tensor) -> Optional[Tensor]:
    """The H-H repulsion per atom (a term of :func:`~.tape.host_term`; ``None`` below two hydrogens)."""
    hs: List[int] = []
    for i in range(len(z)):
        if z[i] == 1:
            hs.append(i)
    if len(hs) < 2:
        return None
    if torch.jit.is_scripting() or not ops.host_arrays:
        ab = torch.triu_indices(len(hs), len(hs), 1)
        hs_t = torch.tensor(hs, dtype=torch.long)
        ia, ib = ops.array(hs_t[ab[0]], pos), ops.array(hs_t[ab[1]], pos)
    else:
        ia, ib = _host_pairs(hs)
    r = ops.norm(ops.take(pos, ia) - ops.take(pos, ib))
    e = hh_pairs(ops, r)
    return ops.index_add(len(z), ia, e) + ops.index_add(len(z), ib, e)


def hh_pairs(ops: TorchOps, r: Tensor) -> Tensor:
    """Half the H-H repulsion (kcal/mol) of hydrogen pairs at the distances ``r`` (Angstrom)."""
    rc = ops.clamp(r, 1e-6)
    mid = _horner(rc, [-2714.952351603469651, 17103.650110591705015, -42511.857982217959943,
                       52063.196799138342612, -31430.658335972289933, 7516.084696095140316])
    far = 118.7326 * ops.exp(-1.53965 * rc ** 1.72905)
    vr = ops.value(r)
    return 0.5 * ops.where(vr <= 1.0, 25.46293603147693, ops.where(vr < 1.5, mid, far))


@torch.jit.unused
def _host_pairs(hs: List[int]) -> Tuple[Tensor, Tensor]:
    """The pairs of the atoms ``hs`` as host index arrays (for the tape)."""
    a, b = np.triu_indices(len(hs), 1)
    return np.asarray(hs)[a], np.asarray(hs)[b]


def hh_repulsion(z: List[int], pos: Tensor, tables: Dict[str, Tensor]) -> Tensor:
    """Hydrogen-hydrogen repulsion of D3H4 (Rezac & Hobza 2012), per atom (kcal/mol)."""
    if torch.jit.is_scripting():
        e = hh_energy(TorchOps(), z, pos)
        return e if e is not None else pos.new_zeros(len(z))
    return _on_host(2, z, pos, tables)


def structure_corrections(kind: int, z: List[int], p: Tensor, tables: Dict[str, Tensor],
                          peptide_barrier: float, yne: Optional[Tensor] = None,
                          dispersion: Optional[Tensor] = None, hbond: Optional[Tensor] = None,
                          smooth_yne: bool = False, smooth_hbond: bool = False,
                          smooth_torsion: bool = False, hh_short: Optional[Tensor] = None) -> Tensor:
    """The corrections of one molecule per atom (kcal/mol) of a method (``kind``: 0 PM3, 1 PM6, 2 PM7,
    3 PM6-ORG without its D3 term); ``yne``, ``dispersion`` and ``hbond`` the constants of
    :func:`yne_correction`, :func:`pm7_dispersion` and :func:`pm7_hbond` (default: the method's);
    ``smooth_yne`` the smooth switch of :func:`yne_correction`, ``smooth_hbond`` and ``smooth_torsion`` the
    smooth forms of :func:`pm7_hbond`; ``hh_short`` the constants of :func:`hh_short_correction`, which is added
    when they are given."""
    out = _method_corrections(kind, z, p, tables, peptide_barrier, yne, dispersion, hbond, smooth_yne, smooth_hbond,
                              smooth_torsion)
    if hh_short is not None:
        out = out + hh_short_correction(z, p, hh_short)
    return out


def _method_corrections(kind: int, z: List[int], p: Tensor, tables: Dict[str, Tensor], peptide_barrier: float,
                        yne: Optional[Tensor], dispersion: Optional[Tensor], hbond: Optional[Tensor],
                        smooth_yne: bool, smooth_hbond: bool, smooth_torsion: bool) -> Tensor:
    """The corrections of the published method ``kind`` (see :func:`structure_corrections`)."""
    if kind == 0:
        return peptide_torsion(z, p, peptide_barrier)
    bonds = bond_topology(z, p, tables)
    barrier = 2.5 if kind == 1 else (3.1595 if kind == 2 else 0.0)
    out = peptide_torsion(z, p, barrier) + yne_correction(z, p, bonds, yne, smooth_yne)
    if kind == 1:
        out = out + nsp2_correction(z, p, bonds)
    if kind == 2:
        out = out + si_o_h_correction(z, p, bonds)
        out = out + pm7_dispersion(z, p, bonds, tables, constants=dispersion) \
            + pm7_hbond(z, p, tables, hbond, smooth_hbond, smooth_torsion)
    if kind == 3:
        out = out + h4_hbond(z, p, tables) + hh_repulsion(z, p, tables)
    return out


def batch_corrections(kind: int, z_all: List[int], pos: Tensor, batch: Tensor, n_struct: int,
                      tables: Dict[str, Tensor], peptide_barrier: float, yne: Optional[Tensor] = None,
                      dispersion: Optional[Tensor] = None, hbond: Optional[Tensor] = None,
                      smooth_yne: bool = False, smooth_hbond: bool = False,
                      smooth_torsion: bool = False, hh_short: Optional[Tensor] = None) -> Tensor:
    """:func:`structure_corrections` of every structure of a batch, per atom."""
    out = pos.new_zeros(pos.shape[0])
    for b in range(n_struct):
        idx = (batch == b).nonzero().squeeze(-1)
        if idx.numel() == 0:
            continue
        ids = torch.jit.annotate(List[int], idx.tolist())
        zb: List[int] = []
        for i in ids:
            zb.append(z_all[i])
        out = out.index_add(0, idx, structure_corrections(kind, zb, pos[idx], tables, peptide_barrier, yne,
                                                                dispersion, hbond, smooth_yne, smooth_hbond,
                                                                smooth_torsion, hh_short))
    return out


#: Distance components per step of the image searches of the periodic corrections (bounds their memory).
_IMAGE_BUDGET = 1 << 24


def _translations(cell: Tensor, pbc: Tensor, reach: float, dtype: torch.dtype) -> Tensor:
    """:func:`~.periodic.image_translations` of a cell, taken in ``dtype`` (that of the positions), up to the
    length ``reach``; its periodic axes are those flagged in ``pbc`` with a nonzero lattice vector."""
    c = cell.detach().to(dtype)
    return image_translations(c, pbc.to(c.device).bool() & (c != 0).any(-1), reach)


def _span(x: Tensor) -> float:
    """An upper bound of the distances between the detached positions ``x``."""
    if x.shape[0] < 2:
        return 0.0
    return 2.0 * float((x - x.mean(0)).norm(dim=-1).max())


def _image_blocks(n: int) -> Tuple[int, int, int]:
    """Translations, atoms and partner atoms per step of an image search over the ``n`` atoms of a cell, at most
    ``_IMAGE_BUDGET`` distance components per step: the atoms are split only when one translation exceeds it
    (one translation per step), the partners only when one atom does (one atom per step), so the steps visit the
    triples (translation, atom, partner) in lexicographic order."""
    n = max(n, 1)
    partners = min(n, max(1, _IMAGE_BUDGET // 3))
    atoms = min(n, max(1, _IMAGE_BUDGET // (3 * partners))) if partners == n else 1
    steps = max(1, _IMAGE_BUDGET // (3 * atoms * partners)) if atoms == n else 1
    return steps, atoms, partners


def _image_cluster(pos: Tensor, cell: Tensor, pbc: Tensor, radius: float) -> Tuple[Tensor, Tensor, Tensor]:
    """The atoms of a cell and their images within ``radius`` (Angstrom) of an atom of the cell: atom indices
    ``(M,)``, integer translations ``(M, 3)`` and distances ``(M,)`` to the nearest atom of the cell (detached).

    They are ordered by atom, then by translation (lexicographic). A lattice translation of the crystal, or of the
    images of one atom, keeps this order, so every choice the terms make by atom order is the same for every copy
    of a group of atoms.
    """
    x = pos.detach()
    n = x.shape[0]
    if n == 0:
        return (torch.zeros(0, dtype=torch.long, device=x.device), torch.zeros((0, 3), dtype=torch.long,
                device=x.device), x.new_zeros(0))
    extent = _span(x)
    t = _translations(cell, pbc, radius + extent, x.dtype)
    shifts = t.to(x.dtype) @ cell.detach().to(x.dtype)
    # an image within the radius of an atom of the cell lies within the radius plus half the cell's extent of its
    # center (taken with a margin above the round-off of a distance): the distances to the atoms of the cell are
    # computed for those images only
    center, bound = x.mean(0), radius + 0.5 * extent + 1e-3
    step = max(1, _IMAGE_BUDGET // (3 * n))
    images = []
    for s in range(0, t.shape[0], step):
        ki = ((x[None, :, :] + shifts[s:s + step, None, :] - center).norm(dim=-1) <= bound).nonzero()
        images.append(ki + torch.tensor([s, 0], dtype=torch.long, device=x.device))
    k, i = torch.cat(images).unbind(1)
    y = x[i] + shifts[k]                                                                 # (K, 3)
    partners = min(n, max(1, _IMAGE_BUDGET // 3))
    rows = max(1, _IMAGE_BUDGET // (3 * partners))
    near = []
    for a in range(0, y.shape[0], rows):
        d = y.new_empty(0)
        for b in range(0, n, partners):
            db = (y[a:a + rows, None, :] - x[None, b:b + partners, :]).norm(dim=-1).min(-1).values    # (R,)
            d = db if b == 0 else torch.minimum(d, db)
        near.append(d)
    dist = torch.cat(near)
    inside = dist <= radius
    atom, move, dist = i[inside], t[k[inside]], dist[inside]
    h = int(t.abs().max())
    w = 2 * h + 1
    key = ((atom * w + move[:, 0] + h) * w + move[:, 1] + h) * w + move[:, 2] + h
    order = torch.argsort(key)
    return atom[order], move[order], dist[order]


def lattice_pairs(pos: Tensor, cell: Tensor, pbc: Tensor, reach: float) -> Tuple[Tensor, Tensor, Tensor]:
    """Every ordered pair of an atom of a periodic cell and an atom or image closer than ``reach``, an atom and
    itself excluded (chosen on the detached positions, in their dtype).

    Parameters
    ----------
    pos : Tensor
        Positions of the atoms of the cell ``(N, 3)`` in Angstrom; they need not lie inside the cell.
    cell : Tensor
        Lattice vectors as rows ``(3, 3)``.
    pbc : Tensor
        Periodic axes ``(3,)``; an axis with a zero lattice vector counts as aperiodic.
    reach : float
        The largest pair distance (Angstrom, exclusive).

    Returns
    -------
    tuple of Tensor
        The atoms ``i`` and ``j`` ``(P,)`` and the integer translations ``n`` ``(P, 3)`` of the pairs, whose
        vectors are ``pos[j] + n @ cell - pos[i]``, ordered by translation, then ``i``, then ``j``.
    """
    x = pos.detach()
    n = x.shape[0]
    t = _translations(cell, pbc, reach + _span(x), x.dtype)
    shifts = t.to(x.dtype) @ cell.detach().to(x.dtype)
    step, ci, cj = _image_blocks(n)
    first, second, moves = [], [], []
    for s in range(0, t.shape[0], step):
        zero = (t[s:s + step] == 0).all(-1)[:, None, None]
        for a in range(0, n, ci):
            for b in range(0, n, cj):
                v = x[None, None, b:b + cj, :] + shifts[s:s + step, None, None, :] - x[None, a:a + ci, None, :]
                close = (v * v).sum(-1) < reach * reach                                       # (S, I, J)
                same = torch.arange(a, min(a + ci, n), device=x.device)[:, None] == \
                    torch.arange(b, min(b + cj, n), device=x.device)[None, :]
                k, i, j = (close & ~(zero & same)).nonzero().unbind(1)
                first.append(i + a)
                second.append(j + b)
                moves.append(t[s:s + step][k])
    if not first:
        return (torch.zeros(0, dtype=torch.long, device=x.device), torch.zeros(0, dtype=torch.long, device=x.device),
                torch.zeros((0, 3), dtype=torch.long, device=x.device))
    return torch.cat(first), torch.cat(second), torch.cat(moves)


def nearest_pairs(pos: Tensor, cell: Tensor, pbc: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
    """Every ordered pair of different atoms of a periodic cell once, at the nearest of its lattice images
    whatever its distance (chosen on the detached positions, in their dtype).

    Parameters
    ----------
    pos : Tensor
        Positions of the atoms of the cell ``(N, 3)`` in Angstrom; they need not lie inside the cell.
    cell : Tensor
        Lattice vectors as rows ``(3, 3)``.
    pbc : Tensor
        Periodic axes ``(3,)``; an axis with a zero lattice vector counts as aperiodic.

    Returns
    -------
    tuple of Tensor
        The atoms ``i`` and ``j`` and the integer translations ``n`` of the ``N (N - 1)`` pairs, whose vectors are
        ``pos[j] + n @ cell - pos[i]``: the pairs ``i < j`` in row order, then the same pairs reversed. Of images
        at the same distance the first in the order of the translations is taken for ``i < j`` and the opposite
        one for the reverse pair, so a tie counts once.
    """
    x = pos.detach()
    n = x.shape[0]
    device = x.device
    if n < 2:
        none = torch.zeros(0, dtype=torch.long, device=device)
        return none, none, torch.zeros((0, 3), dtype=torch.long, device=device)
    c = cell.detach().to(device, x.dtype)
    a, b = torch.triu_indices(n, n, 1, device=device)
    v = x[b] - x[a]
    # first the translation that takes each separation into the cell, then the nearest image from there: it lies
    # within twice the length of that separation
    base = torch.zeros((v.shape[0], 3), dtype=torch.long, device=device)
    axes = (pbc.to(device).bool() & (c != 0).any(-1)).nonzero().squeeze(-1)
    if axes.numel() > 0:
        base[:, axes] = -torch.round(v @ torch.linalg.pinv(c[axes])).to(torch.long)
    v0 = v + base.to(x.dtype) @ c
    t = _translations(c, pbc, 2.0 * float(v0.norm(dim=-1).max()) + 1e-6, x.dtype)
    shifts = t.to(x.dtype) @ c
    rows = max(1, _IMAGE_BUDGET // (3 * t.shape[0]))
    best = [((v0[s:s + rows, None, :] + shifts[None, :, :]) ** 2).sum(-1).argmin(-1)
            for s in range(0, v0.shape[0], rows)]
    move = base + t[torch.cat(best)]
    return torch.cat([a, b]), torch.cat([b, a]), torch.cat([move, -move])


def _lattice_hh(z: List[int], pos: Tensor, cell: Tensor, pbc: Tensor) -> Tensor:
    """:func:`hh_repulsion` per atom of a periodic cell: each pair of different hydrogens of the cell once, at its
    nearest image (:func:`nearest_pairs`), half to each atom; none of a hydrogen with its own images."""
    out = pos.new_zeros(len(z))
    hs = [i for i, v in enumerate(z) if v == 1]
    if len(hs) < 2:
        return out
    idx = torch.tensor(hs, dtype=torch.long, device=pos.device)
    x = pos[idx]
    i, j, move = nearest_pairs(x, cell, pbc)
    move = move.to(pos.device, pos.dtype)
    ops = TorchOps()
    r = ops.norm(x[i] - (x[j] + move @ cell))
    return out.index_add(0, idx[i], hh_pairs(ops, r))


#: Where the PM7 dispersion of a periodic cell ends (Angstrom); below it each pair term takes the factor
#: ``1 - exp(-(R - end)^2)``.
CELL_DISPERSION_END = 6.5


def cell_dispersion_switch(r: Tensor) -> Tensor:
    """The factor ``1 - exp(-(R - 6.5)^2)`` of the PM7 dispersion of a pair at the distance ``r`` (Angstrom) in a
    periodic cell, zero from 6.5 Angstrom on."""
    d = r - CELL_DISPERSION_END
    return torch.where(r < CELL_DISPERSION_END, 1.0 - torch.exp(-(d * d)), torch.zeros_like(r))


def _lattice_dispersion(z: List[int], pos: Tensor, cell: Tensor, pbc: Tensor, n_bonds: List[int],
                        constants: Optional[Tensor], adjacent_cells: bool = True) -> Tensor:
    """:func:`pm7_dispersion` per atom of a periodic cell: half of every pair of an atom of the cell with another
    atom of the cell or one of its images closer than :data:`CELL_DISPERSION_END`, times
    :func:`cell_dispersion_switch`; none with the atom's own images. ``n_bonds`` are the bond counts. With
    ``adjacent_cells`` a pair counts at its nearest image (:func:`nearest_pairs`) and the images in the cells next
    to it only (each lattice index within one of the nearest), so wrapping an atom changes nothing."""
    out = pos.new_zeros(len(z))
    have = [i for i, v in enumerate(z) if v in _DISP_C6]
    if len(have) < 2:
        return out
    idx = torch.tensor(have, dtype=torch.long, device=pos.device)
    x = pos[idx]
    i, j, move = lattice_pairs(x, cell, pbc, CELL_DISPERSION_END)
    other = i != j
    if adjacent_cells:
        ni, nj, centre = nearest_pairs(x, cell, pbc)
        m = x.shape[0]
        key = ni * m + nj
        order = torch.argsort(key)
        # an atom with its own images has no nearest pair; those rows are dropped already
        at = order[torch.searchsorted(key[order], i * m + j).clamp(max=key.numel() - 1)]
        other = other & ((move - centre[at]).abs() <= 1).all(-1)
    i, j, move = i[other], j[other], move[other]
    if i.shape[0] == 0:
        return out
    dt = np.float32 if pos.dtype == torch.float32 else np.float64
    c6, nn_, rr = _dispersion_atoms([z[k] for k in have], [n_bonds[k] for k in have], dt)
    c6ab, r0 = _dispersion_pair_constants(c6, nn_, rr, i.cpu().numpy(), j.cpu().numpy())
    c6ab = torch.from_numpy(np.ascontiguousarray(c6ab)).to(pos.device)
    r0 = torch.from_numpy(np.ascontiguousarray(r0)).to(pos.device)
    ops = TorchOps()
    r = ops.norm(x[i] - (x[j] + move.to(pos.dtype) @ cell))
    if constants is None:
        e = dispersion_pairs(ops, r, r0, c6ab, DISPERSION[1], DISPERSION[2], DISPERSION[0])
    else:
        c = constants.to(pos.dtype)
        e = dispersion_pairs(ops, r, r0, c6ab, c[1], c[2], c[0])
    # each ordered pair once: half of a pair to each of its atoms
    return out.index_add(0, idx[i], 0.5 * e * cell_dispersion_switch(r))


def _cluster_radii(kind: int, z: List[int]) -> Tuple[float, float]:
    """The radii (Angstrom) of the image clusters around a cell that the terms of method ``kind`` need: one for
    the bonded terms (amide torsions, YNE, NSP2, Si-O-H, the short H-H term and the bonds), one for the hydrogen
    bonds (and the H-H repulsion of PM6-ORG). Each is the reach of its search from the atom that carries the
    energy plus three bonds, so that the bonds and choices a term reads are those of the crystal."""
    present = set(z)
    if any(v not in el.METALS and not el.COVALENT_RADIUS[v] for v in present):
        raise ValueError("the periodic corrections need the covalent radius of every element of the cell")
    bond = 2.5 * max([el.COVALENT_RADIUS[v] for v in present if v not in el.METALS] + [0.0])
    near = 3.0 + 3.0 * bond
    if kind == 2:
        hb = 2.0 * max(float(_NP_HB_RADIUS[v]) for v in present)
        return near, max(near, 9.4 + 3.0 * max(bond, hb))
    if kind == 3:
        cov = 3.2 * max(el.COVALENT_RADIUS[v] or 0.0 for v in present)
        return near, max(near, 6.65 + 3.0 * max(bond, cov))
    return near, near


#: Atoms per evaluation of the terms of a cell. Each runs on a group of the cell's atoms with the atoms that its
#: searches read, and holds dense distance matrices of this size squared (one atom alone may need more).
_GROUP_ATOMS = 2048
#: Edge (Angstrom) of the boxes that order the atoms of a cell along a Z curve, so that neighbors share a group.
_GROUP_BOX = 2.0
#: Margin (Angstrom) of the searches that collect the atoms a term reads. A larger set of atoms leaves every value
#: unchanged, so the margin only has to exceed the round-off of a distance.
_READ_MARGIN = 0.01


def _np_rows(start: np.ndarray, count: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """The entries of rows kept one after another in a list (row ``r`` holds the ``count[r]`` entries from
    ``start[r]`` on): the row and the place in the list of every entry, row after row."""
    owner = np.repeat(np.arange(len(count)), count)
    return owner, np.arange(len(owner)) - np.repeat(np.cumsum(count) - count, count) + np.repeat(start, count)


def _np_close(x: np.ndarray, rows: np.ndarray, cols: np.ndarray,
              reach: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The pairs of an atom of ``rows`` and an atom of ``cols`` (indices into the positions ``x`` ``(M, 3)``)
    closer than ``reach``: their places in ``rows`` and in ``cols`` and their distances, ordered by row, then by
    column; an atom in both is paired with itself. The atoms are sorted into boxes of the edge ``reach`` and each
    row meets the columns of the boxes around its own, so the cost follows the number of atoms and pairs."""
    none = np.zeros(0, dtype=np.int64)
    if len(rows) == 0 or len(cols) == 0:
        return none, none, np.zeros(0, dtype=x.dtype)
    xr, xc = x[rows], x[cols]
    low = np.minimum(xr.min(0), xc.min(0))
    br = np.floor((xr - low) / reach).astype(np.int64) + 1
    bc = np.floor((xc - low) / reach).astype(np.int64) + 1
    # box numbers with room for the neighbors of the outermost boxes
    w = np.maximum(br.max(0), bc.max(0)) + 2
    key = (bc[:, 0] * w[1] + bc[:, 1]) * w[2] + bc[:, 2]
    order = np.argsort(key, kind="stable")
    key = key[order]
    first, second, dist = [], [], []
    for step in np.ndindex(3, 3, 3):
        b = br + (np.asarray(step) - 1)
        k = (b[:, 0] * w[1] + b[:, 1]) * w[2] + b[:, 2]
        lo = np.searchsorted(key, k, "left")
        a, e = _np_rows(lo, np.searchsorted(key, k, "right") - lo)
        j = order[e]
        d = xr[a] - xc[j]
        r = np.sqrt(d[:, 0] * d[:, 0] + d[:, 1] * d[:, 1] + d[:, 2] * d[:, 2])
        near = r < reach
        first.append(a[near])
        second.append(j[near])
        dist.append(r[near])
    a, j, r = np.concatenate(first), np.concatenate(second), np.concatenate(dist)
    order = np.lexsort((j, a))
    return a[order], j[order], r[order]


def _np_pairs(g: np.ndarray, atom: np.ndarray, m: int) -> Tuple[np.ndarray, np.ndarray]:
    """The distinct pairs ``(g, atom)`` of atoms below ``m``, ordered by ``g``, then by atom."""
    key = np.unique(g * m + atom)
    return key // m, key % m


def _np_reads(x: np.ndarray, g: np.ndarray, atom: np.ndarray, radius: np.ndarray,
              pad: float) -> Tuple[np.ndarray, np.ndarray]:
    """The atoms that the searches of a term read, as distinct pairs of a center and an atom ordered by center,
    then by atom: the pairs ``(g, atom)`` (centers numbered from 0, atoms as indices into the positions ``x``
    ``(M, 3)``), grown three times by the atoms closer to a listed atom than the magnitude of the sum of their
    ``radius`` plus ``pad`` (three bonds, as the image cluster of a cell allows for)."""
    if len(g) == 0:
        return g, atom
    m = x.shape[0]
    everyone = np.arange(m)
    p, q, r = _np_close(x, everyone, everyone, 2.0 * float(np.abs(radius).max()) + pad)
    bonded = (p != q) & (r < np.abs(radius[p] + radius[q]) + pad)
    p, q = p[bonded], q[bonded]
    count = np.bincount(p, minlength=m)
    start = np.cumsum(count) - count
    g, atom = _np_pairs(g, atom, m)
    for _ in range(3):
        owner, entry = _np_rows(start[atom], count[atom])
        g, atom = _np_pairs(np.concatenate([g, g[owner]]), np.concatenate([atom, q[entry]]), m)
    return g, atom


def _np_groups(x: np.ndarray, centers: np.ndarray, g: np.ndarray,
               atom: np.ndarray) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Groups of the atoms ``centers`` (indices into the positions ``x``) for the terms of a cell: per group the
    places of its atoms in ``centers`` and the atoms that their searches read (the pairs ``(g, atom)`` of
    :func:`_np_reads`), both ascending. Centers that read no atom are left out. Neighbors along a Z curve through
    boxes of the edge ``_GROUP_BOX`` share a group while its atoms number at most ``_GROUP_ATOMS``."""
    groups: List[Tuple[np.ndarray, np.ndarray]] = []
    if len(g) == 0:
        return groups
    count = np.bincount(g, minlength=len(centers))
    start = np.cumsum(count) - count
    box = np.floor(x[centers] / _GROUP_BOX).astype(np.int64)
    box -= box.min(0)
    curve = np.zeros(len(centers), dtype=np.int64)
    for bit in range(int(box.max()).bit_length()):
        for axis in range(3):
            curve |= ((box[:, axis] >> bit) & 1) << (3 * bit + axis)
    # the group (numbered from 1) that holds each atom last
    held = np.zeros(x.shape[0], dtype=np.int64)
    members: List[int] = []
    pieces: List[np.ndarray] = []
    size = 0
    for c in np.argsort(curve, kind="stable").tolist():
        if count[c] == 0:
            continue
        mine = atom[start[c]:start[c] + count[c]]
        fresh = mine[held[mine] != len(groups) + 1]
        if members and size + len(fresh) > _GROUP_ATOMS:
            groups.append((np.sort(np.asarray(members)), np.sort(np.concatenate(pieces))))
            members, pieces, size, fresh = [], [], 0, mine
        held[fresh] = len(groups) + 1
        members.append(c)
        pieces.append(fresh)
        size += len(fresh)
    groups.append((np.sort(np.asarray(members)), np.sort(np.concatenate(pieces))))
    return groups


def _hbond_groups(kind: int, zs: List[int], xs: Tensor, own: Tensor, smooth: bool,
                  tables: Dict[str, Tensor]) -> List[Tuple[np.ndarray, np.ndarray]]:
    """The groups (:func:`_np_groups`) of the cell's atoms ``own`` (ascending indices into the image cluster
    ``zs``, ``xs``) for the hydrogen-bond term of method ``kind`` (2 PM7, ``smooth`` or not; 3 H4): the hydrogens
    with a donor, each with the atoms that its search reads. These are the hydrogen, the heavy atoms within the
    X-H distance of it (its donors), the heavy atoms within the cutoff of a donor (the acceptors and their images)
    and the atoms within three bonds of those."""
    x = _host(xs)
    zz = np.asarray(zs)
    centers = own.cpu().numpy()
    if kind == 2:
        heavy, r_xh, cutoff = (zz == 7) | (zz == 8), 1.4, 8.0 if smooth else 7.0
        # the bonding radii of the ends, with the half-width of the switches of the smooth form
        radius, pad = _NP_HB_RADIUS[zz].astype(x.dtype, copy=False), 0.1 + _READ_MARGIN
    else:
        heavy, r_xh, cutoff = (zz == 7) | (zz == 8) | (zz == 16), 1.15, 5.5
        radius, pad = 1.6 * tables["covalent"].cpu().numpy()[zz].astype(x.dtype, copy=False), _READ_MARGIN
    heavy = np.nonzero(heavy)[0]
    hyd = np.nonzero(zz[centers] == 1)[0]
    h, i, _ = _np_close(x, centers[hyd], heavy, r_xh + _READ_MARGIN)
    donors = np.unique(i)
    a, k, _ = _np_close(x, heavy[donors], heavy, cutoff + _READ_MARGIN)
    count = np.bincount(a, minlength=len(donors))
    start = np.cumsum(count) - count
    row = np.searchsorted(donors, i)
    owner, entry = _np_rows(start[row], count[row])
    # each hydrogen with itself and the heavy atoms around its donors (a donor is among them)
    g = np.concatenate([hyd[h], hyd[h[owner]]])
    atom = np.concatenate([centers[hyd[h]], heavy[k[entry]]])
    return _np_groups(x, centers, *_np_reads(x, g, atom, radius, pad))


def _bonded_groups(zs: List[int], xs: Tensor, own: Tensor, tables: Dict[str, Tensor],
                   short: bool) -> List[Tuple[np.ndarray, np.ndarray]]:
    """The groups (:func:`_np_groups`) of the cell's atoms ``own`` (ascending indices into the image cluster
    ``zs``, ``xs``) for the bonded terms, each atom with the atoms that its terms read: those within three bonds
    of it (a pair closer than 1.25 times the sum of its bond radii, the widest bond of :func:`bond_topology`) and,
    with ``short``, the hydrogens within the 1.4 Angstrom of the short H-H term of a hydrogen."""
    x = _host(xs)
    zz = np.asarray(zs)
    centers = own.cpu().numpy()
    g, atom = np.arange(len(centers)), centers
    if short:
        hyd, every = np.nonzero(zz[centers] == 1)[0], np.nonzero(zz == 1)[0]
        h, j, _ = _np_close(x, centers[hyd], every, 1.4 + _READ_MARGIN)
        g, atom = np.concatenate([g, hyd[h]]), np.concatenate([atom, every[j]])
    radius = 1.25 * tables["bond_radius"].cpu().numpy()[zz].astype(x.dtype, copy=False)
    return _np_groups(x, centers, *_np_reads(x, g, atom, radius, _READ_MARGIN))


def _amide_atoms(zs: List[int], xs: Tensor) -> np.ndarray:
    """The atoms that :func:`peptide_torsion` reads (ascending indices into the positions ``xs``): the carbons with
    an oxygen and a nitrogen within its C=O and C-N distances, those oxygens and nitrogens, and every atom within
    its N-X distance of such a nitrogen. On these atoms alone, in this order, the term has the values that it has
    on all the atoms."""
    x = _host(xs)
    zz = np.asarray(zs)
    carbon, oxygen, nitrogen = np.nonzero(zz == 6)[0], np.nonzero(zz == 8)[0], np.nonzero(zz == 7)[0]
    co, o, _ = _np_close(x, carbon, oxygen, 1.3 + _READ_MARGIN)
    cn, n, _ = _np_close(x, carbon, nitrogen, 1.6 + _READ_MARGIN)
    both = np.intersect1d(co, cn)
    o, n = o[np.isin(co, both)], np.unique(n[np.isin(cn, both)])
    near = _np_close(x, nitrogen[n], np.arange(len(zz)), 1.7 + _READ_MARGIN)[1]
    return np.unique(np.concatenate([carbon[both], oxygen[o], nitrogen[n], near]))


def _cluster_torsions(zs: List[int], xs: Tensor, own: Tensor, barrier: float) -> Tensor:
    """:func:`peptide_torsion` of the cell's atoms ``own`` (indices into the image cluster ``zs``, ``xs``),
    evaluated on the atoms that it reads (:func:`_amide_atoms`) in the order of the cluster: the values of the
    whole cluster at a cost that follows the number of amide groups."""
    out = xs.new_zeros(own.shape[0])
    if barrier == 0.0:
        return out
    sub = _amide_atoms(zs, xs)
    if len(sub) == 0:
        return out
    index = torch.from_numpy(sub).to(xs.device)
    e = peptide_torsion([zs[i] for i in sub.tolist()], xs[index], barrier)
    return xs.new_zeros(len(zs)).index_add(0, index, e)[own]


def _cluster_hbonds(kind: int, zs: List[int], xs: Tensor, own: Tensor, cell_atom: List[int],
                    tables: Dict[str, Tensor], hbond: Optional[Tensor], smooth_hbond: bool,
                    smooth_torsion: bool) -> Tensor:
    """The hydrogen-bond terms of the cell's atoms ``own`` (ascending indices into the image cluster ``zs``,
    ``xs``, whose atoms are or image the cell's atoms ``cell_atom``): PM7's (``kind`` 2) or PM6-ORG's H4 (``kind``
    3), each acceptor at the image of its atom nearest to the donor. They go to hydrogens, and the bonds of a group
    of the cell's hydrogens alone are searched, on the atoms that the search reads (:func:`_hbond_groups`) in the
    order of the cluster: the values of the whole cluster at a cost that follows the number of hydrogens."""
    out = xs.new_zeros(own.shape[0])
    centers = own.cpu().numpy()
    for slot, sub in _hbond_groups(kind, zs, xs, own, smooth_hbond, tables):
        members = sub.tolist()
        z_sub, ids = [zs[i] for i in members], [cell_atom[i] for i in members]
        x_sub = xs[torch.from_numpy(sub).to(xs.device)]
        at = np.searchsorted(sub, centers[slot])
        if kind == 2:
            e = pm7_hbond(z_sub, x_sub, tables, hbond, smooth_hbond, smooth_torsion, ids, at.tolist())
        else:
            e = h4_hbond(z_sub, x_sub, tables, ids, at.tolist())
        out = out.index_add(0, torch.from_numpy(slot).to(xs.device), e[torch.from_numpy(at).to(xs.device)])
    return out


def _cluster_bonded(kind: int, zs: List[int], xs: Tensor, own: Tensor, tables: Dict[str, Tensor],
                    yne: Optional[Tensor], smooth_yne: bool,
                    hh_short: Optional[Tensor]) -> Tuple[Tensor, Tensor, Tensor, List[int]]:
    """The bonded terms of the cell's atoms ``own`` (ascending indices into the image cluster ``zs``, ``xs``) of
    method ``kind``: the acetylenic term (``kind`` 1 to 3), the NSP2 (``kind`` 1) or Si-O-H (``kind`` 2) term
    and the short H-H term (with ``hh_short``), each ``(len(own),)`` (zero where absent), and the bond counts.
    Those of a group of the cell's atoms are evaluated on the atoms that their searches read
    (:func:`_bonded_groups`) in the order of the cluster: the values of the whole cluster at a cost that follows
    the number of atoms."""
    m = own.shape[0]
    triple, extra, short = xs.new_zeros(m), xs.new_zeros(m), xs.new_zeros(m)
    counts = [0] * m
    if kind == 0 and hh_short is None:
        return triple, extra, short, counts
    centers = own.cpu().numpy()
    for members, sub in _bonded_groups(zs, xs, own, tables, hh_short is not None):
        z_sub, x_sub = [zs[i] for i in sub.tolist()], xs[torch.from_numpy(sub).to(xs.device)]
        at = torch.from_numpy(np.searchsorted(sub, centers[members])).to(xs.device)
        slot = torch.from_numpy(members).to(xs.device)
        if kind != 0:
            bonds = bond_topology(z_sub, x_sub, tables)
            triple = triple.index_add(0, slot, yne_correction(z_sub, x_sub, bonds, yne, smooth_yne)[at])
            if kind == 1:
                extra = extra.index_add(0, slot, nsp2_correction(z_sub, x_sub, bonds)[at])
            if kind == 2:
                extra = extra.index_add(0, slot, si_o_h_correction(z_sub, x_sub, bonds)[at])
            for s, a in zip(slot.tolist(), at.tolist()):
                counts[s] = len(bonds[a])
        if hh_short is not None:
            short = short.index_add(0, slot, hh_short_correction(z_sub, x_sub, hh_short)[at])
    return triple, extra, short, counts


def periodic_corrections(kind: int, z: List[int], pos: Tensor, cell: Tensor, pbc: Tensor,
                         tables: Dict[str, Tensor], peptide_barrier: float, yne: Optional[Tensor] = None,
                         dispersion: Optional[Tensor] = None, hbond: Optional[Tensor] = None,
                         smooth_yne: bool = False, smooth_hbond: bool = False, smooth_torsion: bool = False,
                         hh_short: Optional[Tensor] = None, adjacent_cells: bool = True) -> Tensor:
    """The corrections of :func:`structure_corrections` per atom of a periodic cell (kcal/mol).

    Their sum is the correction energy per cell: every term of the crystal counts once, with its bonds, groups
    and partners read through the lattice, so a molecule may cross the faces of the cell. Each term runs on the
    cell's atoms and their images within the reach of its search plus three bonds, and the values of the cell's
    own atoms are kept. A term's energy goes to one of its atoms (the amide nitrogen, the hydrogen of a hydrogen
    bond, the later carbon of an acetylenic bond) or half to each atom of a pair. The images are ordered by atom
    and then by lattice translation, so a choice made by atom order is the same for every copy.

    The dispersion, hydrogen-bond and H-H repulsion terms leave out an atom's own images. A hydrogen bond (PM7 and
    H4) takes its acceptor at the image of that atom nearest to the donor (every image at that distance). The PM7
    dispersion of a cell counts the pairs of different atoms at every image closer than 6.5 Angstrom, each term
    times ``1 - exp(-(R - 6.5)^2)`` (:func:`cell_dispersion_switch`); with ``adjacent_cells`` a pair counts at its
    nearest image and in the cells next to it only (each lattice index within one), as in MOPAC for a pair whose
    nearest image is in the cell itself. The H-H repulsion of PM6-ORG counts each
    pair of different hydrogens once, at its nearest image (:func:`nearest_pairs`). The bonded and hydrogen-bond
    terms run on groups of the cell's atoms, each with the atoms and images that its searches read, so their cost
    follows the number of atoms and their memory stays bounded in large cells.

    Parameters
    ----------
    kind : int
        The method: 0 PM3, 1 PM6, 2 PM7, 3 PM6-ORG (without its D3 term).
    z : list of int
        Atomic numbers of the atoms of the cell.
    pos : Tensor
        Their positions ``(N, 3)`` in Angstrom; they need not lie inside the cell.
    cell : Tensor
        Lattice vectors as rows ``(3, 3)``; the energy is differentiable in them (stress).
    pbc : Tensor
        Periodic axes ``(3,)``; one, two or three.
    tables : dict of str to Tensor
        The element data of :func:`correction_tables`.
    peptide_barrier, yne, dispersion, hbond, smooth_yne, smooth_hbond, smooth_torsion, hh_short : float, Tensor or bool
        As in :func:`structure_corrections`.
    adjacent_cells : bool, optional
        Whether the PM7 dispersion of a pair keeps to its nearest image and the cells next to it (default) or
        counts every image within its range.

    Returns
    -------
    Tensor
        Per-atom corrections ``(N,)``.
    """
    if len(z) == 0:
        return pos.new_zeros(0)
    cell = cell.to(pos.dtype)
    near_radius, wide_radius = _cluster_radii(kind, z)
    atom, move, dist = _image_cluster(pos, cell, pbc, wide_radius)
    xs = pos[atom] + move.to(pos.dtype) @ cell
    cell_atom = atom.tolist()
    zs = [z[a] for a in cell_atom]
    home = (move == 0).all(-1)
    inner = (dist <= near_radius).nonzero().squeeze(-1)
    xn, zn = xs[inner], [zs[k] for k in inner.tolist()]
    own_near, own = home[inner].nonzero().squeeze(-1), home.nonzero().squeeze(-1)
    triple, extra, short, n_bonds = _cluster_bonded(kind, zn, xn, own_near, tables, yne, smooth_yne, hh_short)
    # the amide torsions run on every amide group of the cluster together: a nitrogen counts once, for the first
    # carbon (in atom order) that takes it, so its value follows the choices of the other carbons along a chain of
    # amides
    if kind == 0:
        out = _cluster_torsions(zn, xn, own_near, peptide_barrier)
    else:
        barrier = 2.5 if kind == 1 else (3.1595 if kind == 2 else 0.0)
        out = _cluster_torsions(zn, xn, own_near, barrier) + triple
        if kind in (1, 2):
            out = out + extra
        if kind == 2:
            out = out + _lattice_dispersion(z, pos, cell, pbc, n_bonds, dispersion, adjacent_cells) \
                + _cluster_hbonds(2, zs, xs, own, cell_atom, tables, hbond, smooth_hbond, smooth_torsion)
        if kind == 3:
            out = out + _cluster_hbonds(3, zs, xs, own, cell_atom, tables, None, False, False) \
                + _lattice_hh(z, pos, cell, pbc)
    if hh_short is not None:
        out = out + short
    return out
