"""Orthogonalization-corrected semiempirical methods OM2, OM3, ODM2 and ODM3 as xnn models.

The OMx methods (Dral et al., J. Chem. Theory Comput. 12, 1082 (2016)) are NDDO Hamiltonians over a
minimal valence basis of contracted Gaussians (ECP-3G) that keep the Coulomb part of the NDDO model and add

* two-center resonance integrals ``beta`` of the bond directions (eq 17), with separate parameters for the
  bonds of heavy atoms to hydrogen;
* the orthogonalization corrections of the one- and two-center core Hamiltonian blocks (eqs 7-9), formed
  from the overlap ``S`` of the basis functions on different atoms, the resonance integrals and the local
  one-center energies of every atom in the field of its neighbor;
* an effective core potential for the 1s core of the heavy atoms (eqs 15-16);
* two-center two-electron and electron-core integrals of the Gaussian basis scaled by the Klopman-Ohno
  factor of each pair (eqs 18-19), which also scales the core-core repulsion ``f Z_A Z_B / R`` (eq 20).

OM3 drops the second-order orthogonalization terms of OM2. ODM2 and ODM3 (Dral, Wu and Thiel, J. Chem. Theory
Comput. 15, 1743 (2019)) are the OM2 and OM3 Hamiltonians with refitted parameters and a D3(BJ) dispersion
energy with the Axilrod-Teller-Muto three-body term (D3T) as part of the method.

The model's ``energy`` is the total energy (SCF plus dispersion) in eV. The SCF is that of :mod:`.scf`
(restricted for closed shells, unrestricted for open shells), so that charges, dipoles, orbital energies and
the derivatives of the NDDO models carry over: forces and parameter gradients follow from the converged
density held fixed, and the coupled-perturbed response of :class:`~.scf.SCFDensity` makes parameter
gradients of forces exact in training.

Lengths and energies inside the integrals are in bohr and hartree with the conversions of CODATA 2014.
"""
import math
from collections import Counter
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from torch import Tensor, nn

from xnn.common.data import AtomicGraph
from xnn.common.models import InteratomicPotential, register_model
from xnn.common.models.fast import AutoPolicy, resolve_use_fast

from ..common import elements as el
from ..common import omx_tables as tables
from ..common.constants import EV_TO_KCAL
from ..common.xtb_tables import STO_NG
from . import omx_cpp, omx_host
from .angular import dipole_factors
from .core import charges_and_dipole, electron_counts, energy_outputs, initial_guess, make_plan, require_molecular
from .derived import isolated_atom_coefficients
from .gaussian import primitive_norm, self_overlap
from .gaussian_coulomb import _attraction, _repulsion, coulomb_constants, one_center_products
from .graphed import GraphedFunction, replay, synchronizes
from .integrals import device_constant, take0
from .nddo import ColdStartSCF, _composition, _hybrid_mask
from .scf import (
    CAPTURE_AFTER,
    Layout,
    SCFDensity,
    SCFGraphCache,
    empty_result,
    homo_orbitals,
    put_structures,
    restrict,
    unrestricted_form,
)

#: Angstrom per bohr and eV per hartree (CODATA 2014).
BOHR = 0.52917721067
HARTREE = 1.0 / 3.674932248e-2

#: Names of the one-center two-electron integrals, after :data:`~xnn.sqmnn.common.omx_tables.KEYS`.
ONE_CENTER_KEYS: Tuple[str, ...] = ("gss", "gsp", "gpp", "gp2", "hsp")
ALL_KEYS: Tuple[str, ...] = tables.KEYS + ONE_CENTER_KEYS
# parameters in eV (converted to hartree for the integrals)
_ENERGIES = {"uss", "upp", "beta_s", "beta_p", "beta_pi", "beta_s_xh", "beta_p_xh", "f_core", "beta_core"}
_ENERGIES |= set(ONE_CENTER_KEYS)
_MAX_Z = max(tables.ELEMENTS)
# the s and p blocks of an atom (the sp elements of the local one-center energies are not part of them)
_SP_BLOCKS = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 1.0, 1.0], [0.0, 1.0, 1.0, 1.0], [0.0, 1.0, 1.0, 1.0]]


def _one_center_pattern():
    """Indicators ``(5, 4, 4, 4, 4)`` of the one-center integrals ``G_ss, G_sp, G_pp, G_p2, H_sp`` (the
    ``(p p'|p p')`` integrals are ``(G_pp - G_p2) / 2``)."""
    import numpy as np
    out = np.zeros((5, 4, 4, 4, 4))
    out[0, 0, 0, 0, 0] = 1.0
    for i in range(1, 4):
        out[1, 0, 0, i, i] = out[1, i, i, 0, 0] = 1.0
        out[4, 0, i, 0, i] = out[4, 0, i, i, 0] = out[4, i, 0, 0, i] = out[4, i, 0, i, 0] = 1.0
        out[2, i, i, i, i] = 1.0
        for j in range(1, 4):
            if j != i:
                out[3, i, i, j, j] = 1.0
                for a, b, c, d in ((i, j, i, j), (i, j, j, i)):
                    out[2, a, b, c, d] += 0.5
                    out[3, a, b, c, d] -= 0.5
    return out


def _contracted(alpha: Tensor, coef: Tensor, l: int) -> Tensor:
    """Coefficients of normalized primitives scaled to a contracted function of unit norm (zero stays zero)."""
    n = self_overlap(alpha, coef, l)
    return coef / torch.sqrt(torch.where(n > 0, n, torch.ones_like(n)))[..., None]


def _basis(q: Dict[str, Tensor]) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Per element ``(E, 3)``: the valence exponents (scaled by ``zeta^2``), the unit-norm ``s`` and ``p``
    contraction coefficients, and the exponents and coefficients of the 1s core function."""
    alpha = q["prim"] * (q["zeta"] ** 2)[:, None]
    a_core = q["core_prim"][None, :] * (q["zeta_core"] ** 2)[:, None]
    return (alpha, _contracted(alpha, q["cs"], 0), _contracted(alpha, q["cp"], 1), a_core,
            _contracted(a_core, q["core_coef"][None, :].expand_as(a_core), 0))


def _primitive_pairs(vec: Tensor, aA: Tensor, aB: Tensor) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """For the primitives ``(P, K)`` of A and B with ``vec = B - A`` ``(P, 3)``: the overlap ``K`` of the
    unnormalized pair ``(P, K, K)``, ``a / p``, ``b / p`` and ``1 / (2 p)``."""
    p = aA[:, :, None] + aB[:, None, :]
    fa, fb = aA[:, :, None] / p, aB[:, None, :] / p
    K = (math.pi / p) ** 1.5 * torch.exp(-(aA[:, :, None] * fb) * (vec * vec).sum(-1)[:, None, None])
    return K, fa, fb, 0.5 / p


def _sp_overlaps(vec: Tensor, aA: Tensor, sA: Tensor, pA: Tensor, aB: Tensor, sB: Tensor, pB: Tensor,
                 eye: Tensor) -> Tensor:
    """Overlaps ``(P, 4, 4)`` of the ``s, p_x, p_y, p_z`` functions on A (rows) with those on B, ``vec = B - A``
    (bohr). The functions are sums of primitives with the weights ``sA, pA, sB, pB`` ``(P, K)`` (contraction
    coefficients times primitive norms) and the exponents ``aA, aB``; ``eye`` is the unit matrix of order 3. With
    the product centre ``P``, ``P - A = (b / p) vec`` and ``P - B = -(a / p) vec``."""
    K, fa, fb, half = _primitive_pairs(vec, aA, aB)
    ss = (sA[:, :, None] * sB[:, None, :] * K).sum([1, 2])
    sp = -(sA[:, :, None] * pB[:, None, :] * K * fa).sum([1, 2])
    ps = (pA[:, :, None] * sB[:, None, :] * K * fb).sum([1, 2])
    wpp = pA[:, :, None] * pB[:, None, :] * K
    pp_r, pp_d = -(wpp * fa * fb).sum([1, 2]), (wpp * half).sum([1, 2])
    pp = pp_r[:, None, None] * vec[:, :, None] * vec[:, None, :] + pp_d[:, None, None] * eye
    top = torch.cat([ss[:, None], sp[:, None] * vec], -1)
    bottom = torch.cat([(ps[:, None] * vec)[:, :, None], pp], -1)
    return torch.cat([top[:, None, :], bottom], 1)


def _sp_s_overlaps(vec: Tensor, aA: Tensor, sA: Tensor, pA: Tensor, aB: Tensor, sB: Tensor) -> Tensor:
    """Overlaps ``(P, 4)`` of the ``s, p`` functions on A with an ``s`` function on B (as :func:`_sp_overlaps`)."""
    K, _, fb, _ = _primitive_pairs(vec, aA, aB)
    ss = (sA[:, :, None] * sB[:, None, :] * K).sum([1, 2])
    ps = (pA[:, :, None] * sB[:, None, :] * K * fb).sum([1, 2])
    return torch.cat([ss[:, None], ps[:, None] * vec], -1)


def _resonance(R: Tensor, beta_a: Tensor, beta_b: Tensor, alpha_a: Tensor, alpha_b: Tensor) -> Tensor:
    """``(beta_a + beta_b) / 2 sqrt(R) exp(-(alpha_a + alpha_b) R^2)`` (eqs 16 and 17)."""
    return 0.5 * (beta_a + beta_b) * torch.sqrt(R) * torch.exp(-(alpha_a + alpha_b) * R * R)


# per-element quantities gathered for both atoms of every pair: the resonance parameters (plain, then those of
# the bonds to hydrogen) first, so that the choice between the two is one selection
_PAIR_COLUMNS = ("beta_s", "beta_p", "alpha_s", "alpha_p", "beta_s_xh", "beta_p_xh", "alpha_s_xh", "alpha_p_xh",
                 "beta_pi", "alpha_pi", "beta_core", "alpha_core", "f_core", "tore", "rho", "uss", "upp", "f2",
                 "g1", "g2", "is_h")


# below this many atom pairs the repulsion integrals are evaluated as one padded group
_ONE_GROUP_PAIRS = 80

#: Where ``use_fast="auto"`` replays graphs on a GPU: below a size, the ordered atom pairs of the largest structure
#: of a batch (the replays cost memory and work that the launches of large structures no longer repay), for an
#: evaluation and in training mode.
AUTO_POLICY = AutoPolicy(default_max_edges_float64=150_000)
AUTO_POLICY_TRAINING = AutoPolicy(max_edges_float64={"L40S": 30_000, "A30": 20_000},
                                  default_max_edges_float64=150_000)


def _pair_groups(hA: Tensor, hB: Tensor) -> List[Tensor]:
    """The pairs of heavy atoms, of a heavy atom and hydrogen, of hydrogen and a heavy atom and of hydrogens, from
    whether the first and the second atom of every pair is hydrogen."""
    return [torch.nonzero((hA if group >= 2 else ~hA) & (hB if group % 2 == 1 else ~hB)).flatten()
            for group in range(4)]


def _pair_repulsion(pA: Tensor, EA: Tensor, pB: Tensor, EB: Tensor, vec: Tensor, hA: Tensor, hB: Tensor,
                    c: Dict[str, Tensor], one_group: int, groups: Optional[List[Tensor]] = None) -> Tensor:
    """``(P, 4, 4, 4, 4)`` repulsion integrals, each pair at the size of its atoms (hydrogen has its ``s`` only);
    batches of fewer than ``one_group`` pairs take one padded group, which needs fewer operations. ``groups``:
    those of :func:`_pair_groups`, where they are known."""
    if vec.shape[0] < one_group:
        return _repulsion(pA, EA, pB, EB, vec, c)
    if groups is None:
        parts = _pair_groups(hA, hB)
    else:
        parts = groups
    W = vec.new_zeros([vec.shape[0], 4, 4, 4, 4])
    for group in range(4):
        a_h, b_h = group >= 2, group % 2 == 1
        sel = parts[group]
        if sel.numel() > 0:
            ca, cb = EA.index_select(0, sel), EB.index_select(0, sel)
            w = _repulsion(pA.index_select(0, sel), ca[..., :1] if a_h else ca, pB.index_select(0, sel),
                           cb[..., :1] if b_h else cb, vec.index_select(0, sel), c)
            na, nb = w.shape[1], w.shape[3]
            w = torch.nn.functional.pad(w, [0, 4 - nb, 0, 4 - nb, 0, 4 - na, 0, 4 - na])
            W = W.index_copy(0, sel, w)
    return W


def omx_element_terms(q: Dict[str, Tensor]) -> Dict[str, Tensor]:
    """What the integrals need per element ``(E, ...)``: the table of :data:`_PAIR_COLUMNS`, the exponents and
    weights of the valence and core primitives (``basis``, ``(E, 15)``), the one-center products ``p`` and ``E``
    (:func:`~.gaussian_coulomb.one_center_products`), the one-center energies ``diag`` ``(E, 4)``, ``f1`` and the
    one-center two-electron integrals ``W1`` (eV)."""
    return {**_parameter_terms(q), **_basis_terms(q)}


def _basis_terms(q: Dict[str, Tensor]) -> Dict[str, Tensor]:
    """The terms of :func:`omx_element_terms` of the basis: ``basis``, ``p`` and ``E``."""
    alpha, cs, cp, a_core, c_core = _basis(q)
    p_el, E_el = one_center_products(alpha, cs, cp, 4)
    basis = torch.cat([alpha, cs * primitive_norm(alpha, 0), cp * primitive_norm(alpha, 1), a_core,
                       c_core * primitive_norm(a_core, 0)], -1)
    return {"basis": basis, "p": p_el, "E": E_el}


def _parameter_terms(q: Dict[str, Tensor]) -> Dict[str, Tensor]:
    """The terms of :func:`omx_element_terms` of the other parameters: ``table``, ``diag``, ``f1`` and ``W1``."""
    dtype, device = q["gss"].dtype, q["gss"].device
    extra = {"rho": 0.5 / q["gss"], "is_h": q["is_h"].to(dtype)}
    table = torch.stack([extra[name] if name in extra else q[name] for name in _PAIR_COLUMNS], -1)
    pattern = device_constant(("omx_one_center",), _one_center_pattern, device, dtype)
    G = torch.stack([q[name] for name in ONE_CENTER_KEYS], -1)                    # (E, 5)
    return {"table": table, "diag": torch.stack([q["uss"], q["upp"], q["upp"], q["upp"]], -1), "f1": q["f1"],
            "W1": torch.einsum("eg,gijkl->eijkl", G, pattern) * HARTREE}


def omx_constants(device: torch.device, dtype: torch.dtype) -> Dict[str, Tensor]:
    """The fixed tables of :func:`omx_pair_matrices`: those of the Coulomb integrals, the unit matrix and the
    ``s``/``p`` block pattern of the local energies."""
    out = dict(coulomb_constants(device, dtype))
    out["eye3"] = device_constant(("eye", 3), lambda: np.eye(3), device, dtype)
    out["sp_blocks"] = device_constant(("omx_sp_blocks",), lambda: _SP_BLOCKS, device, dtype)
    return out


def omx_pair_matrices(el: Dict[str, Tensor], c: Dict[str, Tensor], layout: Layout, pos: Tensor, ea: Tensor,
                      has: Tensor, valid: Tensor, k: int, second_order: bool, one_group: int,
                      groups: Optional[List[Tensor]] = None) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """:func:`omx_matrices` from the per-element terms ``el`` (:func:`omx_element_terms`) and the constants ``c``
    (:func:`omx_constants`); batches of fewer than ``one_group`` pairs take their repulsion integrals as one
    padded group, the others by the pair groups of :func:`_pair_groups` (``groups`` where they are known)."""
    dtype = pos.dtype
    hartree = 1.0 / 3.674932248e-2                                                 # HARTREE
    pa, pb = layout.pair_a, layout.pair_b
    n_pairs = int(pa.shape[0])
    mask = torch.nn.functional.pad(has.to(dtype), [0, 4 - k])                       # (N, 4)

    # everything per element that the pairs need, gathered once for each side (columns of _PAIR_COLUMNS)
    eA, eB = take0(ea, pa), take0(ea, pb)
    TA, TB = take0(el["table"], eA), take0(el["table"], eB)
    bpiA, apiA, bcA, acA, fcA, za, rhoA = TA[:, 8], TA[:, 9], TA[:, 10], TA[:, 11], TA[:, 12], TA[:, 13], TA[:, 14]
    bpiB, apiB, bcB, acB, fcB, zb, rhoB = TB[:, 8], TB[:, 9], TB[:, 10], TB[:, 11], TB[:, 12], TB[:, 13], TB[:, 14]
    ussA, uppA, f2A, g1A, g2A, hA = TA[:, 15], TA[:, 16], TA[:, 17], TA[:, 18], TA[:, 19], TA[:, 20]
    ussB, uppB, f2B, g1B, g2B, hB = TB[:, 15], TB[:, 16], TB[:, 17], TB[:, 18], TB[:, 19], TB[:, 20]
    bA, bB = take0(el["basis"], eA), take0(el["basis"], eB)
    ra, rb = take0(pos, pa), take0(pos, pb)
    vec = rb - ra
    R = vec.norm(p=2, dim=-1)
    e = vec / R[:, None]
    mA, mB = take0(mask, pa), take0(mask, pb)
    mAA, mBB, mAB = mA[:, :, None] * mA[:, None, :], mB[:, :, None] * mB[:, None, :], mA[:, :, None] * mB[:, None, :]

    # Gaussian two-center integrals and the Klopman-Ohno factors
    pA, EA, pB, EB = take0(el["p"], eA), take0(el["E"], eA), take0(el["p"], eB), take0(el["E"], eB)
    W = _pair_repulsion(pA, EA, pB, EB, ra - rb, hA > 0.5, hB > 0.5, c, one_group, groups)
    W = W * (mAA[:, :, :, None, None] * mBB[:, None, None, :, :])
    mndo = torch.rsqrt(R * R + (rhoA + rhoB) ** 2)
    f = mndo / W[:, 0, 0, 0, 0]
    W2 = f[:, None, None, None, None] * W
    # the attraction of the products of A by the core of B and of those of B by the core of A, as one batch
    V = _attraction(torch.cat([pA, pB]), torch.cat([EA, EB]), torch.cat([-vec, vec]), c)
    VA = -(zb * f)[:, None, None] * V[:n_pairs] * mAA
    VB = -(za * f)[:, None, None] * V[n_pairs:] * mBB
    e_core = f * za * zb / R

    # overlaps of the valence functions and of the valence functions with the 1s cores
    S = _sp_overlaps(vec, bA[:, 0:3], bA[:, 3:6], bA[:, 6:9], bB[:, 0:3], bB[:, 3:6], bB[:, 6:9], c["eye3"]) * mAB
    s_core = _sp_s_overlaps(torch.cat([vec, -vec]), torch.cat([bA[:, 0:3], bB[:, 0:3]]),
                            torch.cat([bA[:, 3:6], bB[:, 3:6]]), torch.cat([bA[:, 6:9], bB[:, 6:9]]),
                            torch.cat([bB[:, 9:12], bA[:, 9:12]]), torch.cat([bB[:, 12:15], bA[:, 12:15]]))
    s_coreB = s_core[:n_pairs] * mA
    s_coreA = s_core[n_pairs:] * mB

    # resonance integrals in the frame of the bond: sigma along e; a heavy atom bonded to H takes its X-H set;
    # then the core-potential factors of A in the field of the core of B and of B in that of A (eqs 15-17)
    xhA, xhB = (hB > 0.5) & (hA < 0.5), (hA > 0.5) & (hB < 0.5)
    sA_, sB_ = torch.where(xhA[:, None], TA[:, 4:8], TA[:, :4]), torch.where(xhB[:, None], TB[:, 4:8], TB[:, :4])
    bsA, bpA, asA, apA = sA_[:, 0], sA_[:, 1], sA_[:, 2], sA_[:, 3]
    bsB, bpB, asB, apB = sB_[:, 0], sB_[:, 1], sB_[:, 2], sB_[:, 3]
    b1 = torch.stack([bsA, bpA, bsA, bpA, bpiA, TA[:, 0], TA[:, 1], TB[:, 0], TB[:, 1]], -1)
    b2 = torch.stack([bsB, bsB, bpB, bpB, bpiB, bcB, bcB, bcA, bcA], -1)
    a1 = torch.stack([asA, apA, asA, apA, apiA, TA[:, 2], TA[:, 3], TB[:, 2], TB[:, 3]], -1)
    a2 = torch.stack([asB, asB, apB, apB, apiB, acB, acB, acA, acA], -1)
    v = _resonance(R[:, None], b1, b2, a1, a2)
    v_ss, v_ps, v_sp, v_sig, v_pi = v[:, 0], v[:, 1], v[:, 2], v[:, 3], v[:, 4]
    ee = e[:, :, None] * e[:, None, :]
    pp = -v_sig[:, None, None] * ee + v_pi[:, None, None] * (c["eye3"] - ee)
    beta = torch.cat([torch.cat([v_ss[:, None, None], -(v_sp[:, None] * e)[:, None, :]], -1),
                      torch.cat([(v_ps[:, None] * e)[:, :, None], pp], -1)], -2) * mAB

    # effective core potentials of the heavy atoms on the diagonal blocks of their neighbors (eqs 15, 16): A in
    # the field of the core of B, then B in that of A
    sc = torch.stack([s_coreB, s_coreA])
    g = torch.stack([torch.cat([v[:, 5:6], v[:, 6:7] * e], -1) * mA,
                     torch.cat([v[:, 7:8], v[:, 8:9] * -e], -1) * mB])
    Ve = -(sc[:, :, :, None] * g[:, :, None, :] + g[:, :, :, None] * sc[:, :, None, :])
    Ve = Ve - torch.stack([fcB, fcA])[:, :, None, None] * sc[:, :, :, None] * sc[:, :, None, :]
    Ve = Ve * (1.0 - torch.stack([hB, hA]))[:, :, None, None]

    # local one-center energies of each atom in the field of the other (eq 10)
    LA = (torch.diag_embed(torch.stack([ussA, uppA, uppA, uppA], -1))
          - (zb * f)[:, None, None] * W[:, :, :, 0, 0] * c["sp_blocks"]) * mAA
    LB = (torch.diag_embed(torch.stack([ussB, uppB, uppB, uppB], -1))
          - (za * f)[:, None, None] * W[:, 0, 0, :, :] * c["sp_blocks"]) * mBB

    n_atoms = int(ea.shape[0])
    atom_blocks = torch.diag_embed(take0(el["diag"], ea)) * (mask[:, :, None] * mask[:, None, :])
    atom_blocks = atom_blocks.index_add(0, pa, VA + Ve[0]).index_add(0, pb, VB + Ve[1])
    if second_order:
        # two-center second-order terms on the diagonal blocks, in the bond frame of each neighbor (eq 8)
        St = S.transpose(1, 2)
        M_A, M_B = S @ St, St @ S
        tA = LA @ M_A + M_A @ LA - 2.0 * S @ LB @ St
        tB = LB @ M_B + M_B @ LB - 2.0 * St @ LA @ S
        atom_blocks = (atom_blocks.index_add(0, pa, (f2A / 8.0)[:, None, None] * tA)
                       .index_add(0, pb, (f2B / 8.0)[:, None, None] * tB))

    zero_atoms = atom_blocks.new_zeros([n_atoms, k, k])
    S_full = layout.scatter(zero_atoms, S[:, :k, :k])
    beta_full = layout.scatter(zero_atoms, beta[:, :k, :k])
    ones_atom = mask[:, :k, None] * mask[:, None, :k]
    # first-order orthogonalization terms of the one- and two-center blocks (eqs 8, 9)
    phi1 = layout.scatter(take0(el["f1"], ea)[:, None, None] * ones_atom,
                          (0.5 * (g1A + g1B))[:, None, None] * mAB[:, :k, :k])
    X = S_full @ beta_full
    H = layout.scatter(atom_blocks[:, :k, :k], beta[:, :k, :k]) - 0.5 * phi1 * (X + X.transpose(1, 2))
    if second_order:
        # three-center second-order terms of the two-center blocks with p-averaged local energies (eq 9)
        lpA = (LA[:, 1, 1] + LA[:, 2, 2] + LA[:, 3, 3]) / 3.0
        lpB = (LB[:, 1, 1] + LB[:, 2, 2] + LB[:, 3, 3]) / 3.0
        kappa = S * (torch.stack([LA[:, 0, 0], lpA, lpA, lpA], -1)[:, :, None]
                     - torch.stack([LB[:, 0, 0], lpB, lpB, lpB], -1)[:, None, :])
        K = torch.triu(layout.scatter(zero_atoms, kappa[:, :k, :k]), diagonal=1)
        K = K - K.transpose(1, 2)
        phi2 = layout.scatter(zero_atoms, (0.5 * (g2A + g2B))[:, None, None] * mAB[:, :k, :k])
        H = H + phi2 / 8.0 * (K @ S_full - S_full @ K)
    H = (H + torch.diag_embed((~valid).to(dtype) * (1.0e4 / hartree))) * hartree

    W1 = take0(el["W1"], ea)[:, :k, :k, :k, :k]
    m = mask[:, :k]
    W1 = W1 * (m[:, :, None, None, None] * m[:, None, :, None, None] * m[:, None, None, :, None]
               * m[:, None, None, None, :])
    return H, W1, W2[:, :k, :k, :k, :k] * hartree, e_core * hartree


def omx_matrices(q: Dict[str, Tensor], layout: Layout, pos: Tensor, ea: Tensor, has: Tensor, valid: Tensor,
                 k: int, second_order: bool) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """The core Hamiltonian ``(B, n, n)``, the one- and two-center two-electron integrals ``(N, k, k, k, k)``
    and ``(P, k, k, k, k)`` (eV) and the core-core energy of every pair ``(P,)`` (eV) of a batch.

    Parameters
    ----------
    q : dict
        Per-element tensors ``(E,)`` of the parameters (atomic units), the basis (``prim``, ``cs``, ``cp``
        ``(E, 3)``), the core orbital (``core_prim``, ``core_coef`` ``(3,)``), the core charges ``tore`` and
        ``is_h``.
    layout : Layout
        Index maps of the batch (:func:`~.core.make_plan`).
    pos : Tensor
        Positions ``(N, 3)``, bohr.
    ea, has, valid : Tensor
        Element index of every atom, its orbitals ``(N, k)`` and the real basis functions ``(B, n)``.
    k : int
        Orbitals per atom block (1 or 4).
    second_order : bool
        Include the second-order orthogonalization terms (OM2, ODM2).
    """
    return omx_pair_matrices(omx_element_terms(q), omx_constants(pos.device, pos.dtype), layout, pos, ea, has,
                             valid, k, second_order, _ONE_GROUP_PAIRS)


class _Plan:
    """The plan of a batch composition (the outputs of :func:`~.core.make_plan` and the pair groups), how often
    it was evaluated and the graphs of its matrix build on the fast path."""

    def __init__(self, parts: tuple, groups: Optional[List[Tensor]]):
        self.parts, self.groups = parts, groups
        self.uses = 0
        self.graphs: Dict[tuple, object] = {}


def _terms(q: Dict[str, Tensor], kept: Dict[str, object]) -> Dict[str, Tensor]:
    """The element terms of ``q``, from ``kept`` once computed there (or those of the basis kept there)."""
    if "basis_terms" in kept:
        return {**_parameter_terms(q), **kept["basis_terms"]}
    if "terms" not in kept:
        kept["terms"] = omx_element_terms(q)
    return kept["terms"]


def sp_dipole_length(alpha: Tensor, cs: Tensor, cp: Tensor) -> Tensor:
    """``<s| x |p_x>`` (bohr) of the contracted functions of each element ``(E,)``."""
    a = alpha[:, :, None] + alpha[:, None, :]
    w = (cs * primitive_norm(alpha, 0))[:, :, None] * (cp * primitive_norm(alpha, 1))[:, None, :]
    return (w * (math.pi / a) ** 1.5 / (2.0 * a)).sum((-1, -2))


class OMx(ColdStartSCF, InteratomicPotential):
    """An OMx or ODMx calculation: restricted (closed shell) or unrestricted SCF with the integrals of
    :func:`omx_matrices`, plus the dispersion energy of the method.

    Parameters
    ----------
    trainable : sequence of str, optional
        Parameter groups (names of :data:`ALL_KEYS`, or ``"all"``) to refit as ``torch.nn.Parameter`` tables
        over the elements.
    unrestricted : bool, optional
        Force spin-unrestricted SCF even for closed shells (default: only open shells are unrestricted).
    response : str, optional
        When the converged density carries its coupled-perturbed response: ``"auto"`` (in training with
        trainable parameters), ``"always"`` (whenever gradients are taken) or ``"never"``.
    max_iter : int, optional
        Largest number of SCF iterations, 300.
    tol_density, tol_energy : float, optional
        SCF convergence on the density (RMS change) and the energy (eV), 1e-9 and 1e-10. A float32 model with
        ``pure_float32`` iterates in float32 with the thresholds raised to its round-off (see
        :class:`~.nddo.NDDO`).
    scf_starts : sequence of (float, int), optional
        SCF runs of a cold start as (initial Fermi temperature in eV, annealing iterations); per structure the
        lowest solution is kept (see :class:`~.nddo.NDDO`).
    restart_gap : float, optional
        The runs after the first take place where the first solution has a HOMO-LUMO gap below this (eV),
        did not converge or is an open shell; 6.5.
    search_starts : int, optional
        Further SCF runs from perturbed initial densities, 0.
    scf_stability : bool, optional
        Follow the solution of each start of a cold start out of saddle points of the energy (see
        :class:`~xnn.sqmnn.models.nddo.NDDO`), ``False``.
    dispersion : bool or dict, optional
        The D3(BJ) and three-body dispersion term: ``True`` for the method's own parameters (the default of
        ODM2 and ODM3), ``False`` for none (the default of OM2 and OM3), or a dict of ``s6, s8, a1, a2, s9``.
    use_fast : bool or str, optional
        The fast path (see :meth:`set_use_fast`), ``"auto"``.
    """

    #: Method name (the key of :data:`~xnn.sqmnn.common.omx_tables.PARAMETERS`).
    method = ""
    #: Second-order orthogonalization terms (OM2, ODM2).
    second_order = True
    #: Heats of formation from the atomization energy taken as the enthalpy at 298 K (OM2, OM3).
    heats_of_formation = True

    def __init__(self, trainable: Sequence[str] = (), unrestricted: bool = False, response: str = "auto",
                 max_iter: int = 300, tol_density: float = 1e-9, tol_energy: float = 1e-10,
                 scf_starts: Sequence = ((0.0, 0), (1.0, 80), (2.0, 25)), restart_gap: float = 6.5,
                 search_starts: int = 0, dispersion: Union[bool, Dict[str, float], None] = None,
                 use_fast="auto", scf_stability: bool = False):
        super().__init__()
        self.cutoff = 0.1                      # all atom pairs are formed inside the model
        self.unrestricted = bool(unrestricted)
        if response not in ("auto", "always", "never"):
            raise ValueError("response must be 'auto', 'always' or 'never'")
        self.response = response
        self.max_iter, self.tol_density, self.tol_energy = int(max_iter), float(tol_density), float(tol_energy)
        self.scf_starts = tuple((float(kt), int(n)) for kt, n in scf_starts)
        self.restart_gap = float(restart_gap)
        self.search_starts = int(search_starts)
        self.scf_stability = bool(scf_stability)
        self.last_scf = None
        self.supported = tables.ELEMENTS
        self._scf_graphs = SCFGraphCache(capacity=16)
        self._plans: Dict[tuple, _Plan] = {}
        self._element_sets: Dict[tuple, Tuple[Dict[str, Tensor], Dict[str, object]]] = {}
        # the dtype of the kept plans, graphs and element quantities (dropped when ``pure_float32`` is switched)
        self._state_dtype = torch.float64
        self.set_use_fast(use_fast)

        table = torch.zeros(len(ALL_KEYS), _MAX_Z + 1, dtype=torch.float64)
        for z in tables.ELEMENTS:
            values = tables.PARAMETERS[self.method][z] + tables.ONE_CENTER[z]
            table[:, z] = torch.tensor(values, dtype=torch.float64)
        self.register_buffer("element_table", table)
        prim = torch.zeros(3, _MAX_Z + 1, 3, dtype=torch.float64)
        for z, (a, s, p) in tables.BASIS.items():
            prim[0, z], prim[1, z] = torch.tensor(a, dtype=torch.float64), torch.tensor(s, dtype=torch.float64)
            if p:
                prim[2, z] = torch.tensor(p, dtype=torch.float64)
        self.register_buffer("basis_table", prim, persistent=False)
        groups = set(trainable or ())
        if "all" in groups:
            groups = set(ALL_KEYS)
        unknown = groups - set(ALL_KEYS)
        if unknown:
            raise ValueError(f"unknown trainable groups {sorted(unknown)}")
        self.trainable_groups = tuple(name for name in ALL_KEYS if name in groups)
        self.params = nn.ParameterDict({name: nn.Parameter(table[ALL_KEYS.index(name)].clone())
                                        for name in self.trainable_groups})

        if dispersion is None:
            dispersion = self.method in tables.DISPERSION
        if dispersion is True:
            if self.method not in tables.DISPERSION:
                raise ValueError(f"{self.method} has no dispersion parameters of its own; give them as a dict")
            dispersion = dict(zip(("s6", "s8", "a1", "a2", "s9"), tables.DISPERSION[self.method]))
        self.d3 = None
        if dispersion:
            from xnn.common.models.d3 import DFTD3
            given = dict(dispersion)
            unknown = set(given) - {"s6", "s8", "a1", "a2", "s9"}
            if unknown:
                raise ValueError(f"unknown dispersion parameters {sorted(unknown)}")
            # the pair, triple and coordination-number cutoffs of the original D3 program, with the
            # tables in float64 whatever the default dtype, as the rest of the model computes
            previous = torch.get_default_dtype()
            torch.set_default_dtype(torch.float64)
            try:
                self.d3 = DFTD3(damping="bj", s6=float(given.get("s6", 1.0)), s8=float(given["s8"]),
                                a1=float(given["a1"]), a2=float(given["a2"]), s9=float(given.get("s9", 1.0)),
                                references="2010", cutoff_pair=math.sqrt(9000.0) * BOHR,
                                cutoff_triple=40.0 * BOHR, cutoff_cn=40.0 * BOHR)
            finally:
                torch.set_default_dtype(previous)

    @classmethod
    def from_config(cls, cfg) -> "OMx":
        """Build from a :class:`~xnn.common.config.schema.ModelConfig`.

        Options in ``cfg.extra``: ``trainable``, ``unrestricted``, ``response``, ``max_iter``, ``tol_density``,
        ``tol_energy``, ``scf_starts``, ``restart_gap``, ``search_starts``, ``scf_stability``, ``dispersion``,
        ``use_fast``.
        """
        from xnn.common.config.options import model_options
        extra = model_options(cfg)
        keys = ("trainable", "unrestricted", "response", "max_iter", "tol_density", "tol_energy", "scf_starts",
                "restart_gap", "search_starts", "scf_stability", "dispersion", "use_fast")
        return cls(**{key: extra[key] for key in keys if key in extra})

    def element_parameter(self, name: str) -> Tensor:
        """The values ``(Z_max + 1,)`` of a parameter over the elements (the trainable copy where trained), in
        the units of :mod:`~xnn.sqmnn.common.omx_tables`."""
        if name in self.params:
            return self.params[name]
        return self.element_table[ALL_KEYS.index(name)]

    def _element_quantities(self, uz: Sequence[int]) -> Dict[str, Tensor]:
        idx, base, occupations = self._element_base(uz)
        return self._parameter_values(idx, base, occupations, ALL_KEYS)

    def _element_base(self, uz: Sequence[int]) -> Tuple[Tensor, Dict[str, Tensor], Tuple[Tensor, Tensor]]:
        """The indices of the elements ``uz``, their quantities other than the parameters (basis, core orbital,
        core charges) and the s and p occupations of their isolated atoms."""
        device = self.element_table.device
        idx = torch.as_tensor(list(uz), device=device)
        q: Dict[str, Tensor] = {}
        # in the dtype the model computes in, whatever that of the tables
        dtype = self.work_dtype()
        q["prim"], q["cs"], q["cp"] = (self.basis_table[j].index_select(0, idx).to(dtype) for j in range(3))
        q["core_prim"] = torch.tensor(STO_NG[(1, 0, 3)][0], dtype=dtype, device=device)
        q["core_coef"] = torch.tensor(STO_NG[(1, 0, 3)][1], dtype=dtype, device=device)
        q["tore"] = torch.tensor([tables.CORE_CHARGE[v] for v in uz], dtype=dtype, device=device)
        q["is_h"] = idx == 1
        q["n_orb"] = torch.where(q["is_h"], 1, 4)
        ios = torch.tensor([float(el.OCC_S[v]) for v in uz], dtype=dtype, device=device)
        iop = torch.tensor([float(el.OCC_P[v]) for v in uz], dtype=dtype, device=device)
        return idx, q, (ios, iop)

    def _parameter_values(self, idx: Tensor, base: Dict[str, Tensor], occupations: Tuple[Tensor, Tensor],
                          names: Sequence[str]) -> Dict[str, Tensor]:
        """``base`` with the values of the parameters ``names`` at the elements ``idx`` (atomic units) and the
        energies of the isolated atoms."""
        dtype = self.work_dtype()
        q = {name: self.element_parameter(name).index_select(0, idx).to(dtype)
             * (1.0 / HARTREE if name in _ENERGIES else 1.0) for name in names}
        q = {**base, **q} if len(names) < len(ALL_KEYS) else {**q, **base}
        # energy of the isolated atom (hartree): the one-center terms of its ground configuration
        ios, iop = occupations
        gssc, gspc, gp2c, gppc, hspc = isolated_atom_coefficients(ios, iop)
        q["eisol"] = (q["uss"] * ios + q["upp"] * iop + q["gss"] * gssc + q["gpp"] * gppc + q["gsp"] * gspc
                      + q["gp2"] * gp2c + q["hsp"] * hspc)
        return q

    def _element_set(self, uz: List[int]) -> Tuple[Dict[str, Tensor], Dict[str, object]]:
        """The quantities of the elements ``uz`` and a dict for what is derived from them alone, kept per element
        set (rebuilt when a parameter or table changes). While parameter gradients are taken, the trained
        parameters are taken anew in every call, and the derived quantities are kept only where none depends on
        them."""
        trained = [name for name, p in self.params.items() if p.requires_grad] if torch.is_grad_enabled() else []
        moving = {id(self.params[name]) for name in trained}
        state = tuple((t.data_ptr(), t._version) for t in (*self.parameters(), *self.buffers())
                      if id(t) not in moving)
        key = (tuple(uz), tuple(trained), state, self.work_dtype())
        entry = self._element_sets.get(key)
        if entry is None:
            if len(self._element_sets) >= 16:
                self._element_sets.clear()
            with torch.no_grad():
                idx, base, occupations = self._element_base(uz)
                q = self._parameter_values(idx, base, occupations, ALL_KEYS)
            kept: Optional[Dict[str, object]] = {}
            if trained:
                kept = self._shared_terms(q, trained)
            entry = self._element_sets[key] = (idx, q, occupations, kept)
        idx, q, occupations, kept = entry
        if not trained:
            return q, kept
        q = self._parameter_values(idx, q, occupations, trained)
        return q, ({} if kept is None else kept)

    def _shared_terms(self, q: Dict[str, Tensor], trained: List[str]) -> Optional[Dict[str, object]]:
        """The element terms of the basis and ``d_sp`` of ``q`` where they depend on none of the parameters
        ``trained`` (else ``None``: they are derived anew in every call)."""
        with torch.enable_grad():
            probe = dict(q)
            for name in trained:
                probe[name] = q[name].detach().requires_grad_()
            basis_terms = _basis_terms(probe)
            alpha, cs, cp, _, _ = _basis(probe)
            d_sp = sp_dipole_length(alpha, cs, cp)
        if d_sp.requires_grad or any(t.requires_grad for t in basis_terms.values()):
            return None
        return {"basis_terms": basis_terms, "d_sp": d_sp}

    def export_core(self) -> nn.Module:
        """The scriptable core of :func:`~xnn.common.deploy.export_torchscript_potential` (see
        :class:`~.omx_export.OMxExport`): this model's tables on its device, one molecule per call."""
        from .omx_export import OMxExport
        return OMxExport(self)

    def set_use_fast(self, use_fast) -> "OMx":
        """Choose the fast path: ``True``, ``False`` or ``"auto"``.

        On a GPU a batch composition evaluated more than :data:`~.scf.CAPTURE_AFTER` times replays CUDA graphs of
        its matrix build (with its derivatives to second order), of the iterations of its first SCF run and of its
        density response; the graphs compute what the launched kernels compute. ``"auto"`` takes the fast path
        where the largest structure of a batch is below the size of :data:`AUTO_POLICY`
        (:data:`AUTO_POLICY_TRAINING` in training mode).
        """
        self.use_fast = resolve_use_fast(use_fast)
        return self

    def _graph_cache(self, device: torch.device, z: Tensor, batch: Tensor,
                     n_struct: int) -> Tuple[Union[SCFGraphCache, None], tuple]:
        """The graph cache and the key of a batch (its composition) where it takes the fast path."""
        if self.use_fast is False or device.type != "cuda":
            return None, ()
        key = _composition(z, batch) + (n_struct,)
        if self.use_fast == "auto":
            largest = max(Counter(key[1]).values())
            policy = AUTO_POLICY_TRAINING if self.training else AUTO_POLICY
            if not policy.decide(device, torch.float64, largest * (largest - 1)):
                return None, ()
        return self._scf_graphs, key

    def _fast_plan(self, key: tuple, z: Tensor, batch: Tensor, n_struct: int, lookup: Tensor,
                   q: Dict[str, Tensor]) -> _Plan:
        """The plan of a composition, made once (the most recent compositions are kept)."""
        plan = self._plans.pop(key, None)
        if plan is None:
            parts = make_plan(z, batch, n_struct, lookup, q["n_orb"], -1)
            ea, pa, pb = parts[0], parts[3], parts[4]
            groups = None
            if pa.shape[0] >= _ONE_GROUP_PAIRS:
                h = take0(q["is_h"], ea)
                groups = _pair_groups(take0(h, pa), take0(h, pb))
            plan = _Plan(parts, groups)
        self._plans[key] = plan                                    # most recent last
        while len(self._plans) > self._scf_graphs.capacity:
            self._plans.pop(next(iter(self._plans)))
        plan.uses += 1
        return plan

    def _fast_matrices(self, plan: _Plan, terms: Dict[str, Tensor], pos: Tensor,
                       second: bool) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        """:func:`omx_matrices` of a planned composition (the element ``terms`` of :func:`omx_element_terms`),
        from the graphs of its build where they are captured."""
        names = sorted(terms)
        c = omx_constants(pos.device, pos.dtype)
        ea, _, k, _, _, layout, has, valid = plan.parts

        def build(positions, *values):
            return omx_pair_matrices(dict(zip(names, values)), c, layout, positions, ea, has, valid, k, second,
                                     _ONE_GROUP_PAIRS, plan.groups)
        inputs = [pos] + [terms[name] for name in names]
        return self._graphed(plan, (second,), build, inputs)

    def _graphed(self, plan: _Plan, kind: tuple, fn, inputs: List[Tensor]) -> tuple:
        """``fn(*inputs)`` of a planned composition, from its graphs where they are captured (after
        :data:`~.scf.CAPTURE_AFTER` evaluations, while the graphs have room and where ``fn`` does not synchronize);
        ``kind`` and the inputs that require gradients name the graphs."""
        kind = kind + tuple(x.requires_grad for x in inputs)
        graph = plan.graphs.get(kind)
        if graph is None and plan.uses > CAPTURE_AFTER and self._scf_graphs.room():
            def work():
                with torch.enable_grad():
                    xs = [x.detach().clone().requires_grad_(x.requires_grad) for x in inputs]
                    outs = [o for o in fn(*xs) if o.requires_grad]
                    need = [x for x in xs if x.requires_grad]
                    if outs and need:
                        torch.autograd.grad(outs, need, [torch.ones_like(o) for o in outs], allow_unused=True)
            graph = False if synchronizes(work) else self._scf_graphs.charged(lambda: GraphedFunction(fn, inputs))
            plan.graphs[kind] = graph
        if not graph:
            return tuple(fn(*inputs))
        out = replay(graph, inputs)
        if graph.wants_second:
            # the differentiable derivatives were asked for (force training): their graphs, where memory allows
            if self._scf_graphs.room():
                self._scf_graphs.charged(graph.capture_second, graph)
            else:
                graph.wants_second = False
        return tuple(out)

    def _use_response(self) -> bool:
        if self.response == "never":
            return False
        if self.response == "always":
            return torch.is_grad_enabled()
        return self.training and torch.is_grad_enabled() and any(p.requires_grad for p in self.params.values())

    def forward(self, data: AtomicGraph) -> Dict[str, Tensor]:
        """Total energies, charges, dipoles and orbital energies of a batch of molecules."""
        dtype = self.work_dtype()
        if dtype != self._state_dtype:
            # the plans, graphs and element quantities kept in the other dtype
            self._scf_graphs.clear()
            self._plans.clear()
            self._element_sets.clear()
            self._state_dtype = dtype
        pos = data.pos.to(dtype)
        z = data.atomic_numbers.long()
        batch = data.batch
        n_struct = data.num_graphs
        device = pos.device
        uz = sorted(set(z.tolist()))
        missing = sorted(set(uz) - set(self.supported))
        if missing:
            raise ValueError(f"{type(self).__name__} has no parameters for Z = {missing}")
        require_molecular(data, "an OMx model")
        q, kept = self._element_set(uz)
        if "d_sp" not in kept:
            alpha, cs, cp, _, _ = _basis(q)
            kept["d_sp"] = sp_dipole_length(alpha, cs, cp)
        lookup = torch.full((el.MAX_Z + 1,), -1, dtype=torch.long, device=device)
        lookup[torch.as_tensor(uz, device=device)] = torch.arange(len(uz), device=device)
        second = self.second_order or any(name in self.params for name in ("f2", "g2"))
        graph_cache, graph_key = self._graph_cache(device, z, batch, n_struct)
        if graph_cache is None:
            if device.type == "cpu":
                # the index maps of a composition kept across calls (repeated evaluations, molecular dynamics)
                plan = self._fast_plan(("cpu",) + _composition(z, batch) + (n_struct,), z, batch, n_struct, lookup,
                                       q)
                ea, n_orb, k, pa, pb, layout, has, valid = plan.parts
            else:
                ea, n_orb, k, pa, pb, layout, has, valid = make_plan(z, batch, n_struct, lookup, q["n_orb"], -1)
            need_grad = torch.is_grad_enabled() and (pos.requires_grad
                                                     or any(p.requires_grad for p in self.params.values()))
            if omx_host.fits(pos, int(pa.shape[0]), need_grad):
                # small molecules without gradients: the same build in NumPy, the pairs in their groups (NumPy
                # pays for the padded arithmetic, not for more operations), or in C++ where the kernels are on
                build = (omx_cpp.pair_matrices if self._kernels() and omx_cpp.available()
                         else omx_host.pair_matrices)
                H, W1, W2, e_core_pair = build(_terms(q, kept), layout, pos / BOHR, ea, has, valid, k, second, 0)
            else:
                H, W1, W2, e_core_pair = omx_matrices(q, layout, pos / BOHR, ea, has, valid, k, second)
        else:
            plan = self._fast_plan(graph_key, z, batch, n_struct, lookup, q)
            ea, n_orb, k, pa, pb, layout, has, valid = plan.parts
            H, W1, W2, e_core_pair = self._fast_matrices(plan, _terms(q, kept), pos / BOHR, second)

        tore = take0(q["tore"], ea)
        charge = (data.total_charge.to(dtype) if data.total_charge is not None
                  else torch.zeros(n_struct, dtype=dtype, device=device))
        n_e, n_alpha, n_beta, uhf = electron_counts(tore, batch, n_struct, charge, data.spin_multiplicity,
                                                    self.unrestricted)
        shells = torch.as_tensor([0, 1, 1, 1][:k], device=device)
        occ_ref = torch.stack([q["tore"] / q["n_orb"], torch.where(q["is_h"], 0.0, q["tore"] / 4.0),
                               torch.zeros_like(q["tore"])], -1)
        guess = initial_guess(occ_ref, ea, shells, has, batch, n_struct, n_e, layout, int(pa.shape[0]), k)
        with torch.no_grad():
            Hd, W1d, W2d = H.detach(), W1.detach(), W2.detach()
            open_shell = (n_alpha != n_beta) | self.unrestricted
            if uhf and not self.unrestricted and not bool(open_shell.all()):
                # closed shells restricted, apart from the open shells, in the unrestricted form
                graph_cache = None
                result = None
                for part, spin in ((~open_shell, False), (open_shell, True)):
                    idx = part.nonzero().squeeze(-1)
                    sub, H_s, W1_s, W2_s, _ = restrict(layout, idx, Hd, W1d, W2d, None)
                    r = unrestricted_form(self._cold_scf(sub, H_s, W1_s, W2_s, n_alpha[idx], n_beta[idx], spin,
                                                         open_shell[idx], guess[idx]))
                    result = put_structures(empty_result(n_struct, r) if result is None else result, r, idx)
            else:
                result = self._cold_scf(layout, Hd, W1d, W2d, n_alpha, n_beta, uhf, open_shell, guess, None,
                                        graph_cache, graph_key)
        self.last_scf = result
        if self._use_response():
            P = SCFDensity.apply(H, W1, W2, result, layout, uhf, 1e-10, graph_cache, graph_key)
        else:
            P = result.densities
        zeros = pos.new_zeros(pos.shape[0])
        homo_vec, homo_spin = homo_orbitals(result)
        d_sp = take0(kept["d_sp"], ea)
        mass = take0(device_constant(("atomic_mass",), lambda: el.ATOMIC_MASS, device, dtype), z)
        factors = (device_constant(("dipole_factors",), dipole_factors, device, dtype),
                   device_constant(("sp_mask",), lambda: _hybrid_mask("sp"), device, dtype),
                   device_constant(("pd_mask",), lambda: _hybrid_mask("pd"), device, dtype))

        def outputs(H, W1, W2, P, e_core_pair, homo_vec, homo_spin, d_sp, tore, mass, charge, pos):
            res = energy_outputs(layout, H, W1, W2, P, uhf, e_core_pair, pa, pb, batch, n_struct, zeros, zeros,
                                 zeros, None, homo_vec, homo_spin, self._kernels())
            charges, dipole = charges_and_dipole(layout, P, uhf, tore, k, *factors, d_sp, zeros, n_orb, mass, batch,
                                                 n_struct, charge, pos)
            return (res["node_energy"], res["total_energy"], res["electronic_energy"], res["core_core_energy"],
                    res["homo_energy"], charges, dipole)
        inputs = [H, W1, W2, P, e_core_pair, homo_vec, homo_spin, d_sp, tore, mass, charge, pos]
        if graph_cache is None:
            values = outputs(*inputs)
        else:
            # the outputs and their derivatives from the composition's graphs too
            values = self._graphed(plan, ("outputs", uhf), outputs, inputs)
        node_energy, energy, e_el, e_core, homo_energy, charges, dipole = values
        out = {"electronic_energy": e_el, "core_core_energy": e_core, "scf_energy": energy}
        if self.d3 is not None:
            from xnn.common.models.electrostatics import all_pairs
            src, dst = all_pairs(batch)
            disp = self.d3.to(dtype).evaluate(z, pos, torch.stack([src, dst]), pos[dst] - pos[src], batch, n_struct,
                                              pos.new_zeros(n_struct, 3, 3),
                                              torch.zeros(n_struct, 3, dtype=torch.bool, device=device), charge)
            e_disp = torch.zeros_like(energy).index_add(0, batch, disp["node_energy"])
            node_energy = node_energy + disp["node_energy"]
            energy = energy + e_disp
            out["dispersion_energy"] = e_disp
        # atomization energy at 0 K without zero-point energy; OMx's heats of formation take it as the enthalpy
        # of atomization at 298 K
        e_atoms = torch.zeros_like(energy).index_add(0, batch, take0(q["eisol"], ea)) * HARTREE
        out["atomization_energy"] = e_atoms - energy
        if self.heats_of_formation:
            heat = take0(device_constant(("atom_heat",), lambda: el.ATOM_HEAT, device, dtype), z)
            out["heat_of_formation"] = ((energy - e_atoms) * EV_TO_KCAL
                                        + torch.zeros_like(energy).index_add(0, batch, heat))
        out.update({"node_energy": node_energy, "energy": energy, "total_energy": energy, "charges": charges,
                    "dipole": dipole, "homo_energy": homo_energy, "ionization_potential": -homo_energy,
                    "scf_converged": result.converged})
        return out


@register_model("om2")
class OM2(OMx):
    """OM2 (Weber and Thiel, Theor. Chem. Acc. 103, 495 (2000)), parameters of Dral et al. (2016)."""
    method = "om2"


@register_model("om3")
class OM3(OMx):
    """OM3 (Scholten, PhD thesis, Düsseldorf (2003)): OM2 without the second-order orthogonalization terms."""
    method = "om3"
    second_order = False


@register_model("odm2")
class ODM2(OMx):
    """ODM2 (Dral, Wu and Thiel, J. Chem. Theory Comput. 15, 1743 (2019)): the OM2 Hamiltonian with D3T."""
    method = "odm2"
    heats_of_formation = False


@register_model("odm3")
class ODM3(OMx):
    """ODM3 (Dral, Wu and Thiel, J. Chem. Theory Comput. 15, 1743 (2019)): the OM3 Hamiltonian with D3T."""
    method = "odm3"
    second_order = False
    heats_of_formation = False
