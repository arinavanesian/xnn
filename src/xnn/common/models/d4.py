"""D4 London dispersion: a charge-dependent correction for any xnn model.

Implements the D4 model of Caldeweyher *et al.*, *J. Chem. Phys.* **150**,
154122 (2019) (doi:10.1063/1.5090222) in pure PyTorch, as an additive
energy term that combines with every xnn model family -- a GNN, SchNet, a
dense neural network or a classical force field -- and deploys through the same
channels (PyTorch, TorchScript, ASE, LAMMPS). In the paper's terms this is the
default *D4 model*: EEQ partial charges, BJ (rational) damping for the
two-body term and the approximate Axilrod-Teller-Muto three-body term
(``bj-eeq-atm``).

The model, equation by equation (atomic units; the paper's numbering)
----------------------------------------------------------------------
* **Coordination number** (eq 6): an error-function count of neighbors,
  weighted by a Pauling-electronegativity factor,

      CN_A = sum_B  delta^EN_AB/2 (1 + erf(-k0 (R_AB - R^cov_AB) / R^cov_AB)),
      delta^EN_AB = k1 exp(-(abs(EN_A - EN_B) + k2)^2 / k3),

  with ``k0 = 7.5``, ``k1 = 4.10451``, ``k2 = 19.08857``, ``k3 = 2 * 11.28174^2``
  and ``R^cov_AB`` the sum of the (4/3-scaled) Pyykko covalent radii.
* **EEQ partial charges** (eqs 11-16): the electronegativity-equilibration
  charges of Gaussian charge densities of width ``a_A``, obtained from the
  linear system ``[[A, 1], [1^T, 0]] [q, lambda] = [X, q_tot]`` with
  ``A_AA = J_A + 2 gamma_AA / sqrt(pi)`` (``gamma_AB = (a_A^2 + a_B^2)^-1/2``),
  ``A_AB = erf(gamma_AB R_AB) / R_AB`` and ``X_A = -EN_A + kappa_A sqrt(mCN_A)``,
  where ``mCN`` is the plain (electronegativity-free) error-function CN of
  eq 14, softly capped at 8. For periodic structures the ``1/r`` matrix is
  Ewald-summed.
* **Charge scaling** (eqs 2-4): every reference polarizability is scaled by
  ``zeta(z, z_ref) = exp(beta1 [1 - exp(gamma_A [1 - z_ref / z])])`` with
  ``z = Z_eff + q`` (``beta1 = 3``, ``gamma_A`` twice the element's chemical
  hardness).
* **Reference polarizabilities** (eq 5): the atom-in-molecule dynamic
  polarizabilities are partitioned out of the TD-DFT (PBE38/daug-def2-QZVP)
  polarizabilities of the reference systems ``A_m X_n`` by subtracting the
  charge-scaled contribution of the ``X_n`` atoms.
* **Gaussian CN weighting** (eqs 7-8): ``alpha_A(i omega) = sum_ref
  W_A,ref alpha_A,ref(i omega)`` with normalized weights
  ``sum_j^{N^s} exp(-beta2 j (CN_A - CN_A,ref)^2)`` (``beta2 = 6``; ``N^s``
  grows where reference CNs cluster, fig 4).
* **Casimir-Polder integration** (eqs 1, 9): ``C6^AB = 3/pi int alpha_A(i w)
  alpha_B(i w) dw`` on the fixed 23-point trapezoid grid.
* **Two-body energy** (eqs 18-21): ``E = -sum_AB sum_n=6,8 s_n C_n^AB /
  (R_AB^n + R_0^n)`` with ``R_0 = a1 sqrt(C8/C6) + a2`` and
  ``C8 = 3 C6 sqrt(Q_A Q_B)`` (``Q`` the ``<r^4>/<r^2>`` factors).
* **Three-body ATM energy** (eqs 22-27): ``E = s9 sum_ABC C9^ABC (3 cos
  cos cos + 1) / (R_AB R_BC R_CA)^3 / (1 + 6 (R_0^ABC / R_ABC)^16)`` with
  ``C9 = sqrt(C6 C6 C6)`` built from *neutral* (``q = 0``) polarizabilities.

Fidelity
--------
An independent implementation, written from the paper and from the
observed behavior of the reference code `dftd4 <https://github.com/dftd4/dftd4>`_
(not copied, and never imported here). The conventions
that the paper leaves to the code are reproduced so that energies, forces,
virials, charges, coordination numbers, C6 coefficients and polarizabilities
match ``dftd4`` to floating-point precision (``tests/common/test_d4.py`` and
``notebooks/fidelity_checks/common/d4/d4_verification.ipynb``): the ``N^s`` bookkeeping
of eq 8 and its fallback to the highest-CN reference when every Gaussian
weight underflows, the soft CN cap in the EEQ model (and its absence in the
D4 CN), the effective nuclear charges of the reference systems, the ``q =
0`` C6 coefficients of the ATM term, the real-space cutoffs (60 / 40 / 30 /
25 bohr for pairs / triples / CN / EEQ-CN) with the optional quintic
switching windows, and the Ewald conventions of the periodic EEQ (the
automatic splitting parameter, the fixed real- and reciprocal-space windows,
the Wigner-Seitz image averaging).

The element and reference data (``d4_reference.npz`` next to this file) are
the numerical values published with the D4 method (TD-DFT polarizabilities,
reference coordination numbers and charges, element constants), extracted
from the dftd4 / multicharge / mctc-lib sources by
``tools/build_d4_reference.py``.

Units and cutoffs
-----------------
Like every xnn model the public interfaces take Angstrom and return eV;
internally the model works in atomic units with CODATA-2018 conversion
factors. The D4 cutoffs (default: the upstream 60 / 40 / 30 / 25 bohr) set
the neighbor-list radius of :class:`D4Dispersion` (``model.cutoff``), so a
wrapped short-range model receives only the edges within *its* own cutoff.
For condensed-phase MLIP training, shorter D4 cutoffs (10-15 Angstrom) with
a switching window are the sensible choice; the defaults reproduce
``dftd4`` exactly.
"""
# NOTE: deliberately no ``from __future__ import annotations``: TorchScript
# resolves the annotations of the exported methods at compile time.
import math
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch import Tensor, nn

from . import cpu_extension
from .constants import ExactFloat64Constants, register_constant
from .dispersion import (
    BOHR,
    HARTREE,
    PAIR_BLOCK,
    PAIR_BLOCKS_FROM,
    DispersionCorrection,
    edge_cell_shifts,
    evaluate_on_graph,
    gaussian_reference_weights,
    options_from_extra,
    switching_function,
    three_body_energy,
    three_body_energy_chunked,
)
from .eeq import EEQReuse, EEQSystem, eeq_charges_large, ewald_alpha, lu_solve_implicit, reciprocal_vectors
from .fast import FastPathModule
from .ops import cell_volume, scatter_sum, structure_sum
from .registry import register_model

# D4 model constants
_KCN = 7.5                     # steepness k0 of the CN counting function
_K4 = 4.10451                  # electronegativity factor k1 (paper eq 6)
_K5 = 19.08857                 # k2
_K6 = 2.0 * 11.28174 ** 2      # k3
_EEQ_CN_MAX = 8.0              # soft cap of the EEQ coordination number
_EEQ_CN_REG = 1.0e-14          # regularizer of sqrt(CN) in the EEQ RHS
_WS_TOL = 0.01                 # bohr^2, tie tolerance of equivalent images
_EWALD_REP = 2                 # +-2 real / reciprocal lattice windows
_MAX_Z_EEQ = 103               # EEQ parameters exist up to Lr

# upstream default real-space cutoffs, in bohr
_CUTOFF_PAIR_AU = 60.0
_CUTOFF_TRIPLE_AU = 40.0
_CUTOFF_CN_AU = 30.0
_CUTOFF_EEQ_CN_AU = 25.0
_MIN_CUTOFF_EEQ_AU = 20.0      # shortest real-space range of the large-regime EEQ split
#: default real-space range of the large-regime Ewald split (Angstrom): the
#: reciprocal set shrinks as r^-3 and the operator is about four times cheaper
#: than at 12 A, while the charges agree to 2e-10 e
DEFAULT_CUTOFF_EEQ = 16.0
#: ``regime="auto"`` switches from the dense (bit-exact) EEQ path to the
#: large-system operator above these atom counts (dense memory: about 7 kB
#: per pair for a periodic cell, 64 B per pair for a molecule)
AUTO_LARGE_PERIODIC = 500
AUTO_LARGE_MOLECULAR = 6000
REGIMES = ("auto", "dense", "large")

# PBE0-D4 (bj-eeq-atm) damping parameters, paper / dftd4 parameter set
PBE0_D4 = {"s6": 1.0, "s8": 1.20065498, "a1": 0.40085597, "a2": 5.02928789,
           "s9": 1.0, "alp": 16.0}

# Casimir-Polder frequency grid (hartree) and trapezoid weights (paper eq 9)
_FREQ = [0.000001, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0,
         1.2, 1.4, 1.6, 1.8, 2.0, 2.5, 3.0, 4.0, 5.0, 7.5, 10.0]
_CP_WEIGHTS = [0.5 * ((_FREQ[k] - _FREQ[k - 1] if k > 0 else 0.0)
                      + (_FREQ[k + 1] - _FREQ[k] if k < len(_FREQ) - 1 else 0.0))
               for k in range(len(_FREQ))]


def _load_reference() -> dict:
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "d4_reference.npz")
    with np.load(path) as f:
        return {k: f[k] for k in f.files}


def _zeta_np(a: float, c: np.ndarray, qref: np.ndarray, qmod: np.ndarray) -> np.ndarray:
    """Charge-scaling function of paper eq 2 (NumPy, for the reference setup)."""
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        scaled = np.exp(a * (1.0 - np.exp(c * (1.0 - qref / qmod))))
    return np.where(qmod < 0.0, np.exp(a), scaled)


def _erf_count(r: Tensor, rc: Tensor, kcn: float) -> Tensor:
    """Error-function counting function ``(1 + erf(-k0 (r - rc) / rc)) / 2``."""
    return 0.5 * (1.0 + torch.erf(-kcn * (r - rc) / rc))


def _ewald_rec_term(g: float, alpha: float, vol: float) -> float:
    """Magnitude of a reciprocal-space Ewald term at wave-vector length ``g``."""
    return 4.0 * math.pi * math.exp(-0.25 * g * g / (alpha * alpha)) / (vol * g * g)


def _ewald_dir_term(r: float, alpha: float) -> float:
    """Magnitude of a real-space Ewald term at distance ``r``."""
    return math.erfc(alpha * r) / r


def _ewald_balance(alpha: float, rlen: float, dlen: float, vol: float) -> float:
    """Decay of the reciprocal sum (4 -> 5 shortest G) minus that of the real
    sum (2 -> 3 shortest lattice vectors); its root is the splitting parameter."""
    return ((_ewald_rec_term(4.0 * rlen, alpha, vol) - _ewald_rec_term(5.0 * rlen, alpha, vol))
            - (_ewald_dir_term(2.0 * dlen, alpha) - _ewald_dir_term(3.0 * dlen, alpha)))


def _ewald_alpha(rlen: float, dlen: float, vol: float) -> float:
    """Ewald splitting parameter balancing real- and reciprocal-space decay.

    Doubles ``alpha`` from 1e-8 until the balance changes sign, then bisects
    to ``sqrt(eps)``; the fixed +-2 summation windows of the periodic EEQ
    matrix are converged to that tolerance with this choice (the upstream
    recipe; 0.25 is its fallback when the search fails).
    """
    tol = 1.4901161193847656e-08
    alpha = 1.0e-8
    d = _ewald_balance(alpha, rlen, dlen, vol)
    n_up = 0
    while d < -tol and n_up < 2000:
        alpha = 2.0 * alpha
        d = _ewald_balance(alpha, rlen, dlen, vol)
        n_up += 1
    if n_up == 0 or n_up >= 2000:
        return 0.25
    left = 0.5 * alpha
    n_up = 0
    while d < tol and n_up < 2000:
        alpha = 2.0 * alpha
        d = _ewald_balance(alpha, rlen, dlen, vol)
        n_up += 1
    if n_up >= 2000:
        return 0.25
    right = alpha
    alpha = 0.5 * (left + right)
    d = _ewald_balance(alpha, rlen, dlen, vol)
    n_bisect = 0
    while abs(d) > tol and n_bisect <= 30:
        if d < 0.0:
            left = alpha
        else:
            right = alpha
        alpha = 0.5 * (left + right)
        d = _ewald_balance(alpha, rlen, dlen, vol)
        n_bisect += 1
    if n_bisect > 30:
        return 0.25
    return alpha


def charge_scaling_terms(q: Tensor, zeff: Tensor, hardness: Tensor, qref: Tensor, ga: float) -> Tuple[Tensor, Tensor]:
    """The charge scaling ``zeta`` of the reference polarizabilities (eqs 2-4) and its derivative
    with respect to the charges, each ``(N, 7)``, from the effective nuclear charges ``(N, 1)``, the
    chemical hardnesses scaled by ``gc`` ``(N, 1)`` and the reference charges plus the effective
    nuclear charges ``(N, 7)``."""
    qmod = q[:, None] + zeff
    negative = qmod < 0.0
    safe = torch.where(negative, torch.ones_like(qmod), qmod)
    inner = torch.exp(hardness * (1.0 - qref / safe))
    zeta = torch.exp(ga * (1.0 - inner))
    slope = -zeta * ga * inner * hardness * qref / (safe * safe)
    return (torch.where(negative, torch.full_like(qmod, math.exp(ga)), zeta),
            torch.where(negative, torch.zeros_like(qmod), slope))


def c6_matrix(alpha_iw: Tensor) -> Tensor:
    """Pairwise ``C6`` from dynamic polarizabilities (paper eqs 1, 9).

    Parameters
    ----------
    alpha_iw : Tensor
        Atom-in-molecule dynamic polarizabilities on the 23-point imaginary
        frequency grid, shape ``(N, 23)``, in bohr^3.

    Returns
    -------
    Tensor
        ``C6`` coefficients for all pairs, shape ``(N, N)``, in hartree bohr^6.
    """
    w = torch.tensor(_CP_WEIGHTS, dtype=alpha_iw.dtype, device=alpha_iw.device)
    return (3.0 / math.pi) * (alpha_iw * w) @ alpha_iw.T


class DFTD4(ExactFloat64Constants, nn.Module, FastPathModule):
    """The D4 dispersion model as a TorchScript-compatible energy evaluator.

    Holds the damping parameters, the model constants and the reference
    data, and evaluates the charge- and geometry-dependent dispersion energy
    of one or several structures from positions, atomic numbers and a
    neighbor list. Positions are in Angstrom, energies in eV; coordination
    numbers, charges (e), polarizabilities (bohr^3) and C6 coefficients
    (hartree bohr^6) are reported in the customary atomic units of the D4
    literature.

    Parameters
    ----------
    s6, s8, a1, a2, s9, alp : float, optional
        BJ / ATM damping parameters, by default the PBE0-D4 values of the
        paper (``s6 = 1``, ``s8 = 1.20065498``, ``a1 = 0.40085597``,
        ``a2 = 5.02928789``, ``s9 = 1``, ``alp = 16``). ``s9 = 0`` switches the
        three-body term off.
    ga, gc, wf : float, optional
        Model constants: charge-scaling height ``beta1`` (3.0), charge-scaling
        steepness multiplier of the chemical hardness (2.0), and the
        Gaussian weighting exponent ``beta2`` (6.0).
    cutoff_pair, cutoff_triple, cutoff_cn, cutoff_eeq_cn : float, optional
        Real-space cutoffs in Angstrom of the two-body sum, the three-body sum,
        the D4 coordination number and the EEQ coordination number; by default
        the upstream 60, 40, 30 and 25 bohr.
    switch_width_pair, switch_width_triple : float, optional
        Widths (Angstrom) of quintic switching windows ending at the pair /
        triple cutoffs, by default 0 (sharp cutoffs, as upstream). A window
        of a few Angstrom keeps energy and forces continuous under a finite
        cutoff, which matters when D4 supplements an MLIP in MD.
    trainable : bool, optional
        Make ``s6, s8, a1, a2, s9`` learnable ``nn.Parameter``s, by default
        ``False`` (fixed buffers).
    regime : str, optional
        How the EEQ charges are computed: ``"dense"`` builds the ``(N, N)``
        interaction matrix as the reference code does (bit-exact
        fidelity to ``dftd4``; memory grows as ``N^2``), ``"large"`` uses the
        matrix-free operator, iterative / factorized solve and implicit
        differentiation of :mod:`~xnn.common.models.eeq` (memory ``O(E + N
        N_G)``, agreement with ``dense`` to about 1e-10 hartree, eager
        only), and ``"auto"`` (default) picks ``large`` above
        :data:`AUTO_LARGE_PERIODIC` / :data:`AUTO_LARGE_MOLECULAR` atoms.
        TorchScript always runs ``dense``.
    cutoff_eeq : float or None, optional
        Real-space range (Angstrom) of the large-regime Ewald split, which
        sets the splitting parameter (a longer range means fewer reciprocal
        vectors). ``None`` (default) takes :data:`DEFAULT_CUTOFF_EEQ` (16 A)
        or the largest of the other cutoffs, whichever is larger, unless
        ``regime="dense"`` (which has no Ewald split and keeps the other
        cutoffs' radius); the neighbor list is then at most 16 A, which costs
        about 2.4 times the edges of a 12 A list and buys a four times
        cheaper EEQ operator. The large regime needs at least 20 bohr
        (10.6 A), below which the ``erf(gamma r)`` part of the kernel is not
        screened, and raises otherwise.
    eeq_solver : str, optional
        Large-regime solver: ``"auto"`` (LU of the assembled matrix up to
        :data:`~xnn.common.models.eeq.LU_MAX_ATOMS` atoms, conjugate
        gradients above), ``"lu"`` or ``"cg"``.
    checkpoint_triplets : bool, optional
        Evaluate the three-body term in recompute blocks of centers
        (:func:`~xnn.common.models.dispersion.three_body_energy_chunked`,
        :mod:`~xnn.common.models.recompute`), by default ``True``: memory is
        bounded by one block at every derivative order (force training
        included) and no ``(N, N)`` C6 matrix is needed, at the cost of
        re-evaluating each block once per order of differentiation. Eager
        only; TorchScript uses the plain chunk loop.
    recompute_pairs : bool, optional
        Evaluate the two-body term in recompute blocks of edges, and above
        :data:`~xnn.common.models.dispersion.PAIR_BLOCKS_FROM` edges the coordination numbers too, by default
        ``True``: the per-edge ``(E, 23)`` polarizability products of the
        Casimir-Polder C6 (about 1.5 kB per edge when retained for the
        backward pass, 14 million edges at 20 000 atoms with a 12 A cutoff)
        and the counting intermediates are then transient. Eager only.
    triplet_chunk : int or None, optional
        Triplets per three-body recompute block; ``None`` (default) sizes it
        from the free device memory (2^20 to 2^24). Larger blocks amortize
        the per-block set-up, which is paid in both passes.
    triplet_cache : float or None, optional
        Keep each three-body block's triples from the forward to the backward
        pass so they are enumerated once per step: a budget in GB, ``None``
        (default) for a quarter of the free device memory, 0 to disable.
        Exact (the backward pass uses the same triples); 14 bytes per triple,
        e.g. 0.5 GB for 5000 water atoms at an 8 A triple cutoff. Eager only.

    tail_correction : bool, optional
        Add, for periodic structures, the homogeneous long-range correction of
        the two-body term: the energy the pair cutoff and its switching window
        remove, ``E_tail = (2 pi / V) sum_ij int (1 - sw(r)) u_ij(r) r^2 dr``
        over all ordered atom pairs with a uniform distribution beyond the
        window (the analog of LAMMPS ``pair_modify tail yes``). It uses the
        structure's own (charge- and CN-dependent) ``C6`` and the BJ damping,
        and is differentiable, so its forces (from the ``C6``) and its stress
        (``-E_tail / V`` on the diagonal) are consistent with the energy. By
        default ``False``. Molecular structures are unaffected.
    reference_charges : str, optional
        The partial charges of the reference systems in the charge scaling:
        ``"eeq"`` (default, the charge model of D4) or ``"gfn2"`` (GFN2-xTB
        Mulliken charges, used with GFN2-xTB charges).

    Notes
    -----
    For molecular dynamics and geometry optimization,
    :meth:`enable_eeq_reuse` carries the large-regime EEQ solve from one
    step to the next (see :class:`~xnn.common.models.eeq.EEQReuse`).

    Attributes
    ----------
    cutoff : float
        The largest of the cutoffs (Angstrom) -- the neighbor-list radius
        this module needs.
    regime : str
        The requested regime (``"auto"``, ``"dense"`` or ``"large"``).
    pure_float32 : bool
        Compute every step in the input dtype (see
        :func:`~xnn.common.models.base.set_pure_float32`): in a float32 term
        the EEQ solve is then refined with float32 residuals (a direct LU
        solve, relative residual near 1.2e-7; the conjugate gradients of the
        large regime stop at a relative residual of 1.2e-5, or 1e-6 on the
        fast path and with the EEQ reuse, as without the option), the energies
        are summed in float32 and the optional C++ kernels (float64) are left
        to the float32 paths.
    """

    bohr: float
    hartree: float
    kcn: float
    k4: float
    k5: float
    k6: float
    eeq_cn_max: float
    eeq_cn_reg: float
    ws_tol: float
    ewald_rep: int
    max_z: int
    cutoff: float
    cutoff_pair: float
    cutoff_triple: float
    cutoff_cn: float
    cutoff_eeq_cn: float
    switch_width_pair: float
    switch_width_triple: float
    ga: float
    gc: float
    wf: float
    alp: float
    max_ngw: int
    n_features: int
    regime: str
    cutoff_eeq: float
    eeq_solver: str
    checkpoint_triplets: bool
    recompute_pairs: bool
    triplet_chunk: Optional[int]
    triplet_cache: Optional[float]
    tail_correction: bool
    auto_large_periodic: int
    auto_large_molecular: int
    fast_active: bool
    pure_float32: bool

    # the exact float64 values of the constants serve casts of the eager module only
    __jit_ignored_attributes__ = ["_exact_constants"]

    def __init__(self, s6: float = 1.0, s8: float = 1.20065498,
                 a1: float = 0.40085597, a2: float = 5.02928789,
                 s9: float = 1.0, alp: float = 16.0,
                 ga: float = 3.0, gc: float = 2.0, wf: float = 6.0,
                 cutoff_pair: float = _CUTOFF_PAIR_AU * BOHR,
                 cutoff_triple: float = _CUTOFF_TRIPLE_AU * BOHR,
                 cutoff_cn: float = _CUTOFF_CN_AU * BOHR,
                 cutoff_eeq_cn: float = _CUTOFF_EEQ_CN_AU * BOHR,
                 switch_width_pair: float = 0.0,
                 switch_width_triple: float = 0.0,
                 trainable: bool = False, regime: str = "auto",
                 cutoff_eeq: Optional[float] = None, eeq_solver: str = "auto",
                 checkpoint_triplets: bool = True, recompute_pairs: bool = True,
                 triplet_chunk: Optional[int] = None,
                 triplet_cache: Optional[float] = None,
                 tail_correction: bool = False, reference_charges: str = "eeq"):
        super().__init__()
        # the fast paths (dispersion_fast) are chosen per evaluation by the
        # owning DispersionCorrection; off here, and always under TorchScript
        self.fast_active = False
        self.pure_float32 = False
        regime = str(regime).lower()
        if regime not in REGIMES:
            raise ValueError(f"regime must be one of {REGIMES}, got {regime!r}")
        if eeq_solver not in ("auto", "lu", "cg"):
            raise ValueError(f"eeq_solver must be 'auto', 'lu' or 'cg', got {eeq_solver!r}")
        self.regime = regime
        self.auto_large_periodic, self.auto_large_molecular = AUTO_LARGE_PERIODIC, AUTO_LARGE_MOLECULAR
        self.eeq_solver = str(eeq_solver)
        self.checkpoint_triplets = bool(checkpoint_triplets)
        self.recompute_pairs = bool(recompute_pairs)
        self.triplet_chunk = triplet_chunk
        self.triplet_cache = None if triplet_cache is None else float(triplet_cache)
        # model constants, held on the instance so the exported methods can
        # read them under TorchScript
        self.bohr, self.hartree = BOHR, HARTREE
        self.kcn, self.k4, self.k5, self.k6 = _KCN, _K4, _K5, _K6
        self.eeq_cn_max, self.eeq_cn_reg = _EEQ_CN_MAX, _EEQ_CN_REG
        self.ws_tol, self.ewald_rep = _WS_TOL, _EWALD_REP
        self.max_z = _MAX_Z_EEQ
        self.n_features = 3
        self.ga, self.gc, self.wf, self.alp = float(ga), float(gc), float(wf), float(alp)
        self.cutoff_pair = float(cutoff_pair)
        self.cutoff_triple = float(cutoff_triple)
        self.cutoff_cn = float(cutoff_cn)
        self.cutoff_eeq_cn = float(cutoff_eeq_cn)
        # the large-regime real-space range: 16 A by default (a longer range
        # shrinks the reciprocal set, see DEFAULT_CUTOFF_EEQ), never below the
        # radius the other terms need, and not widened at all in the dense
        # regime, which has no Ewald split
        base_cutoff = max(self.cutoff_pair, self.cutoff_triple,
                          self.cutoff_cn, self.cutoff_eeq_cn)
        if cutoff_eeq is not None:
            self.cutoff_eeq = float(cutoff_eeq)
        elif regime == "dense":
            self.cutoff_eeq = base_cutoff
        else:
            self.cutoff_eeq = max(base_cutoff, DEFAULT_CUTOFF_EEQ)
        self.cutoff = max(base_cutoff, self.cutoff_eeq)
        self.switch_width_pair = float(switch_width_pair)
        self.switch_width_triple = float(switch_width_triple)
        self.tail_correction = bool(tail_correction)
        # Gauss-Legendre rule on [-1, 1] for the tail integrals
        gl_x, gl_w = np.polynomial.legendre.leggauss(48)
        # the constants and reference tables stay exact when a float32 build is cast to float64
        register_constant(self, "gl_x", gl_x, persistent=False)
        register_constant(self, "gl_w", gl_w, persistent=False)

        for name, value in [("s6", s6), ("s8", s8), ("a1", a1), ("a2", a2),
                            ("s9", s9)]:
            if trainable:
                setattr(self, name, nn.Parameter(torch.tensor(float(value), dtype=torch.get_default_dtype())))
            else:
                register_constant(self, name, float(value))

        ref = _load_reference()
        if reference_charges not in ("eeq", "gfn2"):
            raise ValueError(f"reference_charges must be 'eeq' or 'gfn2', got {reference_charges!r}")
        self.reference_charges = str(reference_charges)
        if reference_charges == "gfn2":
            ref = dict(ref, refq=ref["refq_gfn2"], refh=ref["refh_gfn2"])
        # element tables, index = atomic number (row 0 unused)
        register_constant(self, "rcov", 4.0 / 3.0 * ref["covalent_radius_aa"] / BOHR, persistent=False)
        register_constant(self, "en", ref["pauling_en"], persistent=False)
        register_constant(self, "zeff", ref["zeff"], persistent=False)
        register_constant(self, "hardness", ref["hardness"], persistent=False)
        z = np.arange(ref["r4r2_raw"].shape[0], dtype=np.float64)
        register_constant(self, "r4r2", np.sqrt(0.5 * ref["r4r2_raw"] * np.sqrt(z)), persistent=False)
        for key in ("eeq_chi", "eeq_eta", "eeq_kcnchi", "eeq_rad"):
            register_constant(self, key, np.nan_to_num(ref[key], nan=0.0), persistent=False)
        # reference systems: (7, 119) tables, 7 = max references per element
        self.register_buffer("nref", torch.tensor(ref["nref"], dtype=torch.long),
                             persistent=False)
        self.register_buffer("ngw", torch.tensor(ref["ngw"], dtype=torch.long),
                             persistent=False)
        self.max_ngw = int(ref["ngw"].max())
        register_constant(self, "refcn", ref["refcn"], persistent=False)
        register_constant(self, "refq", ref["refq"], persistent=False)
        # charge-scaled, partitioned reference polarizabilities (paper eq 5)
        alpha = self._reference_polarizabilities(ref)
        register_constant(self, "refalpha", alpha, persistent=False)
        register_constant(self, "cp_weights", _CP_WEIGHTS, persistent=False)

    # setup
    def _reference_polarizabilities(self, ref: dict) -> np.ndarray:
        """Atom-in-molecule reference polarizabilities ``alpha_A,ref(i w)``.

        Paper eq 5: from the TD-DFT polarizability of the reference molecule
        ``A_m X_n`` subtract ``n`` charge-scaled polarizabilities of the
        secondary system ``X_l`` (its charge in the reference is ``refh``),
        scale by ``1/m`` and clamp at zero. Returns shape ``(23, 7, 119)``.
        """
        refsys = ref["refsys"]                       # (7, 119) secondary index
        sys_present = refsys > 0
        is_ = np.where(sys_present, refsys, 0)
        zeff_x = ref["zeff"][is_]                    # (7, 119)
        hard_x = ref["hardness"][is_] * self.gc
        scale = _zeta_np(self.ga, hard_x, zeff_x, ref["refh"] + zeff_x)
        aiw_x = ref["sscale"][is_] * ref["secaiw"][:, is_] * scale  # (23, 7, 119)
        alpha = ref["ascale"] * (ref["alphaiw"] - ref["hcount"] * aiw_x)
        alpha = np.where(sys_present, np.maximum(alpha, 0.0), 0.0)
        return alpha

    # building blocks (atomic units; all TorchScript-compatible)
    def coordination_numbers(self, z: Tensor, edge_index: Tensor, r: Tensor,
                             n_atoms: int) -> Tuple[Tensor, Tensor]:
        """D4 and EEQ coordination numbers of every atom (paper eqs 6, 14).

        Parameters
        ----------
        z : Tensor
            Atomic numbers, shape ``(N,)``.
        edge_index : Tensor
            Edge list ``[src, dst]`` of shape ``(2, E)``; the count of
            ``src`` is added to the center ``dst``.
        r : Tensor
            Edge lengths in bohr, shape ``(E,)``.
        n_atoms : int
            Number of atoms ``N``.

        Returns
        -------
        cn_d4 : Tensor
            The electronegativity-weighted CN entering the Gaussian
            weighting, shape ``(N,)`` (edges within ``cutoff_cn``).
        cn_eeq : Tensor
            The plain CN of the charge model, softly capped at 8, shape
            ``(N,)`` (edges within ``cutoff_eeq_cn``).
        """
        sums = self._coordination_sums(z, edge_index, r, n_atoms)
        return sums[0], self._eeq_cap(sums[1])

    def _coordination_sums(self, z: Tensor, edge_index: Tensor, r: Tensor, n_atoms: int) -> Tensor:
        """The edge sums of :meth:`coordination_numbers`: the D4 CN and the uncapped EEQ CN, ``(2, N)``."""
        src, dst = edge_index[0], edge_index[1]
        zi, zj = z[dst], z[src]
        rc = self.rcov[zi] + self.rcov[zj]
        count = _erf_count(r, rc, self.kcn)
        en_factor = self.k4 * torch.exp(-((self.en[zi] - self.en[zj]).abs() + self.k5) ** 2 / self.k6)
        in_cn = r <= self.cutoff_cn / self.bohr
        cn_d4 = scatter_sum(torch.where(in_cn, en_factor * count,
                                        torch.zeros_like(count)), dst, n_atoms)
        in_eeq = r <= self.cutoff_eeq_cn / self.bohr
        cn_raw = scatter_sum(torch.where(in_eeq, count, torch.zeros_like(count)),
                             dst, n_atoms)
        return torch.stack([cn_d4, cn_raw])

    def _eeq_cap(self, cn_raw: Tensor) -> Tensor:
        """The soft cap of the EEQ CN (upstream ``log_cn_cut``): ``log(1 + e^max) - log(1 + e^(max - cn))``."""
        return (math.log(1.0 + math.exp(self.eeq_cn_max))
                - torch.log(1.0 + torch.exp(self.eeq_cn_max - cn_raw)))

    @torch.jit.unused
    def _coordination_blocks(self, z: Tensor, edge_index: Tensor, r: Tensor, n_atoms: int) -> Tuple[Tensor, Tensor]:
        """:meth:`coordination_numbers` with the edge sums in recompute blocks of
        :data:`~xnn.common.models.dispersion.PAIR_BLOCK` edges, with the analytic slope of the counts."""
        from .recompute import recompute

        def grad_block(go, ei, r_):
            zi, zj = z[ei[1]], z[ei[0]]
            rc = self.rcov[zi] + self.rcov[zj]
            # slope of the error-function count (1 + erf(-k0 (r - rc) / rc)) / 2
            u = self.kcn * (r_ - rc) / rc
            slope = -self.kcn / (math.sqrt(math.pi) * rc) * torch.exp(-u * u)
            en_factor = self.k4 * torch.exp(-((self.en[zi] - self.en[zj]).abs() + self.k5) ** 2 / self.k6)
            zero = torch.zeros_like(r_)
            g = (torch.where(r_ <= self.cutoff_cn / self.bohr, go[0][ei[1]] * en_factor, zero)
                 + torch.where(r_ <= self.cutoff_eeq_cn / self.bohr, go[1][ei[1]], zero))
            return None, g * slope

        sums = torch.zeros((2, n_atoms), dtype=r.dtype, device=r.device)
        for e0 in range(0, int(r.shape[0]), PAIR_BLOCK):
            e1 = min(e0 + PAIR_BLOCK, int(r.shape[0]))
            sums = sums + recompute(lambda ei, r_: self._coordination_sums(z, ei, r_, n_atoms),
                                    edge_index[:, e0:e1], r[e0:e1], grad_fn=grad_block)
        return sums[0], self._eeq_cap(sums[1])

    @torch.jit.unused
    def _pair_blocks(self, n_edges: int) -> bool:
        """Whether the coordination numbers run in recompute blocks of edges."""
        return self.recompute_pairs and n_edges > PAIR_BLOCKS_FROM

    def _coulomb_matrix_molecular(self, z: Tensor, pos: Tensor) -> Tensor:
        """EEQ interaction matrix ``A`` of an isolated structure (paper eq 12).

        ``pos`` in bohr, shape ``(N, 3)``; returns ``(N, N)``.
        """
        n = pos.shape[0]
        rad2 = self.eeq_rad[z] ** 2
        gamma = torch.rsqrt(rad2[:, None] + rad2[None, :])
        eye = torch.eye(n, dtype=torch.bool, device=pos.device)
        d = pos[None, :, :] - pos[:, None, :]
        r2 = (d * d).sum(-1)
        r = torch.sqrt(torch.where(eye, torch.ones_like(r2), r2))
        off = torch.where(eye, torch.zeros_like(r), torch.erf(gamma * r) / r)
        diag = self.eeq_eta[z] + math.sqrt(2.0 / math.pi) / self.eeq_rad[z]
        return off + torch.diag(diag)

    def _coulomb_matrix_periodic(self, z: Tensor, pos: Tensor, cell: Tensor) -> Tensor:
        """Ewald-summed EEQ interaction matrix of a periodic structure.

        Every pair (including an atom with its own images) is represented by
        its Wigner-Seitz image(s) -- the translations of ``pos_j - pos_i``
        within ``+-1`` cells that realize the minimum distance, averaged when
        several tie within 0.01 bohr^2 -- and summed over ``+-2`` cells in real
        space with the ``erf(gamma r)/r - erf(alpha r)/r`` kernel and over
        ``+-2`` reciprocal cells (``G != 0``) with ``4 pi / V exp(-G^2 / 4
        alpha^2) / G^2 cos(G . r)``. The diagonal carries
        ``J_A + sqrt(2/pi) / a_A - 2 alpha / sqrt(pi)``. The neutralizing
        background of a charged cell is omitted: it is a constant added to
        every matrix element, which the charge constraint absorbs.
        """
        n = pos.shape[0]
        device, dtype = pos.device, pos.dtype
        vol = cell_volume(cell)
        recip = 2.0 * math.pi * torch.linalg.inv(cell).t()
        alpha = _ewald_alpha(float(torch.linalg.norm(recip, dim=1).min()),
                             float(torch.linalg.norm(cell, dim=1).min()), float(vol))
        one = torch.arange(-1, 2, device=device)
        t27 = torch.cartesian_prod(one, one, one).to(dtype) @ cell           # (27, 3)
        two = torch.arange(-self.ewald_rep, self.ewald_rep + 1, device=device)
        grid = torch.cartesian_prod(two, two, two)
        t125 = grid.to(dtype) @ cell                                          # (125, 3)
        nonzero = (grid != 0).any(dim=1)
        g124 = grid[nonzero].to(dtype) @ recip                                # (124, 3)
        g2 = (g124 * g124).sum(-1)
        g_fac = 4.0 * math.pi / vol * torch.exp(-0.25 * g2 / (alpha * alpha)) / g2

        rad2 = self.eeq_rad[z] ** 2
        gamma = torch.rsqrt(rad2[:, None] + rad2[None, :])                    # (N, N)

        # Wigner-Seitz images of every pair vector
        d = pos[None, :, :] - pos[:, None, :]                                  # (N, N, 3)
        # The local image search assumes nearby fractional coordinates;
        # unwrapped MD positions can differ by arbitrarily many cells.
        image = torch.round(d.detach() @ torch.linalg.inv(cell.detach()))
        d = d - image @ cell
        d_img = d[:, :, None, :] + t27[None, None, :, :]                       # (N, N, 27, 3)
        r2_img = (d_img * d_img).sum(-1)
        thr = 1.4901161193847656e-08                                            # sqrt(eps)
        r2_img = torch.where(r2_img < thr, torch.full_like(r2_img, math.inf), r2_img)
        r2_min = r2_img.min(dim=-1, keepdim=True).values
        selected = (r2_img - r2_min) <= self.ws_tol                            # (N, N, 27)
        n_img = selected.sum(dim=-1).to(dtype)                                 # (N, N)
        idx = torch.nonzero(selected)                                          # (P, 3)
        ii, jj, kk = idx[:, 0], idx[:, 1], idx[:, 2]
        vec = d_img[ii, jj, kk]                                                # (P, 3)
        gam_p = gamma[ii, jj]

        # real space: sum over +-2 translations of the screened kernel
        vt = vec[:, None, :] + t125[None, :, :]                                # (P, 125, 3)
        r2_pt = (vt * vt).sum(-1)
        # the translation cancelling an image vector gives r = 0 (an atom
        # with itself): mask it *before* the square root so no infinite
        # derivative leaks through the masked branch
        keep = r2_pt >= thr * thr
        r_safe = torch.sqrt(torch.where(keep, r2_pt, torch.ones_like(r2_pt)))
        kern = (torch.erf(gam_p[:, None] * r_safe) - torch.erf(alpha * r_safe)) / r_safe
        a_dir = torch.where(keep, kern, torch.zeros_like(kern)).sum(-1)       # (P,)
        # reciprocal space
        a_rec = (torch.cos(vec @ g124.t()) * g_fac[None, :]).sum(-1)          # (P,)
        contrib = (a_dir + a_rec) / n_img[ii, jj]
        amat = scatter_sum(contrib, ii * n + jj, n * n).view(n, n)
        diag = (self.eeq_eta[z] + math.sqrt(2.0 / math.pi) / self.eeq_rad[z]
                - 2.0 * alpha / math.sqrt(math.pi))
        return amat + torch.diag(diag)

    def eeq_charges(self, z: Tensor, pos: Tensor, cn_eeq: Tensor,
                    total_charge: Tensor, cell: Tensor, periodic: bool) -> Tensor:
        """EEQ partial charges of one structure (paper eqs 11-16).

        Parameters
        ----------
        z : Tensor
            Atomic numbers, shape ``(N,)``.
        pos : Tensor
            Positions in bohr, shape ``(N, 3)``.
        cn_eeq : Tensor
            Capped error-function coordination numbers, shape ``(N,)``.
        total_charge : Tensor
            Scalar total charge of the structure.
        cell : Tensor
            Lattice vectors as rows in bohr, shape ``(3, 3)`` (ignored when
            ``periodic`` is ``False``).
        periodic : bool
            Whether to Ewald-sum the Coulomb matrix.

        Returns
        -------
        Tensor
            Partial charges, shape ``(N,)``, summing to ``total_charge``.
        """
        n = pos.shape[0]
        if periodic:
            amat = self._coulomb_matrix_periodic(z, pos, cell)
        else:
            amat = self._coulomb_matrix_molecular(z, pos)
        # electronegativity RHS with the CN-dependent shift (paper eq 13)
        x = -self.eeq_chi[z] + self.eeq_kcnchi[z] * cn_eeq / torch.sqrt(cn_eeq + self.eeq_cn_reg)
        ones = torch.ones((n, 1), dtype=pos.dtype, device=pos.device)
        zero = torch.zeros((1, 1), dtype=pos.dtype, device=pos.device)
        full = torch.cat([torch.cat([amat, ones], dim=1),
                          torch.cat([ones.t(), zero], dim=1)], dim=0)
        rhs = torch.cat([x, total_charge.reshape(1).to(pos.dtype)]).unsqueeze(1)
        if pos.dtype == torch.float32:
            # one LU factor of the detached matrix, one float64-residual
            # refinement round (float32 residuals with pure_float32), derivatives
            # through the residual (O(N^2) backward)
            lu, pivots = torch.linalg.lu_factor(full.detach())
            sol = lu_solve_implicit(lu, pivots, full, rhs, 1, self.pure_float32)
        else:
            # the plain LAPACK solution, bit-exact against dftd4
            sol = torch.linalg.solve(full, rhs)
        return sol[:n, 0]

    @torch.jit.unused
    def fast_supported(self, device: torch.device, dtype: torch.dtype) -> bool:
        """The fast paths (:mod:`~xnn.common.models.dispersion_fast`) run on CUDA; on CPUs the
        two- and three-body terms run on C++ kernels where they build, else the three-body term
        on lane kernels or compiled tiles where those build."""
        if device.type == "cpu":
            from ..cpu_kernels import available as lanes
            from .dispersion_fast import cpu
            from .dispersion_fast.atm_cpu import available
            return dtype in (torch.float32, torch.float64) and (cpu.available() or lanes() or available())
        from .dispersion_fast import supported
        return supported(device, dtype)

    @torch.jit.unused
    def cpu_kernels_apply(self, n_atoms: int) -> bool:
        """Whether the C++ kernels of :mod:`~xnn.common.models.dispersion_fast.cpu` evaluate the
        two- and three-body terms on a CPU: they build, no parameter is trained and, with a
        three-body term, the structure fits their dense C6 arrays. They compute in float64, so a
        pure float32 term leaves them out."""
        if self.pure_float32 and self.rcov.dtype == torch.float32:
            return False
        if not cpu_extension.enabled():
            return False
        from .dispersion_fast import cpu
        if any(p is not None and p.requires_grad for p in self._parameters.values()):
            return False
        if n_atoms > cpu.MAX_DENSE_ATOMS and float(self.s9) != 0.0:
            return False
        return cpu.available()

    @torch.jit.unused
    def direct_applies(self, data, use_fast) -> bool:
        """Whether :meth:`evaluate_direct` serves ``data`` on a CPU for the setting ``use_fast``: no EEQ reuse
        between calls, and the optional C++ kernels are on and apply (:meth:`_cpp_direct`), or the PyTorch
        path of :mod:`~xnn.common.models.dispersion_fast.d4_direct` does (no trained parameter; molecules of
        its dense path at every size, else with a three-body term the CPU lane kernels at any size or the
        compiled tiles up to ``MAX_DENSE_ATOMS`` atoms, and for ``"auto"`` the edge count from which they pay
        off)."""
        if self.__dict__.get("_eeq_reuse") is not None:
            return False
        n = int(data.atomic_numbers.shape[0])
        if self._cpp_direct(data):
            return True
        if any(p is not None and p.requires_grad for p in self._parameters.values()):
            return False
        if float(self.s9) == 0.0 or _d4_direct().dense_applies(self, data):
            return True
        from .dispersion_fast import AUTO_POLICY, lanes_apply
        from .dispersion_fast.atm_cpu import available
        from .dispersion_fast.cpu import MAX_DENSE_ATOMS
        # the lanes take any size (on the C6 factor rows above their dense buffers); the tiles read (N, N) arrays
        if not lanes_apply(n) and (n > MAX_DENSE_ATOMS or not available()):
            return False
        return use_fast is True or AUTO_POLICY.decide(data.pos.device, data.model_dtype,
                                                       int(data.edge_index.shape[1]))

    @torch.jit.unused
    def _cpp_direct(self, data) -> bool:
        """Whether the optional C++ kernels form the direct evaluation of ``data``: they are on and apply, every
        structure's charges come from the dense EEQ solve, and no cell carries the tail correction (whose
        derivative feeds the charges: the PyTorch path takes those)."""
        n = int(data.atomic_numbers.shape[0])
        if not self.cpu_kernels_apply(n) or (self.tail_correction and self._periodic(data)):
            return False
        if self.regime == "large":
            return False
        if self.regime == "auto":
            sizes = [n] if data.num_graphs == 1 else torch.bincount(data.batch, minlength=data.num_graphs).tolist()
            cells = data.cell
            for g, size in enumerate(sizes):
                periodic = (cells is not None and data.pbc is not None and bool(data.pbc[g].any())
                            and bool(cells[g].abs().sum() > 1e-8))
                if self.select_regime(int(size), periodic) != "dense":
                    return False
        return True

    @staticmethod
    def _periodic(data) -> bool:
        """Whether a structure of ``data`` is a cell."""
        return (data.cell is not None and data.pbc is not None
                and bool(((data.cell.abs().sum(dim=(1, 2)) > 1e-8) & data.pbc.any(-1).to(data.cell.device)).any()))

    @torch.jit.unused
    def evaluate_direct(self, data) -> Dict[str, Tensor]:
        """:meth:`forward` on a CPU (the optional C++ kernels, else the PyTorch path of
        :mod:`~xnn.common.models.dispersion_fast.d4_direct`) with the forces ``"forces"`` and the strain derivative
        ``"virial"`` formed without an autograd pass through the evaluation (evaluation)."""
        if self._cpp_direct(data):
            from .dispersion_fast import cpu
            node, energies, cn, q, alpha, forces, virial = cpu.d4_direct(self, data)
        else:
            out = _d4_direct().d4_direct(self, data)
            if isinstance(out, dict):
                return out
            node, energies, cn, q, alpha, forces, virial = out
        return {
            "node_energy": node,
            "energy": energies[:, 0],
            "energy_2body": energies[:, 1],
            "energy_3body": energies[:, 2],
            "energy_tail": energies[:, 3],
            "coordination_numbers": cn,
            "charges": q,
            "polarizabilities": alpha[:, 0],
            "dynamic_polarizabilities": alpha,
            "node_features": torch.stack([cn, q, alpha[:, 0]], dim=1),
            "forces": forces,
            "virial": virial,
        }

    @torch.jit.unused
    def _terms_cpu(self, z: Tensor, edge_index: Tensor, edge_vec: Tensor, batch: Tensor, cn: Tensor,
                   q: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        """The two- and three-body energies per atom (hartree) and the dynamic polarizabilities on the
        C++ kernels."""
        from .dispersion_fast import cpu
        return cpu.d4_terms(self, z, edge_index, edge_vec, batch, cn, q)

    @torch.jit.unused
    def _fast_three_body_allowed(self, cuda: bool, n_atoms: int = 0) -> bool:
        """Whether the fast ATM term applies: fixed damping parameters (no gradient
        to them) and, in a training step on a CPU, the lane kernels. Those and the
        Triton kernels give the second derivatives of a force loss; the compiled CPU
        tiles are differentiable once."""
        if any(t.requires_grad for t in (self.s9, self.a1, self.a2)):
            return False
        if cuda or self._lanes_apply(n_atoms):
            return True
        return not (self.training and torch.is_grad_enabled()) and self._tiles_available()

    @torch.jit.unused
    def _lanes_apply(self, n_atoms: int) -> bool:
        """Whether the CPU lane kernels of :mod:`~xnn.common.models.dispersion_fast.atm_lanes`
        take the ATM term of ``n_atoms`` atoms."""
        from .dispersion_fast import lanes_apply
        return lanes_apply(n_atoms)

    @torch.jit.unused
    def _tiles_available(self) -> bool:
        """Whether the compiled CPU tiles of :mod:`~xnn.common.models.dispersion_fast.atm_cpu` build here."""
        from .dispersion_fast.atm_cpu import available
        return available()

    def select_regime(self, n_atoms: int, periodic: bool) -> str:
        """Resolve ``"auto"`` to ``"dense"`` or ``"large"`` for one structure."""
        if self.regime != "auto":
            return self.regime
        limit = self.auto_large_periodic if periodic else self.auto_large_molecular
        return "large" if n_atoms > limit else "dense"

    @torch.jit.unused
    def enable_eeq_reuse(self, enabled: bool = True, **options) -> None:
        """Carry the large-regime EEQ solve over between consecutive structures.

        For molecular dynamics and geometry optimization, where one structure
        follows the previous one closely; see
        :class:`~xnn.common.models.eeq.EEQReuse`, which receives ``options``
        (``tol``, ``refresh``, ``maxiter``). Results agree with the fresh
        solve to the solver tolerance; the dense regime is not affected.
        ``enable_eeq_reuse(False)`` switches it off again. Eager only.
        """
        # kept out of the module's attributes that TorchScript would inspect
        self.__dict__["_eeq_reuse"] = EEQReuse(**options) if enabled else None

    @torch.jit.unused
    def _eeq_charges_large(self, z: Tensor, pos: Tensor, edge_index: Tensor, edge_vec: Tensor,
                           cn_eeq: Tensor, total_charge: Tensor, cell: Tensor,
                           periodic: bool, alone: bool = True) -> Tensor:
        """Large-regime EEQ charges of one structure (eager only).

        ``edge_index`` / ``edge_vec`` are the structure's edges within
        ``cutoff_eeq`` in local numbering and bohr; ``alone`` says the
        structure is the only one of its batch, the condition for the EEQ
        reuse between steps. See :mod:`~xnn.common.models.eeq`.
        """
        if periodic and self.cutoff_eeq < _MIN_CUTOFF_EEQ_AU * self.bohr:
            raise ValueError(
                f"the large EEQ regime needs cutoff_eeq >= {_MIN_CUTOFF_EEQ_AU:.0f} bohr "
                f"({_MIN_CUTOFF_EEQ_AU * self.bohr:.1f} A) of neighbor list, got "
                f"{self.cutoff_eeq:.2f} A; raise cutoff_eeq or use regime='dense'")
        rad = self.eeq_rad[z]
        diag = self.eeq_eta[z] + math.sqrt(2.0 / math.pi) / rad
        x = -self.eeq_chi[z] + self.eeq_kcnchi[z] * cn_eeq / torch.sqrt(cn_eeq + self.eeq_cn_reg)
        reuse = self.__dict__.get("_eeq_reuse") if alone else None
        # the system's identity for the reuse: atom count and element sequence
        signature = (int(z.shape[0]), int(z.sum()),
                     int((z * torch.arange(1, z.shape[0] + 1, device=z.device)).sum()))
        # the fast EEQ system is GPU code (a CPU fast request covers the three-body term only)
        fast = self.fast_active and pos.is_cuda
        if fast:
            from .dispersion_fast.eeq import FastEEQSystem
        if periodic:
            alpha = ewald_alpha(self.cutoff_eeq / self.bohr)
            grid, gvec, gfac = reciprocal_vectors(cell.detach(), alpha)
            diag = diag - 2.0 * alpha / math.sqrt(math.pi)
            if fast:
                system = FastEEQSystem(diag, rad, pos, edge_index, edge_vec, alpha, gvec, gfac,
                                       grid, solver=self.eeq_solver, reuse=reuse,
                                       signature=signature, cell=cell, keep_dtype=self.pure_float32)
            else:
                system = EEQSystem(diag, rad, pos, edge_index, edge_vec, alpha, gvec, gfac, grid,
                                   solver=self.eeq_solver, reuse=reuse, signature=signature,
                                   keep_dtype=self.pure_float32)
            return eeq_charges_large(system, pos, edge_vec, rad, diag, x, total_charge, cell)
        system = (FastEEQSystem if fast else EEQSystem)(diag, rad, pos, solver=self.eeq_solver,
                                                        reuse=reuse, signature=signature,
                                                        keep_dtype=self.pure_float32)
        return eeq_charges_large(system, pos, None, rad, diag, x, total_charge)

    @torch.jit.unused
    def _two_body_chunked(self, z: Tensor, edge_index: Tensor, r: Tensor, alpha_iw: Tensor,
                          n_atoms: int, chunk: int = PAIR_BLOCK) -> Tensor:
        """:meth:`two_body_energy` in recompute blocks of ``chunk`` edges (eager only)."""
        from .recompute import recompute
        energy = torch.zeros(n_atoms, dtype=r.dtype, device=r.device)
        n_edges = int(edge_index.shape[1])

        def block(ei, r_, alpha, s6, s8, a1, a2):
            src, dst = ei[0], ei[1]
            zi, zj = z[dst], z[src]
            c6 = (3.0 / math.pi) * (alpha[dst] * alpha[src] * self.cp_weights).sum(-1)
            rr = 3.0 * self.r4r2[zi] * self.r4r2[zj]
            r0 = a1 * torch.sqrt(rr) + a2
            r2 = r_ * r_
            t6 = 1.0 / (r2 ** 3 + r0 ** 6)
            t8 = 1.0 / (r2 ** 4 + r0 ** 8)
            sw = switching_function(r_, self.cutoff_pair / self.bohr, self.switch_width_pair / self.bohr)
            return scatter_sum(-0.5 * c6 * sw * (s6 * t6 + s8 * rr * t8), dst, n_atoms)

        for e0 in range(0, n_edges, chunk):
            e1 = min(e0 + chunk, n_edges)
            energy = energy + recompute(block, edge_index[:, e0:e1], r[e0:e1], alpha_iw,
                                        self.s6, self.s8, self.a1, self.a2)
        return energy

    @torch.jit.unused
    def _three_body_cpu(self, z: Tensor, edge_index: Tensor, edge_vec: Tensor, r: Tensor, c6_neutral: Tensor,
                        n_atoms: int) -> Tensor:
        """The ATM term on the compiled CPU tiles of
        :mod:`~xnn.common.models.dispersion_fast.atm_cpu` (the dense reference's values)."""
        from .dispersion_fast.atm_cpu import three_body_energy_cpu
        return three_body_energy_cpu(z, edge_index, edge_vec, r, c6_neutral, self.pair_radius_table(), self.s9,
                                     self.alp / 3.0, self.cutoff_triple / self.bohr,
                                     self.switch_width_triple / self.bohr, n_atoms)

    @torch.jit.unused
    def _three_body_kernels(self, z: Tensor, edge_index: Tensor, edge_vec: Tensor, alpha_neutral: Tensor,
                            n_atoms: int) -> Tensor:
        """The ATM term with the Triton kernels of :mod:`~xnn.common.models.dispersion_fast.atm`
        (on a CPU their lane twins), the pair C6 from per-atom factors."""
        from .dispersion_fast.atm import ATMConstants, atm_energy
        # C6_AB = (3 / pi) sum_w cp_w alpha_A(iw) alpha_B(iw) = <f_A, f_B>
        feat = alpha_neutral * torch.sqrt((3.0 / math.pi) * self.cp_weights)
        species, spec = torch.unique(z, return_inverse=True)
        rho = (3.0 ** 0.25) * torch.sqrt(self.r4r2[species])
        table = (self.a1 * rho[:, None] * rho[None, :] + self.a2).detach()
        consts = ATMConstants(spec.to(torch.int32).contiguous(), table, float(self.s9),
                              self.alp / 3.0, self.cutoff_triple / self.bohr,
                              self.switch_width_triple / self.bohr)
        return atm_energy(edge_index, edge_vec, feat, feat, consts, n_atoms)

    @torch.jit.unused
    def _three_body_chunked(self, z: Tensor, pos: Tensor, edge_index: Tensor, edge_vec: Tensor,
                            r: Tensor, alpha_neutral: Tensor, cell: Tensor, batch: Tensor,
                            n_atoms: int) -> Tensor:
        """Recompute-block ATM term with per-edge C6 (eager only).

        The pair C6 of every directed edge within the three-body cutoff is
        formed once from the neutral-atom polarizabilities (differentiable, so
        the coordination-number dependence reaches the forces), and the blocks
        gather scalars; see :func:`~xnn.common.models.dispersion.three_body_energy_chunked`.
        """
        shifts = edge_cell_shifts(pos, edge_index, edge_vec, cell, batch)
        r0_atom = (3.0 ** 0.25) * torch.sqrt(self.r4r2[z])      # rho_A: R0_AB = a1 rho_A rho_B + a2

        def reference(vec: Tensor, c6_edge: Tensor, cache: Optional[float]) -> Tensor:
            return three_body_energy_chunked(z, edge_index, vec, torch.linalg.norm(vec, dim=-1),
                                             None, self.s9, self.alp / 3.0,
                                             self.cutoff_triple / self.bohr,
                                             self.switch_width_triple / self.bohr, n_atoms,
                                             r0_atom=r0_atom, a1=self.a1, a2=self.a2,
                                             c6_edge=c6_edge, edge_shift=shifts,
                                             chunk=self.triplet_chunk, triplet_cache=cache)

        if self.fast_active and pos.is_cuda and self._fast_three_body_allowed(True):
            return self._three_body_kernels(z, edge_index, edge_vec, alpha_neutral, n_atoms)
        alpha_a = (3.0 / math.pi) * alpha_neutral * self.cp_weights
        c6_edge = (alpha_a[edge_index[1]] * alpha_neutral[edge_index[0]]).sum(-1)
        return reference(edge_vec, c6_edge, self.triplet_cache)

    def reference_weights(self, z: Tensor, cn: Tensor, q: Tensor) -> Tensor:
        """Charge-scaled Gaussian weights of the reference systems (eqs 2-4, 8).

        Parameters
        ----------
        z : Tensor
            Atomic numbers, shape ``(N,)``.
        cn : Tensor
            D4 coordination numbers, shape ``(N,)``.
        q : Tensor
            Partial charges, shape ``(N,)`` (zeros for the ATM term).

        Returns
        -------
        Tensor
            ``W_A,ref zeta(z_A, z_A,ref)`` for the 7 reference slots of each
            atom, shape ``(N, 7)`` (zero in unused slots).
        """
        return self.gaussian_weights(z, cn) * self.charge_scaling(z, q)

    def gaussian_weights(self, z: Tensor, cn: Tensor) -> Tensor:
        """Normalized Gaussian weights ``W_A,ref`` of the reference systems (eq 8), ``(N, 7)``."""
        refcn = self.refcn[:, z].t()                                  # (N, 7)
        ngw = self.ngw[:, z].t()
        n_slots = refcn.shape[1]
        valid = (torch.arange(n_slots, device=z.device)[None, :]
                 < self.nref[z][:, None])
        # sqrt(tiny) of the working precision, as upstream
        eps_norm = 1.0842021724855044e-19 if cn.dtype == torch.float32 else 1.4916681462400413e-154
        return gaussian_reference_weights(cn, refcn, valid, self.wf, ngw, eps_norm, self.max_ngw)

    def charge_scaling(self, z: Tensor, q: Tensor) -> Tensor:
        """Charge scaling ``zeta(z_A, z_A,ref)`` of the reference polarizabilities (eqs 2-4), ``(N, 7)``."""
        zi = self.zeff[z][:, None]
        gi = (self.hardness[z] * self.gc)[:, None]
        qmod = q[:, None] + zi
        qref = self.refq[:, z].t() + zi
        negative = qmod < 0.0
        safe = torch.where(negative, torch.ones_like(qmod), qmod)
        scaled = torch.exp(self.ga * (1.0 - torch.exp(gi * (1.0 - qref / safe))))
        return torch.where(negative, torch.full_like(qmod, math.exp(self.ga)), scaled)

    def charge_scaling_and_derivative(self, z: Tensor, q: Tensor) -> Tuple[Tensor, Tensor]:
        """:meth:`charge_scaling` and its derivative with respect to the charges, each ``(N, 7)``."""
        zi = self.zeff[z][:, None]
        return charge_scaling_terms(q, zi, (self.hardness[z] * self.gc)[:, None], self.refq[:, z].t() + zi, self.ga)

    def charge_scaling_derivative(self, z: Tensor, q: Tensor) -> Tensor:
        """Derivative of :meth:`charge_scaling` with respect to the charges, ``(N, 7)``."""
        return self.charge_scaling_and_derivative(z, q)[1]

    def dynamic_polarizabilities(self, z: Tensor, weights: Tensor) -> Tensor:
        """Atom-in-molecule ``alpha_A(i omega)`` on the 23-point grid (eq 7).

        Returns shape ``(N, 23)`` in bohr^3; column 0 (``omega = 1e-6``) is the
        static polarizability.
        """
        refalpha = self.refalpha[:, :, z]                             # (23, 7, N)
        return torch.einsum("nr,krn->nk", weights, refalpha)

    def pair_c6(self, alpha_i: Tensor, alpha_j: Tensor) -> Tensor:
        """``C6`` of pairs from their dynamic polarizabilities (eq 9), ``(E,)``."""
        return (3.0 / math.pi) * (alpha_i * alpha_j * self.cp_weights).sum(-1)

    def two_body_energy(self, z: Tensor, edge_index: Tensor, r: Tensor,
                        alpha_iw: Tensor, n_atoms: int) -> Tensor:
        """Per-atom BJ-damped two-body energy in hartree (eqs 18-21).

        Every directed edge contributes half of its pair energy to its
        center, so the sum over atoms is the sum over unordered pairs.
        """
        src, dst = edge_index[0], edge_index[1]
        c6 = self.pair_c6(alpha_iw[dst], alpha_iw[src])
        e_pair = -0.5 * c6 * self.pair_damping(z, edge_index, r)
        return scatter_sum(e_pair, dst, n_atoms)

    def pair_damping(self, z: Tensor, edge_index: Tensor, r: Tensor) -> Tensor:
        """BJ-damped radial factor ``sw (s6 / (R^6 + R0^6) + s8 (C8/C6) / (R^8 + R0^8))`` of every
        edge (bohr), so that the pair energy is ``-C6`` times it, ``(E,)``."""
        zi, zj = z[edge_index[1]], z[edge_index[0]]
        rr = 3.0 * self.r4r2[zi] * self.r4r2[zj]                     # C8 / C6
        r0 = self.a1 * torch.sqrt(rr) + self.a2
        r2 = r * r
        r6, r8 = r2 ** 3, r2 ** 4
        t6 = 1.0 / (r6 + r0 ** 6)
        t8 = 1.0 / (r8 + r0 ** 8)
        sw = switching_function(r, self.cutoff_pair / self.bohr, self.switch_width_pair / self.bohr)
        return sw * (self.s6 * t6 + self.s8 * rr * t8)

    def tail_integrals(self) -> Tensor:
        """Radial integrals of the two-body term lost to the pair cutoff.

        ``J_AB = -int_{r_s}^inf (1 - sw(r)) [s6 / (r^6 + R0^6) + s8 (C8/C6) /
        (r^8 + R0^8)] r^2 dr`` per element pair, in bohr^-3 (multiply by a
        ``C6`` in hartree bohr^6), with ``r_s`` the start of the switching
        window (the cutoff itself for a sharp one). The window is integrated
        with Gauss-Legendre in ``r``, the region beyond the cutoff with
        Gauss-Legendre in ``x = 1 / r``.

        Returns
        -------
        Tensor
            Shape ``(Z_max + 1, Z_max + 1)``.
        """
        rc = self.cutoff_pair / self.bohr
        width = min(self.switch_width_pair, self.cutoff_pair) / self.bohr
        rr = 3.0 * self.r4r2[:, None] * self.r4r2[None, :]           # C8 / C6
        r0 = self.a1 * torch.sqrt(rr) + self.a2
        r06 = (r0 ** 6)[:, :, None]
        r08 = (r0 ** 8)[:, :, None]
        # beyond the cutoff, x = 1/r in (0, 1/rc]: r^2 dr / (r^n + R^n) ->
        # x^(n-4) / (1 + R^n x^n) dx
        x = (self.gl_x + 1.0) / (2.0 * rc)
        wx = self.gl_w / (2.0 * rc)
        outer = (self.s6 * x ** 2 / (1.0 + r06 * x ** 6)
                 + self.s8 * rr[:, :, None] * x ** 4 / (1.0 + r08 * x ** 8))
        total = (outer * wx).sum(-1)
        if width > 0.0:
            r = rc - width + width * (self.gl_x + 1.0) / 2.0
            wr = self.gl_w * width / 2.0
            miss = (1.0 - switching_function(r, rc, width)) * r * r
            inner = (self.s6 / (r ** 6 + r06) + self.s8 * rr[:, :, None] / (r ** 8 + r08))
            total = total + (inner * miss * wr).sum(-1)
        return -total

    def tail_energy(self, z: Tensor, alpha_iw: Tensor, cell: Tensor) -> Tensor:
        """Per-atom homogeneous tail correction of one periodic structure (hartree).

        ``E_tail = (2 pi / V) sum_AB J_AB S_AB`` with ``S_AB`` the sum of
        ``C6`` over the ordered pairs of atoms of elements ``A`` and ``B``,
        which the Casimir-Polder form reduces to per-element sums of the
        dynamic polarizabilities. Each atom carries its pairs with every
        other atom.

        Parameters
        ----------
        z : Tensor
            Atomic numbers, shape ``(N,)``.
        alpha_iw : Tensor
            Dynamic polarizabilities, shape ``(N, 23)``.
        cell : Tensor
            Lattice vectors as rows in bohr, shape ``(3, 3)``.

        Returns
        -------
        Tensor
            Shape ``(N,)``.
        """
        vol = cell_volume(cell)
        n_el = self.r4r2.shape[0]
        per_element = torch.zeros((n_el, alpha_iw.shape[1]), dtype=alpha_iw.dtype,
                                  device=alpha_iw.device).index_add(0, z, alpha_iw)
        field = self.tail_integrals() @ per_element                    # (Z, 23)
        # (2 pi / V) (3 / pi) sum_w alpha_i(w) field(z_i, w)
        return (6.0 / vol) * (alpha_iw * self.cp_weights * field[z]).sum(-1)

    def pair_radius_table(self) -> Tensor:
        """BJ critical radii ``a1 sqrt(3 Q_A Q_B) + a2`` for all element pairs, bohr."""
        return self.a1 * torch.sqrt(3.0 * self.r4r2[:, None] * self.r4r2[None, :]) + self.a2

    # evaluation
    @torch.jit.export
    def evaluate(self, atomic_numbers: Tensor, pos: Tensor, edge_index: Tensor,
                 edge_vec: Tensor, batch: Tensor, num_graphs: int,
                 cell: Tensor, pbc: Tensor, total_charge: Tensor) -> Dict[str, Tensor]:
        """Dispersion energy and D4 properties of a batch of structures.

        The TorchScript-compatible core shared by :meth:`forward` and the
        deploy wrappers. Inputs in Angstrom; the neighbor list must reach
        :attr:`cutoff` (edges beyond a term's own cutoff are ignored by it).

        Parameters
        ----------
        atomic_numbers : Tensor
            Atomic numbers, shape ``(N,)``.
        pos : Tensor
            Cartesian positions in Angstrom, shape ``(N, 3)``.
        edge_index : Tensor
            Edge list ``[src, dst]``, shape ``(2, E)``, both directions of
            every pair present.
        edge_vec : Tensor
            Edge vectors ``pos[dst] - pos[src] (+ shift)`` in Angstrom,
            shape ``(E, 3)``.
        batch : Tensor
            Structure index of every atom, shape ``(N,)``.
        num_graphs : int
            Number of structures ``B``.
        cell : Tensor
            Lattice vectors as rows in Angstrom, shape ``(B, 3, 3)``; an
            all-zero cell marks a molecular structure.
        pbc : Tensor
            Periodicity flags, shape ``(B, 3)``; a structure is periodic
            when any flag is set and its cell is nonzero.
        total_charge : Tensor
            Total charge per structure, shape ``(B,)``.

        Returns
        -------
        dict of str to Tensor
            ``"node_energy"`` ``(N,)`` in eV, plus the atomic units
            quantities ``"coordination_numbers"`` ``(N,)``, ``"charges"``
            ``(N,)``, ``"polarizabilities"`` ``(N,)`` (static, bohr^3) and
            ``"dynamic_polarizabilities"`` ``(N, 23)`` (for
            :func:`c6_matrix`), and ``"energy_2body"`` / ``"energy_3body"``
            ``(B,)`` in eV.
        """
        z = atomic_numbers
        n_atoms = z.shape[0]
        if bool((z > self.max_z).any()) or bool((z < 1).any()):
            raise ValueError("D4 with EEQ charges supports atomic numbers 1..103")
        pos_au = pos / self.bohr
        # only the EEQ real-space sum reaches the neighbor-list radius: the other
        # terms get the edges within their largest cutoff (same order and values),
        # so their per-edge work and saved tensors skip the rest
        with torch.no_grad():
            r_all = torch.linalg.norm(edge_vec / self.bohr, dim=-1)
        near = max(max(self.cutoff_pair, self.cutoff_triple),
                   max(self.cutoff_cn, self.cutoff_eeq_cn)) / self.bohr
        edge_all, edge_vec_all = edge_index, edge_vec
        if bool((r_all > near).any()):
            keep = torch.nonzero(r_all <= near).squeeze(1)
            edge_index, edge_vec = edge_index[:, keep], edge_vec[keep]
        vec_au = edge_vec / self.bohr
        r = torch.linalg.norm(vec_au, dim=-1)

        blocks = False
        if not torch.jit.is_scripting():
            blocks = self._pair_blocks(int(r.shape[0]))
        if blocks:
            cn_d4, cn_eeq = self._coordination_blocks(z, edge_index, r, n_atoms)
        else:
            cn_d4, cn_eeq = self.coordination_numbers(z, edge_index, r, n_atoms)

        charges: List[Tensor] = []
        in_eeq = r_all <= self.cutoff_eeq / self.bohr
        for b in range(num_graphs):
            members = torch.nonzero(batch == b).squeeze(1)
            cell_b = cell[b] / self.bohr
            periodic = bool(pbc[b].any()) and bool(cell_b.abs().sum() > 1e-8)
            regime = self.select_regime(int(members.shape[0]), periodic)
            if regime == "large" and not torch.jit.is_scripting():
                if num_graphs == 1 and bool(in_eeq.all()):
                    ei_b, vec_b = edge_all, edge_vec_all / self.bohr
                else:
                    # the structure's EEQ-range edges in local numbering
                    local = torch.full((n_atoms,), -1, dtype=torch.long, device=z.device)
                    local[members] = torch.arange(members.shape[0], device=z.device)
                    sel = in_eeq & (batch[edge_all[1]] == b)
                    ei_b, vec_b = local[edge_all[:, sel]], edge_vec_all[sel] / self.bohr
                charges.append(self._eeq_charges_large(
                    z[members], pos_au[members], ei_b, vec_b,
                    cn_eeq[members], total_charge[b], cell_b, periodic, num_graphs == 1))
            else:
                charges.append(self.eeq_charges(z[members], pos_au[members],
                                                cn_eeq[members], total_charge[b],
                                                cell_b, periodic))
        q = torch.cat(charges)

        # on a CPU the C++ kernels evaluate the polarizabilities and the two- and three-body terms
        # (differentiable once: not in a training step)
        kernels = False
        if not torch.jit.is_scripting():
            kernels = (self.fast_active and not z.is_cuda and not (self.training and torch.is_grad_enabled())
                       and self.cpu_kernels_apply(n_atoms))
        e2_cpu, e3_cpu = torch.zeros_like(cn_d4), torch.zeros_like(cn_d4)
        if kernels:
            e2_cpu, e3_cpu, alpha_iw = self._terms_cpu(z, edge_index, edge_vec, batch, cn_d4, q)
        else:
            alpha_iw = self.dynamic_polarizabilities(z, self.reference_weights(z, cn_d4, q))

        in_pair = r <= self.cutoff_pair / self.bohr
        edge_pair, r_pair = edge_index, r
        if not bool(in_pair.all()):
            edge_pair, r_pair = edge_index[:, in_pair], r[in_pair]
        if kernels:
            e2 = e2_cpu
        elif self.recompute_pairs and not torch.jit.is_scripting():
            e2 = self._two_body_chunked(z, edge_pair, r_pair, alpha_iw, n_atoms)
        else:
            e2 = self.two_body_energy(z, edge_pair, r_pair, alpha_iw, n_atoms)
        node_energy = e2
        e_tail = torch.zeros_like(e2)
        if self.tail_correction:
            for b in range(num_graphs):
                cell_b = cell[b] / self.bohr
                if bool(pbc[b].any()) and bool(cell_b.abs().sum() > 1e-8):
                    members = torch.nonzero(batch == b).squeeze(1)
                    e_tail = e_tail.index_add(
                        0, members, self.tail_energy(z[members], alpha_iw[members], cell_b))
            node_energy = node_energy + e_tail
        e3 = torch.zeros_like(e2)
        if kernels:
            e3 = e3_cpu
            node_energy = node_energy + e3
        elif bool(self.s9 != 0.0):
            # the ATM term uses C6 coefficients of the *neutral* atoms
            weights_neutral = self.reference_weights(z, cn_d4, torch.zeros_like(q))
            alpha_neutral = self.dynamic_polarizabilities(z, weights_neutral)
            in_triple = r <= self.cutoff_triple / self.bohr
            ei_t, vec_t, r_t = edge_index[:, in_triple], vec_au[in_triple], r[in_triple]
            cpu_tiles = False
            lanes = False
            if not torch.jit.is_scripting():
                fast3 = self.fast_active and not z.is_cuda and self._fast_three_body_allowed(False, n_atoms)
                lanes = fast3 and self._lanes_apply(n_atoms)
                cpu_tiles = fast3 and not lanes and n_atoms <= 20000
            if lanes:
                e3 = self._three_body_kernels(z, ei_t, vec_t, alpha_neutral, n_atoms)
            elif cpu_tiles:
                c6_neutral = (3.0 / math.pi) * (alpha_neutral * self.cp_weights) @ alpha_neutral.t()
                e3 = self._three_body_cpu(z, ei_t, vec_t, r_t, c6_neutral, n_atoms)
            elif self.checkpoint_triplets and not torch.jit.is_scripting():
                e3 = self._three_body_chunked(z, pos_au, ei_t, vec_t, r_t, alpha_neutral, cell / self.bohr, batch,
                                              n_atoms)
            else:
                if n_atoms > 20000:
                    raise ValueError("the scripted D4 three-body term needs the dense C6 "
                                     "matrix (more than 20000 atoms); set s9 = 0")
                c6_neutral = (3.0 / math.pi) * (alpha_neutral * self.cp_weights) @ alpha_neutral.t()
                e3 = three_body_energy(z, ei_t, vec_t, r_t, c6_neutral, self.pair_radius_table(),
                                       self.s9, self.alp / 3.0, self.cutoff_triple / self.bohr,
                                       self.switch_width_triple / self.bohr, n_atoms)
            node_energy = node_energy + e3
        return {
            "node_energy": node_energy * self.hartree,
            "energy_2body": structure_sum(e2, batch, num_graphs, self.pure_float32) * self.hartree,
            "energy_3body": structure_sum(e3, batch, num_graphs, self.pure_float32) * self.hartree,
            "energy_tail": structure_sum(e_tail, batch, num_graphs, self.pure_float32) * self.hartree,
            "coordination_numbers": cn_d4,
            "charges": q,
            "polarizabilities": alpha_iw[:, 0],
            "dynamic_polarizabilities": alpha_iw,
            "node_features": torch.stack([cn_d4, q, alpha_iw[:, 0]], dim=1),
        }

    @torch.jit.ignore
    def forward(self, data) -> Dict[str, Tensor]:
        """Evaluate a (batched) :class:`~xnn.common.data.AtomicGraph`.

        Adds ``"energy"`` ``(B,)`` to the keys of :meth:`evaluate`.
        """
        return evaluate_on_graph(self, data)


@register_model("d4")
class D4Dispersion(DispersionCorrection):
    """D4 dispersion as an xnn potential, standalone or wrapped around a model.

    Standalone (``model=None``) it is the pure D4 dispersion energy -- what
    ``dftd4`` computes -- and is registered as the model ``"d4"``. Given a
    short-range ``model`` it adds the D4 energy to that model's prediction
    (see :class:`~xnn.common.models.dispersion.DispersionCorrection` for the
    wrapper semantics). Enable from a config with ``model.extra["dispersion"]``
    or wrap directly::

        model = D4Dispersion(build_model(cfg.model), cutoff_pair=12.0,
                             switch_width_pair=2.0)
        out = ForceStressOutput(model, compute_stress=True)(graph)

    Parameters
    ----------
    model : InteratomicPotential or None, optional
        The short-range model to correct; ``None`` for pure dispersion.
    **d4_options
        Keyword arguments of :class:`DFTD4` (damping parameters, cutoffs,
        switching widths, ``trainable``).

    Attributes
    ----------
    d4 : DFTD4
        The dispersion evaluator (alias of ``term``).

    Notes
    -----
    Besides the wrapper's common outputs, ``forward`` adds the per-atom
    ``"eeq_charges"``, ``"polarizabilities"`` and
    ``"dynamic_polarizabilities"``; standalone, ``"node_features"`` is the
    per-atom (CN, EEQ charge, static polarizability) triple.
    """

    def __init__(self, model: Optional[nn.Module] = None, **d4_options):
        super().__init__(DFTD4(**d4_options), model)

    @property
    def d4(self) -> DFTD4:
        """The :class:`DFTD4` evaluator."""
        return self.term

    @classmethod
    def from_config(cls, cfg) -> "D4Dispersion":
        """Build a standalone D4 model; options are read from ``cfg.extra``.

        Recognized keys are the :class:`DFTD4` arguments (``s6, s8, a1, a2,
        s9, alp, ga, gc, wf, cutoff_pair, cutoff_triple, cutoff_cn,
        cutoff_eeq_cn, switch_width_pair, switch_width_triple, trainable``).
        ``cfg.cutoff`` is ignored: the neighbor-list radius follows from the
        D4 cutoffs. To *correct* another model with D4 put the same keys
        under that model's ``extra["dispersion"]`` instead.
        """
        return cls(None, **options_from_extra(cfg.extra or {}, _D4_KEYS))


_D4_DIRECT = None


def _d4_direct():
    """:mod:`~xnn.common.models.dispersion_fast.d4_direct`, imported once."""
    global _D4_DIRECT
    if _D4_DIRECT is None:
        from .dispersion_fast import d4_direct
        _D4_DIRECT = d4_direct
    return _D4_DIRECT


_D4_KEYS = ("s6", "s8", "a1", "a2", "s9", "alp", "ga", "gc", "wf",
            "cutoff_pair", "cutoff_triple", "cutoff_cn", "cutoff_eeq_cn",
            "switch_width_pair", "switch_width_triple", "trainable",
            "regime", "cutoff_eeq", "eeq_solver", "checkpoint_triplets", "recompute_pairs",
            "triplet_chunk", "triplet_cache", "tail_correction")


def enable_eeq_reuse(model, enabled: bool = True, **options) -> int:
    """Switch the EEQ reuse between steps on (or off) for every D4 term of a model.

    The hook of the molecular-dynamics channels (ASE calculator, MDI engine):
    walks ``model`` for :class:`DFTD4` modules and calls their
    :meth:`~DFTD4.enable_eeq_reuse`. Returns the number of terms found (0 when
    the model has no D4 term, in which case the option has no effect).
    """
    terms = [m for m in model.modules() if isinstance(m, DFTD4)]
    for term in terms:
        term.enable_eeq_reuse(enabled, **options)
    return len(terms)


def d4_options_from_extra(extra: dict) -> dict:
    """Pick the :class:`DFTD4` keyword arguments out of a config ``extra`` dict."""
    return options_from_extra(extra, _D4_KEYS)
