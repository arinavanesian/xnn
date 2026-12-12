"""NDDO semiempirical Hamiltonians (MNDO family) as xnn models.

:class:`NDDO` is the shared base of PM3, PM6, PM6-ORG and PM7: a restricted
(closed shell) or unrestricted Hartree-Fock calculation with the neglect of
diatomic differential overlap,

    E = E_el + sum_{A<B} E_core(A, B),     E_el = 1/2 sum_mu,nu P_mu,nu (H_mu,nu + F_mu,nu),

over a minimal valence basis of Slater orbitals (``s``, ``p`` and, for some
elements, ``d``), with

* one-center core energies ``U`` and two-electron integrals (parameters for
  the main group, Slater-Condon integrals of internal exponents for ``d``
  shells and transition metals);
* two-center resonance integrals ``H_mu,la = (beta_mu + beta_la) / 2 S_mu,la``
  from the exact overlaps of the Slater orbitals;
* two-center two-electron and electron-core integrals from the multipole
  expansion of the charge distributions (see :mod:`.twocenter`);
* a method-specific core-core repulsion and, for some methods, post-SCF
  corrections (dispersion, hydrogen bonds, molecular-mechanics terms).

The model's ``energy`` is the heat of formation in eV (``Delta H_f / 23.06``),
the quantity semiempirical methods are parameterized for: it is the total
energy minus the energies of the isolated atoms in their reference
configurations, plus the experimental heats of formation of the gaseous atoms.
Forces are its negative gradient. The heat of formation in kcal/mol, the
total and electronic energies, the core-core energy, the atomic charges, the
dipole moment, the energy of the highest occupied orbital (``homo_energy``, eV)
and Koopmans' ionization potential (``ionization_potential``, its negative)
are returned as well.

Original and trainable
----------------------
Built with the published parameters (``PM6()`` reads the ``pm6`` values of
MOPAC 23.2.5, see :mod:`xnn.sqmnn.common.published`) the models reproduce the
reference program MOPAC; ``trainable=`` turns named parameter groups
(``"BETAS"``, ``"USS"``, ``"ZS"``, ``"ALPB"``, ``"FN11"``, ...) into
``torch.nn.Parameter`` tables refit by gradient descent like any xnn model.
:meth:`NDDO.parameter_set` exports the current values,
which :func:`~xnn.sqmnn.common.parameters.write_parameters` writes as a MOPAC
``EXTERNAL`` file.

Derivatives
-----------
The SCF energy is stationary in the density, so forces and parameter
gradients of the energy follow from the converged density held fixed. When
parameters are trained (training mode, parameters requiring gradients) the
converged density is in addition returned by :class:`~.scf.SCFDensity`, whose
backward pass solves the coupled-perturbed equations: the parameter gradients
of the forces, charges and dipoles are then exact as well.

With ``position_response`` the density is in addition a function of the
positions, differentiable to any order. Second derivatives of the energy taken
by autograd (Hessians, Hessian-vector products, see
:func:`xnn.common.models.hessian_vector_product`) are then exact, and so are
their parameter gradients.

Scope: molecules and periodic cells at the Gamma point (see :mod:`~.periodic`);
closed-shell RHF, and UHF for open shells (``spin_multiplicity`` > 1, or an odd
electron count).
"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Sequence, Tuple, Union

import torch
from torch import Tensor, nn

from xnn.common.data import AtomicGraph
from xnn.common.models import InteratomicPotential
from xnn.common.models.fast import AutoPolicy

from ..common import elements as el
from ..common.constants import EV_TO_KCAL
from ..common.parameters import ELEMENT_PARAMETERS, GAUSSIAN_PARAMETERS, PAIR_PARAMETERS, ParameterSet, read_parameters
from . import compiled_cpu, heap, periodic
from . import scf as scf_module
from .angular import L_OF, MOLECULAR, dipole_factors, pair_type
from .bond_order import BondOrder, with_values
from .bond_order import from_tensors as bond_order_from_tensors
from .bond_order import index as bond_order_index
from .bond_order import pair_values as bond_order_pair_values
from .core import (
    build_integrals,
    charges_and_dipole,
    electron_counts,
    energy_outputs,
    initial_guess,
    make_plan,
    table_key,
)
from .corrections import DISPERSION, HBOND, HH_SHORT, YNE
from .derived import element_quantities
from .graphed import GraphedFunction, replay, synchronizes
from .integrals import constants, device_constant, take0
from .scf import (
    CAPTURE_AFTER,
    PSEUDO_MIN_BASIS,
    PSEUDO_THRESHOLD,
    QUASI_NEWTON_THRESHOLD,
    Layout,
    SCFDensity,
    SCFGraphCache,
    SCFResult,
    _per_device,
    empty_result,
    homo_orbitals,
    lowest,
    pack_one_center,
    pack_pairs,
    put_structures,
    restart_mask,
    restrict,
    run_scf,
    search_guess,
    search_schedule,
    stabilize,
    take_structures,
    unrestricted_form,
)
from .twocenter import pair_tables

_ELEMENT_NAMES = ELEMENT_PARAMETERS + GAUSSIAN_PARAMETERS
# the energies of energy_outputs, in the order of the graphed outputs
_ENERGY_KEYS = ("node_energy", "energy", "heat_of_formation", "total_energy", "electronic_energy",
                "core_core_energy")
# the parameters of the core-core terms (see NDDO.core_parameters)
_CORE_PARAMETERS = ("XFAC", "ALPB", "ALP") + tuple(f"FN{n}{j}" for n in (1, 2, 3) for j in (1, 2, 3, 4)) + ("PAR",)
#: The SCF convergence of a PM model by default: the largest density change and the energy change (eV) between
#: iterations. The energy criterion is MOPAC's default, 1e-4 kcal/mol; the density threshold keeps the forces well
#: within those of MOPAC's default convergence and keeps open-shell atoms and ions from stopping early on a higher
#: state, which the energy change alone does not. Closed shells stop at the looser density change
#: :data:`SCF_TOL_DENSITY_CLOSED`, where they reach the same states. These set how far the SCF converges, not how
#: closely xnn reproduces MOPAC: converged equally far (:data:`TIGHT_TOL_DENSITY`, :data:`TIGHT_TOL_ENERGY` and
#: MOPAC's ``PRECISE SCFCRT=1.D-12``), the two agree to round-off.
SCF_TOL_DENSITY = 1e-5
SCF_TOL_DENSITY_CLOSED = 1e-4
SCF_TOL_ENERGY = 1e-4 / EV_TO_KCAL
#: An SCF converged to the round-off of float64, which Hessians (``position_response``) converge to at least.
TIGHT_TOL_DENSITY = 1e-9
TIGHT_TOL_ENERGY = 1e-10
#: The SCF runs of a cold start of a PM model by default, as (initial Fermi temperature in eV, annealing
#: iterations): a short annealing first (whole-electron swaps between orbitals in the first iterations of long chains
#: otherwise take many iterations to settle), then two longer schedules where the first run needs them.
SCF_STARTS = ((0.5, 4), (1.0, 80), (2.0, 25))
#: The same for a structure that takes the quasi-Newton rotations (``scf_rotations``) and has at least
#: :data:`SHORT_START_BASIS` basis functions: the first start annealed over two iterations, which saves two full
#: diagonalizations (smaller molecules take more iterations from it).
QUASI_NEWTON_STARTS = ((0.5, 2), (1.0, 80), (2.0, 25))
SHORT_START_BASIS = 150
#: Whether the fast path pads a batch to the shapes of a bucket (ghost atoms without orbitals or core charge, see
#: :meth:`NDDO._bucket_plan`), so that its CUDA graphs replay for every batch of those shapes, per device type.
BUCKETS = {"cpu": False, "cuda": True}
#: Buckets (and their graphs) kept, the most recently used.
BUCKET_CAPACITY = 64
#: Paddings of batch compositions kept, the most recently used (see :meth:`NDDO._bucket_plan`).
PADDED_CAPACITY = 512
#: Bucket sizes per doubling of a size above 4 (a power of two): 4 means sizes 4, 5, 6, 7, 8 times a power of two
#: (at most a quarter of padding), 2 means 2, 3, 4 times a power of two (fewer buckets, at most half of padding).
BUCKET_SPACING = 2
#: Whether a cold batch of closed and open shells solves its closed shells restricted, apart from the open shells,
#: per device type (fewer operations; on a GPU a second, smaller run costs more than it saves).
SPLIT_SPINS = {"cpu": True, "cuda": False}
#: On a GPU without the graphs of the fast path, the largest batch of further cold starts (the smeared runs of
#: :attr:`NDDO.scf_starts` of the open shells and of the structures that need them), in runs times basis functions
#: squared, that runs on the host: hundreds of launched iterations of a few small matrices cost more than the host's
#: arithmetic and the transfers.
HOST_RESTART_ELEMENTS = 2 * 64 * 64
#: Where ``use_fast="auto"`` replays graphs on a GPU: below a size, the ordered atom pairs of the largest structure
#: of the batch (the replays cost memory and work that the launches of large structures no longer repay), for an
#: evaluation and in training mode.
AUTO_POLICY = AutoPolicy(default_max_edges_float64=185_000)
AUTO_POLICY_TRAINING = AutoPolicy(max_edges_float64={"L40S": 5_000, "A30": 1_500},
                                  default_max_edges_float64=58_000)
_CORRECTION_CONSTANTS = {"YNE": YNE, "DISP": DISPERSION, "HBOND": HBOND, "HH_SHORT": HH_SHORT}
# the trainable values of the bond-order and resonance-overlap terms
_TERM_GROUPS = ("BOND_ORDER", "BOND_ORDER_WINDOW", "BOND_ORDER_CUTOFF", "RESONANCE_OVERLAP")


def _bond_order_args(bo: Optional[BondOrder]) -> list:
    """The trailing arguments of :class:`~.scf.SCFDensity` for a bond-order term (or none)."""
    return [bo, bo.coef, bo.lower, bo.width] if bo is not None else [None, None, None, None]


def _as(t: Tensor, dtype: Optional[torch.dtype]) -> Tensor:
    """``t`` in ``dtype`` where given."""
    return t if dtype is None else t.to(dtype)


def _element_pair(key) -> Tuple[int, int]:
    """The atomic numbers of an element pair written ``"C-N"``."""
    parts = str(key).split("-")
    if len(parts) != 2:
        raise ValueError(f"element pair {key!r}: write it as two symbols joined by '-', such as 'C-N'")
    return el.atomic_number(parts[0]), el.atomic_number(parts[1])
_N_GLOBALS = 61


@dataclass
class _Plan:
    q: dict
    ea: Tensor
    n_orb: Tensor
    k: int
    pa: Tensor
    pb: Tensor
    layout: Layout
    has: Tensor
    valid: Tensor
    signature: tuple = ()
    W1: Optional[Tensor] = None
    # CUDA graphs of the build by kind and inputs with gradients: "eval" (frozen parameters baked in, of q_ref),
    # "train" (positions and the derived quantities as inputs), "response" (the same at detached positions);
    # False where rejected
    graphs: Dict[tuple, object] = field(default_factory=dict)
    q_ref: Optional[dict] = None
    uses: int = 0


@dataclass
class _Bucket:
    """The graphs of the batches of one bucket (sizes, orbital count, elements): the integral build by kind (see
    :class:`_Plan`), the derived quantities baked into the ``"eval"`` graph, and the evaluations seen."""
    key: tuple
    graphs: Dict[tuple, object] = field(default_factory=dict)
    q_ref: Optional[dict] = None
    uses: int = 0


@dataclass
class _Padded:
    """A batch padded to its bucket: the atoms and pairs that are real, the positions of the ghost atoms and the
    plan's index tensors (the inputs of the bucket's graphs)."""
    n_real: int
    real: Tensor
    pair_real: Tensor
    ghost_pos: Tensor
    z: Tensor
    batch: Tensor
    tensors: List[Tensor]
    # the tensors in one byte buffer (the input of the bucket's graphs) and its layout
    index: Optional[Tensor] = None
    spec: list = field(default_factory=list)


def _round_up(x: int) -> int:
    """The smallest bucket size that is at least ``x``: ``m 2^e`` with ``m`` from :data:`BUCKET_SPACING` to twice
    that, sizes up to 4 as they are."""
    if x <= 4:
        return max(x, 1)
    e = max(0, x.bit_length() - BUCKET_SPACING.bit_length())
    return -(-x // (1 << e)) << e


class _PlanCache(dict):
    """Plans per composition; copies and pickles of a model start with an empty cache (graphs belong to one
    process and device)."""

    def __getstate__(self):
        return {}

    def __reduce__(self):
        return (_PlanCache, ())

    def __deepcopy__(self, memo):
        return _PlanCache()


def _tensor_leaves(q: dict, prefix: tuple = ()):
    """The tensors of the derived quantities ``q`` (nested dictionaries included) with their key paths."""
    out = []
    for key, v in q.items():
        if isinstance(v, Tensor):
            out.append((prefix + (key,), v))
        elif isinstance(v, dict):
            out.extend(_tensor_leaves(v, prefix + (key,)))
    return out


def _composition(z: Tensor, batch: Tensor) -> tuple:
    """The atomic numbers and structure indices of a batch as tuples (one read from the device)."""
    both = torch.cat([z.long(), batch.long()]).tolist()
    n = int(z.shape[0])
    return tuple(both[:n]), tuple(both[n:])


def _hybrid_mask(kind: str) -> List[List[bool]]:
    """Whether a product of two orbitals in molecular order is an ``sp`` (or ``pd``) hybrid."""
    return [[pair_type(L_OF[a], L_OF[b]) == kind for b in MOLECULAR] for a in MOLECULAR]


def _host_quantities(uz: Sequence[int], tables: Dict[str, Tensor]) -> dict:
    """:func:`~.derived.element_quantities` of the elements ``uz`` from per-element parameter tables on a GPU,
    computed on the host and moved to the device in one copy each way (with their derivatives): the many
    operations on tensors of a few elements cost a kernel launch each on a GPU."""
    names = list(tables)
    device = tables[names[0]].device
    host = torch.stack([tables[name] for name in names]).cpu()[:, list(uz)]
    q = element_quantities(uz, dict(zip(names, host.unbind(0))))
    leaves = _tensor_leaves(q)
    packed = [(path, v) for path, v in leaves if v.dtype == host.dtype]
    flat = torch.cat([v.reshape(-1) for _, v in packed]).to(device)
    moved = [x.view(v.shape) for x, (_, v) in zip(flat.split([v.numel() for _, v in packed]), packed)]
    rest = [(path, v) for path, v in leaves if v.dtype != host.dtype]
    return _with_leaves(q, [path for path, _ in packed] + [path for path, _ in rest],
                        moved + [v.to(device) for _, v in rest])


def _with_leaves(q: dict, paths, values) -> dict:
    """``q`` with the tensors at ``paths`` replaced by ``values``."""
    out = dict(q)
    for path, v in zip(paths, values):
        d = out
        for key in path[:-1]:
            d[key] = dict(d[key])
            d = d[key]
        d[path[-1]] = v
    return out


def _q_signature(q: dict) -> tuple:
    """The structural (non-tensor) part of the derived quantities: equal signatures share a plan."""
    def walk(d):
        return tuple((key, walk(v) if isinstance(v, dict) else repr(v)) for key, v in d.items()
                     if not isinstance(v, Tensor))
    return walk(q)


def _on_device(device: torch.device, layout: Layout, tensors: List[Tensor],
               bond_order: Optional[BondOrder]) -> Tuple[Layout, List[Tensor], Optional[BondOrder]]:
    """A layout, tensors and bond-order pairs on ``device``."""
    moved = Layout(layout.n_struct, layout.n_basis, layout.k, layout.atom_struct.to(device), layout.ao.to(device),
                   layout.pair_a.to(device), layout.pair_b.to(device), layout.valid.to(device),
                   layout.group_min_pairs)
    moved.padded_pairs, moved.fixed = layout.padded_pairs, layout.fixed
    bo = None
    if bond_order is not None:
        bo = BondOrder(*[t.to(device) for t in bond_order.tensors()], bond_order.n_struct, bond_order.n_basis,
                       bond_order.k, bond_order.masked)
    return moved, [t.to(device) for t in tensors], bo


def _host_restarts(H: Tensor, runs: int) -> bool:
    """Whether ``runs`` further cold starts of the basis size of ``H`` run on the host (a GPU batch of at most
    :data:`HOST_RESTART_ELEMENTS`)."""
    return H.is_cuda and runs * H.shape[-1] ** 2 <= HOST_RESTART_ELEMENTS


def _result_on(device: torch.device, result: SCFResult) -> SCFResult:
    return SCFResult(*[x.to(device) if isinstance(x, Tensor) else x for x in result])


class ColdStartSCF:
    """The SCF of a cold start of a model with the attributes ``max_iter``, ``tol_density``, ``tol_energy``,
    ``scf_starts``, ``restart_gap`` and ``search_starts`` (see :class:`NDDO`), and the dtype such a model (with
    its parameters in ``element_table``) computes in."""

    #: The dtype of the model this one is a part of, where that model keeps these tables in float64 whatever its
    #: own dtype (PM6-ML); ``None``: the dtype of the tables.
    model_dtype: Optional[torch.dtype] = None

    #: How the rotated SCF iterations extrapolate: ``"fock_diis"``, ``"quasi_newton"`` or ``"auto"`` (see
    #: :class:`NDDO`).
    scf_rotations: str = "fock_diis"

    #: Whether a cold start follows its solutions out of saddle points of the energy (see :class:`NDDO`).
    scf_stability: bool = False

    def _quasi_newton(self, device: torch.device) -> bool:
        """Whether the rotated iterations on ``device`` take the quasi-Newton steps: always with
        ``"quasi_newton"``, on a CPU with ``"auto"`` (on a GPU the Fock DIIS steps replay CUDA graphs)."""
        return self.scf_rotations == "quasi_newton" or (self.scf_rotations == "auto" and device.type == "cpu")

    def _starts(self, layout: Layout, H: Tensor) -> tuple:
        """The SCF runs of a cold start of the structures of ``layout`` (core Hamiltonians ``H``):
        :attr:`scf_starts`, or with ``"auto"`` :data:`SCF_STARTS` with the first run annealed per structure, over
        the iterations of
        :data:`QUASI_NEWTON_STARTS` where the structure takes the quasi-Newton rotations and has
        :data:`SHORT_START_BASIS` basis functions or more. Returns the runs and the first run's schedule per
        structure, ``(temperatures (B,), iterations (B,))``, or ``None`` where every structure anneals alike."""
        device = H.device
        if not isinstance(self.scf_starts, str):
            return self.scf_starts, None
        if not self._quasi_newton(device):
            return SCF_STARTS, None
        short = layout.valid.sum(-1) >= max(int(_per_device(PSEUDO_MIN_BASIS, device)), SHORT_START_BASIS)
        if not bool(short.any()):
            return SCF_STARTS, None
        if bool(short.all()):
            return QUASI_NEWTON_STARTS, None
        kt = H.new_full(short.shape, SCF_STARTS[0][0])
        steps = torch.where(short, QUASI_NEWTON_STARTS[0][1], SCF_STARTS[0][1]).to(torch.long)
        return SCF_STARTS, (kt, steps)

    @property
    def computes_in_float64(self) -> bool:
        """Whether the dtype of the model's tables says nothing about the dtype of a model that holds it (see
        :func:`~xnn.common.models.outputs.dtype_source`): it computes in float64 whatever its dtype, except a
        float32 model with ``pure_float32``, or its tables are kept in float64 (:attr:`model_dtype`)."""
        return self.work_dtype() == torch.float64 or self.element_table.dtype == torch.float64

    def work_dtype(self) -> torch.dtype:
        """The dtype every step computes in: float64, or float32 in a float32 model with ``pure_float32`` (see
        :func:`~xnn.common.models.base.set_pure_float32`)."""
        model_dtype = self.element_table.dtype if self.model_dtype is None else self.model_dtype
        return torch.float32 if self.pure_float32 and model_dtype == torch.float32 else torch.float64

    def _kernels(self) -> bool:
        """Whether the C++ kernels may run (see :func:`~.scf.run_scf`): not where the model computes in float32."""
        return self.work_dtype() == torch.float64

    def _scf_tolerances(self) -> Tuple[float, float]:
        """The SCF's convergence thresholds, density and energy (eV)."""
        return self.tol_density, self.tol_energy

    def _closed_tolerance(self) -> float:
        """The density threshold of the closed shells where looser than :meth:`_scf_tolerances`' (0: none)."""
        return 0.0

    def _cold_scf(self, layout: Layout, H: Tensor, W1: Tensor, W2: Tensor, n_alpha: Tensor, n_beta: Tensor,
                  uhf: bool, open_shell: Tensor, guess: Tensor, bond_order: Optional[BondOrder] = None,
                  graph_cache=None, graph_key: tuple = (), restart_key: Optional[tuple] = None):
        """The SCF of a cold start: the first of :attr:`scf_starts`, the others for the structures that need them
        (:func:`~.scf.restart_mask`; ``open_shell`` marks the open shells), then any :attr:`search_starts`; per
        structure the lowest solution, after each run's solution is followed out of saddle points where
        :attr:`scf_stability` (:func:`~.scf.stabilize`; so further starts never give a higher one). The further
        starts run on the structures without the ghost atoms of a bucket, a layout that their graphs keep:
        ``restart_key`` identifies it (the batch composition; by default ``graph_key``, which does where the batch
        is not a bucket)."""
        def start(lay, h, w1, w2, na, nb, g, bo, kt, steps, cache, key, spin=None, schedule=None):
            return run_scf(lay, h, w1, w2, na, nb, uhf, g, self.max_iter, *self._scf_tolerances(),
                           smearing=kt, smear_steps=steps, spin_guess=spin, graph_cache=cache, graph_key=key,
                           bond_order=bo, schedule=schedule, kernels=self._kernels(),
                           quasi_newton=self._quasi_newton(h.device), closed_tol_density=self._closed_tolerance())
        def check(lay, h, w1, w2, na, nb, run, bo):
            if not self.scf_stability:
                return run
            with torch.no_grad():
                threshold = QUASI_NEWTON_THRESHOLD if self._quasi_newton(h.device) else PSEUDO_THRESHOLD
                return stabilize(lay, h.detach(), pack_one_center(w1.detach()), pack_pairs(lay, w2.detach()), run,
                                 na, nb, uhf, self.max_iter, *self._scf_tolerances(), bo, self._quasi_newton(h.device),
                                 float(_per_device(threshold, h.device)))
        full = (layout, H, W1, W2, n_alpha, n_beta, guess, bond_order)
        schedule_of_starts, first_schedule = self._starts(layout, H)
        first = start(*full, *schedule_of_starts[0], graph_cache, graph_key, schedule=first_schedule)
        result = check(layout, H, W1, W2, n_alpha, n_beta, first, bond_order)
        # the other runs where the first may have settled in an excited aufbau state: all of them in one batch,
        # the structures that need them once per schedule
        if len(schedule_of_starts) > 1:
            need = restart_mask(first, open_shell, self.restart_gap)
            if bool(need.any()):
                idx = need.nonzero().squeeze(-1)
                starts = schedule_of_starts[1:]
                m = int(idx.numel())
                rep = idx.repeat(len(starts))
                sub, H_s, W1_s, W2_s, bo_s = restrict(layout, rep, H, W1, W2, bond_order)
                kt0 = torch.cat([H.new_full([m], kt) for kt, _ in starts])
                steps = torch.cat([torch.full([m], n, dtype=torch.long, device=H.device) for _, n in starts])
                inputs = [H_s, W1_s, W2_s, n_alpha[rep], n_beta[rep], guess[rep], kt0, steps]
                # on a GPU these runs (each hundreds of launch-bound iterations) replay the graphs of their batch
                # on the fast path, else small batches of them run on the host
                cache, key = None, ()
                host = False
                if graph_cache is not None:
                    base = graph_key if restart_key is None else restart_key
                    cache, key = graph_cache, base + ("restarts",) + tuple(idx.tolist())
                else:
                    host = _host_restarts(H, int(rep.numel()))
                if host:
                    sub, inputs, bo_s = _on_device(torch.device("cpu"), sub, inputs, bo_s)
                H_s, W1_s, W2_s, na, nb, g, kt0, steps = inputs
                both = start(sub, H_s, W1_s, W2_s, na, nb, g, bo_s, max(kt for kt, _ in starts),
                             max(n for _, n in starts), cache, key, schedule=(kt0, steps))
                both = check(sub, H_s, W1_s, W2_s, na, nb, both, bo_s)
                if host:
                    both = _result_on(H.device, both)
                runs = [take_structures(both, torch.arange(j * m, (j + 1) * m, device=H.device))
                        for j in range(len(starts))]
                result = put_structures(result, lowest([take_structures(result, idx)] + runs), idx)
        if self.search_starts:
            results = [result]
            for i in range(self.search_starts):
                kicked, spin = search_guess(guess, layout, n_alpha, n_beta, uhf, i)
                kt, steps = search_schedule(i)
                results.append(check(layout, H, W1, W2, n_alpha, n_beta,
                                     start(layout, H, W1, W2, n_alpha, n_beta, kicked, bond_order, kt, steps,
                                           graph_cache, graph_key, spin), bond_order))
            result = lowest(results)
        return result


class NDDO(ColdStartSCF, InteratomicPotential):
    """Base class of the NDDO methods; see the module docstring.

    Parameters
    ----------
    parameters : str, Path or ParameterSet, optional
        The parameter set: a published name, a MOPAC ``EXTERNAL`` file or a
        :class:`~xnn.sqmnn.common.parameters.ParameterSet`; defaults to the
        method's published set.
    trainable : sequence of str, optional
        Parameter groups to refit: per-element names (``"USS"``, ``"BETAS"``,
        ``"ZS"``, ``"GSS"``, ``"FN11"``, ...), ``"ALPB"``/``"XFAC"`` (the
        diatomic core-core tables), ``"PAR"`` (the global parameters),
        the constants of the corrections (not part of a MOPAC parameter file):
        ``"YNE"`` (the acetylenic C-C correction of PM6, PM7 and PM6-ORG: its
        energy and the distances where its switch starts and ends), ``"DISP"``
        and ``"HBOND"`` (the scale and damping of the PM7 dispersion, the
        scales and O...O energy of the PM7 hydrogen bonds), ``"HH_SHORT"``
        (the height, width factor and centre of the short-range H-H term,
        which training switches on), the values of the
        terms below: ``"BOND_ORDER"`` (the energies), ``"BOND_ORDER_WINDOW"``
        (the windows, as lower edge and logarithm of the width),
        ``"BOND_ORDER_CUTOFF"`` (the cutoffs, as start and logarithm of the
        width) and ``"RESONANCE_OVERLAP"``, or ``"all"``.
        Empty (default) freezes the published method.
    yne_switch : str, optional
        The switch of the acetylenic C-C term: ``"polynomial"`` (default,
        the published method) has continuous first and second derivatives;
        ``"smooth"`` has continuous derivatives of every order, so that
        Hessians change smoothly with the C-C distance (for fits to
        curvatures); ``"off"`` removes the term.
    hbond_switch : str, optional
        The form of the PM7 hydrogen-bond term: ``"sharp"`` (default, the
        published method) has jumps where the search or a choice of
        reference atoms changes; ``"smooth"`` replaces each of them by a
        switch with continuous second derivatives and keeps every value
        outside the switches (see :func:`~.corrections.pm7_hbond`).
    hbond_torsion : str, optional
        The lone-pair and torsion factors of the PM7 hydrogen-bond term:
        ``"sharp"`` (default, the published method) has kinks where a
        hydrogen bond is planar or linear; ``"smooth"`` rounds them, so that
        forces and Hessians are continuous there (for fits to forces or
        curvatures; meant with ``hbond_switch="smooth"``).
    bond_order_terms : dict, optional
        An energy switched on by the bond order of atom pairs (see
        :mod:`~.bond_order`): per element pair (``"C-C"``, ``"N-N"``, ...),
        the energy in kcal/mol and the window of the Wiberg bond index where
        it switches on, ``[c, W_lo, W_hi]``, or with a cutoff of its own,
        ``[c, W_lo, W_hi, R_on, R_off]``. Default: none.
    bond_order_cutoff : sequence of float, optional
        The distances (Angstrom) where the bond-order terms start and finish
        switching off, for the pairs without a cutoff of their own; default
        ``(1.40, 1.65)``.
    resonance_overlap : dict, optional
        Factors ``kappa`` of the overlap in the resonance integrals of the
        p orbitals, ``beta (1 + kappa S)``, per element pair: one value for
        the pi overlaps, or ``[kappa_pi, kappa_sigma]``. Default: none.
    correction_constants : dict, optional
        Values of the constants of corrections by group (``"YNE"``,
        ``"DISP"``, ``"HBOND"``, as many values as the published ones), also
        the start of a trainable group; ``{"YNE": [12.0, 1.21, 1.45]}``, for
        example, widens the switch of the acetylenic term. Default: the
        published values. ``"HH_SHORT"`` adds the short-range H-H term
        ``A exp(-b (R - R_c)^2) S(R)`` (``[A, b, R_c]`` in kcal/mol,
        1/Angstrom^2 and Angstrom; ``S`` falls from 1 at 1.1 to 0 at 1.4
        Angstrom), which no published method has; its defaults
        (:data:`~.corrections.HH_SHORT`) give H2 its experimental bond length,
        heat of formation and frequency with the PM7 parameters.
    unrestricted : bool, optional
        Force spin-unrestricted SCF even for closed shells (default: only
        open shells are unrestricted).
    response : str, optional
        ``"auto"`` (default): exact density response in training mode when
        parameters require gradients; ``"always"`` / ``"never"``.
    position_response : bool, optional
        Make the SCF density a function of the positions as well, so that
        second derivatives of the energy (Hessians) and their parameter
        gradients are exact, as are the position derivatives of the HOMO
        energy, ionization potential, charges and dipole; default ``False``
        (forces need only the density itself). :func:`xnn.common.models.hessian` and
        :func:`~xnn.common.models.hessian_vector_product` switch it on for
        their own evaluations.
    max_iter, tol_density, tol_energy : optional
        SCF iteration limit and convergence thresholds (density, eV). By
        default the energy threshold is MOPAC's default criterion, 1e-4
        kcal/mol between iterations, and the density threshold
        (``tol_density="auto"``) 1e-5 for open shells and 1e-4 for closed
        shells (:data:`SCF_TOL_DENSITY`, :data:`SCF_TOL_DENSITY_CLOSED`,
        :data:`SCF_TOL_ENERGY`; 1e-5 for all with ``unrestricted``). A number
        sets the density threshold of every structure; an infinite one stops
        on the energy alone. They set how far
        the SCF converges: converged as far as MOPAC with ``PRECISE
        SCFCRT=1.D-12`` (``tol_density=1e-9, tol_energy=1e-10``), xnn
        reproduces it to round-off. Hessians converge at least that far. A
        converged structure also has an orbital gradient (largest element of
        ``F P - P F``) below ``1e4 tol_density`` (eV), 0.1 without a density
        threshold. A float32 model with
        ``pure_float32`` iterates in float32, where these thresholds are out
        of reach: the density threshold is then at least ``0.4 eps`` times
        the largest element of the core Hamiltonian in eV (``eps`` of
        float32: 5e-6 at 100 eV), the orbital gradient's 40 times the
        density's, an energy change counts from 16 units in the last place
        of the energy on, and the density response is solved to ``16 eps``
        of its right-hand side (see :func:`~.scf.float32_tolerance`).
    corrections : bool, optional
        Include the method's post-SCF and molecular-mechanics corrections
        (default ``True``; switching them off reproduces MOPAC's ``NOMM`` and
        the bare Hamiltonian).
    reuse_density : bool, optional
        Start the SCF from the previous call's converged density when the
        batch has the same atoms, charges and spins and no atom moved by more
        than :attr:`warm_start_distance` (a step of a geometry optimization or
        of molecular dynamics); default ``True``. Other batches start cold.
    density_cache : int, optional
        Batches whose converged SCF solutions are kept for ``reuse_density``,
        the most recent ones (default 1, the previous call's). In a fit that
        evaluates the same batches at every step, the number of batches lets
        each start from its own last solution.
    scf_starts : sequence of (float, int) or str, optional
        SCF runs of a cold start, as (initial Fermi temperature in eV,
        annealing iterations); the lowest-energy solution of each structure
        is kept. The default, ``"auto"``, takes :data:`QUASI_NEWTON_STARTS`
        for a molecule of :data:`SHORT_START_BASIS` or more basis functions
        with the quasi-Newton steps of ``scf_rotations``, else
        :data:`SCF_STARTS` (a short annealing, then two longer schedules).
        They find the ground state of open shells and of closed shells where
        a single run can settle in an excited aufbau state (cumulenes,
        ketenes, strained rings).
    restart_gap : float, optional
        The runs after the first of ``scf_starts`` take place for the
        structures that are open shells, whose first run did not converge, or
        whose first solution has a HOMO-LUMO gap below this (eV); default 6.5
        (excited closed-shell solutions have gaps of 3-6 eV).
        ``float("inf")`` runs them always. Every structure also stops
        iterating at its own convergence, so a structure gets the result it
        gets alone (:data:`SPLIT_SPINS`: closed shells of a batch with open
        shells run restricted apart).
    search_starts : int, optional
        Further SCF runs of a cold start from perturbed initial densities,
        alternately random orbital occupations (the two spins apart,
        annealed) and random density noise (plain); deterministic. The
        lowest solution is kept. They find lower solutions where every
        other start settles in the same excited one (open shells with
        degenerate pi orbitals, some transition states); default 0. About
        6 suffice; a cold start then takes 4-6 times as long.
    scf_rotations : str, optional
        How the SCF iterations that rotate the previous orbitals (molecules
        of 110 or more basis functions, near convergence) step:
        ``"fock_diis"`` extrapolates the Fock matrices by DIIS (on a GPU the
        iterations then replay CUDA graphs); ``"quasi_newton"`` extrapolates
        the orbital rotations instead (DIIS on the orbital gradient), with
        fewer matrix products per iteration, and starts rotating earlier.
        Both converge to the same solution. The default, ``"auto"``, takes
        ``"quasi_newton"`` on a CPU and ``"fock_diis"`` on a GPU.
    scf_stability : bool, optional
        Check the solution of each start of a cold start for saddle points of
        the energy and follow them down (default ``False``): where the
        orbital Hessian has a negative eigenvalue, the orbitals rotate along
        it to the lowest energy on that line and the SCF converges again from
        there (up to three rounds); the lowest checked solution is kept. This
        finds lower solutions where the SCF settles on a saddle point; a cold
        start takes about 1.5 to 3 times as long. It does not leave a local
        minimum above the ground state, which a hot start in ``scf_starts``
        (``[8.0, 10]``) may.
    use_fast : bool or str, optional
        The fast path (see :meth:`set_use_fast`): on a GPU, a batch composition evaluated before replays CUDA
        graphs; on a CPU, evaluations of large molecules run compiled integrals and Fock builds. ``True`` takes
        it, ``False`` never, ``"auto"`` (default) where it is faster.
        A periodic cell takes the reference path.
    lattice_sum : str, optional
        How the Coulomb terms of a periodic cell (the two-electron Coulomb
        integrals, the core attractions and the core-core repulsion) are
        summed over the images of its atoms. ``"cutoff"`` (default) is the
        real-space sum of the MOPAC program: the terms of the method up to
        17 Angstrom, point charges at a reduced distance from there to
        ``lattice_cutoff``, where the terms of every image but the nearest
        one of a pair end smoothly. The energy has a step where an image
        crosses 17 Angstrom unless the integrals of the method are
        point-charge values there (they are not for PM3 and PM6 in chains
        and layers). ``"ewald"`` sums the point-charge part ``e^2 / R`` of
        the terms over every translation by an Ewald sum and the rest of
        them over the images within ``lattice_cutoff``; it needs a cell with
        three periodic axes. In both sums the exchange term takes the
        nearest image of a pair, the resonance term every image, and a cell
        with three periodic axes the form of the method for such cells (see
        :mod:`~.periodic`). A cell must be neutral.
    lattice_cutoff : float, optional
        Range of the image sums of a periodic cell (Angstrom, default 30).
        With ``"cutoff"`` the point charges start at 17 Angstrom, or at two
        thirds of a range below 25.5 Angstrom.
    """

    #: Name of the published parameter set of the method.
    default_parameters = ""
    #: Method label (the MOPAC keyword).
    method = ""
    #: Blend the two-center Coulomb integrals into point charges below 7 Angstrom
    #: (PM7, PM6-ORG; see :func:`~.core.feather`).
    feather = False
    #: PM7's balance of the two-center integrals of transition metals (see :func:`~.core.pm7_balance`).
    balance_integrals = False
    #: The corrections of the method (see :func:`~.corrections.structure_corrections`) and the peptide
    #: torsion barrier of PM3 (kcal/mol).
    correction_kind = 0
    peptide_barrier = 0.0
    #: The constants of the corrections that ``trainable`` may name (see :meth:`correction_constants`).
    correction_groups = ()
    #: The core-core form (see :mod:`~.core`): 0 that of PM6, PM7 and PM6-ORG, 1 that of PM3.
    core_form = 0
    #: Largest atomic displacement (Angstrom) since the previous call for which
    #: the SCF restarts from that call's density. A density carried to an
    #: unrelated geometry (another sample of a training set) can converge to an
    #: excited SCF solution.
    warm_start_distance = 0.3
    #: Whether :meth:`corrections` covers the structures with a periodic cell (every term of the crystal once);
    #: a periodic cell is refused with the corrections on where it does not.
    periodic_corrections = False
    #: The Coulomb terms of an image pair in a cell with three periodic axes (one of
    #: :data:`~.periodic.CELL_FORMS`) by method label; a method without an entry keeps those of a molecule.
    cell_forms = {"PM3": "blend_beyond", "PM6": "blend_beyond", "PM6-ORG": "blend_within"}

    def __init__(self, parameters: Union[str, ParameterSet, None] = None,
                 trainable: Sequence[str] = (), unrestricted: bool = False,
                 response: str = "auto", max_iter: int = 300, tol_density: Union[float, str, None] = "auto",
                 tol_energy: Optional[float] = None, corrections: bool = True,
                 reuse_density: bool = True, density_cache: int = 1,
                 scf_starts: Union[str, Sequence] = "auto", restart_gap: float = 6.5,
                 search_starts: int = 0, scf_rotations: str = "auto", scf_stability: bool = False,
                 use_fast="auto",
                 position_response: bool = False,
                 yne_switch: str = "polynomial", hbond_switch: str = "sharp", hbond_torsion: str = "sharp",
                 correction_constants: Optional[Dict[str, Sequence[float]]] = None,
                 bond_order_terms: Optional[Dict[str, Sequence[float]]] = None,
                 bond_order_cutoff: Sequence[float] = (1.40, 1.65),
                 resonance_overlap: Optional[Dict[str, Union[float, Sequence[float]]]] = None,
                 lattice_sum: str = "cutoff", lattice_cutoff: float = periodic.LATTICE_CUTOFF):
        super().__init__()
        pset = (parameters if isinstance(parameters, ParameterSet)
                else read_parameters(parameters or self.default_parameters))
        self.parameter_source = pset.name
        # the model forms all atom pairs itself; the data pipeline only needs a
        # (positive) neighbor-list radius
        self.cutoff = 0.1
        self.unrestricted = bool(unrestricted)
        if response not in ("auto", "always", "never"):
            raise ValueError("response must be 'auto', 'always' or 'never'")
        self.response = response
        self.position_response = bool(position_response)
        if yne_switch not in ("polynomial", "smooth", "off"):
            raise ValueError("yne_switch must be 'polynomial', 'smooth' or 'off'")
        self.yne_switch = yne_switch
        if hbond_switch not in ("sharp", "smooth"):
            raise ValueError("hbond_switch must be 'sharp' or 'smooth'")
        self.hbond_switch = hbond_switch
        if hbond_torsion not in ("sharp", "smooth"):
            raise ValueError("hbond_torsion must be 'sharp' or 'smooth'")
        self.hbond_torsion = hbond_torsion
        self.max_iter = int(max_iter)
        auto = tol_density is None or tol_density == "auto"
        if isinstance(tol_density, str) and not auto:
            raise ValueError("tol_density must be 'auto' or a number")
        self.tol_density = float(SCF_TOL_DENSITY if auto else tol_density)
        # the closed shells' density threshold where looser (0: tol_density for every structure)
        self.closed_tol_density = SCF_TOL_DENSITY_CLOSED if auto and not unrestricted else 0.0
        self.tol_energy = float(SCF_TOL_ENERGY if tol_energy is None else tol_energy)
        self.use_corrections = bool(corrections)
        self.last_scf = None
        self.reuse_density = bool(reuse_density)
        if int(density_cache) < 1:
            raise ValueError("density_cache must be at least 1")
        self.density_cache = int(density_cache)
        if isinstance(scf_starts, str):
            if scf_starts != "auto":
                raise ValueError("scf_starts must be 'auto' or a list of [temperature, iterations]")
            self.scf_starts = "auto"
        else:
            self.scf_starts = tuple((float(kt), int(n)) for kt, n in scf_starts)
        self.restart_gap = float(restart_gap)
        self.search_starts = int(search_starts)
        if scf_rotations not in ("auto", "fock_diis", "quasi_newton"):
            raise ValueError("scf_rotations must be 'auto', 'fock_diis' or 'quasi_newton'")
        self.scf_rotations = scf_rotations
        self.scf_stability = bool(scf_stability)
        if lattice_sum not in ("cutoff", "ewald"):
            raise ValueError("lattice_sum must be 'cutoff' or 'ewald'")
        self.lattice_sum = lattice_sum
        if not float(lattice_cutoff) > 0.0:
            raise ValueError("lattice_cutoff must be positive")
        self.lattice_cutoff = float(lattice_cutoff)
        self.set_use_fast(use_fast)
        # the SCF and response graphs of the buckets (two entries each)
        self._scf_graphs = SCFGraphCache(capacity=2 * BUCKET_CAPACITY)
        self._plans = _PlanCache()
        self._padded = _PlanCache()
        self._bucket_elements: tuple = ()
        # the converged SCF solutions and positions of the recent batches, by composition and spins
        self._warm = _PlanCache()
        self._q_cache = {}
        # the pairs of the bond-order term per batch composition (see _bond_order_pairs)
        self._bo_pairs = _PlanCache()
        # the dtype of the kept plans, graphs and SCF solutions (see _forget)
        self._state_dtype = torch.float64

        nz = el.MAX_Z + 1
        table = torch.zeros(len(_ELEMENT_NAMES), nz, dtype=torch.float64)
        for z, values in pset.elements.items():
            if z < nz:
                for name, v in values.items():
                    table[_ELEMENT_NAMES.index(name), z] = v
        pairs = torch.zeros(len(PAIR_PARAMETERS), nz, nz, dtype=torch.float64)
        for (z1, z2), values in pset.pairs.items():
            if z1 < nz and z2 < nz:
                for name, v in values.items():
                    i = PAIR_PARAMETERS.index(name)
                    pairs[i, z1, z2] = pairs[i, z2, z1] = v
        glob = torch.zeros(_N_GLOBALS, dtype=torch.float64)
        for n_, v in pset.globals.items():
            if n_ < _N_GLOBALS:
                glob[n_] = v
        self.supported = tuple(z for z in pset.atomic_numbers if z < nz)

        term_groups = self._set_terms(bond_order_terms, bond_order_cutoff, resonance_overlap)
        groups = set(trainable or ())
        # the short-range H-H term is no part of a published method: on when its constants are given or trained
        self.hh_short = "HH_SHORT" in (correction_constants or {}) or "HH_SHORT" in groups
        if "all" in groups:
            groups = (set(_ELEMENT_NAMES) | set(PAIR_PARAMETERS) | {"PAR"} | set(self.correction_groups)
                      | set(term_groups))
            if yne_switch == "off":
                groups.discard("YNE")
            if not self.hh_short:
                groups.discard("HH_SHORT")
        unknown = (groups - set(_ELEMENT_NAMES) - set(PAIR_PARAMETERS) - {"PAR"} - set(self.correction_groups)
                   - set(term_groups))
        if unknown:
            raise ValueError(f"unknown trainable groups {sorted(unknown)} (the groups of the bond-order and "
                             "resonance terms need the terms)")
        if yne_switch == "off" and "YNE" in groups:
            raise ValueError("the YNE group cannot be trained with yne_switch='off'")
        self.trainable_groups = tuple(sorted(groups))
        self.register_buffer("element_table", table)
        self.register_buffer("pair_table", pairs)
        self.register_buffer("global_table", glob)
        # fixed in MOPAC, so not part of a parameter set or of the state of an untrained model
        given = dict(correction_constants or {})
        unknown = set(given) - set(self.correction_groups)
        if unknown:
            raise ValueError(f"{type(self).__name__} has no correction constants {sorted(unknown)}")
        for name, values in _CORRECTION_CONSTANTS.items():
            values = [float(v) for v in given.get(name, values)]
            if len(values) != len(_CORRECTION_CONSTANTS[name]):
                raise ValueError(f"correction constants {name} take {len(_CORRECTION_CONSTANTS[name])} values")
            if name == "YNE" and yne_switch == "off":
                values[0] = 0.0
            self.register_buffer(f"constants_{name}", torch.tensor(values, dtype=torch.float64), persistent=False)
        self.params = nn.ParameterDict()
        for name in self.trainable_groups:
            if name in _CORRECTION_CONSTANTS:
                self.params[name] = nn.Parameter(getattr(self, f"constants_{name}").clone())
            elif name in _TERM_GROUPS:
                self.params[name] = nn.Parameter(getattr(self, f"terms_{name}").clone())
            elif name in _ELEMENT_NAMES:
                self.params[name] = nn.Parameter(table[_ELEMENT_NAMES.index(name)].clone())
            elif name in PAIR_PARAMETERS:
                self.params[name] = nn.Parameter(pairs[PAIR_PARAMETERS.index(name)].clone())
            else:
                self.params["PAR"] = nn.Parameter(glob.clone())

    # parameter access

    def element_parameter(self, name: str, given: Optional[Dict[str, Tensor]] = None,
                          dtype: Optional[torch.dtype] = None) -> Tensor:
        """Per-element table ``(MAX_Z + 1,)`` of a parameter (trainable copy if any, or the one ``given``), cast
        to ``dtype`` where given."""
        if given and name in given:
            return _as(given[name], dtype)
        if name in self.params:
            return _as(self.params[name], dtype)
        return _as(self.element_table, dtype)[_ELEMENT_NAMES.index(name)]

    def pair_parameter(self, name: str, given: Optional[Dict[str, Tensor]] = None,
                       dtype: Optional[torch.dtype] = None) -> Tensor:
        """Symmetric diatomic table ``(MAX_Z + 1, MAX_Z + 1)`` of ``ALPB`` or ``XFAC`` (from the trainable copy if
        any, or the one ``given``), cast to ``dtype`` where given."""
        if (given and name in given) or name in self.params:
            m = _as(given[name] if given and name in given else self.params[name], dtype)
            return 0.5 * (m + m.transpose(0, 1))
        return _as(self.pair_table, dtype)[PAIR_PARAMETERS.index(name)]

    def global_parameters(self, given: Optional[Dict[str, Tensor]] = None,
                          dtype: Optional[torch.dtype] = None) -> Tensor:
        """The ``PARn`` values ``(61,)`` (index ``n``; the trainable copy if any, or the one ``given``), cast to
        ``dtype`` where given."""
        if given and "PAR" in given:
            return _as(given["PAR"], dtype)
        return _as(self.params["PAR"] if "PAR" in self.params else self.global_table, dtype)

    def correction_constants(self, name: str) -> Tensor:
        """The constants of a correction, the trainable copy if any: ``"YNE"`` (see
        :data:`~.corrections.YNE`), ``"DISP"`` (:data:`~.corrections.DISPERSION`), ``"HBOND"``
        (:data:`~.corrections.HBOND`) or ``"HH_SHORT"`` (:data:`~.corrections.HH_SHORT`)."""
        return self.params[name] if name in self.params else getattr(self, f"constants_{name}")

    def _set_terms(self, bond_order_terms, bond_order_cutoff, resonance_overlap) -> Tuple[str, ...]:
        """Tables of the bond-order and resonance-overlap terms (non-persistent buffers: the values are options);
        the groups they offer for training."""
        nz = el.MAX_Z + 1
        self.bond_order_terms = {str(k): [float(x) for x in v] for k, v in (bond_order_terms or {}).items()}
        self.bond_order_cutoff = [float(x) for x in bond_order_cutoff]
        self.resonance_overlap = {str(k): ([float(v)] if isinstance(v, (int, float)) else [float(x) for x in v])
                                  for k, v in (resonance_overlap or {}).items()}
        if len(self.bond_order_cutoff) != 2 or not self.bond_order_cutoff[1] > self.bond_order_cutoff[0]:
            raise ValueError("bond_order_cutoff takes two distances, the second larger")
        slots = torch.full((nz, nz), -1, dtype=torch.long)
        energy, window, cut = [], [], []
        sizes = {len(v) for v in self.bond_order_terms.values()}
        if sizes - {3, 5} or len(sizes) > 1:
            raise ValueError("bond_order_terms take [c, W_lo, W_hi] or [c, W_lo, W_hi, R_on, R_off] per element "
                             "pair, the same form for every pair")
        for i, (key, v) in enumerate(self.bond_order_terms.items()):
            za, zb = _element_pair(key)
            if slots[za, zb] >= 0:
                raise ValueError(f"bond_order_terms: element pair {key} given twice")
            slots[za, zb] = slots[zb, za] = i
            if not v[2] > v[1]:
                raise ValueError(f"bond_order_terms {key}: W_hi must be larger than W_lo")
            energy.append(v[0])
            window.append([v[1], math.log(v[2] - v[1])])
            if len(v) == 5:
                if not v[4] > v[3]:
                    raise ValueError(f"bond_order_terms {key}: R_off must be larger than R_on")
                cut.append([v[3], math.log(v[4] - v[3])])
        if not cut:
            r_on, r_off = self.bond_order_cutoff
            cut = [[r_on, math.log(r_off - r_on)]]
        self.register_buffer("bond_order_slots", slots, persistent=False)
        self.register_buffer("terms_BOND_ORDER", torch.tensor(energy, dtype=torch.float64), persistent=False)
        self.register_buffer("terms_BOND_ORDER_WINDOW", torch.tensor(window, dtype=torch.float64).reshape(-1, 2),
                             persistent=False)
        self.register_buffer("terms_BOND_ORDER_CUTOFF", torch.tensor(cut, dtype=torch.float64), persistent=False)
        slots = torch.full((nz, nz), -1, dtype=torch.long)
        width = max([len(v) for v in self.resonance_overlap.values()], default=1)
        if width > 2:
            raise ValueError("resonance_overlap takes kappa_pi or [kappa_pi, kappa_sigma] per element pair")
        kappa = []
        for i, (key, v) in enumerate(self.resonance_overlap.items()):
            za, zb = _element_pair(key)
            if slots[za, zb] >= 0:
                raise ValueError(f"resonance_overlap: element pair {key} given twice")
            slots[za, zb] = slots[zb, za] = i
            kappa.append(v + [0.0] * (width - len(v)))
        self.register_buffer("resonance_slots", slots, persistent=False)
        self.register_buffer("terms_RESONANCE_OVERLAP", torch.tensor(kappa, dtype=torch.float64).reshape(-1, width),
                             persistent=False)
        groups = ()
        if self.bond_order_terms:
            groups += _TERM_GROUPS[:3]
        if self.resonance_overlap:
            groups += _TERM_GROUPS[3:]
        return groups

    def _bond_order_pairs(self, z: Tensor, pa: Tensor, pb: Tensor, layout: Layout, n_struct: int, pos: Tensor,
                          padded: Optional[_Padded], key: tuple, lattice: Optional[periodic.Lattice] = None):
        """The bond-order term of a batch at the detached positions (for the SCF; ``None`` without the term) and
        the function giving it at other positions. Its pairs are those with an entry, or on a bucket's graphs
        every pair of the bucket (the shapes are fixed; the others get zero energy); their index is kept per
        batch composition ``key``. In a periodic cell (``lattice``) each pair is taken at its nearest image."""
        if not self.bond_order_terms:
            return None, lambda positions: None
        key = key + (str(pos.device),)
        entry = self._bo_pairs.pop(key, None)
        if entry is None:
            if padded is None:
                keep = (self.bond_order_slots[take0(z, pa), take0(z, pb)] >= 0).nonzero().squeeze(-1)
                pa, pb = pa[keep], pb[keep]
            entry = None
            if pa.shape[0] > 0:
                zero = pos.new_zeros(pa.shape[0])
                entry = (pa, pb, take0(z, pa), take0(z, pb),
                         bond_order_index(layout.atom_struct, layout.ao, pa, pb, n_struct, layout.n_basis, zero,
                                          zero, zero))
        self._bo_pairs[key] = entry                                # most recent last
        while len(self._bo_pairs) > PADDED_CAPACITY:
            self._bo_pairs.pop(next(iter(self._bo_pairs)))
        if entry is None:
            return None, lambda positions: None
        pa, pb, za, zb, skeleton = entry

        def values(positions: Tensor):
            if lattice is None:
                r = (take0(positions, pb) - take0(positions, pa)).norm(dim=-1)
            else:
                # the cells follow the positions: held fixed where those are (the response build)
                cells = lattice if positions.requires_grad else lattice._replace(cell=lattice.cell.detach())
                r = periodic.nearest_separations(positions, cells, pa, pb, layout.atom_struct).norm(dim=-1)
            coef, lower, width = self.bond_order_values(za, zb, r)
            if padded is not None:
                coef = coef * padded.pair_real
            return coef, lower, width

        here = with_values(skeleton, *values(pos))
        scf_term = with_values(skeleton, here.coef.detach(), here.lower.detach(), here.width.detach())
        return scf_term, lambda positions: here if positions is pos else with_values(skeleton, *values(positions))

    def term_values(self, name: str) -> Tensor:
        """The values of a group of the bond-order or resonance-overlap terms (the trainable copy if any):
        ``"BOND_ORDER"`` ``(n,)`` the energies (kcal/mol) of the element pairs in the order given,
        ``"BOND_ORDER_WINDOW"`` ``(n, 2)`` the window's lower edge and the logarithm of its width,
        ``"BOND_ORDER_CUTOFF"`` ``(n, 2)`` or ``(1, 2)`` the start of the cutoff and the logarithm of its width
        (Angstrom), ``"RESONANCE_OVERLAP"`` ``(n, 1)`` or ``(n, 2)`` the factors ``kappa``."""
        return self.params[name] if name in self.params else getattr(self, f"terms_{name}")

    def bond_order_values(self, za: Tensor, zb: Tensor, r: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        """The values of :class:`~.bond_order.BondOrder` (eV, window edge and width) of pairs of atomic numbers
        ``za``, ``zb`` at distances ``r`` (Angstrom); zero energy for pairs without an entry."""
        return bond_order_pair_values(self.bond_order_slots, self.term_values("BOND_ORDER").to(r.dtype),
                                      self.term_values("BOND_ORDER_WINDOW").to(r.dtype),
                                      self.term_values("BOND_ORDER_CUTOFF").to(r.dtype), za, zb, r)

    def resonance_factors(self, za: Tensor, zb: Tensor) -> Tensor:
        """The factors ``kappa`` ``(P, 1)`` or ``(P, 2)`` of :func:`~.core.resonance_overlap` of pairs of atomic
        numbers ``za``, ``zb`` (zero for pairs without an entry)."""
        slot = self.resonance_slots[za, zb]
        values = self.term_values("RESONANCE_OVERLAP").to(self.work_dtype())
        rows = values.index_select(0, slot.clamp(min=0))
        return torch.where((slot >= 0)[:, None], rows, torch.zeros_like(rows))

    def parameter_set(self) -> ParameterSet:
        """The current parameters as a :class:`ParameterSet` (for MOPAC export)."""
        out = ParameterSet(name=f"{self.parameter_source}")
        with torch.no_grad():
            for z in self.supported:
                values = {}
                for name in _ELEMENT_NAMES:
                    v = float(self.element_parameter(name)[z])
                    if v != 0.0:
                        values[name] = v
                out.elements[z] = values
            for name in PAIR_PARAMETERS:
                m = self.pair_parameter(name)
                for z1 in self.supported:
                    for z2 in self.supported:
                        if z2 <= z1 and float(m[z1, z2]) != 0.0:
                            out.pairs.setdefault((z1, z2), {})[name] = float(m[z1, z2])
            for n_, v in enumerate(self.global_parameters().tolist()):
                if v != 0.0:
                    out.globals[n_] = v
        return out

    # method hooks

    def core_core(self, za: Tensor, zb: Tensor, r: Tensor, gab: Tensor, tore_a: Tensor, tore_b: Tensor,
                  params: Optional[Dict[str, Tensor]] = None) -> Tensor:
        """Core-core repulsion of each pair (eV); ``r`` in Angstrom; ``params`` the tables of
        :meth:`core_parameters` (the model's where not given)."""
        raise NotImplementedError

    def export_core(self) -> nn.Module:
        """The scriptable core of :func:`~xnn.common.deploy.export_torchscript_potential` (see
        :class:`~.export.NDDOExport`): this model's tables on its device, one molecule per call."""
        from .export import NDDOExport
        return NDDOExport(self)

    def core_parameters(self, given: Optional[Dict[str, Tensor]] = None) -> Dict[str, Tensor]:
        """The parameter tables of the core-core terms (trainable copies where trained), in the dtype the model
        computes in; ``given``: trained parameters (by name, as in :attr:`params`) in place of the model's, such
        as the inputs of a graph."""
        dtype = self.work_dtype()
        out = {name: self.pair_parameter(name, given, dtype) for name in ("XFAC", "ALPB")}
        out["ALP"] = self.element_parameter("ALP", given, dtype)
        for n in (1, 2, 3):
            for j in (1, 2, 3, 4):
                out[f"FN{n}{j}"] = self.element_parameter(f"FN{n}{j}", given, dtype)
        out["PAR"] = self.global_parameters(given, dtype)
        return out

    def corrections(self, data: AtomicGraph, pos: Tensor) -> Tensor:
        """Per-atom post-SCF and molecular-mechanics energy corrections (kcal/mol)."""
        return pos.new_zeros(pos.shape[0])

    # helpers

    def _gaussian(self, z: Tensor, j: int):
        return (self.element_parameter(f"FN1{j}")[z], self.element_parameter(f"FN2{j}")[z],
                self.element_parameter(f"FN3{j}")[z])

    def _element_quantities(self, uz: Sequence[int]):
        # only the NDDO parameters and tables enter (not those of submodules such as a dispersion term)
        own = list(self.params.values()) + list(self.buffers(recurse=False))
        frozen = not (torch.is_grad_enabled() and any(p.requires_grad for p in self.params.values()))
        # in the dtype the model computes in, whatever that of the tables
        dtype = self.work_dtype()
        key = (tuple(uz), str(self.element_table.device), dtype, tuple(t._version for t in own))
        if frozen and key in self._q_cache:
            return self._q_cache[key]
        if self.element_table.is_cuda and self._graph_cache() is not None:
            q = _host_quantities(uz, {name: self.element_parameter(name, dtype=dtype) for name in _ELEMENT_NAMES})
        else:
            idx = torch.as_tensor(list(uz), device=self.element_table.device)
            q = element_quantities(uz, {name: self.element_parameter(name, dtype=dtype)[idx]
                                        for name in _ELEMENT_NAMES})
        if frozen:
            self._q_cache = {key: q}
        return q

    def _forget(self, dtype: torch.dtype) -> None:
        """Drop the plans, graphs, derived quantities and SCF solutions kept from evaluations in another dtype
        (``pure_float32`` was switched); those kept from now on are of ``dtype``."""
        for cache in (self._scf_graphs, self._plans, self._padded, self._warm, self._bo_pairs):
            cache.clear()
        self._q_cache = {}
        self.last_scf = None
        self._state_dtype = dtype

    def set_use_fast(self, use_fast) -> "NDDO":
        """Choose the fast path: ``True``, ``False`` or ``"auto"``.

        On a GPU a batch is padded to a bucket of sizes (see :meth:`_bucket_plan` and :data:`BUCKETS`); a bucket
        evaluated more than :data:`~.scf.CAPTURE_AFTER` times replays CUDA graphs of its SCF iterations, of its
        density response and of its integral build and core-core terms with their derivatives to second order (from
        the parameters when they are trained), for every batch of it. The graphs compute what the launched kernels
        compute (see :mod:`~xnn.sqmnn.models.graphed`). ``"auto"`` takes the fast path where the largest structure
        of a batch is below the size of :data:`AUTO_POLICY` (:data:`AUTO_POLICY_TRAINING` in training mode).

        On a CPU, evaluations (energies and forces, not training or the density's response to the positions) run
        the pair integrals with their derivatives and the two-electron part of the Fock matrices compiled by
        :func:`torch.compile` (:mod:`~.compiled_cpu`), with the same results. A compilation takes about a minute
        (seconds when the compiled kernels are cached on disk), so ``"auto"`` compiles for a batch composition only
        from its evaluation after :data:`~.compiled_cpu.COMPILE_AFTER` and only when its largest structure has at
        least :data:`~.compiled_cpu.MIN_ATOMS` atoms.
        """
        from xnn.common.models.fast import resolve_use_fast
        self.use_fast = resolve_use_fast(use_fast)
        self._fast = self.use_fast in (True, "auto")
        return self

    def _fast_now(self, device: torch.device, largest: int) -> bool:
        """Whether an evaluation whose largest structure has ``largest`` atoms takes the fast path."""
        if self.use_fast != "auto":
            return bool(self.use_fast)
        if device.type != "cuda":
            return True
        policy = AUTO_POLICY_TRAINING if self.training else AUTO_POLICY
        return policy.decide(device, torch.float64, largest * (largest - 1))

    def _graph_cache(self):
        return self._scf_graphs if self._fast else None

    def _plan(self, z: Tensor, batch: Tensor, n_struct: int, uz: Sequence[int], q,
              composition: Optional[tuple] = None):
        """Element indices, pairs and the basis layout of a batch, kept per composition on the fast path (the
        graphs replay on its tensors) and on the CPU (its index maps serve the next calls)."""
        device = z.device
        key = None
        if not z.is_cuda:
            key = ("cpu",) + (composition or _composition(z, batch)) + (n_struct,)
        elif self._graph_cache() is not None:
            key = (composition or _composition(z, batch)) + (n_struct,)
        if key is not None:
            plan = self._plans.get(key)
            if plan is not None and plan.signature == _q_signature(q):
                self._plans[key] = self._plans.pop(key)           # most recent last
                return plan
        lookup = torch.full((el.MAX_Z + 1,), -1, dtype=torch.long, device=device)
        lookup[torch.as_tensor(uz, device=device)] = torch.arange(len(uz), device=device)
        ea, n_orb, k, pa, pb, layout, has, valid = make_plan(
            z, batch, n_struct, lookup, torch.as_tensor(q["n_orb"], device=device),
            scf_module.group_min_pairs(device))
        plan = _Plan(q=q, ea=ea, n_orb=n_orb, k=k, pa=pa, pb=pb, layout=layout, has=has, valid=valid,
                     signature=_q_signature(q))
        if key is not None:
            self._plans[key] = plan
            while len(self._plans) > 8:
                self._plans.pop(next(iter(self._plans)))
        return plan

    def _bucket_plan(self, z: Tensor, batch: Tensor, n_struct: int, uz: Sequence[int], q, pos: Tensor,
                     composition: Optional[tuple] = None):
        """A batch padded to the shapes of a bucket, and the bucket (its graphs replay for every batch of them).

        The atoms (at least two more than the batch has), their pairs and the basis functions of a structure are
        those of a kept bucket that holds the batch, else rounded up (:meth:`_bucket_sizes`). The extra atoms
        are ghosts of the structure last in the batch: the first element of ``uz`` without orbitals or core
        charge, far from the molecules and from each other, paired only with each other; every pair of a
        structure stays in place, and the masks of the plan clear the ghosts' terms. The layout keeps one padded
        group of all pairs (:attr:`~.scf.Layout.fixed`), so that its index tensors (:func:`~.scf.layout_tensors`)
        have the bucket's shapes whatever the batch. The padding of a
        composition is kept (:meth:`_pad`); the ghosts' positions follow the batch's. ``composition``: the atomic
        numbers and structure indices as tuples, where already read."""
        key = (composition or _composition(z, batch)) + (n_struct, tuple(uz), tuple(q["n_orb"]))
        entry = self._padded.pop(key, None)
        if entry is None:
            entry = self._pad(z, batch, n_struct, uz, q)
        self._padded[key] = entry                                  # most recent last
        while len(self._padded) > PADDED_CAPACITY:
            self._padded.pop(next(iter(self._padded)))
        plan, padded, bucket_key = entry
        # the ghosts 1000 A beyond the batch's atoms in each coordinate, 50 A apart (their offsets kept in the
        # padding), placed without a host synchronization
        far = pos.detach().abs().amax() + 1.0e3 if padded.n_real > 0 else pos.new_full((), 1.0e3)
        padded = replace(padded, ghost_pos=padded.ghost_pos + far)
        bucket = self._plans.get(bucket_key)
        if bucket is None:
            bucket = _Bucket(bucket_key)
        self._plans[bucket_key] = self._plans.pop(bucket_key, bucket)          # most recent last
        while len(self._plans) > BUCKET_CAPACITY:
            self._plans.pop(next(iter(self._plans)))
        return plan, padded, bucket

    def _bucket_sizes(self, n_struct: int, k: int, uz: Sequence[int], need: Tuple[int, int, int]):
        """The atoms, pairs and basis functions of the bucket of a batch that needs ``need`` of them: those of
        the smallest kept bucket (of its structures, orbitals per atom and elements) that holds it with at most
        twice each size, else ``need`` rounded up by :func:`_round_up` (so that a few buckets serve batches of
        many sizes)."""
        best = None
        for key in self._plans:
            if key[0] != "bucket" or key[1] != n_struct or key[5] != k or key[6] != tuple(uz):
                continue
            sizes = key[2:5]
            if all(m <= size <= 2 * m for m, size in zip(need, sizes)):
                if best is None or (sizes[1], sizes[2], sizes[0]) < (best[1], best[2], best[0]):
                    best = sizes
        return best if best is not None else tuple(_round_up(m) for m in need)

    def _pad(self, z: Tensor, batch: Tensor, n_struct: int, uz: Sequence[int], q):
        """The padding of a composition for :meth:`_bucket_plan`: its plan, the :class:`_Padded` tensors with the
        ghosts' offsets from the first ghost as ``ghost_pos``, and the key of its bucket."""
        device = z.device
        n = int(z.shape[0])
        lookup = torch.full((el.MAX_Z + 1,), -1, dtype=torch.long, device=device)
        lookup[torch.as_tensor(list(uz), device=device)] = torch.arange(len(uz), device=device)
        n_orb_el = torch.as_tensor(q["n_orb"], device=device)
        k = int(n_orb_el.max())
        counts = torch.zeros(n_struct, dtype=torch.long, device=device).index_add(0, batch, n_orb_el[lookup[z]])
        same = (batch.unsqueeze(0) == batch.unsqueeze(1)).triu(diagonal=1).nonzero()
        n_pairs = int(same.shape[0])
        n_atoms, n_pairs_b, n_basis = self._bucket_sizes(n_struct, k, uz, (n + 2, n_pairs + 1, int(counts.max())))
        n_ghost = n_atoms - n
        z_w = torch.cat([z, torch.full((n_ghost,), int(uz[0]), dtype=z.dtype, device=device)])
        batch_w = torch.cat([batch, torch.full((n_ghost,), n_struct - 1, dtype=batch.dtype, device=device)])
        ghost_pairs = torch.triu_indices(n_ghost, n_ghost, 1, device=device) + n
        reps = -(-(n_pairs_b - n_pairs) // int(ghost_pairs.shape[1]))
        filler = ghost_pairs.repeat(1, reps)[:, :n_pairs_b - n_pairs]
        pa = torch.cat([same[:, 0], filler[0]])
        pb = torch.cat([same[:, 1], filler[1]])
        real = torch.arange(n_atoms, device=device) < n
        ea = lookup[z_w]
        n_orb = n_orb_el[ea] * real
        cum = torch.cumsum(n_orb, 0) - n_orb
        start = cum - (torch.cumsum(counts, 0) - counts)[batch_w]
        orb = torch.arange(k, device=device)
        has = orb.unsqueeze(0) < n_orb.unsqueeze(1)
        ao = torch.where(has, start.unsqueeze(1) + orb.unsqueeze(0), torch.full_like(has, n_basis, dtype=torch.long))
        valid = torch.arange(n_basis, device=device).unsqueeze(0) < counts.unsqueeze(1)
        layout = Layout(n_struct, n_basis, k, batch_w, ao, pa, pb, valid)
        layout.fixed = True
        dtype = self.work_dtype()
        offsets = torch.zeros(n_ghost, 3, dtype=dtype, device=device)
        offsets[:, 0] = 50.0 * torch.arange(n_ghost, dtype=dtype, device=device)
        pair_real = (torch.arange(n_pairs_b, device=device) < n_pairs).to(dtype)
        index, spec = scf_module.pack_index([ea, z_w, n_orb, has, valid] + scf_module.layout_tensors(layout))
        plan = _Plan(q=q, ea=ea, n_orb=n_orb, k=k, pa=pa, pb=pb, layout=layout, has=has, valid=valid)
        padded = _Padded(n_real=n, real=real, pair_real=pair_real, ghost_pos=offsets, z=z_w, batch=batch_w,
                         tensors=scf_module.unpack_index(index, spec), index=index, spec=spec)
        return plan, padded, ("bucket", n_struct, n_atoms, n_pairs_b, n_basis, k, tuple(uz))

    def _pair_tables(self, q: dict, layout: Layout, k: int, like: Tensor,
                     own: Sequence[int] = ()) -> Dict[str, Dict[str, Tensor]]:
        """The tables of :func:`~.twocenter.pair_kernel` for the pair groups of a batch (cached); ``own``: orbital
        counts whose atoms pair with their own images in a periodic cell."""
        general = k == 9
        keys = {(ka, kb, general and max(ka, kb) == 9) for ka, kb, _, _, _ in layout.pair_groups()}
        keys.add((k, k, general))
        keys.update((n, n, general and n == 9) for n in own)
        return {table_key(ka, kb, g): pair_tables(q, ka, kb, g, like.device, like.dtype) for ka, kb, g in keys}

    def _build_graph(self, holder, kind: str, fn, q: dict, inputs) -> Optional[GraphedFunction]:
        """The CUDA graphs of the integral build ``fn(*inputs)`` of a composition (``holder`` a :class:`_Plan`) or a
        bucket (a :class:`_Bucket`, whose inputs end with the plan's index tensors) evaluated before: ``"eval"``
        with frozen parameters (the derived quantities ``q`` baked in), ``"train"`` and ``"response"`` with the
        derived quantities as inputs, whose derivatives are replayed to second order; captured after
        :data:`~.scf.CAPTURE_AFTER` launched evaluations."""
        # one graph per kind and per set of inputs that carry gradients
        kind = (kind, tuple(x.requires_grad for x in inputs))
        graph = holder.graphs.get(kind)
        if kind[0] == "eval" and graph and holder.q_ref is not q:
            del holder.graphs[kind]                 # baked derived quantities of other parameters
            graph = None
        if graph is not None:
            return graph or None
        if not inputs[0].is_cuda or self._graph_cache() is None or holder.uses <= CAPTURE_AFTER:
            return None
        if not self._scf_graphs.room():
            return None                             # the graphs held take the memory allowed (tried again later)

        def work():
            with torch.enable_grad():
                xs = [x.detach().clone().requires_grad_(x.requires_grad) for x in inputs]
                outs = [o for o in fn(*xs) if o.requires_grad]
                need = [x for x in xs if x.requires_grad]
                if outs and need:
                    torch.autograd.grad(outs, need, [torch.ones_like(o) for o in outs], allow_unused=True)
        if synchronizes(work):
            holder.graphs[kind] = False
            return None
        graph = self._scf_graphs.charged(lambda: GraphedFunction(fn, inputs))
        holder.graphs[kind] = graph
        if kind[0] == "eval":
            holder.q_ref = q
        return graph

    def _capture_second(self, graph: Optional[GraphedFunction]) -> None:
        """The graphs of a build's differentiable derivatives where they were asked for and memory allows."""
        if graph is None or not graph.wants_second:
            return
        if self._scf_graphs.room():
            self._scf_graphs.charged(graph.capture_second, graph)
        else:
            graph.wants_second = False              # asked again by its next launched derivative

    def _use_response(self) -> bool:
        if self.response == "never":
            return False
        needs = torch.is_grad_enabled() and any(p.requires_grad for p in self.parameters())
        if self.response == "always":
            return torch.is_grad_enabled()
        return self.training and needs

    @classmethod
    def from_config(cls, cfg) -> "NDDO":
        """Build from a :class:`~xnn.common.config.schema.ModelConfig`.

        Options in ``cfg.extra``: ``parameters`` (set name or file),
        ``trainable`` (list of groups), ``unrestricted``, ``response``,
        ``max_iter``, ``tol_density``, ``tol_energy``, ``corrections``,
        ``reuse_density``, ``density_cache``, ``scf_starts``, ``restart_gap``, ``search_starts``,
        ``scf_rotations``, ``scf_stability``, ``use_fast``,
        ``position_response``, ``yne_switch``, ``hbond_switch``, ``hbond_torsion``, ``correction_constants``,
        ``bond_order_terms``,
        ``bond_order_cutoff``, ``resonance_overlap``, ``lattice_sum``, ``lattice_cutoff``.
        """

        from xnn.common.config.options import model_options

        extra = model_options(cfg)
        keys = ("parameters", "trainable", "unrestricted", "response", "max_iter",
                "tol_density", "tol_energy", "corrections", "reuse_density", "density_cache", "scf_starts",
                "restart_gap", "search_starts", "scf_rotations", "scf_stability", "use_fast", "position_response",
                "yne_switch", "hbond_switch", "hbond_torsion", "correction_constants", "bond_order_terms",
                "bond_order_cutoff", "resonance_overlap", "lattice_sum", "lattice_cutoff")
        options = {k: extra[k] for k in keys if k in extra}
        # read with their defaults, so that a saved model records how its SCF starts and how far it converges
        options["tol_density"] = extra.get("tol_density", "auto")
        options["tol_energy"] = extra.get("tol_energy", SCF_TOL_ENERGY)
        options["scf_starts"] = extra.get("scf_starts", "auto")
        options["scf_rotations"] = extra.get("scf_rotations", "auto")
        return cls(**options)

    def _scf_tolerances(self) -> Tuple[float, float]:
        """The SCF's convergence thresholds, density and energy (eV): a Hessian (``position_response`` with
        gradients on) converges at least to :data:`TIGHT_TOL_DENSITY` and :data:`TIGHT_TOL_ENERGY`."""
        if self.position_response and torch.is_grad_enabled():
            return min(self.tol_density, TIGHT_TOL_DENSITY), min(self.tol_energy, TIGHT_TOL_ENERGY)
        return self.tol_density, self.tol_energy

    def _closed_tolerance(self) -> float:
        """The density threshold of the closed shells where looser than :meth:`_scf_tolerances`' (0: none; none
        for a Hessian, see there)."""
        if self.position_response and torch.is_grad_enabled():
            return 0.0
        return self.closed_tol_density

    # the calculation

    def forward(self, data: AtomicGraph) -> Dict[str, Tensor]:
        """Heats of formation, energies, charges and dipoles of a batch of molecules."""
        previous = compiled_cpu.active()
        try:
            with self.evaluation_scope(data):
                return self._evaluate(data)
        finally:
            compiled_cpu.activate(previous)

    def evaluation_scope(self, data: AtomicGraph):
        """The context of an evaluation, its forces included: a batch of at least :data:`~.heap.MIN_ATOMS` atoms
        on a CPU keeps its freed memory in the heap (see :mod:`~.heap`)."""
        return heap.keep_freed_memory(data.pos.device.type == "cpu" and data.pos.shape[0] >= heap.MIN_ATOMS)

    def _compiled_now(self, holder, device: torch.device, largest: int) -> bool:
        """Whether an evaluation takes the compiled CPU path (:mod:`~.compiled_cpu`): on a CPU, in evaluation mode
        and without the density's response to the positions; with ``use_fast="auto"`` on more than one thread
        (on one the compiled kernels are slower) for structures of at least :data:`~.compiled_cpu.MIN_ATOMS` atoms
        in a batch composition evaluated more than :data:`~.compiled_cpu.COMPILE_AFTER` times."""
        if device.type != "cpu" or self.training or self.position_response or self.use_fast is False:
            return False
        if self.use_fast == "auto":
            if largest < compiled_cpu.MIN_ATOMS or torch.get_num_threads() < 2:
                return False
            holder.uses += 1
            if holder.uses <= compiled_cpu.COMPILE_AFTER:
                return False
        return compiled_cpu.available()

    def _evaluate(self, data: AtomicGraph) -> Dict[str, Tensor]:
        dtype = self.work_dtype()
        if dtype != self._state_dtype:
            self._forget(dtype)
        pos = data.pos.to(dtype)
        z = data.atomic_numbers.long()
        batch = data.batch
        n_struct = data.num_graphs
        device = pos.device
        # the atomic numbers and structure indices on the host, in one read
        composition = _composition(z, batch)
        largest = max(Counter(composition[1]).values(), default=0)
        # a batch with periodic cells sums the images of its pairs on the reference path (see periodic)
        lattice = periodic.lattice_of(data, dtype, self.lattice_cutoff, self.lattice_sum == "ewald",
                                      self.cell_forms.get(self.method, "molecular"))
        self._fast = lattice is None and self._fast_now(device, largest)
        missing = sorted(set(composition[0]) - set(self.supported))
        if missing:
            raise ValueError(f"{type(self).__name__} has no parameters for Z = {missing}")
        if lattice is not None and self.use_corrections and not self.periodic_corrections:
            raise NotImplementedError(f"the corrections of {type(self).__name__} do not cover periodic cells: "
                                      "build the model with corrections=False")

        uz = sorted(set(composition[0]))
        # on the fast path of a GPU the batch is padded to a bucket, whose graphs replay for any of its batches
        bucketed = self._graph_cache() is not None and bool(_per_device(BUCKETS, device))
        padded = None
        if bucketed:
            if not set(uz) <= set(self._bucket_elements):
                self._bucket_elements = tuple(sorted(set(self._bucket_elements) | set(uz)))
            uz = list(self._bucket_elements)
            q = self._element_quantities(uz)
            plan, padded, holder = self._bucket_plan(z, batch, n_struct, uz, q, pos, composition)
            pos_w, z_w, batch_w = torch.cat([pos, padded.ghost_pos]), padded.z, padded.batch
            ptens = [padded.index]
        else:
            q = self._element_quantities(uz)
            plan = holder = self._plan(z, batch, n_struct, uz, q, composition)
            pos_w, z_w, batch_w, ptens = pos, z, batch, []
        ea, n_orb, k, pa, pb, layout, has, valid = (plan.ea, plan.n_orb, plan.k, plan.pa, plan.pb, plan.layout,
                                                     plan.has, plan.valid)
        compiled_cpu.activate(lattice is None and self._compiled_now(holder, device, largest))
        tore = take0(q["tore"], ea)
        if padded is not None:
            tore = tore * padded.real

        occ_d = device_constant(("occ_d",), lambda: el.OCC_D, device)
        shells = device_constant(("shells", k), lambda: [0, 1, 1, 1, 2, 2, 2, 2, 2][:k], device)

        # the factors of the resonance-overlap term of every pair (an input of the integral build and its graphs)
        kappa = (self.resonance_factors(take0(z_w, pa), take0(z_w, pb)) if self.resonance_overlap and k >= 4
                 else None)
        kap_in = [kappa] if kappa is not None else []
        n_kap = len(kap_in)
        kappa_own = self.resonance_factors(z_w, z_w) if kappa is not None and lattice is not None else None

        def build(positions: Tensor, q: dict, index=None, kap=None):
            # the plan's tensors, or those of the given buffer (the input of a bucket's graphs); the integrals,
            # and the layout, atomic numbers and element indices they used
            if index is None:
                lay, ea_, z_, n_orb_, has_, valid_ = layout, ea, z_w, n_orb, has, valid
            else:
                tensors = scf_module.unpack_index(index, padded.spec)
                ea_, z_, n_orb_, has_, valid_ = tensors[:5]
                lay = scf_module.layout_from_tensors(n_struct, layout.n_basis, k, list(tensors[5:]))
            qt = {key: v for key, v in q.items() if isinstance(v, Tensor)}
            out = build_integrals(qt, self._pair_tables(q, lay, k, positions), constants(device, dtype), lay,
                                  positions, ea_, z_, n_orb_, k, lay.pair_a, lay.pair_b, has_, valid_, self.feather,
                                  self.balance_integrals, occ_d, shells, kap)
            return out, lay, z_, ea_

        def integrals(positions: Tensor, q: dict, index=None, given=None, core: bool = True, kap=None):
            # the two-center integrals, core Hamiltonian, one-center integrals and, with ``core``, the pairs'
            # core-core energies (from the trained core parameters ``given``; ghost pairs are cleared later)
            (ints, H, W1, _, _), lay, z_, ea_ = build(positions, q, index, kap)
            outs = (ints["W"], ints["r"], ints["gab"], H, W1)
            if not core:
                return outs
            pa_, pb_ = lay.pair_a, lay.pair_b
            tore_ = take0(q["tore"], ea_)
            return outs + (self.core_core(take0(z_, pa_), take0(z_, pb_), ints["r"], ints["gab"], take0(tore_, pa_),
                                          take0(tore_, pb_), self.core_parameters(given)),)

        def cell_integrals(positions: Tensor, core: bool = True, fixed: bool = False):
            # the same of a batch with periodic cells, the terms of every pair summed over its images (``fixed``:
            # at the cells held fixed, as the positions of the response build are)
            qt = {key: v for key, v in q.items() if isinstance(v, Tensor)}
            cells = lattice._replace(cell=lattice.cell.detach()) if fixed else lattice
            given = self.core_parameters()
            return periodic.assemble(
                qt, self._pair_tables(q, layout, k, positions, sorted(set(n_orb.tolist()))), constants(device, dtype),
                layout, positions, cells, ea, z_w, n_orb, k, has, valid, self.feather, self.balance_integrals, occ_d,
                shells, kappa, kappa_own,
                (lambda za, zb, r, gab, ta, tb: self.core_core(za, zb, r, gab, ta, tb, given)) if core else None)

        q_values = [v for _, v in _tensor_leaves(q)]
        paths = [path for path, _ in _tensor_leaves(q)]
        shapes = [v.shape for v in q_values]
        # a bucket's graphs take the derived quantities in one tensor (one copy per replay, one gradient)
        packed = padded is not None and all(v.dtype == dtype for v in q_values)
        q_in = [torch.cat([v.reshape(-1) for v in q_values])] if packed else q_values
        n_q = len(q_in)
        # the trained parameters of the core-core terms enter the graphs as inputs (their gradients)
        core_names = [name for name in _CORE_PARAMETERS if name in self.params]
        core_in = [self.params[name].to(dtype) for name in core_names]
        n_core = len(core_in)

        def unpacked(values):
            if not packed:
                return _with_leaves(q, paths, values)
            return _with_leaves(q, paths, [x.view(shape) for x, shape in
                                           zip(values[0].split([v.numel() for v in q_values]), shapes)])

        def eval_fn(positions, *rest):
            kap, index = rest[:n_kap], rest[n_kap:]
            return integrals(positions, q, index[0] if padded is not None else None, kap=kap[0] if n_kap else None)

        def train_fn(positions, *rest):
            values, given = rest[:n_q], rest[n_q:n_q + n_core]
            kap, index = rest[n_q + n_core:n_q + n_core + n_kap], rest[n_q + n_core + n_kap:]
            return integrals(positions, unpacked(values), index[0] if padded is not None else None,
                             dict(zip(core_names, given)), kap=kap[0] if n_kap else None)

        def response_fn(positions, *rest):
            values, kap, index = rest[:n_q], rest[n_q:n_q + n_kap], rest[n_q + n_kap:]
            return integrals(positions, unpacked(values), index[0] if padded is not None else None, core=False,
                             kap=kap[0] if n_kap else None)

        trained = any(v.requires_grad for v in q_values + core_in + kap_in)
        # the density as a function of the positions: the integrals of the energy enter the SCF density (their
        # derivatives to any order, so built eagerly)
        exact = self.position_response and torch.is_grad_enabled()
        if pos.is_cuda and self._graph_cache() is not None:
            holder.uses += 1
        if exact or lattice is not None:
            graph = None
        else:
            graph = (self._build_graph(holder, "train", train_fn, q, [pos_w, *q_in, *core_in, *kap_in, *ptens])
                     if trained else self._build_graph(holder, "eval", eval_fn, q, [pos_w, *kap_in, *ptens]))
        # the core-core energy of every atom with its own images (periodic cells)
        e_core_own = None
        if lattice is not None:
            made = cell_integrals(pos_w)
            W2, H, W1, e_core_pair, e_core_own = made.W2, made.H, made.W1, made.core_pair, made.core_atom
        elif graph is not None and trained:
            W2, r_pair, gab, H, W1, e_core_pair = replay(graph, [pos_w, *q_in, *core_in, *kap_in, *ptens])
        elif graph is not None:
            W2, r_pair, gab, H, W1, e_core_pair = replay(graph, [pos_w, *kap_in, *ptens])
        else:
            W2, r_pair, gab, H, W1, e_core_pair = integrals(pos_w, q, kap=kappa)
        self._capture_second(graph)
        if padded is not None:
            e_core_pair = e_core_pair * padded.pair_real

        # electrons and spin
        charge = (data.total_charge.to(dtype) if data.total_charge is not None
                  else torch.zeros(n_struct, dtype=dtype, device=device))
        if lattice is not None and bool((charge.abs() > 1e-8)[lattice.pbc.any(-1)].any()):
            raise ValueError("a periodic cell must be neutral: its image sums have no neutralizing background")
        n_e, n_alpha, n_beta, uhf = electron_counts(tore, batch_w, n_struct, charge, data.spin_multiplicity,
                                                    self.unrestricted)
        # initial guess: reference occupations spread over each shell
        occ_ref = device_constant(("occ_ref", tuple(uz)),
                                  lambda: [[el.OCC_S[v], el.OCC_P[v] / 3.0, el.OCC_D[v] / 5.0] for v in uz],
                                  device, dtype)
        guess = initial_guess(occ_ref, ea, shells, has, batch_w, n_struct, n_e, layout, pa.shape[0], k)
        bo_scf, bo_at = self._bond_order_pairs(z_w, pa, pb, layout, n_struct, pos_w, padded,
                                               composition + (n_struct, holder.key if padded is not None else None),
                                               lattice)

        spins = torch.stack([n_alpha, n_beta]).tolist()
        key = composition + (tuple(spins[0]), tuple(spins[1]), uhf, holder.key if padded is not None else None)
        if lattice is not None:
            key = key + ("cells",)                                 # apart from the molecules of this composition
        # the SCF and response graphs of a bucket replay for every batch of it
        graph_key = holder.key if padded is not None else key
        kept = self._warm.get(key) if self.reuse_density else None
        warm = (kept is not None
                and float((pos.detach() - kept[1]).norm(dim=-1).max()) <= self.warm_start_distance)
        if warm:
            last = kept[0].densities
            guess = last.sum(0) if uhf else last[0]
            result = run_scf(layout, H, W1, W2, n_alpha, n_beta, uhf, guess, self.max_iter,
                             *self._scf_tolerances(), smear_steps=0,
                             spin_guess=last if uhf else None,
                             graph_cache=self._graph_cache(), graph_key=graph_key, orbitals=kept[0].orbitals,
                             occupations=kept[0].occupations, bond_order=bo_scf, kernels=self._kernels(),
                             quasi_newton=self._quasi_newton(device), closed_tol_density=self._closed_tolerance())
        else:
            open_shell = (n_alpha != n_beta) | self.unrestricted
            if (uhf and not self.unrestricted and not bool(open_shell.all())
                    and bool(_per_device(SPLIT_SPINS, device))):
                # closed shells restricted, open shells unrestricted; the closed shells' solutions in the
                # unrestricted form (the equal-spin solution an unrestricted run of them reaches)
                result = None
                for part, spin in ((~open_shell, False), (open_shell, True)):
                    idx = part.nonzero().squeeze(-1)
                    sub, H_s, W1_s, W2_s, bo_s = restrict(layout, idx, H, W1, W2, bo_scf)
                    r = unrestricted_form(self._cold_scf(sub, H_s, W1_s, W2_s, n_alpha[idx], n_beta[idx], spin,
                                                         open_shell[idx], guess[idx], bo_s, None, ()))
                    result = put_structures(empty_result(n_struct, r) if result is None else result, r, idx)
            else:
                result = self._cold_scf(layout, H, W1, W2, n_alpha, n_beta, uhf, open_shell, guess, bo_scf,
                                        self._graph_cache(), graph_key, key)
        self.last_scf = result
        if self.reuse_density:
            self._warm.pop(key, None)
            self._warm[key] = (result, pos.detach().clone())         # most recent last
            while len(self._warm) > self.density_cache:
                self._warm.pop(next(iter(self._warm)))
        # the bond-order term at the positions (its energy, and the density's response where exact)
        bo = bo_at(pos_w)
        if exact:
            P = SCFDensity.apply(H, W1, W2, result, layout, uhf, 1e-10, None, (), *_bond_order_args(bo))
        elif self._use_response():
            pos_fixed = pos_w.detach()
            response = (self._build_graph(holder, "response", response_fn, q, [pos_fixed, *q_in, *kap_in, *ptens])
                        if trained else None)
            if response is not None:
                W_t, _, _, H_t, W1_t = replay(response, [pos_fixed, *q_in, *kap_in, *ptens])
            elif lattice is not None:
                made = cell_integrals(pos_fixed, core=False, fixed=True)
                W_t, H_t, W1_t = made.W2, made.H, made.W1
            else:
                W_t, _, _, H_t, W1_t = integrals(pos_fixed, q, core=False, kap=kappa)
            P = SCFDensity.apply(H_t, W1_t, W_t, result, layout, uhf, 1e-10, self._graph_cache(), graph_key,
                                 *_bond_order_args(bo_at(pos_fixed)))
        else:
            P = result.densities
        n_pad = int(z_w.shape[0]) - int(z.shape[0])
        # per-atom values from tables of the elements (on the device once), none for the ghosts
        atom_heat = take0(device_constant(("atom_heat",), lambda: el.ATOM_HEAT, device, dtype), z_w)
        mass = take0(device_constant(("atomic_mass",), lambda: el.ATOMIC_MASS, device, dtype), z_w)
        if padded is not None:
            atom_heat, mass = atom_heat * padded.real, mass * padded.real
        corr = (self.corrections(data, pos) if self.use_corrections
                else pos.new_zeros(pos.shape[0]))
        eisol = take0(q["eisol"], ea)
        if padded is not None:
            corr = torch.cat([corr, corr.new_zeros(n_pad)])
            eisol = eisol * padded.real
        # energies, charges and dipole moments (e Angstrom) from the densities: graphed with their derivatives
        # where the integral build is (per composition or bucket, and spin form)
        sp_mask = device_constant(("sp_mask",), lambda: _hybrid_mask("sp"), device, dtype)
        pd_mask = device_constant(("pd_mask",), lambda: _hybrid_mask("pd"), device, dtype)
        dfac = device_constant(("dipole_factors",), dipole_factors, device, dtype)

        bo_in = bo.tensors() if bo is not None else []
        n_bo = len(bo_in)

        def outputs_fn(H_, W1_, W2_, P_, e_core_, eisol_, heat_, corr_, tore_, d_sp, d_pd, mass_, charge_, pos_,
                       homo_v, homo_s, *rest):
            t, index = rest[:n_bo], rest[n_bo:]
            bo_ = bond_order_from_tensors(list(t), n_struct, layout.n_basis, k, bo.masked) if n_bo else None
            if index:
                tensors = scf_module.unpack_index(index[0], padded.spec)
                lay, n_orb_ = scf_module.layout_from_tensors(n_struct, layout.n_basis, k, list(tensors[5:])), tensors[2]
                pa_, pb_, batch_ = lay.pair_a, lay.pair_b, lay.atom_struct
            else:
                lay, n_orb_, pa_, pb_, batch_ = layout, n_orb, pa, pb, batch_w
            res = energy_outputs(lay, H_, W1_, W2_, P_, uhf, e_core_, pa_, pb_, batch_, n_struct, eisol_, heat_,
                                 corr_, bo_, homo_v, homo_s, self._kernels(), e_core_own)
            charges, dipole = charges_and_dipole(lay, P_, uhf, tore_, k, dfac, sp_mask, pd_mask, d_sp, d_pd, n_orb_,
                                                 mass_, batch_, n_struct, charge_, pos_)
            return tuple(res[key] for key in _ENERGY_KEYS) + (charges, dipole, res["homo_energy"])

        # the highest occupied orbital of each structure (its energy, differentiable through the density)
        homo_vec, homo_spin = homo_orbitals(result)
        inputs = [H, W1, W2, P, e_core_pair, eisol, atom_heat, corr, tore, take0(q["dd"], ea),
                  take0(q["ddp"][:, 5], ea), mass, charge, pos_w, homo_vec, homo_spin, *bo_in, *ptens]
        post = (self._build_graph(holder, "outputs_uhf" if uhf else "outputs", outputs_fn, q, inputs)
                if graph is not None else None)
        values = replay(post, inputs) if post is not None else outputs_fn(*inputs)
        self._capture_second(post)
        out = dict(zip(_ENERGY_KEYS + ("charges", "dipole", "homo_energy"), values))
        # Koopmans' ionization potential
        out["ionization_potential"] = -out["homo_energy"]
        if padded is not None:
            n_real = padded.n_real
            out["node_energy"], out["charges"] = out["node_energy"][:n_real], out["charges"][:n_real]
        out["scf_converged"] = result.converged
        return out
