"""Fast paths of the dispersion terms (D3, D4).

Profiled on periodic water boxes (5k-24k atoms, energy + forces + stress), the
reference D4 spends its time in two places: the large-regime EEQ solve above
about 10k atoms (85-90% of a step, nearly all of it recomputing structure
factors in the conjugate-gradient loop) and the three-body ATM term below that
and in molecular dynamics with the EEQ reuse (about 80% of a step); D3 spends
it in its three-body term and in the dense ``(N, N)`` C6 matrix that term reads.
The fast paths replace exactly those:

* :class:`~xnn.common.models.dispersion_fast.eeq.FastEEQSystem`: the EEQ
  operator with factorized reciprocal phases (no trigonometry per product), a
  sparse real-space matrix, a fused molecular kernel and lockstep solves;
* :func:`~xnn.common.models.dispersion_fast.atm.atm_energy`: the ATM energy and
  its first and second derivatives as fused Triton kernels, with the pair C6
  from per-atom factors (no ``(N, N)`` matrix, so D3's three-body term has no
  atom limit);
* :mod:`~xnn.common.models.dispersion_fast.atm_lanes`: on CPUs, the same
  triangles and derivatives (first and second) as lane kernels that
  :mod:`xnn.common.cpu_kernels` translates to C++ loops, with an analytic
  gradient for :mod:`~xnn.common.models.dispersion_fast.d3_direct` and
  :mod:`~xnn.common.models.dispersion_fast.d4_direct`, which form the forces
  and stress of a standalone D3 or D4 term (D4: molecules) without autograd;
* :mod:`~xnn.common.models.dispersion_fast.atm_cpu`: on CPUs where no CPU kernels build, the three-body term
  on compiled tiles (``torch.compile``), differentiable once;
* :mod:`~xnn.common.models.dispersion_fast.cpu`: optional C++ / OpenMP kernels
  for the whole of D3 and for D4's polarizabilities and two- and three-body
  terms, the loops of the Fortran codes (off by default, see
  :mod:`xnn.common.models.cpu_extension`).

They follow the ``use_fast`` convention of :mod:`xnn.common.models.fast`; the
parameters, buffers and outputs of the modules are unchanged, except that the
fast D3 paths do not form the dense ``"c6_matrix"`` output (it is returned
empty, as above 20000 atoms; :meth:`~xnn.common.models.d3.DFTD3.c6_matrix`
computes it on request).
"""
from ..fast import AutoPolicy
from ._triton import available, supported

#: ``use_fast="auto"``: minimum edges of the neighbor graph per GPU model. None:
#: measured on A100, A30 and V100 in float32 and float64, the fast paths win at
#: every size, from 1.2-2x on 24-atom clusters to 3-11x at 1536 atoms and
#: 7-15x above 10k atoms
AUTO_POLICY = AutoPolicy(default_min_edges=0, default_min_edges_float64=0,
                         # on a CPU without the three-body lanes (AUTO_POLICY_LANES), the compiled tiles (D3
                         # and D4): faster than the reference at every size measured, but the first call
                         # compiles them, which only pays from a few thousand edges (about 75 atoms) on
                         cpu_min_edges=5000, cpu_min_edges_float64=5000)

#: ``AUTO_POLICY`` on a CPU where the three-body lanes build (:mod:`xnn.common.cpu_kernels`): the fast
#: paths compile nothing there (the lanes build once per machine), so evaluation through autograd and
#: training steps take them at every size; measured on water clusters of 6 to 144 atoms, the warm
#: fast paths take 0.11-0.85 of the reference's time, and a first call 0.1-1.1 s
AUTO_POLICY_LANES = AutoPolicy(default_min_edges=0, default_min_edges_float64=0,
                               cpu_min_edges=0, cpu_min_edges_float64=0)

#: ``AUTO_POLICY`` for a term whose optional C++ CPU kernels are on and apply (D3 and D4,
#: :mod:`~xnn.common.models.dispersion_fast.cpu`): on a CPU every size takes them
AUTO_POLICY_CPU_KERNELS = AutoPolicy(default_min_edges=0, default_min_edges_float64=0,
                                     cpu_min_edges=0, cpu_min_edges_float64=0)

#: bytes the per-thread copies of the ``(N, N)`` C6 gradient of a CPU lane kernel of the three-body
#: term (:mod:`~xnn.common.models.dispersion_fast.atm_lanes`) may hold while it runs, in float64;
#: a kernel runs on fewer threads when a copy per thread would not fit
LANE_BUFFER_BYTES = 1 << 30


def lane_threads(n_atoms: int, copies: int = 1) -> int:
    """Threads of a CPU lane kernel of ``n_atoms`` atoms with ``copies`` ``(N, N)`` gradients per thread:
    the session's threads, or as many as fit :data:`LANE_BUFFER_BYTES` (0: not one)."""
    import torch

    threads = torch.get_num_threads()
    if copies <= 0:
        return threads
    return min(threads, LANE_BUFFER_BYTES // max(8 * n_atoms * n_atoms * copies, 1))


def lanes_apply(n_atoms: int) -> bool:
    """Whether the CPU lane kernels of the three-body term take ``n_atoms`` atoms: CPU kernels build here
    (every size: where the dense lanes' buffers do not fit every thread, the lanes read the C6 factor rows)."""
    from ...cpu_kernels import available as kernels_build
    return kernels_build()


def dense_lanes_apply(n_atoms: int) -> bool:
    """Whether the standalone direct paths take the lanes on a dense ``(N, N)`` C6 matrix (on fewer threads
    where needed): CPU kernels build here and one thread's copies of the C6 gradient and its tangent fit
    :data:`LANE_BUFFER_BYTES` (8192 atoms). Above, they take the lanes on the C6 factor rows."""
    if lane_threads(n_atoms, 2) < 1:
        return False
    return lanes_apply(n_atoms)


__all__ = ["AUTO_POLICY", "AUTO_POLICY_CPU_KERNELS", "AUTO_POLICY_LANES", "LANE_BUFFER_BYTES", "available",
           "dense_lanes_apply", "lane_threads", "lanes_apply", "supported"]
