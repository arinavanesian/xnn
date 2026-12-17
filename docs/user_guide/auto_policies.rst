.. _auto-policies:

*************
Auto Policies
*************

Every model with a fast path (see :ref:`howto-fast-paths`) chooses its
implementation at each evaluation. ``use_fast=True`` takes the fast path
wherever it can run, and ``use_fast=False`` always runs the reference. With
``use_fast="auto"``, the default, a model takes the fast path only where we
measured it to be faster. An auto policy holds those measurements.

Why the choice depends on the system
====================================
A fused kernel does more work per launch than the reference, but each call has
a fixed cost. On a small system that cost dominates and the reference wins. On
a large system the kernel wins. Compiled blocks behave the other way round:
they save kernel launches, so they win on small systems and can lose on large
ones.

The crossover also depends on the precision. In float64 the reference is
slower, so the kernels usually win earlier. GPUs with little float64
throughput, such as the T4 and the L40S, are the exception. There the fast path
can lose at every size.

How a policy decides
====================
A policy looks at four things:

- **GPU model.** The policy matches the name of the CUDA device, such as
  ``NVIDIA A100-SXM4-80GB``, against the GPUs we measured. A GPU we did not
  measure takes the policy's default.
- **Precision.** float32 and float64 have separate thresholds.
- **Mode.** A model in evaluation mode (``model.eval()``) uses its evaluation
  policy. A model in training mode (``model.train()``) uses its training
  policy, measured on a step with a force loss.
- **System size.** Most policies count the edges of the neighbor graph of the
  whole batch. A policy can set a lower bound, an upper bound or both. The
  exceptions are noted below.

On a CPU, most models always run the reference. The models that also have a
CPU fast path say so below.

You can query a policy for your own GPU:

.. code-block:: python

   import torch
   from xnn.gnn.fast import AUTO_POLICY                # MACE in evaluation mode

   cuda = torch.device("cuda")
   AUTO_POLICY.threshold(cuda, torch.float32)         # smallest edge count that takes the fast path
   AUTO_POLICY.upper_bound(cuda, torch.float32)       # largest edge count, or None
   AUTO_POLICY.decide(cuda, torch.float32, 40_000)    # whether 40,000 edges take the fast path

The thresholds may change in any release as we rerun our benchmarks. Report
the xnn version with results obtained with ``"auto"``. To fix the
implementation, pass ``use_fast=True`` or ``use_fast=False``.

The sections below give the thresholds per model. The A100 comes first. Each
entry names its policies, which hold the values for every measured GPU.

.. rst-class:: xnn-collapse

Graph neural networks
=====================
- **MACE** (:data:`xnn.gnn.fast.AUTO_POLICY`,
  :data:`xnn.gnn.fast.AUTO_POLICY_TRAINING`). The kernels need
  cuEquivariance. On an A100, evaluation takes them from 15k edges in float32
  and 10k in float64, and training from 10k. For evaluations in float32, the
  other GPUs range from 6k edges on a T4 to 60k on an H100 or H200. An L40S takes them at every
  size in float64. A GPU without a measurement takes them from 50k edges (25k
  in float64).
- **NequIP** (:data:`xnn.gnn.fast.NEQUIP_AUTO_POLICY`,
  :data:`xnn.gnn.fast.NEQUIP_AUTO_POLICY_TRAINING`). The kernels need
  cuEquivariance. An A100, A30, V100 or T4 takes them at every size, in both
  precisions and modes. Other GPUs take them from 50k edges (25k in float64).
- **Allegro** (:data:`xnn.gnn.fast.allegro.AUTO_POLICY`,
  :data:`xnn.gnn.fast.allegro.AUTO_POLICY_TRAINING`). On an A100, evaluation
  takes the kernels from 20k edges in float32 and training from 10k. In float64
  both start at 4k. The A30, T4, V100 and L40S start between 4k and 15k edges
  in float32. A T4 takes them at every size in float64.
- **SchNet** (:data:`xnn.gnn.fast.schnet.AUTO_POLICY`,
  :data:`xnn.gnn.fast.schnet.AUTO_POLICY_TRAINING`). On an A100, evaluation
  takes the kernels from 30k edges in float32 and 25k in float64. Training
  takes them from 30k and 15k. Smaller GPUs start earlier: an A30 or a T4 from
  6k edges in float32. A T4 takes them at every size in float64.
- **PaiNN** (:data:`xnn.gnn.fast.painn.AUTO_POLICY`,
  :data:`xnn.gnn.fast.painn.AUTO_POLICY_TRAINING`). Every size, on every GPU.
- **NewtonNet** (:data:`xnn.gnn.fast.newtonnet.AUTO_POLICY`,
  :data:`xnn.gnn.fast.newtonnet.AUTO_POLICY_TRAINING`). An A100 takes the
  kernels from 30k edges (15k for training in float64). An A30 starts at 5k
  edges, a V100 at 25k and an L40S at 18k in float32. A T4 starts at 4k in
  float32 and takes them at every size in float64.
- **Cormorant** (:data:`xnn.gnn.fast.cormorant.AUTO_POLICY`,
  :data:`xnn.gnn.fast.cormorant.AUTO_POLICY_TRAINING`). Every size, on every
  GPU.
- **TensorNet and QET** (:data:`xnn.gnn.fast.tensornet.AUTO_POLICY`,
  :data:`xnn.gnn.fast.tensornet.AUTO_POLICY_TRAINING`). Every size, on every
  GPU.
- **MEGNet** (:data:`xnn.gnn.fast.megnet.AUTO_POLICY`,
  :data:`xnn.gnn.fast.megnet.AUTO_POLICY_TRAINING`). Every size, on a GPU and
  on a CPU.
- **CGCNN** (:data:`xnn.gnn.fast.cgcnn.AUTO_POLICY`,
  :data:`xnn.gnn.fast.cgcnn.AUTO_POLICY_TRAINING`). Evaluation takes the fast
  path at every size. Training takes it from 16,384 edges on most GPUs, from
  65,536 on an H200 and from 32,768 on an L40S. In float64 an L40S or a T4
  trains on it from 2,048 edges.
- **AIMNet2** (:data:`xnn.gnn.fast.aimnet2.AUTO_POLICY`,
  :data:`xnn.gnn.fast.aimnet2.AUTO_POLICY_TRAINING`). Every size, except for
  training on an A30 (from 5k edges) and on an L40S (from 30k).
- **GemNet** (:data:`xnn.gnn.fast.gemnet.AUTO_POLICY`,
  :data:`xnn.gnn.fast.gemnet.AUTO_POLICY_TRAINING`). On an A100, evaluation
  takes the kernels from 10k edges in both precisions. Training takes them from
  5k edges in float32 and never in float64. An L40S takes them at every size in
  float64. The quadruplet variants
  (:data:`xnn.gnn.fast.gemnet.QUADRUPLET_AUTO_POLICY`,
  :data:`xnn.gnn.fast.gemnet.QUADRUPLET_AUTO_POLICY_TRAINING`) take them from
  5k edges in float32 and never in float64.
- **DimeNet** (:data:`xnn.gnn.fast.dimenet.AUTO_POLICY`,
  :data:`xnn.gnn.fast.dimenet.AUTO_POLICY_TRAINING`). From 3k edges in
  float32 and 1k in float64, on every GPU and in both modes.
- **DimeNet++** (:data:`xnn.gnn.fast.dimenet.PP_AUTO_POLICY`,
  :data:`xnn.gnn.fast.dimenet.PP_AUTO_POLICY_TRAINING`). An A100 takes the
  kernels from 10k edges in float32 and never in float64. An A30, T4, V100 or
  L40S takes them from 4k edges in both precisions.
- **CACE** (:data:`xnn.gnn.fast.cace.AUTO_POLICY`,
  :data:`xnn.gnn.fast.cace.AUTO_POLICY_TRAINING`). On an A100, evaluation
  takes the kernels from 15k edges in float32 and 8k in float64. Training takes
  them from 12k and 5k. Smaller GPUs start between 2k and 12k edges.

.. rst-class:: xnn-collapse

Transformers
============
- **ET** (:data:`xnn.trfnn.fast.et.AUTO_POLICY`,
  :data:`xnn.trfnn.fast.et.AUTO_POLICY_TRAINING`). Evaluation takes the
  kernels at every size. Training takes them from 12k edges in float32 and 10k
  in float64.
- **Equiformer** (:data:`xnn.trfnn.fast.equiformer.AUTO_POLICY`,
  :data:`xnn.trfnn.fast.equiformer.AUTO_POLICY_TRAINING`). The compiled blocks
  win on small systems only. Evaluation takes them below 12k edges. Training
  takes them below 10k edges in float32 and 4k in float64.
- **EquiformerV2** (:data:`xnn.trfnn.fast.equiformer_v2.AUTO_POLICY`,
  :data:`xnn.trfnn.fast.equiformer_v2.AUTO_POLICY_TRAINING`). The compiled
  blocks are taken below 1000 edges, in both modes.

.. rst-class:: xnn-collapse

Dense neural networks
=====================
- **ANI** (:data:`xnn.dnn.fast.aev.AUTO_POLICY`,
  :data:`xnn.dnn.fast.aev.AUTO_POLICY_TRAINING`). Every size in float32. In
  float64 an A100 takes the kernels at every size. An A30 takes them below 25k
  edges and a V100 below 60k. A T4 or an L40S keeps the reference in float64.
- **QRNN** (:data:`xnn.dnn.fast.qrnn.AUTO_POLICY`,
  :data:`xnn.dnn.fast.qrnn.AUTO_POLICY_TRAINING`). The fast path wins on small
  and medium systems, so it is taken below an edge count. On an A100 that is
  500k edges for evaluations in float32 and 300k otherwise. An A30 or a T4 takes
  it below 100k edges in float32. In float64 an L40S takes it only below 20k
  edges, and a T4 not at all for evaluations.
- **PhysNet** (:data:`xnn.dnn.fast.physnet.AUTO_POLICY`,
  :data:`xnn.dnn.fast.physnet.AUTO_POLICY_TRAINING`). The kernels win on large
  systems. An A100 takes them from 300k edges in float32 and 200k in float64.
  An A30 or a T4 takes them from 50k edges, and a T4 at every size in float64.
  A GPU without a measurement takes them from 150k edges.
- **HDNNP** (:data:`xnn.dnn.fast.acsf.AUTO_POLICY`,
  :data:`xnn.dnn.fast.acsf.AUTO_POLICY_TRAINING`). Every size on an A100, A30,
  V100, T4 or L40S, in both modes. In float64 a T4 or an L40S keeps the
  reference. A GPU without a measurement keeps it in both precisions. On a
  CPU, see :ref:`howto-fast-paths-cpu`.

.. rst-class:: xnn-collapse

Convolutional neural networks
=============================
- **SE(3) steerable CNN and 3D CNN** (:data:`xnn.cnn.fast.AUTO_POLICY`,
  :data:`xnn.cnn.fast.AUTO_POLICY_TRAINING`). From 1000 edges, on every GPU and
  in both modes.
- **Spherical CNN** (:data:`xnn.cnn.fast.spherical.AUTO_POLICY`,
  :data:`xnn.cnn.fast.spherical.AUTO_POLICY_TRAINING`). Every size, on every
  GPU.

.. rst-class:: xnn-collapse

Hybrid models
=============
- **SpookyNet** (:data:`xnn.hybnn.fast.spookynet.AUTO_POLICY`,
  :data:`xnn.hybnn.fast.spookynet.AUTO_POLICY_TRAINING`,
  :data:`xnn.hybnn.fast.spookynet.AUTO_POLICY_CAPTURED`). Evaluation takes the
  compiled block below 30k edges. A T4 takes it at every size in float32. A T4
  or an L40S never takes it in float64. Captured training steps (see
  :ref:`howto-fast-paths`) run the fused MLPs at every size, except in float64
  on a T4 or an L40S. Ordinary training steps take them from 16k to 150k edges,
  depending on the GPU and precision. GPUs without a measurement, an A100 in
  float32 among them, train ordinary steps on the reference.
- **BAMBOO** (:data:`xnn.hybnn.fast.bamboo.AUTO_POLICY`,
  :data:`xnn.hybnn.fast.bamboo.AUTO_POLICY_TRAINING`). The kernels win on large
  systems. An A100 takes them from 60k edges. Other GPUs start between 5k and
  60k edges.
- **ByteFF and ByteFF-Pol.** These have no size threshold. With a cutoff,
  ByteFF runs its kernels at every size on a GPU. Without a cutoff, both models
  compile their energy block, which takes tens of seconds per batch shape.
  ``"auto"`` compiles a batch shape after 1000 evaluations of it (the
  ``compile_after`` attribute of the model). ``True`` compiles at once. In
  periodic cells, ByteFF-Pol solves its dipoles and runs its mesh sums on GPU
  kernels in evaluation mode.

.. rst-class:: xnn-collapse

Kernel models
=============
- **GDML and sGDML** (:data:`xnn.krnn.fast.sgdml.AUTO_POLICY`,
  :data:`xnn.krnn.fast.sgdml.AUTO_POLICY_TRAINING`). These policies count the
  structures times the training geometries times their symmetries, not edges.
  Every size, except on a T4 in float64. A T4 takes the kernels from 12k in
  evaluation and 6k in training.

.. rst-class:: xnn-collapse

Force fields
============
- **OPLS, AMBER, CHARMM and DREIDING.** Every size on a GPU, in both modes. A
  training step with a stress loss runs the reference terms.
- **ReaxFF and ReaxFF-nn.** Every size on a GPU. ``"auto"`` behaves like
  ``True``.
- **AMOEBA and HIPPO** (:data:`xnn.ffnn.models.amoeba.FAST_POLICY`,
  :data:`xnn.ffnn.models.amoeba.TRAINING_POLICY`). These policies count atom
  pairs. Every size on a GPU, in both modes. On a CPU, the kernels run as C++
  loops from 50,000 pairs, about 1500 water atoms.
- **GFN-FF.** Every size, on CPUs and GPUs, in both modes.

.. rst-class:: xnn-collapse

Semiempirical methods
=====================
These models have no size threshold. ``"auto"`` behaves like ``True``.

- **PM3, PM6, PM6-ORG and PM7.** On a GPU, the model replays CUDA graphs of a
  batch's sizes from their third evaluation (see :ref:`howto-fast-paths`).
- **GFN0-xTB, GFN1-xTB and GFN2-xTB.** The integral kernels run at every size,
  as C++ loops on a CPU and as GPU kernels on a GPU. On a GPU, small batches are
  evaluated on the host, where they take less time.
- **DFTB1, DFTB2 and DFTB3.** On a GPU, large batches build their matrices on
  the kernels and small batches are evaluated on the host. Calculations with
  k-points run the reference.

.. rst-class:: xnn-collapse

Add-on terms
============
A model with a D3, D4 or LES term chooses the implementation of each part
separately. :func:`~xnn.common.models.fast.set_use_fast` sets all of them.

- **D3 and D4** (:data:`xnn.common.models.dispersion_fast.AUTO_POLICY`,
  :data:`xnn.common.models.dispersion_fast.AUTO_POLICY_LANES`,
  :data:`xnn.common.models.dispersion_fast.AUTO_POLICY_CPU_KERNELS`). Every
  size on a GPU. On a CPU, a term with the three-body term (``s9`` not zero)
  also takes the fast paths at every size. Where xnn cannot build its CPU
  kernels, they run from 5000 edges, about 75 atoms. A standalone term
  evaluates a molecule of up to 2048 atoms, or a batch of molecules of up to
  256 atoms, in one compiled call at every size. With the optional C++
  kernels on, every size takes them.
- **LES** (:data:`xnn.common.models.les.AUTO_POLICY`). This policy counts
  the atoms of each periodic structure. The fast reciprocal sum runs from 3000
  atoms, on every GPU and in both precisions.
