.. _howto-fast-paths:

*******************************
Run Models on Fused GPU Kernels
*******************************

Each model has two implementations of its computationally expensive blocks. The
**reference** path reproduces the upstream code. The **fast path** computes the
same numbers on fused GPU kernels. Both compute paths use the same parameters so
that any model or checkpoint, running on either one, yields the same result.

Install
=======
Most fast paths need no extra dependency packages. They use Triton, which ships
with the CUDA builds of PyTorch, or ``torch.compile`` (Python 3.11 or 3.12).

MACE and NequIP need NVIDIA's `cuEquivariance
<https://github.com/NVIDIA/cuEquivariance>`_ and a PyTorch build for CUDA 12.6
or newer:

.. code-block:: bash

   pip install cuequivariance==0.6.1 cuequivariance-torch==0.6.1 cuequivariance-ops-torch-cu12==0.6.1

Install all three packages from the same release. Without them, MACE and NequIP
fall back on their reference path implementation.

Choose the implementation
=========================
.. code-block:: python

   from xnn.common.models import from_pretrained
   from xnn.common.models.fast import set_use_fast

   model = from_pretrained("mace-mp-0-medium", device="cuda")                  # "auto"
   model = from_pretrained("mace-mp-0-medium", device="cuda", use_fast=True)   # fast path wherever available
   model = from_pretrained("mace-mp-0-medium", device="cuda", use_fast=False)  # always the reference
   set_use_fast(model, "auto")                                                 # change a built model

- ``"auto"`` is the default. It takes the fast path only where we measured it
  to be faster. :ref:`auto-policies` gives the thresholds of every model.
- ``True`` takes the fast path wherever it can run.
- ``False`` always runs the reference.

The ASE calculator (``XNNCalculator.from_pretrained(..., use_fast=...)``) and
the MDI driver (``xnn mdi --fast auto|on|off``) offer the same choices.

What to expect
==============
- **Precision.** The kernels sum in a different order. The fast path agrees
  with the reference to about 1e-14 (relative) in float64 and 1e-6 in float32.
  A float32 model warns once with a
  :class:`~xnn.common.models.fast.FastPathPrecisionWarning`. Use
  ``use_fast=False`` when you need results identical to the reference.
- **Training.** The fast paths marked for training in :ref:`model-support`
  have second derivatives, so force training runs on them. The NewtonNet and
  classical force-field kernels also give Hessians. A few cases train on the
  reference instead: D3 and D4 with trainable damping parameters (``s9``,
  ``a1``, ``a2``), and the classical force fields with a stress loss.
- **LoRA.** The fast paths of MACE, NequIP, LES, SchNet, PaiNN, TensorNet,
  AIMNet2, GemNet, DimeNet, Allegro and CACE train LoRA adapters too.
- **First call.** TensorNet, MEGNet, SpookyNet, Equiformer and EquiformerV2
  compile parts of the model on their first evaluation. CGCNN compiles once for
  each of three graph sizes. This takes seconds to about a minute. Later
  evaluations reuse the compiled code.
- **Memory.** Most fast paths need less memory than the reference. For very
  large graphs, these settings help:

  - :func:`~xnn.gnn.models.set_recompute_radial` recomputes the radial filters
    in the backward pass instead of storing them. In evaluation, MACE, NequIP,
    Allegro, PaiNN and TensorNet turn it on above one million edges. Pass
    ``True`` to turn it on at every size, which helps on a small GPU.
  - The equivariant transformer (ET, also the correction of PM6-ML) recomputes
    its pair terms in blocks when it evaluates more than about 30,000 pairs,
    which is about 700 atoms of a liquid. Forces then need a small fraction of
    the memory and run faster on a CPU. Training steps keep the plain pass
    unless you call ``set_recompute_radial(model, True)``.
  - :func:`~xnn.gnn.models.set_message_blocks` splits the edges of MACE into
    blocks. In evaluation on a GPU, MACE does this on its own when its edge
    weights would not fit.
  - ``PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`` reduces fragmentation,
    so somewhat larger structures fit.

- **Export.** TorchScript and LAMMPS exports always contain the reference, so
  an exported model runs anywhere TorchScript does.
- **HIPPO in mixed precision.** ``use_fast`` never changes the numbers. The
  HIPPO option ``mixed_precision=True`` does: it evaluates the radial parts of
  the pair terms in float32, as Tinker9 does. MD steps get faster. The
  energies stay at the float32 round-off, and the forces lose up to one digit.

.. _howto-fast-paths-cpu:

On a CPU
========
Most models run the reference on a CPU. The models below have a CPU fast path.

**D3, D4 and HDNNP.** Their fast path is the same PyTorch code, compiled by
``torch.compile`` into C++ loops. It needs a C++ compiler.

.. code-block:: python

   model.set_use_fast(True)

- The first evaluation compiles, which takes 10 to 60 seconds. Later
  evaluations of any size reuse the compiled code.
- A standalone D3 or D4 term takes it under ``"auto"`` for any molecule up to
  2048 atoms. Cells and larger systems take it above about 75 atoms. A 2G
  HDNNP takes it at every size.
- It covers evaluations only. A training step runs the reference. The outputs
  of a standalone D3 or D4 term and of a 2G HDNNP carry no autograd graph.
- The compiled code keeps the thread count it was compiled with. Give runs with
  different thread counts their own ``TORCHINDUCTOR_CACHE_DIR``.
- If you use as many threads as allotted cores, set ``OMP_WAIT_POLICY=PASSIVE``
  or allot a few spare cores.
- Where ``torch.compile`` cannot build CPU code, the reference runs.

**Classical force fields, AMOEBA, HIPPO and GFN0/GFN1/GFN2-xTB.** These run
their GPU kernels as C++ loops. They need the ``triton`` package and a C++
compiler with OpenMP.

- The kernels compile on first use, in about a minute. They are cached in
  ``~/.cache/xnn/cpu_kernels``, or in ``XNN_CPU_KERNELS_DIR`` if set.
- AMOEBA and HIPPO take the kernels with ``"auto"`` from about 50,000 atom
  pairs (about 1500 atoms of water), and at every size with ``use_fast=True``.
- The xTB methods take them at every size, in training with a force loss too.
  Trainable Slater exponents use the reference integrals.
- The classical force fields use them through the MD steppers below.

**Optional C++ kernels.** D3, D4, HDNNP and the semiempirical methods also have
hand-written C++ kernels. They are off by default. Turn them on with
``XNN_CPP_KERNELS=1`` in the environment, or in Python:

.. code-block:: python

   from xnn.common.models import cpu_extension
   cpu_extension.enable()

- They need ``ninja`` (``pip install "xnns[cpu-kernels]"``) and build in about
  a minute on first use.
- With them, D3, D4 and HDNNP take the kernels at every size under ``"auto"``.
- PM3, PM6, PM7, OM2, OM3, ODM2 and ODM3 use them for small molecules without
  gradients. The results match the PyTorch path to round-off.

Captured training steps
=======================
Training on small molecules is limited by kernel launches. The trainer can
record a whole training step once as a CUDA graph and replay it for every
batch. This works for DimeNet, DimeNet++, GemNet, PhysNet, SpookyNet, MACE,
TensorNet, QET and QRNN:

.. code-block:: yaml

   trainer:
     cuda_graph: true

- The results equal those of ordinary steps to round-off.
- It needs one GPU and a single head. The last, smaller batch of each epoch is
  dropped. Validation runs ordinary steps.
- Where the fused kernels are available too, the trainer times both kinds of
  step at the start and keeps the faster one.
- SpookyNet does not support the Ewald sum here. QRNN needs the recursive
  charges (not QeqNN), and molecules rather than cells when its Coulomb or
  dispersion terms are on.

Captured evaluations
====================
The ASE calculator can record an evaluation once as a CUDA graph and replay it
at every MD step. This works for DimeNet, DimeNet++, GemNet, PhysNet,
SpookyNet, MACE, AIMNet2, TensorNet, QET, QRNN and Cormorant:

.. code-block:: python

   from xnn.common.deploy import XNNCalculator

   atoms.calc = XNNCalculator(model, cutoff=model.cutoff, device="cuda", cuda_graph=True)

- The results equal those of ordinary evaluations to round-off.
- A structure that outgrows the recording is recorded again.
- The calculator keeps whichever is faster, the replay or an ordinary
  evaluation. Large structures therefore run ordinarily.
- AIMNet2 needs a power-of-two ``n_rbf`` and ``coulomb=None`` or ``"dsf"``.
  QRNN has the same limits as in training.

:class:`~xnn.common.deploy.GraphedEvaluation` does the same for any evaluation
of a graph. It skips evaluations slower than ``max_ms`` (100 ms by default).

Semiempirical methods on a GPU
==============================
PM3, PM6, PM6-ORG, PM7, OM2, OM3, ODM2 and ODM3 replay CUDA graphs of their own
launches on a GPU. A batch shape is recorded at its third evaluation. The
graphs cover the derivatives too, so force training runs on them. The results
equal those of ordinary evaluations to round-off.

.. code-block:: python

   from xnn.sqmnn.models import PM7, nddo, scf

   scf.GRAPH_MEMORY = 0.3               # share of GPU memory for graphs (set before creating the model)
   model = PM7().to("cuda").eval()      # "auto": graphs from the third evaluation
   model.set_use_fast(False)            # never record graphs
   nddo.BUCKETS["cuda"] = False         # record each batch composition separately

- ``"auto"`` uses graphs while the largest structure in the batch is small
  enough. The limit is about 430 atoms for the PM methods (240 in
  training) and about 390 atoms for OM2, OM3, ODM2 and ODM3. In training, the
  L40S and A30 have lower limits.
- The graphs of one model use at most a fifth of the GPU memory by default.
  Once that is used up, new batch shapes run without graphs, with the same
  results.
- The PM methods pad batches to a few standard sizes, so batches of different
  molecules share graphs. This also speeds up shuffled training.

Semiempirical methods on a CPU
==============================
On a CPU, PM3, PM6, PM6-ORG and PM7 can evaluate large molecules with compiled
code. :func:`torch.compile` turns the pair integrals with their forces and the
Fock builds of the SCF into fused C++/OpenMP kernels. The results equal those
of the PyTorch functions to round-off.

.. code-block:: python

   from xnn.sqmnn.models import PM7

   model = PM7().eval()                 # "auto": compiled for 1000 atoms or more on several threads
   model.set_use_fast(True)             # compiled at every size
   model.set_use_fast(False)            # never compiled

- With several threads, an evaluation takes 0.65 to 0.9 of the time of the
  PyTorch functions, from about 100 atoms to 1200. With one thread it is
  slower, because the time goes into large matrix products, so ``"auto"``
  leaves it off.
- It also needs less memory: 5.6 to 6.5 GB instead of 6.5 to 8 GB for an
  evaluation with forces at 1200 atoms.
- The first compilation takes about a minute. Later runs read the compiled
  kernels from the disk cache and take a few seconds. A new molecule size
  compiles once more.
- On more than one thread, ``"auto"`` compiles from the third evaluation of a
  molecule with at least 1000 atoms, where the time saved repays the compilation within a few dozen
  evaluations. Set ``use_fast=True`` for long runs on smaller molecules.
- It needs a C++ compiler and Python 3.12 or older. Training and Hessians run
  the PyTorch functions.

Molecular dynamics with classical force fields
==============================================
:class:`~xnn.ffnn.models.ClassicalStepper` runs MD steps of one OPLS, AMBER,
CHARMM or DREIDING structure with little overhead. It keeps a neighbor list
with a skin and replays each step as a CUDA graph:

.. code-block:: python

   from xnn.ffnn.models import ClassicalStepper

   stepper = ClassicalStepper(model.to("cuda").eval(), skin=2.0)
   out = stepper({"pos": pos, "atomic_numbers": z, "cell": cell, "pbc": pbc})
   out["energy"], out["forces"]

- Each call takes new positions of the same atoms and cell. The results equal
  the model's evaluation to round-off.
- ``stepper(struct, energy=False)`` returns only the forces and skips the
  energy sums. Use it for the steps that do not report the energy.
- On a CPU, pass a model on the CPU. The stepper then runs the kernels as C++
  loops, which needs a C++ compiler.

Molecular dynamics with ReaxFF
==============================
:class:`~xnn.ffnn.models.ReaxFFStepper` does the same for a ReaxFF force field
in the LAMMPS conventions. It also returns the charges, and starts each charge
solve from the previous steps:

.. code-block:: python

   from xnn.ffnn.models import ReaxFFStepper

   stepper = ReaxFFStepper(model.to("cuda").eval(), tol=1e-6)
   out = stepper({"pos": pos, "atomic_numbers": z, "cell": cell, "pbc": pbc})
   out["energy"], out["forces"], out["charges"]

- ``tol`` is the relative residual of the charge solve. LAMMPS's
  ``fix qeq/reaxff`` commonly uses 1e-6. The default is the model's own,
  tighter tolerance.
- The results equal the model's evaluation, with the charges converged to
  ``tol``.
- On a CPU, it runs as :class:`~xnn.ffnn.models.ClassicalStepper` does, without
  graphs.

The notebooks in ``notebooks/parity_checks/`` compare every fast path with its
reference on real systems.
