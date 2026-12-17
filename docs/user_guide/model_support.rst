.. _model-support:

*************
Model support
*************

.. role:: check-green
.. role:: check-orange
.. role:: cross-red

.. |Y| replace:: :check-green:`✔`
.. |O| replace:: :check-orange:`✔`
.. |N| replace:: :cross-red:`✘`

The table shows which deployment routes, implementations and precisions each
model supports. |Y| means that the feature is complete and available, |O| that
it is available with a limit given below the table, and |N| that it is not
available yet. A |Y| in the Reference-Path column means that the reference
implementation matches its upstream code to round-off in float32 and float64
and is at least as fast, for evaluation and for a training step.

.. list-table::
   :header-rows: 1
   :widths: 20 6 13 6 11 11 11 7 7 8

   * - Model
     - ASE
     - Torchscript-LAMMPS
     - MDI
     - Reference-Path
     - Fast-Path (Training)
     - Fast-Path (Inference)
     - FP32
     - FP64
     - Mixed
   * - SchNet
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |N|
   * - DimeNet / DimeNet++
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
   * - GemNet
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
   * - PaiNN
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |N|
   * - NewtonNet
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |N|
   * - Cormorant
     - |Y|
     - |O|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |N|
   * - TensorNet
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |N|
   * - QET
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |N|
   * - MEGNet
     - |N|
     - |N|
     - |N|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |N|
   * - CGCNN
     - |N|
     - |N|
     - |N|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |N|
   * - NequIP
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |N|
   * - MACE
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |N|
   * - Allegro
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |N|
   * - CACE
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |N|
   * - AIMNet2
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
   * - ANI
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |N|
   * - PhysNet
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |N|
   * - HDNNP
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
   * - QRNN
     - |Y|
     - |Y|
     - |Y|
     - |O|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
   * - SE(3) steerable CNN / 3D CNN
     - |Y|
     - |N|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |N|
   * - Spherical CNN
     - |Y|
     - |N|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |N|
   * - ReaxFF / ReaxFF-nn
     - |Y|
     - |O|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
   * - OPLS-AA / L-OPLS
     - |Y|
     - |O|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
   * - DREIDING / X6
     - |Y|
     - |O|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
   * - AMBER (ff94)
     - |Y|
     - |O|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
   * - CHARMM22
     - |Y|
     - |O|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
   * - AMOEBA
     - |Y|
     - |O|
     - |Y|
     - |Y|
     - |Y|
     - |O|
     - |Y|
     - |Y|
     - |Y|
   * - HIPPO
     - |Y|
     - |O|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
   * - GFN-FF
     - |O|
     - |O|
     - |O|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
   * - ET
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |N|
   * - Equiformer
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |N|
   * - EquiformerV2
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |N|
   * - BAMBOO
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |N|
   * - SpookyNet
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |O|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
   * - ByteFF
     - |O|
     - |O|
     - |O|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
   * - ByteFF-Pol
     - |O|
     - |O|
     - |O|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
   * - PM6-ML
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
   * - PM3 / PM6 / PM6-ORG / PM7
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |N|
   * - GFN0-xTB
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |N|
   * - GFN1-xTB / GFN2-xTB
     - |Y|
     - |Y|
     - |Y|
     - |O|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |N|
   * - DFTB1
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |N|
   * - DFTB2 (SCC-DFTB)
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |N|
   * - DFTB3
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |N|
   * - OM2 / OM3 / ODM2 / ODM3
     - |Y|
     - |Y|
     - |Y|
     - |O|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |N|
   * - GDML / sGDML
     - |Y|
     - |N|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |N|
     - |Y|
     - |N|

- **ASE and MDI** serve every model, with or without a D3 / D4 term (see
  :ref:`deployment`).
- **Torchscript-LAMMPS** exports the reference implementation with
  ``xnn export``. A model with long-range terms (LES, D4, SpookyNet, or the
  charges of AIMNet2, BAMBOO, PhysNet, QET, QRNN and HDNNP 3G / 4G) needs the whole system on one
  rank, and so do PM3, PM6, PM6-ORG, PM7, PM6-ML, OM2, OM3, ODM2, ODM3 and the
  GFN methods, whose energy takes every atom pair of a molecule.
- **Reference-Path** rates the reference implementation against the upstream
  code:

  - |Y| It matches the upstream code to round-off in float32 and float64. It
    is at least as fast and usually as memory efficient.
  - |O| It matches the paper. No upstream code is available to compare compute
    and memory efficiencies with. Or it matches the upstream code, but is
    faster than it only with its optional C++ kernels.
  - |N| It is slower or uses more memory than the upstream code, or the
    comparison and development is still in progress.
- **Fast-Path (Inference)** gives energies, forces and stress from fused GPU
  kernels that agree with the reference to round-off.
- **Fast-Path (Training)** also gives the second derivatives of a force loss,
  so training runs through the kernels.
- **FP32, FP64 and Mixed** show the precisions a model computes in.

  - **FP32:** with ``pure_float32`` on, a float32 model runs every step in
    float32, forces, stress, force training and the TorchScript export
    included. Turn it on with ``pure_float32: true`` in the model config or
    with :func:`~xnn.common.models.base.set_pure_float32`. Checkpoints keep it.
  - **FP64:** a float64 model runs every step in float64. Build it with
    ``torch.set_default_dtype(torch.float64)``, or load it from a checkpoint.
    A model built in float32 and cast afterwards may keep constants rounded
    to float32.
  - **Mixed:** by default, a float32 model runs some steps in float64. The
    list below the table names them.
  - By default every model also sums the energy of a structure in float64, and
    ASE and MDI keep the positions in float64. With ``pure_float32`` these are
    float32 too.
- ``use_fast="auto"`` picks the fast path above a measured system size (see
  :ref:`howto-fast-paths`). For Equiformer, EquiformerV2 and the evaluation of
  SpookyNet it is the other way round: their fast paths win on small systems, so ``"auto"`` takes them below a
  measured size.

Why a cell is orange or red:

- **SE(3) steerable CNN, 3D CNN and spherical CNN, LAMMPS (red).** They build
  a grid around every atom at every step. That suits datasets of small
  molecules, not long molecular dynamics, so they have no LAMMPS export. They
  run molecular dynamics through ASE and MDI.
- **OPLS, AMBER, CHARMM, DREIDING and ReaxFF, LAMMPS (orange).** They deploy
  as inputs for LAMMPS's own styles, not as a TorchScript file. LAMMPS
  evaluates the same energy to round-off, but only in orthorhombic cells and
  without a switched cutoff. ReaxFF-nn has no LAMMPS route: LAMMPS has no
  style for its neural bond orders.
- **AMOEBA and HIPPO, LAMMPS (orange).** They deploy to LAMMPS's AMOEBA
  package, which has no charge flux, no exchange polarization and none of
  HIPPO's ion terms. In a cell,
  the forces of LAMMPS 29Aug2024 do not match its energy.
- **AMOEBA, Fast-Path (Inference) (orange).** On an A100, a molecular
  dynamics step takes 1.25 times as long as a Tinker9 step in float32 and 1.01
  times as long in float64 (see the notes below).
- **SpookyNet, Fast-Path (Training) (orange).** In ordinary training steps its
  fast path is faster only on large systems. Captured training steps are
  faster with it at every size.
- **ByteFF and ByteFF-Pol, ASE and MDI (orange).** Their parameters are
  predicted from the molecules, so a model serves the system it is bound to.
- **ByteFF, LAMMPS (orange).** It deploys as inputs for LAMMPS's own styles,
  with the parameters of the system it is bound to.
- **ByteFF-Pol, LAMMPS (orange).** It exports as TorchScript with the
  parameters of the system it is bound to, for molecules, clusters and
  periodic cells.
- **GFN-FF, ASE, LAMMPS and MDI (orange).** A model serves the system it is
  built from: its covalent topology is fixed at the build geometry, while the
  hydrogen- and halogen-bond rows follow the conformation. The LAMMPS export
  runs the whole system on one rank, and in a periodic cell it keeps the
  hydrogen- and halogen-bond rows of the export, valid while every atom stays
  within half the model's ``skin`` of where they were chosen.
- **D4, Reference-Path (orange).** See the add-on terms below.
- **Cormorant, LAMMPS (orange).** The linear readout exports. The ``pmlp``
  readout predicts one energy per structure and does not.
- **MEGNet and CGCNN, ASE, LAMMPS and MDI (red).** These models predict one
  property per structure, such as a band gap, rather than a potential energy.
  They have no forces for molecular dynamics.
- **GDML and sGDML, LAMMPS (red).** Each model serves one molecule with its atoms in a fixed order. They
  run molecular dynamics through ASE and MDI.
- **GDML and sGDML, FP32 and Mixed (red).** These models compute in float64
  only. Their coefficients cancel to about seven digits, so float32 loses most
  digits of the energies and forces. A cast to float32 or ``pure_float32``
  leaves the model in float64 with a warning.

By default, a float32 model keeps these steps in float64 (the Mixed column):

- **DimeNet, DimeNet++ and GemNet.** Their spherical Bessel and spherical
  harmonic bases, on every path.
- **AIMNet2.** Its atomic energy shifts, its atomic energies and its Coulomb
  sums.
- **HIPPO.** The radial parts of its pair terms. With
  ``mixed_precision=True``, the fast path evaluates them in float32 instead.
- **OPLS, AMBER, CHARMM, DREIDING and ReaxFF.** The sums of the fast path and
  the MD steppers.
- **AMOEBA.** On the fast path, the distances, the van der Waals and damping
  terms, the sums and the induced-dipole solver.
- **GFN-FF.** The whole fast path.
- **ByteFF and ByteFF-Pol.** The sums of the fast path in periodic cells.
- **HDNNP.** The refinement of the charge solve of 3G and 4G models.
- **QRNN.** The pair sums of its Coulomb and dispersion terms.
- **SpookyNet.** The Ewald sums, with ``ewald=True``.
- **PM6-ML.** Its PM6 part.
- **PM3, PM6, PM6-ORG, PM7, GFN0-xTB, GFN1-xTB, GFN2-xTB, DFTB1, DFTB2,
  DFTB3, OM2, OM3, ODM2 and ODM3.** Every step. A float32 model only rounds
  its inputs and outputs, so the table counts it as float64, not mixed.

With ``pure_float32``, the iterative solvers stop at float32 accuracy. The
induced dipoles of AMOEBA, HIPPO and ByteFF-Pol converge to 1e-6 Debye, the
charge solves skip their float64 refinement, and the semiempirical SCF uses
float32 thresholds. On the 1,056 neutral closed-shell H, C, N and O molecules of
GMTKN55 (up to 81 atoms), the energies of the semiempirical methods, the force
fields and the machine-learned potentials stay within 0.1 kcal/mol of the
float64 model's for 99 % of the molecules and within 0.5 kcal/mol for all of
them.

Notes on individual models:

- **GDML and sGDML.** Training is one closed-form fit, run on the GPU when there
  is one. When the kernel matrix does not fit in the GPU's memory, the fit
  switches to an iterative solve.
- **QRNN.** Its Coulomb and dispersion terms take every atom pair of a molecule,
  so in LAMMPS the whole molecule must be on one rank in a non-periodic box (a
  zero cell). Periodic cells need ``coulomb: false`` and ``dispersion: false``.
  No code was published with the paper. The reference matches the paper's
  equations. The fast path runs the AEV on the kernels of ANI and,
  when every element has networks of the same shape (the default), evaluates
  them together. ``"auto"`` takes it below a size measured for each GPU and
  precision (about 300k edges on an A100), where it is faster.
- **Cormorant.** The upstream is risilab/cormorant at commit ``6a4b637``. It gives
  energies only, so the forces are checked against finite differences of its
  energies.
- **DimeNet.** The upstream times its steps on TensorFlow's graph executor.
  Compare it with a captured xnn step (``trainer.cuda_graph: true``, see
  :ref:`howto-fast-paths`), which runs the same reference implementation and
  is faster than the upstream at every size.
- **ANI.** The upstream is torchani 2.2.4. Its fast path is faster at every
  size in float32. In float64,
  ``"auto"`` keeps the reference on a T4 or an L40S, whose float64 throughput
  is low.
- **PhysNet.** The upstream is MMunibas/PhysNet at commit ``e243e2c``. It
  runs on TensorFlow's graph executor. Compare it
  with captured xnn steps (``trainer.cuda_graph: true`` for training,
  ``XNNCalculator(..., cuda_graph=True)`` for evaluations, see
  :ref:`howto-fast-paths`). They run the same reference implementation and are
  faster than the upstream at every size. The fast path wins on large systems,
  from a few hundred to about a thousand atoms depending on the GPU.
- **HDNNP.** On a GPU, Triton kernels evaluate the symmetry functions of
  types 1, 2, 3 and 9 with cosine or tanh cutoffs, for evaluation and
  training. Other function sets, and every set on a CPU, run the symmetry
  functions compiled with ``torch.compile``. That code is differentiable only
  once, so a training step with those runs the reference. RuNNer (2.0.5) runs
  only on CPUs. There, a 2G model forms its forces from written-out derivatives
  in one compiled pass, which takes 0.54 to 0.89 of RuNNer's time on one and
  eight threads.
- **SE(3) steerable CNN and 3D CNN.** Their fast path runs the 3D
  convolutions on cuDNN's channels-last kernels, in batch chunks that bound
  the kernels' workspace, with cuDNN's algorithm search. From a few molecules
  on it is faster than the reference and needs less memory, in evaluation and
  training; ``"auto"`` keeps the reference below that, where the kernels'
  workspace would need more memory. cuDNN searches once for every new input
  shape, so a training run pays a few seconds for each batch size it meets.
- **Spherical CNN.** Its fast path computes the Fourier transforms on Triton
  kernels and the products of the spectra as one matrix product per degree.
  It is faster than the reference at every size. It is also faster than the
  upstream's CUDA kernels, except in energy-only training on a single
  molecule, where it takes 1.0 to 1.1 times as long. Those kernels run in
  float32 only and cannot be differentiated twice, so the upstream cannot
  train on forces. On a single molecule in float32 evaluation, the fast path
  pads the spectra to take all degrees in one product, which needs about a
  third more memory than the upstream.
- **ByteFF and ByteFF-Pol.** A model serves one system at a time: bind it with
  ``model.bind(...)`` before an ASE calculator evaluates it, or with the
  ``structure`` option of the checkpoint's config for the MDI engine. The
  upstream is ByteDance-Seed/byteff2 1.1.0 (commit ``663451d``). For molecules
  and clusters, the reference is faster than it on its CPU and on an A100. In
  periodic cells, ByteFF-Pol reproduces byteff2's OpenMM setup, whose AMOEBA
  scale factors byteff2 patches. There the reference is faster than OpenMM's CPU
  platform.
- **ByteFF and ByteFF-Pol fast paths.** With a neighbor-list cutoff, ByteFF runs
  its terms on the classical force-field kernels. Without one, ByteFF and
  ByteFF-Pol compile their energy terms, after 1000 evaluations of one system
  under ``"auto"`` or at once with ``use_fast=True``. In cells, ByteFF-Pol
  solves its dipoles on the AMOEBA kernels, and molecular dynamics runs on step
  plans replayed as CUDA graphs (:class:`~xnn.common.deploy.StepGraph`), with
  fused pair kernels. The MDI engine runs them with the ASPC dipole predictor
  and late checks (``StepGraph(..., late_checks=True)``). On an A100 a float32
  step then takes 0.74 to 0.86 times as long as in byteff2's OpenMM CUDA setup
  in single precision, and 0.78 to 0.98 times as long with the direct solve
  or without late checks. A float64 step takes 0.38 to 0.56 times as long as
  OpenMM's double-precision step.
- **BAMBOO.** The upstream is release 202404 (commit ``386ac0f``). Its forces
  are the exact gradient of the energy. The forces the
  upstream code reports differ from that gradient by about one part in 10^10.
- **SpookyNet.** The upstream is OUnke/SpookyNet 1.0 (commit ``d57b1fc``). Its
  time goes to launching many small kernels. For evaluation, its fast path
  compiles all interaction modules into one block. Evaluations up to about 30k
  edges run 1.4 to 1.5 times faster with less memory, and ``"auto"`` takes the
  fast path there. For training, its fast path fuses every residual MLP with its
  second derivatives. Captured training steps run up to 1.2 times faster with it
  at every size, and ``"auto"`` takes it there. In ordinary steps it wins only
  on large systems, from 16k to 150k edges depending on the GPU and precision
  (on an A100 only in float64), and ``"auto"`` takes it there. Captured steps themselves make training and evaluation 3 to 5 times
  faster on small and medium systems (see :ref:`howto-fast-paths`).
- **DimeNet++ and GemNet in float64.** Both fast paths run in float32 and
  float64, but Triton has no float64 matrix products. In float64, ``"auto"``
  keeps the reference for DimeNet++ on an A100 (its fast path is slower there
  but needs half the memory) and takes it from about 4k edges on the other
  GPUs. For GemNet, it keeps the reference for the quadruplet layers and, on an
  A100 or an A30, in training. It takes the fast path for evaluation from a few
  hundred atoms on.
- **OPLS, AMBER, CHARMM and DREIDING.** All four match LAMMPS to round-off.
  DREIDING / X6 has no code from its authors, so LAMMPS serves as its upstream.
  On CPUs, an MD step with :class:`~xnn.ffnn.models.ClassicalStepper` is faster
  than LAMMPS on the same cores, list rebuilds included.
  On a GPU, all four evaluate and train on fused kernels. An MD step with
  :class:`~xnn.ffnn.models.ClassicalStepper` is faster than with the GPU build
  of LAMMPS, list rebuilds included. A training step is two to two and a half
  times faster than on the eager terms, which still handle stress losses.
- **ReaxFF.** It matches LAMMPS to round-off. On CPUs, an MD step with
  :class:`~xnn.ffnn.models.ReaxFFStepper` is faster than LAMMPS on the same
  cores, list rebuilds included. Above 2048 atoms, it solves for
  the charges by conjugate gradients instead of a dense solve. On a GPU,
  ReaxFF and ReaxFF-nn evaluate energies, forces and stress on fused kernels
  in both conventions. The neural bond orders of ReaxFF-nn stay in PyTorch.
  Training runs on the kernels as well, 1.1 to 2.7 times faster than on the
  eager terms. A stress loss trains on the eager terms. An MD step of a
  classical field with :class:`~xnn.ffnn.models.ReaxFFStepper` is faster than
  with the GPU build of LAMMPS, list rebuilds included.
- **GFN-FF.** An independent implementation based on the manuscripts. The
  xtb program served as a black-box oracle for its verification.
- **Force fields in LAMMPS.** OPLS, AMBER, CHARMM, DREIDING, ByteFF and classical
  ReaxFF deploy as inputs for LAMMPS's own styles
  (:func:`~xnn.ffnn.models.write_lammps_input`), not as a TorchScript file.
  These styles evaluate the model to round-off. ByteFF writes the parameters
  of the system it is bound to. ReaxFF-nn has no LAMMPS route. ByteFF-Pol
  exports as TorchScript (see :ref:`howto-lammps`).
- **PM3, PM6, PM6-ORG and PM7.** All four match MOPAC to its printed precision
  when both converge the SCF as far as MOPAC's ``PRECISE SCFCRT=1.D-12``. By
  default the SCF stops on MOPAC's energy criterion and a density test (see
  :doc:`models`). MOPAC runs only on CPUs. As a share of MOPAC's time, the
  four methods take:

  - up to 400 atoms, default convergence: 0.38 to 0.95 with one core, 0.38
    to 1.0 with eight;
  - up to 400 atoms, ``PRECISE``: 0.16 to 0.93 with one core, 0.07 to 0.76
    with eight;
  - 1200 atoms with eight cores: 0.43 to 0.54 for water clusters, 0.65 to
    0.78 for alkanes;
  - 1200 atoms with one core: 0.60 to 0.65 for water clusters, 0.74 to 0.94
    for alkanes.

  Periodic cells run on the reference path and through the MDI engine, which
  LAMMPS drives with ``fix mdi/qm``. The TorchScript-LAMMPS export covers
  molecules. In a cell, xnn counts the terms of an atom with its own images
  once, so the energy does not change when the crystal is rotated. MOPAC
  counts some of them twice, and small cells differ from it by up to about
  0.1 kcal/mol. With MOPAC's count, xnn matches it on cells whose axes lie
  along x, y and z.

  Repeated evaluations of 1000 atoms or more on several CPU threads run
  compiled kernels (see :ref:`howto-fast-paths`). Like MOPAC, the SCF rotates the previous orbitals near convergence instead
  of diagonalizing the Fock matrix. The hydrogen-bond, H-H and dispersion
  corrections run on the host with their own gradients. Second derivatives
  come from their PyTorch form. On a CPU, the SCF iterations of small systems
  (up to about 220 basis functions on one core and 110 on several) also run on
  the host, where NumPy handles small matrices with less overhead per operation
  than PyTorch. The fast path replays CUDA graphs of
  the reference's launches (see :ref:`howto-fast-paths`). An evaluation is 2.2
  to 3.7 times as fast below 100 atoms and 1.2 to 2.5 times as fast up to 400
  atoms. A force-loss training step also replays the integral build with its
  second derivatives and the density response. It is 1.6 to 3 times faster up
  to 200 atoms. ``use_fast="auto"`` takes the graphs up to about 430 atoms, or
  240 atoms in training mode on an A100 (about 70 on an L40S and 40 on an A30),
  and the reference above. The
  TorchScript export runs the same reference code and matches it to round-off
  (see :ref:`howto-lammps`).
- **GFN0-xTB.** It matches the xtb program to round-off and takes 0.2 to 0.6
  of its time on the same CPU cores at every size.
- **GFN1-xTB and GFN2-xTB, Reference-Path (orange).** Both match the xtb
  program to round-off. xtb runs only on CPUs. On the same cores and at the
  same convergence setting, both are faster than xtb up to about 400 atoms:
  GFN1-xTB takes 0.5 to 0.8 of its time and GFN2-xTB 0.4 to 1.0. Near 770
  atoms the dense diagonalization dominates both programs, and xnn takes 0.9
  to 1.2 of xtb's time.
- **GFN0-xTB, GFN1-xTB and GFN2-xTB, fast path.** The integrals run on
  kernels: C++ loops on a CPU (see :ref:`howto-fast-paths-cpu`) and Triton
  programs on a GPU. A training step with a force loss runs them too and takes
  0.5 to 0.9 of the reference's time. On a CPU, GFN2-xTB also runs its
  three-body dispersion term compiled. On a GPU, batches of small structures
  (up to about 200 atomic orbitals) are evaluated on the host. Element
  parameters, Slater exponents and global parameters can be trained with exact
  gradients of energy and force losses. The TorchScript export evaluates one
  molecule and matches the reference to round-off (see :ref:`howto-lammps`).
- **DFTB1, DFTB2 and DFTB3.** They match DFTB+ 26.1 to round-off, and the
  reference is faster than it on the same cores. The
  TorchScript export evaluates molecules and cells with every option,
  k-points included. On a GPU, the fast path builds the overlap and
  Hamiltonian matrices on fused kernels, with their first and second
  derivatives, and evaluates small batches on the host. Training steps with a
  force loss and Hessians run through the kernels; k-points use the reference.
- **PM6-ML.** The correction matches TorchMD-Net to round-off, and the full
  method matches the MOPAC-ML interface. MOPAC-ML does not take periodic cells,
  so on cells each part is checked against its own reference: PM6 against
  MOPAC, D3 against simple-dftd3 and the correction against TorchMD-Net. In a
  cell the PM6 part takes the reference path, and the MDI engine serves cells. On the same CPU cores, xnn computes
  an energy and its gradient in 0.02 to 0.4 times MOPAC-ML's time, for 24 to
  650 atoms. The TorchScript export evaluates one molecule and matches the
  reference to round-off (see :ref:`howto-lammps`). On a GPU, the fast path
  is 1.5 to 2.4 times as fast as the reference for an evaluation and 1.5 to
  2.1 times as fast for a force-loss training step.
- **OM2, OM3, ODM2 and ODM3, Reference-Path (orange).** The SCF energies
  match SCINE Sparrow (development snapshot 7b41c57) to round-off in float32
  and float64. Sparrow computes only energies, so only energies are compared.
  On the same CPU cores, xnn is faster than Sparrow from about 25 atoms. For
  12 to 14 atoms, the reference takes 1.6 to 2.9 times Sparrow's time, and the
  optional C++ kernels take 0.4 to 0.7 times (see
  :ref:`howto-fast-paths-cpu`). The cell is orange because only the optional
  kernels are faster on these small molecules.
- **OM2, OM3, ODM2 and ODM3, fast path.** On a GPU, the fast path replays CUDA
  graphs for recurring batch compositions (see :ref:`howto-fast-paths`). Up to
  400 atoms, an evaluation is 1.3 to 4 times as fast as the reference, and a
  force-loss training step is 1.1 to 3.2 times as fast. The gain is largest
  for small molecules. On an A100, ``use_fast="auto"`` uses the graphs up to
  about 390 atoms.
- **AMOEBA and HIPPO.** Both match Tinker 8 to round-off. On CPUs, their
  kernels run as C++ loops (see :ref:`howto-fast-paths-cpu`) and are faster
  than Tinker 8. On GPUs, both run on fused kernels, and molecular dynamics
  replays its steps as CUDA graphs (:class:`~xnn.common.deploy.StepGraph`).
  On an A100 with 1 fs Verlet steps, an MD step takes this share of the time
  of a Tinker9 1.4.0 step:

  - HIPPO in float32: 0.82 with ``pure_float32`` and 0.92 without, against
    Tinker9's mixed precision;
  - HIPPO in float64: 0.61, against Tinker9's double precision;
  - AMOEBA in float32: 1.25, against Tinker9's mixed precision;
  - AMOEBA in float64: 1.01, against Tinker9's double precision.

  Both deploy as inputs for LAMMPS's AMOEBA package (see
  :ref:`howto-lammps`), which has no charge flux.

Add-on terms
============

An add-on term wraps any model above and adds its energy to the model's
prediction. Enable it in the model's config: ``dispersion: {name: d3}`` or
``dispersion: {name: d4}`` for a dispersion term, ``long_range: {n_channels: 4}``
for the LES long-range term (see :ref:`configuration`). The columns and marks
are the same as above.

.. list-table::
   :header-rows: 1
   :widths: 20 6 13 6 11 11 11 7 7 8

   * - Add-on
     - ASE
     - Torchscript-LAMMPS
     - MDI
     - Reference-Path
     - Fast-Path (Training)
     - Fast-Path (Inference)
     - FP32
     - FP64
     - Mixed
   * - D3
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
   * - D4
     - |Y|
     - |Y|
     - |Y|
     - |O|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
   * - LES
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|
     - |Y|

- **D3, D4 and LES.** All three match their upstream codes to round-off. LES is
  faster than its upstream on the same GPU, for evaluation and training. The D3
  and D4 upstreams (simple-dftd3 1.6.0 and dftd4 4.2.0) run only on the CPU.
  There, xnn's PyTorch path computes a molecule over all atom pairs and
  triangles in one compiled call, and the three-body term of a cell on CPU
  kernels, both with written-out forces. D3 is faster than simple-dftd3 at every size,
  0.9 to 1.0 of its time at 21 atoms and down to 0.04 for large systems. D4 is
  faster than dftd4 everywhere except a 21-atom molecule on eight threads, where it
  takes 1.13 to 1.28 of dftd4's time. Dense cells with the three-body term
  take 0.25 to 0.74 of the time of simple-dftd3 1.7.0 and 0.37 to 0.53 of
  dftd4 4.3.1, on one and 16 threads. The optional C++ kernels (see :ref:`howto-fast-paths-cpu`)
  are faster than dftd4 at every size, so the D4 Reference-Path cell is orange.
  The three-body kernels are twice differentiable on GPUs and CPUs, so a
  training step with a force loss also runs them. They do not differentiate
  ``s9``, ``a1`` or ``a2``. When those are trained, the reference three-body
  term runs.
- **D3, D4 and LES, Mixed.** By default a float32 model keeps a few steps in
  float64: the optional C++ kernels of D3, the refinement of D4's charges, and
  in LES the phase factors of the reciprocal sum and the refinement of
  ``charge_solve``. With ``pure_float32`` every step is float32, and D3 and D4
  skip the C++ kernels.
