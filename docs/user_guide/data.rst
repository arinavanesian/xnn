.. _data:

*************
Data Pipeline
*************

AtomicGraph: the data interface
================================
Every model consumes an :class:`~xnn.common.data.atomic_data.AtomicGraph`, a
dataclass object holding one structure or a batch of structures.

.. code-block:: python

   graph.pos              # (N, 3) positions
   graph.atomic_numbers   # (N,)
   graph.edge_index       # (2, E) neighbor pairs [src, dst] within the cutoff
   graph.cell_shifts      # (E, 3) integer periodic image shift per edge
   graph.batch            # (N,) structure index per atom
   graph.n_atoms          # (B,)
   graph.cell, graph.pbc  # (B, 3, 3), (B, 3); None for molecules
   graph.energy, graph.forces, graph.stress        # Targets, optional
   graph.dipole, graph.polarizability              # (B, 3), (B, 3, 3) targets, optional
   graph.charges                                   # (N,) partial-charge targets, optional
   graph.external_potential                        # (N,) applied potential in V (QET), optional
   graph.total_charge, graph.spin_multiplicity     # (B,), optional; neutral / closed shell if None
   graph.properties                                # (B,) or (B, k) property targets (MEGNet, CGCNN), optional
   graph.state                                     # (B,) labels or (B, d) features (MEGNet), optional
   graph.site_species, graph.site_occupancy        # (N, K) disordered sites (MEGNet), optional
   graph.weight, graph.head                        # (B,) loss weight and readout head, optional
   graph.energy_weight, graph.force_weight, graph.stress_weight   # (B,) term weights, optional
   graph.atom_force_weight                         # (N,) per-atom force weight, optional

The :meth:`~xnn.common.data.atomic_data.AtomicGraph.edge_vectors` method
computes ``pos[dst] - pos[src] + cell_shift @ cell`` differentiably, which is
where periodicity is realized. From models' point of view, there is no
difference between a molecule and a crystal, especially when forces and stresses
are computed by autograd.

Structure dictionaries
======================
.. _structure-dicts:

The input format is a plain dictionary representing each **structure**:

.. code-block:: python

   {
       "pos": ...,                # (N, 3), required
       "atomic_numbers": ...,     # (N,),   required
       "cell": ..., "pbc": ...,   # (3, 3), (3,): periodic systems
       "energy": ...,             # Scalar target
       "forces": ...,             # (N, 3) target
       "stress": ...,             # (3, 3) target
       "dipole": ...,             # (3,) target, e Angstrom; optional
       "polarizability": ...,     # (3, 3) target, Angstrom^3; optional
       "charges": ...,            # (N,) partial charges, e; optional (HDNNP 3G / 4G, QET)
       "external_potential": ..., # (N,) applied potential, V; optional (QET)
       "total_charge": 0.0,       # Or "charge"; optional
       "spin_multiplicity": 1,    # Optional
       "properties": 1.1,         # Property target, such as a band gap (MEGNet, CGCNN); optional
       "state": 2,                # Global state: an integer label or a list of floats (MEGNet); optional
       "occupancies": ...,        # One {element: fraction} per site, for disordered sites (MEGNet); optional
       "weight": 1.0,             # Per-structure loss weight, optional
       "energy_weight": 1.0,      # Or force_weight / stress_weight: one term only, optional
       "atom_force_weight": ...,  # (N,) weight of each atom's force error, optional
   }

The weights are explained in :ref:`howto-weight-force-labels`.

Datasets and batching
=====================
The :class:`~xnn.common.data.dataset.AtomicDataset` class converts each
structure dictionary to a graph with a cutoff radius and caches it. The
:func:`~xnn.common.data.dataset.collate` function concatenates these graphs into
one batched graph structure, which the trainer can use as its ``collate_fn``:

.. code-block:: python

   from xnn.common.data import AtomicDataset, collate

   ds = AtomicDataset(structures, cutoff=5.0)
   batch = collate([ds[0], ds[1], ds[2]])     # One AtomicGraph holding 3 structures

A graph batch may mix molecules and cells, and structures with and without
energy, force, stress, dipole, charge or property labels. The missing labels are masked
out of the loss, automatically.

Data files
==========
Any ASE-native file format can be loaded into xnn in one line (the ``ase`` extra
dependency is required). Energies, forces and stresses are picked up from the
frames if present. The stress is converted from Voigt to a full matrix form

.. code-block:: python

   ds = AtomicDataset.from_file("trajectory.extxyz", cutoff=5.0)
   ds = AtomicDataset.from_file("dft.extxyz", cutoff=5.0,
                                energy_key="REF_energy", 
                                forces_key="REF_forces")   # Non-default key names
   ds = AtomicDataset.from_atoms(list_of_atoms, cutoff=5.0)

The atomic positions do need not be wrapped into a cell. The converters
:func:`~xnn.common.data.ase_io.load_structures` and
:func:`~xnn.common.data.ase_io.atoms_to_structure` are public and can be used.
Per-atom ``charges`` are read from ``atoms.arrays["charges"]``, and an applied
potential from ``atoms.arrays["external_potential"]``. The loss weights
``weight``, ``energy_weight``, ``force_weight``, ``stress_weight`` can be read
from the ``atoms.info`` and the ``atom_force_weight`` from ``atoms.arrays`` from
the atomic frames in the same way.

RuNNer ``input.data`` files (bohr, hartree) are read into structure dictionaries
in Angstrom and eV, with reference charges and the total charge:

.. code-block:: python

   from xnn.common.data.runner_io import read_runner_data, write_runner_data

   structures = read_runner_data("input.data")
   write_runner_data(structures, "copy.data")

Neighbor lists
==============
The :func:`~xnn.common.data.neighborlist.build_neighbor_list` builds the edges
and image shifts for molecular and periodic structures alike:

.. code-block:: python

   from xnn.common.data import build_neighbor_list

   edge_index, cell_shifts = build_neighbor_list(pos, 5.0, cell=cell, pbc=pbc)

The built-in implementation is brute-force and quadratic in the atom count. With
the ``vesin`` extra dependency installed, the cell list functionality is used
automatically, with the same edges and conventions. On a system of 5000 atoms at
a 6 Å cutoff radius, this implementation becomes a thousandfold faster. The
geometry is kept in float64 regardless of the model dtype is to avoid numerical
issues.

The data hub
============
Some of the popular standard benchmark datasets can be downloaded, converted to
xnn-native formats and cached in one function call:

.. code-block:: python

   from xnn.common.data import load_dataset, list_datasets

   # List the available datasets and their options
   list_datasets()

   # Load the RMD17 aspirin dataset, with the default split and cutoff
   # All splits returned: {"train": [...], "test": [...]}
   splits = load_dataset("rmd17", molecule="aspirin")

   # Load the training split as an AtomicDataset with a 5 Å cutoff
   train = load_dataset("rmd17", molecule="aspirin", split="train", cutoff=5.0)

Currently, the following datasets are available:

- ``rmd17``: revised MD17, ten molecules with PBE energies and forces.

  - Available arguments: ``molecule``, ``fold`` (1 to 5), ``split``, ``units``
    (``eV`` or ``kcal/mol``), ``n_train`` / ``n_test``.

- ``md17_ccsd``: five MD17 molecules at the coupled-cluster level (aspirin, benzene,
  ethanol, malonaldehyde, toluene) with the authors' fixed train and test splits.

  - Available arguments: ``molecule``, ``split``, ``units``, ``n_train`` / ``n_test``.

- ``h2_combustion``: energies and forces of the hydrogen combustion reaction
  channels (IRC, molecular dynamics and normal modes), one split per channel.
  The 16 channels that NewtonNet trains on load by default.

  - Available arguments: ``reactions``, ``sources`` (``irc``, ``aimd``, ``nm``), ``units``.

- ``qm7``: the 7165 QM7 molecules with PBE0 atomization energies and the
  stratified five-fold split (needs the scipy installed).

- ``qm9``: the 133,885 QM9 molecules with 15 B3LYP properties, the 3054
  uncharacterized ones excluded, in random 110,000 / 10,000 / rest splits.

  - Available arguments: ``label`` (``U0`` by default), ``n_train`` / ``n_val`` / ``n_test``,
    ``seed``, ``units`` (``eV`` or ``hartree``), ``exclude_uncharacterized``,
    ``return_info``.

- ``mp_2018``: the 69,239 Materials Project crystals of the MEGNet paper with
  formation energies, band gaps and, for 5830 of them, elastic moduli, as
  ``properties`` (251 MB download).

  - Available arguments: ``label`` (``formation_energy`` in eV/atom by default,
    ``band_gap``, ``bulk_modulus``, ``shear_modulus``, or their ``log10_``
    forms), ``n_train`` / ``n_val`` (the paper's split by default), ``seed``,
    ``nonzero_band_gap``, ``return_info``.

- ``multifidelity_band_gap``: band gaps of Materials Project crystals at PBE,
  GLLB-SC, HSE and SCAN, the data of multi-fidelity MEGNet. Each label is one
  structure with the fidelity as its ``state`` (791 MB download).

  - Available arguments: ``fidelities``, ``train_fraction`` / ``val_fraction``
    (0.8 / 0.1 within every fidelity), ``seed``, ``return_info``.

- ``ethanol_response``: 10,000 ethanol conformations at PBE0/def2-TZVP with
  energies, forces, dipole moments and polarizability tensors. This is the data
  of the PaiNN spectra (needs ase installed).
  
  - Available arguments: ``n_train`` / ``n_val`` / ``n_test`` (8000 / 1000 / 1000), ``seed``,
    ``units``, ``shielding``.

- ``ani1``: the ANI-1 set, 20 M conformations of H/C/N/O molecules in one
  4.8 GB archive.

  - Available arguments: ``heavy_atoms`` (1 to 8), ``max_molecules``, ``max_conformations``,
    ``split``, ``units``.

- ``ani1x``: the ANI-1x set, 5 M conformations with energies and forces
  (5.6 GB). 
  
  - Available arguments: ``level`` (``wb97x_dz``, ``wb97x_tz``, ``ccsd(t)_cbs``),
    ``forces``, and the caps and splits of ``ani1``.

- ``ani1ccx``: the coupled-cluster subset of ANI-1x (energies only), from
  the same file.
- ``ani2x``: the seven-element ANI-2x set (H/C/N/O/S/F/Cl) with energies
  and forces (3.7 GB). 
  
  - Available arguments: ``n_atoms``, ``forces``, ``max_groups``, ``max_conformations``,
    ``split``, ``units``.

- ``hdnnp4g``: the four charge-transfer benchmarks of the 4G-HDNNP paper
  (`Ko et al., Nat. Commun. 12, 398 (2021)
  <https://doi.org/10.1038/s41467-020-20427-2>`_) with energies, forces and
  Hirshfeld charges, as one ``all`` split (needs ase).
  
  - Available arguments: ``system``: ``carbon_chain``, ``ag_clusters``,
    ``nacl_clusters``, ``au2_mgo`` (periodic) or ``au2_mgo_minima`` (its four
    DFT-optimized structures). The data comes under the CC BY-NC 4.0 license of
    its source repositories, and the first download warns that using it means
    accepting that license.

- ``spookynet_states``: the electronic-state sets of the SpookyNet paper
  (`Unke et al., Nat. Commun. 12, 7273 (2021)
  <https://doi.org/10.1038/s41467-021-27504-0>`_), 2200 Ag3+ / Ag3- clusters or
  singlet / triplet CH2 molecules at GFN2-xTB
  with total charges, spin multiplicities, energies, forces and dipoles.
  
  - Available arguments: ``system`` (``ag3`` or ``carbene``), ``n_train`` /
    ``n_val`` (1000 / 100, the rest is ``test``), ``seed``.

- ``oc20``: the 200K training set of Open Catalyst 2020 S2EF
  (`Chanussot et al., ACS Catal. 11, 6059 (2021)
  <https://doi.org/10.1021/acscatal.0c04525>`_), adsorbates on periodic
  catalyst slabs with RPBE energies and forces. Fixed subsurface atoms have
  ``atom_force_weight`` 0, as in the paper's force metrics.

  - Available arguments: ``split`` (``train`` / ``val``, or ``all``),
    ``energy`` (``adsorption`` or ``total``), ``n_train``, ``n_val``,
    ``seed``, ``return_info`` (system ids, atom tags, reference energies).

- ``omol``: OMol25, molecular wB97M-V/def2-TZVPD energies and forces with total
  charges and spin multiplicities for biomolecules, metal complexes and
  electrolytes (`Levine et al., arXiv:2505.08762
  <https://doi.org/10.48550/arXiv.2505.08762>`_). xnn does not ship this data.
  It is downloaded on first use under the CC BY 4.0 license of OMol25, and the
  first download warns that using the data means accepting that license.
  Reading the archives needs the ``hub`` extra (``lmdb``).

  - Available arguments: ``subset`` (``val_neutral`` by default, 119 MB; then
    ``test``, ``val``, ``train_4M``, ``train_neutral`` and ``train``, up to
    456 GB), ``max_structures`` to read only the first structures of a large
    archive, ``split`` (``train`` / ``val``, or ``all``), ``units`` (``eV`` or
    ``kcal/mol``), ``n_train``, ``n_val``, ``seed``, ``return_info``.

- ``argon_md``: periodic argon with energies, forces and stress, bundled
  with the repository. This dataset is used by several example notebooks.
- ``lode_dimers``: the LODE non-bonded sets (biomolecular dimers, monomers,
  point charges, xenon).

  - Available arguments: ``subset``, ``label``, ``return_info``. The bundled
    ``bio_scan`` subset loads offline.

- ``s22`` / ``s66``: the S22 and S66 noncovalent dimers at their reference
  geometries with per-atom ``fragment`` labels and CCSD(T)/CBS
  ``interaction_energy`` (kcal/mol). The geometries and reference values come
  from the GMTKN55 files.

  - Available arguments: ``version`` (``v2``, the default, or ``v1``). S22 is
    the same in both; S66 ``v2`` holds the updated reference values.

- ``gmtkn55``: the GMTKN55 database (`Goerigk et al., Phys. Chem. Chem. Phys.
  19, 32184 (2017) <https://doi.org/10.1039/C7CP04913G>`_), 55 sets of
  main-group
  reaction energies, barrier heights and noncovalent interactions with
  CCSD(T)-quality references in kcal/mol. Returns ``structures`` (species
  with ``total_charge``, ``spin_multiplicity`` and the maintainers' PBEh-3c
  energy) and ``reactions`` (species, stoichiometry, reference and
  ``protons``). The helpers
  :func:`~xnn.common.data.hub.gmtkn55.reaction_energies` and
  :func:`~xnn.common.data.hub.gmtkn55.wtmad2` score a model.
  ``protons`` counts the bare protons a reaction leaves out: the proton
  affinities are written ``E(A) - E(AH+)`` because a proton has no
  electronic energy. Models whose energy is a heat of formation (PM6, PM7)
  add them back with ``proton_energy``
  (:data:`~xnn.common.train.reactions.PROTON_HEAT_OF_FORMATION`).

  - Available arguments: ``version`` (``v2``, the maintainers' updated
    references, or ``v1``, the paper's), ``subsets``, ``elements``,
    ``max_abs_charge``, ``closed_shell``.

- ``atct``: the Active Thermochemical Tables
  (`Ruscic et al., J. Phys. Chem. A 108, 9979 (2004)
  <https://doi.org/10.1021/jp047912y>`_), enthalpies of formation at 0 K and
  298.15 K with uncertainties for about 3,400 species. Each entry is a record
  with name, formula, phase, SMILES, charge and composition, not a structure.
  The ATcT website blocks scripted downloads. Open
  ``https://atct.anl.gov/api/v1/all/`` in a browser, save the page as JSON
  and pass the file once as ``path``.
  The API serves only the current ATcT version, so keep the files of older
  versions if you need them later.

  - Available arguments: ``version`` (``1.228`` by default), ``path``,
    ``units`` (``kJ/mol``, ``kcal/mol`` or ``eV``), ``phase``,
    ``max_abs_charge``, ``elements``.
  - :func:`~xnn.common.data.hub.atct.available_versions` lists the cached
    versions.

Files are cached and MD5-verified under ``datasets/<name>/``. The directory can
also be set by ``cache_dir`` argument or by setting the environment variables
``XNN_DATASETS`` or ``XNN_CACHE``. The ANI sets and OMol25 need the ``hub`` extra
dependency installed. The :ref:`howto-load-datasets` has examples per dataset
and the :ref:`developer-guide-extending` guide shows how to register a new
dataset in the data hub.
