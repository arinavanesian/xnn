"""Builders for the S22 and S66 benchmark sets of noncovalent interactions.

* ``s22``: 22 dimers (hydrogen-bonded, dispersion-bound, mixed) of Jurecka,
  Sponer, Cerny & Hobza, *Phys. Chem. Chem. Phys.* 8, 1985 (2006), with the
  revised CCSD(T)/CBS interaction energies of Marshall, Burns & Sherrill,
  *J. Chem. Phys.* 135, 194102 (2011);
* ``s66``: 66 dimers of Rezac, Riley & Hobza, *J. Chem. Theory Comput.* 7,
  2427 (2011).

Each entry is one dimer at its reference geometry with ``fragment`` (0 for
the first molecule, 1 for the second, per atom), ``label`` (the Hill
formulas of the two molecules), ``index`` (1-based) and the reference
``interaction_energy`` in kcal/mol, negative for a bound dimer. The monomers
of an interaction energy are the fragments of the dimer geometry.

Notes
-----
* The geometries and reference values are those of the GMTKN55 database
  (:mod:`~xnn.common.data.hub.gmtkn55`) and share its download cache.
  ``version`` selects its reference values: S22 is the same in ``"v1"`` and
  ``"v2"``; S66 holds the values of the original paper in ``"v1"`` and those
  of Nagy, Gyevi-Nagy, Lorincz & Kallay, *Mol. Phys.* 121, e2109526 (2023)
  in ``"v2"`` (default).
* The two fragments are found by cutting the longest bond of the dimer's
  minimum spanning tree (the closest intermolecular contact); their
  compositions are checked against the database's monomers.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

import numpy as np

from ..elements import CHEMICAL_SYMBOLS
from .base import DatasetBuilder, register_dataset
from .gmtkn55 import _VERSIONS, GMTKN55Builder, _read_xyz, parse_reactions


def _fragments(pos: np.ndarray) -> np.ndarray:
    """Two fragments of a dimer: the longest edge of its minimum spanning tree is cut."""
    n = len(pos)
    dist = np.linalg.norm(pos[:, None] - pos[None], axis=-1)
    inside = np.zeros(n, dtype=bool)
    inside[0] = True
    best, parent = dist[0].copy(), np.zeros(n, dtype=np.int64)
    edges = []
    for _ in range(n - 1):
        j = int(np.argmin(np.where(inside, np.inf, best)))
        inside[j] = True
        edges.append((best[j], int(parent[j]), j))
        closer = ~inside & (dist[j] < best)
        best[closer], parent[closer] = dist[j][closer], j
    edges.sort()
    neighbors: list[list[int]] = [[] for _ in range(n)]
    for _, a, b in edges[:-1]:
        neighbors[a].append(b)
        neighbors[b].append(a)
    fragment = np.ones(n, dtype=np.int64)
    fragment[0], stack = 0, [0]
    while stack:
        for b in neighbors[stack.pop()]:
            if fragment[b]:
                fragment[b] = 0
                stack.append(b)
    return fragment


def _hill(numbers: np.ndarray) -> str:
    """Hill formula: C and H first when carbon is present, then alphabetical."""
    counts: dict[str, int] = {}
    for z in numbers.tolist():
        counts[CHEMICAL_SYMBOLS[z]] = counts.get(CHEMICAL_SYMBOLS[z], 0) + 1
    first = [s for s in ("C", "H") if s in counts] if "C" in counts else []
    order = first + sorted(s for s in counts if s not in first)
    return "".join(s + (str(counts[s]) if counts[s] > 1 else "") for s in order)


def _distances(pos: np.ndarray) -> np.ndarray:
    d = np.linalg.norm(pos[:, None] - pos[None], axis=-1)
    return np.sort(d[np.triu_indices(len(pos), 1)])


class _NoncovalentBuilder(DatasetBuilder):

    def __init__(self, name: str, subset: str, description: str):
        self.name = name
        self.subset = subset
        self.description = description

    def load(self, *, split: Optional[str] = None, cache_dir: Path, version: str = "v2",
             quiet: bool = False) -> Union[dict[str, list[dict]], list[dict]]:
        """The dimers (one split, ``"all"``).

        Parameters
        ----------
        split : str, optional
            ``None`` returns ``{"all": dimers}``; ``"all"`` returns the list.
        cache_dir : Path
            Base cache directory; the GMTKN55 files go under
            ``cache_dir/"gmtkn55"/"raw"``.
        version : str, optional
            GMTKN55 reference values, ``"v2"`` (default) or ``"v1"``.
        quiet : bool, optional
            Suppress the download progress bar.

        Returns
        -------
        dict of {str: list of dict} or list of dict
            Dimer dicts with ``atomic_numbers``, ``pos``, ``fragment``,
            ``label``, ``index`` and ``interaction_energy`` (kcal/mol).
        """
        if split not in (None, "all"):
            raise ValueError(f"{self.name} has one split, 'all'")
        if version not in _VERSIONS:
            raise ValueError(f"version must be one of {sorted(_VERSIONS)}")
        root = GMTKN55Builder._fetch(Path(cache_dir) / "gmtkn55" / "raw", version, quiet)
        folder = root / self.subset
        data = [self._dimer(folder, species, coefficients, reference)
                for species, coefficients, reference in parse_reactions((folder / ".res").read_text())]
        return data if split == "all" else {"all": data}

    def _dimer(self, folder: Path, species: list[str], coefficients: list[int],
               reference: float) -> dict:
        """One dimer record from a reaction ``E(monomers) - E(dimer)`` of the database."""
        dimer = [s for s in species if s.isdigit()]
        if len(dimer) != 1 or coefficients[species.index(dimer[0])] != -1:
            raise ValueError(f"{self.subset}: not a dimer binding energy: {species} {coefficients}")
        monomers = sorted(m for s, c in zip(species, coefficients) if s != dimer[0] for m in [s] * c)
        if len(monomers) != 2:
            raise ValueError(f"{self.subset} {dimer[0]}: expected two monomers, got {monomers}")
        numbers, pos = _read_xyz(folder / dimer[0] / "struc.xyz")
        fragment = _fragments(pos)
        parts = [_read_xyz(folder / m / "struc.xyz") for m in monomers]
        costs = []
        for order in ((0, 1), (1, 0)):
            cost = 0.0
            for f, k in zip((0, 1), order):
                zm, pm = parts[k]
                if sorted(zm.tolist()) != sorted(numbers[fragment == f].tolist()):
                    cost = np.inf
                    break
                cost += float(np.abs(_distances(pm) - _distances(pos[fragment == f])).sum())
            costs.append(cost)
        if not np.isfinite(min(costs)):
            raise ValueError(f"{self.subset} {dimer[0]}: the dimer does not split into its monomers")
        if costs[1] < costs[0]:
            fragment = 1 - fragment
        return {"atomic_numbers": numbers, "pos": pos, "fragment": fragment,
                "label": "-".join(_hill(numbers[fragment == f]) for f in (0, 1)),
                "index": int(dimer[0]), "interaction_energy": -reference}


register_dataset(_NoncovalentBuilder(
    "s22", "S22", "S22: 22 noncovalent dimers with CCSD(T)/CBS interaction energies (kcal/mol)"))
register_dataset(_NoncovalentBuilder(
    "s66", "S66", "S66: 66 noncovalent dimers with CCSD(T)/CBS interaction energies (kcal/mol)"))
