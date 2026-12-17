"""Periodic cells of the NDDO methods against stored results of the MOPAC program.

``sqmnn_mopac_periodic_fidelity.references`` holds the heats of formation that MOPAC gives small cells, or their
differences from the same atoms without a cell, one group per convention of its sums over the images: the images
of the exchange and resonance terms, the terms of an atom with its own images, the Coulomb terms within and
beyond 17 Angstrom, and the pair functions that exist only in cells. The real-space sums of the models
(``lattice_sum="cutoff"``) reproduce them with MOPAC's count of the integrals of an atom with its own images
(``mopac_own_count``). No MOPAC run is needed.
"""
import numpy as np
import pytest
import torch

import sqmnn_mopac_periodic_fidelity as stored
from xnn.common.data import collate, structure_to_graph
from xnn.common.data.elements import atomic_number
from xnn.common.models import ForceStressOutput

# kcal/mol: a heat of formation as close as those of molecules are, a difference of two as close as the SCF of
# the two programs converges
TOLERANCE = {"hof": 1e-5, "shift": 1e-6}
CASES = [(method, case) for case in stored.references() for method in sorted(case[-1])]
_MODELS = {}


@pytest.fixture(autouse=True)
def _f64():
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(prev)


def _model(method):
    """The model of a method with the real-space sums, its SCF converged as far as that of the stored results."""
    if method not in _MODELS:
        _MODELS[method] = stored.METHODS[method](lattice_sum="cutoff", reuse_density=False, **stored.TIGHT)
    return _MODELS[method]


def _hof(model, symbols, xyz, cell=None, pbc=None) -> float:
    """The heat of formation (kcal/mol) of a cell, or of the atoms alone without ``cell``."""
    s = {"pos": torch.as_tensor(np.asarray(xyz, dtype=np.float64)),
         "atomic_numbers": np.array([atomic_number(v) for v in symbols]), "total_charge": 0.0,
         "spin_multiplicity": 1.0}
    if cell is not None:
        s["cell"], s["pbc"] = torch.as_tensor(np.asarray(cell, dtype=np.float64)), torch.as_tensor(np.asarray(pbc))
    out = ForceStressOutput(model, compute_forces=False)(collate([structure_to_graph(s, model.cutoff)]))
    assert bool(out["scf_converged"].all())
    return float(out["heat_of_formation"][0])


@pytest.mark.parametrize("method, case", CASES, ids=[f"{method} {case[0]}" for method, case in CASES])
def test_stored_heats_of_formation(method, case):
    """The heat of formation of a cell, or its difference from that of the atoms without a cell, is MOPAC's."""
    _, symbols, xyz, cell, pbc, kind, values = case
    assert kind in TOLERANCE
    model = _model(method)
    if any(atomic_number(v) not in model.supported for v in symbols):
        pytest.skip(f"no {method} parameters for these elements")
    with stored.mopac_own_count():
        ours = _hof(model, symbols, xyz, cell, pbc)
        if kind == "shift":
            ours -= _hof(model, symbols, xyz)
    assert ours == pytest.approx(values[method], rel=0.0, abs=TOLERANCE[kind])
