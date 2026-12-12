"""The molecular semiempirical methods refuse a periodic cell instead of dropping its images.

The GFN and OMx methods have no lattice sums, so a structure with a cell is rejected; the NDDO methods
and DFTB are periodic and accept one. A batch mixing molecules with cells is rejected as well, and the
zero cell a molecule carries in such a batch is not mistaken for a periodic one.
"""
import numpy as np
import pytest
import torch

from xnn.common.data import collate, structure_to_graph
from xnn.common.models import ForceStressOutput
from xnn.sqmnn.models import GFN1, GFN2, OM2, OM3, PM3, PM7
from xnn.sqmnn.models.core import require_molecular

WATER = (np.array([[0.0, 0.0, 0.12], [0.0, 0.76, -0.47], [0.05, -0.75, -0.49]]), [8, 1, 1])


def _structure(cell=None, pbc=None):
    pos, z = WATER
    data = {"pos": torch.tensor(pos), "atomic_numbers": np.array(z), "total_charge": 0.0}
    if cell is not None:
        data["cell"] = torch.tensor(np.asarray(cell, dtype=float))
        data["pbc"] = torch.ones(3, dtype=torch.bool) if pbc is None else torch.tensor(pbc)
    return data


def graph(cell=None, pbc=None):
    return collate([structure_to_graph(_structure(cell, pbc), 0.1)])


@pytest.mark.parametrize("cls", [GFN1, GFN2, OM2, OM3])
def test_molecular_methods_refuse_a_cell(cls):
    """A structure with a cell raises instead of returning the energy of the atoms in it alone."""
    model = cls()
    with pytest.raises(ValueError, match="periodic cells are not supported"):
        ForceStressOutput(model, compute_stress=True)(graph(np.eye(3) * 12.0))


@pytest.mark.parametrize("cls", [PM3, PM7, GFN2, OM2])
def test_molecules_still_run(cls):
    """The same structure without a cell is evaluated as before."""
    out = ForceStressOutput(cls())(graph())
    assert torch.isfinite(out["energy"]).all()
    assert torch.isfinite(out["forces"]).all()


@pytest.mark.parametrize("cls", [PM7, GFN2])
def test_a_cell_without_pbc_is_molecular(cls):
    """A cell whose axes are all aperiodic carries no images, so it is accepted."""
    out = ForceStressOutput(cls())(graph(np.eye(3) * 12.0, pbc=[False, False, False]))
    assert torch.isfinite(out["energy"]).all()


def test_zero_cell_of_a_mixed_batch_is_not_periodic():
    """The zero cell a molecule gets in a batch that also holds cells does not trip the check."""
    batch = graph()
    batch.cell = torch.zeros(1, 3, 3, dtype=torch.float64)
    batch.pbc = torch.ones(1, 3, dtype=torch.bool)
    require_molecular(batch, "an NDDO model")


def test_one_periodic_structure_rejects_the_batch():
    """A batch is refused when any of its structures is periodic."""
    batch = collate([structure_to_graph(_structure(), 0.1), structure_to_graph(_structure(np.eye(3) * 12.0), 0.1)])
    with pytest.raises(ValueError, match="periodic cells are not supported"):
        require_molecular(batch, "an NDDO model")


def test_a_graph_without_a_cell_passes():
    """A structure with no cell at all is molecular."""
    require_molecular(graph(), "an NDDO model")
