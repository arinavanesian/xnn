"""Tests of the S22 and S66 dataset builders on a small GMTKN55-like cache."""
import numpy as np
import pytest

from xnn.common.data import load_dataset
from xnn.common.data.hub import gmtkn55, noncovalent

WATER = [("O", 0.0, 0.0, 0.0), ("H", 0.96, 0.0, 0.0), ("H", -0.24, 0.93, 0.0)]
AMMONIA = [("N", 0.0, 0.0, 0.0), ("H", 1.01, 0.0, 0.0), ("H", -0.34, 0.95, 0.0),
           ("H", -0.34, -0.47, 0.82)]


def _shift(atoms, dx):
    return [(s, x + dx, y, z) for s, x, y, z in atoms]


def _write(folder, atoms):
    folder.mkdir(parents=True)
    lines = [str(len(atoms)), ""] + [f"{s} {x:.6f} {y:.6f} {z:.6f}" for s, x, y, z in atoms]
    (folder / "struc.xyz").write_text("\n".join(lines) + "\n")


@pytest.fixture
def cache(tmp_path):
    """A GMTKN55 v2 cache holding two S22 dimers and one S66 dimer."""
    root = tmp_path / "gmtkn55" / "raw" / "v2"
    s22, s66 = root / "S22", root / "S66"
    _write(s22 / "01", WATER + _shift(WATER, 3.0))
    _write(s22 / "01a", _shift(WATER, 10.0))
    _write(s22 / "02", WATER + _shift(AMMONIA, 3.0))
    _write(s22 / "02a", AMMONIA)
    _write(s22 / "02b", WATER)
    (s22 / ".res").write_text("$tmer 01{,a}/$f    x -1 2    $w 4.989  0  1 h2o\n"
                              "$tmer 02{,a,b}/$f  x -1 1 1  $w 6.5    0  1 mixed\n")
    _write(s66 / "01", _shift(AMMONIA, 3.0) + WATER)
    _write(s66 / "01A", WATER)
    _write(s66 / "01B", AMMONIA)
    (s66 / ".res").write_text("$tmer 01{A,B,}/$f  x  1 1 -1 $w    4.991\n")
    (root / ".extracted").write_text(gmtkn55._VERSIONS["v2"][0] + "\n")
    return tmp_path


def test_s22_dimers(cache):
    """Dimers carry fragments, formula labels, indices and negative interaction energies."""
    d = load_dataset("s22", split="all", cache_dir=cache)
    assert [x["index"] for x in d] == [1, 2]
    assert d[0]["fragment"].tolist() == [0, 0, 0, 1, 1, 1] and d[0]["label"] == "H2O-H2O"
    assert d[0]["interaction_energy"] == pytest.approx(-4.989)
    # the first monomer of the database (NH3) is fragment 0, although water comes first
    assert d[1]["fragment"].tolist() == [1, 1, 1, 0, 0, 0, 0] and d[1]["label"] == "H3N-H2O"
    assert d[1]["atomic_numbers"].tolist() == [8, 1, 1, 7, 1, 1, 1]
    np.testing.assert_allclose(d[1]["pos"][3], [3.0, 0.0, 0.0])
    assert list(load_dataset("s22", cache_dir=cache)) == ["all"]


def test_s66_dimers(cache):
    """S66 reads its own folder; fragment 0 is the database's monomer A."""
    d = load_dataset("s66", split="all", cache_dir=cache)
    assert len(d) == 1 and d[0]["fragment"].tolist() == [1, 1, 1, 1, 0, 0, 0]
    assert d[0]["label"] == "H2O-H3N" and d[0]["interaction_energy"] == pytest.approx(-4.991)


def test_noncovalent_arguments(cache):
    """Unknown splits, versions and arguments are refused."""
    with pytest.raises(ValueError, match="one split"):
        load_dataset("s22", split="train", cache_dir=cache)
    with pytest.raises(ValueError, match="version"):
        load_dataset("s22", split="all", version="v3", cache_dir=cache)
    with pytest.raises(TypeError):
        load_dataset("s22", split="all", reference="revised", cache_dir=cache)


@pytest.mark.parametrize("res, match", [
    ("$tmer 01{,a}/$f    x 1 -2    $w 1.0\n", "not a dimer"),
    ("$tmer 01{,a}/$f    x -1 1    $w 1.0\n", "two monomers"),
    ("$tmer 02{,a}/$f    x -1 2    $w 1.0\n", "does not split"),
])
def test_noncovalent_bad_reactions(cache, res, match):
    """Reactions that are not dimer binding energies, or that do not fit the dimer, are refused."""
    (cache / "gmtkn55" / "raw" / "v2" / "S22" / ".res").write_text(res)
    with pytest.raises(ValueError, match=match):
        load_dataset("s22", split="all", cache_dir=cache)


def test_hill_formula():
    """Carbon and hydrogen come first when carbon is present, then the rest alphabetically."""
    assert noncovalent._hill(np.array([6, 1, 1, 1, 1, 8])) == "CH4O"
    assert noncovalent._hill(np.array([7, 1, 1, 1])) == "H3N"
    assert noncovalent._hill(np.array([17, 11])) == "ClNa"
