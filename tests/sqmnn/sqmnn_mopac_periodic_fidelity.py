"""Fidelity of the periodic NDDO methods (PM3, PM6, PM6-ORG, PM7) to the MOPAC program.

    XNN_MOPAC=/path/to/mopac python sqmnn_mopac_periodic_fidelity.py [PM3 PM6 PM6-ORG PM7] [case ...]

Every cell is evaluated by MOPAC with translation vectors (``Tv`` lines,
``1SCF PRECISE GRADIENTS``, tight SCF, the Gamma point) and by xnn in
float64. The heats of formation per cell (kcal/mol), the atom gradients and
the gradient rows of the translation vectors (kcal/mol/Angstrom) and the
atomic charges are compared. xnn's rows of the translation vectors follow
from its forces and stress (:func:`tv_gradients`). In a cell the gradients
MOPAC reports are not the derivative of its energy to the precision of the
comparison (:data:`FD_GRADIENTS`), so the gradients are compared with central
differences of MOPAC's heats of formation and the deviations from the
reported gradients are listed beside them. An argument that is not a method selects the cells whose name
contains it. MOPAC is an external oracle only. The last line printed is the
worst deviation of each quantity.

MOPAC counts some integrals of an atom with its own images twice, in its
Cartesian frame, so its energy of a cell changes when the crystal is rotated.
xnn counts them once. The comparisons take MOPAC's count
(:func:`mopac_own_count`) and hold for cells whose axes lie along x, y and z.

The argument ``references`` compares xnn with stored MOPAC heats of formation
of small cells instead (:func:`references`), one group per convention of
MOPAC's periodic sums, and needs no MOPAC run.
"""
from __future__ import annotations

import contextlib
import itertools
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

from xnn.common.data import collate, structure_to_graph
from xnn.common.data.elements import atomic_number
from xnn.common.models import ForceStressOutput
from xnn.sqmnn.common.constants import EV_TO_KCAL
from xnn.sqmnn.models import PM3, PM6, PM6ORG, PM7, periodic
from xnn.sqmnn.models.nddo import TIGHT_TOL_DENSITY, TIGHT_TOL_ENERGY

METHODS = {"PM3": PM3, "PM6": PM6, "PM6-ORG": PM6ORG, "PM7": PM7}
# the SCF converged as far as MOPAC's PRECISE SCFCRT=1.D-12 runs
TIGHT = {"tol_density": TIGHT_TOL_DENSITY, "tol_energy": TIGHT_TOL_ENERGY}
# methods whose reported MOPAC gradient deviates from the derivative of its energy in a cell (PM6 by 1e-4,
# PM3 by 5e-4, PM7 by 1e-2, PM6-ORG by more than 1 kcal/mol/Angstrom): the first atom's gradient and the first
# translation vector's row are checked by differences
FD_GRADIENTS = {"PM3", "PM6", "PM6-ORG", "PM7"}
# what MOPAC holds fixed in the gradient row of a translation vector: the "cartesian" or the "fractional"
# coordinates of the atoms
TV_ROWS_HOLD = "cartesian"

_WATER = np.array([[0.0, 0.0, 0.12], [0.0, 0.76, -0.47], [0.05, -0.75, -0.49]])
_WATER_DIMER = np.array([[-1.551007, -0.114520, 0.0], [-1.934259, 0.762503, 0.0], [-0.599677, 0.040712, 0.0],
                         [1.350625, 0.111469, 0.0], [1.680398, -0.373741, -0.758561],
                         [1.680398, -0.373741, 0.758561]])
_FORMAMIDE = np.array([[0.0, 0.42, 0.0], [1.2, 0.5, 0.02], [-0.72, -0.73, 0.0], [-0.55, 1.36, 0.01],
                       [-1.73, -0.69, 0.05], [-0.27, -1.63, -0.03]])


def _rotation(axis, angle: float) -> np.ndarray:
    """Rotation matrix about ``axis`` by ``angle`` (radian)."""
    u = np.asarray(axis, dtype=np.float64)
    u = u / np.linalg.norm(u)
    k = np.array([[0.0, -u[2], u[1]], [u[2], 0.0, -u[0]], [-u[1], u[0], 0.0]])
    return np.eye(3) + np.sin(angle) * k + (1.0 - np.cos(angle)) * (k @ k)


def _fcc_supercell(a: float, species, basis, n: int, rng, sigma: float):
    """``n x n x n`` primitive cells of a face-centred cubic crystal with a basis in fractional coordinates."""
    prim = 0.5 * a * np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]])
    symbols, xyz = [], []
    for shift in itertools.product(range(n), repeat=3):
        for s, f in zip(species, basis):
            symbols.append(s)
            xyz.append((np.array(shift) + np.array(f)) @ prim)
    return symbols, np.array(xyz) + sigma * rng.normal(size=(len(xyz), 3)), n * prim


def cells() -> list:
    """The periodic cases ``(name, symbols, xyz, cell, pbc)`` (Angstrom; the rows of ``cell`` are the lattice
    vectors, those of the aperiodic axes placeholders). Atoms are displaced a little so no symmetry hides a
    deviation, and the supercells have odd multiplicities so no two images of a pair are equally near."""
    rng = np.random.default_rng(7)
    out = []
    # molecular cells
    out.append(("water pair", ["O", "H", "H"] * 2, _WATER_DIMER + [4.0, 5.0, 5.5],
                np.array([[10.5, 0.0, 0.0], [1.2, 11.0, 0.0], [-0.8, 1.5, 11.5]]), (True, True, True)))
    stacked = _FORMAMIDE * [-1.0, -1.0, 1.0] + [0.4, 0.3, 3.4]
    out.append(("formamide pair", ["C", "O", "N", "H", "H", "H"] * 2,
                np.concatenate([_FORMAMIDE, stacked]) + [3.0, 4.0, 2.0],
                np.array([[11.0, 0.0, 0.0], [0.9, 10.2, 0.0], [0.5, -0.7, 10.6]]), (True, True, True)))
    out.append(("chloromethane and hydrogen sulfide", ["C", "Cl", "H", "H", "H", "S", "H", "H"],
                np.array([[0.0, 0.0, 0.0], [1.78, 0.0, 0.0], [-0.36, 1.03, 0.0], [-0.36, -0.515, 0.892],
                          [-0.36, -0.515, -0.892], [0.5, 4.0, 1.0], [1.84, 4.0, 1.0], [0.453, 5.339, 1.0]])
                + [2.0, 3.0, 4.0],
                np.array([[10.8, 0.0, 0.0], [-0.6, 11.4, 0.0], [0.7, 0.9, 10.2]]), (True, True, True)))
    # an ionic and a covalent crystal
    symbols, xyz, cell = _fcc_supercell(5.64, ("Na", "Cl"), ((0.0, 0.0, 0.0), (0.5, 0.5, 0.5)), 3, rng, 0.04)
    out.append(("sodium chloride", symbols, xyz, cell, (True, True, True)))
    symbols, xyz, cell = _fcc_supercell(5.431, ("Si", "Si"), ((0.0, 0.0, 0.0), (0.25, 0.25, 0.25)), 3, rng, 0.04)
    out.append(("silicon", symbols, xyz, cell, (True, True, True)))
    # a polymer (one periodic axis, along x) and a layer (two, in the xy plane): MOPAC leaves the electronic
    # state of a chain when its vector has a z component
    repeat = 2.0 * 1.54 * np.sin(np.radians(56.0))
    symbols, xyz = [], []
    for n in range(10):
        side = 1.0 if n % 2 == 0 else -1.0
        x = 0.5 * repeat * n
        symbols += ["C", "H", "H"]
        xyz += [[x, 0.4306 * side, 0.0], [x, 1.079 * side, 0.876], [x, 1.079 * side, -0.876]]
    xyz = np.array(xyz) + 0.03 * rng.normal(size=(30, 3))
    cell = np.array([[5.0 * repeat, 0.0, 0.0], [0.0, 20.0, 0.0], [0.0, 0.0, 20.0]])
    out.append(("polyethylene", symbols, xyz, cell, (True, False, False)))
    a = 2.504
    a1, a2 = np.array([a, 0.0, 0.0]), np.array([0.5 * a, 0.5 * np.sqrt(3.0) * a, 0.0])
    symbols, xyz = [], []
    for i, j in itertools.product(range(5), repeat=2):
        symbols += ["B", "N"]
        xyz += [i * a1 + j * a2, i * a1 + j * a2 + (a1 + a2) / 3.0]
    xyz = np.array(xyz) + 0.03 * rng.normal(size=(50, 3))
    cell = np.array([5.0 * a1, 5.0 * a2, [0.0, 0.0, 20.0]])
    out.append(("boron nitride layer", symbols, xyz, cell, (True, True, False)))
    # a dense cell, far smaller than the range of the lattice sums
    symbols, xyz = [], []
    for k in range(8):
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        xyz.append(_WATER @ q.T + 3.1 * np.array([k % 2, (k // 2) % 2, k // 4]) + 0.1 * rng.normal(size=3))
        symbols += ["O", "H", "H"]
    out.append(("dense water", symbols, np.concatenate(xyz), np.eye(3) * 6.2, (True, True, True)))
    return out


def run_mopac(symbols, xyz, tv, method, gradients=True, workdir=None):
    """Heat of formation, atom gradients, gradient rows of the translation vectors and charges from a MOPAC
    single point with the translation vectors ``tv`` ``(k, 3)``."""
    exe = os.environ["XNN_MOPAC"]
    kw = [method, "1SCF", "PRECISE", "SCFCRT=1.D-12", "AUX(PRECISION=9)", "GEO-OK", "LET"]
    if gradients:
        kw.append("GRADIENTS")
    lines = [" ".join(kw), "xnn fidelity", ""]
    lines += [f"{s:2s} {x:20.12f} 1 {y:20.12f} 1 {z:20.12f} 1" for s, (x, y, z) in zip(symbols, xyz)]
    lines += [f"Tv {x:20.12f} 1 {y:20.12f} 1 {z:20.12f} 1" for x, y, z in tv]
    work = Path(workdir or tempfile.mkdtemp())
    work.mkdir(parents=True, exist_ok=True)
    (work / "job.mop").write_text("\n".join(lines) + "\n")
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = str(Path(exe).resolve().parent.parent / "lib") + ":" + env.get("LD_LIBRARY_PATH", "")
    subprocess.run([exe, "job.mop"], cwd=work, env=env, capture_output=True, timeout=7200)
    aux = (work / "job.aux").read_text() if (work / "job.aux").exists() else ""

    def num(s):
        return float(s.replace("D", "E"))

    def block(key):
        m = re.search(key + r"\[\d+\]=\s*(.*?)(?=\n\s*[A-Z#])", aux, re.S)
        return np.array([num(v) for v in re.findall(r"[-+]?\d+\.\d+(?:[DE][-+]\d+)?", m.group(1))]) if m else None

    m = re.search(r"HEAT_OF_FORMATION:KCAL/MOL=([-+0-9.DE]+)", aux)
    out = {"hof": num(m.group(1)) if m else None, "charges": block("ATOM_CHARGES"), "gradients": None,
           "tv_gradients": None}
    g = block("GRADIENTS:KCAL/MOL/ANGSTROM")
    if g is not None and g.size == 3 * (len(symbols) + len(tv)):
        g = g.reshape(-1, 3)
        out["gradients"], out["tv_gradients"] = g[:len(symbols)], g[len(symbols):]
    return out


def tv_gradients(tv: np.ndarray, xyz: np.ndarray, gradients: np.ndarray, strain_derivative: np.ndarray,
                 hold: str = TV_ROWS_HOLD) -> np.ndarray:
    """Gradient rows of the translation vectors ``(k, 3)`` from the derivative of the energy with respect to a
    strain of atoms and cell, ``strain_derivative`` ``(3, 3)`` (the stress times the volume).

    A strain ``eps`` takes every atom and translation vector ``v`` to ``v + v @ eps``, so the strain derivative
    is ``xyz.T @ g + tv.T @ G`` with the atom gradients ``g`` and the rows ``G`` of the translation vectors at
    fixed Cartesian atoms (``hold="cartesian"``), or ``tv.T @ G`` alone with rows at fixed fractional
    coordinates (``hold="fractional"``). The rows are the least-squares solution, exact because the right-hand
    side lies in the span of the translation vectors.
    """
    rest = strain_derivative - xyz.T @ gradients if hold == "cartesian" else strain_derivative
    return np.linalg.pinv(tv.T) @ rest


def _mopac_own_integrals(W):
    """MOPAC's count of the integrals of atoms with their own images: those ``(mu nu|la si)`` of two different
    orbitals on each side twice."""
    off = 1.0 - torch.eye(W.shape[1], dtype=W.dtype, device=W.device)
    return (W + W.permute(0, 3, 4, 1, 2)) * (1.0 + off[:, :, None, None] * off[None, None, :, :])


@contextlib.contextmanager
def mopac_own_count():
    """xnn's real-space sums with MOPAC's count of the integrals of an atom with its own images."""
    saved = periodic._own_integrals
    periodic._own_integrals = _mopac_own_integrals
    try:
        yield
    finally:
        periodic._own_integrals = saved


def run_xnn(model, symbols, xyz, cell, pbc):
    """The same quantities from xnn (kcal/mol, kcal/mol/Angstrom, e)."""
    s = {"pos": torch.as_tensor(np.asarray(xyz, dtype=np.float64)),
         "atomic_numbers": np.array([atomic_number(v) for v in symbols]),
         "total_charge": 0.0, "spin_multiplicity": 1.0,
         "cell": torch.as_tensor(np.asarray(cell, dtype=np.float64)), "pbc": torch.as_tensor(np.asarray(pbc))}
    out = ForceStressOutput(model, compute_stress=True)(collate([structure_to_graph(s, model.cutoff)]))
    gradients = -out["forces"].detach().numpy() * EV_TO_KCAL
    volume = abs(float(np.linalg.det(cell)))
    strain = out["stress"][0].detach().numpy() * volume * EV_TO_KCAL
    return {"hof": float(out["heat_of_formation"][0]), "gradients": gradients,
            "tv_gradients": tv_gradients(np.asarray(cell)[np.asarray(pbc)], np.asarray(xyz), gradients, strain),
            "charges": out["charges"].detach().numpy()}


def _differences(symbols, xyz, tv, method):
    """Central differences of MOPAC's heat of formation: the gradient of the first atom and the row of the
    first translation vector (the atoms held as :data:`TV_ROWS_HOLD` says)."""
    def slope(move, h):
        e = []
        for sign in (1.0, -1.0):
            x, t = move(sign * h)
            e.append(run_mopac(symbols, x, t, method, gradients=False)["hof"])
        return (e[0] - e[1]) / (2.0 * h)

    frac = xyz @ np.linalg.pinv(tv)
    rest = xyz - frac @ tv
    atom, row = np.zeros(3), np.zeros(3)
    for c in range(3):
        def move_atom(d, c=c):
            x = xyz.copy()
            x[0, c] += d
            return x, tv

        def move_vector(d, c=c):
            t = tv.copy()
            t[0, c] += d
            return (xyz if TV_ROWS_HOLD == "cartesian" else frac @ t + rest), t

        atom[c] = slope(move_atom, 1e-4)
        row[c] = slope(move_vector, 1e-3)
    return atom, row


def compare(method: str, names=(), verbose: bool = True, differences=None, **options) -> dict:
    """Worst deviations of xnn from MOPAC over :func:`cells` for one method (``names`` selects cells by parts of
    their names, ``options`` go to the model). ``differences`` compares the gradients with central differences
    of MOPAC's energy (default: for the methods of :data:`FD_GRADIENTS`); the deviations from the gradients
    MOPAC reports are the ``reported_`` entries either way."""
    with mopac_own_count():
        return _compare(method, names, verbose, differences, **options)


def _compare(method, names, verbose, differences, **options) -> dict:
    model = METHODS[method](**TIGHT, **options)
    worst = {"hof": 0.0, "gradients": 0.0, "tv_gradients": 0.0, "charges": 0.0, "reported_gradients": 0.0,
             "reported_tv_gradients": 0.0}
    for name, symbols, xyz, cell, pbc in cells():
        if names and not any(part in name for part in names):
            continue
        if any(atomic_number(s) not in model.supported for s in symbols):
            continue
        xyz, cell = np.asarray(xyz, dtype=np.float64), np.asarray(cell, dtype=np.float64)
        tv = cell[np.asarray(pbc)]
        ref = run_mopac(symbols, xyz, tv, method)
        if ref["hof"] is None or ref["gradients"] is None:
            print(f"{method:8s} {name:34s} no MOPAC result", flush=True)
            continue
        ours = run_xnn(model, symbols, xyz, cell, pbc)
        dg = float(np.abs(ours["gradients"] - ref["gradients"]).max())
        dtv = float(np.abs(ours["tv_gradients"] - ref["tv_gradients"]).max())
        dev = {"hof": abs(ours["hof"] - ref["hof"]), "gradients": dg, "tv_gradients": dtv,
               "charges": float(np.abs(ours["charges"] - ref["charges"]).max()),
               "reported_gradients": dg, "reported_tv_gradients": dtv}
        if (method in FD_GRADIENTS) if differences is None else differences:
            atom, row = _differences(symbols, xyz, tv, method)
            dev["gradients"] = float(np.abs(ours["gradients"][0] - atom).max())
            dev["tv_gradients"] = float(np.abs(ours["tv_gradients"][0] - row).max())
        for k in worst:
            worst[k] = max(worst[k], dev[k])
        if verbose:
            print(f"{method:8s} {name:34s} {len(symbols):3d} atoms {len(tv)} Tv HoF {ours['hof']:14.5f} "
                  f"(MOPAC {ref['hof']:14.5f}) " + " ".join(f"d{k} {v:.1e}" for k, v in dev.items()), flush=True)
    return worst


_H2 = (["H", "H"], [[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])
_HF = (["F", "H"], [[0.0, 0.0, 0.0], [0.92, 0.0, 0.0]])
_N2 = (["N", "N"], [[0.0, -0.55, 0.0], [0.0, 0.55, 0.0]])
_WATER_X = (["O", "H", "H"], [[0.0, 0.0, 0.0], [0.9572, 0.0, 0.0], [-0.2399, 0.9267, 0.0]])
_CHAIN, _CELL = (True, False, False), (True, True, True)


def _box(a: float, b: float = 40.0, c: float = 40.0) -> np.ndarray:
    return np.diag([a, b, c])


#: Methane chains (one lattice vector) and cells (40 Angstrom across) with one, two and three molecules a given
#: spacing apart along x: the heat of formation of the cell minus that of the same atoms without a cell, by
#: method and spacing, for one, two, three molecules in a chain and one, two, three in a cell (kcal/mol).
_METHANE_SHIFTS = {
    "PM6-ORG": {
        4.0: (-5.59132295833, -0.41289506606, -0.60036216447, -5.86968011868, -0.96927284259, -1.43410313371),
        4.5: (-1.88723263768, -0.15745220549, -0.24145275654, -2.16446699320, -0.71164431243, -1.07253897562),
        5.0: (-0.66006303726, -0.06650603904, -0.11081597802, -0.93731860131, -0.62088992651, -0.94235513821),
        5.5: (-0.23706621835, -0.03051672763, -0.05601615468, -0.51551545929, -0.58737375495, -0.89129692215),
        6.0: (-0.08624352185, -0.01529261144, -0.03114185919, -0.36676760771, -0.57632875674, -0.87269567677),
        6.5: (-0.03098568442, -0.00770649110, -0.01783182382, -0.31301893296, -0.57176862104, -0.86392500417),
        7.0: (-0.01190283987, -0.00520432328, -0.01190018664, -0.29281348576, -0.56702414889, -0.85462992455),
        8.0: (-0.00162223600, -0.00197623604, -0.00514871908, -0.28214265406, -0.56301677057, -0.84670952061),
        10.0: (-0.00003170690, -0.00041414681, -0.00131717609, -0.28057130702, -0.56149334162, -0.84293596854),
    },
    "PM7": {
        4.0: (-5.79700007322, -0.40439107923, -0.39749773495, -5.79700007325, -0.40439107920, -0.39749773486),
        4.5: (-2.03260094035, -0.31467545052, -0.29292843108, -2.03260094036, -0.31467545053, -0.29292843101),
        5.0: (-0.77915374522, -0.20313003536, -0.17050306236, -0.77915374523, -0.20313003544, -0.17050306233),
        5.5: (-0.29818119814, -0.07362177548, -0.02972578867, -0.29818119815, -0.07362177543, -0.02972578863),
        6.0: (-0.10719407152, 0.00295751690, 0.04836465472, -0.10719407151, 0.00295751695, 0.04836465507),
        6.5: (-0.02860456323, 0.03722376683, 0.07922710997, -0.02860456323, 0.03722376679, 0.07922710986),
        7.0: (-0.01205903067, 0.02929340132, 0.06252399515, -0.01205903067, 0.02929340124, 0.06252399579),
        8.0: (-0.00119765975, 0.01564100424, 0.03165271435, -0.00119765974, 0.01564100420, 0.03165271438),
        10.0: (-0.00005187447, 0.00387853163, 0.00785210144, -0.00005187448, 0.00387853165, 0.00785210143),
    },
    "PM6": {
        4.0: (-4.18825472926, -0.10205165601, -0.12255332545, -4.18878791610, -0.10298098632, -0.12382629220),
        4.5: (-1.29856687198, -0.05368809319, -0.06164672222, -1.29227605270, -0.04113078869, -0.04277441297),
        5.0: (-0.41516282875, -0.01965678692, -0.02026694051, -0.41301686828, -0.01533381389, -0.01377399345),
        5.5: (-0.15011540574, -0.02965350796, -0.03945891565, -0.13634196435, -0.00212180492, 0.00184020228),
        6.0: (-0.05412212804, -0.01375278797, -0.01762613419, -0.04897109841, -0.00345456141, -0.00217853173),
        6.5: (-0.01911167747, -0.00373958477, -0.00369457382, -0.01788887654, -0.00129255693, -0.00002399203),
        7.0: (-0.00787304503, -0.00249665789, -0.00246270559, -0.00684146363, -0.00043305999, 0.00063269709),
        8.0: (0.00192702068, 0.00637448121, 0.01020879715, -0.00071188993, 0.00109685073, 0.00229235154),
        10.0: (-0.00037852352, -0.00033567020, -0.00027033023, -0.00002540376, 0.00037056947, 0.00078902951),
    },
}


def _methane(n: int, spacing: float):
    """``n`` methane molecules (C-H 1.09 Angstrom) ``spacing`` apart along x."""
    h = 1.09 / np.sqrt(3.0)
    one = np.array([[0.0, 0.0, 0.0], [h, h, h], [h, -h, -h], [-h, h, -h], [-h, -h, h]])
    return ["C", "H", "H", "H", "H"] * n, np.concatenate([one + np.array([k * spacing, 0.0, 0.0]) for k in range(n)])


#: Chains of water molecules (one O-H along x, towards the next oxygen) and of hydrogen molecules across x, with
#: one, two and three molecules per cell a given spacing apart: the heats of formation of the cells (kcal/mol)
#: by method and spacing. With one molecule per cell the neighbours are its own images.
_WATER_CHAINS = {
    "PM3": {2.8: (-60.9804986042418, -102.627396042573, -160.74160340842),
            3.0: (-58.7788380457814, -103.169711951186, -158.5492657213),
            4.0: (-56.0922737789297, -107.053070927381, -160.704644810499)},
    "PM6": {2.8: (-16.3450798245558, -102.194533634278, -160.81112138262),
            3.0: (-28.9697052624279, -106.863113677073, -163.918468117918),
            4.0: (-51.6386430847451, -109.090327397776, -163.692524693008)},
    "PM6-ORG": {2.8: (-16.5827577711279, -100.413664061431, -160.254599646032),
                3.0: (-30.1029156434442, -108.862600080891, -168.211115757702),
                4.0: (-52.6070375617846, -112.197668867329, -168.476637579141)},
    "PM7": {2.8: (-25.8317585606792, -111.03974735737, -172.907364408471),
            3.0: (-37.0609261520185, -114.782304804325, -175.186305756197),
            4.0: (-56.0303543312766, -117.374184991968, -176.107756639467)},
}
_HYDROGEN_CHAINS = {
    "PM6": {2.2: (-136.724898209093, -51.0135253899043, -71.0242669008744),
            2.6: (-81.34377435558, -50.8890285532384, -75.2346019482793),
            3.0: (-52.6431359263813, -50.8379982021588, -76.0465745157155)},
    "PM6-ORG": {2.2: (-174.898762570419, -83.6112722284372, -117.681606528179),
                2.6: (-109.242824398844, -80.8982770127041, -120.036925236746),
                3.0: (-74.4366997034492, -79.8342467930258, -119.623143759083)},
}


def _legs(center, axis, length: float, angles, cosine: float = 1.0 / 3.0) -> list:
    """Positions ``length`` from ``center`` in directions with the component ``cosine`` along ``axis`` and the
    azimuths ``angles`` (degrees) around it."""
    u = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    w = np.cross(u, [0.0, 0.0, 1.0]) if abs(u[2]) < 0.9 else np.cross(u, [1.0, 0.0, 0.0])
    w = w / np.linalg.norm(w)
    v = np.cross(u, w)
    sine = np.sqrt(1.0 - cosine ** 2)
    return [np.asarray(center) + length * (cosine * u + sine * (np.cos(np.radians(t)) * w + np.sin(np.radians(t)) * v))
            for t in angles]


def _bonded_groups() -> list:
    """Molecules with the terms that read bonds, in a chain of 25 Angstrom: acetylene, silanol bent to 105 degrees
    and dimethylamine with a planar nitrogen whole inside the cell; formamide twisted by 30 degrees, two methanes
    and the water dimer with one atom moved by the lattice vector, which leaves the crystal unchanged."""
    tv, chain = np.array([25.0, 0.0, 0.0]), _box(25.0)
    out = [("acetylene, chain 25", ["C", "C", "H", "H"],
            np.array([[-0.6, 0.0, 0.0], [0.6, 0.0, 0.0], [-1.66, 0.0, 0.0], [1.66, 0.0, 0.0]]), chain, _CHAIN, "hof",
            {"PM3": 50.8410777671052, "PM6": 57.175129123, "PM6-ORG": 59.3652440827746, "PM7": 57.8110517080395})]
    t = np.radians(75.0)
    xyz = [np.zeros(3), np.array([1.65, 0.0, 0.0]), np.array([1.65 + 0.96 * np.cos(t), 0.96 * np.sin(t), 0.0])]
    xyz += _legs(np.zeros(3), [-1.0, 0.0, 0.0], 1.48, (60.0, 180.0, 300.0))
    out.append(("silanol, chain 25", ["Si", "O", "H", "H", "H", "H"], np.array(xyz), chain, _CHAIN, "hof",
                {"PM6": -60.1502553189694, "PM7": -64.4238167779458}))
    ligands = [np.array([np.cos(np.radians(a)), np.sin(np.radians(a)), 0.0]) for a in (0.0, 120.0, 240.0)]
    symbols, xyz = ["N", "H", "C", "C"], [np.zeros(3), 1.01 * ligands[0], 1.45 * ligands[1], 1.45 * ligands[2]]
    for k in (1, 2):
        symbols += ["H"] * 3
        xyz += _legs(1.45 * ligands[k], ligands[k], 1.09, (90.0, 210.0, 330.0))
    out.append(("planar dimethylamine, chain 25", symbols, np.array(xyz), chain, _CHAIN, "hof",
                {"PM6": 7.09701231895815, "PM7": 4.69929012911234}))
    c, s = 0.8747 * np.cos(np.radians(30.0)), 0.8747 * np.sin(np.radians(30.0))
    xyz = np.array([[0.0, 0.0, 0.0], [-0.61, 1.0566, 0.0], [1.36, 0.0, 0.0], [-0.55, -0.9526, 0.0],
                    [1.865, c, s], [1.865, -c, -s]])
    xyz[2] += tv
    out.append(("twisted formamide, nitrogen moved, chain 25", ["C", "O", "N", "H", "H", "H"], xyz, chain, _CHAIN,
                "hof", {"PM3": -32.1225827922917, "PM6": -33.8357423579073, "PM6-ORG": -36.3710670396522,
                        "PM7": -37.7016525410581}))
    h = 1.09 / np.sqrt(3.0)
    one = np.array([[0.0, 0.0, 0.0], [h, h, h], [h, -h, -h], [-h, h, -h], [-h, -h, h]])
    xyz = np.concatenate([one, one + np.array([0.0, 4.5, 0.0])])
    xyz[1] += tv
    out.append(("methane pair, one hydrogen moved, chain 25", ["C", "H", "H", "H", "H"] * 2, xyz, chain, _CHAIN,
                "hof", {"PM6": -24.5429839731323, "PM6-ORG": -29.6510134438468, "PM7": -29.080439908661}))
    xyz = _WATER_DIMER.copy()
    xyz[2] += tv
    out.append(("water dimer, bridging hydrogen moved, chain 25", ["O", "H", "H", "O", "H", "H"], xyz, chain,
                _CHAIN, "hof", {"PM6": -112.330165223553, "PM6-ORG": -114.802008554914, "PM7": -120.482368627767}))
    return out


def references() -> list:
    """MOPAC results for small cells, one group per convention of its periodic sums:
    ``(name, symbols, xyz, cell, pbc, kind, values)`` with ``values`` by method in kcal/mol. ``kind`` is
    ``"hof"``, the heat of formation of the cell, or ``"shift"``, the heat of formation of the cell minus that
    of the same atoms without a cell. Chains lie along x.

    The hydrogen chains test the image sets of exchange (nearest image) and resonance (every image); the
    nitrogen chains the terms of an atom with its own images; the water chains and cells the Coulomb terms
    within and beyond 17 Angstrom; the pairs in cells of 100 Angstrom the pair functions that exist only in
    cells (three lattice vectors for PM3, PM6 and PM6-ORG, the dispersion of PM7) and the step to point
    charges at 17 Angstrom. The argon chains and the methane chains and cells test the pair terms beyond the
    NDDO part: the PM7 dispersion (every image of a pair of different atoms within 6.5 Angstrom with its
    switch, none of an atom with its own images) and the D3 term of PM6-ORG (the nearest image of each pair of
    atoms, once); PM6 has neither and shows the NDDO part alone. The chains of water and of hydrogen molecules
    test the hydrogen-bond terms and the H-H repulsion with nearest images, at a tie and with own images (PM6
    and PM3 show the NDDO part alone), and :func:`_bonded_groups` the terms that read bonds."""
    out = [
        ("hydrogen chain 6", *_H2, _box(6.0), _CHAIN, "hof", {"PM3": -13.9631156141739, "PM7": -31.8885068924695}),
        ("hydrogen chain 12", *_H2, _box(12.0), _CHAIN, "hof", {"PM3": -12.7112063290147, "PM7": -31.7484152476918}),
        ("hydrogen cube 6", *_H2, _box(6.0, 6.0, 6.0), _CELL, "hof",
         {"PM3": -15.8811214545946, "PM7": -32.0462554425479}),
        ("hydrogen fluoride chain 6", *_HF, _box(6.0), _CHAIN, "hof",
         {"PM3": -62.9302791786158, "PM7": -61.8838116018815}),
        ("hydrogen fluoride chain 12", *_HF, _box(12.0), _CHAIN, "hof",
         {"PM3": -62.5388164690557, "PM7": -61.6033690800159}),
        ("hydrogen fluoride cube 14", *_HF, _box(14.0, 14.0, 14.0), _CELL, "hof", {"PM7": -61.585053486}),
        ("nitrogen across the chain 10", *_N2, _box(10.0), _CHAIN, "hof",
         {"PM3": 17.6146402820714, "PM6": 41.1437390790034}),
        ("nitrogen along the chain 10", ["N", "N"], [[-0.55, 0.0, 0.0], [0.55, 0.0, 0.0]], _box(10.0), _CHAIN,
         "hof", {"PM3": 17.4585215496}),
        ("three nitrogen molecules, chain 30", ["N", "N"] * 3,
         [[x, y, 0.0] for x in (0.0, 10.0, 20.0) for y in (-0.55, 0.55)], _box(30.0), _CHAIN, "hof",
         {"PM3": 52.6810300585094, "PM6": 123.280427975729}),
    ]
    chains = {6.0: (-53.519215936, -54.265684688, -57.901287859), 7.5: (-53.292444681, -54.240550757, -57.826171482),
              9.0: (-53.260467072, -54.230385682, -57.811148437), 12.0: (-53.249298768, -54.212902355, -57.798098166),
              16.0: (-53.245168937, -54.203740676, -57.792766531)}
    cells3 = {6.0: (-53.541792430, -54.279408944), 7.5: (-53.307033507, -54.250887893),
              9.0: (-53.268137444, -54.233394115), 12.0: (-53.250412796, -54.213345242),
              16.0: (-53.245277781, -54.205790877)}
    for a, (pm3, pm6, pm7) in chains.items():
        out.append((f"water chain {a:g}", *_WATER_X, _box(a), _CHAIN, "hof", {"PM3": pm3, "PM6": pm6, "PM7": pm7}))
        out.append((f"water cell {a:g} x 40 x 40", *_WATER_X, _box(a), _CELL, "hof",
                    {"PM3": cells3[a][0], "PM6": cells3[a][1], "PM7": pm7}))
    big = _box(100.0, 100.0, 100.0)
    out += [
        ("neon pair 4.0, cell 100", ["Ne", "Ne"], [[0.0, 0.0, 0.0], [4.0, 0.0, 0.0]], big, _CELL, "shift",
         {"PM3": -0.0007881401252, "PM6": 0.00004880494453}),
        ("hydrogen pair 4.0, cell 100", ["H", "H"], [[0.0, 0.0, 0.0], [4.0, 0.0, 0.0]], big, _CELL, "shift",
         {"PM3": -0.029062334266}),
        ("hydrogen pair 5.0, cell 100", ["H", "H"], [[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]], big, _CELL, "shift",
         {"PM6": -0.060961245234}),
        ("potassium chloride 8.0, cell 100", ["K", "Cl"], [[0.0, 0.0, 0.0], [8.0, 0.0, 0.0]], big, _CELL, "shift",
         {"PM3": -0.39796846789, "PM6": -1.08748248717}),
        ("potassium chloride 20.0, chain 100", ["K", "Cl"], [[0.0, 0.0, 0.0], [20.0, 0.0, 0.0]], big, _CHAIN, "shift",
         {"PM6": -0.45117774700, "PM7": -0.29242401367}),
        ("neon pair 6.0, chain 100", ["Ne", "Ne"], [[0.0, 0.0, 0.0], [6.0, 0.0, 0.0]], big, _CHAIN, "shift",
         {"PM7": 0.00410436930724}),
        ("argon pair 5.5, chain 100", ["Ar", "Ar"], [[0.0, 0.0, 0.0], [0.0, 5.5, 0.0]], big, _CHAIN, "shift",
         {"PM7": 0.02563547900536}),
        ("hydrogen, cell 100", *_H2, big, _CELL, "shift", {"PM6-ORG": -0.02416648198890}),
        ("nitrogen, cell 100", *_N2, big, _CELL, "shift", {"PM6-ORG": -0.26067575759050}),
        ("hydrogen fluoride, cell 100", *_HF, big, _CELL, "shift", {"PM6-ORG": -0.05557618757660}),
        ("water, cell 100", *_WATER_X, big, _CELL, "shift", {"PM6-ORG": -0.12584536981100}),
        ("carbon monoxide, cell 100", ["C", "O"], [[0.0, 0.0, 0.0], [1.13, 0.0, 0.0]], big, _CELL, "shift",
         {"PM6-ORG": -0.19929560237690}),
    ]
    out += [
        ("argon chain 4", ["Ar"], [[0.0, 0.0, 0.0]], _box(4.0), _CHAIN, "shift", {"PM7": 0.0322182523023}),
        ("argon chain 5", ["Ar"], [[0.0, 0.0, 0.0]], _box(5.0), _CHAIN, "shift", {"PM7": -0.000125019703773}),
        ("argon chain 6", ["Ar"], [[0.0, 0.0, 0.0]], _box(6.0), _CHAIN, "shift", {"PM7": -0.0000120379572763}),
        ("two argon atoms, chain 6", ["Ar", "Ar"], [[0.0, 0.0, 0.0], [2.22, 0.0, 0.0]], _box(6.0), _CHAIN, "shift",
         {"PM7": 0.0894274707407}),
        ("two argon atoms, chain 10", ["Ar", "Ar"], [[0.0, 0.0, 0.0], [3.7, 0.0, 0.0]], _box(10.0), _CHAIN, "shift",
         {"PM7": -0.0012574458360}),
        ("two argon atoms, chain 14", ["Ar", "Ar"], [[0.0, 0.0, 0.0], [5.18, 0.0, 0.0]], _box(14.0), _CHAIN, "shift",
         {"PM7": 0.0159907761936}),
        ("argon pair 6.0, chain 100", ["Ar", "Ar"], [[0.0, 0.0, 0.0], [0.0, 6.0, 0.0]], big, _CHAIN, "shift",
         {"PM7": 0.0335214941515}),
        ("argon pair 6.4, chain 100", ["Ar", "Ar"], [[0.0, 0.0, 0.0], [0.0, 6.4, 0.0]], big, _CHAIN, "shift",
         {"PM7": 0.0291359442635}),
        ("argon pair 7.0, chain 100", ["Ar", "Ar"], [[0.0, 0.0, 0.0], [0.0, 7.0, 0.0]], big, _CHAIN, "shift",
         {"PM7": 0.0172267805519}),
    ]
    spacings = sorted(_METHANE_SHIFTS["PM7"])
    for a in spacings:
        for n in (1, 2, 3):
            symbols, xyz = _methane(n, a)
            for column, (label, pbc) in enumerate((("chain", _CHAIN), ("cell", _CELL))):
                values = {method: rows[a][3 * column + n - 1] for method, rows in _METHANE_SHIFTS.items()}
                out.append((f"{n} methane, spacing {a:g}, {label}", symbols, xyz, _box(n * a), pbc, "shift", values))
    for a, shift in ((5.0, 0.198009850664), (6.0, 0.0354363545302), (8.0, 1.3052895e-06)):
        out.append((f"nitrogen across the chain {a:g}", *_N2, _box(a), _CHAIN, "shift", {"PM6-ORG": shift}))
    across = np.array([[0.0, -0.37, 0.0], [0.0, 0.37, 0.0]])
    for label, symbols, one, table in (("water, hydrogen-bonded chain", _WATER_X[0], np.array(_WATER_X[1]),
                                        _WATER_CHAINS),
                                       ("hydrogen across the chain", ["H", "H"], across, _HYDROGEN_CHAINS)):
        for a in sorted(table["PM6"]):
            for n in (1, 2, 3):
                xyz = np.concatenate([one + np.array([k * a, 0.0, 0.0]) for k in range(n)])
                values = {method: rows[a][n - 1] for method, rows in table.items()}
                out.append((f"{n} {label}, spacing {a:g}", list(symbols) * n, xyz, _box(n * a), _CHAIN, "hof",
                            values))
    out += _bonded_groups()
    return out


def _xnn_hof(model, symbols, xyz, cell=None, pbc=None) -> float:
    """xnn's heat of formation (kcal/mol) of a cell, or of the atoms alone without ``cell``."""
    s = {"pos": torch.as_tensor(np.asarray(xyz, dtype=np.float64)),
         "atomic_numbers": np.array([atomic_number(v) for v in symbols]),
         "total_charge": 0.0, "spin_multiplicity": 1.0}
    if cell is not None:
        s["cell"], s["pbc"] = torch.as_tensor(np.asarray(cell, dtype=np.float64)), torch.as_tensor(np.asarray(pbc))
    out = ForceStressOutput(model, compute_forces=False)(collate([structure_to_graph(s, model.cutoff)]))
    return float(out["heat_of_formation"][0])


def check_references(method: str, names=(), verbose: bool = True, **options) -> float:
    """Worst deviation (kcal/mol) of xnn from the stored MOPAC results of :func:`references` for one method,
    without a MOPAC run (``names`` selects cells by parts of their names, ``options`` go to the model)."""
    with mopac_own_count():
        return _check_references(method, names, verbose, **options)


def _check_references(method, names, verbose, **options) -> float:
    model = METHODS[method](**TIGHT, **options)
    worst = 0.0
    for name, symbols, xyz, cell, pbc, kind, values in references():
        if method not in values or (names and not any(part in name for part in names)):
            continue
        if any(atomic_number(s) not in model.supported for s in symbols):
            continue
        ours = _xnn_hof(model, symbols, xyz, cell, pbc)
        if kind == "shift":
            ours -= _xnn_hof(model, symbols, xyz)
        worst = max(worst, abs(ours - values[method]))
        if verbose:
            print(f"{method:8s} {name:36s} {kind:5s} {ours:16.9f} (MOPAC {values[method]:16.9f}) "
                  f"d {abs(ours - values[method]):.1e}", flush=True)
    return worst


if __name__ == "__main__":
    torch.set_default_dtype(torch.float64)
    chosen = [a for a in sys.argv[1:] if a in METHODS] or list(METHODS)
    parts = [a for a in sys.argv[1:] if a not in METHODS and a != "references"]
    for method in chosen:
        if "references" in sys.argv[1:]:
            print(method, "worst reference deviation", check_references(method, parts))
        else:
            print(method, "worst", compare(method, parts))
