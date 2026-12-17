"""PM6-ML of xnn against TorchMD-Net (the correction) and the MOPAC-ML program (the whole method).

:func:`compare`: the checkpoint is read by TorchMD-Net (``load_model``, its inputs are the atom
types of :data:`~xnn.hybnn.models.pm6ml.ATOM_TYPES`) and by
:func:`~xnn.hybnn.models.pm6ml.correction_from_checkpoint`; energies (kJ/mol) and forces of both
are compared in the requested dtype, on molecules and on periodic cells (:data:`CELLS`, given to
TorchMD-Net as its box).

:func:`compare_mopac_ml`: the MOPAC-ML program (``XNN_MOPAC_ML`` names its executable) runs as an
external program on :data:`MOLECULES` at a tight SCF convergence; its heats of formation and
gradients are compared with xnn's, whose correction runs in float32 as the program's does.

usage: python pm6ml_fidelity.py CHECKPOINT [float64|float32]
"""
import os
import re
import subprocess
import sys
import tempfile

import numpy as np
import torch

from xnn.common.data import structure_to_graph
from xnn.hybnn.models.pm6ml import ATOM_TYPES, KJ_MOL_TO_EV, PM6ML, correction_from_checkpoint
from xnn.sqmnn.common.constants import EV_TO_KCAL
from xnn.sqmnn.models import PM6
from xnn.sqmnn.models.nddo import TIGHT_TOL_DENSITY, TIGHT_TOL_ENERGY

#: Molecules covering every element of the published correction, positions in Angstrom.
STRUCTURES = {
    "water": ([8, 1, 1], [[0.0, 0.0, 0.117], [0.0, 0.757, -0.469], [0.0, -0.757, -0.469]]),
    "methylamine": ([6, 7, 1, 1, 1, 1, 1], [[0.0, 0.0, 0.0], [1.47, 0.0, 0.0], [-0.36, 1.03, 0.0],
                                            [-0.36, -0.51, 0.89], [-0.36, -0.51, -0.89], [1.80, 0.95, 0.05],
                                            [1.82, -0.48, 0.83]]),
    "halides": ([6, 9, 17, 35, 53], [[0.0, 0.0, 0.0], [1.35, 0.0, 0.0], [-0.6, 1.6, 0.0], [-0.65, -0.95, 1.6],
                                     [-0.7, -1.1, -2.0]]),
    "thiophosphate": ([15, 16, 8, 8, 8, 1], [[0.0, 0.0, 0.0], [1.95, 0.0, 0.0], [-0.6, 1.4, 0.1],
                                             [-0.6, -0.7, 1.2], [-0.6, -0.7, -1.2], [-1.5, 1.5, 0.2]]),
    "ions": ([3, 11, 19, 12, 20, 8, 1, 1], [[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [0.0, 4.2, 0.0],
                                            [0.0, 0.0, 4.1], [3.9, 3.9, 0.0], [2.0, 2.0, 2.0],
                                            [2.6, 2.4, 2.6], [1.4, 2.6, 1.5]]),
}


def _cell_atoms(cell, n, seed):
    """``n`` atoms of the covered elements spread over ``cell`` (rows are lattice vectors), at least 0.95
    Angstrom from each other and from every periodic image."""
    rng = np.random.default_rng(seed)
    cell = np.asarray(cell, dtype=float)
    shifts = np.array([[i, j, k] for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)]) @ cell
    pos = []
    while len(pos) < n:
        x = rng.uniform(0.0, 1.0, 3) @ cell
        if all(np.linalg.norm(x - p + shifts, axis=1).min() > 0.95 for p in pos):
            pos.append(x)
    z = rng.choice([1, 1, 1, 6, 7, 8, 9, 16, 17, 11], size=n)
    return [int(a) for a in z], np.array(pos)


#: Periodic cells in the reduced form TorchMD-Net takes, every width at least twice the cutoff: atomic numbers,
#: positions and lattice vectors (rows, Angstrom).
CELLS = {
    "cubic cell": (*_cell_atoms(np.diag([10.2, 10.2, 10.2]), 14, 1), np.diag([10.2, 10.2, 10.2])),
    "skewed cell": (*_cell_atoms([[10.4, 0.0, 0.0], [1.1, 10.6, 0.0], [-0.9, 1.3, 10.8]], 14, 2),
                    np.array([[10.4, 0.0, 0.0], [1.1, 10.6, 0.0], [-0.9, 1.3, 10.8]])),
}


#: Molecules for the whole method: atomic numbers, positions (Angstrom), charge and spin multiplicity. Every
#: element of the published correction appears; formamide carries MOPAC's peptide molecular-mechanics term.
MOLECULES = {
    "water": ([8, 1, 1], [[0.0, 0.0, 0.117], [0.0, 0.757, -0.469], [0.0, -0.757, -0.469]], 0, 1),
    "ammonium": ([7, 1, 1, 1, 1], [[0.0, 0.0, 0.0], [0.59, 0.59, 0.59], [-0.59, -0.59, 0.59], [-0.59, 0.59, -0.59],
                                   [0.59, -0.59, -0.59]], 1, 1),
    "formamide": ([6, 8, 7, 1, 1, 1], [[0.0, 0.0, 0.0], [0.0, 1.22, 0.0], [1.15, -0.68, 0.0], [-0.94, -0.56, 0.0],
                                       [2.04, -0.2, 0.0], [1.15, -1.69, 0.0]], 0, 1),
    "acetate": ([6, 6, 8, 8, 1, 1, 1], [[0.0, 0.0, 0.0], [1.52, 0.0, 0.0], [2.15, 1.1, 0.0], [2.15, -1.1, 0.0],
                                        [-0.38, 1.02, 0.0], [-0.38, -0.51, 0.88], [-0.38, -0.51, -0.88]], -1, 1),
    "methyl radical": ([6, 1, 1, 1], [[0.0, 0.0, 0.0], [1.08, 0.0, 0.0], [-0.54, 0.935, 0.0],
                                      [-0.54, -0.935, 0.0]], 0, 2),
    "bromomethane": ([6, 35, 1, 1, 1], [[0.0, 0.0, 0.0], [0.0, 0.0, 1.94], [1.03, 0.0, -0.36], [-0.51, 0.89, -0.36],
                                        [-0.51, -0.89, -0.36]], 0, 1),
    "iodomethane": ([6, 53, 1, 1, 1], [[0.0, 0.0, 0.0], [0.0, 0.0, 2.14], [1.03, 0.0, -0.36], [-0.51, 0.89, -0.36],
                                       [-0.51, -0.89, -0.36]], 0, 1),
    "phosphorus trifluoride": ([15, 9, 9, 9], [[0.0, 0.0, 0.0], [1.5, 0.0, -0.45], [-0.75, 1.3, -0.45],
                                               [-0.75, -1.3, -0.45]], 0, 1),
    "hydrogen sulfide": ([16, 1, 1], [[0.0, 0.0, 0.0], [1.34, 0.0, 0.0], [-0.05, 1.34, 0.0]], 0, 1),
    "chloride-water": ([17, 8, 1, 1], [[3.1, 0.0, 0.0], [0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]], -1, 1),
}
for _symbol, _z, _q, _r in (("Li", 3, 1, 1.9), ("Na", 11, 1, 2.25), ("K", 19, 1, 2.7), ("Mg", 12, 2, 2.0),
                            ("Ca", 20, 2, 2.35)):
    MOLECULES[f"{_symbol}-water"] = ([8, 1, 1, _z], [[0.0, 0.0, 0.0], [0.0, 0.76, 0.59], [0.0, -0.76, 0.59],
                                                     [0.0, 0.0, -_r]], _q, 1)
SYMBOLS = {1: "H", 3: "Li", 6: "C", 7: "N", 8: "O", 9: "F", 11: "Na", 12: "Mg", 15: "P", 16: "S", 17: "Cl", 19: "K",
           20: "Ca", 35: "Br", 53: "I"}
#: MOPAC-ML's keywords: one SCF with gradients at a tight convergence.
KEYWORDS = "PM6 MLCORR 1SCF GRADIENTS PRECISE SCFCRT=1.D-12 GEO-OK THREADS=1 AUX(PRECISION=9)"


def displaced(pos, seed=0):
    """``pos`` moved off any symmetric point by a fixed displacement of up to 0.02 Angstrom."""
    pos = np.asarray(pos, dtype=float)
    return pos + 0.02 * np.sin(np.arange(pos.size) + seed).reshape(pos.shape)


def mopac_ml(executable, z, pos, charge, multiplicity, nomm=False):
    """Heat of formation (kcal/mol) and gradients (kcal/mol/Angstrom) of the MOPAC-ML program."""
    spin = " UHF DOUBLET" if multiplicity == 2 else ""
    keywords = f"{KEYWORDS} CHARGE={charge}{spin}{' NOMM' if nomm else ''}"
    geometry = "\n".join(f"{SYMBOLS[int(a)]:2s} {x:18.12f} {y:18.12f} {w:18.12f}" for a, (x, y, w) in zip(z, pos))
    with tempfile.TemporaryDirectory() as work:
        with open(os.path.join(work, "mopac.in"), "w") as f:
            f.write(f"{keywords}\n\n\n{geometry}\n")
        subprocess.run([str(executable), "mopac.in"], cwd=work, capture_output=True, text=True, check=True)
        with open(os.path.join(work, "mopac.in.aux"), errors="replace") as f:
            text = f.read()
    hof = float(re.search(r"HEAT_OF_FORMATION:KCAL/MOL=\s*(\S+)", text).group(1).replace("D", "E"))
    block = re.search(r"GRADIENTS:KCAL/MOL/ANGSTROM\[(\d+)\]=\s*(.*?)(?=\n\s*[A-Z_]+[:\[=])", text, re.S)
    grad = np.array([float(v.replace("D", "E")) for v in block.group(2).split()][:int(block.group(1))])
    return hof, grad.reshape(-1, 3)


def compare_mopac_ml(executable, checkpoint, nomm=False):
    """Per molecule: MOPAC-ML's heat of formation and xnn's largest differences in it (kcal/mol) and in the
    gradients (kcal/mol/Angstrom). ``nomm`` leaves out MOPAC's peptide term (xnn: ``corrections=False``)."""
    pm6 = PM6(reuse_density=False, corrections=not nomm, tol_density=TIGHT_TOL_DENSITY, tol_energy=TIGHT_TOL_ENERGY)
    model = PM6ML(correction_from_checkpoint(checkpoint), pm6, correction_scale=KJ_MOL_TO_EV).float().eval()
    rows = {}
    for name, (z, pos, charge, multiplicity) in MOLECULES.items():
        pos = displaced(pos)
        hof, grad = mopac_ml(executable, z, pos, charge, multiplicity, nomm)
        graph = structure_to_graph({"pos": torch.tensor(pos), "atomic_numbers": np.asarray(z),
                                    "total_charge": float(charge), "spin_multiplicity": float(multiplicity)},
                                   model.cutoff)
        graph.compute_dtype = torch.float32
        graph.pos.requires_grad_(True)
        out = model(graph)
        (g,) = torch.autograd.grad(out["energy"].sum(), graph.pos)
        rows[name] = (hof, float(out["heat_of_formation"].sum()) - hof,
                      float(np.abs(g.detach().double().numpy() * EV_TO_KCAL - grad).max()))
    return rows


def upstream(path, dtype):
    """TorchMD-Net's model of the checkpoint (energies in kJ/mol and forces)."""
    from torchmdnet.models.model import load_model
    return load_model(str(path), derivative=True).to(dtype).eval()


def compare(path, dtype=torch.float64):
    """Largest relative energy and force differences, xnn against TorchMD-Net, per structure."""
    ref = upstream(path, dtype)
    model = correction_from_checkpoint(path).to(dtype)
    rows = {}
    cases = [(name, z, pos, None) for name, (z, pos) in STRUCTURES.items()]
    cases += [(name, z, pos, cell) for name, (z, pos, cell) in CELLS.items()]
    for name, z, pos, cell in cases:
        p = torch.tensor(np.asarray(pos), dtype=dtype)
        types = torch.tensor([ATOM_TYPES[int(a)] for a in z])
        structure = {"pos": p, "atomic_numbers": np.asarray(z)}
        box = None
        if cell is not None:
            box = torch.tensor(cell, dtype=dtype)
            structure.update(cell=box, pbc=torch.tensor([True, True, True]))
        e_ref, f_ref = ref(types, p.clone().requires_grad_(True), torch.zeros(len(z), dtype=torch.long), box=box)
        graph = structure_to_graph(structure, model.cutoff)
        graph.pos.requires_grad_(True)
        e = model(graph)["energy"].sum()
        (g,) = torch.autograd.grad(e, graph.pos)
        e_kj = e.detach().double()
        f_kj = -g.detach().double()
        rows[name] = (float(abs(e_kj - e_ref.double().sum()) / abs(e_ref.double().sum())),
                      float((f_kj - f_ref.double()).abs().max() / f_ref.double().abs().max()))
    return rows


def main():
    dtype = torch.float32 if sys.argv[2:3] == ["float32"] else torch.float64
    for name, (de, df) in compare(sys.argv[1], dtype).items():
        print(f"{name:14s} energy {de:.2e}  forces {df:.2e}")


if __name__ == "__main__":
    main()
