"""PyFock on its own: a PyFock script run in a separate, isolated Python.

PyFock has no input-file program; its users write a short script against
its API (``Mol``, ``Basis``, ``DFT``, ``DFT_Grad``). The script below is
that script, run with ``python -I`` so QuantUI is never imported. It states
the model the way QuantUI documents it: PBE, density fitting with
def2-universal-jfit, spherical (5d/7f) basis functions.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any, Dict, Sequence

from .common import run_python_script

AUX_BASIS = "def2-universal-jfit"


def available() -> bool:
    return importlib.util.find_spec("pyfock") is not None


_SCRIPT = r"""
import json
import numpy as np
from pyfock import Basis, DFT, DFT_Grad, Integrals, Mol

job = json.loads({job!r})
atoms = [[s, *map(float, c)] for s, c in zip(job["atoms"], job["coords"])]
mol = Mol(atoms=atoms, charge=job["charge"])
basis = Basis(mol, {{"all": Basis.load(mol=mol, basis_name=job["basis"])}})
aux = Basis(mol, {{"all": Basis.load(mol=mol, basis_name=job["aux"])}})
dft = DFT(mol, basis, aux, xc=job["xc"], conv_crit=1.0e-9, ncores=job["ncores"])
dft.max_itr = 100
dft.sao = True  # spherical harmonics, as in the def2 definitions
energy, dmat = dft.scf()
out = {{"energy_hartree": float(energy), "converged": bool(dft.converged)}}
eps = np.asarray(dft.mo_energies, dtype=float)
occ = np.asarray(dft.mo_occupations, dtype=float)
out["mo_energies"] = eps.tolist()
out["mo_occupations"] = occ.tolist()
dmat = np.asarray(dmat, dtype=float)
dip = mol.get_dipole_moment(Integrals.dipole_moment_mat_symm(basis), dmat)
out["dipole_au"] = [float(v) for v in np.asarray(dip).ravel()]
pop = np.diag(dmat @ np.asarray(Integrals.overlap_mat_symm(basis)))
gross = np.zeros(len(atoms))
for mu, a in enumerate(basis.bfs_atoms):
    gross[int(a)] += pop[mu]
out["mulliken_charges"] = [float(z - g) for z, g in zip(mol.Zcharges, gross)]
if job["gradient"]:
    grad = DFT_Grad(dft, verbose=False).calculate()["gradient"]
    out["gradient"] = np.asarray(grad, dtype=float).tolist()
with open("result.json", "w") as fh:
    json.dump(out, fh)
"""


def run(
    atoms: Sequence[str],
    coords: Sequence[Sequence[float]],
    workdir: Path,
    *,
    basis: str = "def2-SVP",
    xc: str = "PBE",
    charge: int = 0,
    gradient: bool = False,
    ncores: int = 2,
) -> Dict[str, Any]:
    workdir.mkdir(parents=True, exist_ok=True)
    job = json.dumps(
        {
            "atoms": list(atoms),
            "coords": [list(map(float, c)) for c in coords],
            "basis": basis,
            "aux": AUX_BASIS,
            "xc": xc,
            "charge": int(charge),
            "gradient": bool(gradient),
            "ncores": int(ncores),
        }
    )
    return run_python_script(_SCRIPT.format(job=job), workdir, timeout_s=7200.0)
