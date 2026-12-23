"""xTB on its own: the ``xtb`` program (Grimme group), not the tblite library.

QuantUI runs GFN2/GFN1-xTB through tblite's Python API; the reference here
is the standalone ``xtb`` program most users run (conda-forge ``xtb``), on an
xyz file, reading its ``xtbout.json``, ``gradient``, ``wbo``, ``vibspectrum``
files and its thermochemistry printout. Thermochemistry is asked for in the
plain rigid-rotor / harmonic-oscillator form (``$thermo sthr=0``), which is
what QuantUI computes; xtb's default would interpolate low modes towards a
free rotor.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .common import RawEngineError, run_program, which

GFN = {"GFN2-xTB": "2", "GFN1-xTB": "1"}


def available() -> bool:
    return which("xtb") is not None


def write_xyz(
    path: Path, atoms: Sequence[str], coords: Sequence[Sequence[float]]
) -> None:
    lines = [str(len(atoms)), "parity"]
    lines += [f"{a} {x:.10f} {y:.10f} {z:.10f}" for a, (x, y, z) in zip(atoms, coords)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def read_xyz(path: Path) -> List[List[float]]:
    rows = path.read_text(encoding="utf-8").splitlines()
    n = int(rows[0].split()[0])
    return [[float(v) for v in r.split()[1:4]] for r in rows[2 : 2 + n]]


def _xtb(workdir: Path, args: List[str], log: str) -> str:
    exe = which("xtb")
    if exe is None:
        raise RawEngineError("xtb program not found")
    text = run_program(
        [exe, *args], workdir, stdout_file=log, env={"OMP_STACKSIZE": "1G"}
    )
    if "normal termination of xtb" not in text and "finished run" not in text:
        raise RawEngineError(f"xtb did not finish normally; see {log}")
    return text


def run(
    job: str,
    method: str,
    atoms: Sequence[str],
    coords: Sequence[Sequence[float]],
    workdir: Path,
    *,
    charge: int = 0,
    multiplicity: int = 1,
) -> Dict[str, Any]:
    """Run one xtb job: ``single_point`` (with gradient), ``opt`` or ``hess``.

    ``opt`` uses xtb's own optimizer (``--opt tight``); ``hess`` computes the
    numerical Hessian, IR spectrum and thermochemistry at the given geometry.
    """
    workdir.mkdir(parents=True, exist_ok=True)
    write_xyz(workdir / "mol.xyz", atoms, coords)
    base = [
        "mol.xyz",
        "--gfn",
        GFN[method],
        "--chrg",
        str(charge),
        "--uhf",
        str(multiplicity - 1),
    ]
    out: Dict[str, Any] = {}
    if job == "single_point":
        _xtb(workdir, base + ["--grad", "--json"], "xtb.out")
        data = json.loads((workdir / "xtbout.json").read_text(encoding="utf-8"))
        out["energy_hartree"] = float(data["total energy"])
        out["homo_lumo_gap_ev"] = float(data["HOMO-LUMO gap / eV"])
        out["dipole_au"] = [float(v) for v in data["dipole / a.u."]]
        out["charges"] = [float(v) for v in data["partial charges"]]
        out["orbital_energies_ev"] = [float(v) for v in data["orbital energies / eV"]]
        out["occupations"] = [float(v) for v in data["fractional occupation"]]
        out["gradient"] = _read_gradient(workdir / "gradient", len(atoms))
        out["bond_orders"] = _read_wbo(workdir / "wbo")
    elif job == "opt":
        text = _xtb(workdir, base + ["--opt", "tight"], "xtb.out")
        out["coords"] = read_xyz(workdir / "xtbopt.xyz")
        energy = re.findall(r"TOTAL ENERGY\s+(-?\d+\.\d+)\s+Eh", text)
        out["energy_hartree"] = float(energy[-1]) if energy else None
    elif job == "hess":
        (workdir / "thermo.inp").write_text(
            "$thermo\n   sthr=0.0\n$end\n", encoding="utf-8"
        )
        text = _xtb(workdir, base + ["--hess", "--input", "thermo.inp"], "xtb.out")
        freqs, ints = _read_vibspectrum(workdir / "vibspectrum")
        out["frequencies_cm1"] = freqs
        out["ir_intensities"] = ints

        def grab(pattern: str) -> Optional[float]:
            hit = re.findall(pattern, text)
            return float(hit[-1]) if hit else None

        out["energy_hartree"] = grab(r"TOTAL ENERGY\s+(-?\d+\.\d+)\s+Eh")
        out["H_hartree"] = grab(r"TOTAL ENTHALPY\s+(-?\d+\.\d+)\s+Eh")
        out["G_hartree"] = grab(r"TOTAL FREE ENERGY\s+(-?\d+\.\d+)\s+Eh")
        out["zpve_hartree"] = grab(r"zero point energy\s+(-?\d+\.\d+)\s+Eh")
        sigma = re.findall(r"rotational number\s+(\d+)", text)
        out["symmetry_number"] = int(sigma[-1]) if sigma else None
    else:
        raise ValueError(f"unknown xtb job {job!r}")
    return out


def _read_gradient(path: Path, n_atoms: int) -> List[List[float]]:
    """Turbomole ``$grad`` file: the last n_atoms lines before ``$end``."""
    lines = [ln for ln in path.read_text().splitlines() if ln.strip()]
    end = max(i for i, ln in enumerate(lines) if ln.strip() == "$end")
    rows = lines[end - n_atoms : end]
    return [[float(v.replace("D", "E")) for v in r.split()[:3]] for r in rows]


def _read_wbo(path: Path) -> Dict[tuple, float]:
    """Wiberg bond orders xtb writes (pairs above its 0.1 threshold), 0-based."""
    out: Dict[tuple, float] = {}
    if not path.exists():
        return out
    for ln in path.read_text().splitlines():
        parts = ln.split()
        if len(parts) == 3:
            i, j = int(parts[0]) - 1, int(parts[1]) - 1
            out[(min(i, j), max(i, j))] = float(parts[2])
    return out


def _read_vibspectrum(path: Path):
    freqs: List[float] = []
    ints: List[float] = []
    for ln in path.read_text().splitlines():
        if ln.startswith(("$", "#")) or not ln.strip():
            continue
        parts = ln.split()
        # "mode [symmetry] wavenumber intensity selection"
        nums = [p for p in parts[1:] if re.fullmatch(r"-?\d+\.\d+", p)]
        if len(nums) >= 2:
            freqs.append(float(nums[0]))
            ints.append(float(nums[1]))
    # Drop the six (five for linear) translations/rotations, printed as 0.00.
    keep = [(f, i) for f, i in zip(freqs, ints) if abs(f) > 1e-6]
    return [f for f, _ in keep], [i for _, i in keep]
