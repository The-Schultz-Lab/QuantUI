"""Psi4 on its own: a hand-written Psi4 input file run with the ``psi4`` program.

The input states the model chemistry the way a careful user would write it
to match QuantUI's documented conventions (spherical basis functions, exact
integrals, conventional MP2/CC, restricted vs unrestricted from the method
and multiplicity, input orientation kept). The input's own Python block
writes the values to ``raw.json``; ⟨S²⟩ is read from Psi4's text output.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

from .common import RawEngineError, run_program, which

POST_HF = {"MP2": "mp2", "CCSD": "ccsd", "CCSD(T)": "ccsd(t)"}
#: QuantUI method names -> Psi4 method strings (Psi4's own spellings).
PSI4_NAMES = {
    "RHF": "scf",
    "UHF": "scf",
    "B3LYP": "b3lyp",
    "PBE": "pbe",
    "PBE0": "pbe0",
    "M06-2X": "m06-2x",
    "CAM-B3LYP": "cam-b3lyp",
    "PBE-D3": "pbe-d3",
    "wB97X-D3(BJ)": "wb97x-d3bj",
    **POST_HF,
}


def available() -> bool:
    return which("psi4") is not None


def reference(method: str, multiplicity: int) -> str:
    open_shell = multiplicity != 1
    if method == "UHF":
        return "uhf"
    if method == "RHF" or method in POST_HF:
        return "rohf" if open_shell else "rhf"
    return "uks" if open_shell else "rks"


_POSTAMBLE = r"""
import json as _json
_vars = {}
for _key in ("MP2 CORRELATION ENERGY", "CCSD CORRELATION ENERGY",
             "(T) CORRECTION ENERGY", "DISPERSION CORRECTION ENERGY",
             "ZPVE", "THERMAL ENERGY", "ENTHALPY", "GIBBS FREE ENERGY"):
    if core.has_scalar_variable(_key):
        _vars[_key] = float(core.scalar_variable(_key))
_out = {"energy_hartree": float(_E), "variables": _vars}
if _JOB == "frequency":
    _vib = wfn.frequency_analysis
    _out["omega"] = [[float(complex(w).real), float(complex(w).imag)] for w in _vib["omega"].data]
    _out["trv"] = [str(t) for t in _vib["TRV"].data]
    _out["ir_intensity"] = [float(complex(v).real) for v in _vib["IR_intensity"].data]
else:
    _ref = wfn.reference_wavefunction() if wfn.reference_wavefunction() else wfn
    oeprop(_ref, "DIPOLE", "MULLIKEN_CHARGES", title="RAW")
    _out.update({
        "eps_alpha": [float(v) for v in _ref.epsilon_a().np],
        "eps_beta": [float(v) for v in _ref.epsilon_b().np],
        "n_alpha": int(_ref.nalpha()),
        "n_beta": int(_ref.nbeta()),
        "dipole_au": [float(v) for v in __import__("numpy").asarray(_ref.variable("RAW DIPOLE")).ravel()],
        "mulliken_charges": [float(v) for v in _ref.atomic_point_charges().np],
        "geometry_bohr": [[float(v) for v in row] for row in wfn.molecule().geometry().np],
    })
if _JOB == "gradient":
    _out["gradient"] = [[float(v) for v in row] for row in _G.np]
with open("raw.json", "w") as _fh:
    _json.dump(_out, _fh)
"""


def run(
    job: str,
    method: str,
    basis: str,
    atoms: Sequence[str],
    coords: Sequence[Sequence[float]],
    workdir: Path,
    *,
    charge: int = 0,
    multiplicity: int = 1,
) -> Dict[str, Any]:
    """Run one Psi4 job.

    *job* is ``single_point``, ``gradient`` (energy + analytic or
    finite-difference gradient, Eh/bohr), ``geometry_opt`` (Psi4's own
    optking run) or ``frequency``.
    """
    name = PSI4_NAMES[method]
    lines = ["memory 2000 MB", "", "molecule mol {", f"{charge} {multiplicity}"]
    for sym, (x, y, z) in zip(atoms, coords):
        lines.append(f"  {sym} {x:.10f} {y:.10f} {z:.10f}")
    lines.append("  units angstrom")
    if job != "frequency":
        # Keep QuantUI's frame so dipole vectors and charges line up atom by
        # atom. A frequency run is left to Psi4's defaults (centre of mass,
        # its own orientation and point group), as a user would run it:
        # Psi4 takes moments of inertia about the input origin, so a
        # ``no_com`` input that is not centred gives wrong rotational
        # constants and entropy.
        lines += ["  symmetry c1", "  no_com", "  no_reorient"]
    lines += ["}", ""]
    settings = {
        "basis": basis,
        "puream": "true",
        "reference": reference(method, multiplicity),
        "scf_type": "pk",
        "mp2_type": "conv",
        "cc_type": "conv",
        "e_convergence": "1e-10",
        "d_convergence": "1e-10",
    }
    lines.append("set {")
    lines += [f"  {k} {v}" for k, v in settings.items()]
    lines += ["}", ""]
    lines.append(f"_NAME = {name!r}")
    lines.append(f"_JOB = {job!r}")
    call = {
        "gradient": "",
        "single_point": "energy(_NAME, return_wfn=True)",
        "geometry_opt": "optimize(_NAME, return_wfn=True)",
        "frequency": "frequency(_NAME, return_wfn=True, project_trans=True, "
        "project_rot=True)",
    }[job]
    if job == "gradient":
        lines.append("_G, wfn = gradient(_NAME, return_wfn=True)")
        lines.append("_E = wfn.energy()")
    else:
        lines.append(f"_E, wfn = {call}")
    text = "\n".join(lines) + "\n" + _POSTAMBLE
    workdir.mkdir(parents=True, exist_ok=True)
    (workdir / "input.dat").write_text(text, encoding="utf-8")
    exe = which("psi4")
    if exe is None:
        raise RawEngineError("psi4 program not found")
    run_program([exe, "-n", "1", "input.dat", "output.dat"], workdir)
    out_json = workdir / "raw.json"
    if not out_json.exists():
        raise RawEngineError("Psi4 wrote no raw.json; see output.dat")
    data: Dict[str, Any] = json.loads(out_json.read_text(encoding="utf-8"))
    output = (workdir / "output.dat").read_text(encoding="utf-8", errors="replace")
    data["spin_square"] = _spin_square(output)
    sigma = re.findall(r"\(symmetry no\. = (\d+)\)", output)
    data["symmetry_number"] = int(sigma[-1]) if sigma else None
    return data


def _spin_square(output: str) -> Optional[float]:
    """The last ``@S^2 Observed`` Psi4 printed (UHF/UKS), else ``None``."""
    hits = re.findall(r"@S\^2 Observed:\s+([-+0-9.Ee]+)", output)
    return float(hits[-1]) if hits else None
