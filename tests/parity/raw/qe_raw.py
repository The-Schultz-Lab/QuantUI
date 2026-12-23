"""Quantum ESPRESSO on its own: hand-written pw.x and dos.x inputs.

The crystals are written the textbook way, with pw.x's own Bravais-lattice
codes (``ibrav = 2`` fcc, ``3`` bcc) and ``celldm(1)`` = the cubic lattice
constant, atoms in ``alat`` units: not the explicit cell vectors QuantUI
writes. The pseudopotentials and cutoffs are the SSSP 1.1.2 PBE *efficiency*
choices, copied here from the SSSP table (Prandini et al., npj Comput.
Mater. 4, 72 (2018)) so that QuantUI's own table is audited too. Results are
read from pw.x's and dos.x's text output, not from QuantUI's XML parser.
"""

from __future__ import annotations

import math
import os
import re
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from .common import BOHR_TO_ANGSTROM, RY_TO_EV, RawEngineError, run_program, which

#: SSSP 1.1.2 PBE efficiency: element -> (file, ecutwfc Ry, ecutrho Ry).
SSSP_EFFICIENCY: Dict[str, Tuple[str, float, float]] = {
    "Si": ("Si.pbe-n-rrkjus_psl.1.0.0.UPF", 30.0, 240.0),
    "Al": ("Al.pbe-n-kjpaw_psl.1.0.0.UPF", 30.0, 240.0),
    "Ga": ("Ga.pbe-dn-kjpaw_psl.1.0.0.UPF", 70.0, 560.0),
    "As": ("As.pbe-n-rrkjus_psl.0.2.UPF", 35.0, 280.0),
    "Fe": ("Fe.pbe-spn-kjpaw_psl.0.2.1.UPF", 90.0, 1080.0),
}

#: Bravais lattice -> (pw.x ibrav, |b_i| in units of 2π/a).
_LATTICE = {"fcc": (2, math.sqrt(3.0)), "bcc": (3, math.sqrt(2.0))}

#: Textbook high-symmetry points, Cartesian, units of 2π/a (any member of
#: each star will do: the cubic point group maps them onto each other).
SPECIAL_POINTS = {
    "fcc": {
        "G": (0.0, 0.0, 0.0),
        "X": (0.0, 1.0, 0.0),
        "L": (0.5, 0.5, 0.5),
        "W": (0.5, 1.0, 0.0),
        "K": (0.75, 0.75, 0.0),
        "U": (0.25, 1.0, 0.25),
    },
    "bcc": {
        "G": (0.0, 0.0, 0.0),
        "H": (0.0, 1.0, 0.0),
        "N": (0.5, 0.5, 0.0),
        "P": (0.5, 0.5, 0.5),
    },
}


@dataclass(frozen=True)
class RawCrystal:
    """A cubic crystal: lattice, lattice constant (Å), atoms in alat units."""

    name: str
    lattice: str  # fcc | bcc
    a_angstrom: float
    atoms: Tuple[Tuple[str, Tuple[float, float, float]], ...]
    starting_magnetization: Dict[str, float] = field(default_factory=dict)

    @property
    def elements(self) -> List[str]:
        return list(dict.fromkeys(sym for sym, _ in self.atoms))


CRYSTALS = {
    "Si": RawCrystal(
        "Si", "fcc", 5.431, (("Si", (0, 0, 0)), ("Si", (0.25, 0.25, 0.25)))
    ),
    "GaAs": RawCrystal(
        "GaAs", "fcc", 5.653, (("Ga", (0, 0, 0)), ("As", (0.25, 0.25, 0.25)))
    ),
    "Al": RawCrystal("Al", "fcc", 4.05, (("Al", (0, 0, 0)),)),
    "Fe": RawCrystal("Fe", "bcc", 2.867, (("Fe", (0, 0, 0)),), {"Fe": 0.5}),
}

#: QuantUI's documented defaults: SCF and DOS k-point spacing (Å⁻¹, 2π
#: included), Marzari-Vanderbilt smearing of 0.01 Ry, DOS broadening 0.1 eV.
SCF_KSPACING = 0.20
DOS_KSPACING = 0.10
DEGAUSS_RY = 0.01
DOS_SIGMA_EV = 0.10


def available() -> bool:
    return which("pw.x") is not None and pseudo_dir() is not None


def pseudo_dir() -> Optional[Path]:
    """Folder of SSSP efficiency UPF files (conda-forge ``sssp`` package)."""
    for var in ("QUANTUI_PSEUDO_DIR", "ESPRESSO_PSEUDO"):
        if os.environ.get(var):
            return Path(os.environ[var])
    prefixes = [Path(sys.prefix)]
    pw = which("pw.x")
    if pw:
        prefixes.append(Path(pw).resolve().parent.parent)
    for prefix in prefixes:
        cand = prefix / "share" / "sssp" / "efficiency"
        if cand.is_dir():
            return cand
    return None


def mp_grid(crystal: RawCrystal, spacing: float) -> Tuple[int, int, int]:
    """Smallest Monkhorst-Pack grid with k-point spacing <= *spacing* (Å⁻¹)."""
    _ibrav, b_len = _LATTICE[crystal.lattice]
    b = 2.0 * math.pi / crystal.a_angstrom * b_len
    n = max(1, math.ceil(b / spacing - 1e-9))
    return (n, n, n)


def cutoffs(crystal: RawCrystal) -> Tuple[float, float]:
    wfc = max(SSSP_EFFICIENCY[el][1] for el in crystal.elements)
    rho = max(SSSP_EFFICIENCY[el][2] for el in crystal.elements)
    return wfc, max(rho, 4.0 * wfc)


def _input(
    crystal: RawCrystal,
    calculation: str,
    *,
    kgrid: Optional[Tuple[int, int, int]] = None,
    kpoints_tpiba: Optional[Sequence[Sequence[float]]] = None,
    nbnd: Optional[int] = None,
    spin: bool = False,
) -> str:
    ibrav, _ = _LATTICE[crystal.lattice]
    ecutwfc, ecutrho = cutoffs(crystal)
    pdir = pseudo_dir()
    lines = [
        "&control",
        f"  calculation = '{calculation}'",
        "  prefix = 'raw'",
        "  outdir = './out'",
        f"  pseudo_dir = '{pdir}'",
        "  verbosity = 'high'",
        "/",
        "&system",
        f"  ibrav = {ibrav}",
        f"  celldm(1) = {crystal.a_angstrom / BOHR_TO_ANGSTROM:.10f}",
        f"  nat = {len(crystal.atoms)}",
        f"  ntyp = {len(crystal.elements)}",
        f"  ecutwfc = {ecutwfc}",
        f"  ecutrho = {ecutrho}",
        "  occupations = 'smearing'",
        "  smearing = 'mv'",
        f"  degauss = {DEGAUSS_RY}",
    ]
    if nbnd:
        lines.append(f"  nbnd = {nbnd}")
    if spin:
        lines.append("  nspin = 2")
        for i, el in enumerate(crystal.elements, start=1):
            lines.append(
                f"  starting_magnetization({i}) = {crystal.starting_magnetization.get(el, 0.0)}"
            )
    lines += [
        "/",
        "&electrons",
        "  conv_thr = 1.0d-10",
        "  mixing_beta = 0.4",
    ]
    if calculation != "scf":
        # Conjugate gradients: slower than Davidson but it converges every
        # requested empty band (Davidson stops in c_bands for GaAs).
        lines.append("  diago_full_acc = .true.")
        lines.append("  diagonalization = 'cg'")
    lines += ["/", "ATOMIC_SPECIES"]
    for el in crystal.elements:
        lines.append(f"  {el} 1.0 {SSSP_EFFICIENCY[el][0]}")
    lines.append("ATOMIC_POSITIONS alat")
    for sym, pos in crystal.atoms:
        lines.append(f"  {sym} {pos[0]:.10f} {pos[1]:.10f} {pos[2]:.10f}")
    if kpoints_tpiba is not None:
        lines.append("K_POINTS tpiba")
        lines.append(f"  {len(kpoints_tpiba)}")
        for k in kpoints_tpiba:
            lines.append(f"  {k[0]:.10f} {k[1]:.10f} {k[2]:.10f} 1.0")
    else:
        assert kgrid is not None
        lines.append("K_POINTS automatic")
        lines.append(f"  {kgrid[0]} {kgrid[1]} {kgrid[2]} 0 0 0")
    return "\n".join(lines) + "\n"


@dataclass
class PwOutput:
    total_energy_ry: Optional[float]
    fermi_ev: Optional[float]
    total_magnetization: Optional[float]
    n_electrons: Optional[float]
    eigenvalues: List[List[List[float]]]  # [spin][k][band] eV
    weights: List[float]
    converged: bool


_FLOAT = r"[-+]?\d+\.\d+(?:[EeDd][-+]?\d+)?"


def parse_pw(text: str) -> PwOutput:
    """Read pw.x's text output (``verbosity = 'high'``)."""
    energy = re.findall(r"^!\s+total energy\s+=\s+(" + _FLOAT + r")\s+Ry", text, re.M)
    fermi = re.findall(r"the Fermi energy is\s+(" + _FLOAT + r")\s+ev", text)
    mag = re.findall(
        r"total magnetization\s+=\s+(" + _FLOAT + r")\s+Bohr mag/cell", text
    )
    nel = re.findall(r"number of electrons\s+=\s+(" + _FLOAT + ")", text)
    weights = [
        float(w)
        for w in re.findall(
            r"k\(\s*\d+\) = \(\s*"
            + _FLOAT
            + r"\s+"
            + _FLOAT
            + r"\s+"
            + _FLOAT
            + r"\), wk =\s+("
            + _FLOAT
            + ")",
            text.split("cryst. coord.")[0],
        )
    ]
    # Eigenvalues: the last "End of ... calculation" section.
    end = max(
        text.rfind("End of self-consistent calculation"),
        text.rfind("End of band structure calculation"),
    )
    section = text[end:] if end >= 0 else ""
    cut = [section.find(m) for m in ("the Fermi energy", "highest occupied", "Writing")]
    cut = [c for c in cut if c > 0]
    if cut:
        section = section[: min(cut)]
    spins = re.split(r"-+ SPIN (?:UP|DOWN) -+", section)
    spins = [s for s in spins if "bands (ev)" in s]
    eig: List[List[List[float]]] = []
    for block in spins:
        kblocks = re.split(r"\n\s*k =.*bands \(ev\):", "\n" + block)[1:]
        per_k = []
        for kb in kblocks:
            values = kb.split("occupation numbers")[0]
            per_k.append([float(v) for v in re.findall(_FLOAT, values)])
        eig.append(per_k)
    return PwOutput(
        total_energy_ry=float(energy[-1]) if energy else None,
        fermi_ev=float(fermi[-1]) if fermi else None,
        total_magnetization=float(mag[-1]) if mag else None,
        n_electrons=float(nel[-1]) if nel else None,
        eigenvalues=eig,
        weights=weights,
        converged="convergence has been achieved" in text
        or "End of band structure" in text,
    )


def _run_pw(workdir: Path, name: str, text: str) -> PwOutput:
    exe = which("pw.x")
    if exe is None:
        raise RawEngineError("pw.x not found")
    (workdir / f"{name}.in").write_text(text, encoding="utf-8")
    out = run_program([exe, "-in", f"{name}.in"], workdir, stdout_file=f"{name}.out")
    if "JOB DONE" not in out:
        raise RawEngineError(f"pw.x {name} did not finish; see {name}.out")
    parsed = parse_pw(out)
    # The text output rounds the magnetization to 0.01; pw.x's own XML data
    # file has it in full.
    xml_file = workdir / "out" / "raw.save" / "data-file-schema.xml"
    if parsed.total_magnetization is not None and xml_file.exists():
        import xml.etree.ElementTree as ET

        node = ET.parse(xml_file).getroot().find(".//magnetization/total")
        if node is not None and node.text:
            parsed.total_magnetization = float(node.text)
    return parsed


def run(
    crystal_key: str,
    workdir: Path,
    *,
    bands_tpiba: Optional[Sequence[Sequence[float]]] = None,
    dos: bool = False,
    spin: bool = False,
    nbnd: Optional[int] = None,
    nbnd_bands: Optional[int] = None,
) -> Dict[str, object]:
    """SCF, then optionally bands at *bands_tpiba* and an nscf grid + dos.x.

    *nbnd* is the band count of the nscf (DOS) step, *nbnd_bands* of the band
    path step (default: *nbnd*).
    """
    crystal = CRYSTALS[crystal_key]
    workdir.mkdir(parents=True, exist_ok=True)
    grid = mp_grid(crystal, SCF_KSPACING)
    ecutwfc, ecutrho = cutoffs(crystal)
    scf = _run_pw(workdir, "scf", _input(crystal, "scf", kgrid=grid, spin=spin))
    out: Dict[str, object] = {
        "crystal": crystal,
        "kgrid": grid,
        "ecutwfc": ecutwfc,
        "ecutrho": ecutrho,
        "scf": scf,
        "energy_hartree": (
            None if scf.total_energy_ry is None else scf.total_energy_ry / 2.0
        ),
    }
    if dos:
        dgrid = mp_grid(crystal, DOS_KSPACING)
        nscf_dir = workdir / "nscf"
        shutil.copytree(workdir / "out", nscf_dir / "out")
        nscf = _run_pw(
            nscf_dir, "nscf", _input(crystal, "nscf", kgrid=dgrid, nbnd=nbnd, spin=spin)
        )
        exe = which("dos.x")
        if exe is None:
            raise RawEngineError("dos.x not found")
        all_e = [e for s in nscf.eigenvalues for k in s for e in k]
        emin = min(all_e) - 5 * DOS_SIGMA_EV
        emax = max(all_e) + 5 * DOS_SIGMA_EV
        dos_in = (
            "&dos\n  prefix = 'raw'\n  outdir = './out'\n  fildos = 'raw.dos'\n"
            # dos.x's Gaussian is exp(-x²)/√π with x = ΔE/degauss, so its
            # degauss is √2 × the standard deviation QuantUI calls sigma.
            f"  ngauss = 0\n  degauss = {math.sqrt(2.0) * DOS_SIGMA_EV / RY_TO_EV:.10f}\n"
            f"  Emin = {emin:.6f}\n  Emax = {emax:.6f}\n  DeltaE = 0.01\n/\n"
        )
        (nscf_dir / "dos.in").write_text(dos_in, encoding="utf-8")
        run_program([exe, "-in", "dos.in"], nscf_dir, stdout_file="dos.out")
        rows = [
            [float(v) for v in line.split()]
            for line in (nscf_dir / "raw.dos").read_text().splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        ]
        energies = [r[0] for r in rows]
        curves = (
            [[r[1] for r in rows]]
            if not spin
            else [[r[1] for r in rows], [r[2] for r in rows]]
        )
        # Above the bottom of the highest computed band the DOS is missing
        # states that more bands would add: compare below that only.
        complete_below = min(min(k[-1] for k in spin_k) for spin_k in nscf.eigenvalues)
        out.update(
            {
                "nscf": nscf,
                "dos_kgrid": dgrid,
                "dos_energies": energies,
                "dos": curves,
                "dos_complete_below_ev": complete_below - 5 * DOS_SIGMA_EV,
            }
        )
    if bands_tpiba is not None:
        bdir = workdir / "bands"
        shutil.copytree(workdir / "out", bdir / "out")
        out["bands"] = _run_pw(
            bdir,
            "bands",
            _input(
                crystal,
                "bands",
                kpoints_tpiba=bands_tpiba,
                nbnd=nbnd_bands or nbnd,
                spin=spin,
            ),
        )
    return out


def gap_by_counting(
    eigenvalues: List[List[List[float]]], n_electrons: float
) -> Optional[float]:
    """Indirect gap from a spin-degenerate band set, filling nelec/2 bands."""
    n = int(round(n_electrons))
    if n % 2 or len(eigenvalues) != 1:
        return None
    nocc = n // 2
    bands = eigenvalues[0]
    vbm = max(k[nocc - 1] for k in bands)
    cbm = min(k[nocc] for k in bands)
    return max(0.0, cbm - vbm)
