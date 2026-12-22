"""Write pw.x input files.

A small, explicit writer instead of ASE's generic one: QuantUI controls every
namelist key it sends, the files are stable for tests and for students to
read, and the same structure is written for the SCF, band and DOS steps.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .pseudo import PseudoChoice
from .structure import Crystal

PW_CALCULATIONS = ("scf", "nscf", "bands")

#: Marzari–Vanderbilt cold smearing width (Ry). Small enough not to blur the
#: gap of an insulator, large enough to converge a metal on a modest grid.
DEFAULT_DEGAUSS_RY = 0.01


@dataclass
class PwSettings:
    """Numerical settings shared by the steps of one periodic calculation."""

    prefix: str = "quantui"
    outdir: str = "./tmp"
    functional: str = "PBE"
    kgrid: Tuple[int, int, int] = (6, 6, 6)
    kshift: Tuple[int, int, int] = (0, 0, 0)
    occupations: str = "smearing"  # "smearing" | "fixed"
    smearing: str = "mv"
    degauss_ry: float = DEFAULT_DEGAUSS_RY
    spin_polarized: bool = False
    conv_thr: float = 1.0e-8
    mixing_beta: float = 0.4
    electron_maxstep: int = 100
    nbnd: Optional[int] = None
    diagonalization: Optional[str] = None  # pw.x default ("david") when None
    extra_system: Dict[str, Any] = field(default_factory=dict)


def _fmt(value: Any) -> str:
    if isinstance(value, bool):
        return ".true." if value else ".false."
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return repr(value).replace("e", "d") if "e" in repr(value) else repr(value)
    return "'" + str(value).replace("'", "") + "'"


def _namelist(name: str, entries: Dict[str, Any]) -> List[str]:
    lines = [f"&{name}"]
    for key, value in entries.items():
        if value is None:
            continue
        lines.append(f"  {key} = {_fmt(value)}")
    lines.append("/")
    return lines


def _mass(symbol: str) -> float:
    try:
        from ase.data import atomic_masses, atomic_numbers

        return float(atomic_masses[atomic_numbers[symbol]])
    except Exception:  # noqa: BLE001 — pw.x ignores the mass in SCF/bands
        return 1.0


def starting_magnetization(
    crystal: Crystal, elements: Sequence[str]
) -> Dict[str, float]:
    """Per-species ``starting_magnetization`` in [-1, 1] from initial moments.

    Elements with a non-zero initial moment start at ±0.5 (the sign of the
    moment); others at 0. Without moments every species starts at 0.4 so a
    spin-polarized run can still find a ferromagnetic solution.
    """
    moments = crystal.magnetic_moments
    out: Dict[str, float] = {}
    for el in elements:
        if moments is None:
            out[el] = 0.4
            continue
        vals = [m for s, m in zip(crystal.symbols, moments) if s == el]
        mean = sum(vals) / len(vals) if vals else 0.0
        out[el] = 0.0 if abs(mean) < 1e-6 else (0.5 if mean > 0 else -0.5)
    return out


def write_pw_input(
    crystal: Crystal,
    pseudos: PseudoChoice,
    settings: PwSettings,
    *,
    calculation: str = "scf",
    kpoints: Optional[Sequence[Tuple[float, float, float]]] = None,
) -> str:
    """Return a pw.x input file as text.

    *calculation* is ``scf``, ``nscf`` (uniform grid, for the DOS) or
    ``bands`` (explicit *kpoints* in crystal coordinates, for the band path).
    """
    if calculation not in PW_CALCULATIONS:
        raise ValueError(f"Unknown pw.x calculation {calculation!r}.")
    if calculation == "bands" and not kpoints:
        raise ValueError("A bands calculation needs an explicit k-point list.")
    elements = crystal.elements
    control: Dict[str, Any] = {
        "calculation": calculation,
        "prefix": settings.prefix,
        "outdir": settings.outdir,
        "pseudo_dir": pseudos.pseudo_dir,
        "verbosity": "high",
    }
    if calculation == "scf":
        control["tprnfor"] = True
        control["tstress"] = True
    system: Dict[str, Any] = {
        "ibrav": 0,
        "nat": crystal.n_atoms,
        "ntyp": len(elements),
        "ecutwfc": float(pseudos.ecutwfc),
        "ecutrho": float(pseudos.ecutrho),
        "occupations": settings.occupations,
    }
    if settings.occupations == "smearing":
        system["smearing"] = settings.smearing
        system["degauss"] = float(settings.degauss_ry)
    if settings.nbnd is not None and calculation != "scf":
        system["nbnd"] = int(settings.nbnd)
    if settings.functional.upper() != "PBE":
        system["input_dft"] = settings.functional
    if settings.spin_polarized:
        system["nspin"] = 2
        mags = starting_magnetization(crystal, elements)
        for i, value in enumerate(mags.values(), start=1):
            system[f"starting_magnetization({i})"] = float(value)
    system.update(settings.extra_system)
    electrons: Dict[str, Any] = {
        "conv_thr": float(settings.conv_thr),
        "mixing_beta": float(settings.mixing_beta),
        "electron_maxstep": int(settings.electron_maxstep),
    }
    if settings.diagonalization:
        electrons["diagonalization"] = settings.diagonalization
    if calculation != "scf":
        electrons["diago_full_acc"] = True

    lines: List[str] = []
    lines += _namelist("CONTROL", control)
    lines += _namelist("SYSTEM", system)
    lines += _namelist("ELECTRONS", electrons)
    lines.append("")
    lines.append("ATOMIC_SPECIES")
    for el in elements:
        lines.append(f"  {el} {_mass(el):.4f} {pseudos.files[el]}")
    lines.append("")
    lines.append("CELL_PARAMETERS angstrom")
    for v in crystal.cell:
        lines.append("  " + " ".join(f"{c:16.10f}" for c in v))
    lines.append("")
    lines.append("ATOMIC_POSITIONS crystal")
    for sym, f in zip(crystal.symbols, crystal.scaled_positions()):
        lines.append(f"  {sym} " + " ".join(f"{c:14.10f}" for c in f))
    lines.append("")
    if calculation == "bands":
        assert kpoints is not None
        lines.append("K_POINTS crystal")
        lines.append(f"  {len(kpoints)}")
        for k in kpoints:
            lines.append("  " + " ".join(f"{c:14.10f}" for c in k) + "  1.0")
    else:
        g, s = settings.kgrid, settings.kshift
        lines.append("K_POINTS automatic")
        lines.append(f"  {g[0]} {g[1]} {g[2]} {s[0]} {s[1]} {s[2]}")
    lines.append("")
    return "\n".join(lines)
