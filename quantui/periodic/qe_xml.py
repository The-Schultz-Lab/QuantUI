"""Read pw.x's ``<prefix>.save/data-file-schema.xml`` (QEXSD format).

The XML is pw.x's machine-readable result: total energy, convergence, Fermi
level and every Kohn–Sham eigenvalue with its k-point and weight, all in
Hartree atomic units. Parsing it is more robust than scraping the text log.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

HARTREE_TO_EV = 27.211386245988
BOHR_TO_ANGSTROM = 0.529177210903


class QEOutputError(RuntimeError):
    """The pw.x result file is missing or malformed."""


@dataclass
class QEXMLData:
    """What QuantUI reads from one pw.x run's XML.

    Eigenvalues are in eV, ``eigenvalues[spin][k][band]``; spin has one entry
    for a non-spin-polarized run and two (up, down) for an LSDA run. k-points
    are Cartesian in units of 2π/alat, as pw.x writes them.
    """

    pw_version: str
    calculation: str
    total_energy_ha: Optional[float]
    converged: Optional[bool]
    n_scf_steps: int
    scf_error: Optional[float]
    fermi_energy_ev: Optional[float]
    homo_ev: Optional[float]
    lumo_ev: Optional[float]
    nelec: float
    nbnd: int
    lsda: bool
    noncolin: bool
    occupations_kind: str
    kpoints_cart: List[List[float]]
    weights: List[float]
    eigenvalues: List[List[List[float]]]
    total_magnetization: Optional[float] = None
    absolute_magnetization: Optional[float] = None
    alat_bohr: Optional[float] = None
    functional: str = ""
    forces_ha_bohr: Optional[List[List[float]]] = None
    stress_ha_bohr3: Optional[List[List[float]]] = None
    extra: Dict[str, Any] = field(default_factory=dict)


def _text(node: Optional[ET.Element]) -> Optional[str]:
    if node is None or node.text is None:
        return None
    return node.text.strip()


def _float(node: Optional[ET.Element]) -> Optional[float]:
    t = _text(node)
    if t is None or t == "":
        return None
    return float(t)


def _bool(node: Optional[ET.Element]) -> Optional[bool]:
    t = _text(node)
    if t is None:
        return None
    return t.lower() == "true"


def _floats(node: Optional[ET.Element]) -> List[float]:
    t = _text(node)
    return [float(v) for v in t.split()] if t else []


def xml_path(outdir: Union[str, Path], prefix: str) -> Path:
    return Path(outdir) / f"{prefix}.save" / "data-file-schema.xml"


def parse_qe_xml(path: Union[str, Path]) -> QEXMLData:
    """Parse a ``data-file-schema.xml`` file."""
    p = Path(path)
    if not p.is_file():
        raise QEOutputError(f"pw.x result file not found: {p}")
    try:
        root = ET.parse(str(p)).getroot()
    except ET.ParseError as exc:
        raise QEOutputError(f"pw.x result file is not valid XML: {exc}") from exc
    # Strip namespaces ("{http://www.quantum-espresso.org/ns/qes/qes-1.0}output").
    for el in root.iter():
        if isinstance(el.tag, str) and "}" in el.tag:
            el.tag = el.tag.split("}", 1)[1]
    out = root.find("output")
    if out is None:
        raise QEOutputError("pw.x result file has no <output> section.")

    creator = root.find("general_info/creator")
    version = creator.get("VERSION", "") if creator is not None else ""
    calc = _text(root.find("input/control_variables/calculation")) or ""

    bs = out.find("band_structure")
    if bs is None:
        raise QEOutputError("pw.x result file has no band structure.")
    lsda = bool(_bool(bs.find("lsda")))
    noncolin = bool(_bool(bs.find("noncolin")))
    nbnd_node = bs.find("nbnd")
    if nbnd_node is not None:
        nbnd = int(_float(nbnd_node) or 0)
    else:
        nbnd = int(_float(bs.find("nbnd_up")) or 0)
    nbnd_up = int(_float(bs.find("nbnd_up")) or nbnd)

    kcart: List[List[float]] = []
    weights: List[float] = []
    up: List[List[float]] = []
    dw: List[List[float]] = []
    for ks in bs.findall("ks_energies"):
        kp = ks.find("k_point")
        if kp is None:
            continue
        kcart.append(_floats(kp))
        weights.append(float(kp.get("weight", "0")))
        eig = [e * HARTREE_TO_EV for e in _floats(ks.find("eigenvalues"))]
        if lsda:
            up.append(eig[:nbnd_up])
            dw.append(eig[nbnd_up:])
        else:
            up.append(eig)
    eigen = [up, dw] if lsda else [up]
    if not up:
        raise QEOutputError("pw.x result file has no eigenvalues.")

    def ev(tag: str) -> Optional[float]:
        val = _float(bs.find(tag))
        return None if val is None else val * HARTREE_TO_EV

    fermi = ev("fermi_energy")
    if fermi is None:
        two = _floats(bs.find("two_fermi_energies"))
        if two:
            fermi = max(two) * HARTREE_TO_EV

    conv = out.find("convergence_info/scf_conv")
    converged = _bool(conv.find("convergence_achieved")) if conv is not None else None
    steps = int(_float(conv.find("n_scf_steps")) or 0) if conv is not None else 0
    scf_err = _float(conv.find("scf_error")) if conv is not None else None

    mag = out.find("magnetization")
    tot_mag = abs_mag = None
    if mag is not None:
        tot_mag = _float(mag.find("total"))
        abs_mag = _float(mag.find("absolute"))

    alat = None
    cell = out.find("atomic_structure")
    if cell is not None and cell.get("alat"):
        alat = float(cell.get("alat", "0")) or None

    forces = _floats(out.find("forces"))
    stress = _floats(out.find("stress"))

    return QEXMLData(
        pw_version=version,
        calculation=calc,
        total_energy_ha=_float(out.find("total_energy/etot")),
        converged=converged,
        n_scf_steps=steps,
        scf_error=scf_err,
        fermi_energy_ev=fermi,
        homo_ev=ev("highestOccupiedLevel"),
        lumo_ev=ev("lowestUnoccupiedLevel"),
        nelec=float(_float(bs.find("nelec")) or 0.0),
        nbnd=nbnd,
        lsda=lsda,
        noncolin=noncolin,
        occupations_kind=_text(bs.find("occupations_kind")) or "",
        kpoints_cart=kcart,
        weights=weights,
        eigenvalues=eigen,
        total_magnetization=tot_mag,
        absolute_magnetization=abs_mag,
        alat_bohr=alat,
        functional=_text(out.find("dft/functional")) or "",
        forces_ha_bohr=(
            [forces[i : i + 3] for i in range(0, len(forces), 3)] if forces else None
        ),
        stress_ha_bohr3=(
            [stress[i : i + 3] for i in range(0, 9, 3)] if len(stress) == 9 else None
        ),
    )


def is_finite(value: Optional[float]) -> bool:
    return value is not None and math.isfinite(value)
