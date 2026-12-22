"""Write a Gaussian-format input file (.gjf) for use with other software.

Pure functions, no widgets: :func:`write_gaussian_input` turns a geometry plus
QuantUI's method / basis / calculation type / solvent into the text of a
``.gjf`` input file, and :func:`gaussian_input_for_saved_result` does the
same for a ``result.json`` dict from History. The app's export buttons
(``app_exports``, ``app_history``) only call these.

The file is ``%chk``-free (no Link 0 lines): route, title, charge and
multiplicity, Cartesian coordinates in Ångström, and the terminating blank
line. QuantUI's own ``.gjf`` importer (``structure_upload``) reads it back.

The keywords describe the calculation QuantUI runs with PySCF:

- Pople ``6-31G`` sets carry ``5D 7F`` (spherical d and f functions, which
  is what PySCF uses).
- MP2/CCSD carry ``Full``: PySCF correlates every electron.
- QuantUI's PCM is C-PCM, so the solvent keyword is ``SCRF=(CPCM,...)``.

A setup that is not one job in this format (PES scan, reorganization
energy), or a basis with no keyword in it, raises
:class:`GaussianExportError` with a student-readable reason.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from . import config


class GaussianExportError(ValueError):
    """The setup cannot be written as one .gjf job; the message says why."""


# QuantUI method → (.gjf method keyword, kind). kind: "hf" | "dft" | "posthf".
GAUSSIAN_METHODS: Dict[str, Tuple[str, str]] = {
    "RHF": ("HF", "hf"),
    "UHF": ("HF", "hf"),
    "B3LYP": ("B3LYP", "dft"),
    "PBE": ("PBEPBE", "dft"),
    "PBE0": ("PBE1PBE", "dft"),
    "M06-2X": ("M062X", "dft"),
    "CAM-B3LYP": ("CAM-B3LYP", "dft"),
    "M06-L": ("M06L", "dft"),
    "HSE06": ("HSEH1PBE", "dft"),
    # Zero-damping D3 (Grimme 2010) — QuantUI's "d3zero" (keyword GD3).
    "PBE-D3": ("PBEPBE", "dft"),
    "MP2": ("MP2", "posthf"),
    "CCSD": ("CCSD", "posthf"),
    "CCSD(T)": ("CCSD(T)", "posthf"),
}

# Extra route keywords a method needs.
_METHOD_EXTRA: Dict[str, str] = {"PBE-D3": "EmpiricalDispersion=GD3"}

# QuantUI basis → .gjf basis keyword (Pople sets in the parenthesis notation).
GAUSSIAN_BASIS: Dict[str, str] = {
    "STO-3G": "STO-3G",
    "3-21G": "3-21G",
    "6-31G": "6-31G",
    "6-31G*": "6-31G(d)",
    "6-31+G*": "6-31+G(d)",
    "6-31G**": "6-31G(d,p)",
    "6-31++G**": "6-31++G(d,p)",
    "6-311G**": "6-311G(d,p)",
    "cc-pVDZ": "cc-pVDZ",
    "aug-cc-pVDZ": "aug-cc-pVDZ",
    "cc-pVTZ": "cc-pVTZ",
    "def2-SVP": "Def2SVP",
    "def2-TZVP": "Def2TZVP",
    "LANL2DZ": "LANL2DZ",
}

# Bases with no .gjf keyword, with what to do instead.
_BASIS_NOT_BUILT_IN: Dict[str, str] = {
    "def2-SVPD": (
        "def2-SVPD has no basis keyword in a .gjf file. Export with def2-SVP or "
        "aug-cc-pVDZ, or add def2-SVPD as a Gen basis from the Basis Set Exchange."
    ),
}

# Methods with no .gjf keyword, with what to do instead.
_METHOD_NOT_BUILT_IN: Dict[str, str] = {
    "wB97X-D3(BJ)": (
        "wB97X-D3(BJ) has no method keyword in a .gjf file (Gaussian's wB97XD "
        "is a different functional and dispersion model). Export with another "
        "functional, e.g. B3LYP with EmpiricalDispersion=GD3BJ, or run it in "
        "QuantUI."
    ),
}

# QuantUI solvent → SCRF solvent name.
GAUSSIAN_SOLVENTS: Dict[str, str] = {
    "Water": "Water",
    "Ethanol": "Ethanol",
    "THF": "TetraHydroFuran",
    "DMSO": "DiMethylSulfoxide",
    "Acetonitrile": "Acetonitrile",
}

#: Calculation types that are one .gjf job.
SUPPORTED_CALC_TYPES = (
    "single_point",
    "geometry_opt",
    "frequency",
    "tddft",
    "nmr",
    "transition_state",
    "irc",
)

_CALC_TYPE_LABELS: Dict[str, str] = {
    "single_point": "single point",
    "geometry_opt": "geometry optimization",
    "frequency": "frequencies",
    "tddft": "UV/Vis excited states",
    "nmr": "NMR shielding",
    "transition_state": "transition state search",
    "irc": "IRC reaction path",
    "pes_scan": "PES scan",
    "reorganization_energy": "reorganization energy",
}

_UNSUPPORTED_CALC_TYPES: Dict[str, str] = {
    "pes_scan": (
        "A PES scan is not exported as a .gjf input. Switch Calculation Type to Single Point or Geometry "
        "Opt to export this structure."
    ),
    "reorganization_energy": (
        "A reorganization energy is four separate calculations, not one "
        "input file. Export each geometry as a Geometry Opt or Single Point "
        "input instead."
    ),
}


@dataclass
class GaussianInput:
    """A written .gjf input: the file text plus what the student should know."""

    text: str
    route: str
    notes: List[str] = field(default_factory=list)


def _canonical(name: str, table: Iterable[str]) -> Optional[str]:
    """*name* matched case-insensitively against *table*, else None."""
    key = str(name or "").strip().upper()
    return next((k for k in table if k.upper() == key), None)


def gaussian_basis_keyword(basis: str) -> str:
    """The .gjf basis keyword for a QuantUI basis (either Pople notation)."""
    given = str(basis or "").strip()
    known = list(GAUSSIAN_BASIS) + list(_BASIS_NOT_BUILT_IN)
    canon = _canonical(given, known)
    if canon is None:
        # 6-31G(d) / 6-311G(d,p) spellings of a starred menu entry.
        canon = next(
            (
                b
                for b in known
                if config.pople_notation_alias(b).upper() == given.upper()
                and config.pople_notation_alias(b)
            ),
            None,
        )
    if canon in _BASIS_NOT_BUILT_IN:
        raise GaussianExportError(_BASIS_NOT_BUILT_IN[canon])
    if canon is None:
        raise GaussianExportError(
            f"Basis set {given!r} has no .gjf keyword in QuantUI's export."
        )
    return GAUSSIAN_BASIS[canon]


def needs_spherical_d(basis: str) -> bool:
    """True for the 6-31G family, which gets ``5D 7F`` (spherical d, as PySCF)."""
    b = str(basis or "").strip().upper()
    return b.startswith("6-31") and not b.startswith("6-311")


def gaussian_method_keyword(
    method: str, multiplicity: int = 1
) -> Tuple[str, List[str]]:
    """The .gjf method keyword (with R/U/RO prefix) for *method*, plus notes.

    Open-shell (multiplicity > 1) DFT is written unrestricted (``U``), as
    QuantUI runs UKS. ``RHF`` on an open-shell molecule is ROHF in PySCF, so
    it is written ``ROHF``. Open-shell post-HF is written ``U`` with a note,
    since QuantUI uses an ROHF reference.
    """
    blocked = _canonical(method, _METHOD_NOT_BUILT_IN)
    if blocked is not None:
        raise GaussianExportError(_METHOD_NOT_BUILT_IN[blocked])
    canon = _canonical(method, GAUSSIAN_METHODS)
    if canon is None:
        raise GaussianExportError(
            f"Method {method!r} has no .gjf keyword in QuantUI's export."
        )
    keyword, kind = GAUSSIAN_METHODS[canon]
    open_shell = int(multiplicity) > 1
    notes: List[str] = []
    if canon == "RHF":
        if open_shell:
            notes.append(
                "RHF on an open-shell molecule runs as ROHF (as in QuantUI); "
                "written as ROHF."
            )
            return "ROHF", notes
        return "RHF", notes
    if canon == "UHF":
        return "UHF", notes
    if kind == "posthf":
        # PySCF correlates all electrons: "Full" (no frozen core).
        inner = "T,Full" if canon == "CCSD(T)" else "Full"
        base = "CCSD" if canon == "CCSD(T)" else keyword
        keyword = f"{base}({inner})"
        if open_shell:
            notes.append(
                f"Open-shell {canon}: this input uses a UHF reference, QuantUI "
                "used ROHF, so the energies differ slightly."
            )
            return f"U{keyword}", notes
        return keyword, notes
    return (f"U{keyword}" if open_shell else keyword), notes


def _job_keywords(
    calc_type: str, *, nstates: int, opt_first: bool, notes: List[str]
) -> List[str]:
    if calc_type in _UNSUPPORTED_CALC_TYPES:
        raise GaussianExportError(_UNSUPPORTED_CALC_TYPES[calc_type])
    if calc_type == "single_point":
        if opt_first:
            # The last point of an optimization *is* the single point.
            return ["Opt"]
        return ["SP"]
    if calc_type == "geometry_opt":
        return ["Opt"]
    if calc_type == "frequency":
        return ["Opt", "Freq"] if opt_first else ["Freq"]
    if calc_type == "tddft":
        if opt_first:
            notes.append(
                "Optimize first in a separate job (export a Geometry Opt "
                "input): Opt with TD in one route optimizes the excited state."
            )
        return [f"TD(NStates={int(nstates)})"]
    if calc_type == "nmr":
        if opt_first:
            notes.append(
                "Optimize first in a separate job (export a Geometry Opt input)."
            )
        return ["NMR"]
    if calc_type == "transition_state":
        # QuantUI checks the TS with a frequency calculation afterwards.
        return ["Opt=(TS,CalcFC,NoEigenTest)", "Freq"]
    if calc_type == "irc":
        notes.append("IRC starts from a transition-state geometry.")
        return ["IRC=(CalcFC)"]
    raise GaussianExportError(f"Calculation type {calc_type!r} cannot be exported.")


def gaussian_route(
    method: str,
    basis: str,
    calc_type: str = "single_point",
    *,
    multiplicity: int = 1,
    solvent: Optional[str] = None,
    nstates: int = 10,
    opt_first: bool = False,
) -> Tuple[str, List[str]]:
    """The ``#`` route line for a QuantUI setup, plus notes for the student."""
    canon_method = _canonical(method, GAUSSIAN_METHODS)
    if canon_method in config.POST_HF_METHODS and (
        calc_type != "single_point" or opt_first
    ):
        raise GaussianExportError(
            f"QuantUI runs {canon_method} as a single point only. Pick Single "
            "Point, or a DFT method for this calculation type."
        )
    method_kw, notes = gaussian_method_keyword(method, multiplicity)
    if calc_type == "tddft" and canon_method in ("RHF", "UHF"):
        notes.append("TD on Hartree-Fock is TDHF (RPA), as in QuantUI.")
    basis_kw = gaussian_basis_keyword(basis)
    parts = [f"{method_kw}/{basis_kw}"]
    if needs_spherical_d(basis):
        parts.append("5D 7F")
    extra = _METHOD_EXTRA.get(canon_method or "")
    if extra:
        parts.append(extra)
    parts += _job_keywords(calc_type, nstates=nstates, opt_first=opt_first, notes=notes)
    if solvent:
        canon_solvent = _canonical(solvent, GAUSSIAN_SOLVENTS)
        if canon_solvent is None:
            raise GaussianExportError(
                f"Solvent {solvent!r} has no SCRF name in QuantUI's export."
            )
        parts.append(f"SCRF=(CPCM,Solvent={GAUSSIAN_SOLVENTS[canon_solvent]})")
    return "# " + " ".join(parts), notes


# Characters kept out of the title line (route / Link 0 syntax); replaced by
# spaces.
_TITLE_FORBIDDEN = re.compile(r"[@#!\-_\\\x00-\x1f]")


def _title_line(title: str) -> str:
    cleaned = _TITLE_FORBIDDEN.sub(" ", str(title or ""))
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned[:80] or "QuantUI export"


def write_gaussian_input(
    atoms: Sequence[str],
    coordinates: Sequence[Sequence[float]],
    *,
    charge: int,
    multiplicity: int,
    method: str,
    basis: str,
    calc_type: str = "single_point",
    solvent: Optional[str] = None,
    nstates: int = 10,
    opt_first: bool = False,
    title: str = "",
) -> GaussianInput:
    """.gjf input text for one geometry and a QuantUI setup.

    Coordinates are Cartesian, in Ångström. Raises
    :class:`GaussianExportError` for a setup that is not one job.
    """
    if not atoms or len(atoms) != len(coordinates):
        raise GaussianExportError("No structure to export.")
    route, notes = gaussian_route(
        method,
        basis,
        calc_type,
        multiplicity=multiplicity,
        solvent=solvent,
        nstates=nstates,
        opt_first=opt_first,
    )
    if not title:
        label = _CALC_TYPE_LABELS.get(calc_type, calc_type)
        title = f"{label} exported from QuantUI"
    lines = [route, "", _title_line(title), "", f"{int(charge)} {int(multiplicity)}"]
    for sym, xyz in zip(atoms, coordinates):
        x, y, z = (float(v) for v in xyz)
        lines.append(f" {str(sym):<2s} {x:16.8f} {y:16.8f} {z:16.8f}")
    # The molecule specification ends with a blank line, and the file with a
    # newline after it.
    text = "\n".join(lines) + "\n\n"
    return GaussianInput(text=text, route=route, notes=notes)


def gaussian_input_for_molecule(mol: Any, **kwargs: Any) -> GaussianInput:
    """:func:`write_gaussian_input` for a :class:`~quantui.molecule.Molecule`."""
    label = _CALC_TYPE_LABELS.get(str(kwargs.get("calc_type", "single_point")), "")
    kwargs.setdefault("title", f"{mol.get_formula()} {label} exported from QuantUI")
    return write_gaussian_input(
        list(mol.atoms),
        [list(c) for c in mol.coordinates],
        charge=int(getattr(mol, "charge", 0) or 0),
        multiplicity=int(getattr(mol, "multiplicity", 1) or 1),
        **kwargs,
    )


def gaussian_input_for_saved_result(data: Dict[str, Any], mol: Any) -> GaussianInput:
    """.gjf input repeating a saved History result at its stored geometry.

    *data* is the result's ``result.json``; *mol* its geometry (the final one
    for an optimization). The number of TD states is the number QuantUI
    returned, else 10.
    """
    calc_type = str(data.get("calc_type") or "single_point")
    nstates = 10
    spectra = data.get("spectra")
    uv = spectra.get("uv_vis") if isinstance(spectra, dict) else None
    energies = uv.get("excitation_energies_ev") if isinstance(uv, dict) else None
    if isinstance(energies, list) and energies:
        nstates = len(energies)
    gi = gaussian_input_for_molecule(
        mol,
        method=str(data.get("method") or ""),
        basis=str(data.get("basis") or ""),
        calc_type=calc_type,
        solvent=data.get("solvent") or None,
        nstates=nstates,
    )
    geom = data.get("geometry")
    if not (isinstance(geom, dict) and "charge" in geom and "multiplicity" in geom):
        gi.notes.append(
            "This result did not save its charge and multiplicity; check the "
            f"'{gi.text.splitlines()[4]}' line before running."
        )
    return gi


def gaussian_filename(formula: str, method: str, basis: str) -> str:
    """``<formula>_<method>_<basis>.gjf`` with filesystem-safe pieces."""
    from .results_storage import _safe_name

    return f"{_safe_name(formula)}_{_safe_name(method)}_{_safe_name(basis)}.gjf"
