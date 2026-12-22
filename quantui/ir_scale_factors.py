"""Suggested IR frequency scale factors from the NIST CCCBDB (DEC-038).

Harmonic frequencies run a few percent above experiment; the usual fix is an
empirical scale factor for the method/basis pair. The IR panel's scale box
stays at 1.0 (unscaled) and this module only *suggests* the CCCBDB value
for the result's method and basis, with its source, so a student can enter
it deliberately.

Values: NIST Computational Chemistry Comparison and Benchmark Database
(CCCBDB), Release 22 (May 2022), NIST Standard Reference Database 101,
"Precomputed vibrational scaling factors",
https://cccbdb.nist.gov/vibscalejustx.asp (read 2026-12-22). Only method and
basis pairs the table lists are included, under QuantUI's names:

- RHF/UHF use the HF row; PBE is CCCBDB's PBEPBE, PBE0 its PBE1PBE and HSE06
  its HSEh1PBE (Gaussian's names for the same functionals).
- wB97X-D3(BJ) has no entry: CCCBDB's wB97X-D is a different functional
  (Chai and Head-Gordon's, with its own D2-type dispersion). CAM-B3LYP,
  M06-L and PBE-D3 are not in the table either.
- Basis sets the table does not list (6-31+G*, 6-31++G**, def2-*, LANL2DZ)
  have no suggestion.
"""

from __future__ import annotations

from typing import Dict, Optional

CCCBDB_SOURCE = "NIST CCCBDB Release 22 (2022)"
CCCBDB_URL = "https://cccbdb.nist.gov/vibscalejustx.asp"

# method -> basis -> scale factor, as CCCBDB lists them (3 decimals).
CCCBDB_SCALE_FACTORS: Dict[str, Dict[str, float]] = {
    "HF": {
        "STO-3G": 0.817,
        "3-21G": 0.906,
        "6-31G": 0.903,
        "6-31G*": 0.899,
        "6-31G**": 0.903,
        "6-311G**": 0.909,
        "cc-pVDZ": 0.908,
        "aug-cc-pVDZ": 0.911,
        "cc-pVTZ": 0.910,
    },
    "B3LYP": {
        "STO-3G": 0.892,
        "3-21G": 0.965,
        "6-31G": 0.962,
        "6-31G*": 0.960,
        "6-31G**": 0.961,
        "6-311G**": 0.967,
        "cc-pVDZ": 0.970,
        "aug-cc-pVDZ": 0.970,
        "cc-pVTZ": 0.967,
    },
    "PBE": {
        "STO-3G": 0.914,
        "3-21G": 0.991,
        "6-31G": 0.986,
        "6-31G*": 0.986,
        "6-31G**": 0.986,
        "6-311G**": 0.991,
        "cc-pVDZ": 0.994,
        "aug-cc-pVDZ": 0.994,
        "cc-pVTZ": 0.993,
    },
    "PBE0": {
        "STO-3G": 0.882,
        "3-21G": 0.960,
        "6-31G": 0.956,
        "6-31G*": 0.950,
        "6-31G**": 0.953,
        "6-311G**": 0.959,
        "cc-pVDZ": 0.962,
        "aug-cc-pVDZ": 0.962,
        "cc-pVTZ": 0.961,
    },
    "M06-2X": {
        "3-21G": 0.959,
        "6-31G*": 0.947,
        "6-31G**": 0.950,
        "cc-pVTZ": 0.955,
    },
    "HSE06": {
        "STO-3G": 0.883,
        "3-21G": 0.963,
        "6-31G": 0.957,
        "6-31G*": 0.951,
        "6-31G**": 0.954,
        "6-311G**": 0.960,
        "cc-pVDZ": 0.962,
        "aug-cc-pVDZ": 0.962,
        "cc-pVTZ": 0.961,
    },
    "MP2": {
        "STO-3G": 0.872,
        "3-21G": 0.955,
        "6-31G": 0.957,
        "6-31G*": 0.943,
        "6-31G**": 0.937,
        "6-311G**": 0.950,
        "cc-pVDZ": 0.953,
        "aug-cc-pVDZ": 0.959,
        "cc-pVTZ": 0.950,
    },
    "CCSD": {
        "3-21G": 0.943,
        "6-31G": 0.943,
        "6-31G*": 0.944,
        "6-31G**": 0.933,
        "cc-pVDZ": 0.947,
        "aug-cc-pVDZ": 0.963,
        "cc-pVTZ": 0.941,
    },
    "CCSD(T)": {
        "3-21G": 0.991,
        "6-31G": 0.943,
        "6-31G*": 0.962,
        "6-31G**": 0.949,
        "6-311G**": 0.965,
        "cc-pVDZ": 0.979,
        "aug-cc-pVDZ": 0.963,
        "cc-pVTZ": 0.975,
    },
}

_METHOD_ALIASES = {"RHF": "HF", "UHF": "HF", "ROHF": "HF"}


def _canonical_basis(basis: str) -> str:
    """``6-31G(d)`` -> ``6-31G*``, ``6-31G(d,p)`` -> ``6-31G**``; else as given."""
    b = basis.strip()
    if b.endswith("(d,p)"):
        return b[: -len("(d,p)")] + "**"
    if b.endswith("(d)"):
        return b[: -len("(d)")] + "*"
    return b


def cccbdb_scale_factor(method: Optional[str], basis: Optional[str]) -> Optional[float]:
    """CCCBDB's scale factor for *method*/*basis*, or None if it lists none."""
    if not method or not basis:
        return None
    m = str(method).strip().upper()
    m = _METHOD_ALIASES.get(m, m)
    row = {k.upper(): v for k, v in CCCBDB_SCALE_FACTORS.items()}.get(m)
    if row is None:
        return None
    b = _canonical_basis(str(basis)).lower()
    for name, factor in row.items():
        if name.lower() == b:
            return factor
    return None


_BASE_HINT = (
    "Calculated (harmonic) frequencies run a few percent high. To compare "
    "with an experimental spectrum, enter the scale factor for your "
    "method and basis — the NIST CCCBDB lists precomputed vibrational "
    "scaling factors. The frequency table is not scaled."
)


def scale_hint_html(
    method: Optional[str], basis: Optional[str], *, color: str = ""
) -> str:
    """The IR panel's scale-factor note, naming CCCBDB's value when it has one."""
    style = f"font-size:12px;{'color:' + color + ';' if color else ''}margin:0 0 6px"
    text = _BASE_HINT
    factor = cccbdb_scale_factor(method, basis)
    if factor is not None:
        import html

        text += (
            f" <b>Suggested for {html.escape(str(method))}/"
            f"{html.escape(str(basis))}: {factor:.3f}</b> "
            f'(<a href="{CCCBDB_URL}" target="_blank" rel="noopener">'
            f"{CCCBDB_SOURCE}</a>). The box stays at 1.000 until you enter it."
        )
    elif method and basis:
        import html

        text += (
            f" CCCBDB lists no factor for {html.escape(str(method))}/"
            f"{html.escape(str(basis))}."
        )
    return f'<p style="{style}">{text}</p>'
