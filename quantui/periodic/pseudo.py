"""Pseudopotentials for plane-wave runs: the SSSP efficiency library.

QuantUI does not ship pseudopotential files (63 MB, and GPL-3.0). It ships the
SSSP 1.1.2 PBE *efficiency* table — which file to use for each element and its
recommended wavefunction/density cutoffs — and finds the files on disk:

1. an explicit ``pseudo_dir`` (run option or argument),
2. ``$QUANTUI_PSEUDO_DIR``, then ``$ESPRESSO_PSEUDO``,
3. ``<prefix>/share/sssp/efficiency`` for the active conda/venv prefix and for
   the prefix that holds ``pw.x`` (where conda-forge's ``sssp`` package puts
   them: ``conda install -c conda-forge qe sssp``).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

SSSP_TABLE_FILE = "sssp_efficiency_1.1.2.json"
PSEUDO_FAMILY = "SSSP-efficiency"

#: Fallback cutoffs (Ry) for a pseudopotential that is not in the SSSP table.
FALLBACK_ECUTWFC = 50.0
FALLBACK_DUAL = 8.0


class PseudoError(RuntimeError):
    """A pseudopotential directory or file is missing."""


@dataclass(frozen=True)
class PseudoChoice:
    """The pseudopotentials and cutoffs chosen for one structure."""

    pseudo_dir: str
    files: Dict[str, str]  # element → file name
    ecutwfc: float  # Ry
    ecutrho: float  # Ry
    family: str
    warnings: tuple = ()


@lru_cache(maxsize=1)
def _table_json() -> Dict[str, Any]:
    path = Path(__file__).resolve().parent.parent / "data" / "pseudo" / SSSP_TABLE_FILE
    return dict(json.loads(path.read_text(encoding="utf-8")))


def sssp_table() -> Dict[str, Dict[str, Any]]:
    """Element → ``{filename, md5, ecutwfc, ecutrho}`` from the bundled table."""
    return dict(_table_json()["elements"])


def sssp_source() -> str:
    return str(_table_json().get("source", ""))


def _candidate_dirs(pw_command: Optional[str] = None) -> List[Path]:
    cands: List[Path] = []
    for var in ("QUANTUI_PSEUDO_DIR", "ESPRESSO_PSEUDO"):
        val = os.environ.get(var)
        if val:
            cands.append(Path(val).expanduser())
    prefixes: List[Path] = []
    for var in ("CONDA_PREFIX",):
        val = os.environ.get(var)
        if val:
            prefixes.append(Path(val))
    prefixes.append(Path(sys.prefix))
    exe = shutil.which(pw_command or "pw.x")
    if exe:
        prefixes.append(Path(exe).resolve().parent.parent)
    for prefix in prefixes:
        cands.append(prefix / "share" / "sssp" / "efficiency")
    cands.append(Path.home() / ".quantui" / "pseudo" / "sssp-efficiency")
    seen: List[Path] = []
    for c in cands:
        if c not in seen:
            seen.append(c)
    return seen


def find_pseudo_dir(
    explicit: Optional[str] = None, *, pw_command: Optional[str] = None
) -> Optional[Path]:
    """First existing pseudopotential directory, or ``None``."""
    if explicit:
        p = Path(explicit).expanduser()
        if not p.is_dir():
            raise PseudoError(f"Pseudopotential folder not found: {p}")
        return p
    for cand in _candidate_dirs(pw_command):
        if cand.is_dir():
            return cand
    return None


_ELEMENT_PREFIX = re.compile(r"^([A-Z][a-z]?)(?=[._\-])")


def _match_file(element: str, names: Sequence[str]) -> Optional[str]:
    hits = []
    for name in names:
        m = _ELEMENT_PREFIX.match(name)
        if m and m.group(1) == element and name.lower().endswith(".upf"):
            hits.append(name)
    return sorted(hits)[0] if hits else None


def choose_pseudopotentials(
    elements: Sequence[str],
    *,
    pseudo_dir: Optional[str] = None,
    pw_command: Optional[str] = None,
    ecutwfc: Optional[float] = None,
    ecutrho: Optional[float] = None,
) -> PseudoChoice:
    """Pick a pseudopotential per element and the cutoffs for the run.

    The cutoffs are the largest SSSP recommendation among the elements
    present, unless *ecutwfc* / *ecutrho* override them. An element with no
    SSSP entry uses any ``<El>.*.upf`` file in the folder and a conservative
    fallback cutoff, with a warning.
    """
    directory = find_pseudo_dir(pseudo_dir, pw_command=pw_command)
    if directory is None:
        raise PseudoError(
            "No pseudopotential folder found. Install the SSSP library with "
            "'conda install -c conda-forge sssp', or set QUANTUI_PSEUDO_DIR to a "
            "folder of UPF files."
        )
    table = sssp_table()
    present = sorted(os.listdir(directory))
    files: Dict[str, str] = {}
    warnings: List[str] = []
    wfc: List[float] = []
    rho: List[float] = []
    missing: List[str] = []
    for el in dict.fromkeys(elements):
        entry = table.get(el)
        if entry is not None and str(entry["filename"]) in present:
            files[el] = str(entry["filename"])
            wfc.append(float(entry["ecutwfc"]))
            rho.append(float(entry["ecutrho"]))
            continue
        other = _match_file(el, present)
        if other is None:
            missing.append(el)
            continue
        files[el] = other
        warnings.append(
            f"{el}: using {other}, which is not the SSSP efficiency choice; "
            f"cutoffs default to {FALLBACK_ECUTWFC:.0f} Ry unless set by hand."
        )
        wfc.append(FALLBACK_ECUTWFC)
        rho.append(FALLBACK_ECUTWFC * FALLBACK_DUAL)
    if missing:
        raise PseudoError(
            f"No pseudopotential for {', '.join(missing)} in {directory}. "
            "Add a UPF file for each element or point QUANTUI_PSEUDO_DIR elsewhere."
        )
    e_wfc = float(ecutwfc) if ecutwfc else max(wfc)
    e_rho = float(ecutrho) if ecutrho else max(max(rho), 4.0 * e_wfc)
    if e_rho < 4.0 * e_wfc:
        raise PseudoError(
            f"ecutrho ({e_rho:g} Ry) must be at least 4 × ecutwfc ({e_wfc:g} Ry)."
        )
    family = PSEUDO_FAMILY if not warnings else f"{PSEUDO_FAMILY} + custom"
    return PseudoChoice(
        pseudo_dir=str(directory),
        files=files,
        ecutwfc=e_wfc,
        ecutrho=e_rho,
        family=family,
        warnings=tuple(warnings),
    )
