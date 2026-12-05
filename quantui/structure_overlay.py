"""Superimpose two saved structures of the same molecule.

Two results whose atoms are the same elements in the same order are
superimposed with the Kabsch fit in :func:`quantui.ts_guess.align_to_reference`
(unweighted, proper rotations only, so a molecule is never turned into its
mirror image). Reported:

* **All-atom RMSD** after the all-atom fit; the second structure is shown in
  that orientation.
* **Heavy-atom RMSD** after a fit on the non-hydrogen atoms alone (the usual
  definition; hydrogens move most and would otherwise dominate the fit).
  ``None`` when the molecule has fewer than two heavy atoms.
* **Largest displacement**: the atom that moves most between the two
  structures in the all-atom fit, and by how much.

Different atom lists raise :class:`ValueError` with a message that says what
differs. Pure functions plus one py3Dmol view builder; nothing is saved.
"""

from __future__ import annotations

import html
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from . import theme as _theme
from .ts_guess import align_to_reference

#: Structures whose all-atom RMSD is below this (Å) are reported as the same.
SAME_STRUCTURE_RMSD_ANG = 0.01


def _norm_symbol(sym: str) -> str:
    s = str(sym).strip()
    return s[:1].upper() + s[1:].lower()


@dataclass
class StructureOverlay:
    """Result of superimposing structure B on structure A."""

    atoms: List[str]
    coords_a: np.ndarray  # (N, 3) Å, as saved
    coords_b_aligned: np.ndarray  # (N, 3) Å, B moved onto A
    rmsd_all_ang: float
    rmsd_heavy_ang: Optional[float]
    displacements_ang: np.ndarray  # (N,) per-atom |A - B_aligned|

    @property
    def max_displacement_index(self) -> int:
        return int(np.argmax(self.displacements_ang)) if len(self.atoms) else -1

    @property
    def max_displacement_ang(self) -> float:
        return float(np.max(self.displacements_ang)) if len(self.atoms) else 0.0

    @property
    def max_displacement_atom(self) -> str:
        i = self.max_displacement_index
        return f"{self.atoms[i]}{i + 1}" if i >= 0 else "—"


def check_same_atoms(atoms_a: Sequence[str], atoms_b: Sequence[str]) -> None:
    """Raise ``ValueError`` unless both lists are the same elements in order."""
    a = [_norm_symbol(x) for x in atoms_a]
    b = [_norm_symbol(x) for x in atoms_b]
    if len(a) != len(b):
        raise ValueError(
            f"The two structures have different numbers of atoms ({len(a)} and "
            f"{len(b)}). A structure overlay needs the same atoms in the same "
            "order."
        )
    if sorted(a) != sorted(b):
        raise ValueError(
            "The two structures contain different atoms, so they cannot be "
            "superimposed atom by atom."
        )
    mismatched = [i + 1 for i, (x, y) in enumerate(zip(a, b)) if x != y]
    if mismatched:
        shown = ", ".join(str(i) for i in mismatched[:6])
        more = "…" if len(mismatched) > 6 else ""
        raise ValueError(
            "The two structures list their atoms in a different order "
            f"(element differs at atom {shown}{more}). Atom i of one structure "
            "must be the same atom as atom i of the other."
        )


def overlay_structures(
    atoms_a: Sequence[str],
    coords_a: Any,
    atoms_b: Sequence[str],
    coords_b: Any,
) -> StructureOverlay:
    """Superimpose B on A; raises ``ValueError`` for different atom lists."""
    check_same_atoms(atoms_a, atoms_b)
    a = np.asarray(coords_a, dtype=float).reshape(-1, 3)
    b = np.asarray(coords_b, dtype=float).reshape(-1, 3)
    if len(a) != len(atoms_a) or len(b) != len(atoms_b):
        raise ValueError("Each structure needs one x, y, z row per atom.")
    if len(a) == 0:
        raise ValueError("The structures have no atoms.")
    moved, rmsd = align_to_reference(a, b)
    moved = np.asarray(moved, dtype=float)
    disp = np.linalg.norm(moved - a, axis=1)
    atoms = [_norm_symbol(x) for x in atoms_a]
    heavy = [i for i, s in enumerate(atoms) if s not in ("H", "D")]
    rmsd_heavy: Optional[float] = None
    if len(heavy) >= 2:
        _m, rmsd_heavy = align_to_reference(a[heavy], b[heavy])
    return StructureOverlay(
        atoms=atoms,
        coords_a=a,
        coords_b_aligned=moved,
        rmsd_all_ang=float(rmsd),
        rmsd_heavy_ang=None if rmsd_heavy is None else float(rmsd_heavy),
        displacements_ang=disp,
    )


# ── Geometry of a saved result ──────────────────────────────────────────────


def saved_structure(
    result_dir: Optional[Path], data: Mapping[str, Any]
) -> Optional[Tuple[List[str], List[List[float]]]]:
    """``(atoms, coords)`` (Å) of a saved result's final structure, or None.

    A Geometry Opt's final structure is the last frame of its trajectory
    (its ``geometry`` block can hold the starting structure); every other
    result uses the ``geometry`` block, then a Frequency result's
    ``spectra.molecule``.
    """
    if result_dir is not None and data.get("calc_type") == "geometry_opt":
        try:
            from .results_storage import load_trajectory

            traj, _e = load_trajectory(Path(result_dir))
            if traj:
                last = traj[-1]
                return list(last.atoms), [list(map(float, r)) for r in last.coordinates]
        except (OSError, ValueError, KeyError, TypeError):
            pass  # fall back to the saved geometry block
    geom = data.get("geometry")
    if isinstance(geom, Mapping) and geom.get("atoms") and geom.get("coordinates"):
        return list(geom["atoms"]), [list(map(float, r)) for r in geom["coordinates"]]
    mol = (data.get("spectra") or {}).get("molecule")
    if isinstance(mol, Mapping) and mol.get("atoms") and mol.get("coords"):
        return list(mol["atoms"]), [list(map(float, r)) for r in mol["coords"]]
    return None


# ── Report and 3-D view ─────────────────────────────────────────────────────


def overlay_summary_rows(ov: StructureOverlay) -> List[Tuple[str, str]]:
    """``(label, value)`` rows for the overlay report."""
    heavy = (
        f"{ov.rmsd_heavy_ang:.4f} Å"
        if ov.rmsd_heavy_ang is not None
        else "— (fewer than two non-hydrogen atoms)"
    )
    rows = [
        ("All-atom RMSD", f"{ov.rmsd_all_ang:.4f} Å"),
        ("Heavy-atom RMSD", heavy),
        (
            "Largest displacement",
            f"{ov.max_displacement_ang:.4f} Å (atom {ov.max_displacement_atom})",
        ),
    ]
    if ov.rmsd_all_ang < SAME_STRUCTURE_RMSD_ANG:
        rows.append(("Verdict", "Same structure (all-atom RMSD below 0.01 Å)"))
    return rows


def _xyz_block(atoms: Sequence[str], coords: Any, title: str) -> str:
    lines = [str(len(atoms)), title.replace("\n", " ")]
    for sym, (x, y, z) in zip(atoms, np.asarray(coords, dtype=float)):
        lines.append(f"{sym} {x:.6f} {y:.6f} {z:.6f}")
    return "\n".join(lines) + "\n"


def build_overlay_view(
    ov: StructureOverlay,
    *,
    second_color: str,
    width: int = 560,
    height: int = 420,
    bgcolor: str = "",
) -> Any:
    """py3Dmol view: A in element colours, B translucent in *second_color*.

    The largest-displacement atom of B is labelled. Built with the offline
    view factory (:func:`quantui.viz_assets.make_view`).
    """
    from .viz_assets import make_view, orient_view

    view = make_view(width=width, height=height)
    view.addModel(_xyz_block(ov.atoms, ov.coords_a, "A"), "xyz")
    view.addModel(_xyz_block(ov.atoms, ov.coords_b_aligned, "B"), "xyz")
    view.setStyle({"model": 0}, {"stick": {"radius": 0.15}, "sphere": {"scale": 0.25}})
    view.setStyle(
        {"model": 1},
        {
            "stick": {"radius": 0.12, "color": second_color, "opacity": 0.55},
            "sphere": {"scale": 0.22, "color": second_color, "opacity": 0.55},
        },
    )
    i = ov.max_displacement_index
    if i >= 0 and ov.max_displacement_ang > 1e-3:
        x, y, z = (float(v) for v in ov.coords_b_aligned[i])
        view.addLabel(
            f"{ov.max_displacement_atom}: {ov.max_displacement_ang:.3f} Å",
            {
                "position": {"x": x, "y": y, "z": z},
                "fontSize": 11,
                "backgroundOpacity": 0.6,
            },
        )
    view.setBackgroundColor(bgcolor or _theme.PAGE_BG)
    view.zoomTo()
    orient_view(view, ov.coords_a)
    return view


def overlay_view_html(ov: StructureOverlay, **kwargs: Any) -> str:
    """HTML fragment of :func:`build_overlay_view` (empty string on failure)."""
    view = build_overlay_view(ov, **kwargs)
    make_html = getattr(view, "_make_html", None)
    return str(make_html()) if callable(make_html) else ""


def legend_html(label_a: str, label_b: str, color_a: str, color_b: str) -> str:
    """Two-entry legend naming the structures."""

    def _swatch(color: str, opacity: str) -> str:
        return (
            f'<span style="display:inline-block;width:12px;height:12px;'
            f"border-radius:2px;background:{color};opacity:{opacity};"
            'margin-right:6px;vertical-align:middle"></span>'
        )

    return (
        '<div style="font-size:13px;margin:4px 0 6px">'
        f"{_swatch(color_a, '1')}{html.escape(label_a)} (element colours)"
        "&emsp;"
        f"{_swatch(color_b, '0.55')}{html.escape(label_b)} (translucent, "
        "superimposed)</div>"
    )
