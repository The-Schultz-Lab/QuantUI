"""2-D relaxed scan: Calculate-tab controls and the PES Scan panel's map.

A 2-D scan is a PES Scan with a second coordinate switched on. Coordinate 1
is the existing scan set-up (type, atoms, Start/Stop/Points); coordinate 2
gets its own type, atoms (typed as numbers), range and point count. The grid
is capped at :data:`quantui.pes_scan_2d.MAX_2D_GRID_POINTS`.

All atom numbers shown to the user are 1-based, as everywhere in QuantUI;
:class:`~quantui.pes_scan_2d.ScanAxis` holds 0-based indices.
"""

from __future__ import annotations

import html
import re
from typing import Any, List, Optional, Tuple

import ipywidgets as widgets

from . import theme as _theme
from .plotly_embed import figure_html as _plotly_figure_html

_TYPE_ATOMS = {"Bond": 2, "Angle": 3, "Dihedral": 4}


def _muted(text: str) -> str:
    return (
        f'<span style="font-size:12px;color:{_theme.css.TEXT_SECONDARY}">'
        f"{text}</span>"
    )


def build_scan2d_widgets(app: Any, layout_fn: Any) -> None:
    """Create the second-coordinate controls (hidden until switched on)."""
    app._scan_2d_cb = widgets.Checkbox(
        value=False,
        description="Add a second coordinate (2-D scan)",
        indent=False,
        layout=layout_fn(width="auto"),
        tooltip="Scan a grid of two coordinates; every grid point is a "
        "constrained optimization",
    )
    app._scan2_type_dd = widgets.Dropdown(
        options=list(_TYPE_ATOMS),
        value="Angle",
        description="Coordinate 2:",
        style={"description_width": "95px"},
        layout=layout_fn(width="235px"),
    )
    app._scan2_atoms_txt = widgets.Text(
        value="",
        placeholder="e.g. 2 1 3",
        description="Atoms:",
        style={"description_width": "50px"},
        layout=layout_fn(width="200px"),
        tooltip="Atom numbers of coordinate 2 in order (angle: vertex in the "
        "middle), separated by spaces or commas",
    )
    app._scan2_start = widgets.FloatText(
        value=95.0,
        step=1.0,
        description="Start:",
        style={"description_width": "40px"},
        layout=layout_fn(width="140px"),
    )
    app._scan2_stop = widgets.FloatText(
        value=115.0,
        step=1.0,
        description="Stop:",
        style={"description_width": "40px"},
        layout=layout_fn(width="140px"),
    )
    app._scan2_unit_lbl = widgets.HTML(_muted("°"))
    app._scan2_steps = widgets.BoundedIntText(
        value=5,
        min=2,
        max=40,
        description="Points:",
        style={"description_width": "50px"},
        layout=layout_fn(width="120px"),
    )
    app._scan2_suggest_btn = widgets.Button(
        description="Suggest range",
        icon="magic",
        tooltip="Fill coordinate 2's Start/Stop from the current geometry",
        layout=layout_fn(width="130px"),
    )
    app._scan2_info_html = widgets.HTML(value="")
    app._scan2_box = widgets.VBox(
        [
            widgets.HBox(
                [app._scan2_type_dd, app._scan2_atoms_txt],
                layout=layout_fn(gap="6px", align_items="center", flex_wrap="wrap"),
            ),
            widgets.HBox(
                [
                    app._scan2_start,
                    app._scan2_stop,
                    app._scan2_unit_lbl,
                    app._scan2_steps,
                    app._scan2_suggest_btn,
                ],
                layout=layout_fn(gap="4px", align_items="center", flex_wrap="wrap"),
            ),
            app._scan2_info_html,
        ],
        layout=layout_fn(
            display="none",
            margin="2px 0 6px 0",
            padding="4px 0 4px 10px",
            border_left=f"3px solid {_theme.css.BORDER}",
        ),
    )


def wire_scan2d(app: Any) -> None:
    """Observers for the second-coordinate controls."""
    app._scan_2d_cb.observe(
        app._safe_cb(lambda _c: on_scan2d_toggled(app)), names="value"
    )
    app._scan2_type_dd.observe(
        app._safe_cb(lambda c: on_scan2_type_changed(app, c)), names="value"
    )
    for w in (
        app._scan2_atoms_txt,
        app._scan2_start,
        app._scan2_stop,
        app._scan2_steps,
        app._scan_steps,
        app._scan_type_dd,
        app._scan_atom1,
        app._scan_atom2,
        app._scan_atom3,
        app._scan_atom4,
    ):
        w.observe(app._safe_cb(lambda _c: refresh_scan2d_info(app)), names="value")
    app._scan2_suggest_btn.on_click(
        app._safe_cb(lambda _b: apply_suggested_scan2_range(app))
    )


def scan2d_enabled(app: Any) -> bool:
    cb = getattr(app, "_scan_2d_cb", None)
    return bool(cb is not None and cb.value)


def parse_atom_numbers(text: str) -> List[int]:
    """``"2 1 3"`` / ``"2,1,3"`` → ``[2, 1, 3]``; ValueError for anything else."""
    parts = [p for p in re.split(r"[\s,;–-]+", str(text or "").strip()) if p]
    try:
        return [int(p) for p in parts]
    except ValueError as exc:
        raise ValueError(
            f"Coordinate 2 atoms must be whole numbers, got {text!r}."
        ) from exc


def _default_scan2_atoms(app: Any, scan2_type: str) -> List[int]:
    """A sensible coordinate 2 that differs from coordinate 1."""
    from .pes_scan_ui import default_atom_selection

    mol = getattr(app, "_molecule", None)
    n = len(mol.atoms) if mol is not None else 0
    nums = default_atom_selection(n, scan2_type.lower())[: _TYPE_ATOMS[scan2_type]]
    try:
        from .app_runflow import _selected_scan_atoms

        first = _selected_scan_atoms(app)
    except Exception:  # noqa: BLE001 — optional probe: no coordinate 1 yet
        first = []
    same_type = app._scan_type_dd.value == scan2_type
    if same_type and (nums == first or nums == first[::-1]) and n >= 3:
        # e.g. two bonds: the second one from the same central atom.
        if scan2_type == "Bond":
            nums = [1, 3]
    return nums


def on_scan2d_toggled(app: Any) -> None:
    on = scan2d_enabled(app)
    app._scan2_box.layout.display = "" if on else "none"
    if on:
        # Coordinate 2 uses linear spacing, and so does coordinate 1 in a
        # 2-D scan (the grid is rectangular in both coordinates).
        if getattr(app, "_scan_grid_dd", None) is not None:
            app._scan_grid_dd.value = "linear"
        if not str(app._scan2_atoms_txt.value).strip():
            nums = _default_scan2_atoms(app, app._scan2_type_dd.value)
            app._scan2_atoms_txt.value = " ".join(str(n) for n in nums)
            apply_suggested_scan2_range(app)
    refresh_scan2d_info(app)


def on_scan2_type_changed(app: Any, change: Any) -> None:
    st = app._scan2_type_dd.value
    app._scan2_unit_lbl.value = _muted("Å" if st == "Bond" else "°")
    step = 0.1 if st == "Bond" else (1.0 if st == "Angle" else 5.0)
    app._scan2_start.step = step
    app._scan2_stop.step = step
    nums = _default_scan2_atoms(app, st)
    app._scan2_atoms_txt.value = " ".join(str(n) for n in nums)
    apply_suggested_scan2_range(app)


def apply_suggested_scan2_range(app: Any) -> None:
    from .pes_scan_ui import suggest_scan_range

    mol = getattr(app, "_molecule", None)
    st = app._scan2_type_dd.value
    try:
        nums = parse_atom_numbers(app._scan2_atoms_txt.value)
    except ValueError:
        nums = []
    lo, hi = suggest_scan_range(mol, st, nums)
    nd = 3 if st == "Bond" else 1
    app._scan2_start.value = round(float(lo), nd)
    app._scan2_stop.value = round(float(hi), nd)
    refresh_scan2d_info(app)


def scan_axes_from_app(app: Any) -> Tuple[Any, Any]:
    """Both :class:`ScanAxis` from the Calculate-tab widgets (0-based atoms)."""
    from .app_runflow import _selected_scan_atoms
    from .pes_scan_2d import ScanAxis

    axis1 = ScanAxis(
        scan_type=str(app._scan_type_dd.value).lower(),
        atom_indices=[n - 1 for n in _selected_scan_atoms(app)],
        start=float(app._scan_start.value),
        stop=float(app._scan_stop.value),
        steps=int(app._scan_steps.value),
    )
    axis2 = ScanAxis(
        scan_type=str(app._scan2_type_dd.value).lower(),
        atom_indices=[n - 1 for n in parse_atom_numbers(app._scan2_atoms_txt.value)],
        start=float(app._scan2_start.value),
        stop=float(app._scan2_stop.value),
        steps=int(app._scan2_steps.value),
    )
    return axis1, axis2


def validate_scan2d_before_run(app: Any) -> List[str]:
    """Problems with the 2-D set-up (empty = OK to run)."""
    from .pes_scan_2d import scan_2d_problems

    mol = getattr(app, "_molecule", None)
    if mol is None or not mol.atoms:
        return ["Load a molecule before running a PES scan."]
    try:
        axis1, axis2 = scan_axes_from_app(app)
    except ValueError as exc:
        return [str(exc)]
    return scan_2d_problems(len(mol.atoms), axis1, axis2)


def scan2d_request_options(app: Any) -> dict:
    """Batch request options for coordinate 2 (``scan2_*``, 0-based atoms)."""
    _a1, axis2 = scan_axes_from_app(app)
    return {
        "scan2_type": axis2.scan_type,
        "scan2_atom_indices": list(axis2.atom_indices),
        "scan2_start": float(axis2.start),
        "scan2_stop": float(axis2.stop),
        "scan2_steps": int(axis2.steps),
    }


def scan2d_settings(app: Any) -> dict:
    """Widget values stored with a checkpoint, restored on resume."""
    return {
        "scan_2d": True,
        "scan2_type": app._scan2_type_dd.value,
        "scan2_atoms": str(app._scan2_atoms_txt.value),
        "scan2_start": float(app._scan2_start.value),
        "scan2_stop": float(app._scan2_stop.value),
        "scan2_steps": int(app._scan2_steps.value),
    }


def scan2d_identity_extra(app: Any) -> tuple:
    """Checkpoint identity parts that tell 2-D scans apart."""
    import json

    try:
        axis1, axis2 = scan_axes_from_app(app)
    except ValueError:
        return ("2d", str(app._scan2_atoms_txt.value))
    return ("2d", json.dumps([axis1.to_dict(), axis2.to_dict()], sort_keys=True))


def refresh_scan2d_info(app: Any) -> None:
    """Coordinate 2's current value and the grid size (or what is wrong)."""
    if not scan2d_enabled(app):
        return
    from .pes_scan_2d import MAX_2D_GRID_POINTS
    from .pes_scan_ui import current_coordinate_value

    mol = getattr(app, "_molecule", None)
    st = app._scan2_type_dd.value
    parts: List[str] = []
    try:
        nums = parse_atom_numbers(app._scan2_atoms_txt.value)
    except ValueError as exc:
        nums = []
        parts.append(html.escape(str(exc)))
    need = _TYPE_ATOMS[st]
    if nums and len(nums) != need:
        parts.append(f"A {st.lower()} needs {need} atom numbers.")
    else:
        cur = current_coordinate_value(mol, st, nums) if nums else None
        if cur is not None:
            parts.append(f"<b>Current value:</b> {cur[0]:.3f} {cur[1]}")
    n1, n2 = int(app._scan_steps.value), int(app._scan2_steps.value)
    n = n1 * n2
    grid = (
        f"Grid: {n1} × {n2} = <b>{n}</b> constrained optimizations "
        "(linear spacing in both coordinates)"
    )
    if n > MAX_2D_GRID_POINTS:
        grid = (
            f'<span style="color:{_theme.css.ACCENT_ERROR}">{grid} — over the '
            f"limit of {MAX_2D_GRID_POINTS}; use fewer points.</span>"
        )
    parts.append(grid)
    app._scan2_info_html.value = _muted(" · ".join(parts))


def restore_scan2d_settings(app: Any, settings: dict) -> None:
    """Re-apply stored 2-D settings (checkpoint restore)."""
    if not settings.get("scan_2d") or getattr(app, "_scan_2d_cb", None) is None:
        return
    app._scan2_type_dd.value = settings.get("scan2_type", app._scan2_type_dd.value)
    app._scan2_atoms_txt.value = str(settings.get("scan2_atoms", ""))
    app._scan_2d_cb.value = True
    for key, attr in (
        ("scan2_start", "_scan2_start"),
        ("scan2_stop", "_scan2_stop"),
        ("scan2_steps", "_scan2_steps"),
    ):
        if key in settings:
            getattr(app, attr).value = settings[key]
    refresh_scan2d_info(app)


# ---------------------------------------------------------------------------
# Analysis: the PES Scan panel's map
# ---------------------------------------------------------------------------


def show_pes_scan_2d_result(app: Any, result: Any) -> bool:
    """Render the contour map (click a point → its geometry) and keep the
    result for "Save min geometry" and "Copy data"."""
    from .app_visualization import _show_plot_error
    from .pes_scan_2d_plot import build_pes_2d_figure, click_link_js

    app._last_pes_result = result
    link = bool(getattr(result, "coordinates_list", None))
    try:
        fig = build_pes_2d_figure(result, link_hint=link)
        app._apply_plotly_theme(fig)
        app._last_pes_fig = fig
        div_id = "quantui-pes-plot"
        plot_html = _plotly_figure_html(
            fig, full_html=False, config={"responsive": True}, div_id=div_id
        )
        if link:
            plot_html += click_link_js(div_id, len(result.values2))
        app._set_html_output(app._pes_plot_html, plot_html)
        from .app_pane_views import set_pes_linked

        set_pes_linked(app, link)
    except Exception as exc:  # noqa: BLE001 — shown in the panel
        app._last_pes_fig = None
        _show_plot_error(app, getattr(app, "_pes_plot_html", None), "2-D PES map", exc)
    return True


def history_result_from_block(
    block: dict, ctx: Any, frames: Optional[list] = None
) -> Any:
    """A :class:`PESScan2DResult` for a saved result (Analysis/History)."""
    from .pes_scan_2d import pes_scan_2d_from_spectra

    return pes_scan_2d_from_spectra(
        block,
        formula=str(getattr(ctx, "formula", "") or ""),
        method=str(getattr(ctx, "method", "") or ""),
        basis=str(getattr(ctx, "basis", "") or ""),
        frames=frames,
    )
