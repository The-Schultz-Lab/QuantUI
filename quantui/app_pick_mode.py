"""Pick modes for the workspace viewer: what a click on the 3D structure does.

With the two-pane workspace on (``app_workspace``), the Calculate tab has no
3D viewer of its own; the pane's viewer is the only one. Three tools pick
atoms by clicking it, so that viewer has an explicit pick mode, exactly one
at a time:

- ``measure`` (normal) — click-to-measure and atom-list selection
  (``app_measurement``);
- ``edit`` — the Edit Structure panel's atom picks (``app_structure_edit``),
  while that panel is open;
- ``scan`` — the PES scan coordinate atoms (``app_pes_pick``), while
  Calc. Type is PES Scan.

Both tools live on the Calculate tab, so a pick mode is entered only while
that tab is selected; on every other tab the viewer measures. A pick mode
shows the Calculate-tab molecule (the input) with atom numbers, and wires the
tool's own click inbox and highlight slot into the viewer — the same click
transport and overlay the tools used on the Calculate tab's viewer, so their
Python handlers are unchanged. A banner at the top of the pane says what a
click does, with a Done button. Leaving the mode puts back what the viewer
showed before (a result stays a result) and clicks measure again.

Done closes Edit Structure, or pauses scan picking; a result arriving while a
pick mode is on also pauses it, so the new result shows normally. While
paused the banner offers a button to pick again; reopening Edit Structure or
choosing PES Scan again also ends the pause.

With the workspace off nothing here applies: the Calculate tab keeps its own
viewer and both tools wire into it as before (``app._refresh_calc_mol_viewer``).
"""

from __future__ import annotations

import html as _html
import logging
from typing import Any, List, Optional

import ipywidgets as widgets

from quantui import theme as _theme
from quantui.app_measurement import (
    MEASURE_INBOX_CLASS,
    _set_readout,
    inject_click_js,
    on_measure_clear,
    reset_picks,
    update_panel_for_backend,
)
from quantui.app_pes_pick import PES_PICK_INBOX_CLASS
from quantui.app_structure_edit import EDIT_PICK_INBOX_CLASS, editing_active

logger = logging.getLogger(__name__)

MODE_MEASURE = "measure"
MODE_EDIT = "edit"
MODE_SCAN = "scan"

BANNER_CLASS = "quantui-ws-pickbar"

_INBOX = {
    MODE_MEASURE: MEASURE_INBOX_CLASS,
    MODE_EDIT: EDIT_PICK_INBOX_CLASS,
    MODE_SCAN: PES_PICK_INBOX_CLASS,
}

_TOOL_NAME = {MODE_EDIT: "Edit Structure", MODE_SCAN: "the PES scan"}

PICK_BANNER_CSS = f"""
/* Pick-mode banner at the top of the workspace pane (app_pick_mode) ----- */
/* .lm-Widget: outranks the layered-tint rule that makes widgets transparent. */
.lm-Widget.{BANNER_CLASS} {{
    background: var(--q-surface-info-bg) !important;
    border: 1px solid var(--q-accent-info);
    border-radius: 6px;
    padding: 4px 6px 4px 10px;
    margin: 0 0 4px;
}}
.lm-Widget.{BANNER_CLASS}.is-paused {{
    background: var(--q-bg-panel) !important;
    border-color: var(--q-border);
}}
"""


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------


def _ws_on(app: Any) -> bool:
    return bool(getattr(app, "_ws_enabled", False))


def pick_mode(app: Any) -> str:
    """The viewer's current pick mode (``measure`` unless a tool owns it)."""
    mode = getattr(app, "_ws_pick_mode", MODE_MEASURE)
    return mode if mode in _INBOX else MODE_MEASURE


def pick_mode_active(app: Any) -> bool:
    """True while a Calculate-tab tool owns the workspace viewer's clicks."""
    return _ws_on(app) and pick_mode(app) != MODE_MEASURE


def inbox_class(mode: str) -> str:
    """Hidden inbox a click (viewer or atom-list row) writes to in *mode*."""
    return _INBOX.get(mode, MEASURE_INBOX_CLASS)


def _on_calculate_tab(app: Any) -> bool:
    tab = getattr(app, "root_tab", None)
    is_tab = getattr(app, "_is_tab", None)
    if tab is None or is_tab is None:
        return False
    return bool(is_tab(tab.selected_index, "calculate"))


def available_tool(app: Any) -> str:
    """The pick tool the Calculate tab offers right now, ignoring a pause.

    Edit Structure wins over a PES scan setup (as on the Calculate viewer).
    """
    if not _ws_on(app) or getattr(app, "_molecule", None) is None:
        return MODE_MEASURE
    if not _on_calculate_tab(app):
        return MODE_MEASURE
    if editing_active(app):
        return MODE_EDIT
    if getattr(getattr(app, "calc_type_dd", None), "value", None) == "PES Scan":
        return MODE_SCAN
    return MODE_MEASURE


def desired_mode(app: Any) -> str:
    if getattr(app, "_ws_pick_paused", False):
        return MODE_MEASURE
    return available_tool(app)


def mode_picks(app: Any, mode: Optional[str] = None) -> List[int]:
    """0-based atoms the *mode*'s tool has picked, in pick order."""
    mode = mode or pick_mode(app)
    if mode == MODE_MEASURE:
        raw = getattr(app, "_measure_picks", None)
        return list(raw) if isinstance(raw, (list, tuple)) else []
    mol = getattr(app, "_molecule", None)
    n = len(getattr(mol, "atoms", []) or []) if mol is not None else 0
    picks: List[int] = []
    try:
        if mode == MODE_EDIT:
            from quantui.app_structure_edit import current_picks

            picks = current_picks(app)
        else:
            from quantui.app_pes_pick import _scan_pick_indices

            picks = list(getattr(app, "_scan_pick_buffer", None) or [])
            if not picks:
                picks = _scan_pick_indices(app)
    except (AttributeError, TypeError, ValueError) as exc:
        logger.debug("pick-mode picks unavailable: %s", exc)
        return []
    return [int(p) for p in picks if 0 <= int(p) < n]


def measuring_off_text(app: Any) -> str:
    """The measurement readout while a tool owns the clicks."""
    tool = _TOOL_NAME.get(pick_mode(app), "a Calculate tool")
    return (
        f"Measuring is off while clicks pick atoms for {tool}. "
        "Press Done above the viewer to measure again."
    )


# ---------------------------------------------------------------------------
# Rendering hook (called by app_workspace.render_viewer)
# ---------------------------------------------------------------------------


def finalize_pick_html(app: Any, html: str, backend: Any) -> str:
    """Wire the active tool's click inbox into the workspace viewer HTML.

    The pick-mode counterpart of ``app_measurement.finalize_analysis_html``:
    the tool's picks are drawn as soon as the viewer exists, and its own
    highlight slot is registered, so the tool's existing highlight pushes
    (``push_scan_highlight`` / Edit Structure's) reach this viewer.
    """
    mode = pick_mode(app)
    app._ws_pick_backend = str(backend)
    app._measure_picks = []
    update_panel_for_backend(app, backend)
    _set_readout(app, measuring_off_text(app))
    if str(backend) == "py3dmol":
        html = inject_click_js(
            html, inbox_class=inbox_class(mode), initial_picks=mode_picks(app, mode)
        )
    refresh_banner(app)  # its text depends on the backend
    return html


# ---------------------------------------------------------------------------
# Switching
# ---------------------------------------------------------------------------


def sync_pick_mode(app: Any) -> None:
    """Enter or leave a pick mode to match the Calculate tab's tools.

    Called whenever one of the inputs changes: Edit Structure opened/closed,
    Calc. Type changed, the root tab changed, a molecule loaded (all reach
    here through ``app._refresh_calc_mol_viewer`` or the tab observer), the
    banner's button, and the workspace setting.
    """
    if not isinstance(getattr(app, "_ws_pick_banner", None), widgets.Widget):
        return
    new = desired_mode(app)
    old = pick_mode(app)
    if new != old:
        _switch(app, old, new)
    refresh_banner(app)


def _switch(app: Any, old: str, new: str) -> None:
    from quantui.app_workspace import refresh_workspace, render_viewer

    if old == MODE_MEASURE:
        app._ws_pick_snapshot = (
            getattr(app, "_analysis_displayed_molecule", None),
            getattr(app, "_ws_source", None),
            str(getattr(app, "_ws_result_label", "") or ""),
        )
    app._ws_pick_mode = new
    _log("pick_mode_changed", f"{old}->{new}")
    if new == MODE_MEASURE:
        _restore_view(app, render=True)
    else:
        mol = app._molecule
        app._ws_source = "input"
        if not render_viewer(app, mol, keep_picks=False):
            app._analysis_displayed_molecule = mol
    refresh_workspace(app)


def _restore_view(app: Any, *, render: bool) -> None:
    """Put back what the viewer showed before the pick mode began."""
    snap = getattr(app, "_ws_pick_snapshot", None)
    app._ws_pick_snapshot = None
    mol, source, label = snap if snap else (None, None, "")
    if source == "result" and mol is not None:
        app._ws_source = "result"
        app._ws_result_label = label
        target = mol
    else:
        target = getattr(app, "_molecule", None)
        app._ws_source = "input" if target is not None else None
    reset_picks(app)
    if render and target is not None:
        from quantui.app_workspace import render_viewer

        if render_viewer(app, target, keep_picks=False):
            return
    app._analysis_displayed_molecule = target


def leave_pick_mode(app: Any, *, render: bool = True) -> None:
    """Back to normal (measure) mode now; used when the layout is switched off."""
    if pick_mode(app) == MODE_MEASURE:
        return
    app._ws_pick_mode = MODE_MEASURE
    _log("pick_mode_changed", "left")
    _restore_view(app, render=render)
    refresh_banner(app)


def pause_for_result(app: Any) -> None:
    """A result is about to be drawn: stop picking so it shows normally.

    Called by ``app_visualization.show_result_3d`` before it renders into the
    workspace viewer. The pre-pick view is dropped (the result replaces it).
    """
    if not pick_mode_active(app):
        return
    app._ws_pick_mode = MODE_MEASURE
    app._ws_pick_snapshot = None
    app._ws_pick_paused = True
    _log("pick_mode_changed", "paused for a result")
    refresh_banner(app)


def forget_view(app: Any) -> None:
    """A run started: leaving the pick mode later shows the input, not the
    previous result (which the run replaces)."""
    if pick_mode_active(app):
        app._ws_pick_snapshot = None


def tool_entered(app: Any) -> None:
    """Edit Structure opened or PES Scan chosen: a pause no longer applies."""
    app._ws_pick_paused = False


def on_banner_button(app: Any) -> None:
    """Done (leave the pick mode) or Pick atoms (resume after a pause)."""
    if pick_mode_active(app):
        if pick_mode(app) == MODE_EDIT:
            # Leaving Edit Structure: close its panel (its observer syncs).
            app._edit_accordion.selected_index = None
            sync_pick_mode(app)
            return
        app._ws_pick_paused = True
    else:
        app._ws_pick_paused = False
    sync_pick_mode(app)


def on_clear_selection(app: Any) -> None:
    """The atom list's Clear selection button, for whichever mode is on."""
    mode = pick_mode(app) if pick_mode_active(app) else MODE_MEASURE
    if mode == MODE_EDIT:
        from quantui.app_structure_edit import on_clear_picks

        on_clear_picks(app)
    elif mode == MODE_SCAN:
        from quantui.app_pes_pick import clear_pes_pick

        clear_pes_pick(app)
    else:
        on_measure_clear(app)


def notify_pick_views(app: Any) -> None:
    """A tool's picks changed: redraw the atom list, footer and banner."""
    if not pick_mode_active(app):
        return
    from quantui.app_workspace import sync_selection_views

    sync_selection_views(app)
    refresh_banner(app)


# ---------------------------------------------------------------------------
# Banner
# ---------------------------------------------------------------------------


def build_pick_banner(app: Any, *, layout_fn: Any) -> None:
    """The "Clicking picks atoms for …  [Done]" strip (hidden in measure mode)."""
    app._ws_pick_mode = MODE_MEASURE
    app._ws_pick_paused = False
    app._ws_pick_snapshot = None
    app._ws_pick_backend = "py3dmol"
    app._ws_pick_banner_html = widgets.HTML(
        value="", layout=layout_fn(flex="1 1 auto", min_width="0")
    )
    app._ws_pick_btn = widgets.Button(
        description="Done",
        icon="check",
        tooltip="Stop picking atoms; clicks measure again",
        layout=layout_fn(
            width="auto", min_width="84px", height="28px", flex="0 0 auto"
        ),
    )
    app._ws_pick_banner = widgets.HBox(
        [app._ws_pick_banner_html, app._ws_pick_btn],
        layout=layout_fn(align_items="center", gap="8px", display="none"),
    )
    app._ws_pick_banner.add_class(BANNER_CLASS)
    app._ws_pick_btn.on_click(lambda _b: on_banner_button(app))


def banner_text(app: Any) -> tuple:
    """(state, html, button label) — state is ``active``, ``paused`` or ``""``."""
    body = f"font-size:12px;color:{_theme.css.TEXT_BODY};line-height:1.35"
    if pick_mode_active(app):
        mode = pick_mode(app)
        tool = _TOOL_NAME[mode]
        if mode == MODE_EDIT:
            how = "up to 4; click a picked atom again to drop it"
        else:
            kind = str(getattr(getattr(app, "_scan_type_dd", None), "value", "Bond"))
            need = {"bond": 2, "angle": 3, "dihedral": 4}.get(kind.lower(), 2)
            what = _html.escape(kind.lower())
            how = f"{need} atoms for {'an' if what[:1] in 'aeiou' else 'a'} {what}"
        if getattr(app, "_ws_pick_backend", "py3dmol") != "py3dmol":
            text = (
                f"Atom numbers are shown for <b>{tool}</b>. Picking by clicking "
                "needs the py3Dmol viewer; type the atom numbers instead."
            )
        else:
            text = f"Clicking picks atoms for <b>{tool}</b> ({how})."
        return "active", f'<div style="{body}">{text}</div>', "Done"
    tool_mode = available_tool(app)
    if tool_mode != MODE_MEASURE:
        tool = _TOOL_NAME[tool_mode]
        text = f"Clicks measure. To pick atoms for <b>{tool}</b> by clicking:"
        return "paused", f'<div style="{body}">{text}</div>', "Pick atoms"
    return "", "", "Done"


def refresh_banner(app: Any) -> None:
    banner = getattr(app, "_ws_pick_banner", None)
    if not isinstance(banner, widgets.Widget):
        return
    state, text, label = banner_text(app)
    banner.layout.display = "" if state else "none"
    if state == "paused":
        banner.add_class("is-paused")
    else:
        banner.remove_class("is-paused")
    app._ws_pick_banner_html.value = text
    btn = app._ws_pick_btn
    btn.description = label
    btn.icon = "check" if state == "active" else "mouse-pointer"
    btn.tooltip = (
        "Stop picking atoms; clicks measure again"
        if state == "active"
        else "Clicks in the viewer pick atoms for this tool again"
    )


def _log(event: str, detail: str = "") -> None:
    try:
        from quantui import calc_log as _clog

        _clog.log_event(event, detail)
    except OSError as exc:
        logger.debug("pick-mode log failed: %s", exc)


__all__ = [
    "BANNER_CLASS",
    "MODE_EDIT",
    "MODE_MEASURE",
    "MODE_SCAN",
    "PICK_BANNER_CSS",
    "available_tool",
    "banner_text",
    "build_pick_banner",
    "desired_mode",
    "finalize_pick_html",
    "forget_view",
    "inbox_class",
    "leave_pick_mode",
    "measuring_off_text",
    "mode_picks",
    "notify_pick_views",
    "on_banner_button",
    "on_clear_selection",
    "pause_for_result",
    "pick_mode",
    "pick_mode_active",
    "refresh_banner",
    "sync_pick_mode",
    "tool_entered",
]
