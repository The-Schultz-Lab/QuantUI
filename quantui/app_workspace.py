"""Persistent molecule workspace: a two-pane layout around the root tabs.

Built from plain ipywidgets:

- **Persistent viewer pane** — the Analysis tab's existing 3D viewer
  (``app._analysis_mol_output`` with its click-to-measure panel) is *moved*,
  not copied, into a pane beside the root tabs, so it stays on screen on every
  tab. There is still one viewer and one 3D stack: the same render paths
  (``app_visualization.show_result_3d`` / ``app._rerender_3d_views``) and the
  same router task (``ANALYSIS_STRUCTURE_VIEW``) draw it. Before a result
  exists it previews the molecule loaded on the Calculate tab.
- **View toolbar** — style (two-way ``link`` to the Calculate tab's
  ``viz_style_dd``, so there is one source of truth), atom-index labels,
  reset view, and the existing Analysis backend toggle.
- **Atom list** — read-only table (index, element, x/y/z, plus Mulliken / NPA
  charge columns when the shown result has them).
- **Status footer** — job state, the viewed molecule, the selection.

Selection sync reuses the click-to-measure bridge (``app_measurement``): the
pick chain ``app._measure_picks`` *is* the selection. A viewer click and an
atom-list row click both write the atom index into the same hidden inbox
Textarea, so both go through ``on_measure_inbox_changed``; every pick change
calls :func:`sync_selection_views`, which redraws the list's highlighted rows
and the footer. The 3D highlight is the measurement overlay
(``push_highlight``), py3Dmol only.

With the layout on, this viewer is the only 3D structure viewer: the
Calculate tab's own viewer is hidden, and its two click tools (Edit Structure,
PES scan atom picking) pick on this viewer through an explicit pick mode
(``app_pick_mode``) with a banner at the top of the pane. The Results tab's
viewer is hidden too, and the Populations, Vibrational and Isosurface panels
show their 3D view in the pane instead of a viewer of their own
(``app_pane_views``). Before any structure exists the pane shows one line and
a Load molecule button instead of its controls.

The layout can be switched off (System Settings → Workspace layout,
``ui.workspace_layout``); the viewer block then sits at the top of the
Analysis tab as before, still with the toolbar and atom list, and the
Calculate tab gets its own viewer back.
"""

from __future__ import annotations

import html as _html
import logging
from typing import Any, Dict, Optional, Sequence

import ipywidgets as widgets

from quantui import theme as _theme
from quantui.app_formatters import formula_html
from quantui.app_measurement import MEASURE_INBOX_CLASS
from quantui.app_pick_mode import (
    PICK_BANNER_CSS,
    build_pick_banner,
    inbox_class,
    leave_pick_mode,
    mode_picks,
    on_clear_selection,
    pick_mode,
    pick_mode_active,
    refresh_banner,
    sync_pick_mode,
)
from quantui.config import (
    WORKSPACE_ATOM_LIST_MAX_HEIGHT,
    WORKSPACE_STACK_BELOW_PX,
    WORKSPACE_VIEWER_HEIGHT,
    WORKSPACE_VIEWER_WIDTH,
)

logger = logging.getLogger(__name__)

SHELL_CLASS = "quantui-ws-shell"
PANE_CLASS = "quantui-ws-pane"
MAIN_CLASS = "quantui-ws-main"
TOOLBAR_CLASS = "quantui-ws-toolbar"
BLOCK_CLASS = "quantui-ws-block"
HEAD_CLASS = "quantui-ws-head"
BODY_CLASS = "quantui-ws-body"
ATOM_LIST_CLASS = "quantui-ws-atoms"
FOOTER_CLASS = "quantui-ws-footer"

# Short toolbar labels for the shared style values (viz_style_dd options).
_STYLE_SHORT = {
    "ball+stick": "Ball & stick",
    "stick": "Stick",
    "sphere": "VDW",
    "line": "Line",
}

# Same chrome yellow as the 3D pick highlight (app_measurement), so a picked
# row and a picked atom read as the same thing.
_PICK_BADGE_BG = "#FFEA00"

# The pane holds the viewer frame plus a little padding.
_PANE_WIDTH_PX = WORKSPACE_VIEWER_WIDTH + 24
# Narrow (stacked) layout: the pane body shows the viewer plus this much
# before it scrolls inside itself.
_NARROW_BODY_EXTRA_PX = 40
EMPTY_CLASS = "quantui-ws-empty"

WORKSPACE_CSS = f"""
/* Two-pane workspace (app_workspace) ------------------------------------ */
/* position:sticky (pane, footer) binds to the nearest ancestor with any
   overflow other than visible. Widget boxes default to overflow:auto and the
   notebook output area to auto/hidden, so between the shell and the page's
   real scroller (Voila: #rendered_cells) everything is made visible. Scoped
   with :has() to the output that holds the app; browsers without :has()
   ignore the rule and the pane / footer simply scroll with the page. */
.jp-OutputArea:has(.{SHELL_CLASS}),
.jp-OutputArea-child:has(.{SHELL_CLASS}),
.jp-OutputArea-output:has(.{SHELL_CLASS}),
.jupyter-widgets.widget-box:has(.{SHELL_CLASS}),
.{SHELL_CLASS} {{
    overflow: visible !important;
}}
.widget-hbox.{SHELL_CLASS} {{
    flex-direction: row;
    align-items: flex-start;
    gap: 16px;
}}
.{PANE_CLASS} {{
    /* The pane comes after the tabs in the DOM, so the keyboard reaches the
       tabs first (UX-26); it is still drawn on the left. */
    order: -1;
    flex: 0 0 {_PANE_WIDTH_PX}px;
    width: {_PANE_WIDTH_PX}px;
    max-width: 100%;
    /* Stays in view while a long tab (IR, orbitals) scrolls beside it. */
    position: sticky;
    top: 0;
    align-self: flex-start;
    /* Fits between the app header and the sticky footer when the page is
       at the top. The toolbar + caption head never scrolls; only the body
       (viewer, measurement, atom list) scrolls inside when it is taller. */
    max-height: calc(100vh - 140px);
    overflow: hidden;
    z-index: 2;
    padding-right: 4px;
}}
.{PANE_CLASS} > .{BLOCK_CLASS} {{
    flex: 1 1 auto;
    min-height: 0;
    overflow: hidden !important;
    margin-bottom: 0;
}}
.{PANE_CLASS} .{HEAD_CLASS} {{
    flex: 0 0 auto;
    overflow: visible !important;
}}
.{PANE_CLASS} .{BODY_CLASS} {{
    flex: 1 1 auto;
    min-height: 0;
    overflow-y: auto !important;
    overflow-x: hidden !important;
}}
/* Inside the body nothing may shrink: widget boxes are overflow:auto, so
   a shrunk one would clip its own content instead of the body scrolling. */
.{PANE_CLASS} .{HEAD_CLASS} > *,
.{PANE_CLASS} .{BODY_CLASS} > *,
.{PANE_CLASS} .{BODY_CLASS} .widget-vbox > * {{
    flex-shrink: 0;
}}
.{MAIN_CLASS} {{
    flex: 1 1 0;
    min-width: 0;
}}
@media (max-width: {WORKSPACE_STACK_BELOW_PX - 1}px) {{
    /* Narrow window (Chromebook, small Voila tab): viewer on top, tabs below. */
    .widget-hbox.{SHELL_CLASS} {{
        flex-direction: column !important;
        align-items: stretch;
    }}
    .{PANE_CLASS} {{
        position: static;
        flex: 0 0 auto;
        width: 100%;
        max-height: none;
        overflow: visible;
    }}
    .{PANE_CLASS} > .{BLOCK_CLASS} {{
        overflow: visible !important;
    }}
    /* Compact pane: the viewer shows, measurement and the atom list scroll
       inside the pane, so the tabs start near the top of the window instead
       of 540-1000 px down (UX-9). */
    .{PANE_CLASS} .{BODY_CLASS} {{
        max-height: {WORKSPACE_VIEWER_HEIGHT + _NARROW_BODY_EXTRA_PX}px;
        overflow-y: auto !important;
    }}
    .{MAIN_CLASS} {{
        /* flex-basis 0 in a column would collapse the tabs to zero height. */
        flex: 0 0 auto;
    }}
    /* Tab labels keep their full width ("System Settings" was clipped);
       the bar scrolls sideways instead. */
    .{MAIN_CLASS} .lm-TabBar-content, .{MAIN_CLASS} .p-TabBar-content {{
        flex-wrap: nowrap !important;
        overflow-x: auto !important;
        overflow-y: hidden !important;
    }}
    .{MAIN_CLASS} .lm-TabBar-tab, .{MAIN_CLASS} .p-TabBar-tab {{
        flex: 0 0 auto !important;
        min-width: max-content !important;
    }}
}}
.{TOOLBAR_CLASS} .widget-toggle-buttons .widget-toggle-button {{
    font-size: 12px;
    padding: 0 6px;
}}
.{ATOM_LIST_CLASS} table {{
    border-collapse: collapse;
    width: 100%;
    font-size: 12px;
    font-variant-numeric: tabular-nums;
}}
.{ATOM_LIST_CLASS} th {{
    position: sticky;
    top: 0;
    background: var(--q-bg-panel);
    color: var(--q-text-muted);
    font-weight: 600;
    text-align: right;
    padding: 3px 6px;
    border-bottom: 1px solid var(--q-border);
}}
.{ATOM_LIST_CLASS} td {{
    text-align: right;
    padding: 2px 6px;
    color: var(--q-text-body);
    border-bottom: 1px solid var(--q-surface-muted-bg);
    cursor: pointer;
    white-space: nowrap;
}}
.{ATOM_LIST_CLASS} th:nth-child(2), .{ATOM_LIST_CLASS} td:nth-child(2) {{
    text-align: left;
}}
.{ATOM_LIST_CLASS} tr[data-atom]:hover td {{
    background: var(--q-surface-muted-bg);
}}
.{ATOM_LIST_CLASS} tr.is-picked td {{
    background: var(--q-surface-info-bg);
    color: var(--q-text-strong);
    font-weight: 600;
}}
.quantui-ws-pick {{
    display: inline-block;
    min-width: 14px;
    padding: 0 3px;
    margin-right: 3px;
    border-radius: 7px;
    background: {_PICK_BADGE_BG};
    color: #1e293b;
    font-size: 10px;
    text-align: center;
}}
.{FOOTER_CLASS} {{
    /* A status bar: pinned to the bottom of the window while it scrolls. */
    position: sticky;
    /* Sticky offsets are measured inside the scroller's padding; reach into
       it so page content does not show through below the bar. */
    bottom: -16px;
    padding-bottom: 16px;
    z-index: 3;
    border-top: 1px solid var(--q-border);
    margin-top: 6px;
}}
/* Content scrolls behind the sticky pane and footer, so both must paint.
   The layered-tint chrome makes every widget transparent with !important
   (theme._widget_chrome_css, UXP2.25); two classes outrank its one, so these
   win whatever order the style blocks load in. Without this the status bar
   was see-through and the tab content showed under it. */
.lm-Widget.{PANE_CLASS} {{
    background-color: var(--q-page-bg) !important;
}}
.lm-Widget.{FOOTER_CLASS} {{
    background-color: var(--q-bg-panel) !important;
}}
""" + PICK_BANNER_CSS


# Row click → the active pick mode's inbox (the measure inbox normally; the
# same transport as a viewer click, see app_measurement.inject_click_js).
# Event delegation on the table, so one handler serves every row; single
# quotes only — it sits in a "-quoted attribute. widgets.HTML assigns
# innerHTML, which keeps inline handlers.
def _row_click_js(inbox: str) -> str:
    return (
        "var r=event.target.closest('tr[data-atom]');if(!r){return;}"
        f"var b=document.querySelector('.{inbox} textarea');"
        "if(!b){return;}"
        "b.value=r.getAttribute('data-atom');"
        "b.dispatchEvent(new Event('input',{bubbles:true}));"
    )


_ROW_CLICK_JS = _row_click_js(MEASURE_INBOX_CLASS)

# Remember the freshly rendered viewer's camera so "Reset view" can return
# to it without a Python re-render (which would rebuild the viewer).
_HOME_VIEW_JS = """
(function(){
  var U="__UID__";
  function a(){
    var v=window["viewer_"+U];
    if(!v){ setTimeout(a,50); return; }
    var home=v.getView();
    window.__quantuiWorkspaceReset=function(){
      var w=window["viewer_"+U];
      if(w){ w.setView(home); w.render(); }
    };
  }
  a();
})();
"""

_RESET_PUSH_JS = (
    "(function(){var n=0;function go(){n++;"
    "var f=window.__quantuiWorkspaceReset;"
    "if(f){f();}else if(n<40){setTimeout(go,50);}}go();})();"
)

# Scrolls only the atom list's own box: scrollIntoView would also scroll the
# pane body (and the page), moving the 3D viewer away while atoms are being
# clicked in it.
_SCROLL_PUSH_JS = (
    "(function(){var n=0;function go(){n++;"
    "var c=document.querySelector('.%s');"
    "var r=c&&c.querySelector('tr[data-atom=\"%d\"]');"
    "if(r){var h=c.querySelector('thead');"
    "var top=c.getBoundingClientRect().top+(h?h.getBoundingClientRect().height:0);"
    "var bot=c.getBoundingClientRect().bottom,b=r.getBoundingClientRect();"
    "if(b.top<top){c.scrollTop-=top-b.top;}"
    "else if(b.bottom>bot){c.scrollTop+=b.bottom-bot;}}"
    "else if(n<20){setTimeout(go,50);}}go();})();"
)


# ---------------------------------------------------------------------------
# State helpers
# ---------------------------------------------------------------------------


def workspace_enabled(app: Any) -> bool:
    """True when the two-pane layout is active."""
    return bool(getattr(app, "_ws_enabled", False))


def labels_enabled(app: Any) -> bool:
    """True when the toolbar's atom-index labels toggle is on."""
    tb = getattr(app, "_ws_labels_tb", None)
    return bool(isinstance(tb, widgets.ToggleButton) and tb.value)


def viewer_render_kwargs(app: Any) -> Dict[str, Any]:
    """Extra ``render_molecule_html`` kwargs for the Analysis/workspace viewer.

    The pane is narrower than a tab, so the viewer renders smaller there; the
    single-column fallback keeps the original 600×500 size. A pick mode
    shows atom numbers, as the Calculate viewer did for its tools.
    """
    kwargs: Dict[str, Any] = {
        "show_atom_indices": labels_enabled(app) or pick_mode_active(app)
    }
    if workspace_enabled(app):
        kwargs["width"] = WORKSPACE_VIEWER_WIDTH
        kwargs["height"] = WORKSPACE_VIEWER_HEIGHT
    return kwargs


def _viewed_molecule(app: Any) -> Any:
    return getattr(app, "_analysis_displayed_molecule", None)


def _picks(app: Any) -> list:
    """The selection the list and footer show: the active tool's picks in a
    pick mode, the measurement chain otherwise."""
    if pick_mode_active(app):
        return mode_picks(app)
    raw = getattr(app, "_measure_picks", None)
    return list(raw) if isinstance(raw, (list, tuple)) else []


# ---------------------------------------------------------------------------
# Pure HTML builders (unit-testable without an app)
# ---------------------------------------------------------------------------


def _fmt_charge(value: Any) -> str:
    try:
        return f"{float(value):+.3f}"
    except (TypeError, ValueError):
        return "—"


def atom_list_html(
    molecule: Any,
    picks: Sequence[int] = (),
    *,
    mulliken: Optional[Sequence[float]] = None,
    npa: Optional[Sequence[float]] = None,
    inbox: str = MEASURE_INBOX_CLASS,
) -> str:
    """Read-only atom table: 1-based index, element, x/y/z (Å), charges.

    Picked atoms (0-based ``picks``) are highlighted and carry their pick
    order, matching the numbered chain the measurement readout describes.
    Charge columns appear only when given and the right length. A row click
    writes to *inbox* (the active pick mode's).
    """
    if molecule is None:
        return (
            f'<div style="color:{_theme.css.TEXT_MUTED};font-size:12px;'
            'padding:6px 2px;font-style:italic">No structure to list yet.</div>'
        )
    atoms = list(getattr(molecule, "atoms", []) or [])
    coords = list(getattr(molecule, "coordinates", []) or [])
    n = len(atoms)
    cols = [("#", ""), ("El", ""), ("x (Å)", ""), ("y (Å)", ""), ("z (Å)", "")]
    mull = list(mulliken) if mulliken is not None and len(mulliken) == n else None
    npa_l = list(npa) if npa is not None and len(npa) == n else None
    if mull is not None:
        cols.append(("q Mulliken", "Mulliken partial charge (e)"))
    if npa_l is not None:
        cols.append(("q NPA", "Natural population analysis charge (e)"))
    order = {int(p): k + 1 for k, p in enumerate(picks)}
    head = "".join(
        f'<th title="{_html.escape(tip)}">{_html.escape(name)}</th>'
        for name, tip in cols
    )
    rows = []
    for i in range(n):
        x, y, z = (float(c) for c in coords[i])
        badge = f'<span class="quantui-ws-pick">{order[i]}</span>' if i in order else ""
        cells = [
            f"{badge}{i + 1}",
            _html.escape(str(atoms[i])),
            f"{x:.4f}",
            f"{y:.4f}",
            f"{z:.4f}",
        ]
        if mull is not None:
            cells.append(_fmt_charge(mull[i]))
        if npa_l is not None:
            cells.append(_fmt_charge(npa_l[i]))
        cls = ' class="is-picked"' if i in order else ""
        rows.append(
            f'<tr data-atom="{i}"{cls}>' + "".join(f"<td>{c}</td>" for c in cells)
        )
    return (
        f'<table onclick="{_row_click_js(inbox)}">'
        f"<thead><tr>{head}</tr></thead><tbody>{''.join(rows)}</tbody></table>"
    )


def selection_text(molecule: Any, picks: Sequence[int]) -> str:
    """Footer text for the current selection (plain text, unescaped)."""
    if molecule is None or not picks:
        return "Selected: none — click an atom or a row"
    from quantui.measurement import atom_label, describe_picks

    try:
        if len(picks) == 1:
            i = int(picks[0])
            x, y, z = (float(c) for c in molecule.coordinates[i])
            return f"Selected: {atom_label(molecule, i)} ({x:.3f}, {y:.3f}, {z:.3f} Å)"
        return "Selected: " + describe_picks(molecule, picks).removeprefix("Picked: ")
    except (IndexError, ValueError, ZeroDivisionError) as exc:
        logger.debug("selection text failed: %s", exc)
        return "Selected: " + ", ".join(str(int(p) + 1) for p in picks)


_JOB_COLORS = {
    "idle": _theme.css.TEXT_SUBTLE,
    "starting": _theme.css.ACCENT_WARNING,
    "running": _theme.css.ACCENT_WARNING,
    "done": _theme.css.ACCENT_SUCCESS,
    "warn": _theme.css.ACCENT_WARNING,
    "failed": _theme.css.ACCENT_ERROR,
}


# Job state → status mark shape (UXP2.25): the dot was the same for every
# state, so only its colour told done from failed.
_JOB_KINDS = {
    "idle": "idle",
    "starting": "running",
    "running": "running",
    "done": "success",
    "warn": "warning",
    "failed": "error",
}


def job_state(app: Any) -> tuple[str, str]:
    """(key, label) for the current job: idle / starting / running / done / warn / failed.

    The one status source for both the workspace footer and the header chip
    (UX-4). Read from the existing run state — ``_calc_running``, the
    compute-activity counter (calibration, isosurfaces), the step indicator's
    last two steps (run, results) and the last run's warnings — rather than a
    second copy. "starting" covers the moment between the Run click and the
    run getting under way (UX-34).
    """
    if bool(getattr(app, "_run_starting", False)):
        return "starting", "Starting…"
    if bool(getattr(app, "_calc_running", False)):
        calc = getattr(getattr(app, "calc_type_dd", None), "value", "") or ""
        return "running", f"Running {calc}".strip() + "…"
    if int(getattr(app, "_activity_compute_count", 0) or 0) > 0:
        return "running", "Computing…"
    states = list(getattr(getattr(app, "step_progress", None), "_states", []) or [])
    if len(states) > 2 and states[2] == "fail":
        return "failed", "Failed"
    if len(states) > 3 and states[3] == "done":
        from quantui.log_utils import has_serious_warnings

        if has_serious_warnings(getattr(app, "_last_run_warnings", None) or ()):
            return "warn", "Done — with warnings"
        return "done", "Done"
    return "idle", "Idle"


_CHIP_TOOLTIPS = {
    "idle": "No calculation running.",
    "starting": "The calculation is starting.",
    "running": "A calculation is running.",
    "done": "The last calculation finished.",
    "warn": "The last calculation finished with warnings — see Results.",
    "failed": "The last calculation failed — see Results.",
}


def status_chip_html(key: str, label: str) -> str:
    """The header status chip: a status mark and the job state (UX-4).

    The mark's shape differs per state (UXP2.25), so the chip does not rely
    on colour.

    HTML, not a button: it is not a Tab stop and does not look clickable.
    """
    color = _JOB_COLORS.get(key, _theme.css.TEXT_SUBTLE)
    tip = _html.escape(_CHIP_TOOLTIPS.get(key, label), quote=True)
    return (
        f'<span title="{tip}" style="display:inline-flex;align-items:center;'
        "gap:6px;padding:3px 12px;border-radius:14px;white-space:nowrap;"
        f"border:1px solid {_theme.css.BORDER};font-size:13px;"
        f'color:{_theme.css.TEXT_BODY}">'
        f'<span style="color:{color};display:inline-flex">'
        f"{_theme.status_icon_svg(_JOB_KINDS.get(key, 'idle'))}</span>"
        f"{_html.escape(label)}</span>"
    )


def refresh_status(app: Any) -> None:
    """Redraw the header chip and the footer from :func:`job_state`."""
    chip = getattr(app, "_activity_btn", None)
    if isinstance(chip, widgets.HTML):
        chip.value = status_chip_html(*job_state(app))
    refresh_footer(app)


def footer_html(app: Any) -> str:
    """The status bar: job state · viewed molecule · selection."""
    key, label = job_state(app)
    color = _JOB_COLORS.get(key, _theme.css.TEXT_SUBTLE)
    parts = [
        f'<span style="color:{color};font-weight:600;display:inline-flex;'
        f'align-items:center;gap:5px" title="Job status">'
        f"{_theme.status_icon_svg(_JOB_KINDS.get(key, 'idle'))}"
        f"{_html.escape(label)}</span>"
    ]
    mol = _viewed_molecule(app)
    if mol is not None:
        n = len(getattr(mol, "atoms", []) or [])
        source = getattr(app, "_ws_source", None)
        tag = {"result": "result", "input": "input"}.get(str(source), "")
        parts.append(
            f'<span><b style="color:{_theme.css.TEXT_STRONG}">'
            f"{formula_html(mol.get_formula())}</b> · {n} atom"
            f"{'s' if n != 1 else ''} · charge {int(getattr(mol, 'charge', 0))} · "
            f"mult {int(getattr(mol, 'multiplicity', 1))}"
            + (
                f' <span style="color:{_theme.css.TEXT_SUBTLE}">({tag})</span>'
                if tag
                else ""
            )
            + "</span>"
        )
        if pick_mode_active(app):
            tool = "Edit Structure" if pick_mode(app) == "edit" else "PES scan"
            parts.append(
                f'<span style="color:{_theme.css.ACCENT_INFO};font-weight:600">'
                f"Picking for {tool}</span>"
            )
        parts.append(f"<span>{_html.escape(selection_text(mol, _picks(app)))}</span>")
    else:
        parts.append(
            f'<span style="color:{_theme.css.TEXT_SUBTLE}">No molecule loaded</span>'
        )
    return (
        '<div style="display:flex;flex-wrap:wrap;gap:4px 18px;align-items:center;'
        f'font-size:12px;color:{_theme.css.TEXT_BODY};padding:4px 10px">'
        + "".join(parts)
        + "</div>"
    )


def caption_html(app: Any) -> str:
    """One line above the viewer saying what it shows."""
    mol = _viewed_molecule(app)
    source = getattr(app, "_ws_source", None)
    style = f"font-size:12px;color:{_theme.css.TEXT_SECONDARY};margin:2px 0 4px"
    if mol is None:
        text = "No structure yet — load a molecule on the Calculate tab."
    elif pick_mode_active(app):
        text = (
            f"Input structure <b>{formula_html(mol.get_formula())}</b>, as set up "
            "on the Calculate tab."
        )
    elif source == "input":
        text = (
            f"Input structure <b>{formula_html(mol.get_formula())}</b> — run a "
            "calculation to analyse it."
        )
    else:
        label = str(getattr(app, "_ws_result_label", "") or mol.get_formula())
        text = f"Result: <b>{_html.escape(label)}</b>"
    return f'<div style="{style}">{text}</div>'


# ---------------------------------------------------------------------------
# Construction + layout
# ---------------------------------------------------------------------------


def build_workspace(app: Any, *, layout_fn: Any, enabled: bool = True) -> None:
    """Build the toolbar, atom list, footer and the two-pane shell.

    Must run after ``_assemble_tabs`` built ``root_tab`` and after the
    Analysis tab built ``_ana_viewer_row`` (the viewer + measure panel).
    """
    safe = getattr(app, "_safe_cb", lambda f: f)

    # ── View toolbar ──────────────────────────────────────────────────────
    style_dd = app.viz_style_dd
    app._ws_style_tb = widgets.ToggleButtons(
        options=[
            (_STYLE_SHORT.get(value, str(label)), value)
            for label, value in style_dd.options
        ],
        value=style_dd.value,
        disabled=style_dd.disabled,
        tooltips=[
            "Balls and sticks",
            "Sticks only",
            "Space-filling van der Waals spheres",
            "Thin lines",
        ][: len(style_dd.options)],
        style={"button_width": "auto"},
        layout=layout_fn(margin="0"),
    )
    # One source of truth: the toolbar edits the Calculate tab's style
    # dropdown (whose observer sets app._viz_style and re-renders).
    app._ws_style_link = widgets.link((style_dd, "value"), (app._ws_style_tb, "value"))
    app._ws_labels_tb = widgets.ToggleButton(
        value=False,
        description="Labels",
        icon="tag",
        tooltip="Show atom numbers (1-based, as in the atom list) in the viewers",
        disabled=style_dd.disabled,
        layout=layout_fn(width="84px"),
    )
    app._ws_reset_btn = widgets.Button(
        description="Reset view",
        icon="crosshairs",
        tooltip="Return the 3D view to its starting orientation and zoom",
        layout=layout_fn(width="104px"),
    )
    toolbar_items: list[Any] = [app._ws_style_tb, app._ws_labels_tb, app._ws_reset_btn]
    backend_tb = getattr(app, "viz_backend_toggle_ana", None)
    if backend_tb is not None:
        backend_tb.layout.margin = "0"
        toolbar_items.append(backend_tb)
        # The old "Backend:" row beside the viewer is now in the toolbar.
        _drop_child(app._ana_viewer_row, getattr(app, "_ana_backend_row", None))
    app._ws_toolbar = widgets.HBox(
        toolbar_items,
        layout=layout_fn(
            flex_flow="row wrap", align_items="center", gap="4px 6px", margin="0 0 4px"
        ),
    )
    app._ws_toolbar.add_class(TOOLBAR_CLASS)

    # ── Caption, atom list ────────────────────────────────────────────────
    app._ws_caption = widgets.HTML(value=caption_html(app))
    app._ws_atom_count = widgets.HTML(value="")
    app._ws_atom_clear_btn = widgets.Button(
        description="Clear selection",
        icon="times",
        tooltip="Deselect all atoms (also clears the measurement)",
        layout=layout_fn(width="130px", height="26px"),
    )
    app._ws_atom_html = widgets.HTML(
        value=atom_list_html(None),
        layout=layout_fn(
            max_height=WORKSPACE_ATOM_LIST_MAX_HEIGHT,
            overflow="auto",
            border=f"1px solid {_theme.css.BORDER}",
            margin="2px 0 0",
        ),
    )
    app._ws_atom_html.add_class(ATOM_LIST_CLASS)
    app._ws_js_bridge = widgets.Output(
        layout=layout_fn(width="0px", height="0px", visibility="hidden")
    )
    app._ws_atom_box = widgets.VBox(
        [
            widgets.HBox(
                [app._ws_atom_count, app._ws_atom_clear_btn],
                layout=layout_fn(
                    justify_content="space-between",
                    align_items="center",
                    margin="6px 0 0",
                ),
            ),
            app._ws_atom_html,
            app._ws_js_bridge,
        ]
    )

    # Empty state (UX-10): before any structure, one line and one action
    # instead of a toolbar, measurement panel and atom list with nothing to
    # act on.
    app._ws_empty_load_btn = widgets.Button(
        description="Load molecule…",
        icon="flask",
        button_style="info",
        tooltip="Pick a molecule from the library, paste XYZ or search online",
        layout=layout_fn(width="150px"),
    )
    app._ws_empty = widgets.VBox(
        [
            widgets.HTML(
                f'<div style="font-size:13px;color:{_theme.css.TEXT_SECONDARY};'
                'margin:4px 0 8px">Load a molecule to see it here.</div>'
            ),
            app._ws_empty_load_btn,
        ],
        layout=layout_fn(display="none", padding="12px 4px"),
    )
    app._ws_empty.add_class(EMPTY_CLASS)

    # The block that moves between the pane and the Analysis tab.
    # Head (toolbar + caption) stays put in the pane; the body scrolls.
    build_pick_banner(app, layout_fn=layout_fn)
    from quantui.app_pane_views import build_pane_views

    build_pane_views(app, layout_fn=layout_fn)
    app._ws_head = widgets.VBox(
        [
            app._ws_toolbar,
            app._ws_caption,
            app._ws_empty,
            app._ws_pick_banner,
            app._pv_banner,
        ]
    )
    app._ws_head.add_class(HEAD_CLASS)
    app._ws_body = widgets.VBox([app._ana_viewer_row, app._ws_atom_box])
    app._ws_body.add_class(BODY_CLASS)
    app._ws_viewer_block = widgets.VBox(
        [app._ws_head, app._ws_body],
        layout=layout_fn(margin="0 0 8px"),
    )
    app._ws_viewer_block.add_class(BLOCK_CLASS)

    # ── Footer + shell ────────────────────────────────────────────────────
    app._ws_footer = widgets.HTML(value=footer_html(app))
    app._ws_footer.add_class(FOOTER_CLASS)
    app._ws_pane = widgets.VBox(layout=layout_fn(min_width="0"))
    app._ws_pane.add_class(PANE_CLASS)
    app._ws_main = widgets.VBox([app.root_tab], layout=layout_fn(min_width="0"))
    app._ws_main.add_class(MAIN_CLASS)
    app._ws_row = widgets.HBox([app._ws_main], layout=layout_fn(width="100%"))
    app._ws_row.add_class(SHELL_CLASS)
    app._ws_shell = widgets.VBox([app._ws_row, app._ws_footer])

    # ── Wiring ────────────────────────────────────────────────────────────
    app._ws_labels_tb.observe(
        safe(lambda ch: on_labels_toggled(app, ch)), names="value"
    )
    app._ws_reset_btn.on_click(lambda _b: on_reset_view(app))
    app._ws_empty_load_btn.on_click(lambda _b: _open_molecule_input(app))
    app._ws_atom_clear_btn.on_click(lambda _b: on_clear_selection(app))
    layout_cb = getattr(app, "workspace_layout_cb", None)
    if layout_cb is not None:
        layout_cb.observe(
            safe(lambda ch: on_workspace_layout_changed(app, ch)), names="value"
        )
    # Footer job state follows the existing run state. These widgets change
    # exactly at run start / end / failure; the activity light is NOT
    # observed: _safe_cb itself pulses it, which would loop.
    for w, trait in (
        (getattr(getattr(app, "step_progress", None), "widget", None), "value"),
        (getattr(app, "run_btn", None), "disabled"),
        (getattr(app, "cancel_btn", None), "disabled"),
        (getattr(app, "charge_si", None), "value"),
        (getattr(app, "mult_si", None), "value"),
    ):
        if isinstance(w, widgets.Widget) and w.has_trait(trait):
            w.observe(safe(lambda _ch: refresh_status(app)), names=trait)

    app._ws_enabled = False
    app._ws_source = None
    apply_workspace_layout(app, enabled, rerender=False)


def _drop_child(box: Any, child: Any) -> None:
    """Remove *child* from *box* (and from any box nested inside it)."""
    if box is None or child is None or not hasattr(box, "children"):
        return
    kids = list(box.children)
    if child in kids:
        kids.remove(child)
        box.children = tuple(kids)
        return
    for k in kids:
        _drop_child(k, child)


def apply_workspace_layout(app: Any, enabled: bool, *, rerender: bool = True) -> None:
    """Place the viewer block in the side pane (on) or the Analysis tab (off).

    On: the Calculate tab's own viewer is hidden (the pane's is the one
    viewer). Off: it comes back and the Calculate tools pick on it again.
    """
    if not enabled:
        # Leave any pick mode first; the single-column code below then
        # handles the restored view like any other.
        leave_pick_mode(app, render=False)
    block = app._ws_viewer_block
    panel = app.analysis_tab_panel
    row = getattr(app, "_ana_viewer_row", None)
    kids = [c for c in panel.children if c is not block and c is not row]
    if enabled:
        panel.children = tuple(kids)
        app._ws_pane.children = (block,)
        # Tabs first in the DOM (keyboard order); CSS draws the pane left.
        app._ws_row.children = (app._ws_main, app._ws_pane)
    else:
        app._ws_pane.children = ()
        app._ws_row.children = (app._ws_main,)
        ctx_lbl = getattr(app, "_analysis_context_lbl", None)
        at = kids.index(ctx_lbl) + 1 if ctx_lbl in kids else 0
        kids.insert(at, block)
        panel.children = tuple(kids)
    app._ws_enabled = bool(enabled)
    app._ws_caption.layout.display = "" if enabled else "none"
    _show_calc_viewer(app, not enabled)
    _place_lighting(app, in_toolbar=enabled)
    _show_results_viewer(app, not enabled, render=rerender)
    from quantui.app_pane_views import apply_pane_views_layout

    apply_pane_views_layout(app, enabled)
    refresh_banner(app)
    _sync_empty_state(app)
    if not rerender:
        return
    if not enabled and getattr(app, "_ws_source", None) == "input":
        # The single-column layout shows results only, as before.
        app._clear_output_widget(app._analysis_mol_output)
        app._analysis_displayed_molecule = None
        app._ws_source = None
        from quantui.app_measurement import reset_picks

        reset_picks(app)
    elif enabled and _viewed_molecule(app) is None:
        show_input_preview(app)
    elif _viewed_molecule(app) is not None:
        # The viewer changes size with the layout.
        render_viewer(app, keep_picks=True)
    refresh_workspace(app)
    if enabled:
        sync_pick_mode(app)
    elif getattr(app, "_molecule", None) is not None:
        # The Calculate tab's viewer is back (with its tools' click wiring).
        app._refresh_calc_mol_viewer()


def _open_molecule_input(app: Any) -> None:
    from quantui.app_menubar import open_molecule_input

    open_molecule_input(app, 0)


def _place_lighting(app: Any, *, in_toolbar: bool) -> None:
    """Lighting sits next to the viewer it changes (UX-11).

    In the pane's toolbar with the workspace on; back beside the style
    dropdown on the Calculate tab with it off. Not moved when it does not
    apply (PlotlyMol not installed: it is hidden where it is).
    """
    dd = getattr(app, "viz_lighting_dd", None)
    toolbar = getattr(app, "_ws_toolbar", None)
    home = getattr(app, "viz_controls_box", None)
    if not isinstance(dd, widgets.Widget) or toolbar is None or home is None:
        return
    if dd.layout.visibility == "hidden":
        return
    _drop_child(toolbar, dd)
    _drop_child(home, dd)
    if in_toolbar:
        toolbar.children = tuple(toolbar.children) + (dd,)
    else:
        home.children = tuple(home.children) + (dd,)


def _results_viewer_column(app: Any) -> Any:
    """The Results tab box that holds its own 3D viewer, or None."""
    from quantui.app_setup_dialog import _find_parent

    hit = _find_parent(
        getattr(app, "results_tab_panel", None),
        getattr(app, "result_viz_output", None),
    )
    return hit[0] if hit is not None else None


def results_viewer_shown(app: Any) -> bool:
    """False while the pane is the one viewer (the Results tab has none)."""
    return not workspace_enabled(app)


def _show_results_viewer(app: Any, shown: bool, *, render: bool = True) -> None:
    """The Results tab's own viewer duplicated the pane (UX-7).

    With the workspace on, the whole column is hidden and emptied (one WebGL
    context fewer); with it off it comes back, redrawn with the result the
    pane was showing.
    """
    column = _results_viewer_column(app)
    out = getattr(app, "result_viz_output", None)
    if column is not None:
        column.layout.display = "" if shown else "none"
    if not isinstance(out, widgets.Output):
        return
    if not shown:
        app._clear_output_widget(out)
        return
    mol = _viewed_molecule(app)
    if not render or mol is None or getattr(app, "_ws_source", None) != "result":
        return
    import quantui.app as _app_mod
    from quantui.app_visualization import show_result_3d

    render_fn = getattr(_app_mod, "_render_molecule_html", None)
    if render_fn is not None:
        show_result_3d(app, mol, None, render_html_fn=render_fn)


def _sync_empty_state(app: Any) -> None:
    """Viewer controls only once there is a structure to act on (UX-10).

    The viewer Output itself is never hidden (an empty one takes no room,
    and a 3D viewer must not start inside a hidden box); the toolbar,
    measurement panel and atom list are.
    """
    if not _has_workspace(app):
        return
    has_mol = _viewed_molecule(app) is not None
    show = "" if has_mol else "none"
    for w in (
        getattr(app, "_ws_toolbar", None),
        getattr(app, "_measure_panel", None),
        getattr(app, "_ws_atom_box", None),
    ):
        if isinstance(w, widgets.Widget):
            w.layout.display = show
    empty = getattr(app, "_ws_empty", None)
    if isinstance(empty, widgets.Widget):
        empty.layout.display = (
            "" if (workspace_enabled(app) and not has_mol) else "none"
        )
    caption = getattr(app, "_ws_caption", None)
    if isinstance(caption, widgets.Widget):
        caption.layout.display = "" if (workspace_enabled(app) and has_mol) else "none"


def _show_calc_viewer(app: Any, shown: bool) -> None:
    """Show or hide the Calculate tab's own 3D viewer and its controls.

    Hidden (workspace on) it is also emptied, so no second live viewer holds
    a tool's click wiring; the style dropdown is hidden too (the pane's
    toolbar is linked to it, and Lighting moves into that toolbar).
    """
    display = "" if shown else "none"
    for name in ("viz_output", "_mol_calc_png_status", "viz_backend_toggle"):
        w = getattr(app, name, None)
        if isinstance(w, widgets.Widget):
            w.layout.display = display
    style_dd = getattr(app, "viz_style_dd", None)
    if isinstance(style_dd, widgets.Widget):
        style_dd.layout.display = display
    out = getattr(app, "viz_output", None)
    if not shown and isinstance(out, widgets.Output):
        app._clear_output_widget(out)
        out.layout.min_height = "0px"


def on_workspace_layout_changed(app: Any, change: dict) -> None:
    """Settings checkbox: persist and re-arrange live."""
    enabled = bool((change or {}).get("new"))
    settings = getattr(app, "_user_settings", None)
    if settings is not None:
        settings.ui.workspace_layout = enabled
        settings.save()
    try:
        from quantui import calc_log as _clog

        _clog.log_event("workspace_layout_changed", f"enabled={enabled}")
    except OSError as exc:
        logger.debug("workspace layout log failed: %s", exc)
    apply_workspace_layout(app, enabled)


# ---------------------------------------------------------------------------
# Rendering the (single) Analysis / workspace viewer
# ---------------------------------------------------------------------------


def finalize_viewer_html(app: Any, html: str, backend: Any) -> str:
    """Append the Reset-view camera snapshot to a py3Dmol viewer's HTML."""
    if str(backend) != "py3dmol":
        return html
    import re

    m = re.search(r"3dmolviewer_(\w+)", html)
    if m is None:
        return html
    return f"{html}<script>{_HOME_VIEW_JS.replace('__UID__', m.group(1))}</script>"


def render_viewer(app: Any, molecule: Any = None, *, keep_picks: bool) -> bool:
    """(Re)draw the Analysis/workspace viewer through the router.

    Same task, render function, PNG-capture slot and click-to-measure wiring
    as ``app_visualization.show_result_3d``'s Analysis branch; in a pick mode
    the active tool's click wiring instead (``app_pick_mode``). Returns True
    when something was rendered.
    """
    import quantui.app as _app_mod
    from quantui.app_builders import _MOL_ANALYSIS_PNG_INBOX_CLASS
    from quantui.app_measurement import finalize_analysis_html
    from quantui.app_visualization import _viz_render_event
    from quantui.viz_backend_router import VizTask

    render_fn = getattr(_app_mod, "_render_molecule_html", None)
    mol = molecule if molecule is not None else _viewed_molecule(app)
    out = getattr(app, "_analysis_mol_output", None)
    if render_fn is None or mol is None or out is None:
        return False
    chosen = app._resolve_backend(VizTask.ANALYSIS_STRUCTURE_VIEW)
    if chosen is None:
        return False
    if pick_mode_active(app):
        # A Calculate tool picks on the structure: a panel's viewer (charges,
        # vibration, surface) gives the pane back first.
        from quantui.app_pane_views import show_structure

        show_structure(app, rerender=False)
    with _viz_render_event(app, task="analysis_structure_view", backend=str(chosen)):
        html = render_fn(
            mol,
            backend=str(chosen),
            style=app._viz_style,
            lighting=app._viz_lighting,
            bgcolor=app._plotly_theme_colors()["scene_bgcolor"],
            capture_class=_MOL_ANALYSIS_PNG_INBOX_CLASS,
            show_info=False,
            **viewer_render_kwargs(app),
        )
        if pick_mode_active(app):
            from quantui.app_pick_mode import finalize_pick_html

            html = finalize_pick_html(app, html, chosen)
        else:
            html = finalize_analysis_html(app, html, chosen, keep_picks=keep_picks)
        html = finalize_viewer_html(app, html, chosen)
        app._set_html_output(out, html)
    app._analysis_displayed_molecule = mol
    app._update_analysis_backend_label(chosen)
    return True


def show_input_preview(app: Any, *, force: bool = False) -> None:
    """Show the Calculate-tab molecule in the workspace viewer.

    Only in the two-pane layout (the single-column fallback keeps the old
    "result only" Analysis viewer), and never over a result unless *force*
    (a new run starting: its result replaces the input when it lands).
    """
    if not workspace_enabled(app):
        return
    mol = getattr(app, "_molecule", None)
    if mol is None:
        return
    if getattr(app, "_ws_source", None) == "result" and not force:
        refresh_footer(app)
        return
    if force:
        from quantui.app_pick_mode import forget_view

        forget_view(app)
    app._ws_source = "input"
    app._ws_result_label = ""
    if not render_viewer(app, mol, keep_picks=False):
        app._analysis_displayed_molecule = mol
    refresh_workspace(app)


def on_result_shown(app: Any) -> None:
    """``show_result_3d`` drew a result into the viewer."""
    from quantui.app_pane_views import reset_for_new_result

    app._ws_source = "result"
    reset_for_new_result(app)  # a panel's viewer gives the pane back
    refresh_workspace(app)


def on_analysis_context_applied(app: Any, ctx: Any) -> None:
    """End of ``apply_analysis_context``: result label + charge columns."""
    try:
        from quantui.app_analysis import _analysis_heading_label

        app._ws_result_label = _analysis_heading_label(ctx)
    except (AttributeError, TypeError, ValueError) as exc:
        logger.debug("workspace result label failed: %s", exc)
        app._ws_result_label = str(getattr(ctx, "formula", "") or "")
    refresh_workspace(app)


# ---------------------------------------------------------------------------
# Refresh
# ---------------------------------------------------------------------------


def _has_workspace(app: Any) -> bool:
    return isinstance(getattr(app, "_ws_atom_html", None), widgets.HTML)


def refresh_footer(app: Any) -> None:
    footer = getattr(app, "_ws_footer", None)
    if isinstance(footer, widgets.HTML):
        footer.value = footer_html(app)
    # Screen readers hear a run start, finish or fail (app_a11y live region).
    from quantui.app_a11y import announce_job_state

    announce_job_state(app, *job_state(app))


def _refresh_atom_list(app: Any) -> None:
    mol = _viewed_molecule(app)
    mull = npa = None
    if getattr(app, "_ws_source", None) == "result":
        mull = getattr(app, "_last_mulliken_charges", None)
        npa = getattr(app, "_last_npa_charges", None)
    inbox = inbox_class(pick_mode(app)) if pick_mode_active(app) else None
    app._ws_atom_html.value = atom_list_html(
        mol,
        _picks(app),
        mulliken=mull,
        npa=npa,
        inbox=inbox or MEASURE_INBOX_CLASS,
    )
    n = len(getattr(mol, "atoms", []) or []) if mol is not None else 0
    hint = " · click a row or an atom in the viewer" if n else ""
    app._ws_atom_count.value = (
        f'<span style="font-size:13px;font-weight:600;color:{_theme.css.TEXT_BODY}">'
        f"Atoms ({n})</span>"
        f'<span style="font-size:12px;color:{_theme.css.TEXT_SUBTLE}">{hint}</span>'
    )


def refresh_workspace(app: Any) -> None:
    """Redraw caption, atom list and footer from the current app state."""
    if not _has_workspace(app):
        return
    app._ws_caption.value = caption_html(app)
    _sync_empty_state(app)
    _refresh_atom_list(app)
    refresh_footer(app)


def sync_selection_views(app: Any) -> None:
    """The pick chain changed: re-highlight list rows, update the footer.

    Called by app_measurement for every change (viewer click, row click,
    Clear, viewer re-render).
    """
    if not _has_workspace(app):
        return
    _refresh_atom_list(app)
    refresh_footer(app)
    picks = _picks(app)
    if picks:
        _push_js(app, _SCROLL_PUSH_JS % (ATOM_LIST_CLASS, int(picks[-1])))


def _push_js(app: Any, js: str) -> None:
    bridge = getattr(app, "_ws_js_bridge", None)
    if not isinstance(bridge, widgets.Output):
        return
    from IPython.display import Javascript, display

    try:
        bridge.clear_output(wait=True)
        with bridge:
            display(Javascript(js))
    except Exception as exc:  # noqa: BLE001 — a cosmetic push must never raise
        logger.debug("workspace JS push failed: %s", exc)


# ---------------------------------------------------------------------------
# Toolbar handlers
# ---------------------------------------------------------------------------


def on_labels_toggled(app: Any, change: dict) -> None:
    """Atom-number labels on/off: redraw the structure viewers, keep picks."""
    _ = change
    app._rerender_3d_views(keep_picks=True)


def on_reset_view(app: Any) -> None:
    """Back to the starting camera: client-side for py3Dmol, redraw otherwise."""
    from quantui.viz_backend_router import VizTask

    if _viewed_molecule(app) is None:
        return
    chosen = app._resolve_backend(VizTask.ANALYSIS_STRUCTURE_VIEW)
    if str(chosen) == "py3dmol":
        _push_js(app, _RESET_PUSH_JS)
    else:
        render_viewer(app, keep_picks=True)


__all__ = [
    "ATOM_LIST_CLASS",
    "FOOTER_CLASS",
    "PANE_CLASS",
    "SHELL_CLASS",
    "WORKSPACE_CSS",
    "apply_workspace_layout",
    "atom_list_html",
    "build_workspace",
    "caption_html",
    "finalize_viewer_html",
    "footer_html",
    "job_state",
    "refresh_status",
    "status_chip_html",
    "labels_enabled",
    "on_analysis_context_applied",
    "on_result_shown",
    "refresh_workspace",
    "render_viewer",
    "selection_text",
    "show_input_preview",
    "sync_selection_views",
    "viewer_render_kwargs",
    "workspace_enabled",
]
