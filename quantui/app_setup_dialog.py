"""Calculation setup in a dialog: a modal overlay around the existing panel.

Plain ipywidgets: a fixed-position backdrop (``BACKDROP_CLASS``) holding a
centred, scrollable panel. Opening the dialog MOVES ``app.calc_setup_panel``
(the Calculate tab's Calculation Setup block) out of its column and into the
dialog body, leaving a short placeholder in its place; closing moves it back
to the same spot. There is one set of setup widgets and one state, exactly as
the workspace moves the Analysis viewer between its pane and the Analysis tab
(``app_workspace.apply_workspace_layout``).

The dialog's Run button mirrors the real ``run_btn`` (enabled state and
tooltip) and clicks it, so a run started here is the same run. Running closes
the dialog and shows the Calculate tab's run panel, where the live output and
any "not started — please fix …" message appear.

Opened from Calculate → "Set up calculation…" in the menu bar and from the
"Open in dialog" button in the Calculation Setup heading on the Calculate tab.
Closed by its Close / Done buttons, Esc, or a click on the backdrop
(``app_menubar.MENUBAR_JS``).
"""

from __future__ import annotations

import logging
from typing import Any, Optional, Tuple

import ipywidgets as widgets

from quantui import theme as _theme
from quantui.app_formatters import formula_html

logger = logging.getLogger(__name__)

BACKDROP_CLASS = "quantui-modal-backdrop"
PANEL_CLASS = "quantui-modal-panel"
BODY_CLASS = "quantui-modal-body"
DIALOG_CLOSE_CLASS = "quantui-dialog-close"
PLACEHOLDER_CLASS = "quantui-setup-placeholder"

SETUP_DIALOG_CSS = f"""
/* Calculation setup dialog (app_setup_dialog) ---------------------------- */
.jupyter-widgets.widget-box.{BACKDROP_CLASS} {{
    position: fixed !important;
    /* top is pinned to the visible part of the page by
       app_menubar.MENUBAR_JS (Voila's scroller is a containing block). */
    top: 0;
    left: 0 !important;
    right: 0 !important;
    height: 100vh !important;
    box-sizing: border-box !important;
    /* Below the Help / Report Issue drawers (1000), so the setup panel's "?"
       buttons can open Help on top of the dialog. */
    z-index: 990 !important;
    margin: 0 !important;
    padding: 4vh 2vw !important;
    background-color: rgba(0, 0, 0, 0.55) !important;
    align-items: center !important;
    justify-content: flex-start !important;
    overflow: hidden !important;
}}
/* .lm-Widget: outranks the layered-tint rule that makes widgets transparent. */
.lm-Widget.{PANEL_CLASS} {{
    width: min(1000px, 96vw) !important;
    max-height: 92vh !important;
    background: var(--q-bg-panel) !important;
    color: var(--q-text-body);
    border: 1px solid var(--q-border) !important;
    border-radius: 8px !important;
    box-shadow: 0 12px 40px rgba(0, 0, 0, 0.45) !important;
    overflow: hidden !important;
    flex-shrink: 1 !important;
}}
.{PANEL_CLASS} > * {{
    flex-shrink: 0;
}}
.{PANEL_CLASS} > .{BODY_CLASS} {{
    flex: 1 1 auto !important;
    min-height: 0 !important;
    overflow-y: auto !important;
    overflow-x: hidden !important;
    padding: 0 18px 8px !important;
}}
.{PANEL_CLASS} > .{BODY_CLASS} > * {{
    flex-shrink: 0;
}}
.quantui-modal-head,
.quantui-modal-foot {{
    padding: 10px 18px !important;
}}
/* .lm-Widget: outranks the layered-tint rule that makes widgets transparent;
   the body scrolls between head and foot. */
.lm-Widget.quantui-modal-head,
.lm-Widget.quantui-modal-foot {{
    background: var(--q-bg-panel) !important;
}}
.quantui-modal-head {{
    border-bottom: 1px solid var(--q-border);
}}
.quantui-modal-foot {{
    border-top: 1px solid var(--q-border);
}}
"""


def dialog_open(app: Any) -> bool:
    return bool(getattr(app, "_sd_open", False))


def _find_parent(root: Any, child: Any) -> Optional[Tuple[Any, int]]:
    """(box, index) of the box under *root* that holds *child*."""
    kids = list(getattr(root, "children", ()) or ())
    if child in kids:
        return root, kids.index(child)
    for k in kids:
        hit = _find_parent(k, child)
        if hit is not None:
            return hit
    return None


def _title_html(app: Any) -> str:
    mol = getattr(app, "_molecule", None)
    what = (
        f' — <span style="color:{_theme.css.TEXT_SECONDARY};font-weight:400">'
        f"{formula_html(mol.get_formula())}</span>"
        if mol is not None
        else ""
    )
    return (
        f'<div style="font-size:16px;font-weight:600;color:{_theme.css.TEXT_STRONG}">'
        f"Calculation setup{what}</div>"
    )


def _run_tip(app: Any) -> str:
    from quantui.app_menubar import run_reason

    why = run_reason(app)
    if why:
        return f"Unavailable: {why}"
    return "Start the calculation; the live output shows on the Calculate tab"


def build_setup_dialog(app: Any, *, layout_fn: Any, enabled: bool = True) -> None:
    """Build the overlay and the Calculate tab's "Open in dialog" button.

    Must run after ``_assemble_tabs`` built ``_calculate_tab_panel``.
    """
    safe = getattr(app, "_safe_cb", lambda f: f)
    app._sd_open = False
    app._sd_slot = None

    app._sd_title = widgets.HTML(value=_title_html(app))
    app._sd_close_btn = widgets.Button(
        description="Close",
        icon="times",
        tooltip="Close the dialog (Esc); the settings are kept",
        layout=layout_fn(width="90px", margin="0 0 0 auto"),
    )
    app._sd_close_btn.add_class(DIALOG_CLOSE_CLASS)
    head = widgets.HBox(
        [app._sd_title, app._sd_close_btn],
        layout=layout_fn(align_items="center", width="100%"),
    )
    head.add_class("quantui-modal-head")

    app._sd_body = widgets.VBox([])
    app._sd_body.add_class(BODY_CLASS)

    app._sd_run_btn = widgets.Button(
        description="Run Calculation",
        button_style="success",
        icon="play",
        disabled=True,
        tooltip=_run_tip(app),
        layout=layout_fn(width="190px", height="34px"),
    )
    app._sd_done_btn = widgets.Button(
        description="Done",
        icon="check",
        tooltip="Close the dialog; the settings are kept",
        layout=layout_fn(width="90px", height="34px"),
    )
    # One line (UX-13): it ran to two before.
    app._sd_hint = widgets.HTML(
        f'<div style="font-size:12px;color:{_theme.css.TEXT_SUBTLE};'
        'line-height:1.35">'
        "Changes apply to the Calculate tab. To pick atoms in the viewer, "
        "close the dialog first.</div>"
    )
    foot = widgets.HBox(
        [app._sd_run_btn, app._sd_done_btn, app._sd_hint],
        layout=layout_fn(align_items="center", gap="10px", flex_wrap="wrap"),
    )
    foot.add_class("quantui-modal-foot")

    panel = widgets.VBox([head, app._sd_body, foot])
    panel.add_class(PANEL_CLASS)
    app._setup_dialog = widgets.VBox([panel], layout=layout_fn(display="none"))
    app._setup_dialog.add_class(BACKDROP_CLASS)

    # Placeholder left on the Calculate tab while the panel is in the dialog.
    app._sd_back_btn = widgets.Button(
        description="Show setup here",
        icon="compress",
        tooltip="Close the dialog and put Calculation Setup back on this tab",
        layout=layout_fn(width="170px"),
    )
    app._sd_placeholder = widgets.VBox(
        [
            widgets.HTML(
                '<h3 style="margin:14px 0 6px">Calculation Setup</h3>'
                f'<div style="font-size:13px;color:{_theme.css.TEXT_SECONDARY}">'
                "Open in the setup dialog.</div>"
            ),
            app._sd_back_btn,
        ],
        layout=layout_fn(gap="6px"),
    )
    app._sd_placeholder.add_class(PLACEHOLDER_CLASS)

    # "Open in dialog" in the Calculation Setup heading row. It used to float
    # above the section with a negative margin that clipped its border
    # (UX-12). The row is part of the panel, so it moves into the dialog
    # with it, where it is hidden: the dialog's own title says the same
    # (UX-13).
    app._sd_open_btn = widgets.Button(
        description="Open in dialog",
        icon="window-maximize",
        tooltip="Open Calculation Setup in a larger dialog (Esc closes it)",
        layout=layout_fn(width="150px", height="28px", margin="0"),
    )
    setup = getattr(app, "calc_setup_panel", None)
    host = _find_parent(getattr(app, "_calculate_tab_panel", None), setup)
    heading = _setup_heading(setup)
    if enabled and setup is not None and host is not None and heading is not None:
        heading.layout.flex = "1 1 auto"
        app._sd_open_row = widgets.HBox(
            [heading, app._sd_open_btn],
            layout=layout_fn(align_items="center", gap="12px", width="100%"),
        )
        kids = list(setup.children)
        kids[kids.index(heading)] = app._sd_open_row
        setup.children = tuple(kids)
    else:
        app._sd_open_row = widgets.HBox(
            [app._sd_open_btn], layout=layout_fn(display="none")
        )

    # ── Wiring ────────────────────────────────────────────────────────────
    app._sd_open_btn.on_click(lambda _b: open_setup_dialog(app))
    app._sd_close_btn.on_click(lambda _b: close_setup_dialog(app))
    app._sd_done_btn.on_click(lambda _b: close_setup_dialog(app))
    app._sd_back_btn.on_click(lambda _b: close_setup_dialog(app))
    app._sd_run_btn.on_click(lambda _b: run_from_dialog(app))
    run_btn = getattr(app, "run_btn", None)
    if isinstance(run_btn, widgets.Button):
        run_btn.observe(safe(lambda _ch: sync_run_button(app)), names="disabled")
    sync_run_button(app)


def _setup_heading(setup: Any) -> Any:
    """The "Calculation Setup" heading widget at the top of the panel."""
    for child in getattr(setup, "children", ()) or ():
        if isinstance(child, widgets.HTML) and "Calculation Setup" in child.value:
            return child
    return None


def sync_run_button(app: Any) -> None:
    """Mirror the real Run button's enabled state (and say why not)."""
    btn = getattr(app, "_sd_run_btn", None)
    run_btn = getattr(app, "run_btn", None)
    if btn is None:
        return
    btn.disabled = bool(getattr(run_btn, "disabled", True))
    btn.tooltip = _run_tip(app)


def open_setup_dialog(app: Any) -> None:
    """Move Calculation Setup into the dialog and show it."""
    if dialog_open(app) or not hasattr(app, "_setup_dialog"):
        return
    setup = app.calc_setup_panel
    host = _find_parent(app._calculate_tab_panel, setup)
    if host is None:
        logger.warning("setup dialog: Calculation Setup is not on the Calculate tab")
        return
    try:
        from quantui.app_menubar import close_menu

        close_menu(app)
    except AttributeError as exc:  # menu bar not built (tests, viewer mode)
        logger.debug("close_menu skipped: %s", exc)
    box, idx = host
    kids = list(box.children)
    kids[idx] = app._sd_placeholder
    box.children = tuple(kids)
    app._sd_slot = (box, idx)
    app._sd_body.children = (setup,)
    app._sd_title.value = _title_html(app)
    sync_run_button(app)
    app._sd_open_row.layout.display = "none"
    app._setup_dialog.layout.display = ""
    app._sd_open = True
    from quantui.app_menubar import ALIGN_OVERLAYS_JS, push_js

    push_js(app, ALIGN_OVERLAYS_JS)
    _log("setup_dialog_opened")


def close_setup_dialog(app: Any) -> None:
    """Move Calculation Setup back to its place on the Calculate tab."""
    if not dialog_open(app):
        return
    setup = app.calc_setup_panel
    app._sd_body.children = ()
    slot = app._sd_slot
    placed = False
    if slot is not None:
        box, idx = slot
        kids = list(box.children)
        if idx < len(kids) and kids[idx] is app._sd_placeholder:
            kids[idx] = setup
            box.children = tuple(kids)
            placed = True
    if not placed:
        # The column was rebuilt while the dialog was open: find the
        # placeholder wherever it is now.
        host = _find_parent(app._calculate_tab_panel, app._sd_placeholder)
        if host is not None:
            box, idx = host
            kids = list(box.children)
            kids[idx] = setup
            box.children = tuple(kids)
        else:
            logger.warning("setup dialog: placeholder not found; panel not restored")
    app._sd_slot = None
    app._setup_dialog.layout.display = "none"
    app._sd_open_row.layout.display = ""
    app._sd_open = False
    _log("setup_dialog_closed")


def run_from_dialog(app: Any) -> None:
    """Close the dialog, show the run panel, and click the real Run button."""
    from quantui.app_menubar import RUN_PANEL_CLASS, go_to_tab, scroll_to_class

    if getattr(app.run_btn, "disabled", True):
        sync_run_button(app)
        return
    close_setup_dialog(app)
    go_to_tab(app, "calculate")
    app.run_btn.click()
    scroll_to_class(app, RUN_PANEL_CLASS, delay_ms=150)


def _log(event: str, detail: str = "") -> None:
    try:
        from quantui import calc_log as _clog

        _clog.log_event(event, detail)
    except OSError as exc:
        logger.debug("setup dialog log failed: %s", exc)


__all__ = [
    "BACKDROP_CLASS",
    "DIALOG_CLOSE_CLASS",
    "SETUP_DIALOG_CSS",
    "build_setup_dialog",
    "close_setup_dialog",
    "dialog_open",
    "open_setup_dialog",
    "run_from_dialog",
    "sync_run_button",
]
