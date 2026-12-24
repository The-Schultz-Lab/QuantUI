"""Menu bar: File · Calculate · View · Results · Help, under the app header.

Built from plain ipywidgets. Each menu is a top-level Button with a drop-down
VBox of item Buttons beneath it, positioned with CSS (``MENUBAR_CSS``, theme
tokens only). One menu is open at a time; a menu closes when an item is
chosen, when its title is clicked again, when the page is clicked outside the
bar, and on Esc (``MENUBAR_JS``, the same page-level key handling the Help
drawer uses).

Every item calls an EXISTING handler: it clicks the real button
(``Button.click()`` runs that button's own ``on_click`` handlers), sets the
real widget's value (style dropdown, Labels toggle, workspace checkbox, theme
dropdown), or switches the root tab. Nothing here re-implements a feature,
so the tabs and the menus can never disagree.

Item state is read from those same widgets when a menu opens (and, for Run /
Cancel, again whenever the real buttons change): an item whose button is
disabled is disabled too, with a muted line under it (and a tooltip) saying
why.

The bar can be switched off (System Settings → Menu bar, ``ui.menu_bar``).
"""

from __future__ import annotations

import html as _html
import logging
import re
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import ipywidgets as widgets

logger = logging.getLogger(__name__)

MENUBAR_CLASS = "quantui-menubar"
MENU_CLASS = "quantui-menu"
MENU_TITLE_CLASS = "quantui-menu-title"
MENU_OPEN_CLASS = "quantui-menu-open"
MENU_LIST_CLASS = "quantui-menu-list"
MENU_ITEM_CLASS = "quantui-menu-item"
MENU_HEAD_CLASS = "quantui-menu-head"
# The muted second line under an unavailable item, saying why (UX-22).
MENU_REASON_CLASS = "quantui-menu-reason"
MENU_REASON_TEXT_CLASS = "quantui-menu-reason-text"
# Text token of that line; tests/test_theme_contrast.py checks it clears
# 4.5:1 on the menu's background (bg_panel) in every palette.
MENU_REASON_TOKEN = "text_subtle"
RUN_PANEL_CLASS = "quantui-run-panel"
EXPORT_ACC_CLASS = "quantui-export-acc"
ANA_PANEL_CLASS_PREFIX = "quantui-ana-panel-"

# Selector that matches a neutral (unstyled) ipywidgets button; it has to
# outrank theme._neutral_button_css (specificity 0,6,1).
_NEUTRAL = (
    ":not(.mod-info):not(.mod-success):not(.mod-warning)"
    ":not(.mod-danger):not(.mod-primary)"
)

MENUBAR_CSS = f"""
/* Menu bar (app_menubar) ------------------------------------------------- */
.jupyter-widgets.widget-box:has(> .{MENUBAR_CLASS}),
.{MENUBAR_CLASS},
.{MENUBAR_CLASS} .widget-box {{
    overflow: visible !important;
}}
.{MENUBAR_CLASS} {{
    border-bottom: 1px solid var(--q-border);
    margin: 0 0 6px;
    padding: 0 0 2px;
    gap: 2px;
    /* Above the workspace pane (z 2) and footer (z 3), below the setup
       dialog (990) and the Help / Report Issue drawers (1000). */
    position: relative;
    z-index: 900;
}}
.{MENU_CLASS} {{
    position: relative;
}}
button.jupyter-button.{MENU_TITLE_CLASS}{_NEUTRAL} {{
    background: transparent !important;
    border: 1px solid transparent !important;
    color: var(--q-text-body) !important;
    height: 28px !important;
    padding: 0 12px !important;
    font-size: 13px !important;
    width: auto !important;
}}
button.jupyter-button.{MENU_TITLE_CLASS}{_NEUTRAL}:hover {{
    background: var(--q-surface-muted-bg) !important;
}}
button.jupyter-button.{MENU_TITLE_CLASS}.{MENU_OPEN_CLASS}{_NEUTRAL} {{
    background: var(--q-surface-info-bg) !important;
    border-color: var(--q-border) !important;
    color: var(--q-text-strong) !important;
}}
.{MENU_LIST_CLASS} {{
    position: absolute !important;
    top: 100%;
    left: 0;
    z-index: 900;
    min-width: 270px;
    max-height: 70vh;
    overflow-y: auto !important;
    overflow-x: hidden !important;
    padding: 4px 0 !important;
    border: 1px solid var(--q-border);
    border-radius: 6px;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.35);
}}
/* An open menu sits over the app: it must paint. .lm-Widget outranks the
   layered-tint rule that makes widgets transparent (UXP2.25). */
.lm-Widget.{MENU_LIST_CLASS} {{
    background: var(--q-bg-panel) !important;
}}
.{MENU_LIST_CLASS} > * {{
    flex-shrink: 0;
}}
/* Long menus scroll inside the list. The bar's "overflow: visible" rule
   above (.{MENUBAR_CLASS} .widget-box) outranked the list's own overflow,
   so a list taller than 70vh (Results, with a reason under each
   unavailable panel) spilled past its frame. */
.{MENUBAR_CLASS} .widget-box.{MENU_LIST_CLASS} {{
    overflow-y: auto !important;
    overflow-x: hidden !important;
    max-width: min(440px, 90vw);
}}
button.jupyter-button.{MENU_ITEM_CLASS}{_NEUTRAL} {{
    background: transparent !important;
    border: none !important;
    border-radius: 0 !important;
    color: var(--q-text-body) !important;
    justify-content: flex-start !important;
    text-align: left !important;
    height: 30px !important;
    padding: 0 16px 0 12px !important;
    margin: 0 !important;
    font-size: 13px !important;
    white-space: nowrap;
}}
button.jupyter-button.{MENU_ITEM_CLASS}{_NEUTRAL} i.fa {{
    width: 18px;
    margin-right: 6px;
    text-align: center;
}}
button.jupyter-button.{MENU_ITEM_CLASS}{_NEUTRAL}:hover:not(:disabled) {{
    background: var(--q-surface-muted-bg) !important;
    color: var(--q-text-strong) !important;
}}
/* The theme's focus ring, drawn inside the item so the list does not
   clip it (theme.focus_ring_css). */
button.jupyter-button.{MENU_ITEM_CLASS}:focus-visible {{
    outline-offset: -2px !important;
}}
button.jupyter-button.{MENU_ITEM_CLASS}{_NEUTRAL}:disabled {{
    color: var(--q-text-subtle) !important;
    opacity: 0.6 !important;
    cursor: not-allowed !important;
}}
/* Why an item is unavailable: a muted line under it, readable without
   hovering (UX-22). Not faded with the disabled item: it is real text, so
   it keeps 4.5:1 (theme token MENU_REASON_TOKEN). */
.{MENU_REASON_CLASS} {{
    margin: -3px 0 3px !important;
    padding: 0 16px 0 36px !important;
    height: auto !important;
    min-height: 0 !important;
}}
.{MENU_REASON_CLASS} > .widget-html-content {{
    height: auto !important;
    line-height: 1.3 !important;
    white-space: normal !important;
    background: transparent !important;
}}
.{MENU_REASON_CLASS} .{MENU_REASON_TEXT_CLASS} {{
    font-size: 11.5px;
    color: var(--q-{MENU_REASON_TOKEN.replace("_", "-")}) !important;
}}
.{MENU_HEAD_CLASS} {{
    padding: 6px 12px 2px;
    border-top: 1px solid var(--q-border);
    margin-top: 4px;
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    color: var(--q-text-subtle);
}}
.{MENU_HEAD_CLASS}.is-first {{
    border-top: none;
    margin-top: 0;
}}
.quantui-menu-note {{
    padding: 6px 12px 4px;
    border-top: 1px solid var(--q-border);
    margin-top: 4px;
    font-size: 12px;
    color: var(--q-text-subtle);
    white-space: normal;
}}
"""

# Esc closes the open menu (then the setup dialog); a click outside the bar
# closes the open menu; a click on the dialog backdrop closes the dialog. Each
# action clicks the widget's own button, so the Python side stays the single
# place that opens and closes things. The Help / Report Issue drawers have
# their own Esc handler (app._HELP_ESC_JS); while one is open, Esc is theirs.
MENUBAR_JS = """
(function(){
  if (window.__quantuiMenuKeys) { return; }
  window.__quantuiMenuKeys = true;
  function shown(el){ return !!el && el.offsetParent !== null; }
  function drawerOpen(){
    return [".quantui-help-close", ".quantui-issue-cancel"].some(function(s){
      return shown(document.querySelector(s));
    });
  }
  document.addEventListener("keydown", function (e) {
    if (e.key !== "Escape" || e.defaultPrevented || drawerOpen()) { return; }
    var m = document.querySelector(".__OPEN__");
    if (m) { m.click(); return; }
    var d = document.querySelector(".__CLOSE__");
    if (shown(d)) { d.click(); }
  });
  // Voila's page scroller (#rendered_cells) has `contain: strict`, which
  // makes it the containing block of position:fixed descendants: a fixed
  // overlay would sit at the top of the scrolled content, out of view once
  // the page has scrolled. Pin the overlays to the visible part instead.
  function align(){
    document.querySelectorAll(".__BACKDROP__, .quantui-drawer").forEach(function(o){
      var y = 0;
      for (var p = o.parentElement; p; p = p.parentElement) {
        var c = getComputedStyle(p);
        if (c.contain !== "none" || c.transform !== "none") { y = p.scrollTop; break; }
      }
      o.style.setProperty("top", y + "px", "important");
    });
  }
  window.__quantuiAlignOverlays = align;
  document.addEventListener("scroll", align, { capture: true, passive: true });
  document.addEventListener("click", function (e) {
    setTimeout(align, 200); setTimeout(align, 600);
    var t = e.target;
    if (!t || !t.closest) { return; }
    var m = document.querySelector(".__OPEN__");
    if (m && !t.closest(".__BAR__")) { m.click(); }
    if (t.classList && t.classList.contains("__BACKDROP__")) {
      var d = document.querySelector(".__CLOSE__");
      if (shown(d)) { d.click(); }
    }
  }, true);
})();
"""

# Pushed when the dialog opens (the page handler above may not have seen the
# click that opened it, e.g. a keyboard-activated menu item).
ALIGN_OVERLAYS_JS = (
    "(function(){var n=0;function go(){n++;"
    "if(window.__quantuiAlignOverlays){window.__quantuiAlignOverlays();}"
    "if(n<6){setTimeout(go,120);}}go();})();"
)


def menubar_js() -> str:
    """The page-level key / click handler, with the class names filled in."""
    from quantui.app_setup_dialog import BACKDROP_CLASS, DIALOG_CLOSE_CLASS

    return (
        MENUBAR_JS.replace("__OPEN__", MENU_OPEN_CLASS)
        .replace("__BAR__", MENUBAR_CLASS)
        .replace("__CLOSE__", DIALOG_CLOSE_CLASS)
        .replace("__BACKDROP__", BACKDROP_CLASS)
    )


# ---------------------------------------------------------------------------
# Item model
# ---------------------------------------------------------------------------


@dataclass
class MenuItem:
    """One action in a drop-down.

    ``reason`` returns why the item is unavailable right now (shown as a
    muted line under the item and in its tooltip), or None when it can be
    used. ``checked`` makes it a check item
    (or a radio item with ``radio=True``); ``visible`` hides it entirely when
    it does not apply to this app (e.g. Cluster jobs without SLURM).
    """

    key: str
    label: str
    icon: str
    action: Callable[[Any], None]
    tip: str = ""
    reason: Optional[Callable[[Any], Optional[str]]] = None
    checked: Optional[Callable[[Any], bool]] = None
    radio: bool = False
    visible: Optional[Callable[[Any], bool]] = None


MenuEntry = Union[MenuItem, str]  # a str is a section heading


def item_icon(item: MenuItem, checked: Optional[bool]) -> str:
    """Font Awesome 4 icon for an item in its current state."""
    if checked is None:
        return item.icon
    if item.radio:
        return "dot-circle-o" if checked else "circle-o"
    return "check-square-o" if checked else "square-o"


# ---------------------------------------------------------------------------
# Shared helpers (also used by app_setup_dialog)
# ---------------------------------------------------------------------------


def go_to_tab(app: Any, name: str) -> bool:
    """Select root tab *name*; False when this app has no such tab."""
    order = app._root_tab_order()
    if name not in order:
        return False
    app.root_tab.selected_index = order.index(name)
    return True


def push_js(app: Any, js: str) -> None:
    """Run a small piece of page JavaScript through the menu bar's bridge."""
    bridge = getattr(app, "_mb_js_bridge", None)
    if not isinstance(bridge, widgets.Output):
        return
    from IPython.display import Javascript, display

    try:
        bridge.clear_output(wait=True)
        with bridge:
            display(Javascript(js))
    except Exception as exc:  # noqa: BLE001 — a cosmetic push must never raise
        logger.debug("menu bar JS push failed: %s", exc)


_SCROLL_TO_JS = (
    "(function(){var n=0;function go(){n++;"
    "var el=document.querySelector('.%s');"
    "if(el&&el.offsetParent!==null){el.scrollIntoView({block:'start',"
    "behavior:'smooth'});}else if(n<30){setTimeout(go,60);}}"
    "setTimeout(go,%d);})();"
)


def scroll_to_class(app: Any, css_class: str, *, delay_ms: int = 80) -> None:
    """Scroll the first element with *css_class* into view (once it is shown)."""
    push_js(app, _SCROLL_TO_JS % (css_class, int(delay_ms)))


def _molecule_loaded(app: Any) -> bool:
    return getattr(app, "_molecule", None) is not None


# ---------------------------------------------------------------------------
# Reasons (why an item is unavailable)
# ---------------------------------------------------------------------------


def run_reason(app: Any) -> Optional[str]:
    """Why Run cannot be used right now, or None. Mirrors ``run_btn``."""
    btn = getattr(app, "run_btn", None)
    if btn is None:
        return "Not available in this mode"
    if not btn.disabled:
        return None
    if getattr(app, "_calc_running", False):
        return "A calculation is already running"
    if getattr(app, "_cal_running", False):
        return "Calibration is running — wait for it to finish"
    if not _molecule_loaded(app):
        return "Load a molecule first (File → Load molecule)"
    return "Run is not available right now"


def cancel_reason(app: Any) -> Optional[str]:
    """Why Cancel cannot be used right now, or None. Mirrors ``cancel_btn``."""
    btn = getattr(app, "cancel_btn", None)
    if btn is None:
        return "Not available in this mode"
    if not btn.disabled:
        return None
    if getattr(app, "_calc_running", False):
        return "Already stopping, or the result is being saved"
    return "No calculation is running"


def _button_reason(attr: str, why: str) -> Callable[[Any], Optional[str]]:
    def _reason(app: Any) -> Optional[str]:
        btn = getattr(app, attr, None)
        if btn is None:
            return "Not available in this mode"
        return why if btn.disabled else None

    return _reason


def _viewer_reason(app: Any) -> Optional[str]:
    dd = getattr(app, "viz_style_dd", None)
    if dd is None or dd.disabled:
        return "3D viewer not available (py3Dmol is not installed)"
    return None


def _reset_reason(app: Any) -> Optional[str]:
    why = _viewer_reason(app)
    if why:
        return why
    if getattr(app, "_analysis_displayed_molecule", None) is None:
        return "Nothing in the viewer yet — load a molecule first"
    return None


def _panel_reason(name: str) -> Callable[[Any], Optional[str]]:
    def _reason(app: Any) -> Optional[str]:
        if name in getattr(app, "_ana_available", set()):
            return None
        when = getattr(app, "_ana_when_map", {}).get(name, "")
        # "Available after: Single Point, Geometry Opt" — no article to get
        # wrong ("a NMR"), and the list reads as a list (UX-29).
        return (
            "Available after: " + when.replace(" / ", ", ")
            if when
            else "No data for this result"
        )

    return _reason


def panel_title(app: Any, name: str) -> str:
    """The panel's own title ("Energy-level Diagram"), for menu items.

    The menu used the short internal names (Energies, Isosurface), which did
    not match the panels they open (UX-29).
    """
    from quantui.app_analysis import _base_title

    names = list(getattr(app, "_ana_panel_names", []) or [])
    accs = list(getattr(app, "_ana_accordions", []) or [])
    if name in names:
        title = _base_title(accs[names.index(name)]).strip()
        if title:
            return title
    return name


# ---------------------------------------------------------------------------
# Actions (each calls an existing handler)
# ---------------------------------------------------------------------------


def _input_tab(app: Any) -> Any:
    box = getattr(app, "mol_input_expanded", None)
    for child in getattr(box, "children", ()):
        if isinstance(child, widgets.Tab):
            return child
    return None


def open_molecule_input(app: Any, sub_tab: int = 0) -> None:
    """Calculate tab, molecule editor expanded, on sub-tab *sub_tab*."""
    go_to_tab(app, "calculate")
    container = getattr(app, "mol_input_container", None)
    expanded = getattr(app, "mol_input_expanded", None)
    if container is not None and expanded not in container.children:
        # Collapsed summary: re-expand through the existing "Change" button.
        app.change_mol_btn.click()
    tab = _input_tab(app)
    if tab is not None and sub_tab < len(tab.children):
        tab.selected_index = sub_tab
    scroll_to_class(app, "quantui-mol-input")


def _export(attr: str) -> Callable[[Any], None]:
    def _act(app: Any) -> None:
        btn = getattr(app, attr)
        btn.click()
        # Show where the status line and the download link appear.
        go_to_tab(app, "results")
        acc = getattr(app, "advanced_accordion", None)
        if acc is not None:
            acc.selected_index = 0
        scroll_to_class(app, EXPORT_ACC_CLASS, delay_ms=150)

    return _act


def _exit(app: Any) -> None:
    # The header's two-step Exit: the first click asks for confirmation there.
    if getattr(app, "_exit_cancel_btn", None) is not None and (
        app._exit_cancel_btn.layout.display != "none"
    ):
        return  # already armed — the confirm button is showing
    app._exit_btn.click()


def _setup_dialog(app: Any) -> None:
    from quantui.app_setup_dialog import open_setup_dialog

    open_setup_dialog(app)


def run_from_menu(app: Any) -> None:
    """Calculate → Run: the real Run button, then show the live output."""
    if run_reason(app) is not None:
        return
    go_to_tab(app, "calculate")
    app.run_btn.click()
    scroll_to_class(app, RUN_PANEL_CLASS, delay_ms=120)


def _cancel(app: Any) -> None:
    if cancel_reason(app) is None:
        app.cancel_btn.click()


def _set_style(value: str) -> Callable[[Any], None]:
    def _act(app: Any) -> None:
        app.viz_style_dd.value = value

    return _act


def _toggle_labels(app: Any) -> None:
    tb = app._ws_labels_tb
    tb.value = not tb.value


def _toggle_workspace(app: Any) -> None:
    cb = app.workspace_layout_cb
    cb.value = not cb.value


def _set_theme(palette: str) -> Callable[[Any], None]:
    def _act(app: Any) -> None:
        app.theme_btn.value = palette

    return _act


def _tab(name: str) -> Callable[[Any], None]:
    def _act(app: Any) -> None:
        go_to_tab(app, name)
        if name == "analysis":
            from quantui.app_analysis import scroll_analysis_tab_to_top

            scroll_analysis_tab_to_top(app)

    return _act


def _ana_panel_class(index: int) -> str:
    return f"{ANA_PANEL_CLASS_PREFIX}{index}"


def _value_is(attr: str, value: Any) -> Callable[[Any], bool]:
    """Check-mark state: True when widget *attr* currently holds *value*."""

    def _checked(app: Any) -> bool:
        return bool(getattr(app, attr).value == value)

    return _checked


def _jump(name: str) -> Callable[[Any], None]:
    def _act(app: Any) -> None:
        jump_to_panel(app, name)

    return _act


def jump_to_panel(app: Any, name: str) -> None:
    """Analysis tab, *name*'s accordion expanded and scrolled into view.

    Uses the switcher's own ``_select_ana_panel`` (the "primary panel" mark);
    the accordion itself is always in the DOM (DEC-009), so only its
    ``selected_index`` changes.
    """
    names = list(getattr(app, "_ana_panel_names", []))
    if name not in names:
        return
    i = names.index(name)
    go_to_tab(app, "analysis")
    app._ana_accordions[i].selected_index = 0
    app._select_ana_panel(name)
    # After the tab's own scroll-to-top (0 / 60 / 250 ms) has run.
    scroll_to_class(app, _ana_panel_class(i), delay_ms=400)


def _show_help(app: Any) -> None:
    app._show_help_topic(app.help_topic_dd.value)


def _help_topic(topic: str) -> Callable[[Any], None]:
    def _act(app: Any) -> None:
        app._show_help_topic(topic)

    return _act


def _report_issue(app: Any) -> None:
    if app._issue_overlay.layout.display == "none":
        app._issue_btn.click()


def _slurm_visible(app: Any) -> bool:
    return "slurm_jobs" in app._root_tab_order()


# ---------------------------------------------------------------------------
# Menu definitions
# ---------------------------------------------------------------------------


def menu_definitions(app: Any) -> List[Tuple[str, List[MenuEntry]]]:
    """(title, entries) for every menu, in bar order."""
    file_menu: List[MenuEntry] = [
        MenuItem(
            "load_molecule",
            "Load molecule…",
            "flask",
            lambda a: open_molecule_input(a, 0),
            tip="Pick a molecule from the library, paste XYZ or search online "
            "(Calculate tab)",
        ),
        MenuItem(
            "upload_structure",
            "Upload structure file…",
            "upload",
            lambda a: open_molecule_input(a, 3),
            tip="XYZ, MOL, SDF, MOL2, PDB, CIF, .gjf/.com input or .log/.out output",
        ),
        MenuItem(
            "open_saved",
            "Open saved result…",
            "folder-open",
            _tab("history"),
            tip="Browse and reload past calculations (History tab)",
        ),
        "Export",
        MenuItem(
            "export_xyz",
            app.export_xyz_btn.description,
            "download",
            _export("export_xyz_btn"),
            tip="Write the structure as an .xyz file",
            reason=_button_reason("export_xyz_btn", "Load a molecule first"),
        ),
        MenuItem(
            "export_script",
            f"{app.export_btn.description} (PySCF .py)",
            "download",
            _export("export_btn"),
            tip="A self-contained PySCF script for the current setup",
            reason=_button_reason("export_btn", "Load a molecule first"),
        ),
        MenuItem(
            "export_gjf",
            app.export_gjf_btn.description,
            "download",
            _export("export_gjf_btn"),
            tip=app.export_gjf_btn.tooltip,
            reason=_button_reason("export_gjf_btn", "Load a molecule first"),
        ),
        MenuItem(
            "export_bundle",
            app._export_bundle_btn.description,
            "file-archive-o",
            _export("_export_bundle_btn"),
            tip="Zip the shown result's folder for sharing",
            reason=_button_reason(
                "_export_bundle_btn", "Run or open a saved calculation first"
            ),
        ),
        "Session",
        MenuItem(
            "exit",
            "Exit…",
            "power-off",
            _exit,
            tip="Shut down QuantUI — asks for confirmation in the header first",
        ),
    ]

    calc_menu: List[MenuEntry] = [
        MenuItem(
            "setup_dialog",
            "Set up calculation…",
            "sliders",
            _setup_dialog,
            tip="Method, basis, charge, calculation type and options in a dialog",
        ),
        MenuItem(
            "run",
            "Run",
            "play",
            run_from_menu,
            tip="Start the calculation (same as Run Calculation)",
            reason=run_reason,
        ),
        MenuItem(
            "cancel",
            "Cancel run",
            "stop",
            _cancel,
            tip="Stop the running calculation at the next step",
            reason=cancel_reason,
        ),
        MenuItem(
            "cluster_jobs",
            "Cluster jobs",
            "server",
            _tab("slurm_jobs"),
            tip="Jobs sent to the cluster (Cluster Jobs tab)",
            visible=_slurm_visible,
        ),
        MenuItem(
            "calculate_tab",
            "Calculate tab",
            "calculator",
            _tab("calculate"),
            tip="Molecule input, setup and the live output",
        ),
    ]

    style_dd = app.viz_style_dd
    style_items: List[MenuEntry] = [
        MenuItem(
            f"style_{value}",
            str(label),
            "",
            _set_style(value),
            tip="Structure style for every 3D viewer",
            reason=_viewer_reason,
            checked=_value_is("viz_style_dd", value),
            radio=True,
        )
        for label, value in style_dd.options
    ]
    view_menu: List[MenuEntry] = [
        "Structure style",
        *style_items,
        MenuItem(
            "labels",
            "Atom labels",
            "",
            _toggle_labels,
            tip="Show atom numbers (as in the atom list) in the viewers",
            reason=_viewer_reason,
            checked=lambda a: bool(a._ws_labels_tb.value),
        ),
        MenuItem(
            "reset_view",
            "Reset view",
            "crosshairs",
            lambda a: a._ws_reset_btn.click(),
            tip="Return the 3D view to its starting orientation and zoom",
            reason=_reset_reason,
        ),
        "Layout",
        MenuItem(
            "workspace",
            "Two-pane workspace",
            "",
            _toggle_workspace,
            tip="3D viewer, view toolbar and atom list beside the tabs "
            "(also in System Settings)",
            checked=lambda a: bool(a.workspace_layout_cb.value),
        ),
        "Theme",
        *[
            MenuItem(
                f"theme_{pid}",
                pid,
                "",
                _set_theme(pid),
                tip=f"Switch to the {pid} colour theme",
                checked=_value_is("theme_btn", pid),
                radio=True,
            )
            for pid in app.theme_btn.options
        ],
    ]

    panel_items: List[MenuEntry] = [
        MenuItem(
            f"panel_{i}",
            panel_title(app, name),
            "angle-right",
            _jump(name),
            tip=f"Open the {panel_title(app, name)} panel on the Analysis tab",
            reason=_panel_reason(name),
        )
        for i, name in enumerate(getattr(app, "_ana_panel_names", []))
    ]
    results_menu: List[MenuEntry] = [
        MenuItem(
            "results_tab",
            "Results",
            "list-alt",
            _tab("results"),
            tip="Summary card of the latest result",
        ),
        MenuItem(
            "analysis_tab",
            "Analysis",
            "line-chart",
            _tab("analysis"),
            tip="Spectra, orbitals, vibrations and other analysis panels",
        ),
        MenuItem(
            "compare_tab",
            "Compare",
            "bar-chart",
            _tab("compare"),
            tip="Compare saved calculations side by side",
        ),
        MenuItem(
            "history_tab",
            "History",
            "history",
            _tab("history"),
            tip="Past calculations and their output logs",
        ),
        "Analysis panels",
        *panel_items,
    ]

    help_menu: List[MenuEntry] = [
        MenuItem(
            "help_topics",
            "Help topics",
            "question-circle",
            _show_help,
            tip="Open the help panel",
        ),
        MenuItem(
            "help_menus",
            "Using the menus",
            "bars",
            _help_topic("menu_bar"),
            tip="What each menu does, and the setup dialog",
        ),
        MenuItem(
            "report_issue",
            "Report an issue…",
            "flag",
            _report_issue,
            tip="Report a bug or unexpected behaviour",
        ),
    ]
    return [
        ("File", file_menu),
        ("Calculate", calc_menu),
        ("View", view_menu),
        ("Results", results_menu),
        ("Help", help_menu),
    ]


def about_html() -> str:
    """The About line at the foot of the Help menu (version numbers)."""
    import platform

    import quantui

    parts = [f"<b>QuantUI {_html.escape(str(quantui.__version__))}</b>"]
    try:
        import pyscf

        parts.append(f"PySCF {_html.escape(str(pyscf.__version__))}")
    except ImportError:
        parts.append("PySCF not installed")
    parts.append(f"Python {_html.escape(platform.python_version())}")
    return (
        '<div class="quantui-menu-note" title="About QuantUI">'
        "About: " + " · ".join(parts) + "</div>"
    )


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------


def menu_bar_enabled(app: Any) -> bool:
    settings = getattr(app, "_user_settings", None)
    return bool(getattr(getattr(settings, "ui", None), "menu_bar", True))


def build_menubar(app: Any, *, layout_fn: Any, enabled: bool = True) -> None:
    """Build the bar, its drop-downs and the setup dialog.

    Must run after ``_assemble_tabs`` built ``root_tab`` and the workspace
    (the View menu drives the workspace toolbar's widgets). In viewer mode
    (History + Analysis only) the bar is not shown.
    """
    from quantui.app_setup_dialog import build_setup_dialog

    safe = getattr(app, "_safe_cb", lambda f: f)
    app._mb_js_bridge = widgets.Output(
        layout=layout_fn(width="0px", height="0px", visibility="hidden")
    )
    app._mb_open = ""
    app._mb_titles = {}
    app._mb_lists = {}
    app._mb_items = {}
    app._mb_entries = {}
    app._mb_reasons = {}
    viewer_mode = bool(getattr(app, "_viewer_mode", False))

    # Scroll targets for the jump actions (classes only; nothing moves).
    run_panel = getattr(app, "run_panel", None)
    if run_panel is not None:
        run_panel.add_class(RUN_PANEL_CLASS)
    acc = getattr(app, "advanced_accordion", None)
    if acc is not None:
        acc.add_class(EXPORT_ACC_CLASS)
    for i, panel_acc in enumerate(getattr(app, "_ana_accordions", []) or []):
        panel_acc.add_class(_ana_panel_class(i))
    container = getattr(app, "mol_input_container", None)
    if container is not None:
        container.add_class("quantui-mol-input")

    menus: List[Any] = []
    if not viewer_mode:
        for title, entries in menu_definitions(app):
            menus.append(_build_menu(app, title, entries, layout_fn=layout_fn))
    app._mb_row = widgets.HBox(
        menus, layout=layout_fn(align_items="flex-start", flex_wrap="wrap")
    )
    app._mb_row.add_class(MENUBAR_CLASS)

    build_setup_dialog(app, layout_fn=layout_fn, enabled=not viewer_mode)
    app._mb_host = widgets.VBox(
        [app._mb_row, app._setup_dialog, app._mb_js_bridge],
        layout=layout_fn(margin="0"),
    )

    # Live Run / Cancel state while the Calculate menu is open.
    for name in ("run_btn", "cancel_btn"):
        btn = getattr(app, name, None)
        if isinstance(btn, widgets.Button):
            btn.observe(safe(lambda _ch: refresh_open_menu(app)), names="disabled")
    cb = getattr(app, "menu_bar_cb", None)
    if cb is not None:
        cb.observe(safe(lambda ch: on_menu_bar_setting_changed(app, ch)), names="value")
    apply_menu_bar_visible(app, enabled and not viewer_mode)


def _build_menu(
    app: Any, title: str, entries: Sequence[MenuEntry], *, layout_fn: Any
) -> Any:
    title_btn = widgets.Button(
        description=title,
        tooltip=f"{title} menu",
        layout=layout_fn(width="auto", margin="0"),
    )
    title_btn.add_class(MENU_TITLE_CLASS)
    children: List[Any] = []
    for n, entry in enumerate(entries):
        if isinstance(entry, str):
            head = widgets.HTML(value=_html.escape(entry))
            head.add_class(MENU_HEAD_CLASS)
            if n == 0:
                head.add_class("is-first")
            children.append(head)
            continue
        btn = widgets.Button(
            description=entry.label,
            icon=entry.icon,
            tooltip=entry.tip,
            layout=layout_fn(width="100%", margin="0"),
        )
        btn.add_class(MENU_ITEM_CLASS)
        btn.on_click(lambda _b, it=entry: choose_item(app, it))
        app._mb_items[entry.key] = (entry, btn)
        children.append(btn)
        reason = widgets.HTML(value="", layout=layout_fn(display="none"))
        reason.add_class(MENU_REASON_CLASS)
        app._mb_reasons[entry.key] = reason
        children.append(reason)
    if title == "Help":
        children.append(widgets.HTML(value=about_html()))
    menu_list = widgets.VBox(children, layout=layout_fn(display="none"))
    menu_list.add_class(MENU_LIST_CLASS)
    title_btn.on_click(lambda _b: toggle_menu(app, title))
    app._mb_titles[title] = title_btn
    app._mb_lists[title] = menu_list
    app._mb_entries[title] = [e for e in entries if isinstance(e, MenuItem)]
    box = widgets.VBox([title_btn, menu_list], layout=layout_fn(margin="0"))
    box.add_class(MENU_CLASS)
    return box


# ---------------------------------------------------------------------------
# Open / close / refresh
# ---------------------------------------------------------------------------


def reason_id(key: str) -> str:
    """DOM id of an item's reason text (the item's ``aria-describedby``)."""
    return "quantui-mr-" + re.sub(r"[^A-Za-z0-9_-]", "-", key)


def reason_html(key: str, why: str) -> str:
    """The muted "why unavailable" line under a disabled item (UX-22)."""
    return (
        f'<span id="{reason_id(key)}" class="{MENU_REASON_TEXT_CLASS}">'
        f"{_html.escape(why)}</span>"
    )


def refresh_menu(app: Any, title: str) -> None:
    """Re-read every item's state (enabled, reason, tooltip, check mark, shown)."""
    reasons = getattr(app, "_mb_reasons", {})
    for item in app._mb_entries.get(title, []):
        _entry, btn = app._mb_items[item.key]
        shown = item.visible(app) if item.visible is not None else True
        btn.layout.display = "" if shown else "none"
        why = item.reason(app) if item.reason is not None else None
        btn.disabled = why is not None
        btn.tooltip = f"Unavailable: {why}" if why else item.tip
        checked = item.checked(app) if item.checked is not None else None
        btn.icon = item_icon(item, checked)
        line = reasons.get(item.key)
        if line is not None:
            # The page script (app_a11y) points the item's aria-describedby
            # at this text, so screen readers read the reason with the item.
            line.value = reason_html(item.key, why) if why else ""
            line.layout.display = "" if (why and shown) else "none"


def refresh_open_menu(app: Any) -> None:
    title = getattr(app, "_mb_open", "")
    if title:
        refresh_menu(app, title)


def open_menu(app: Any, title: str) -> None:
    close_menu(app)
    if title not in app._mb_lists:
        return
    refresh_menu(app, title)
    app._mb_lists[title].layout.display = ""
    app._mb_titles[title].add_class(MENU_OPEN_CLASS)
    app._mb_open = title


def close_menu(app: Any) -> None:
    title = getattr(app, "_mb_open", "")
    if title and title in app._mb_lists:
        app._mb_lists[title].layout.display = "none"
        app._mb_titles[title].remove_class(MENU_OPEN_CLASS)
    app._mb_open = ""


def toggle_menu(app: Any, title: str) -> None:
    """A menu title was clicked: open it, or close it if it is open."""
    if getattr(app, "_mb_open", "") == title:
        close_menu(app)
    else:
        open_menu(app, title)


def choose_item(app: Any, item: MenuItem) -> None:
    """An item was clicked: close the menu, then run its action."""
    close_menu(app)
    why = item.reason(app) if item.reason is not None else None
    if why is not None:
        return  # state changed since the menu opened
    try:
        from quantui import calc_log as _clog

        _clog.log_event("menu_action", item.key)
    except OSError as exc:
        logger.debug("menu action log failed: %s", exc)
    try:
        item.action(app)
    except Exception:  # an on_click error would otherwise vanish silently
        logger.exception("menu action %s failed", item.key)


# ---------------------------------------------------------------------------
# Setting
# ---------------------------------------------------------------------------


def apply_menu_bar_visible(app: Any, enabled: bool) -> None:
    if not enabled:
        close_menu(app)
    row = getattr(app, "_mb_row", None)
    if row is not None:
        row.layout.display = "" if enabled else "none"


def on_menu_bar_setting_changed(app: Any, change: Dict[str, Any]) -> None:
    """System Settings → Menu bar: persist and show/hide live."""
    enabled = bool((change or {}).get("new"))
    settings = getattr(app, "_user_settings", None)
    if settings is not None:
        settings.ui.menu_bar = enabled
        settings.save()
    try:
        from quantui import calc_log as _clog

        _clog.log_event("menu_bar_changed", f"enabled={enabled}")
    except OSError as exc:
        logger.debug("menu bar log failed: %s", exc)
    apply_menu_bar_visible(app, enabled and not getattr(app, "_viewer_mode", False))


__all__ = [
    "MENUBAR_CLASS",
    "MENUBAR_CSS",
    "MENU_REASON_CLASS",
    "MENU_REASON_TOKEN",
    "MenuItem",
    "about_html",
    "apply_menu_bar_visible",
    "build_menubar",
    "cancel_reason",
    "choose_item",
    "close_menu",
    "go_to_tab",
    "item_icon",
    "jump_to_panel",
    "menu_bar_enabled",
    "menu_definitions",
    "menubar_js",
    "open_menu",
    "open_molecule_input",
    "push_js",
    "reason_html",
    "reason_id",
    "refresh_menu",
    "run_from_menu",
    "run_reason",
    "scroll_to_class",
    "toggle_menu",
]
