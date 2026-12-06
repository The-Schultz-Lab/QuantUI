"""Analysis panels drive the workspace pane's viewer (one viewer, DEC-035).

With the two-pane workspace on (``app_workspace``), the Populations,
Vibrational, Isosurface, Trajectory and Geometries panels no longer draw a
3D viewer of their own next to the pane's copy of the same molecule (UI/UX
review 2026-12-05, UX-7; DEC-036 "pane viewer, controls in panel"). Their
viewer is *moved* into the pane while it is in use, the way the workspace
moves the Analysis viewer and the setup dialog moves Calculation Setup: one
widget, one state, no copy.

- **Claiming the pane.** Opening one of these panels (its header, the
  Results menu, or the panel's "Show in viewer" button), choosing another
  vibrational mode, generating a surface, switching the Geometries view, or
  clicking a point on a PES plot puts that panel's viewer in the pane in
  place of the structure viewer. A banner at the top of the pane names what
  it shows and has a **Back to structure** button.
- **Steppers: viewer in the pane, controls in the panel.** The Trajectory and
  Geometries viewers are one py3Dmol viewer each, stepped client-side. With
  the workspace on they are built in two halves (``ViewerParts``): the viewer
  goes to the pane, the prev/play/next buttons, slider and frame label stay
  in the panel (shown while their viewer is in the pane) and drive it
  through page globals keyed by the viewer id, so playing needs no kernel
  round trip. The energy plots stay in their panels.
- **PES Scan** has no viewer of its own: a click on the profile (1-D) or the
  map (2-D) shows that scan point's geometry with the Trajectory panel's
  viewer (``LINKED_VIEWS``). The click reaches the kernel through a hidden
  inbox so the pane can be claimed (and the viewer built) on the first click.
- **In the panel** the viewer's place holds a one-line note (DEC-009: the
  panel stays visible; only its content changes): what is shown in the pane,
  or a "Show in viewer" button when the pane shows something else.
- **Back to the structure** when the student presses the button, collapses
  the panel, a new result arrives, or a Calculate-tab pick mode needs the
  structure (``app_pick_mode``).
- **Side by side (orbitals, opt-in).** The Isosurface panel has a "Keep the
  surface here" checkbox: the surface then stays in the panel and the pane
  keeps the plain structure, e.g. HOMO next to the molecule. The orbital
  gallery is another opt-in side-by-side view and is untouched.

Moving a viewer re-creates it in the browser, which drops client-side state
(the mode the single vibration viewer switched to, live isosurface
appearance tweaks, the charge overlay). Each claim therefore refreshes the
moved viewer from the panel's controls (:func:`_refresh`). A stepper's
viewer half re-applies the frame its panel's stepper is on by itself.

With the workspace off nothing here applies: every panel keeps its own
viewer, as before (the fallback).
"""

from __future__ import annotations

import html as _html
import logging
from typing import Any, Dict, Optional, Tuple

import ipywidgets as widgets

from quantui import theme as _theme
from quantui.app_pick_mode import BANNER_CLASS

logger = logging.getLogger(__name__)

PANE_VIEW_BANNER_CLASS = "quantui-ws-viewbar"

# Panel name → (viewer Output attribute, banner label, note in the panel).
PANE_VIEWS: Dict[str, Tuple[str, str, str]] = {
    "Vibrational": (
        "vib_output",
        "Vibration",
        "The selected mode animates in the viewer pane.",
    ),
    "Populations": (
        "_mulliken_mol_output",
        "Charges",
        "Atoms coloured by charge (and the dipole) show in the viewer pane.",
    ),
    "Isosurface": (
        "_orb_iso_output",
        "Surface",
        "Generated surfaces show in the viewer pane.",
    ),
    "Trajectory": (
        "_traj_viewer_output",
        "Trajectory",
        "The steps play in the viewer pane; the controls appear here.",
    ),
    "Geometries": (
        "_reorg_geom_output",
        "Relaxation geometries",
        "The geometries show in the viewer pane; the controls appear here.",
    ),
}

# Stepper panels: the Output holding the controls half (stays in the panel).
STEPPER_CONTROLS: Dict[str, str] = {
    "Trajectory": "_traj_controls_output",
    "Geometries": "_reorg_controls_output",
}

# A panel that shows another panel's viewer: name → (viewer owner, the panel
# widget its note replaces, banner label, note in the panel).
LINKED_VIEWS: Dict[str, Tuple[str, str, str, str]] = {
    "PES Scan": (
        "Trajectory",
        "_pes_plot_hint",
        "Scan geometry",
        "Click a point on the plot to show its geometry in the viewer pane.",
    ),
}

ISOSURFACE = "Isosurface"
TRAJECTORY = "Trajectory"
GEOMETRIES = "Geometries"
PES_SCAN = "PES Scan"

# Hidden Textarea a PES-plot click writes the point index into.
PES_PICK_INBOX_CLASS = "quantui-pv-pes-inbox"


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------


def holder(app: Any) -> str:
    """The panel whose viewer is in the pane ("" = the structure)."""
    return str(getattr(app, "_pv_holder", "") or "")


def side_by_side(app: Any) -> bool:
    """True when the student keeps the isosurface in its panel."""
    cb = getattr(app, "_iso_side_cb", None)
    return bool(isinstance(cb, widgets.Checkbox) and cb.value)


def _ws_on(app: Any) -> bool:
    return getattr(app, "_ws_enabled", False) is True


def _active(app: Any) -> bool:
    """Pane views are built (a real app, not a bare stub)."""
    return isinstance(getattr(app, "_pv_notes", None), dict)


def _views() -> Tuple[str, ...]:
    return tuple(PANE_VIEWS) + tuple(LINKED_VIEWS)


def _owner(name: str) -> str:
    """The panel whose viewer *name* shows."""
    return LINKED_VIEWS[name][0] if name in LINKED_VIEWS else name


def _accordion(app: Any, name: str) -> Any:
    names = list(getattr(app, "_ana_panel_names", []) or [])
    accs = list(getattr(app, "_ana_accordions", []) or [])
    return accs[names.index(name)] if name in names else None


def _viewer(app: Any, name: str) -> Any:
    attr = PANE_VIEWS[_owner(name)][0]
    return getattr(app, attr, None)


def _slot_widget(app: Any, name: str) -> Any:
    """The panel widget *name*'s note replaces (its viewer, or a hint)."""
    if name in LINKED_VIEWS:
        return getattr(app, LINKED_VIEWS[name][1], None)
    return _viewer(app, name)


def _pane_hosts(app: Any, name: str) -> bool:
    """Whether *name*'s viewer belongs in the pane rather than its panel."""
    name = _owner(name)
    return _ws_on(app) and not (name == ISOSURFACE and side_by_side(app))


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------


def build_pane_views(app: Any, *, layout_fn: Any) -> None:
    """Banner, per-panel notes, the orbital side-by-side checkbox, wiring.

    Called by ``app_workspace.build_workspace`` (the panels exist by then).
    """
    safe = getattr(app, "_safe_cb", lambda f: f)
    app._pv_holder = ""
    app._pv_slots = {}
    app._pv_suppress = False
    app._pv_iso_has_surface = False

    app._pv_banner_text = widgets.HTML(value="")
    app._pv_back_btn = widgets.Button(
        description="Back to structure",
        icon="undo",
        tooltip="Show the plain structure in the viewer again (measuring, atom picks)",
        layout=layout_fn(width="150px", height="28px"),
    )
    app._pv_banner = widgets.HBox(
        [app._pv_banner_text, app._pv_back_btn],
        layout=layout_fn(
            display="none",
            align_items="center",
            justify_content="space-between",
            gap="6px",
            flex_wrap="wrap",
        ),
    )
    app._pv_banner.add_class(BANNER_CLASS)
    app._pv_banner.add_class(PANE_VIEW_BANNER_CLASS)
    app._pv_back_btn.on_click(lambda _b: show_structure(app))

    app._pv_notes = {}
    app._pv_note_btns = {}
    app._pv_html = {}
    app._pv_pes_linked = False
    app._pv_pes_inbox = widgets.Textarea(
        value="",
        layout=layout_fn(width="1px", height="1px", visibility="hidden"),
    )
    app._pv_pes_inbox.add_class(PES_PICK_INBOX_CLASS)
    app._pv_pes_inbox.observe(safe(lambda ch: _on_pes_inbox(app, ch)), names="value")
    for name in _views():
        text = widgets.HTML(value="")
        btn = widgets.Button(
            description="Show in viewer",
            icon="cube",
            tooltip="Show this in the viewer pane",
            layout=layout_fn(width="150px", height="28px"),
        )
        btn.on_click(lambda _b, n=name: claim(app, n))
        extra = [app._pv_pes_inbox] if name == PES_SCAN else []
        note = widgets.VBox(
            [text, btn, *extra],
            layout=layout_fn(
                gap="6px",
                padding="10px 12px",
                margin="0 0 8px",
                border=f"1px dashed {_theme.css.BORDER}",
            ),
        )
        app._pv_notes[name] = (note, text, btn)
        acc = _accordion(app, name)
        if acc is not None:
            acc.observe(
                safe(lambda ch, n=name: _on_accordion(app, n, ch)),
                names="selected_index",
            )

    # Opt-in side-by-side view for orbitals: next to the generate controls.
    app._iso_side_cb = widgets.Checkbox(
        value=False,
        description="Keep the surface here (side by side with the structure)",
        indent=False,
        tooltip=(
            "Show the surface in this panel and keep the plain structure in "
            "the viewer pane, e.g. HOMO next to the molecule"
        ),
        layout=layout_fn(width="auto", margin="4px 0"),
    )
    controls = getattr(app, "_orb_iso_controls", None)
    if isinstance(controls, widgets.Box):
        controls.children = tuple(controls.children) + (app._iso_side_cb,)
    app._iso_side_cb.observe(safe(lambda ch: on_side_by_side(app, ch)), names="value")

    dd = getattr(app, "vib_mode_dd", None)
    if isinstance(dd, widgets.Widget):
        # Choosing a mode means "show me this mode": into the pane.
        dd.observe(safe(lambda _ch: _on_vib_mode(app)), names="value")

    # Switching the Geometries view (step / overlay, pair, arrow scale) is
    # likewise "show me this".
    for attr in ("_reorg_view_toggle", "_reorg_overlay_pair", "_reorg_exaggerate"):
        w = getattr(app, attr, None)
        if isinstance(w, widgets.Widget):
            w.observe(
                safe(lambda _ch: _on_panel_control(app, GEOMETRIES)), names="value"
            )


# ---------------------------------------------------------------------------
# Moving viewers
# ---------------------------------------------------------------------------


def _find_parent(root: Any, child: Any) -> Optional[Tuple[Any, int]]:
    from quantui.app_setup_dialog import _find_parent as find

    return find(root, child)


def _park(app: Any, name: str) -> None:
    """Take *name*'s viewer out of its panel; its note takes the place."""
    note = app._pv_notes[name][0]
    if name in app._pv_slots:
        old_box, old_idx = app._pv_slots[name]
        current = tuple(old_box.children)
        if old_idx < len(current) and current[old_idx] is note:
            return
        # The panel rebuilt its content (e.g. the Trajectory panel per result).
        app._pv_slots.pop(name)
    acc, out = _accordion(app, name), _slot_widget(app, name)
    hit = _find_parent(acc, out)
    if hit is None:
        return
    box, idx = hit
    kids = list(box.children)
    kids[idx] = note
    box.children = tuple(kids)
    app._pv_slots[name] = (box, idx)


def _unpark(app: Any, name: str) -> None:
    """Put *name*'s viewer back in its panel (workspace off / side by side)."""
    cur = holder(app)
    if cur == name or (cur and name in PANE_VIEWS and _owner(cur) == name):
        _leave_pane(app)
    if name not in app._pv_slots:
        return
    note, out = app._pv_notes[name][0], _slot_widget(app, name)
    box, idx = app._pv_slots.pop(name)
    kids = list(box.children)
    if not (idx < len(kids) and kids[idx] is note):
        hit = _find_parent(_accordion(app, name), note)
        if hit is None:
            # The panel was emptied since (a new result): its next render
            # places the viewer itself (panel_slot).
            logger.debug("pane views: note for %s not found", name)
            return
        box, idx = hit
        kids = list(box.children)
    kids[idx] = out
    box.children = tuple(kids)


def _body(app: Any) -> Any:
    return getattr(app, "_ws_body", None)


def _set_pane_view(app: Any, view: Any) -> None:
    """Put *view* in the pane body's viewer slot (first child)."""
    body = _body(app)
    if body is None:
        return
    kids = list(body.children)
    if kids:
        kids[0] = view
    else:
        kids = [view]
    body.children = tuple(kids)


def _leave_pane(app: Any) -> None:
    """The structure viewer back in the pane (no re-render)."""
    _set_pane_view(app, app._ana_viewer_row)
    app._pv_holder = ""


def claim(app: Any, name: str, *, refresh: bool = True) -> bool:
    """Show *name*'s viewer in the pane. False when it stays where it is."""
    if name not in _views() or not _active(app) or not _pane_hosts(app, name):
        return False
    from quantui.app_pick_mode import pick_mode_active

    if pick_mode_active(app):
        return False  # a Calculate tool is picking on the structure
    available: Any = getattr(app, "_ana_available", set())
    owner = _owner(name)
    if name not in available or owner not in available:
        return False
    cur = holder(app)
    if cur == name:
        return True
    if owner == TRAJECTORY:
        _ensure_trajectory(app)
    if cur and _owner(cur) == owner:
        # The same viewer is already in the pane (a PES click, then the
        # Trajectory panel): only the banner changes, nothing is re-created.
        app._pv_holder = name
        _sync(app)
        _log("pane_view_claimed", name)
        return True
    _park(app, owner)
    if name != owner:
        _park(app, name)
    out = _viewer(app, name)
    if isinstance(out, widgets.Widget):
        out.layout.max_width = "100%"
    _set_pane_view(app, out)
    app._pv_holder = name
    _sync(app)
    if refresh:
        _refresh(app, name)
    _log("pane_view_claimed", name)
    return True


def show_structure(app: Any, *, rerender: bool = True) -> None:
    """Back to the plain structure in the pane (if a panel holds it)."""
    name = holder(app)
    if not name:
        return
    _leave_pane(app)
    _sync(app)
    if rerender and getattr(app, "_analysis_displayed_molecule", None) is not None:
        # The structure viewer was re-created by the move: redraw it with
        # the current picks (measurement highlights) and view settings.
        from quantui.app_workspace import render_viewer

        render_viewer(app, keep_picks=True)
    _log("pane_view_released", name)


def apply_pane_views_layout(app: Any, enabled: bool) -> None:
    """Workspace on: panel viewers live in the pane; off: back home."""
    if not _active(app):
        return
    if enabled:
        for name in _views():
            if _pane_hosts(app, name):
                _park(app, name)
    else:
        show_structure(app, rerender=False)
        for name in _views():
            _unpark(app, name)
    for name in STEPPER_CONTROLS:
        _fill(app, name)  # one fragment in the panel, or split for the pane
    _sync(app)


def reset_for_new_result(app: Any) -> None:
    """A new result (live or History): the pane shows its structure."""
    if not _active(app):
        return
    app._pv_iso_has_surface = False
    app._pv_pes_linked = False
    show_structure(app, rerender=False)
    _sync(app)


# ---------------------------------------------------------------------------
# Triggers
# ---------------------------------------------------------------------------


def _on_accordion(app: Any, name: str, change: Dict[str, Any]) -> None:
    if getattr(app, "_pv_suppress", False) or not _ws_on(app):
        return
    if change.get("new") == 0:
        if name == ISOSURFACE and not getattr(app, "_pv_iso_has_surface", False):
            return  # nothing but the molecule until Generate
        if name == PES_SCAN:
            return  # the plot; a click on a point shows its geometry
        claim(app, name)
    elif holder(app) == name:
        show_structure(app)


def _on_vib_mode(app: Any) -> None:
    _on_panel_control(app, "Vibrational")


def _on_panel_control(app: Any, name: str) -> None:
    """A panel control changed what the panel shows: into the pane."""
    if getattr(app, "_pv_suppress", False) or not _ws_on(app):
        return
    if holder(app) == name:
        _sync(app)  # the banner names the new mode / view
    else:
        claim(app, name)


def _on_pes_inbox(app: Any, change: Dict[str, Any]) -> None:
    """A PES-plot click posted ``"<index> <nonce>"``."""
    raw = str(change.get("new") or "").split()
    if not raw:
        return
    try:
        index = int(raw[0])
    except ValueError:
        return
    show_pes_point(app, index)


def show_pes_point(app: Any, index: int) -> bool:
    """Scan point *index*'s geometry in the pane (a PES-plot click).

    The browser has already moved a built stepper to the point; when the
    trajectory viewer is not built yet it opens on that point.
    """
    if not _active(app) or not _ws_on(app):
        return False
    out = _viewer(app, PES_SCAN)
    if not getattr(out, "outputs", None):
        app._traj_start_index = max(0, int(index))
    return claim(app, PES_SCAN)


def claim_for_surface(app: Any, label: str = "") -> None:
    """Generate was pressed: the new surface goes to the pane.

    Claimed before the surface lands, so nothing needs re-applying.
    """
    if not _active(app):
        return
    app._pv_iso_has_surface = True
    app._pv_iso_label = str(label or "")
    claim(app, ISOSURFACE, refresh=False)


def on_side_by_side(app: Any, change: Dict[str, Any]) -> None:
    """Isosurface "Keep the surface here": in the panel, or the pane's."""
    if not _ws_on(app):
        return
    if bool(change.get("new")):
        if holder(app) == ISOSURFACE:
            show_structure(app)
        _unpark(app, ISOSURFACE)
        _refresh(app, ISOSURFACE)
    else:
        _park(app, ISOSURFACE)
        acc = _accordion(app, ISOSURFACE)
        if (
            acc is not None
            and acc.selected_index == 0
            and getattr(app, "_pv_iso_has_surface", False)
        ):
            claim(app, ISOSURFACE)
    _sync(app)


# ---------------------------------------------------------------------------
# Refresh after a move
# ---------------------------------------------------------------------------


def _refresh(app: Any, name: str) -> None:
    """Re-apply client-side state the move dropped (see module docstring)."""
    try:
        if name == "Vibrational":
            _refresh_vib(app)
        elif name == "Populations":
            if getattr(app, "_last_mulliken_charges", None):
                app._show_mulliken_viewer()
        elif name == ISOSURFACE:
            _push_iso_appearance(app)
    except Exception as exc:  # noqa: BLE001 — a refresh must never break a click
        logger.debug("pane view refresh failed for %s: %s", name, exc)


def _refresh_vib(app: Any) -> None:
    if not getattr(app, "_vib_single_viewer_active", False):
        return  # legacy path: the HTML already is the selected mode
    from quantui.app_visualization import _render_vib_single_viewer

    freq = getattr(app, "_last_vib_freq_result", None)
    mol = getattr(app, "_last_vib_molecule", None)
    dd = getattr(app, "vib_mode_dd", None)
    if freq is None or mol is None or dd is None or dd.value is None:
        return
    modes = [m for _label, m in dd.options]
    _render_vib_single_viewer(app, freq, mol, int(dd.value), modes)


def _push_iso_appearance(app: Any) -> None:
    """Isovalue/opacity/colours again, once the moved viewer exists."""
    bridge = getattr(app, "_iso_js_bridge", None)
    if bridge is None:
        return
    from IPython.display import Javascript, display

    from quantui.app_visualization import iso_render_options
    from quantui.orbital_visualization import orbital_colors
    from quantui.viz_assets import script_json

    opts = iso_render_options(app)
    pos, neg = orbital_colors(str(opts["color_scheme"]))
    payload = script_json(
        {
            "iso": opts["isovalue"],
            "op": opts["opacity"],
            "wf": opts["wireframe"],
            "pos": pos,
            "neg": neg,
            "range": opts["esp_range"],
        }
    )
    # The old viewer's hook may still be defined for a moment: wait for the
    # re-created viewer before pushing (it redefines the hook).
    js = (
        "(function(){var n=0;function go(){n++;"  # noqa: UP031 — JS is brace-dense
        "if(window.__quantuiIsoUpdate){window.__quantuiIsoUpdate(%s);}"
        "else if(n<40){setTimeout(go,50);}}setTimeout(go,600);})();" % payload
    )
    try:
        bridge.clear_output(wait=True)
        with bridge:
            display(Javascript(js))
    except Exception as exc:  # noqa: BLE001 — cosmetic
        logger.debug("iso appearance push failed: %s", exc)


# ---------------------------------------------------------------------------
# Stepper viewers: one fragment, or split between pane and panel
# ---------------------------------------------------------------------------


def _ensure_trajectory(app: Any) -> None:
    """Build the Trajectory viewer if it was never drawn (it renders lazily
    when its panel opens; a PES click can come first)."""
    out = _viewer(app, TRAJECTORY)
    if out is None or bool(getattr(out, "outputs", None)):
        return
    if getattr(app, "_pending_traj_result", None) is None and (
        getattr(app, "_last_traj_result", None) is None
    ):
        return
    try:
        app._on_traj_expand({"new": 0})
    except Exception as exc:  # noqa: BLE001 — a click must never raise
        logger.debug("trajectory build for the pane failed: %s", exc)


def set_viewer_html(app: Any, name: str, parts: Any) -> None:
    """Show a stepper panel's viewer (``ViewerParts`` or plain HTML).

    The single-column layout gets the combined fragment in the panel; with
    the workspace on, the viewer half goes in the (moving) viewer Output and
    the controls half in the panel's controls Output.
    """
    if isinstance(parts, str):
        parts = (parts, parts, "")
    if not isinstance(getattr(app, "_pv_html", None), dict):
        app._pv_html = {}
    app._pv_html[name] = tuple(parts)
    _fill(app, name)


def clear_viewer(app: Any, name: str) -> None:
    """Forget a stepper panel's viewer (a new result)."""
    if isinstance(getattr(app, "_pv_html", None), dict):
        app._pv_html.pop(name, None)
    for out in (_viewer(app, name), getattr(app, STEPPER_CONTROLS[name], None)):
        if isinstance(out, widgets.Output):
            out.outputs = ()


def _fill(app: Any, name: str) -> None:
    parts = (getattr(app, "_pv_html", None) or {}).get(name)
    out = _viewer(app, name)
    ctl = getattr(app, STEPPER_CONTROLS[name], None)
    if parts is None or out is None:
        return
    combined, viewer, controls = parts
    split = _active(app) and _pane_hosts(app, name)
    _set_html(app, out, viewer if split else combined)
    if isinstance(ctl, widgets.Output):
        if split and controls:
            _set_html(app, ctl, controls)
        else:
            ctl.outputs = ()


def _set_html(app: Any, out: Any, html: str) -> None:
    setter = getattr(app, "_set_html_output", None)
    if callable(setter):
        setter(out, html)
    else:
        out.outputs = (
            {
                "output_type": "display_data",
                "data": {"text/html": html},
                "metadata": {},
            },
        )


def panel_slot(app: Any, name: str) -> Any:
    """What a panel's own re-render puts where its viewer goes.

    The viewer itself, or its note while the viewer belongs in the pane: a
    widget in both places would draw two viewers.
    """
    if _active(app) and _pane_hosts(app, name):
        return app._pv_notes[name][0]
    return _viewer(app, name)


def panel_rendered(app: Any, name: str) -> None:
    """A panel rebuilt its content around :func:`panel_slot`: note where the
    note now sits, so the workspace toggle can swap it back."""
    if not _active(app):
        return
    app._pv_slots.pop(name, None)
    if _pane_hosts(app, name):
        hit = _find_parent(_accordion(app, name), app._pv_notes[name][0])
        if hit is not None:
            app._pv_slots[name] = hit
    _sync(app)


def set_pes_linked(app: Any, linked: bool) -> None:
    """The PES plot shown can (or cannot) show its points' geometries."""
    if not _active(app):
        return
    app._pv_pes_linked = bool(linked)
    _sync(app)


def pes_pick_js(index_var: str = "i") -> str:
    """JS for a PES-plot click handler: tell the kernel which point.

    A nonce makes a second click on the same point a change too. Without the
    inbox on the page (workspace off) it does nothing.
    """
    return (
        f'var _qb=document.querySelector(".{PES_PICK_INBOX_CLASS} textarea");'
        f'if(_qb){{_qb.value=String({index_var})+" "+Date.now();'
        '_qb.dispatchEvent(new Event("input",{bubbles:true}));}'
    )


# ---------------------------------------------------------------------------
# Banner and notes
# ---------------------------------------------------------------------------


def _banner_label(app: Any, name: str) -> str:
    if name in LINKED_VIEWS:
        return LINKED_VIEWS[name][2]
    label = PANE_VIEWS[name][1]
    if name == GEOMETRIES:
        toggle = getattr(app, "_reorg_view_toggle", None)
        if getattr(toggle, "value", "step") == "overlay":
            return "Relaxation overlay"
    iso_label = getattr(app, "_pv_iso_label", None)
    if name == ISOSURFACE and iso_label:
        return f"{label}: {iso_label}"
    if name == "Vibrational":
        dd = getattr(app, "vib_mode_dd", None)
        for text, value in getattr(dd, "options", ()) or ():
            if value == getattr(dd, "value", None):
                return f"{label}: {text}"
    return label


def _sync(app: Any) -> None:
    """Banner and panel notes follow the current holder."""
    if not hasattr(app, "_pv_banner"):
        return
    name = holder(app)
    app._pv_banner.layout.display = "" if name else "none"
    if name:
        app._pv_banner_text.value = (
            f'<span style="font-size:12px;color:{_theme.css.TEXT_BODY}">'
            f"Showing <b>{_html.escape(_banner_label(app, name))}</b> from the "
            f"{_html.escape(name)} panel</span>"
        )
    has_surface = bool(getattr(app, "_pv_iso_has_surface", False))
    pes_linked = bool(getattr(app, "_pv_pes_linked", False))
    for panel, (note, text, btn) in app._pv_notes.items():
        here = panel == name
        nothing = (panel == ISOSURFACE and not has_surface) or (
            panel == PES_SCAN and not pes_linked
        )
        if here:
            msg = "Shown in the viewer pane now."
            if panel in STEPPER_CONTROLS:
                msg += " Step or play it with the controls below."
            elif panel in LINKED_VIEWS:
                msg += " Click another point to show its geometry."
        elif panel in LINKED_VIEWS:
            msg = LINKED_VIEWS[panel][3]
        else:
            msg = PANE_VIEWS[panel][2]
        text.value = (
            f'<span style="font-size:12px;color:{_theme.css.TEXT_SECONDARY}">'
            f"{_html.escape(msg)}</span>"
        )
        btn.layout.display = "none" if (here or nothing) else ""
        if panel == PES_SCAN:
            # Nothing to click through to (an interpolated TS-guess profile).
            note.layout.display = "" if pes_linked else "none"
    # A stepper's controls show while they drive something on screen.
    for panel, attr in STEPPER_CONTROLS.items():
        ctl = getattr(app, attr, None)
        if isinstance(ctl, widgets.Widget):
            shown = not _ws_on(app) or (bool(name) and _owner(name) == panel)
            ctl.layout.display = "" if shown else "none"


def _log(event: str, detail: str = "") -> None:
    try:
        from quantui import calc_log as _clog

        _clog.log_event(event, detail)
    except OSError as exc:
        logger.debug("pane view log failed: %s", exc)


__all__ = [
    "GEOMETRIES",
    "ISOSURFACE",
    "LINKED_VIEWS",
    "PANE_VIEWS",
    "PES_PICK_INBOX_CLASS",
    "PES_SCAN",
    "STEPPER_CONTROLS",
    "TRAJECTORY",
    "apply_pane_views_layout",
    "build_pane_views",
    "claim",
    "claim_for_surface",
    "clear_viewer",
    "holder",
    "on_side_by_side",
    "panel_rendered",
    "panel_slot",
    "pes_pick_js",
    "reset_for_new_result",
    "set_pes_linked",
    "set_viewer_html",
    "show_pes_point",
    "show_structure",
    "side_by_side",
]
