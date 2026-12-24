"""Analysis panel state and population helpers used by QuantUIApp."""

from __future__ import annotations

import html as _html_mod
import logging
import types as _types_mod
from pathlib import Path
from typing import Any, Optional

import ipywidgets as widgets

from . import theme as _theme
from .plotly_embed import figure_html as _plotly_figure_html

logger = logging.getLogger(__name__)

_PANEL_UNAVAILABLE_STYLE = (
    f"padding:12px 16px;color:{_theme.css.TEXT_MUTED};font-size:13px;font-style:italic"
)

_MULLIKEN_DIPOLE_TOOLTIP = "Green arrow along μ through the molecular centre of mass"
_MULLIKEN_DIPOLE_TOOLTIP_DISABLED = (
    "Unavailable: this result has no saved μx, μy, μz — re-run to enable the 3D arrow"
)

_CALC_TYPE_LABELS = {
    "single_point": "Single Point",
    "geometry_opt": "Geometry Opt",
    "frequency": "Frequency",
    "tddft": "UV-Vis (TD-DFT)",
    "nmr": "NMR Shielding",
    "pes_scan": "PES Scan",
    "crystal": "Crystal",
}

_CALC_TYPE_BADGES = {
    "single_point": "Single Point",
    "geometry_opt": "Geometry Optimization",
    "frequency": "Frequency Analysis",
    "tddft": "UV-Vis (TD-DFT)",
    "nmr": "NMR Shielding",
    "pes_scan": "PES Scan",
    "crystal": "Crystal",
}


def _panel_unavailable_html(message: str) -> str:
    return f'<div style="{_PANEL_UNAVAILABLE_STYLE}">{_html_mod.escape(message)}</div>'


def _set_panel_unavailable_message(app: Any, panel_name: str, message: str) -> None:
    panel = app._ana_unavail_msgs.get(panel_name)
    if panel is not None:
        panel.value = _panel_unavailable_html(message)


# Panel titles carry a short "— needs <calc type>" hint while the panel has nothing
# to show for the current result, so a student can see which
# panels apply without opening each one. Panels stay visible.
_TITLE_HINT_SEP = " — "


def _base_title(acc: Any) -> str:
    return str(acc.get_title(0) or "").split(_TITLE_HINT_SEP)[0]


def _set_panel_title_hint(app: Any, panel_name: str, hint: str) -> None:
    for name, acc in zip(app._ana_panel_names, app._ana_accordions):
        if name == panel_name:
            base = _base_title(acc)
            acc.set_title(0, f"{base}{_TITLE_HINT_SEP}{hint}" if hint else base)
            return


def _reset_unavailable_messages_for_context(app: Any, ctx: Any) -> None:
    expected_panels = {
        panel_name
        for panel_name, _method_name, _auto in app._PANEL_REGISTRY.get(
            ctx.calc_type, []
        )
    }
    calc_label = _CALC_TYPE_LABELS.get(
        ctx.calc_type,
        str(ctx.calc_type).replace("_", " ").title(),
    )
    for panel_name in app._ana_panel_names:
        if panel_name in expected_panels:
            if panel_name == "Trajectory" and calc_label == "Frequency":
                # Not an error: a Frequency run has a trajectory only when it
                # optimized first.
                # Plain text: the message is HTML-escaped on display, so
                # markup here showed up as literal "<b>" tags (audit UI-12).
                text = (
                    "No optimization steps in this run. Tick “Geometry "
                    "optimization before calculation” to record a trajectory."
                )
            elif panel_name == "ECD":
                text = (
                    "No rotatory strengths in this result — it was saved before "
                    "ECD support, used an ECP basis set, or the TD-DFT step "
                    "failed. Re-run UV-Vis (TD-DFT) to compute them."
                )
            else:
                text = f"This {calc_label} result has no data for this panel."
            _set_panel_unavailable_message(app, panel_name, text)
            _set_panel_title_hint(app, panel_name, "not available for this result")
            continue
        when = app._ana_when_map.get(panel_name, "relevant")
        _set_panel_unavailable_message(app, panel_name, _run_first_text(when))
        _set_panel_title_hint(app, panel_name, f"needs {when}")


def _run_first_text(when: str) -> str:
    """'Run an NMR Shielding calculation to fill this panel.'"""
    article = "an" if when.startswith(("NMR", "A", "E", "I", "O")) else "a"
    return f"Run {article} {when} calculation to fill this panel."


def _analysis_heading_label(ctx: Any) -> str:
    """Return the analysis heading text aligned with history dropdown labels."""
    badge = _CALC_TYPE_BADGES.get(ctx.calc_type, str(ctx.calc_type or "Unknown"))
    from quantui.app_formatters import formula_unicode, friendly_timestamp

    label = str(ctx.label)
    formula = str(getattr(ctx, "formula", "") or "")
    if formula and label.startswith(formula):
        # H₂O, as in the point group and irrep labels beside it (UX-30).
        label = formula_unicode(formula) + label[len(formula) :]
    core = f"[{badge}] {label}"

    ts = friendly_timestamp(str(getattr(ctx, "timestamp", "") or "").strip())
    return f"{ts}  ·  {core}" if ts else core


def build_ana_switcher(app: Any, *, layout_fn: Any) -> None:
    """Initialise analysis panel state and wire accordion re-render observers."""
    panel_meta = [
        (name, getattr(app, attr), when) for name, attr, when in app._PANEL_META
    ]
    app._ana_when_map = {name: when for name, _acc, when in panel_meta}
    app._ana_panel_names = [m[0] for m in panel_meta]
    app._ana_accordions = [m[1] for m in panel_meta]
    app._ana_available = set()
    app._ana_active = ""
    app._ana_unavail_html = widgets.HTML(
        value="",
        layout=layout_fn(display="none", margin="4px 0 8px"),
    )

    # Wrap each accordion child with both an unavailable message and real content.
    app._ana_unavail_msgs = {}
    app._ana_content_boxes = {}
    for name, acc, when in panel_meta:
        unavail = widgets.HTML(
            value=_panel_unavailable_html(_run_first_text(when)),
            layout=layout_fn(display=""),
        )
        content = acc.children[0]
        app._ana_unavail_msgs[name] = unavail
        app._ana_content_boxes[name] = content
        content.layout.display = "none"
        acc.children = (widgets.VBox([unavail, content]),)
        acc.layout.display = ""  # always in the DOM
        acc.selected_index = None  # collapsed until activated
        acc.set_title(0, f"{_base_title(acc)}{_TITLE_HINT_SEP}needs {when}")

    # Re-render Plotly charts when their accordion is expanded by header click.
    app._ir_accordion.observe(
        app._safe_cb(app._on_ir_accordion_show), names=["selected_index"]
    )
    app._raman_accordion.observe(
        app._safe_cb(app._on_raman_accordion_show), names=["selected_index"]
    )
    app._tddft_accordion.observe(
        app._safe_cb(app._on_tddft_accordion_show), names=["selected_index"]
    )
    app._ecd_accordion.observe(
        app._safe_cb(app._on_ecd_accordion_show), names=["selected_index"]
    )
    app._orb_accordion.observe(
        app._safe_cb(app._on_orb_accordion_show), names=["selected_index"]
    )
    app._mulliken_accordion.observe(
        app._safe_cb(app._on_mulliken_accordion_show), names=["selected_index"]
    )
    app._nmr_accordion.observe(
        app._safe_cb(app._on_nmr_accordion_show), names=["selected_index"]
    )


def select_ana_panel(app: Any, name: str) -> None:
    """Mark the primary analysis panel for this result (scroll target).

    Does not collapse other panels: one the student opened stays open.
    """
    app._ana_active = name
    app._ana_unavail_html.layout.display = "none"


def activate_ana_panel(app: Any, name: str, auto_select: bool = True) -> None:
    """Mark a panel as available and reveal its content.

    Only the primary panel (*auto_select*) is expanded; the other panels with
    data stay collapsed with their titles visible (DEC-009: always in the
    DOM, content swapped). Expanding every panel made a Frequency result a
    6,600 px page (UI/UX review 2026-12-05, UX-8).
    """
    app._ana_available.add(name)
    _set_panel_title_hint(app, name, "")
    if name in app._ana_unavail_msgs:
        app._ana_unavail_msgs[name].layout.display = "none"
        app._ana_content_boxes[name].layout.display = ""
    if auto_select:
        for panel_name, acc in zip(app._ana_panel_names, app._ana_accordions):
            if panel_name == name:
                acc.selected_index = 0
                break
        app._select_ana_panel(name)


def scroll_analysis_tab_to_top(app: Any) -> None:
    """Scroll the page to the top of the Analysis tab (3D viewer + context).

    Voilà often lands users mid-page (e.g. on the orbital isosurface panel)
    when switching tabs; nudge the viewport back to the molecule viewer.
    """
    bridge = getattr(app, "_analysis_scroll_bridge", None)
    if bridge is None:
        return
    from IPython.display import Javascript, display

    js = """
(function(){
  function go(){
    var panel=document.querySelector(".quantui-analysis-tab-panel");
    if(panel){
      panel.scrollIntoView({block:"start",inline:"nearest"});
      var y=panel.getBoundingClientRect().top+window.pageYOffset-12;
      window.scrollTo({top:Math.max(0,y),left:0,behavior:"instant"});
      return;
    }
    window.scrollTo(0,0);
  }
  go();
  setTimeout(go,60);
  setTimeout(go,250);
})();
"""
    try:
        bridge.clear_output(wait=True)
        with bridge:
            display(Javascript(js))
    except Exception:
        logger.debug("Analysis scroll-to-top script not sent", exc_info=True)


def deactivate_all_ana_panels(app: Any) -> None:
    """Reset all panels to collapsed/unavailable for a new run/context."""
    app._ana_available.clear()
    app._ana_active = ""
    app._ana_unavail_html.layout.display = "none"
    for name, acc in zip(app._ana_panel_names, app._ana_accordions):
        if name in app._ana_unavail_msgs:
            app._ana_unavail_msgs[name].layout.display = ""
            app._ana_content_boxes[name].layout.display = "none"
        acc.selected_index = None


def apply_analysis_context(app: Any, ctx: Any) -> None:
    """Populate Analysis panels from context and activate panels with data.

    The workspace pane shows the new result's structure; opening the primary
    panel here does not move a panel viewer into the pane (only a student's
    own action does, ``app_pane_views``).
    """
    from quantui.app_pane_views import reset_for_new_result

    reset_for_new_result(app)
    app._pv_suppress = True
    try:
        _apply_analysis_context(app, ctx)
    finally:
        app._pv_suppress = False


def _apply_analysis_context(app: Any, ctx: Any) -> None:
    app._deactivate_all_ana_panels()
    # The level of theory of the result now on display (live run or History),
    # for export provenance; the setup dropdowns may describe a different one.
    app._displayed_level = (
        str(getattr(ctx, "method", "") or ""),
        str(getattr(ctx, "basis", "") or ""),
    )
    _reset_unavailable_messages_for_context(app, ctx)
    app._pending_traj_result = None
    # Safety-net cache so on_traj_expand can recover if the initial render's
    # outputs are missing from traj_output by the time the user views the
    # accordion. Cleared here at context reset; re-set by each
    # _pop_*_trajectory populate method.
    app._last_traj_result = None
    app._traj_render_token = int(getattr(app, "_traj_render_token", 0)) + 1
    app._iso_render_token = int(getattr(app, "_iso_render_token", 0)) + 1
    # Orbital state is consumed by pop_isosurface (and ana_pop_iso_generate
    # when the user clicks Generate). Reset here so a context that doesn't
    # populate these fields (history result without orbitals.npz)
    # cannot leak the prior calc's orbital arrays into the Isosurface panel
    # of an unrelated molecule. Each populate method that wants the panel
    # to activate re-sets these in show_orbital_diagram.
    app._last_orb_info = None
    app._last_orb_mo_coeff = None
    app._last_orb_mo_energy = None
    app._last_orb_mo_occ = None
    app._last_orb_method = None
    # A gallery belongs to the previous result: clear it, and drop any build
    # still running for it.
    app._gallery_token = int(getattr(app, "_gallery_token", 0)) + 1
    _gallery_out = getattr(app, "_orb_gallery_output", None)
    if _gallery_out is not None:
        try:
            app._set_html_output(_gallery_out, "")
        except Exception:  # noqa: BLE001 — never block a context switch
            pass
    app._last_orb_engine_id = "pyscf"
    # Mulliken state consumed by the Populations panel — reset so a context
    # without charges cannot leak the prior calc's chart into this one.
    app._last_mulliken_symbols = None
    app._last_mulliken_charges = None
    app._last_npa_charges = None
    app._npa_unavailable_reason = ""
    app._pop_reference_note = ""
    app._last_bond_orders = None
    app._bond_orders_unavailable_reason = ""
    bo_table = getattr(app, "_bond_order_table", None)
    if bo_table is not None:
        bo_table.value = ""
    app._last_mulliken_dipole = None
    app._last_mulliken_dipole_vector = None
    app._last_mulliken_fig = None
    dip_cb = getattr(app, "_mulliken_dipole_cb", None)
    if dip_cb is not None:
        dip_cb.disabled = False
        dip_cb.value = True
        dip_cb.tooltip = _MULLIKEN_DIPOLE_TOOLTIP
    color_cb = getattr(app, "_mulliken_color_cb", None)
    if color_cb is not None:
        color_cb.value = True
    vivid = getattr(app, "_mulliken_vividness_slider", None)
    if vivid is not None:
        vivid.value = 1.0
    mulliken_out = getattr(app, "_mulliken_mol_output", None)
    if mulliken_out is not None:
        mulliken_out.clear_output()
    app._mulliken_displayed_molecule = None
    app._mulliken_pending_molecule = None
    note = getattr(app, "_mulliken_overlay_note", None)
    if note is not None:
        note.value = ""
    app._last_orb_mol_atom = None
    app._last_orb_mol_basis = None
    # Back to the default name (a populate step may have renamed it), keeping
    # the "— needs …" hint set above; resetting the whole title dropped it.
    _hint = str(app.traj_accordion.get_title(0) or "").partition(_TITLE_HINT_SEP)[2]
    app.traj_accordion.set_title(
        0, "Trajectory Viewer" + (_TITLE_HINT_SEP + _hint if _hint else "")
    )
    # traj_output is a VBox (see app_builders.py traj_output construction);
    # clear children instead of clear_output.
    app.traj_output.children = ()
    from quantui.app_pane_views import clear_viewer

    clear_viewer(app, "Trajectory")
    app._orb_iso_output.clear_output()

    first_auto_selected = False
    expected_panels = {
        panel_name
        for panel_name, _method_name, _want_auto in app._PANEL_REGISTRY.get(
            ctx.calc_type, []
        )
    }
    for panel_name, method_name, want_auto in app._PANEL_REGISTRY.get(
        ctx.calc_type, []
    ):
        try:
            ok = bool(getattr(app, method_name)(ctx))
        except Exception as panel_exc:
            ok = False
            logger.warning("Analysis panel %s failed", method_name, exc_info=True)
            try:
                from quantui import calc_log as _clog

                _clog.log_event(
                    "ana_panel_error",
                    f"{method_name}: {type(panel_exc).__name__}: {panel_exc}"[:300],
                )
            except Exception:
                logger.debug("ana_panel_error event not written", exc_info=True)
        if ok:
            do_auto = want_auto and not first_auto_selected
            app._activate_ana_panel(panel_name, auto_select=do_auto)
            if do_auto:
                first_auto_selected = True

    missing_expected = sorted(expected_panels - app._ana_available)
    if missing_expected:
        try:
            from quantui import calc_log as _clog

            _clog.log_event(
                "ana_expected_panel_missing",
                f"{ctx.calc_type}: {', '.join(missing_expected)}"[:300],
                calc_type=ctx.calc_type,
                source=ctx.source,
                missing_panels=missing_expected,
            )
        except Exception:
            logger.debug("ana_expected_panel_missing event not written", exc_info=True)

    source_suffix = " (from History)" if ctx.source == "history" else ""
    heading = _analysis_heading_label(ctx)
    app._analysis_context_lbl.value = (
        f'<p style="color:{_theme.css.TEXT_STRONG};font-size:15px;font-weight:600;'
        f'margin:4px 0 12px">Analysing: {_html_mod.escape(heading)}'
        f'<span style="font-weight:400;color:{_theme.css.TEXT_SECONDARY}">'
        f"{source_suffix}</span></p>"
    )
    order_analysis_panels(app)
    has_any = bool(app._ana_available)
    app._to_analysis_btn.layout.display = "" if has_any else "none"
    app._analysis_empty_html.layout.display = "none" if has_any else ""
    # Workspace caption + atom-list charge columns follow the new result.
    from quantui.app_workspace import on_analysis_context_applied

    on_analysis_context_applied(app, ctx)


def order_analysis_panels(app: Any) -> None:
    """Panels with data first; the rest after a "Not available" divider.

    Unavailable panels used to sit in fixed order among the useful ones, so a
    Frequency result showed "needs PES Scan" between Populations and the
    vibrations.
    """
    panel = getattr(app, "analysis_tab_panel", None)
    accordions = list(getattr(app, "_ana_accordions", []) or [])
    if panel is None or not accordions:
        return
    divider = getattr(app, "_ana_unavail_divider", None)
    if divider is None:
        divider = widgets.HTML(
            f'<div style="margin:18px 0 6px;font-size:13px;color:{_theme.css.TEXT_MUTED}">'
            "Not available for this result</div>"
        )
        app._ana_unavail_divider = divider
    available: set = getattr(app, "_ana_available", set())
    names = list(app._ana_panel_names)
    have = [a for n, a in zip(names, accordions) if n in available]
    lack = [a for n, a in zip(names, accordions) if n not in available]
    keep = [c for c in panel.children if c not in accordions and c is not divider]
    divider.layout.display = "" if (have and lack) else "none"
    panel.children = tuple(keep + have + [divider] + lack)


def pop_energies(app: Any, ctx: Any) -> bool:
    """Populate Energies panel from live result or history orbitals."""
    result = ctx.live_result
    if result is None and ctx.result_dir is not None:
        try:
            from quantui.results_storage import load_orbitals

            orb = load_orbitals(ctx.result_dir)
            orb.formula = ctx.formula
            # The cube provenance line names the method; the saved orbitals
            # do not carry it, the history context does (audit VIZ-14).
            if not getattr(orb, "method", ""):
                orb.method = getattr(ctx, "method", "") or ""
            result = orb
        except FileNotFoundError:
            return False  # no orbitals saved for this result: panel unavailable
        except Exception:
            logger.warning(
                "Could not load orbitals from %s", ctx.result_dir, exc_info=True
            )
            return False
    return bool(app._show_orbital_diagram(result))


def pop_reorg_geometries(app: Any, ctx: Any) -> bool:
    """Populate the Geometries panel for a reorganization-energy result.

    Works from a live result OR a saved one by reading the same channel payload
    both now carry (``reorg_channels``). That is deliberate: the
    original bug was two paths reading different things, so this one never had
    the chance to grow a second reader.

    Returns False when the payload is absent, which is exactly the case for
    results saved before that payload existed; the panel then stays
    unavailable rather than showing an empty viewer, and the results card
    explains why.
    """
    channels, neutral = _reorg_payload(app, ctx)
    if not channels or not neutral:
        _set_panel_unavailable_message(
            app,
            "Geometries",
            (
                "Not available for this result: the per-channel geometries were "
                "not saved. Re-run the calculation to enable the comparison."
            ),
        )
        return False

    from quantui.reorganization_energy import reorg_geometries

    geoms = reorg_geometries(channels, neutral)
    if len(geoms) < 2:
        return False
    app._reorg_geometries = geoms
    app._reorg_overlay_pair.options = [
        (f"{geoms[0]['label'].split(' — ')[0]} vs {g['label'].split(' — ')[0]}", i)
        for i in range(1, len(geoms))
        for g in [geoms[i]]
    ]
    if app._reorg_overlay_pair.options:
        app._reorg_overlay_pair.value = app._reorg_overlay_pair.options[0][1]
    render_reorg_geometries(app)
    return True


def _reorg_payload(app: Any, ctx: Any) -> tuple[list, dict]:
    """Channel list + neutral geometry, from a live result or a saved one."""
    live = getattr(ctx, "live_result", None)
    if live is not None and getattr(live, "channels", None):
        from quantui.results_storage import _reorg_channels_payload

        payload = _reorg_channels_payload(live) or []
        neutral = payload[0].get("neutral_geometry") if payload else None
        return payload, neutral or {}

    result_dir = getattr(ctx, "result_dir", None)
    if result_dir is not None:
        try:
            from quantui import load_result

            data = load_result(result_dir)
            payload = data.get("reorg_channels") or []
            neutral = payload[0].get("neutral_geometry") if payload else None
            return payload, neutral or {}
        except Exception:  # noqa: BLE001 — a missing panel, never a crash
            return [], {}
    return [], {}


def render_reorg_geometries(app: Any) -> None:
    """Draw the current view (stepper or overlay) into the Geometries panel."""
    geoms = getattr(app, "_reorg_geometries", None)
    if not geoms:
        return
    from quantui.app_pane_views import set_viewer_html
    from quantui.app_visualization import (
        build_reorg_geometry_viewer_parts,
        build_reorg_overlay_html,
    )

    bg = app._plotly_theme_colors()["scene_bgcolor"]
    html: Any
    try:
        if app._reorg_view_toggle.value == "overlay":
            idx = int(app._reorg_overlay_pair.value or 1)
            html = build_reorg_overlay_html(
                geoms[0],
                geoms[idx],
                bgcolor=bg,
                exaggerate=float(getattr(app._reorg_exaggerate, "value", 1.0)),
            )
        else:
            from quantui.app_builders import _REORG_PNG_INBOX_CLASS

            capture_class = (
                _REORG_PNG_INBOX_CLASS
                if getattr(app, "_reorg_png_inbox", None) is not None
                else ""
            )
            html = build_reorg_geometry_viewer_parts(
                geoms, bgcolor=bg, capture_class=capture_class
            )
        # One fragment in the panel, or the viewer in the workspace pane and
        # the stepper controls here (app_pane_views).
        set_viewer_html(app, "Geometries", html)
    except Exception as exc:  # noqa: BLE001
        set_viewer_html(
            app,
            "Geometries",
            f'<p style="color:{_theme.css.ACCENT_ERROR};padding:8px">Geometry view failed: {exc}</p>',
        )


def on_reorg_view_changed(app: Any, change: Any = None) -> None:
    """Toggle between stepper and overlay; the pair picker only applies to one."""
    is_overlay = app._reorg_view_toggle.value == "overlay"
    app._reorg_overlay_pair.layout.display = "" if is_overlay else "none"
    # Only meaningful for the overlay — the stepper shows true positions.
    app._reorg_exaggerate.layout.display = "" if is_overlay else "none"
    render_reorg_geometries(app)


def pop_isosurface(app: Any, ctx: Any) -> bool:
    """Populate Isosurface availability from orbital state.

    Uses ``getattr(..., None)`` for the orbital state fields rather than
    direct attribute access. The attributes are initialized in
    ``QuantUIApp.__init__`` and reset in ``apply_analysis_context`` so they
    are always present in practice, but the defensive read mirrors the
    pattern used by ``render_orbital_isosurface`` and keeps this populator
    robust against future refactors that might call it before the context
    reset has run.
    """
    return (
        getattr(app, "_last_orb_mo_coeff", None) is not None
        and getattr(app, "_last_orb_mol_atom", None) is not None
        and getattr(app, "_last_orb_mol_basis", None) is not None
    )


def pop_geo_trajectory(app: Any, ctx: Any) -> bool:
    """Populate Trajectory panel for geometry optimization contexts."""
    traj = None
    energies: list = []
    if ctx.live_result is not None:
        traj = getattr(ctx.live_result, "trajectory", None)
        energies = list(getattr(ctx.live_result, "energies_hartree", []))
    elif ctx.result_dir is not None:
        traj_file = ctx.result_dir / "trajectory.json"
        if not traj_file.exists():
            _set_panel_unavailable_message(
                app,
                "Trajectory",
                (
                    "Not available for this Geometry Opt history result: "
                    "trajectory.json is missing."
                ),
            )
            return False
        try:
            from quantui.results_storage import load_trajectory

            traj, energies = load_trajectory(ctx.result_dir)
        except Exception as exc:
            logger.warning(
                "Could not load trajectory from %s", ctx.result_dir, exc_info=True
            )
            _set_panel_unavailable_message(
                app,
                "Trajectory",
                (
                    "Not available for this Geometry Opt history result: "
                    f"failed to load trajectory data ({type(exc).__name__})."
                ),
            )
            return False
    if not traj or len(traj) < 2:
        _set_panel_unavailable_message(
            app,
            "Trajectory",
            (
                "Not available for this Geometry Opt result: "
                "trajectory data has fewer than 2 frames."
            ),
        )
        return False
    stub = _types_mod.SimpleNamespace(
        trajectory=traj,
        energies_hartree=energies,
        formula=ctx.formula,
    )
    app._pending_traj_result = stub
    app._last_traj_result = stub
    return True


def pop_preopt_trajectory(app: Any, ctx: Any) -> bool:
    """Populate Trajectory panel for the frequency-time DFT geometry
    optimization trajectory.

    The wrapped operation is a full DFT geom-opt
    at the user's method/basis, not the classical LJ pre-opt that lives
    in ``quantui/preopt.py``. The function name + ``preopt_trajectory.json``
    filename stay (renaming the saved file would break history replay of
    older results) but user-facing strings now say "geometry optimization".
    """
    if ctx.source == "live":
        pre = ctx.preopt_result
        if pre is None:
            return False
        traj = getattr(pre, "trajectory", None)
        energies = list(getattr(pre, "energies_hartree", []))
    else:
        if ctx.result_dir is None:
            return False
        preopt_path = ctx.result_dir / "preopt_trajectory.json"
        if not preopt_path.exists():
            _set_panel_unavailable_message(
                app,
                "Trajectory",
                (
                    "Not available for this Frequency history result: "
                    "preopt_trajectory.json is missing (geometry "
                    "optimization may have been disabled)."
                ),
            )
            return False
        try:
            from quantui.results_storage import load_trajectory

            traj, energies = load_trajectory(
                ctx.result_dir, filename="preopt_trajectory.json"
            )
        except Exception as exc:
            from quantui import calc_log as _clog

            _clog.log_event(
                "pop_preopt_trajectory_error",
                f"{type(exc).__name__}: {exc}"[:300],
            )
            _set_panel_unavailable_message(
                app,
                "Trajectory",
                (
                    "Not available for this Frequency history result: "
                    f"failed to load geometry-optimization trajectory "
                    f"({type(exc).__name__})."
                ),
            )
            return False
    if not traj or len(traj) < 2:
        _set_panel_unavailable_message(
            app,
            "Trajectory",
            (
                "Not available for this Frequency result: "
                "geometry-optimization trajectory has fewer than 2 frames."
            ),
        )
        return False
    stub = _types_mod.SimpleNamespace(
        trajectory=traj,
        energies_hartree=energies,
        formula=ctx.formula,
    )
    app._pending_traj_result = stub
    app._last_traj_result = stub
    app.traj_accordion.set_title(0, "Geometry Optimization Trajectory")
    return True


def pop_vibrational(app: Any, ctx: Any) -> bool:
    """Populate Vibrational panel from live or history frequency data."""
    if ctx.live_result is not None:
        freq_stub = ctx.live_result
        mol = ctx.molecule
    else:
        ir = ctx.spectra_data.get("ir", {})
        mol_data = ctx.spectra_data.get("molecule", {})
        freqs = ir.get("frequencies_cm1")
        ints = ir.get("ir_intensities")
        disps = ir.get("displacements")
        if not freqs:
            _set_panel_unavailable_message(
                app,
                "Vibrational",
                (
                    "Not available for this Frequency history result: "
                    "no frequency data was saved (`frequencies_cm1` empty "
                    "or missing). Re-run the Frequency calculation to "
                    "populate this panel."
                ),
            )
            return False
        if not mol_data.get("atoms"):
            _set_panel_unavailable_message(
                app,
                "Vibrational",
                (
                    "Not available for this Frequency history result: "
                    "no molecule geometry was saved with the result. "
                    "Re-run the Frequency calculation to populate this panel."
                ),
            )
            return False
        if not disps:
            _set_panel_unavailable_message(
                app,
                "Vibrational",
                (
                    "Not available for this Frequency history result: "
                    "per-mode atomic displacements were not persisted with "
                    "this calculation (a known limitation for older saved "
                    "results — displacements began being written to disk in "
                    "a later QuantUI version). Re-run the Frequency "
                    "calculation to enable the animation. "
                    "The IR Spectrum panel still works for this result."
                ),
            )
            return False
        from quantui.molecule import Molecule as _Mol

        mol = _Mol(
            atoms=mol_data["atoms"],
            coordinates=mol_data["coords"],
            charge=mol_data.get("charge", 0),
            multiplicity=mol_data.get("multiplicity", 1),
        )
        freq_stub = _types_mod.SimpleNamespace(
            frequencies_cm1=freqs,
            ir_intensities=ints,
            displacements=disps,
            raman_activities=ir.get("raman_activities") or [],
            mode_irreps=ir.get("mode_irreps"),
        )
    shown = bool(app._show_vib_animation(freq_stub, mol))
    if shown:
        _show_thermochemistry(app, ctx, freq_stub, mol)
    return shown


def _show_thermochemistry(app: Any, ctx: Any, freq_stub: Any, mol: Any) -> None:
    """Thermochemistry box: needs the SCF energy, live or from result.json."""
    from quantui.app_visualization import show_thermo_box

    energy = getattr(ctx.live_result, "energy_hartree", None)
    max_force = getattr(ctx.live_result, "max_force_ev_per_ang", None)
    saved_thermo = getattr(ctx.live_result, "thermo", None)
    if energy is None and ctx.result_dir is not None:
        try:
            import json as _json

            data = _json.loads((Path(ctx.result_dir) / "result.json").read_text())
            energy = data.get("energy_hartree")
            ir = (data.get("spectra") or {}).get("ir") or {}
            max_force = ir.get("max_force_ev_per_ang")
            saved_thermo = ir.get("thermo")
        except Exception:  # noqa: BLE001 — the box just stays hidden
            energy = None
    try:
        show_thermo_box(
            app,
            mol,
            energy,
            getattr(freq_stub, "frequencies_cm1", None),
            max_force_ev_per_ang=max_force,
            saved_thermo=saved_thermo,
        )
    except Exception:  # noqa: BLE001 — informational panel
        pass


def _mode_symmetry_inputs(ctx: Any) -> dict:
    """Saved displacements + geometry, for mode symmetry labels."""
    ir = ctx.spectra_data.get("ir", {})
    mol = ctx.spectra_data.get("molecule", {})
    atoms, coords = mol.get("atoms"), mol.get("coords")
    # Saved at calc time, so labels show without PySCF (viewer VA.9).
    saved = {"mode_irreps": ir["mode_irreps"]} if ir.get("mode_irreps") else {}
    if not ir.get("displacements") or not atoms or not coords:
        return saved
    return {
        "displacements": ir["displacements"],
        "pyscf_mol_atom": list(zip(atoms, coords)),
        **saved,
    }


def pop_ir_spectrum(app: Any, ctx: Any) -> bool:
    """Populate IR panel from live or history frequency data."""
    if ctx.live_result is not None:
        freq_stub = ctx.live_result
    else:
        ir = ctx.spectra_data.get("ir", {})
        freqs = ir.get("frequencies_cm1")
        if not freqs:
            return False
        freq_stub = _types_mod.SimpleNamespace(
            frequencies_cm1=freqs,
            ir_intensities=ir.get("ir_intensities") or [],
            **_mode_symmetry_inputs(ctx),
        )
    return bool(app._show_ir_spectrum(freq_stub))


def pop_raman_spectrum(app: Any, ctx: Any) -> bool:
    """Populate Raman panel from live or history frequency data."""
    if ctx.live_result is not None:
        freq_stub = ctx.live_result
    else:
        ir = ctx.spectra_data.get("ir", {})
        freqs = ir.get("frequencies_cm1")
        if not freqs:
            return False
        solvent = None
        if ctx.result_dir is not None:
            try:
                from quantui import load_result

                solvent = load_result(ctx.result_dir).get("solvent")
            except Exception:  # noqa: BLE001 — only used for the explanation
                solvent = None
        freq_stub = _types_mod.SimpleNamespace(
            frequencies_cm1=freqs,
            raman_activities=ir.get("raman_activities") or [],
            solvent=solvent,
            **_mode_symmetry_inputs(ctx),
        )
    return bool(app._show_raman_spectrum(freq_stub))


def _tddft_state_prefix(ctx: Any) -> str:
    """``"S"`` for a singlet manifold, ``""`` for an open-shell reference."""
    from types import SimpleNamespace

    from quantui.app_formatters import tddft_state_prefix

    if ctx.live_result is not None:
        return tddft_state_prefix(ctx.live_result)
    try:
        from quantui.results_storage import load_result

        data = load_result(ctx.result_dir) if ctx.result_dir is not None else {}
    except Exception:  # noqa: BLE001 — a label must never block the panel
        data = {}
    return tddft_state_prefix(SimpleNamespace(**(data or {})))


def pop_uv_vis(app: Any, ctx: Any) -> bool:
    """Populate UV-Vis panel from live or history TDDFT data."""
    app._tddft_state_prefix = _tddft_state_prefix(ctx)
    if ctx.live_result is not None:
        energies_ev = list(getattr(ctx.live_result, "excitation_energies_ev", []))
        osc = list(getattr(ctx.live_result, "oscillator_strengths", []))
        try:
            wl = list(ctx.live_result.wavelengths_nm())
        except Exception:
            logger.debug("wavelengths_nm() failed; deriving from eV", exc_info=True)
            wl = [1240.0 / e for e in energies_ev if e > 0]
    else:
        uv = ctx.spectra_data.get("uv_vis", {})
        energies_ev = list(uv.get("excitation_energies_ev") or [])
        osc = list(uv.get("oscillator_strengths") or [])
        wl = list(uv.get("wavelengths_nm") or [])
    if not energies_ev or not osc:
        return False
    return bool(app._show_uv_vis_spectrum(energies_ev, osc, wl))


def pop_ecd(app: Any, ctx: Any) -> bool:
    """Populate the ECD panel from live or history TD-DFT rotatory strengths.

    Returns ``False`` when no rotatory strengths exist (an ECP basis, a
    failed TD solve, or a result saved before ECD support) — the panel then
    keeps its "no data" placeholder.
    """
    app._tddft_state_prefix = _tddft_state_prefix(ctx)
    if ctx.live_result is not None:
        energies_ev = list(getattr(ctx.live_result, "excitation_energies_ev", []))
        r_vel = list(getattr(ctx.live_result, "rotatory_strengths_velocity", []) or [])
        r_len = list(getattr(ctx.live_result, "rotatory_strengths_length", []) or [])
    else:
        uv = ctx.spectra_data.get("uv_vis", {}) or {}
        energies_ev = list(uv.get("excitation_energies_ev") or [])
        r_vel = list(uv.get("rotatory_strengths_velocity") or [])
        r_len = list(uv.get("rotatory_strengths_length") or [])
    if not energies_ev or not r_vel or len(r_vel) != len(energies_ev):
        return False
    return bool(app._show_ecd_spectrum(energies_ev, r_vel, r_len))


def pop_bands_dos(app: Any, ctx: Any) -> bool:
    """Populate the Bands & DOS panel for a crystal run (QE.7b).

    Live runs pass the :class:`~quantui.periodic.PeriodicResult`; History
    passes the run folder. Shows the summary, the band structure + DOS
    figure (when the run computed either) and the unit cell. Returns False
    only when no crystal result can be loaded.
    """
    from quantui.periodic import PeriodicResult

    result = ctx.live_result if isinstance(ctx.live_result, PeriodicResult) else None
    if result is None and ctx.result_dir is not None:
        try:
            result = PeriodicResult.load_json(Path(ctx.result_dir) / "result.json")
        except Exception:  # noqa: BLE001 — not a crystal result
            logger.debug("no crystal result in %s", ctx.result_dir, exc_info=True)
            result = None
    if result is None:
        app._bands_summary.value = ""
        app._bands_fig.value = ""
        app._bands_cell.value = ""
        return False
    lines = "".join(
        f"<li>{_html_mod.escape(line)}</li>" for line in result.summary_lines()
    )
    app._bands_summary.value = f'<ul style="margin:4px 0 8px 18px">{lines}</ul>'
    if result.bands is None and result.dos is None:
        app._bands_fig.value = (
            f'<p style="color:{_theme.css.TEXT_SECONDARY};font-size:13px">'
            "Energy-only run: no band structure or DOS to plot. Run “Band "
            "structure” or “Density of states” in the Crystals tab.</p>"
        )
    else:
        from quantui.periodic.plots import plot_bands_dos

        app._bands_fig.value = _plotly_figure_html(
            plot_bands_dos(result), config={"displaylogo": False}
        )
    try:
        from quantui.periodic import Crystal
        from quantui.periodic.plots import plot_crystal

        app._bands_cell.value = _plotly_figure_html(
            plot_crystal(Crystal.from_dict(result.structure), height=320),
            config={"displaylogo": False},
        )
    except Exception:  # noqa: BLE001 — the cell view is optional
        logger.debug("crystal cell view failed", exc_info=True)
        app._bands_cell.value = ""
    app._last_periodic_result = result
    return True


def pop_nmr_shielding(app: Any, ctx: Any) -> bool:
    """Populate NMR panel from live or history shielding data."""
    if ctx.live_result is not None:
        result = ctx.live_result
        atom_symbols = list(getattr(result, "atom_symbols", []))
        shielding = list(getattr(result, "shielding_iso_ppm", []))
        try:
            h_shifts = result.h_shifts()
            c_shifts = result.c_shifts()
        except Exception:
            logger.warning("NMR shift conversion failed", exc_info=True)
            h_shifts, c_shifts = [], []
        ref = getattr(result, "reference_compound", "TMS")
        j_block = getattr(result, "j_couplings", None)
    else:
        nmr = ctx.spectra_data.get("nmr", {})
        j_block = nmr.get("j_couplings")
        atom_symbols = nmr.get("atom_symbols", [])
        shielding = nmr.get("shielding_iso_ppm", [])
        chem = nmr.get("chemical_shifts_ppm", {})
        ref = nmr.get("reference_compound", "TMS")
        h_shifts = [
            (int(i), float(d))
            for i, d in chem.items()
            if int(i) < len(atom_symbols) and atom_symbols[int(i)] == "H"
        ]
        c_shifts = [
            (int(i), float(d))
            for i, d in chem.items()
            if int(i) < len(atom_symbols) and atom_symbols[int(i)] == "C"
        ]
    return bool(
        app._show_nmr_spectrum(
            atom_symbols=atom_symbols,
            shielding_iso_ppm=shielding,
            h_shifts=h_shifts,
            c_shifts=c_shifts,
            reference=ref,
            j_couplings=j_block,
        )
    )


def _mulliken_payload(
    ctx: Any,
) -> tuple[list[str], list[float], Optional[float], Optional[list[float]]]:
    """Atom symbols, Mulliken charges, ‖μ‖, and μ vector from live or history.

    History loads top-level ``result.json`` fields (already persisted by
    ``save_result``) rather than ``spectra`` — charges are not spectra data.
    Older results may lack ``dipole_vector_debye``; magnitude still loads.
    """
    if ctx.live_result is not None:
        result = ctx.live_result
        symbols = list(getattr(result, "atom_symbols", None) or [])
        charges = list(getattr(result, "mulliken_charges", None) or [])
        dip = getattr(result, "dipole_moment_debye", None)
        dip_f = float(dip) if dip is not None else None
        vec_raw = getattr(result, "dipole_vector_debye", None)
        vec = [float(x) for x in vec_raw] if vec_raw is not None else None
        if vec is not None and len(vec) < 3:
            vec = None
        return symbols, charges, dip_f, vec

    result_dir = getattr(ctx, "result_dir", None)
    if result_dir is None:
        return [], [], None, None
    try:
        from quantui import load_result

        data = load_result(result_dir)
    except Exception:  # noqa: BLE001 — missing panel, never a crash
        return [], [], None, None
    symbols = list(data.get("atom_symbols") or [])
    charges_raw = data.get("mulliken_charges")
    if charges_raw is None:
        return symbols, [], None, None
    charges = [float(c) for c in charges_raw]
    dip = data.get("dipole_moment_debye")
    dip_f = float(dip) if dip is not None else None
    vec_raw = data.get("dipole_vector_debye")
    vec = [float(x) for x in vec_raw] if vec_raw is not None else None
    if vec is not None and len(vec) < 3:
        vec = None
    return symbols, charges, dip_f, vec


_POST_HF_PREFIXES = ("MP2", "CCSD")


def _ctx_result_fields(ctx: Any) -> dict:
    """``npa_charges`` / ``bond_orders`` / ``engine_id`` / ``method`` from a
    live or History ctx."""
    if ctx.live_result is not None:
        result = ctx.live_result
        return {
            "npa_charges": getattr(result, "npa_charges", None),
            "bond_orders": getattr(result, "bond_orders", None),
            "engine_id": getattr(result, "engine_id", None) or "pyscf",
            "method": getattr(result, "method", None) or getattr(ctx, "method", ""),
        }
    result_dir = getattr(ctx, "result_dir", None)
    if result_dir is None:
        return {}
    try:
        from quantui import load_result

        data = load_result(result_dir)
    except Exception:  # noqa: BLE001 — missing extras, never a crash
        return {}
    return {
        "npa_charges": data.get("npa_charges"),
        "bond_orders": data.get("bond_orders"),
        "engine_id": data.get("engine_id") or "pyscf",
        "method": data.get("method") or getattr(ctx, "method", ""),
    }


def _npa_payload(ctx: Any, n_atoms: int) -> tuple[Optional[list[float]], str]:
    """NPA charges for *ctx* (or ``None``) and, if ``None``, why — shown in
    the panel so "not computed for this engine" never reads as "zero"."""
    fields = _ctx_result_fields(ctx)
    raw = fields.get("npa_charges")
    if raw is not None:
        try:
            charges = [float(c) for c in raw]
        except (TypeError, ValueError):
            charges = []
        if len(charges) == n_atoms:
            return charges, ""
    engine = str(fields.get("engine_id") or "pyscf")
    if engine.lower() != "pyscf":
        return None, (
            f"NPA charges are not available for the {_html_mod.escape(engine)} "
            "engine (they use PySCF's natural atomic orbitals)."
        )
    if getattr(ctx, "source", "") == "history":
        return None, (
            "NPA charges were not saved with this History result (saved before "
            "NPA was added, or the analysis failed). Re-run to compute them."
        )
    return None, "NPA charges could not be computed for this result."


def _bond_orders_payload(ctx: Any, n_atoms: int) -> tuple[Optional[list[dict]], str]:
    """Validated bond-order pairs for *ctx* (or ``None``) and, if ``None``, why.

    An empty list is valid data (no pair reached the threshold, e.g. a
    single atom); ``None`` means "not computed".
    """
    fields = _ctx_result_fields(ctx)
    raw = fields.get("bond_orders")
    if raw is not None:
        pairs: list[dict] = []
        try:
            for item in raw:
                i, j = int(item["i"]), int(item["j"])
                if not (0 <= i < n_atoms and 0 <= j < n_atoms):
                    raise ValueError("atom index out of range")
                w = item.get("wiberg")
                pairs.append(
                    {
                        "i": i,
                        "j": j,
                        "mayer": float(item["mayer"]),
                        "wiberg": None if w is None else float(w),
                    }
                )
        except (KeyError, TypeError, ValueError, AttributeError):
            pairs = []
            raw = None
        if raw is not None:
            return pairs, ""
    engine = str(fields.get("engine_id") or "pyscf")
    if engine.lower() != "pyscf":
        return None, (
            "Bond orders are not available for the "
            f"{_html_mod.escape(engine)} engine (computed from PySCF's density "
            "and overlap matrices)."
        )
    if getattr(ctx, "source", "") == "history":
        return None, (
            "Bond orders were not saved with this History result (saved before "
            "they were added, or the analysis failed). Re-run to compute them."
        )
    return None, "Bond orders could not be computed for this result."


def _is_post_hf(method: str) -> bool:
    return str(method or "").upper().startswith(_POST_HF_PREFIXES)


def pop_mulliken(app: Any, ctx: Any) -> bool:
    """Populate the Mulliken Populations panel (table + bar chart + overlays).

    Returns False when charges are missing so the accordion stays on its
    placeholder (reflections/07 Rules 2–4). Both live and history paths share
    this code via :func:`_mulliken_payload`.
    """
    try:
        symbols, charges, dipole, dip_vec = _mulliken_payload(ctx)
        if not symbols or not charges or len(symbols) != len(charges):
            if getattr(ctx, "source", "") == "history":
                msg = (
                    "Mulliken charges were not saved with this History result. "
                    "Re-run Single Point or Geometry Opt to populate this panel "
                    "(table, chart, charge colours, and dipole arrow)."
                )
            else:
                msg = (
                    "Mulliken charges are not available for this result "
                    "(the run may have stopped before population analysis)."
                )
            _set_panel_unavailable_message(app, "Populations", msg)
            return False
        npa, npa_reason = _npa_payload(ctx, len(symbols))
        bond_orders, bo_reason = _bond_orders_payload(ctx, len(symbols))
        method = str(
            _ctx_result_fields(ctx).get("method") or getattr(ctx, "method", "") or ""
        )
        return bool(
            show_mulliken_populations(
                app,
                symbols,
                charges,
                dipole,
                dipole_vector=dip_vec,
                molecule=_mulliken_molecule(app, ctx),
                npa_charges=npa,
                npa_unavailable_reason=npa_reason,
                bond_orders=bond_orders,
                bond_orders_unavailable_reason=bo_reason,
                reference_note=(
                    "Charges and bond orders are from the HF reference "
                    f"density, not the correlated {_html_mod.escape(method)} "
                    "density."
                    if _is_post_hf(method)
                    else ""
                ),
            )
        )
    except Exception as exc:
        try:
            from quantui import calc_log as _clog

            _clog.log_event(
                "mulliken_populate_error",
                f"{type(exc).__name__}: {exc}"[:300],
                calc_type=getattr(ctx, "calc_type", ""),
            )
        except Exception:  # noqa: BLE001 — telemetry self-guard
            pass
        _set_panel_unavailable_message(
            app,
            "Populations",
            (
                "Could not load Mulliken data for this result "
                f"({type(exc).__name__})."
            ),
        )
        return False


def _mulliken_molecule(app: Any, ctx: Any = None) -> Any:
    """Best molecule for the Mulliken panel viewer (geometry for overlays)."""
    if ctx is not None:
        mol = getattr(ctx, "molecule", None)
        if mol is not None:
            return mol
        result_dir = getattr(ctx, "result_dir", None)
        if result_dir is not None:
            try:
                from quantui import load_result
                from quantui.app_history import mol_from_result_dir

                data = load_result(result_dir)
                mol = mol_from_result_dir(result_dir, data)
                if mol is not None:
                    return mol
            except Exception:
                logger.debug(
                    "No molecule from %s; using displayed one",
                    result_dir,
                    exc_info=True,
                )
    return getattr(app, "_analysis_displayed_molecule", None) or getattr(
        app, "_molecule", None
    )


def show_mulliken_populations(
    app: Any,
    atom_symbols: list,
    charges: list,
    dipole_debye: Optional[float] = None,
    *,
    dipole_vector: Optional[list] = None,
    molecule: Any = None,
    npa_charges: Optional[list] = None,
    npa_unavailable_reason: str = "",
    bond_orders: Optional[list] = None,
    bond_orders_unavailable_reason: str = "",
    reference_note: str = "",
) -> bool:
    """Write the charge table + Plotly chart into the Populations accordion.

    Mulliken charges are required; NPA charges (CHEM.2) are optional — when
    present they get their own table column and the Mulliken/NPA toggle
    switches the chart and 3D colouring between the two schemes. Bond
    orders (CHEM.3) fill their own table and the optional 3D bond labels.
    """
    if not atom_symbols or not charges or len(atom_symbols) != len(charges):
        return False

    app._last_mulliken_symbols = list(atom_symbols)
    app._last_mulliken_charges = [float(c) for c in charges]
    if npa_charges is not None and len(npa_charges) == len(atom_symbols):
        app._last_npa_charges = [float(c) for c in npa_charges]
        app._npa_unavailable_reason = ""
    else:
        app._last_npa_charges = None
        app._npa_unavailable_reason = npa_unavailable_reason or (
            "NPA charges are not available for this result."
        )
    app._pop_reference_note = reference_note
    if bond_orders is not None:
        app._last_bond_orders = [dict(b) for b in bond_orders]
        app._bond_orders_unavailable_reason = ""
    else:
        app._last_bond_orders = None
        app._bond_orders_unavailable_reason = bond_orders_unavailable_reason or (
            "Bond orders are not available for this result."
        )
    app._last_mulliken_dipole = (
        float(dipole_debye) if dipole_debye is not None else None
    )
    if dipole_vector is not None and len(dipole_vector) >= 3:
        app._last_mulliken_dipole_vector = [float(x) for x in dipole_vector[:3]]
        if app._last_mulliken_dipole is None:
            import math

            app._last_mulliken_dipole = math.sqrt(
                sum(v * v for v in app._last_mulliken_dipole_vector)
            )
    else:
        app._last_mulliken_dipole_vector = None

    # Enable/disable the dipole toggle when no vector is available (old History).
    has_vec = app._last_mulliken_dipole_vector is not None
    dip_cb = getattr(app, "_mulliken_dipole_cb", None)
    if dip_cb is not None:
        dip_cb.disabled = not has_vec
        if not has_vec:
            dip_cb.value = False
        dip_cb.tooltip = (
            _MULLIKEN_DIPOLE_TOOLTIP if has_vec else _MULLIKEN_DIPOLE_TOOLTIP_DISABLED
        )

    note = getattr(app, "_mulliken_overlay_note", None)
    if note is not None:
        if has_vec:
            note.value = ""
        else:
            note.value = (
                f'<p style="font-size:12px;color:{_theme.css.TEXT_MUTED_LIGHT};'
                'margin:0 0 8px;font-style:italic">'
                "Dipole arrow needs saved μ<sub>x</sub>, μ<sub>y</sub>, "
                "μ<sub>z</sub> — re-run this calculation to enable.</p>"
            )

    _sync_charge_scheme_toggle(app)
    render_population_text(app)
    render_bond_order_table(app)

    update_mulliken_figure(app)
    # Cache geometry for lazy render when the accordion becomes visible.
    # Voilà often skips <script> execution in hidden DOM; the authoritative
    # draw happens in ``_on_mulliken_accordion_show``.
    app._mulliken_pending_molecule = molecule
    return True


def _sync_charge_scheme_toggle(app: Any) -> None:
    """Enable the Mulliken/NPA toggle only when NPA charges exist."""
    tb = getattr(app, "_pop_scheme_tb", None)
    note = getattr(app, "_pop_scheme_note", None)
    has_npa = getattr(app, "_last_npa_charges", None) is not None
    if tb is not None:
        if not has_npa and tb.value != "mulliken":
            tb.value = "mulliken"
        tb.disabled = not has_npa
    if note is not None:
        reason = getattr(app, "_npa_unavailable_reason", "") or ""
        note.value = (
            ""
            if has_npa or not reason
            else (
                f'<p style="font-size:12px;color:{_theme.css.TEXT_MUTED_LIGHT};'
                f'margin:0 0 6px;font-style:italic">{reason}</p>'
            )
        )


def render_population_text(app: Any) -> None:
    """Summary (charge sum, dipole) and per-atom table for the active scheme."""
    from quantui.app_formatters import signed
    from quantui.populations_overlay import active_charge_scheme, displayed_charges

    scheme = active_charge_scheme(app)
    label = "NPA" if scheme == "npa" else "Mulliken"
    shown = displayed_charges(app)
    muted = f"color:{_theme.css.TEXT_MUTED_LIGHT};font-size:12px"
    summary_bits = []
    ref_note = getattr(app, "_pop_reference_note", "") or ""
    if ref_note:
        summary_bits.append(f'<span style="{muted}">{ref_note}</span>')
    summary_bits.append(
        f"Sum of {label} charges: <b>{signed(sum(shown), 4)} e</b>"
        f' <span style="{muted}">(should match the molecular charge)</span>'
    )
    dip_vec = app._last_mulliken_dipole_vector
    if app._last_mulliken_dipole is not None:
        if dip_vec is not None:
            vx, vy, vz = dip_vec
            summary_bits.append(
                f"Dipole moment: <b>{app._last_mulliken_dipole:.4f} D</b>"
                f' <span style="{muted}">'
                f"(μ = [{signed(vx, 3)}, {signed(vy, 3)}, {signed(vz, 3)}] D"
                " — SCF density)</span>"
            )
        else:
            summary_bits.append(
                f"Dipole moment: <b>{app._last_mulliken_dipole:.4f} D</b>"
                f' <span style="{muted}">'
                "(magnitude only — re-run to enable the 3D arrow)</span>"
            )
    app._mulliken_summary.value = (
        f'<p style="font-size:13px;color:{_theme.css.TEXT_HEADING};margin:0 0 8px">'
        + "<br>".join(summary_bits)
        + "</p>"
    )

    npa = getattr(app, "_last_npa_charges", None)
    th = (
        f'<th style="text-align:left;color:{_theme.css.TEXT_SECONDARY};'
        'font-size:12px;padding:2px 14px 2px 0">'
    )
    td_sym = f'<td style="padding:2px 14px 2px 0;color:{_theme.css.TEXT_SECONDARY}">'

    def _td(value: float, active: bool) -> str:
        weight = "font-weight:600;" if active else ""
        return (
            f'<td style="padding:2px 14px 2px 0;color:{_theme.css.TEXT_HEADING};'
            f'font-family:monospace;{weight}">{value:+.4f}</td>'
        )

    rows = []
    for i, sym in enumerate(app._last_mulliken_symbols):
        cells = [f"{td_sym}{_html_mod.escape(sym)}{i + 1}</td>"]
        cells.append(_td(app._last_mulliken_charges[i], scheme == "mulliken"))
        if npa is not None:
            cells.append(_td(npa[i], scheme == "npa"))
        rows.append("<tr>" + "".join(cells) + "</tr>")
    header = f"{th}Atom</th>"
    if npa is not None:
        header += f"{th}Mulliken (e)</th>{th}NPA (e)</th>"
    else:
        header += f"{th}Charge (e)</th>"
    app._mulliken_table.value = (
        '<table style="border-collapse:collapse;margin:0 0 10px;font-size:13px">'
        f"<tr>{header}</tr>{''.join(rows)}</table>"
    )


def render_bond_order_table(app: Any) -> None:
    """Mayer / Wiberg table (strongest first) or the unavailable reason."""
    out = getattr(app, "_bond_order_table", None)
    if out is None:
        return
    dd = getattr(app, "_bond_label_dd", None)
    pairs = getattr(app, "_last_bond_orders", None)
    muted = (
        f"font-size:12px;color:{_theme.css.TEXT_MUTED_LIGHT};margin:0 0 6px;"
        "font-style:italic"
    )
    if pairs is None:
        if dd is not None:
            dd.value = "off"
            dd.disabled = True
        reason = getattr(app, "_bond_orders_unavailable_reason", "") or ""
        out.value = f'<p style="{muted}">{reason}</p>' if reason else ""
        return
    if dd is not None:
        dd.disabled = False
    from quantui.population_analysis import BOND_ORDER_MIN

    symbols = list(getattr(app, "_last_mulliken_symbols", None) or [])

    def _label(k: int) -> str:
        sym = symbols[k] if k < len(symbols) else "?"
        return f"{_html_mod.escape(sym)}{k + 1}"

    th = (
        f'<th style="text-align:left;color:{_theme.css.TEXT_SECONDARY};'
        'font-size:12px;padding:2px 14px 2px 0">'
    )
    td = (
        f'<td style="padding:2px 14px 2px 0;color:{_theme.css.TEXT_HEADING};'
        'font-family:monospace">'
    )
    td_sym = f'<td style="padding:2px 14px 2px 0;color:{_theme.css.TEXT_SECONDARY}">'
    rows = []
    for bo in pairs:
        w = bo.get("wiberg")
        rows.append(
            f"<tr>{td_sym}{_label(bo['i'])}–{_label(bo['j'])}</td>"
            f"{td}{float(bo['mayer']):.3f}</td>"
            f"{td}{'—' if w is None else f'{float(w):.3f}'}</td></tr>"
        )
    if not rows:
        rows.append(
            f'<tr><td colspan="3" style="{muted}">No atom pair reaches '
            f"{BOND_ORDER_MIN:.2f}.</td></tr>"
        )
    out.value = (
        f'<div style="font-size:12px;color:{_theme.css.TEXT_SECONDARY};'
        'font-weight:600;margin:4px 0 2px">Bond orders</div>'
        '<div style="max-height:260px;overflow-y:auto">'
        '<table style="border-collapse:collapse;margin:0 0 4px;font-size:13px">'
        f"<tr>{th}Atoms</th>{th}Mayer</th>{th}Wiberg (NAO)</th></tr>"
        f"{''.join(rows)}</table></div>"
        f'<p style="{muted}">Pairs with both indices below '
        f"{BOND_ORDER_MIN:.2f} are not listed.</p>"
    )


def on_charge_scheme_changed(app: Any) -> None:
    """Mulliken/NPA toggle: re-render text, chart and 3D colours."""
    if not getattr(app, "_last_mulliken_charges", None):
        return
    render_population_text(app)
    update_mulliken_figure(app)
    from quantui.populations_overlay import push_populations_overlay

    push_populations_overlay(app)


def update_mulliken_figure(app: Any) -> None:
    """Re-render the charge bar chart (active scheme) into ``app._mulliken_fig``."""
    from quantui.populations_overlay import active_charge_scheme, displayed_charges

    symbols = getattr(app, "_last_mulliken_symbols", None)
    charges = displayed_charges(app)
    if not symbols or not charges:
        return
    try:

        from quantui.mulliken_plot import plot_mulliken_charges

        fig = plot_mulliken_charges(
            symbols,
            charges,
            scheme="NPA" if active_charge_scheme(app) == "npa" else "Mulliken",
        )
        app._apply_plotly_theme(fig)
        app._last_mulliken_fig = fig
        app._set_html_output(
            app._mulliken_fig,
            _plotly_figure_html(
                fig,
                full_html=False,
                config={"responsive": True},
            ),
        )
    except Exception as exc:
        app._last_mulliken_fig = None
        try:
            from quantui import calc_log as _clog

            _clog.log_event("mulliken_fig_error", f"{type(exc).__name__}: {exc}"[:300])
        except Exception:  # noqa: BLE001 — telemetry self-guard
            pass


def pop_pes_plot(app: Any, ctx: Any) -> bool:
    """Populate PES plot panel from live or history scan data."""
    result = ctx.live_result
    if result is None:
        scan = ctx.spectra_data.get("pes_scan", {})
        if int((scan or {}).get("dimensions") or 1) == 2:
            return _pop_pes_plot_2d(app, ctx, scan)
        if not scan or not scan.get("energies_hartree"):
            return False
        # Failed scan points are saved as NaN (or null): a NaN first element
        # would make plain min() return NaN and blank the whole profile.
        energies_ha = [
            float("nan") if e is None else float(e) for e in scan["energies_hartree"]
        ]
        finite = [e for e in energies_ha if e == e]
        if not finite:
            return False
        atom_indices = scan.get("atom_indices", [])
        scan_type = scan.get("scan_type", "bond")
        x_vals = scan.get("scan_parameter_values", [])
        e_min = min(finite)
        hartree_to_kcal = 627.5094740631
        e_rel = [(e - e_min) * hartree_to_kcal for e in energies_ha]
        idx = [i + 1 for i in atom_indices]
        if scan_type == "bond":
            label = f"Bond {idx[0]}–{idx[1]} / Å" if len(idx) >= 2 else "Bond / Å"
        elif scan_type == "angle":
            label = (
                f"Angle {idx[0]}–{idx[1]}–{idx[2]} / °"
                if len(idx) >= 3
                else "Angle / °"
            )
        else:
            label = (
                f"Dihedral {idx[0]}–{idx[1]}–{idx[2]}–{idx[3]} / °"
                if len(idx) >= 4
                else "Dihedral / °"
            )
        result = _types_mod.SimpleNamespace(
            scan_type=scan_type,
            atom_indices=atom_indices,
            scan_parameter_values=x_vals,
            energies_hartree=energies_ha,
            energies_relative_kcal=e_rel,
            scan_coordinate_label=label,
            converged_all=True,
        )
    return bool(app._show_pes_scan_result(result))


def _pop_pes_plot_2d(app: Any, ctx: Any, scan: dict) -> bool:
    """A saved 2-D scan: rebuild the grid (and its geometries, for "Save min
    geometry" and click-to-view) and draw the map."""
    frames: list = []
    if ctx.result_dir is not None and (ctx.result_dir / "trajectory.json").exists():
        try:
            from quantui.results_storage import load_trajectory

            frames, _ = load_trajectory(ctx.result_dir)
        except Exception:  # noqa: BLE001 — optional probe: the map needs no frames
            frames = []
    try:
        from quantui.app_pes2d import history_result_from_block

        result = history_result_from_block(scan, ctx, frames)
    except (KeyError, TypeError, ValueError, IndexError):
        _set_panel_unavailable_message(
            app, "PES Scan", "Not available: this 2-D scan result is incomplete."
        )
        return False
    if not any(e == e for row in result.energies_grid for e in row):
        return False
    return bool(app._show_pes_scan_result(result))


def pop_irc_profile(app: Any, ctx: Any) -> bool:
    """IRC energy profile in the PES Scan panel: energy against the
    mass-weighted reaction coordinate, zero at the transition state."""
    block = None
    if ctx.live_result is not None and hasattr(ctx.live_result, "to_spectra"):
        block = ctx.live_result.to_spectra()
    if block is None:
        block = (ctx.spectra_data or {}).get("irc") or {}
    energies = [
        float("nan") if e is None else float(e)
        for e in (block.get("energies_hartree") or [])
    ]
    s_vals = list(block.get("reaction_coordinate") or [])
    finite = [e for e in energies if e == e]
    if len(energies) < 2 or len(s_vals) != len(energies) or not finite:
        _set_panel_unavailable_message(
            app, "PES Scan", "Not available: this IRC result has no path data."
        )
        return False
    # The path's frames, so "Save lowest-energy geometry" works here too.
    frames: list = []
    if ctx.live_result is not None:
        frames = list(getattr(ctx.live_result, "trajectory", []) or [])
    elif ctx.result_dir is not None and (ctx.result_dir / "trajectory.json").exists():
        try:
            from quantui.results_storage import load_trajectory

            frames, _ = load_trajectory(ctx.result_dir)
        except Exception:  # noqa: BLE001 — the plot does not need them
            frames = []
    hartree_to_kcal = 627.5094740631
    e_min = min(finite)  # NaN-safe: a NaN first point no longer poisons min()
    result = _types_mod.SimpleNamespace(
        scan_type="irc",
        atom_indices=[],
        coordinates_list=frames,
        scan_parameter_values=s_vals,
        energies_hartree=energies,
        energies_relative_kcal=[(e - e_min) * hartree_to_kcal for e in energies],
        scan_coordinate_label="Reaction coordinate / Å·amu½",
        converged_all=True,
    )
    return bool(app._show_pes_scan_result(result))


def pop_ts_guess_profile(app: Any, ctx: Any) -> bool:
    """Transition State from reactant + product: the interpolated path's
    energy profile in the PES Scan panel, the starting guess starred."""
    block = None
    guess = getattr(ctx.live_result, "guess", None) if ctx.live_result else None
    if guess is not None and hasattr(guess, "to_spectra"):
        block = guess.to_spectra()
    if block is None:
        block = (ctx.spectra_data or {}).get("ts_guess") or {}
    raw = list(block.get("energies_hartree") or [])
    x_vals = list(block.get("path_fraction") or [])
    energies = [float("nan") if e is None else float(e) for e in raw]
    finite = [e for e in energies if e == e]
    if len(energies) < 3 or len(x_vals) != len(energies) or not finite:
        _set_panel_unavailable_message(
            app,
            "PES Scan",
            "Not available: this transition-state search started from a single "
            "geometry. Choose a Product structure to get an interpolated path "
            "and its energy profile.",
        )
        return False
    hartree_to_kcal = 627.5094740631
    e_ref = energies[0] if energies[0] == energies[0] else min(finite)
    result = _types_mod.SimpleNamespace(
        scan_type="ts_guess",
        atom_indices=[],
        coordinates_list=[],
        scan_parameter_values=x_vals,
        energies_hartree=energies,
        energies_relative_kcal=[(e - e_ref) * hartree_to_kcal for e in energies],
        scan_coordinate_label="Reactant → product (fraction of path length)",
        converged_all=all(e == e for e in energies),
        # Star the starting guess instead of the minimum, and do not link
        # clicks to the Trajectory panel (it plays the search, not the path).
        highlight_index=block.get("guess_index"),
        highlight_name="TS guess (highest image)",
        link_trajectory=False,
    )
    return bool(app._show_pes_scan_result(result))


def pop_pes_trajectory(app: Any, ctx: Any) -> bool:
    """Populate Trajectory panel from live or history PES scan data."""
    traj: list = []
    energies: list = []
    if ctx.live_result is not None:
        traj = list(getattr(ctx.live_result, "coordinates_list", []))
        energies = list(getattr(ctx.live_result, "energies_hartree", []))
    elif ctx.result_dir is not None:
        traj_file = ctx.result_dir / "trajectory.json"
        if not traj_file.exists():
            _set_panel_unavailable_message(
                app,
                "Trajectory",
                (
                    "Not available for this PES Scan history result: "
                    "trajectory.json is missing."
                ),
            )
            return False
        try:
            from quantui.results_storage import load_trajectory

            traj, energies = load_trajectory(ctx.result_dir)
        except Exception as exc:
            logger.warning(
                "Could not load trajectory from %s", ctx.result_dir, exc_info=True
            )
            _set_panel_unavailable_message(
                app,
                "Trajectory",
                (
                    "Not available for this PES Scan history result: "
                    f"failed to load trajectory data ({type(exc).__name__})."
                ),
            )
            return False
    if not traj or len(traj) < 2:
        _set_panel_unavailable_message(
            app,
            "Trajectory",
            (
                "Not available for this PES Scan result: "
                "trajectory data has fewer than 2 frames."
            ),
        )
        return False
    stub = _types_mod.SimpleNamespace(
        coordinates_list=traj,
        energies_hartree=energies,
        trajectory=None,
        formula=ctx.formula,
    )
    app._pending_traj_result = stub
    app._last_traj_result = stub
    app.traj_accordion.set_title(0, "Geometry at Each Scan Point")
    return True
