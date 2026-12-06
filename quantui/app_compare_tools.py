"""Compare tab tools: spectrum overlay, structure overlay, reaction energy.

Built under the Compare tab's result list by :func:`build_compare_tools`
(called from ``app_builders.build_compare_section``). Every tool reads the
results ticked in that list (``app.compare_select``), loads their
``result.json`` read-only, and draws into its own always-present output:
the sections never appear or disappear, only their contents change.

Nothing is written to a result folder or anywhere else on disk: exports
(HTML/PNG figure, CSV data) are offered as in-memory download links.

Numbers come from pure modules:
:mod:`quantui.spectrum_overlay`, :mod:`quantui.structure_overlay`,
:mod:`quantui.reaction_energy`.
"""

from __future__ import annotations

import html
import json
import logging
from pathlib import Path
from typing import Any, List, Optional, Tuple

import ipywidgets as widgets

from quantui import theme as _theme

logger = logging.getLogger(__name__)

_TOOLS_INTRO = (
    "These tools use the results ticked above. Nothing is saved to the "
    "result folders; exports are offered as downloads."
)


def _msg(text: str, kind: str = "info") -> str:
    color = {
        "info": _theme.css.TEXT_SECONDARY,
        "error": _theme.css.ACCENT_ERROR,
        "warn": _theme.css.ACCENT_WARNING,
        "ok": _theme.css.ACCENT_SUCCESS,
    }.get(kind, _theme.css.TEXT_SECONDARY)
    return f'<div style="color:{color};font-size:13px;margin:4px 0">{text}</div>'


def series_colors(palette_id: str) -> List[str]:
    """Six distinguishable trace colours from the active palette's accents."""
    p = _theme.get_palette(palette_id)
    return [
        p.accent_info,
        p.accent_warning,
        p.accent_success,
        p.accent_purple,
        p.accent_teal,
        p.accent_error,
    ]


def _palette_id(app: Any) -> str:
    return str(getattr(getattr(app, "theme_btn", None), "value", "") or "Dark")


def _selected_results(app: Any) -> Tuple[List[Tuple[Path, dict]], List[str]]:
    """``[(result_dir, data), ...]`` for the ticked results, and load errors."""
    from quantui.results_storage import load_result

    out: List[Tuple[Path, dict]] = []
    errors: List[str] = []
    for path_str in getattr(app.compare_select, "value", ()) or ():
        if not path_str:
            continue
        p = Path(path_str)
        try:
            out.append((p, load_result(p)))
        except (OSError, ValueError) as exc:
            errors.append(f"{p.name}: {exc}")
    return out, errors


# ── Build ───────────────────────────────────────────────────────────────────


def build_compare_tools(app: Any, *, layout_fn: Any) -> widgets.Widget:
    """Build the three tool sections; returns the container to mount."""
    from quantui.reaction_energy import ENERGY_UNITS
    from quantui.spectrum_overlay import KINDS

    # Spectrum overlay
    app._cmpx_spec_kind_dd = widgets.Dropdown(
        options=[(info.title, key) for key, info in KINDS.items()],
        value="ir",
        description="Spectrum:",
        style={"description_width": "70px"},
        layout=layout_fn(width="220px"),
    )
    app._cmpx_spec_mode_tb = widgets.ToggleButtons(
        options=["Stick", "Broadened"],
        value="Stick",
        style={"button_width": "90px"},
    )
    app._cmpx_spec_fwhm = widgets.BoundedFloatText(
        value=KINDS["ir"].fwhm_default,
        min=0.001,
        max=1000.0,
        step=1.0,
        description="FWHM:",
        style={"description_width": "50px"},
        layout=layout_fn(width="150px"),
        tooltip="Full width at half maximum of each band (broadened mode)",
    )
    app._cmpx_spec_fwhm_unit = widgets.HTML(
        f'<span style="color:{_theme.css.TEXT_MUTED};font-size:12px">'
        f"{KINDS['ir'].fwhm_unit}</span>"
    )
    app._cmpx_spec_norm_cb = widgets.Checkbox(
        value=False,
        description="Normalize each to its maximum",
        indent=False,
        layout=layout_fn(width="auto"),
    )
    app._cmpx_spec_btn = widgets.Button(
        description="Overlay spectra",
        icon="line-chart",
        button_style="primary",
        layout=layout_fn(width="160px"),
        tooltip="Draw the chosen spectrum of 2–6 ticked results on one plot",
    )
    app._cmpx_spec_status = widgets.HTML()
    app._cmpx_spec_fig = widgets.Output(layout=layout_fn(width="100%"))
    app._cmpx_spec_fmt_dd = widgets.Dropdown(
        options=[("HTML", "html"), ("PNG", "png")],
        value="html",
        tooltip="Export format",
        layout=layout_fn(width="90px"),
    )
    app._cmpx_spec_export_btn = widgets.Button(
        description="Export plot", icon="download", layout=layout_fn(width="120px")
    )
    app._cmpx_spec_copy_btn = widgets.Button(
        description="Copy data", icon="clipboard", layout=layout_fn(width="110px")
    )
    app._cmpx_spec_export_status = widgets.HTML()
    app._cmpx_js_out = widgets.Output(layout=layout_fn(height="0px"))
    app._cmpx_spec_series = []
    app._cmpx_spec_missing = []
    app._cmpx_last_spec_fig = None

    spectrum_box = widgets.VBox(
        [
            widgets.HBox(
                [app._cmpx_spec_kind_dd, app._cmpx_spec_mode_tb],
                layout=layout_fn(flex_wrap="wrap", gap="8px", align_items="center"),
            ),
            widgets.HBox(
                [
                    app._cmpx_spec_fwhm,
                    app._cmpx_spec_fwhm_unit,
                    app._cmpx_spec_norm_cb,
                ],
                layout=layout_fn(flex_wrap="wrap", gap="8px", align_items="center"),
            ),
            app._cmpx_spec_btn,
            app._cmpx_spec_status,
            app._cmpx_spec_fig,
            widgets.HBox(
                [
                    app._cmpx_spec_fmt_dd,
                    app._cmpx_spec_export_btn,
                    app._cmpx_spec_copy_btn,
                ],
                layout=layout_fn(flex_wrap="wrap", gap="6px", align_items="center"),
            ),
            app._cmpx_spec_export_status,
            app._cmpx_js_out,
        ],
        layout=layout_fn(gap="4px"),
    )

    # Structure overlay
    app._cmpx_struct_btn = widgets.Button(
        description="Overlay structures",
        icon="object-group",
        button_style="primary",
        layout=layout_fn(width="170px"),
        tooltip="Superimpose two ticked results with the same atoms",
    )
    app._cmpx_struct_status = widgets.HTML()
    app._cmpx_struct_out = widgets.Output(layout=layout_fn(width="100%"))
    structure_box = widgets.VBox(
        [
            widgets.HTML(
                _msg(
                    "Tick exactly two results whose structures list the same "
                    "atoms in the same order (for example two conformers, or one "
                    "molecule optimized with two methods)."
                )
            ),
            app._cmpx_struct_btn,
            app._cmpx_struct_status,
            app._cmpx_struct_out,
        ],
        layout=layout_fn(gap="4px"),
    )

    # Reaction energy
    app._cmpx_rxn_load_btn = widgets.Button(
        description="Use ticked results",
        icon="list",
        layout=layout_fn(width="170px"),
        tooltip="List the ticked results so you can set sides and coefficients",
    )
    app._cmpx_rxn_rows = widgets.VBox(layout=layout_fn(gap="2px"))
    app._cmpx_rxn_unit_dd = widgets.Dropdown(
        options=list(ENERGY_UNITS),
        value="kcal/mol",
        description="Units:",
        style={"description_width": "50px"},
        layout=layout_fn(width="170px"),
    )
    app._cmpx_rxn_btn = widgets.Button(
        description="Compute",
        icon="calculator",
        button_style="primary",
        layout=layout_fn(width="120px"),
    )
    app._cmpx_rxn_out = widgets.HTML()
    app._cmpx_rxn_entries = []
    app._cmpx_rxn_result = None
    reaction_box = widgets.VBox(
        [
            widgets.HTML(
                _msg(
                    "Set each result as a reactant or a product with a whole-number "
                    "coefficient. ΔE uses the total energies; ΔH and ΔG need a "
                    "Frequency result (thermochemistry) for every species."
                )
            ),
            app._cmpx_rxn_load_btn,
            app._cmpx_rxn_rows,
            widgets.HBox(
                [app._cmpx_rxn_unit_dd, app._cmpx_rxn_btn],
                layout=layout_fn(gap="8px", align_items="center"),
            ),
            app._cmpx_rxn_out,
        ],
        layout=layout_fn(gap="4px"),
    )

    app._cmpx_help_btn = widgets.Button(
        description="?",
        layout=layout_fn(width="28px", height="28px", padding="0"),
        tooltip="How the overlays and reaction energies work — opens Help",
    )
    app.compare_tools_accordion = widgets.Accordion(
        children=[spectrum_box, structure_box, reaction_box]
    )
    for i, title in enumerate(
        ("Spectrum overlay", "Structure overlay", "Reaction energy")
    ):
        app.compare_tools_accordion.set_title(i, title)
    app.compare_tools_accordion.selected_index = None
    wire_compare_tools(app)
    return widgets.VBox(
        [
            widgets.HBox(
                [
                    widgets.HTML(
                        f'<b style="color:{_theme.css.TEXT_HEADING};font-size:14px">'
                        "Overlay and reaction tools</b>"
                    ),
                    app._cmpx_help_btn,
                ],
                layout=layout_fn(align_items="center", gap="8px", margin="12px 0 0"),
            ),
            widgets.HTML(_msg(_TOOLS_INTRO)),
            app.compare_tools_accordion,
        ]
    )


def wire_compare_tools(app: Any) -> None:
    """Button clicks and (``_safe_cb``-wrapped) observers for the tools."""
    app._cmpx_spec_btn.on_click(lambda _b: on_overlay_spectra(app))
    app._cmpx_spec_export_btn.on_click(lambda _b: on_export_spectrum_overlay(app))
    app._cmpx_spec_copy_btn.on_click(lambda _b: on_copy_spectrum_overlay(app))
    app._cmpx_struct_btn.on_click(lambda _b: on_overlay_structures(app))
    app._cmpx_rxn_load_btn.on_click(lambda _b: on_reaction_load(app))
    app._cmpx_rxn_btn.on_click(lambda _b: on_reaction_compute(app))
    app._cmpx_help_btn.on_click(lambda _b: app._show_help_topic("comparing_results"))
    safe = app._safe_cb
    app._cmpx_spec_kind_dd.observe(
        safe(lambda ch: on_spectrum_kind_changed(app, ch)), names="value"
    )
    for w in (app._cmpx_spec_mode_tb, app._cmpx_spec_fwhm, app._cmpx_spec_norm_cb):
        w.observe(safe(lambda _ch: render_spectrum_overlay(app)), names="value")
    app._cmpx_rxn_unit_dd.observe(safe(lambda _ch: render_reaction(app)), names="value")


# ── Spectrum overlay ────────────────────────────────────────────────────────


def on_spectrum_kind_changed(app: Any, change: Any = None) -> None:
    """New kind: its own default FWHM and unit; redraw if a plot is shown."""
    from quantui.spectrum_overlay import KINDS

    kind = app._cmpx_spec_kind_dd.value
    info = KINDS[kind]
    app._cmpx_spec_fwhm_unit.value = (
        f'<span style="color:{_theme.css.TEXT_MUTED};font-size:12px">'
        f"{info.fwhm_unit}</span>"
    )
    had_plot = bool(app._cmpx_spec_series)
    app._cmpx_spec_series = []
    app._cmpx_spec_fwhm.value = info.fwhm_default
    if had_plot:
        on_overlay_spectra(app)


def on_overlay_spectra(app: Any) -> None:
    """Load the chosen spectrum of every ticked result and draw the overlay."""
    from quantui.spectrum_overlay import (
        KINDS,
        MAX_SERIES,
        MIN_SERIES,
        series_from_saved,
    )

    kind = app._cmpx_spec_kind_dd.value
    title = KINDS[kind].title
    chosen, load_errors = _selected_results(app)
    series, missing = series_from_saved([d for _p, d in chosen], kind)
    notes = []
    if load_errors:
        notes.append(
            _msg("Could not load: " + html.escape("; ".join(load_errors)), "error")
        )
    if missing:
        notes.append(
            _msg(
                f"No {html.escape(title)} spectrum in: "
                + html.escape(", ".join(missing))
                + " (left out).",
                "warn",
            )
        )
    if len(series) < MIN_SERIES or len(series) > MAX_SERIES:
        app._cmpx_spec_series = []
        app._cmpx_last_spec_fig = None
        app._set_html_output(app._cmpx_spec_fig, "")
        notes.insert(
            0,
            _msg(
                f"Tick {MIN_SERIES}–{MAX_SERIES} results that have a "
                f"{html.escape(title)} spectrum ({len(series)} found).",
                "error",
            ),
        )
        app._cmpx_spec_status.value = "".join(notes)
        return
    app._cmpx_spec_series = series
    app._cmpx_spec_missing = missing
    app._cmpx_spec_status.value = "".join(notes)
    render_spectrum_overlay(app)


def render_spectrum_overlay(app: Any) -> None:
    """Redraw the overlay from the loaded series with the current controls."""
    series = list(getattr(app, "_cmpx_spec_series", []) or [])
    if not series:
        return
    from quantui.plotly_embed import figure_html
    from quantui.spectrum_overlay import build_overlay_figure

    try:
        fig = build_overlay_figure(
            series,
            app._cmpx_spec_kind_dd.value,
            mode=app._cmpx_spec_mode_tb.value.lower(),
            fwhm=float(app._cmpx_spec_fwhm.value),
            normalize=bool(app._cmpx_spec_norm_cb.value),
            colors=series_colors(_palette_id(app)),
        )
        app._apply_plotly_theme(fig)
        fig.update_layout(showlegend=True)
    except ValueError as exc:
        app._cmpx_last_spec_fig = None
        app._cmpx_spec_status.value = _msg(html.escape(str(exc)), "error")
        return
    app._cmpx_last_spec_fig = fig
    app._set_html_output(
        app._cmpx_spec_fig, figure_html(fig, config={"responsive": True})
    )


def _overlay_stem(app: Any) -> str:
    return f"{app._cmpx_spec_kind_dd.value}_overlay"


def export_overlay_html(fig: Any) -> str:
    """Standalone HTML document of *fig* (plotly.js inlined: must open alone)."""
    import plotly.io as pio

    return str(
        pio.to_html(
            fig, include_plotlyjs=True, full_html=True, config={"responsive": True}
        )
    )


def on_export_spectrum_overlay(app: Any) -> None:
    """Offer the overlay as an HTML or PNG download (nothing written to disk)."""
    from quantui.downloads import bytes_download_link_html, text_download_link_html

    fig = getattr(app, "_cmpx_last_spec_fig", None)
    status = app._cmpx_spec_export_status
    if fig is None:
        status.value = _msg("No overlay to export yet.", "error")
        return
    stem = _overlay_stem(app)
    if app._cmpx_spec_fmt_dd.value == "png":
        try:
            # Requires kaleido (and, for kaleido >= 1, a Chrome/Chromium).
            data = fig.to_image(format="png", scale=2)
        except Exception as exc:
            logger.warning("Spectrum overlay PNG export failed: %s", exc)
            msg = " ".join(str(exc).split()) or type(exc).__name__
            status.value = _msg("PNG export failed: " + html.escape(msg), "error")
            return
        status.value = bytes_download_link_html(data, f"{stem}.png")
        return
    status.value = text_download_link_html(export_overlay_html(fig), f"{stem}.html")


def on_copy_spectrum_overlay(app: Any) -> None:
    """Overlay data as CSV: clipboard (if the browser allows) and a download."""
    from IPython.display import Javascript, display

    from quantui.downloads import text_download_link_html
    from quantui.spectrum_overlay import KINDS, overlay_csv

    fig = getattr(app, "_cmpx_last_spec_fig", None)
    status = app._cmpx_spec_export_status
    if fig is None:
        status.value = _msg("No overlay data to copy yet.", "error")
        return
    title = f"{KINDS[app._cmpx_spec_kind_dd.value].title} overlay"
    csv_text = overlay_csv(fig, title=title)
    app._cmpx_js_out.clear_output()
    with app._cmpx_js_out:
        display(
            Javascript(
                "try { navigator.clipboard.writeText("
                f"{json.dumps(csv_text)}); }} catch (e) {{}}"
            )
        )
    status.value = _msg(
        "Copied to the clipboard if the browser allowed it.", "ok"
    ) + text_download_link_html(csv_text, f"{_overlay_stem(app)}_data.csv")


# ── Structure overlay ───────────────────────────────────────────────────────


def _displacement_table(ov: Any, n: int = 5) -> str:
    import numpy as np

    order = list(np.argsort(-ov.displacements_ang))[:n]
    cell = "padding:2px 12px;text-align:right"
    rows = "".join(
        f"<tr><td style='padding:2px 12px'>{html.escape(ov.atoms[i])}{i + 1}</td>"
        f"<td style='{cell}'>{ov.displacements_ang[i]:.4f}</td></tr>"
        for i in order
    )
    return (
        f'<table style="border-collapse:collapse;font-size:12px;'
        f'color:{_theme.css.TEXT_BODY};margin:4px 0">'
        f"<tr><th style='padding:2px 12px;text-align:left'>Atom</th>"
        f"<th style='{cell}'>Displacement (Å)</th></tr>{rows}</table>"
    )


def overlay_report_html(ov: Any) -> str:
    from quantui.structure_overlay import overlay_summary_rows

    rows = "".join(
        f'<tr><td style="padding:3px 18px 3px 0;color:{_theme.css.TEXT_LABEL}">'
        f"{html.escape(k)}</td>"
        f'<td style="color:{_theme.css.TEXT_HEADING}">{html.escape(v)}</td></tr>'
        for k, v in overlay_summary_rows(ov)
    )
    return (
        f'<table style="border-collapse:collapse;font-size:13px;margin:4px 0">'
        f"{rows}</table>"
        f'<div style="font-size:12px;color:{_theme.css.TEXT_MUTED}">'
        "Largest per-atom displacements after the all-atom fit:</div>"
        + _displacement_table(ov)
    )


def on_overlay_structures(app: Any) -> None:
    """Superimpose the two ticked results and show both in one view."""
    from quantui.spectrum_overlay import unique_labels
    from quantui.structure_overlay import (
        legend_html,
        overlay_structures,
        overlay_view_html,
        saved_structure,
    )
    from quantui.viz_backend_router import VizTask

    chosen, load_errors = _selected_results(app)
    status = app._cmpx_struct_status
    if load_errors:
        status.value = _msg(
            "Could not load: " + html.escape("; ".join(load_errors)), "error"
        )
        return
    if len(chosen) != 2:
        status.value = _msg(
            f"Tick exactly two results to overlay ({len(chosen)} ticked).", "error"
        )
        app._set_html_output(app._cmpx_struct_out, "")
        return
    labels = unique_labels([d for _p, d in chosen])
    structs = [saved_structure(p, d) for p, d in chosen]
    for lbl, st in zip(labels, structs):
        if st is None:
            status.value = _msg(
                f"No structure is saved with {html.escape(lbl)}.", "error"
            )
            app._set_html_output(app._cmpx_struct_out, "")
            return
    (atoms_a, xyz_a), (atoms_b, xyz_b) = structs  # type: ignore[misc]
    try:
        ov = overlay_structures(atoms_a, xyz_a, atoms_b, xyz_b)
    except ValueError as exc:
        status.value = _msg(html.escape(str(exc)), "error")
        app._set_html_output(app._cmpx_struct_out, "")
        return
    status.value = ""
    palette = _theme.get_palette(_palette_id(app))
    second = palette.accent_warning
    parts = [overlay_report_html(ov)]
    backend = app._resolve_backend(VizTask.STRUCTURE_OVERLAY)
    if backend is None:
        parts.append(
            _msg("No 3-D viewer is available here (py3Dmol is not installed).", "warn")
        )
    else:
        tc = _theme.plotly_colors(_palette_id(app))
        try:
            view = overlay_view_html(
                ov, second_color=second, bgcolor=tc["scene_bgcolor"]
            )
        except (ImportError, ValueError, RuntimeError) as exc:
            logger.warning("Structure overlay view failed: %s", exc)
            view = ""
        if view:
            parts.append(
                legend_html(labels[0], labels[1], palette.text_strong, second)
                + _theme.frame_viewer_html(view, width=560)
            )
        else:
            parts.append(_msg("The 3-D view could not be built.", "warn"))
    app._set_html_output(app._cmpx_struct_out, "".join(parts))


# ── Reaction energy ─────────────────────────────────────────────────────────


def on_reaction_load(app: Any) -> None:
    """One row per ticked result: side dropdown and coefficient."""
    from quantui.reaction_energy import MAX_COEFFICIENT, species_from_saved
    from quantui.spectrum_overlay import unique_labels

    chosen, load_errors = _selected_results(app)
    app._cmpx_rxn_entries = []
    app._cmpx_rxn_result = None
    if not chosen:
        app._cmpx_rxn_rows.children = ()
        app._cmpx_rxn_out.value = _msg(
            "Tick the results that take part first.", "error"
        )
        return
    labels = unique_labels([d for _p, d in chosen])
    rows: List[Any] = []
    for k, ((_p, data), lbl) in enumerate(zip(chosen, labels)):
        species = species_from_saved(data, label=lbl)
        side = widgets.Dropdown(
            options=[
                ("Reactant", "reactant"),
                ("Product", "product"),
                ("Not used", ""),
            ],
            value="product" if k == len(chosen) - 1 and len(chosen) > 1 else "reactant",
            layout=widgets.Layout(width="120px"),
        )
        coef = widgets.BoundedIntText(
            value=1, min=1, max=MAX_COEFFICIENT, layout=widgets.Layout(width="70px")
        )
        thermo = "" if species.has_thermo else " · no thermochemistry"
        rows.append(
            widgets.HBox(
                [
                    coef,
                    side,
                    widgets.HTML(
                        f'<span style="font-size:13px;color:{_theme.css.TEXT_BODY}">'
                        f"{html.escape(lbl)}</span>"
                        f'<span style="font-size:12px;color:{_theme.css.TEXT_MUTED}">'
                        f"{thermo}</span>"
                    ),
                ],
                layout=widgets.Layout(align_items="center", gap="6px"),
            )
        )
        app._cmpx_rxn_entries.append((species, side, coef))
    app._cmpx_rxn_rows.children = tuple(rows)
    note = (
        _msg("Could not load: " + html.escape("; ".join(load_errors)), "error")
        if load_errors
        else ""
    )
    app._cmpx_rxn_out.value = note + _msg(
        "Set the sides and coefficients, then press Compute."
    )


def on_reaction_compute(app: Any) -> None:
    from quantui.reaction_energy import Term, compute_reaction

    entries = list(getattr(app, "_cmpx_rxn_entries", []) or [])
    if not entries:
        app._cmpx_rxn_out.value = _msg(
            "Press “Use ticked results” first to list the species.", "error"
        )
        return
    terms = [
        Term(species, int(coef.value), side.value)
        for species, side, coef in entries
        if side.value
    ]
    app._cmpx_rxn_result = compute_reaction(terms)
    render_reaction(app)


def _fmt_energy(value_ha: Optional[float], unit: str) -> str:
    from quantui.reaction_energy import convert_energy

    if value_ha is None:
        return "—"
    digits = 4 if unit == "eV" else 2
    return f"{convert_energy(value_ha, unit):+.{digits}f} {html.escape(unit)}"


def reaction_html(result: Any, unit: str) -> str:
    """Report for a :class:`~quantui.reaction_energy.ReactionResult`."""
    from quantui.reaction_energy import format_counts

    parts = [
        f'<div style="font-size:14px;margin:6px 0;color:{_theme.css.TEXT_HEADING}">'
        f"<b>{html.escape(result.equation())}</b></div>"
    ]
    for e in result.errors:
        parts.append(_msg("✖ " + html.escape(e), "error"))
    if result.reactant_counts or result.product_counts:
        parts.append(
            f'<div style="font-size:12px;color:{_theme.css.TEXT_MUTED}">'
            f"Atoms — reactants: {html.escape(format_counts(result.reactant_counts))}; "
            f"products: {html.escape(format_counts(result.product_counts))}</div>"
        )
    if result.ok:
        label = f'style="padding:3px 18px 3px 0;color:{_theme.css.TEXT_LABEL}"'
        val = f'style="color:{_theme.css.TEXT_HEADING};font-family:monospace"'
        cond = ""
        if result.temperature_k is not None:
            cond = f" ({result.temperature_k:g} K, {result.pressure_atm:g} atm)"
        rows = [
            ("ΔE (electronic)", _fmt_energy(result.delta_e_hartree, unit)),
            ("ΔH" + cond, _fmt_energy(result.delta_h_hartree, unit)),
            ("ΔG" + cond, _fmt_energy(result.delta_g_hartree, unit)),
        ]
        parts.append(
            '<table style="border-collapse:collapse;font-size:13px;margin:6px 0">'
            + "".join(
                f"<tr><td {label}>{html.escape(k)}</td><td {val}>{v}</td></tr>"
                for k, v in rows
            )
            + "</table>"
        )
        parts.append(
            f'<div style="font-size:12px;color:{_theme.css.TEXT_MUTED}">'
            "Products minus reactants: a negative value means the products are "
            "lower (exothermic / exergonic).</div>"
        )
        if result.thermo_note:
            parts.append(_msg(html.escape(result.thermo_note), "info"))
    for w in result.warnings:
        parts.append(_msg("⚠ " + html.escape(w), "warn"))
    return "".join(parts)


def render_reaction(app: Any) -> None:
    result = getattr(app, "_cmpx_rxn_result", None)
    if result is None:
        return
    app._cmpx_rxn_out.value = reaction_html(result, app._cmpx_rxn_unit_dd.value)
