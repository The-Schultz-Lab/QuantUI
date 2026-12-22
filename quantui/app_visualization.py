"""Visualization and rendering helpers used by QuantUIApp."""

from __future__ import annotations

import html
import logging
import threading
import time
from contextlib import contextmanager
from html import escape as _escape  # for scopes where `html` is a local str
from pathlib import Path
from typing import Any, List, NamedTuple, Optional, cast

import ipywidgets as widgets

from quantui import theme as _theme
from quantui.app_builders import (
    _MOL_ANALYSIS_PNG_INBOX_CLASS,
    _MOL_RESULTS_PNG_INBOX_CLASS,
    _ORB_PNG_INBOX_CLASS,
    _TRAJ_PNG_INBOX_CLASS,
    _VIB_PNG_INBOX_CLASS,
)
from quantui.app_workspace import (
    finalize_viewer_html,
    on_result_shown,
    results_viewer_shown,
    viewer_render_kwargs,
)
from quantui.downloads import download_link_html as _download_link_html
from quantui.orbital_visualization import (
    _GENERIC_CAPTURE_JS,
    _png_capture_controls,
    pretty_irrep,
)
from quantui.plotly_embed import figure_html as _plotly_figure_html
from quantui.symmetry import html_irrep
from quantui.viz_assets import fit_zoom, fit_zoom_js, orient_js, orient_view
from quantui.viz_assets import script_json as _script_json

logger = logging.getLogger(__name__)


def _start_daemon(target: Any, *args: Any, **kwargs: Any) -> bool:
    """Run *target* on a daemon thread; return False if it ran inline instead.

    Browser (Pyodide/WebAssembly) builds of the viewer have no threads —
    ``Thread.start`` raises ``RuntimeError`` — so fall back to a synchronous
    call there. On normal Python this is exactly ``Thread(...).start()``.
    """
    try:
        threading.Thread(target=target, args=args, kwargs=kwargs, daemon=True).start()
    except RuntimeError:
        target(*args, **kwargs)
        return False
    return True


def _show_plot_error(app: Any, out: Any, what: str, exc: BaseException) -> None:
    """Replace a plot that failed to rebuild with a visible error.

    The ``except`` paths used to log and null the stored figure but leave the
    Output widget alone, so the previous result's plot stayed on screen as if
    it belonged to this one (audit VIZ-11).
    """
    if out is None:
        return
    detail = html.escape(f"{type(exc).__name__}: {exc}")
    try:
        app._set_html_output(
            out,
            f'<p style="color:var(--q-accent-error,#b91c1c);padding:8px">⚠ {html.escape(what)} could '
            f"not be plotted: {detail}</p>",
        )
    except Exception:  # noqa: BLE001 — error display must never raise
        pass


@contextmanager
def _viz_render_event(app: Any, task: Any, backend: Any, **extras: Any):
    """Lifecycle telemetry context manager for one render-path execution.

    Emits ``viz_render_start`` on entry and ``viz_render_done`` /
    ``viz_render_error`` on exit, each with ``elapsed_ms``. Wraps the
    actual backend render work; the router decision itself is logged
    separately by ``app._resolve_backend`` via ``viz_route_decision``.

    Extra kwargs are appended as ``key=value`` pairs to the event body
    (e.g. ``mode=3`` for vib renders, ``idx=12`` for trajectory frames).
    All log writes are best-effort — failures never propagate.
    """
    from quantui import calc_log as _clog_evt

    t0 = time.perf_counter()
    pref = getattr(app, "_viz_backend_preference", "auto")
    extras_str = " ".join(f"{k}={v}" for k, v in extras.items())
    base = f"task={task} pref={pref} backend={backend}"
    fields = f"{base} {extras_str}".strip()
    try:
        _clog_evt.log_event("viz_render_start", fields)
    except Exception:
        pass
    try:
        yield
    except Exception as exc:
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        try:
            _clog_evt.log_event(
                "viz_render_error",
                f"{fields} elapsed_ms={elapsed_ms} "
                f"err={type(exc).__name__}:{exc}"[:300],
            )
        except Exception:
            pass
        raise
    else:
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        try:
            _clog_evt.log_event(
                "viz_render_done",
                f"{fields} elapsed_ms={elapsed_ms}",
            )
        except Exception:
            pass


def show_result_3d(
    app: Any,
    molecule: Any,
    extra_output: Any = None,
    *,
    render_html_fn: Any,
) -> None:
    """Render molecule 3D structure in result and optional extra output panels.

    Backend selection goes through ``app._resolve_backend(task)`` per-output:

    - ``result_viz_output`` uses ``VizTask.STRUCTURE_VIEW_RESULTS``.
    - ``extra_output == _analysis_mol_output`` uses ``ANALYSIS_STRUCTURE_VIEW``.
    - Any other extra_output uses ``STRUCTURE_VIEW_RESULTS`` as a safe default.

    ``render_html_fn`` must return self-contained HTML (e.g.
    ``visualization_py3dmol.render_molecule_html``); the HTML is routed through
    ``app._set_html_output`` so the viewer is replaced as a single atomic
    ``Output.outputs`` swap. This avoids the nested-Output + ``display(viz)``
    pattern that caused a trajectory regression and an Analysis-tab top
    viewer rendering blank with 🙁 on history replay.
    """
    if render_html_fn is None or molecule is None:
        return
    from quantui.viz_backend_router import VizTask as _VT

    is_analysis_output = extra_output is not None and extra_output is getattr(
        app, "_analysis_mol_output", None
    )

    # Results-tab viewer: only without the workspace pane, which is then
    # the one viewer (UX-7).
    if app.result_viz_output is not None and results_viewer_shown(app):
        chosen = app._resolve_backend(_VT.STRUCTURE_VIEW_RESULTS)
        if chosen is not None:
            with _viz_render_event(
                app,
                task="structure_view_results",
                backend=str(chosen),
            ):
                html = render_html_fn(
                    molecule,
                    backend=str(chosen),
                    style=app._viz_style,
                    lighting=app._viz_lighting,
                    bgcolor=app._plotly_theme_colors()["scene_bgcolor"],
                    capture_class=_MOL_RESULTS_PNG_INBOX_CLASS,
                    # The result card above already names the molecule.
                    show_info=False,
                )
                app._set_html_output(app.result_viz_output, html)

    # A result replaces whatever a Calculate tool was picking on in the
    # workspace viewer; it shows normally (click-to-measure).
    if is_analysis_output:
        from quantui.app_pick_mode import pause_for_result

        pause_for_result(app)

    # Optional second viewer (typically the Analysis tab).
    if extra_output is not None:
        task = (
            _VT.ANALYSIS_STRUCTURE_VIEW
            if is_analysis_output
            else _VT.STRUCTURE_VIEW_RESULTS
        )
        chosen = app._resolve_backend(task)
        if chosen is not None:
            task_label = (
                "analysis_structure_view"
                if is_analysis_output
                else "structure_view_results"
            )
            with _viz_render_event(app, task=task_label, backend=str(chosen)):
                html = render_html_fn(
                    molecule,
                    backend=str(chosen),
                    style=app._viz_style,
                    lighting=app._viz_lighting,
                    bgcolor=app._plotly_theme_colors()["scene_bgcolor"],
                    capture_class=(
                        _MOL_ANALYSIS_PNG_INBOX_CLASS if is_analysis_output else ""
                    ),
                    show_info=False,
                    # Workspace pane size + atom labels (app_workspace).
                    **(viewer_render_kwargs(app) if is_analysis_output else {}),
                )
                if is_analysis_output:
                    # Wires click-to-measure into the freshly
                    # rendered HTML (py3Dmol only) and resets any stale picks
                    # from whatever was shown before.
                    from quantui.app_measurement import finalize_analysis_html

                    html = finalize_analysis_html(app, html, chosen)
                    html = finalize_viewer_html(app, html, chosen)
                app._set_html_output(extra_output, html)
            if is_analysis_output:
                app._update_analysis_backend_label(chosen)

    # Track the molecule currently shown in the Analysis-tab viewer so the
    # preference-change re-render path can find it.
    if is_analysis_output:
        app._analysis_displayed_molecule = molecule
        on_result_shown(app)


def on_traj_expand(app: Any, change: dict[str, Any]) -> None:
    """Lazily generate trajectory animation when accordion first opens."""
    if change["new"] != 0:
        return
    result = app._pending_traj_result

    # Safety net: if _pending_traj_result was already consumed by a prior
    # auto-select render but traj_output is now empty, recover by rendering
    # from the cached _last_traj_result.
    # NOTE: traj_output is now a widgets.VBox — check `children` (not
    # `outputs`) for the populated-state heuristic.
    recovery_used = False
    if result is None:
        last = getattr(app, "_last_traj_result", None)
        children = getattr(app.traj_output, "children", ())
        if last is not None and len(children) == 0:
            result = last
            recovery_used = True
            try:
                from quantui import calc_log as _clog_recovery

                _clog_recovery.log_event(
                    "traj_render_recovery",
                    "children=0, rendering from _last_traj_result",
                )
            except Exception:
                pass

    try:
        from quantui import calc_log as _clog_te

        _clog_te.log_event(
            "traj_expand",
            f"pending={app._pending_traj_result is not None} "
            f"recovery={recovery_used} "
            f"children_n={len(getattr(app.traj_output, 'children', ()))}",
        )
    except Exception:
        pass
    if result is None:
        return
    app._pending_traj_result = None
    app._traj_render_token = int(getattr(app, "_traj_render_token", 0)) + 1
    render_token = app._traj_render_token

    # Placeholder: replace traj_output's children with a Loading message.
    app.traj_output.children = (
        widgets.HTML(
            value=(
                '<p style="color:var(--q-text-secondary,#555);font-style:italic;padding:8px">'
                "Loading trajectory viewer…</p>"
            )
        ),
    )

    try:
        app._show_opt_trajectory(result, render_token=render_token)
    except Exception as exc:
        try:
            from quantui import calc_log as _clog_te2

            _clog_te2.log_event(
                "traj_expand_error",
                f"{type(exc).__name__}: {exc}"[:300],
            )
        except Exception:
            pass
        if render_token != int(getattr(app, "_traj_render_token", 0)):
            return
        app.traj_output.children = (
            widgets.HTML(
                value=(
                    f'<p style="color:var(--q-accent-error,#b91c1c);padding:8px">'
                    f"⚠ Trajectory rendering failed: {html.escape(str(exc))}</p>"
                )
            ),
        )


def _new_traj_viewer_output(layout_fn: Any) -> Any:
    """A trajectory viewer host (min_height: a fixed height clips the frame)."""
    viewer_output = widgets.Output(
        layout=layout_fn(
            min_height="420px", width="100%", max_width="500px", overflow="hidden"
        )
    )
    return viewer_output


def show_opt_trajectory(
    app: Any,
    opt_result: Any,
    *,
    layout_fn: Any,
    render_token: int | None = None,
) -> None:
    """Build the trajectory viewer + energy chart in the trajectory panel.

    All optimization steps are loaded once into ONE py3Dmol viewer
    (``addModelsAsFrames``) and navigated client-side with ``setFrame`` via an
    in-HTML stepper (prev/next, play/pause, scrub slider, start↔final flip,
    per-step energy label). Because the viewer instance never changes, the
    camera (rotation/zoom) stays put across steps and there is no per-frame HTML
    rebuild — the previous carousel rebuilt a fresh viewer each frame, which
    reset the camera and flickered. py3Dmol-only per the viz routing policy; the
    energy-convergence chart and Export button are unchanged.
    """

    def _is_stale() -> bool:
        return render_token is not None and render_token != int(
            getattr(app, "_traj_render_token", 0)
        )

    # Support both OptimizationResult (.trajectory) and PESScanResult
    # (.coordinates_list).
    traj = getattr(opt_result, "trajectory", None) or getattr(
        opt_result, "coordinates_list", []
    )
    energies = opt_result.energies_hartree
    n = len(traj)
    if n < 2:
        app.traj_output.children = (
            widgets.HTML(
                value=(
                    '<p style="color:var(--q-text-secondary,#666);padding:8px">'
                    "No trajectory data available (single-frame result).</p>"
                )
            ),
        )
        return

    hartree_to_kcal = 627.5094740631
    e0 = energies[0] if energies else 0.0
    rel_e = [(e - e0) * hartree_to_kcal for e in energies] if energies else []

    # --- Energy convergence chart ---
    has_plotly = False
    try:
        import plotly.graph_objects as go

        energy_fig = go.Figure(
            go.Scatter(
                x=list(range(n)),
                y=rel_e,
                mode="lines+markers",
                name="ΔE",
                line=dict(color=_theme.PLOT_DATA_COLORS["blue"], width=2),
                marker=dict(size=6),
            )
        )
        energy_fig.update_layout(
            title="Energy Convergence",
            xaxis_title="Step",
            yaxis_title="ΔE (kcal/mol)",
            height=220,
            margin=dict(l=60, r=20, t=40, b=40),
        )
        app._apply_plotly_theme(energy_fig)
        has_plotly = True
    except ImportError:
        pass

    # --- Pre-build XYZ blocks (reused by the viewer and the export) ---
    # (charge was only needed by the retired plotlymol export path)
    xyzblocks = [
        f"{len(m.atoms)}\n{m.get_formula()}\n{m.to_xyz_string()}" for m in traj
    ]
    formula = traj[0].get_formula()
    try:
        bgcolor = app._plotly_theme_colors()["scene_bgcolor"]
    except Exception:
        bgcolor = "white"

    if _is_stale():
        return

    # --- Single-viewer trajectory stepper (all frames preloaded) ---
    # min_height, not height: build_trajectory_viewer_html returns a framed
    # fragment, and a fixed height would clip its bottom border off.
    # One app-lifetime Output (app_builders), so the workspace can move it
    # into the viewer pane (app_pane_views); a bare stub gets a fresh one.
    from quantui import app_pane_views as _pv

    viewer_output = getattr(app, "_traj_viewer_output", None)
    if not isinstance(viewer_output, widgets.Output):
        viewer_output = _new_traj_viewer_output(layout_fn)
    controls_output = getattr(app, "_traj_controls_output", None)
    # A PES-plot click that came before the viewer existed: open on its point.
    start_index = getattr(app, "_traj_start_index", None)
    app._traj_start_index = None
    # Hidden inbox for the viewer's Save-PNG button — same
    # write-into-DOM-node-then-sync-to-kernel bridge as the isosurface/reorg
    # viewers. Rebuilt every render like the export button/status below it,
    # since this panel's widgets are not part of the one-time app_builders
    # construction.
    png_inbox = widgets.Textarea(
        value="", layout=layout_fn(width="1px", height="1px", visibility="hidden")
    )
    png_inbox.add_class(_TRAJ_PNG_INBOX_CLASS)
    png_status = widgets.HTML(value="", layout=layout_fn(margin="0 0 0 8px"))

    def _on_traj_png_captured(change: dict) -> None:
        from quantui import app_exports as _exp

        _exp.on_traj_png_captured(app, change, formula=formula, status=png_status)

    png_inbox.observe(app._safe_cb(_on_traj_png_captured), names="value")

    try:
        with _viz_render_event(app, task="trajectory", backend="py3dmol", n_frames=n):
            parts = build_trajectory_viewer_parts(
                xyzblocks,
                formula=formula,
                energies=list(energies) if energies else None,
                rel_e=rel_e or None,
                bgcolor=bgcolor,
                capture_class=_TRAJ_PNG_INBOX_CLASS,
                start_index=start_index if isinstance(start_index, int) else None,
            )
        if viewer_output is getattr(app, "_traj_viewer_output", None):
            _pv.set_viewer_html(app, "Trajectory", parts)
        else:
            app._set_html_output(viewer_output, parts.combined)
    except Exception as exc:  # noqa: BLE001 — surface inline, never crash the tab
        err = (
            '<p style="color:var(--q-accent-error,#b91c1c);padding:8px">'
            f"Trajectory viewer failed: {_escape(str(exc))}</p>"
        )
        if viewer_output is getattr(app, "_traj_viewer_output", None):
            _pv.set_viewer_html(app, "Trajectory", err)
        else:
            viewer_output.outputs = (
                {
                    "output_type": "display_data",
                    "data": {"text/html": err},
                    "metadata": {},
                },
            )

    # --- Export button (standalone HTML animation; plotlymol3d) ---
    export_btn = widgets.Button(
        description="Export Animation",
        icon="download",
        layout=layout_fn(width="160px"),
        tooltip="Generate a standalone HTML animation file (may take a minute)",
    )
    export_status = widgets.HTML()

    def _on_export(_btn) -> None:
        _btn.disabled = True
        export_status.value = (
            f'<span style="color:var(--q-text-secondary,#555);font-style:italic">'
            f"Generating {n}-frame animation, please wait…</span>"
        )

        def _do_export() -> None:
            try:
                # py3Dmol, matching what is on screen (2026-08-04, same change
                # as VIB_EXPORT). This reuses build_trajectory_viewer_html —
                # the exact builder that produced the viewer above — so the
                # exported file has the same stepper, the same per-step energy
                # labels and the same geometry, rather than a second renderer's
                # interpretation of them. standalone_html embeds the vendored
                # 3Dmol.js so the file opens offline, with no CDN.
                from quantui.viz_assets import standalone_html

                fragment = build_trajectory_viewer_html(
                    xyzblocks,
                    formula=opt_result.formula,
                    energies=list(energies) if energies else None,
                    rel_e=rel_e or None,
                    bgcolor="white",  # exported file has no app theme around it
                )
                result_dir = getattr(app, "_last_result_dir", None)
                out_path = (
                    result_dir / "trajectory_animation.html"
                    if result_dir is not None
                    else Path.home() / f"{opt_result.formula}_trajectory.html"
                )
                out_path.write_text(
                    standalone_html(fragment, title=f"Geo Opt: {opt_result.formula}"),
                    encoding="utf-8",
                )
                app._queue_main_thread_callback(
                    setattr,
                    export_status,
                    "value",
                    (
                        f'<span style="color:var(--q-accent-success,#16a34a);font-size:12px">'
                        f"✓ Saved: {_escape(str(out_path))}</span> "
                        + _download_link_html(out_path)
                    ),
                )
            except Exception as exc:
                app._queue_main_thread_callback(
                    setattr,
                    export_status,
                    "value",
                    '<span style="color:var(--q-accent-error,#b91c1c)">Export failed: '
                    f"{_escape(str(exc))}</span>",
                )
            finally:
                app._queue_main_thread_callback(setattr, _btn, "disabled", False)

        _start_daemon(_do_export)

    export_btn.on_click(_on_export)

    # --- Assemble: energy chart (HTML in an Output so RequireJS runs) +
    # viewer + export row, set atomically as traj_output's children. ---
    if _is_stale():
        return
    new_children: list[Any] = []
    if has_plotly and rel_e:

        energy_html = _plotly_figure_html(
            energy_fig,
            full_html=False,
            config={"responsive": True},
        )
        energy_holder = widgets.Output()
        energy_holder.outputs = (
            {
                "output_type": "display_data",
                "data": {"text/html": energy_html},
                "metadata": {},
            },
        )
        new_children.append(energy_holder)
    if viewer_output is getattr(app, "_traj_viewer_output", None):
        # The viewer, or its note while the viewer lives in the pane; the
        # stepper controls stay here either way (empty in one-fragment mode).
        new_children.append(_pv.panel_slot(app, "Trajectory"))
        if isinstance(controls_output, widgets.Output):
            new_children.append(controls_output)
    else:
        new_children.append(viewer_output)
    new_children.append(
        widgets.HBox(
            [export_btn, export_status, png_status],
            layout=layout_fn(align_items="center", margin="4px 0"),
        )
    )
    new_children.append(png_inbox)
    app.traj_output.children = tuple(new_children)
    _pv.panel_rendered(app, "Trajectory")

    try:
        from quantui import calc_log as _clog_sp

        _clog_sp.log_event("traj_show_panel", f"n={n} single_viewer=1")
    except Exception:
        pass


def build_vib_data_from_freq_result(app: Any, freq_result: Any, molecule: Any) -> Any:
    """Construct plotlymol3d VibrationalData from a frequency result."""
    try:
        import numpy as np
        from plotlymol3d import VibrationalData, VibrationalMode
    except ImportError:
        return None

    try:
        return app._build_vib_data_inner(
            freq_result, molecule, np, VibrationalData, VibrationalMode
        )
    except Exception as exc:
        try:
            from quantui import calc_log as _clog

            _clog.log_event("vib_data_error", f"{type(exc).__name__}: {exc}"[:300])
        except Exception:
            pass
        return None


def build_vib_data_inner(
    app: Any,
    freq_result: Any,
    molecule: Any,
    np: Any,
    VibrationalData: Any,
    VibrationalMode: Any,
) -> Any:
    """Internal constructor for VibrationalData with dependency injection."""
    displacements = getattr(freq_result, "displacements", None)
    if displacements is None:
        return None

    freqs = freq_result.frequencies_cm1
    intensities = freq_result.ir_intensities
    n_modes = len(freqs)

    coords = np.array(molecule.coordinates, dtype=float)

    # Map element symbols to atomic numbers using a common-elements table.
    z_map = {
        "H": 1,
        "He": 2,
        "Li": 3,
        "Be": 4,
        "B": 5,
        "C": 6,
        "N": 7,
        "O": 8,
        "F": 9,
        "Ne": 10,
        "Na": 11,
        "Mg": 12,
        "Al": 13,
        "Si": 14,
        "P": 15,
        "S": 16,
        "Cl": 17,
        "Ar": 18,
        "K": 19,
        "Ca": 20,
        "Br": 35,
        "I": 53,
    }
    atomic_numbers: List[int] = [z_map.get(sym, 0) for sym in molecule.atoms]

    modes = []
    for i in range(n_modes):
        freq = freqs[i]
        ir_inten = intensities[i] if i < len(intensities) else None
        displ = np.array(displacements[i], dtype=float)
        modes.append(
            VibrationalMode(
                mode_number=i + 1,
                frequency=float(freq),
                ir_intensity=ir_inten,
                displacement_vectors=displ,
                is_imaginary=freq < 0,
            )
        )

    return VibrationalData(
        coordinates=coords,
        atomic_numbers=atomic_numbers,
        modes=modes,
        source_file="quantui_freq_calc",
        program="pyscf",
    )


def _xyz_block_coords(block: str) -> list:
    """Coordinates from one XYZ block (count line, comment, atom lines)."""
    coords = []
    for line in block.strip("\n").splitlines()[2:]:
        parts = line.split()
        if len(parts) >= 4:
            try:
                coords.append([float(v) for v in parts[1:4]])
            except ValueError:
                continue
    return coords


def freq_mode_irreps(freq_result: Any, molecule: Any = None) -> Any:
    """Symmetry labels of a Frequency result's modes, or ``None``.

    Needs the normal-mode displacements and the geometry they belong to:
    ``pyscf_mol_atom`` on a live result, else *molecule* (History).
    """
    freqs = getattr(freq_result, "frequencies_cm1", None)
    from quantui.symmetry import mode_irreps_from_saved

    saved = mode_irreps_from_saved(getattr(freq_result, "mode_irreps", None))
    if saved is not None and freqs is not None and len(saved.labels) == len(freqs):
        return saved
    disps = getattr(freq_result, "displacements", None)
    if freqs is None or disps is None or len(freqs) == 0 or len(disps) == 0:
        return None
    mol_atom = getattr(freq_result, "pyscf_mol_atom", None)
    if not mol_atom and molecule is not None:
        mol_atom = list(zip(molecule.atoms, molecule.coordinates))
    if not mol_atom:
        return None
    try:
        from quantui.symmetry import label_mode_irreps

        return label_mode_irreps(mol_atom, list(freqs), disps)
    except Exception:  # noqa: BLE001 — labels are informational
        return None


def show_vib_animation(app: Any, freq_result: Any, molecule: Any) -> bool:
    """Populate vibrational animation accordion after a Frequency result.

    Dropdown options are built from raw ``freq_result.frequencies_cm1`` so the
    panel populates regardless of plotlymol3d availability. The plotlymol3d
    `VibrationalData` wrapper is built optionally — required only when the
    plotlymol render path is selected; the py3Dmol render path reads
    displacements directly from ``freq_result``.
    """
    freqs = freq_result.frequencies_cm1
    if not freqs:
        return False
    # Stepping along a mode is how you leave a saddle point; with no
    # imaginary mode there is nothing to step off.
    btn = getattr(app, "_vib_apply_mode_btn", None)
    if btn is not None:
        btn.layout.display = "" if any(float(f) < 0 for f in freqs) else "none"

    # Optional plotlymol3d data — may be None if plotlymol3d isn't installed.
    # The py3Dmol render path doesn't need this; only the plotlymol path does.
    vib_data = app._build_vib_data_from_freq_result(freq_result, molecule)

    # Build dropdown options from raw freq_result; skip near-zero translation
    # / rotation modes. Mode numbers are 1-indexed positions in
    # frequencies_cm1.
    irreps = freq_mode_irreps(freq_result, molecule)
    options = []
    for i, freq_val in enumerate(freqs, start=1):
        if abs(freq_val) < 10:
            continue
        label = (
            f"Mode {i}: {freq_val:.1f} cm⁻¹"
            if freq_val >= 0
            else f"Mode {i}: {freq_val:.1f} cm⁻¹ (imaginary, TS?)"
        )
        sym = irreps.labels[i - 1] if irreps is not None else None
        # a₁, not a1: the mode table beside it subscripts the irreps (UX-30).
        options.append((f"{label} · {pretty_irrep(sym)}" if sym else label, i))

    if not options:
        return False

    app._last_vib_data = vib_data  # may be None — plotlymol3d optional
    app._last_vib_molecule = molecule
    app._last_vib_freq_result = freq_result
    _table = getattr(app, "_vib_mode_table", None)
    if _table is not None:
        _table.value = vib_mode_table_html(freq_result, irreps)

    first_label, first_mode = options[0]

    # Decide the render path BEFORE assigning vib_mode_dd.value (which fires
    # on_vib_mode_changed): set the single-viewer flag first so that observer
    # takes the client-side-switch branch instead of spawning a redundant
    # legacy per-mode render. The preferred path is ONE persistent py3Dmol
    # viewer holding every mode, with client-side mode switching, so the camera
    # (rotation/zoom) is preserved across modes (matches pre-opt/trajectory).
    # Falls back to the legacy renderer when py3Dmol isn't selected or
    # displacements are unavailable (e.g. some history replays).
    use_single = _vib_single_viewer_supported(app, freq_result)
    app._vib_single_viewer_active = use_single

    app.vib_mode_dd.options = options
    app.vib_mode_dd.value = first_mode  # fires on_vib_mode_changed

    if use_single:
        if _render_vib_single_viewer(
            app, freq_result, molecule, first_mode, [m for _, m in options]
        ):
            return True
        app._vib_single_viewer_active = False  # build failed → legacy fallback

    # Cache-hit fast path: on history replay the cached HTML for the first
    # mode is on disk, so swap it in synchronously without a placeholder.
    # ``reset_camera=True`` clears any stale camera matrix from a previous
    # freq result so the first mode opens at default zoom-to-fit.
    if _try_vib_cache_hit_sync(app, first_mode, reset_camera=True):
        return True

    # Bump render token so any stale worker thread bails out before stomping
    # this fresh render's output.
    app._vib_render_token = int(getattr(app, "_vib_render_token", 0)) + 1
    token = app._vib_render_token
    _swap_vib_output(
        app,
        _VIB_CAMERA_RESET_JS
        + f'<p style="color:var(--q-text-secondary,#555);font-style:italic;padding:8px">'
        f'<i class="fa fa-spinner fa-spin" aria-hidden="true"></i> '
        f"Rendering vibrational animation ({first_label})…</p>",
    )
    _start_daemon(
        app._render_vib_mode, vib_data, molecule, first_mode, render_token=token
    )

    return True


def show_ir_spectrum(app: Any, freq_result: Any) -> bool:
    """Populate IR Spectrum accordion after a Frequency result."""
    freqs = list(freq_result.frequencies_cm1 or [])
    ints = list(getattr(freq_result, "ir_intensities", None) or [])
    if not freqs:
        return False

    app._ir_intensities_real = bool(ints)
    if not ints:
        ints = [1.0] * len(freqs)
    app._ir_accordion.set_title(
        0,
        (
            "IR Spectrum"
            if app._ir_intensities_real
            else "IR Spectrum (positions only — intensities unavailable)"
        ),
    )

    app._last_ir_freqs = freqs
    app._last_ir_ints = ints
    # For the CCCBDB scale-factor suggestion (wire_ir_controls).
    app._last_ir_method_basis = (
        getattr(freq_result, "method", None),
        getattr(freq_result, "basis", None),
    )
    irreps = freq_mode_irreps(freq_result)
    app._last_ir_labels = irreps.labels if irreps is not None else None

    app._update_ir_figure("Stick", 20.0)

    # _show_ir_spectrum may run from _do_run background thread.
    app._queue_main_thread_callback(app._wire_ir_controls)

    return True


def wire_ir_controls(app: Any) -> None:
    """Rebind IR controls and reset defaults on the main thread."""
    # Observers are wired once in QuantUIApp._wire_callbacks. Avoid unobserve_all()
    # here because it can remove unrelated trait observers in some frontends.
    app._ir_mode_toggle.value = "Stick"
    app._ir_fwhm_slider.value = 20.0
    app._ir_fwhm_slider.layout.display = "none"
    shape_dd = getattr(app, "_ir_shape_dd", None)
    if shape_dd is not None:
        shape_dd.layout.display = "none"
    # A scale factor belongs to one method/basis: a new result starts unscaled.
    scale_fi = getattr(app, "_ir_scale_fi", None)
    if scale_fi is not None:
        scale_fi.value = 1.0
    hint = getattr(app, "_ir_scale_hint", None)
    if hint is not None:
        from quantui.ir_scale_factors import scale_hint_html

        method, basis = getattr(app, "_last_ir_method_basis", (None, None))
        hint.value = scale_hint_html(method, basis, color=_theme.css.TEXT_SECONDARY)


def ir_display_options(app: Any) -> tuple[float, str, str]:
    """(scale factor, line shape, y-axis mode) from the IR panel controls."""
    try:
        scale = float(getattr(getattr(app, "_ir_scale_fi", None), "value", 1.0))
    except (TypeError, ValueError):
        scale = 1.0
    if not scale > 0:
        scale = 1.0
    shape = str(getattr(getattr(app, "_ir_shape_dd", None), "value", "lorentzian"))
    yaxis = str(getattr(getattr(app, "_ir_yaxis_dd", None), "value", "intensity"))
    return scale, shape, yaxis


def ir_copy_title(app: Any) -> str:
    """CSV header for IR "Copy data": names the scale factor when one is used."""
    scale, _shape, yaxis = ir_display_options(app)
    title = "IR Spectrum"
    if abs(scale - 1.0) > 1e-12:
        title += f" (frequencies scaled x {scale:.4g})"
    if yaxis == "transmittance":
        title += " (y = transmittance %)"
    return title


def on_ir_option_changed(app: Any, _change: Any = None) -> None:
    """Re-render IR after a scale factor / line shape / y-axis change."""
    if getattr(app, "_last_ir_freqs", None):
        app._update_ir_figure(app._ir_mode_toggle.value, app._ir_fwhm_slider.value)


def on_ir_mode_changed(app: Any, change: dict[str, Any]) -> None:
    """Handle Stick/Broadened mode changes for IR panel."""
    mode = change["new"]
    try:
        import quantui.calc_log as _calc_log

        _calc_log.log_event(
            "ir_mode_change",
            mode,
            mode=mode,
            session_id=app._session_id,
        )
    except Exception:
        pass
    app._ir_fwhm_slider.layout.display = "" if mode == "Broadened" else "none"
    shape_dd = getattr(app, "_ir_shape_dd", None)
    if shape_dd is not None:
        shape_dd.layout.display = "" if mode == "Broadened" else "none"
    app._update_ir_figure(mode, app._ir_fwhm_slider.value)


def on_ir_fwhm_changed(app: Any, change: dict[str, Any]) -> None:
    """Re-render broadened IR trace when line width slider changes."""
    if app._ir_mode_toggle.value == "Broadened":
        app._update_ir_figure("Broadened", change["new"])


def update_ir_figure(app: Any, mode: str, fwhm: float) -> None:
    """Re-render IR spectrum chart for mode and FWHM settings."""
    try:

        from quantui.ir_plot import plot_ir_spectrum

        y_title = (
            "IR Intensity (km/mol)"
            if getattr(app, "_ir_intensities_real", True)
            else "Relative intensity (a.u.)"
        )
        scale, shape, yaxis = ir_display_options(app)
        fig = plot_ir_spectrum(
            app._last_ir_freqs,
            app._last_ir_ints,
            mode=mode.lower(),
            fwhm=fwhm,
            yaxis_title=y_title,
            scale_factor=scale,
            lineshape=shape,
            yaxis_mode=yaxis,
            descending=getattr(getattr(app, "_ir_axis_dd", None), "value", "descending")
            == "descending",
            labels=getattr(app, "_last_ir_labels", None),
            # Theme accent, not a fixed blue (2.8:1 on Dark, UX-20).
            color=_theme.get_palette(
                str(getattr(getattr(app, "theme_btn", None), "value", "") or "Dark")
            ).accent_info,
        )
        app._apply_plotly_theme(fig)
        app._last_ir_fig = fig
        app._set_html_output(
            app._ir_fig,
            _plotly_figure_html(
                fig,
                full_html=False,
                config={"responsive": True},
            ),
        )
    except Exception as exc:
        app._last_ir_fig = None
        try:
            from quantui import calc_log as _clog

            _clog.log_event("ir_fig_error", f"{type(exc).__name__}: {exc}"[:300])
        except Exception:
            pass
        _show_plot_error(app, getattr(app, "_ir_fig", None), "IR spectrum", exc)


def show_raman_spectrum(app: Any, freq_result: Any) -> bool:
    """Populate Raman Spectrum accordion after a Frequency result."""
    freqs = list(freq_result.frequencies_cm1 or [])
    acts = list(getattr(freq_result, "raman_activities", None) or [])
    if not freqs:
        return False

    app._raman_activities_real = bool(acts)
    app._last_raman_freqs = freqs
    app._last_raman_acts = acts
    irreps = freq_mode_irreps(freq_result) if acts else None
    app._last_raman_labels = irreps.labels if irreps is not None else None
    if not acts:
        # This used to plot every mode at the same height,
        # which reads as a real spectrum in class. Say why there is none.
        app._raman_accordion.set_title(0, "Raman Spectrum (not computed)")
        app._raman_mode_toggle.layout.display = "none"
        app._raman_fwhm_slider.layout.display = "none"
        app._last_raman_fig = None
        app._set_html_output(
            app._raman_fig,
            raman_unavailable_html(getattr(freq_result, "solvent", None)),
        )
        return True

    app._raman_accordion.set_title(0, "Raman Spectrum")
    app._raman_mode_toggle.layout.display = ""
    app._update_raman_figure("Stick", 20.0)
    app._queue_main_thread_callback(app._wire_raman_controls)

    return True


def raman_unavailable_html(solvent: Any = None) -> str:
    """Why a Frequency result has no Raman activities."""
    if solvent:
        why = (
            f"This frequency calculation used implicit solvent ({html.escape(str(solvent))}), "
            "and Raman activities are only computed in the gas phase."
        )
    else:
        why = (
            "Raman activities need the <code>pyscf-properties</code> package, "
            "which was not available where this calculation ran (or the "
            "polarizability step failed; see the log)."
        )
    return (
        f'<div style="padding:10px;color:{_theme.css.TEXT_SECONDARY};font-size:13px">'
        f"<b>No Raman spectrum for this result.</b> {why} The vibrational "
        "frequencies are in the IR panel and the mode table; peak heights "
        "there are IR intensities, not Raman activities.</div>"
    )


def wire_raman_controls(app: Any) -> None:
    """Rebind Raman controls and reset defaults on the main thread."""
    app._raman_mode_toggle.value = "Stick"
    app._raman_fwhm_slider.value = 20.0
    app._raman_fwhm_slider.layout.display = "none"


def on_raman_mode_changed(app: Any, change: dict[str, Any]) -> None:
    """Handle Stick/Broadened mode changes for Raman panel."""
    mode = change["new"]
    try:
        import quantui.calc_log as _calc_log

        _calc_log.log_event(
            "raman_mode_change",
            mode,
            mode=mode,
            session_id=app._session_id,
        )
    except Exception:
        pass
    app._raman_fwhm_slider.layout.display = "" if mode == "Broadened" else "none"
    app._update_raman_figure(mode, app._raman_fwhm_slider.value)


def on_raman_fwhm_changed(app: Any, change: dict[str, Any]) -> None:
    """Re-render broadened Raman trace when line width slider changes."""
    if app._raman_mode_toggle.value == "Broadened":
        app._update_raman_figure("Broadened", change["new"])


def update_raman_figure(app: Any, mode: str, fwhm: float) -> None:
    """Re-render Raman spectrum chart for mode and FWHM settings."""
    if not getattr(app, "_last_raman_acts", None):
        return  # no activities: the panel holds raman_unavailable_html
    try:

        from quantui.raman_plot import plot_raman_spectrum

        y_title = (
            "Raman Activity (Å⁴/amu)"
            if getattr(app, "_raman_activities_real", True)
            else "Relative activity (a.u.)"
        )
        fig = plot_raman_spectrum(
            app._last_raman_freqs,
            app._last_raman_acts,
            mode=mode.lower(),
            fwhm=fwhm,
            yaxis_title=y_title,
            labels=getattr(app, "_last_raman_labels", None),
            # Same direction as the IR panel, so the spectra line up.
            descending=getattr(getattr(app, "_ir_axis_dd", None), "value", "descending")
            == "descending",
        )
        app._apply_plotly_theme(fig)
        app._last_raman_fig = fig
        app._set_html_output(
            app._raman_fig,
            _plotly_figure_html(
                fig,
                full_html=False,
                config={"responsive": True},
            ),
        )
    except Exception as exc:
        app._last_raman_fig = None
        try:
            from quantui import calc_log as _clog

            _clog.log_event("raman_fig_error", f"{type(exc).__name__}: {exc}"[:300])
        except Exception:
            pass
        _show_plot_error(app, getattr(app, "_raman_fig", None), "Raman spectrum", exc)


def _render_uv_energy_axis(
    app: Any, fig: Any, mode_norm: str, osc: List[float], x_min: float, x_max: float
) -> None:
    """UV-Vis traces against excitation energy (eV) instead of λ."""
    import numpy as _np
    import plotly.graph_objects as _go

    wl = list(getattr(app, "_last_uv_wavelengths_nm", []) or [])
    energies = list(getattr(app, "_last_uv_energies_ev", []) or []) or [
        _EV_NM / w for w in wl
    ]
    e_lo, e_hi = uv_energy_window(x_min, x_max)
    if mode_norm == "broadened":
        fwhm_ev = float(getattr(getattr(app, "_uv_fwhm_ev_slider", None), "value", 0.3))
        e_grid = _np.linspace(e_lo, e_hi, 800)
        y = uv_broadened_ev(energies, osc, e_grid, max(fwhm_ev, 0.01))
        fig.add_trace(
            _go.Scatter(
                x=e_grid.tolist(),
                y=list(map(float, y)),
                mode="lines",
                line=dict(color=_theme.PLOT_DATA_COLORS["blue"], width=2),
                name="Broadened (eV)",
            )
        )
        return
    stick_x: list[float | None] = []
    stick_y: list[float | None] = []
    for e0, amp in zip(energies, osc):
        stick_x.extend([e0, e0, None])
        stick_y.extend([0.0, amp, None])
    fig.add_trace(
        _go.Scatter(
            x=stick_x,
            y=stick_y,
            mode="lines",
            line=dict(color=_theme.PLOT_DATA_COLORS["blue"], width=2),
            name="Stick",
        )
    )
    fig.add_trace(
        _go.Scatter(
            x=energies,
            y=osc,
            mode="markers",
            marker=dict(color=_theme.PLOT_DATA_COLORS["blue"], size=6),
            showlegend=False,
            hovertemplate=(
                "Energy: %{x:.3f} eV<br>Oscillator strength: %{y:.3f}<extra></extra>"
            ),
        )
    )


def show_uv_vis_spectrum(
    app: Any,
    energies_ev: List[float],
    oscillator_strengths: List[float],
    wavelengths_nm: List[float],
) -> bool:
    """Populate UV-Vis spectrum data and render the default stick plot."""
    wl = list(wavelengths_nm or [])
    if not wl:
        wl = [1240.0 / e for e in energies_ev if e and e > 0]

    energies = list(energies_ev or [])
    peaks: list[tuple[float, float, Optional[float]]] = []
    for i, (x0, amp) in enumerate(zip(wl, oscillator_strengths)):
        try:
            x_val = float(x0)
            a_val = float(amp)
        except Exception:
            continue
        if x_val <= 0:
            continue
        e_val = float(energies[i]) if i < len(energies) else 1239.84198 / x_val
        peaks.append((x_val, max(a_val, 0.0), e_val))

    if not peaks:
        return False

    peaks.sort(key=lambda p: p[0])
    app._last_uv_wavelengths_nm = [p[0] for p in peaks]
    app._last_uv_oscillator_strengths = [p[1] for p in peaks]
    app._last_uv_energies_ev = [p[2] for p in peaks]

    app._update_uv_vis_figure("Stick", 20.0)

    # _show_uv_vis_spectrum may run from _do_run background thread.
    app._queue_main_thread_callback(app._wire_uv_controls)
    return True


def wire_uv_controls(app: Any) -> None:
    """Rebind UV-Vis controls and reset defaults on the main thread."""
    # Observers are wired once in QuantUIApp._wire_callbacks. Avoid unobserve_all()
    # here because it can remove unrelated trait observers in some frontends.
    app._uv_mode_toggle.value = "Stick"
    app._uv_fwhm_slider.value = 20.0
    app._uv_fwhm_slider.layout.display = "none"
    ev_slider = getattr(app, "_uv_fwhm_ev_slider", None)
    if ev_slider is not None:
        ev_slider.layout.display = "none"
    wl = list(getattr(app, "_last_uv_wavelengths_nm", []) or [])
    if wl:
        gamma = max(float(app._uv_fwhm_slider.value), 1.0) / 2.0
        lo, hi = uv_default_range(wl, gamma)
        app._uv_xmin_input.value = round(lo, 1)
        app._uv_xmax_input.value = round(hi, 1)


# Below this the "transition" is a core or basis-artefact state (> 124 eV);
# it would stretch the default axis to ~0 nm and squash the real bands.
_UV_MIN_DEFAULT_NM = 10.0


def uv_default_range(wl: List[float], gamma: float) -> tuple[float, float]:
    """Default λ window: every transition above 10 nm, with room for wings.

    It used to start at 100 nm or more, which hid the vacuum-UV bands of
    small molecules entirely (water's are at 57–106 nm), leaving an empty
    plot.
    """
    shown = [w for w in wl if w >= _UV_MIN_DEFAULT_NM] or list(wl)
    pad = max(20.0, 0.15 * (max(shown) - min(shown)), 3.0 * gamma)
    return max(0.0, min(shown) - pad), max(shown) + pad


_EV_NM = 1239.84198  # h·c in eV·nm


def uv_energy_window(x_min_nm: float, x_max_nm: float) -> tuple[float, float]:
    """The eV window matching a λ window (λ max ↔ lowest energy)."""
    lo_nm = max(float(x_min_nm), 1e-6)
    hi_nm = max(float(x_max_nm), lo_nm + 1e-6)
    return _EV_NM / hi_nm, _EV_NM / lo_nm


def uv_broadened_ev(
    energies_ev: List[float],
    strengths: List[float],
    e_grid: Any,
    fwhm_ev: float,
) -> Any:
    """Gaussian-broadened UV-Vis curve on an energy grid (eV).

    Height-normalized like the nm curve (each band peaks at its oscillator
    strength), but the width is constant in *energy*, where band widths are
    roughly constant — so a band at 5 eV and one at 2 eV get the same eV
    width, unlike a fixed width in nm.
    """
    from quantui.ir_plot import broadened_spectrum

    return broadened_spectrum(e_grid, energies_ev, strengths, fwhm_ev, "gaussian")


def uv_excitation_table_html(
    wavelengths_nm: List[float],
    strengths: List[float],
    energies_ev: List[float],
    x_range: Optional[tuple[float, float]] = None,
    state_prefix: str = "S",
) -> str:
    """Excited states by energy: state, E (eV), λ (nm), f.

    *state_prefix* is ``"S"`` only for a singlet manifold (closed-shell
    restricted reference); open-shell states are numbered without it (see
    ``app_formatters.tddft_state_prefix``).
    """
    rows = sorted(zip(energies_ev, wavelengths_nm, strengths))
    if not rows:
        return ""
    cell = "padding:2px 12px;text-align:right"
    body = "".join(
        f"<tr><td style='{cell}'>{state_prefix}{i}</td><td style='{cell}'>{e:.3f}</td>"
        f"<td style='{cell}'>{w:.1f}</td><td style='{cell}'>{f:.4f}</td></tr>"
        for i, (e, w, f) in enumerate(rows, start=1)
    )
    note = ""
    if x_range is not None:
        n_out = sum(1 for _, w, _ in rows if not x_range[0] <= w <= x_range[1])
        if n_out:
            note = (
                f"<div style='color:{_theme.css.TEXT_MUTED};margin-top:4px'>"
                f"{n_out} state{'s' if n_out != 1 else ''} outside the plotted "
                "λ range.</div>"
            )
    return (
        '<div style="margin:6px 0 0 4px;font-size:12px;max-height:220px;'
        'overflow-y:auto"><table style="border-collapse:collapse"><tr>'
        f"<th style='{cell}'>State</th><th style='{cell}'>E (eV)</th>"
        f"<th style='{cell}'>λ (nm)</th><th style='{cell}'>f</th></tr>"
        f"{body}</table>{note}</div>"
    )


def on_uv_range_changed(app: Any, _change: dict[str, Any] | None = None) -> None:
    """Re-render UV-Vis when λ min/max inputs change."""
    if getattr(app, "_last_uv_wavelengths_nm", None):
        app._update_uv_vis_figure(
            app._uv_mode_toggle.value,
            app._uv_fwhm_slider.value,
        )


def on_uv_mode_changed(app: Any, change: dict[str, Any]) -> None:
    """Handle Stick/Broadened mode changes for UV-Vis panel."""
    mode = change["new"]
    sync_uv_width_sliders(app, mode)
    app._update_uv_vis_figure(mode, app._uv_fwhm_slider.value)


def _uv_energy_axis(app: Any) -> bool:
    return getattr(getattr(app, "_uv_xunit_dd", None), "value", "nm") == "ev"


def sync_uv_width_sliders(app: Any, mode: Any = None) -> None:
    """Show the width slider for the current axis, only in Broadened mode."""
    mode = mode if mode is not None else app._uv_mode_toggle.value
    broadened = mode == "Broadened"
    ev = _uv_energy_axis(app)
    app._uv_fwhm_slider.layout.display = "" if broadened and not ev else "none"
    ev_slider = getattr(app, "_uv_fwhm_ev_slider", None)
    if ev_slider is not None:
        ev_slider.layout.display = "" if broadened and ev else "none"


def on_uv_axis_option_changed(app: Any, _change: Any = None) -> None:
    """Re-render UV-Vis after an x-axis unit or eV line-width change."""
    sync_uv_width_sliders(app)
    if getattr(app, "_last_uv_wavelengths_nm", None):
        app._update_uv_vis_figure(app._uv_mode_toggle.value, app._uv_fwhm_slider.value)


def on_uv_fwhm_changed(app: Any, change: dict[str, Any]) -> None:
    """Re-render broadened UV-Vis trace when line width slider changes."""
    if app._uv_mode_toggle.value == "Broadened":
        app._update_uv_vis_figure("Broadened", change["new"])


def update_uv_vis_figure(app: Any, mode: str, fwhm: float) -> None:
    """Re-render UV-Vis spectrum chart for mode and FWHM settings."""
    wl = list(getattr(app, "_last_uv_wavelengths_nm", []) or [])
    osc = list(getattr(app, "_last_uv_oscillator_strengths", []) or [])
    if not wl or not osc:
        return

    try:
        import numpy as _np
        import plotly.graph_objects as _go

        mode_name = str(mode or "Stick")
        mode_norm = mode_name.strip().lower()
        fig = _go.Figure()

        # Use one stable x-range across modes so toggling Stick/Broadened
        # doesn't visibly shift the axis. The Broadened wings need ~3*gamma
        # of headroom to show the full Lorentzian tail; padding by the same
        # amount in Stick keeps the layout identical.
        gamma = max(float(fwhm), 1.0) / 2.0
        x_min_default, x_max_default = uv_default_range(wl, gamma)
        xmin_w = getattr(app, "_uv_xmin_input", None)
        xmax_w = getattr(app, "_uv_xmax_input", None)
        x_min = float(xmin_w.value if xmin_w is not None else x_min_default)
        x_max = float(xmax_w.value if xmax_w is not None else x_max_default)
        if x_min >= x_max:
            x_min, x_max = x_min_default, x_max_default

        energy_axis = _uv_energy_axis(app)
        if energy_axis:
            _render_uv_energy_axis(app, fig, mode_norm, osc, x_min, x_max)
        elif mode_norm == "broadened":
            n_points = max(600, int((x_max - x_min) * 2.0))
            x_grid = _np.linspace(x_min, x_max, n_points)
            y_grid = _np.zeros_like(x_grid)
            # Same height-normalized Lorentzian
            # convention as ir_plot.py/raman_plot.py (see ir_plot.py's
            # module docstring): peak height = supplied oscillator
            # strength, area scales with FWHM. Deliberate, not a bug.
            for x0, amp in zip(wl, osc):
                y_grid += amp * (gamma**2 / ((x_grid - x0) ** 2 + gamma**2))
            fig.add_trace(
                _go.Scatter(
                    x=x_grid.tolist(),
                    y=y_grid.tolist(),
                    mode="lines",
                    line=dict(color=_theme.PLOT_DATA_COLORS["blue"], width=2),
                    name="Broadened",
                )
            )
        else:
            stick_x: list[float | None] = []
            stick_y: list[float | None] = []
            for x0, amp in zip(wl, osc):
                stick_x.extend([x0, x0, None])
                stick_y.extend([0.0, amp, None])
            fig.add_trace(
                _go.Scatter(
                    x=stick_x,
                    y=stick_y,
                    mode="lines",
                    line=dict(color=_theme.PLOT_DATA_COLORS["blue"], width=2),
                    name="Stick",
                )
            )
            fig.add_trace(
                _go.Scatter(
                    x=wl,
                    y=osc,
                    mode="markers",
                    marker=dict(color=_theme.PLOT_DATA_COLORS["blue"], size=6),
                    showlegend=False,
                    hovertemplate=(
                        "Wavelength: %{x:.2f} nm"
                        "<br>Oscillator strength: %{y:.3f}<extra></extra>"
                    ),
                )
            )

        tc = app._plotly_theme_colors()
        fig.update_layout(
            xaxis_title="Energy (eV)" if energy_axis else "Wavelength (nm)",
            yaxis_title="Oscillator strength",
            height=320,
            margin=dict(l=60, r=20, t=30, b=50),
            showlegend=False,
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color=tc["font_color"]),
        )
        fig.update_xaxes(
            showgrid=True,
            gridcolor=tc["grid_color"],
            zeroline=False,
            range=(
                list(uv_energy_window(x_min, x_max)) if energy_axis else [x_min, x_max]
            ),
        )
        fig.update_yaxes(
            showgrid=True,
            gridcolor=tc["grid_color"],
            rangemode="tozero",
        )

        app._apply_plotly_theme(fig)
        app._last_uv_fig = fig
        table = uv_excitation_table_html(
            wl,
            osc,
            list(getattr(app, "_last_uv_energies_ev", []) or [])
            or [1239.84198 / w for w in wl],
            (x_min, x_max),
            state_prefix=getattr(app, "_tddft_state_prefix", "S"),
        )
        app._set_html_output(
            app._tddft_fig,
            _plotly_figure_html(
                fig,
                full_html=False,
                config={"responsive": True},
            )
            + table,
        )
    except Exception as exc:
        app._last_uv_fig = None
        try:
            from quantui import calc_log as _clog

            _clog.log_event("uv_fig_error", f"{type(exc).__name__}: {exc}"[:300])
        except Exception:
            pass
        _show_plot_error(app, getattr(app, "_tddft_fig", None), "UV-Vis spectrum", exc)


# ── ECD (electronic circular dichroism) ─────────────────────────────────────


def show_ecd_spectrum(
    app: Any,
    energies_ev: List[float],
    rot_velocity: List[float],
    rot_length: Optional[List[float]] = None,
) -> bool:
    """Store ECD data (R_n in 10⁻⁴⁰ cgs) and render the default Δε plot.

    Returns ``False`` (nothing rendered) when no rotatory strengths exist —
    e.g. an ECP basis, or a result saved before ECD support.
    """
    rows = []
    rl = list(rot_length or [])
    for i, (e, r) in enumerate(zip(energies_ev or [], rot_velocity or [])):
        try:
            e_val, r_val = float(e), float(r)
        except Exception:
            continue
        if e_val <= 0:
            continue
        r_len: Optional[float] = None
        if i < len(rl):
            try:
                r_len = float(rl[i])
            except Exception:
                r_len = None
        rows.append((e_val, r_val, r_len))
    if not rows:
        return False
    rows.sort(key=lambda p: p[0])
    app._last_ecd_energies_ev = [p[0] for p in rows]
    app._last_ecd_rot_velocity = [p[1] for p in rows]
    app._last_ecd_rot_length = [p[2] for p in rows]

    from quantui.ecd_plot import DEFAULT_SIGMA_EV

    app._update_ecd_figure("Broadened", DEFAULT_SIGMA_EV)
    app._queue_main_thread_callback(app._wire_ecd_controls)
    return True


def wire_ecd_controls(app: Any) -> None:
    """Reset ECD controls to their defaults on the main thread."""
    from quantui.ecd_plot import DEFAULT_SIGMA_EV

    app._ecd_mode_toggle.value = "Broadened"
    app._ecd_sigma_slider.value = DEFAULT_SIGMA_EV
    app._ecd_sigma_slider.layout.display = ""


def on_ecd_mode_changed(app: Any, change: dict[str, Any]) -> None:
    """Stick (R_n) / Broadened (Δε) toggle for the ECD panel."""
    mode = change["new"]
    app._ecd_sigma_slider.layout.display = "" if mode == "Broadened" else "none"
    app._update_ecd_figure(mode, app._ecd_sigma_slider.value)


def on_ecd_sigma_changed(app: Any, change: dict[str, Any]) -> None:
    """Re-render the Δε curve when the Gaussian width changes."""
    if app._ecd_mode_toggle.value == "Broadened":
        app._update_ecd_figure("Broadened", change["new"])


def ecd_state_table_html(
    energies_ev: List[float],
    rot_velocity: List[float],
    rot_length: List[Optional[float]],
    state_prefix: str = "S",
) -> str:
    """Excited states by energy: state, E (eV), λ (nm), R_vel, R_len.

    *state_prefix* as in :func:`uv_excitation_table_html`.
    """
    if not energies_ev:
        return ""
    cell = "padding:2px 12px;text-align:right"
    body = ""
    for i, (e, rv, rl) in enumerate(
        zip(energies_ev, rot_velocity, rot_length), start=1
    ):
        rl_txt = f"{rl:.3f}" if rl is not None else "—"
        body += (
            f"<tr><td style='{cell}'>{state_prefix}{i}</td><td style='{cell}'>{e:.3f}</td>"
            f"<td style='{cell}'>{1239.84193 / e:.1f}</td>"
            f"<td style='{cell}'>{rv:.3f}</td><td style='{cell}'>{rl_txt}</td></tr>"
        )
    return (
        '<div style="margin:6px 0 0 4px;font-size:12px;max-height:220px;'
        'overflow-y:auto"><table style="border-collapse:collapse"><tr>'
        f"<th style='{cell}'>State</th><th style='{cell}'>E (eV)</th>"
        f"<th style='{cell}'>λ (nm)</th>"
        f"<th style='{cell}' title='Velocity gauge (origin-independent; plotted)'>"
        "R<sub>vel</sub></th>"
        f"<th style='{cell}' title='Length gauge (for comparison)'>R<sub>len</sub></th>"
        "</tr>"
        f"{body}</table>"
        f"<div style='color:{_theme.css.TEXT_MUTED};margin-top:4px'>"
        "R in 10⁻⁴⁰ esu²·cm² (cgs). R<sub>vel</sub> and R<sub>len</sub> "
        "agree for a large enough basis.</div></div>"
    )


ACHIRAL_NOTE_HTML = (
    '<p style="font-size:12px;margin:0 0 6px">'
    "<b>This molecule is not chiral (its ECD is zero).</b> Every rotatory "
    "strength is numerically zero: a molecule superimposable on its mirror "
    "image absorbs left- and right-circularly polarized light equally.</p>"
)


def update_ecd_figure(app: Any, mode: str, sigma_ev: float) -> None:
    """Re-render the ECD chart for *mode* (Stick/Broadened) and width σ (eV)."""
    energies = list(getattr(app, "_last_ecd_energies_ev", []) or [])
    rot = list(getattr(app, "_last_ecd_rot_velocity", []) or [])
    if not energies or not rot:
        return
    try:

        from quantui.ecd_plot import is_effectively_achiral, plot_ecd_spectrum

        # Same default λ window as the UV-Vis panel (its 20 nm default line
        # width), so the two spectra line up side by side.
        x_range = uv_default_range([1239.84193 / e for e in energies], 10.0)
        fig = plot_ecd_spectrum(
            energies,
            rot,
            mode=str(mode or "Broadened").lower(),
            sigma_ev=max(float(sigma_ev), 0.01),
            x_range_nm=x_range,
        )
        tc = app._plotly_theme_colors()
        fig.update_layout(font=dict(color=tc["font_color"]))
        fig.update_xaxes(gridcolor=tc["grid_color"])
        fig.update_yaxes(gridcolor=tc["grid_color"])
        app._apply_plotly_theme(fig)
        app._last_ecd_fig = fig
        note = ACHIRAL_NOTE_HTML if is_effectively_achiral(rot) else ""
        app._set_html_output(
            app._ecd_fig,
            note
            + _plotly_figure_html(
                fig,
                full_html=False,
                config={"responsive": True},
            )
            + ecd_state_table_html(
                energies,
                rot,
                list(getattr(app, "_last_ecd_rot_length", []) or [None] * len(rot)),
                state_prefix=getattr(app, "_tddft_state_prefix", "S"),
            ),
        )
    except Exception as exc:
        app._last_ecd_fig = None
        try:
            from quantui import calc_log as _clog

            _clog.log_event("ecd_fig_error", f"{type(exc).__name__}: {exc}"[:300])
        except Exception:
            pass
        _show_plot_error(app, getattr(app, "_ecd_fig", None), "ECD spectrum", exc)


def show_nmr_spectrum(
    app: Any,
    *,
    atom_symbols: List[str],
    shielding_iso_ppm: List[float],
    h_shifts: List[tuple[int, float]],
    c_shifts: List[tuple[int, float]],
    reference: str = "TMS",
    j_couplings: Optional[dict] = None,
) -> bool:
    """Populate NMR accordion with a stick spectrum and shielding tables."""
    if not atom_symbols:
        return False

    from quantui.nmr_plot import h_couplings_from_block

    app._last_nmr_j = j_couplings or None
    _split = getattr(app, "_nmr_split_cb", None)
    if _split is not None:
        _has_hh = bool(h_couplings_from_block(j_couplings))
        _split.layout.display = "" if _has_hh else "none"
        if not _has_hh:
            _split.value = False
    _j_html = nmr_j_table_html(j_couplings)

    app._last_nmr_atom_symbols = list(atom_symbols)
    app._last_nmr_shielding = list(shielding_iso_ppm)
    app._last_nmr_h_shifts = list(h_shifts)
    app._last_nmr_c_shifts = list(c_shifts)
    app._last_nmr_reference = reference

    options: List[str] = []
    if h_shifts:
        options.append("¹H")
    if c_shifts:
        options.append("¹³C")
    if not options:
        # Shielding-only fallback: table without a stick plot.
        app._last_nmr_fig = None
        app._nmr_summary.value = (
            _nmr_summary_html(
                atom_symbols, shielding_iso_ppm, h_shifts, c_shifts, reference
            )
            + _j_html
        )
        app._set_html_output(app._nmr_fig, "")
        return True

    app._nmr_nucleus_toggle.options = options
    app._nmr_nucleus_toggle.value = options[0]
    app._nmr_summary.value = (
        _nmr_summary_html(
            atom_symbols, shielding_iso_ppm, h_shifts, c_shifts, reference
        )
        + _j_html
    )
    app._update_nmr_figure(app._nmr_nucleus_toggle.value)
    app._queue_main_thread_callback(app._wire_nmr_controls)
    return True


def _nmr_summary_html(
    atom_symbols: List[str],
    shielding: List[float],
    h_shifts: List[tuple[int, float]],
    c_shifts: List[tuple[int, float]],
    reference: str,
) -> str:
    """One table, Atom | σ | δ, numbered like the viewer (O1, H2, H3).

    There used to be a σ table (H2, H3) and a separate shift table that
    renumbered the same atoms H-1, H-2.
    """
    from . import theme as _theme

    delta = {int(i): float(d) for i, d in list(h_shifts) + list(c_shifts)}
    th = (
        f'style="text-align:right;color:{_theme.css.TEXT_SECONDARY};'
        'font-size:12px;padding:2px 14px 2px 0"'
    )
    td = f'style="text-align:right;padding:2px 14px 2px 0;color:{_theme.css.TEXT_HEADING}"'
    rows = "".join(
        f'<tr><td style="padding:2px 14px 2px 0;color:{_theme.css.TEXT_SECONDARY}">'
        f"{sym}{i + 1}</td><td {td}>{s:.2f}</td>"
        f"<td {td}>{(f'{delta[i]:.2f}' if i in delta else '—')}</td></tr>"
        for i, (sym, s) in enumerate(zip(atom_symbols, shielding))
    )
    return (
        '<div style="font-size:13px;margin-top:10px">'
        '<table style="border-collapse:collapse">'
        f'<tr><th style="text-align:left;color:{_theme.css.TEXT_SECONDARY};'
        'font-size:12px;padding:2px 14px 2px 0">Atom</th>'
        f"<th {th}>σ (ppm)</th><th {th}>δ vs. {html.escape(reference)} (ppm)</th></tr>"
        f"{rows}</table>"
        f'<div style="font-size:12px;color:{_theme.css.TEXT_MUTED};margin-top:4px">'
        "δ is given for ¹H and ¹³C only.</div></div>"
    )


def nmr_j_table_html(block: Optional[dict]) -> str:
    """Table of spin-spin coupling constants: pair, nJ, total J and its terms."""
    pairs = list((block or {}).get("pairs") or [])
    if not block:
        return ""
    from . import theme as _theme
    from .nmr_ssc import coupling_label

    head = '<div style="font-size:13px;margin-top:14px"><b>Spin-spin couplings J</b>'
    if not pairs:
        return (
            head + f'<div style="font-size:12px;color:{_theme.css.TEXT_MUTED}">'
            "No H–H, C–H or C–C pairs in this molecule.</div></div>"
        )
    th = (
        f'style="text-align:right;color:{_theme.css.TEXT_SECONDARY};'
        'font-size:12px;padding:2px 12px 2px 0"'
    )
    td = f'style="text-align:right;padding:2px 12px 2px 0;color:{_theme.css.TEXT_HEADING}"'
    tdl = f'style="padding:2px 12px 2px 0;color:{_theme.css.TEXT_SECONDARY}"'

    def _row(p: dict) -> str:
        n = p.get("n_bonds")
        return (
            f"<tr><td {tdl}>{html.escape(str(p.get('label', '')))}</td>"
            f"<td {tdl}>{coupling_label(n)}</td>"
            f"<td {td}><b>{float(p['j_hz']):.2f}</b></td>"
            + "".join(
                f"<td {td}>{float(p.get(k, 0.0)):.2f}</td>"
                for k in ("fc_hz", "sd_hz", "pso_hz", "dso_hz")
            )
            + "</tr>"
        )

    # Through-bond order: ¹J first, then ²J, ³J …; unconnected pairs last.
    pairs.sort(key=lambda p: (p.get("n_bonds") or 99, p["atoms"]))
    iso = (block.get("isotopes") or {}).values()
    return (
        head + '<table style="border-collapse:collapse;margin-top:4px">'
        f'<tr><th style="text-align:left;color:{_theme.css.TEXT_SECONDARY};'
        'font-size:12px;padding:2px 12px 2px 0">Pair</th>'
        f'<th style="text-align:left;color:{_theme.css.TEXT_SECONDARY};'
        'font-size:12px;padding:2px 12px 2px 0">Type</th>'
        f"<th {th}>J (Hz)</th><th {th}>FC</th><th {th}>SD</th>"
        f"<th {th}>PSO</th><th {th}>DSO</th></tr>"
        + "".join(_row(p) for p in pairs)
        + "</table>"
        f'<div style="font-size:12px;color:{_theme.css.TEXT_MUTED};margin-top:4px">'
        f"Isotopes {', '.join(html.escape(str(i)) for i in iso)}. "
        f"{html.escape(str(block.get('terms_note', '')))} "
        "ⁿJ counts the bonds between the two atoms. One static geometry: "
        "couplings that molecular motion averages (e.g. inside a CH₃ group) "
        "are not averaged here.</div></div>"
    )


def wire_nmr_controls(app: Any) -> None:
    """Reset NMR nucleus toggle default on the main thread after a new result."""
    options = list(
        getattr(app, "_nmr_nucleus_toggle", None)
        and app._nmr_nucleus_toggle.options
        or []
    )
    if options:
        app._nmr_nucleus_toggle.value = options[0]


def on_nmr_nucleus_changed(app: Any, change: dict[str, Any]) -> None:
    """Switch stick plot between ¹H and ¹³C peaks."""
    app._update_nmr_figure(change["new"])


def update_nmr_figure(app: Any, nucleus: str) -> None:
    """Re-render the NMR stick spectrum for the selected nucleus."""
    symbols = list(getattr(app, "_last_nmr_atom_symbols", None) or [])
    if nucleus == "¹³C":
        shifts = list(getattr(app, "_last_nmr_c_shifts", None) or [])
    else:
        shifts = list(getattr(app, "_last_nmr_h_shifts", None) or [])
    if not symbols or not shifts:
        app._last_nmr_fig = None
        app._set_html_output(app._nmr_fig, "")
        return
    try:

        from quantui.nmr_plot import h_couplings_from_block, plot_nmr_spectrum

        _split = getattr(app, "_nmr_split_cb", None)
        couplings = (
            h_couplings_from_block(getattr(app, "_last_nmr_j", None))
            if _split is not None and _split.value
            else None
        )
        fig = plot_nmr_spectrum(
            shifts,
            symbols,
            nucleus_label=nucleus,
            h_couplings=couplings,
        )
        app._apply_plotly_theme(fig)
        app._last_nmr_fig = fig
        app._set_html_output(
            app._nmr_fig,
            _plotly_figure_html(
                fig,
                full_html=False,
                config={"responsive": True},
            ),
        )
    except Exception as exc:
        app._last_nmr_fig = None
        try:
            from quantui import calc_log as _clog

            _clog.log_event("nmr_fig_error", f"{type(exc).__name__}: {exc}"[:300])
        except Exception:
            pass
        _show_plot_error(app, getattr(app, "_nmr_fig", None), "NMR spectrum", exc)


def _attach_mo_irreps(info: Any, result: Any) -> None:
    """Best-effort symmetry labels for the diagram.

    PySCF results only (PyFock orders its AOs differently). For an
    unrestricted result the diagram shows the alpha channel, so the alpha
    orbitals are labelled. Any failure leaves the diagram unlabelled.
    """
    try:
        if str(getattr(result, "engine_id", "pyscf") or "pyscf") != "pyscf":
            return
        mol_atom = getattr(result, "pyscf_mol_atom", None)
        basis = getattr(result, "pyscf_mol_basis", None)
        coeff = getattr(result, "mo_coeff", None)
        energy = getattr(result, "mo_energy_hartree", None)
        if not mol_atom or not basis or coeff is None or len(mol_atom) > 200:
            return
        import numpy as _np

        coeff = _np.asarray(coeff)
        energy = _np.asarray(energy) if energy is not None else None
        if coeff.ndim == 3:
            coeff = coeff[0]
            if energy is not None and energy.ndim == 2:
                energy = energy[0]
        from quantui.symmetry import label_mo_irreps

        irreps = label_mo_irreps(mol_atom, str(basis), coeff, mo_energy=energy)
        if irreps is not None and len(irreps.labels) == len(info.mo_energies_ev):
            info.irreps = irreps.labels
            info.irrep_caption = irreps.caption()
    except Exception:  # noqa: BLE001 — labels are informational only
        pass


def show_orbital_diagram(app: Any, result: Any) -> bool:
    """Build and reveal interactive orbital diagram accordion."""
    mo_energy = getattr(result, "mo_energy_hartree", None)
    mo_occ = getattr(result, "mo_occ", None)
    if mo_energy is None or mo_occ is None:
        return False

    try:
        from quantui.orbital_visualization import orbital_info_from_arrays

        info = orbital_info_from_arrays(mo_energy, mo_occ, formula=result.formula)
    except Exception:
        return False

    _attach_mo_irreps(info, result)

    app._last_orb_info = info
    # Full orbital energies (both spin channels for UHF), for the gallery's
    # captions. ``info``'s MO list / n_occupied are alpha (beta alongside);
    # its HOMO/LUMO/gap are the frontier values over both channels.
    app._last_orb_mo_energy = mo_energy
    app._last_orb_mo_coeff = getattr(result, "mo_coeff", None)
    app._last_orb_mo_occ = mo_occ
    app._last_orb_mol_atom = getattr(result, "pyscf_mol_atom", None)
    app._last_orb_mol_basis = getattr(result, "pyscf_mol_basis", None)
    app._last_orb_engine_id = str(getattr(result, "engine_id", "pyscf") or "pyscf")
    # Snapshot the method that actually
    # produced this mo_coeff, from the result object itself, rather than
    # reading the live Method dropdown at cube-generation time (below).
    # The dropdown can change (or a different History result can be
    # loaded) between this call and Generate being pressed, at which point
    # the dropdown no longer describes the orbitals actually being
    # exported — the cube's own provenance comment used to silently name
    # whatever method the dropdown showed at that later moment instead.
    app._last_orb_method = str(getattr(result, "method", "") or "")
    # Spin toggle only for unrestricted results.
    sync_iso_surface_controls(app)

    plotly_rendered = False
    plot_exc: Optional[BaseException] = None
    try:

        from quantui.orbital_visualization import plot_orbital_diagram_plotly

        fig = plot_orbital_diagram_plotly(
            info,
            max_orbitals=app._orb_n_orb_input.value,
            font_scale=app._orb_font_scale_slider.value,
            show_core=_orb_show_core(app),
            **_orb_view_kwargs(app),
        )
        _sync_orb_range_inputs(app, fig)
        app._apply_plotly_theme(fig)
        app._last_orb_fig = fig
        app._set_html_output(app._orb_diagram_html, _orb_screen_html(fig))
        plotly_rendered = True
    except Exception as exc:  # noqa: BLE001 — fall back to matplotlib below
        plot_exc = exc

    if not plotly_rendered:
        app._last_orb_fig = None
        import base64
        import io as _io

        try:
            from matplotlib.backends.backend_agg import (
                FigureCanvasAgg as _AggCanvas,
            )

            from quantui.orbital_visualization import plot_orbital_diagram

            mpl_fig = plot_orbital_diagram(info)
            _AggCanvas(mpl_fig)
            buf = _io.BytesIO()
            mpl_fig.savefig(buf, format="png", dpi=100, bbox_inches="tight")
            buf.seek(0)
            img_b64 = base64.b64encode(buf.read()).decode()
            app._set_html_output(
                app._orb_diagram_html,
                (
                    f'<img src="data:image/png;base64,{img_b64}" '
                    'style="max-width:100%;height:auto" />'
                ),
            )
        except Exception as exc:  # noqa: BLE001
            _show_plot_error(
                app,
                getattr(app, "_orb_diagram_html", None),
                "Orbital energy diagram",
                plot_exc or exc,
            )

    if (
        app._last_orb_mo_coeff is not None
        and app._last_orb_mol_atom is not None
        and app._last_orb_mol_basis is not None
        # cubegen makes every surface; without PySCF (the Viewer) only the
        # HOMO/LUMO cubes saved with the result can be drawn (VW.7).
        and (_pyscf_available() or _has_saved_frontier_cubes(app))
    ):
        app._orb_toggle.value = "HOMO"
        app._orb_iso_controls.layout.display = ""
        app._iso_generate_btn.disabled = False
        # (2) Show the molecule immediately, so the panel is never empty and the
        # first isosurface fades in over an existing viewer instead of appearing
        # in a collapsed one. It also lets the user orient the structure BEFORE
        # generating — the camera carries across, same scene key.
        _show_iso_placeholder(app)
    else:
        app._orb_iso_controls.layout.display = "none"
        app._iso_generate_btn.disabled = True

    return True


_SURFACE_LABELS = {
    "density": "Electron density",
    "spin": "Spin density",
    "esp": "ESP map",
}


def _surface_mode(app: Any) -> str:
    """Selected surface kind ("orbital", "density", "spin", "esp")."""
    value = getattr(getattr(app, "_iso_surface_dd", None), "value", "orbital")
    return str(value or "orbital")


def _orbitals_unrestricted(app: Any) -> bool:
    import numpy as _np

    coeff = getattr(app, "_last_orb_mo_coeff", None)
    try:
        return coeff is not None and _np.asarray(coeff).ndim == 3
    except Exception:  # noqa: BLE001
        return False


def sync_iso_surface_controls(app: Any) -> None:
    """Show the controls that apply to the selected surface kind."""
    mode = _surface_mode(app)
    orbital = mode == "orbital"

    def _show(name: str, on: bool) -> None:
        w = getattr(app, name, None)
        if w is not None:
            w.layout.display = "" if on else "none"

    _show("_orb_toggle", orbital)
    _show(
        "_orb_index_input",
        orbital
        and getattr(getattr(app, "_orb_toggle", None), "value", "") == "By index",
    )
    _show("_orb_spin_toggle", orbital and _orbitals_unrestricted(app))
    _show("_orb_gallery_box", orbital)
    _show("_iso_esp_range_slider", mode == "esp")
    _show(
        "_iso_esp_legend",
        mode == "esp" and bool(getattr(app, "_last_esp_cube_path", None)),
    )
    # The ESP map takes its colours from the potential, not the scheme.
    _show("_iso_colors_dd", mode != "esp")


def on_iso_surface_changed(app: Any, change: Any = None) -> None:
    """Surface kind changed: reset the isovalue to that kind's usual value."""
    from quantui.orbital_visualization import DEFAULT_SURFACE_ISOVALUE

    mode = _surface_mode(app)
    slider = getattr(app, "_iso_isovalue_slider", None)
    if slider is not None:
        slider.value = DEFAULT_SURFACE_ISOVALUE.get(mode, 0.02)
    sync_iso_surface_controls(app)


def on_iso_generate(app: Any, btn: Any) -> None:
    """Generate orbital isosurface for currently selected orbital."""
    orbital_label = app._orb_toggle.value
    # "By index" mode renders an arbitrary MO. Encode its 1-based number (as
    # typed, and as the diagram/gallery show it) into the label as "MO <n>";
    # render_orbital_isosurface parses it back into a 0-based index.
    if orbital_label == "By index":
        orbital_label = f"MO {int(app._orb_index_input.value)}"
    _mode = _surface_mode(app)
    if _mode != "orbital":
        orbital_label = _SURFACE_LABELS[_mode]
    app._iso_render_token = int(getattr(app, "_iso_render_token", 0)) + 1
    render_token = app._iso_render_token
    # With the workspace on, the surface goes to the pane's viewer (unless
    # the student keeps it side by side in the panel; app_pane_views).
    from quantui.app_pane_views import claim_for_surface

    claim_for_surface(app, orbital_label)
    btn.disabled = True
    btn.description = "Generating…"
    # Reveal the inline spinner + light the toolbar activity indicator
    # so the (slow) cube generation reads as busy, not hung.
    _spinner = getattr(app, "_iso_spinner", None)
    if _spinner is not None:
        _spinner.layout.display = ""
    try:
        app._activity_begin("Generating orbital isosurface…", kind="compute")
    except Exception:
        pass
    try:
        from quantui import calc_log as _clog

        _clog.log_event("iso_render_start", orbital_label)
    except Exception:
        pass
    _show_cancel(app, True)
    # (7) Do NOT swap the output here. Replacing a rendered viewer with a text
    # placeholder collapsed the panel from ~620px to nothing, so the accordion
    # jumped and the page scrolled — then jumped back when the new surface
    # arrived. Dimming the existing viewer in place keeps the layout identical.
    # With no viewer yet (first generate) there is nothing to dim, so fall back
    # to the message; an empty panel cannot collapse further.
    # A viewer is always present now — the molecule placeholder fills the panel
    # before the first cube exists — so this can always dim rather than swap.
    iso_bridge_busy(app, True)

    done = threading.Event()
    # Balance the single _activity_begin above exactly once, across
    # both the normal-completion and timeout paths (idempotent).
    _finished = threading.Event()

    def _finish_activity() -> None:
        if _finished.is_set():
            return
        _finished.set()
        try:
            app._activity_end(kind="compute")
        except Exception:
            pass
        # Only hide the spinner if no newer generation superseded this one
        # (a newer render still wants the spinner visible).
        if render_token == int(getattr(app, "_iso_render_token", 0)):
            _sp = getattr(app, "_iso_spinner", None)
            if _sp is not None:
                _sp.layout.display = "none"

    # Cancel ends the activity through this same idempotent hook, so the
    # worker's later completion cannot decrement the counter a second time
    # and leave the toolbar showing Idle while something else runs (VIZ-9).
    app._iso_finish_activity = _finish_activity

    def _reset_button() -> None:
        _finish_activity()
        if render_token != int(getattr(app, "_iso_render_token", 0)):
            return
        btn.disabled = False
        btn.description = "Generate Isosurface"
        _show_cancel(app, False)
        iso_bridge_busy(app, False)

    def _run() -> None:
        try:
            app._render_orbital_isosurface(orbital_label, render_token=render_token)
        finally:
            done.set()
            app._queue_main_thread_callback(_reset_button)

    def _watchdog() -> None:
        if done.wait(timeout=180):
            return

        def _show_timeout() -> None:
            _finish_activity()
            if render_token != int(getattr(app, "_iso_render_token", 0)):
                return
            try:
                from quantui import calc_log as _clog

                _clog.log_event("iso_render_timeout", orbital_label)
            except Exception:
                pass
            btn.disabled = False
            btn.description = "Generate Isosurface"
            app._set_html_output(
                app._orb_iso_output,
                '<p style="color:var(--q-accent-error,#b91c1c);padding:8px">'
                "⚠ Orbital isosurface timed out after 180 s. "
                "Try a smaller basis set or a smaller molecule.</p>",
            )

        app._queue_main_thread_callback(_show_timeout)

    # No watchdog when _run already finished inline (no-thread runtimes).
    if _start_daemon(_run):
        _start_daemon(_watchdog)


def _orb_show_core(app: Any) -> bool:
    return bool(getattr(getattr(app, "_orb_show_core_cb", None), "value", False))


def _orb_view_kwargs(app: Any) -> dict:
    """Responsive width, and the frontier window for the automatic Y range.

    By default the diagram frames ±FRONTIER_WINDOW_EV around the HOMO–LUMO
    gap so the frontier orbitals stay readable (UX-19); "Show core orbitals"
    asks for everything, so it fits every level instead.
    """
    from quantui.orbital_visualization import FRONTIER_WINDOW_EV

    return {
        "width": None,
        "frontier_window_ev": None if _orb_show_core(app) else FRONTIER_WINDOW_EV,
    }


def _sync_orb_range_inputs(app: Any, fig: Any) -> None:
    """Copy the figure's auto Y range into Y min/max without re-rendering."""
    yr = fig.layout.yaxis.range
    if yr is None:
        return
    app._orb_range_syncing = True
    try:
        app._orb_ymin_input.value = round(float(yr[0]), 2)
        app._orb_ymax_input.value = round(float(yr[1]), 2)
    finally:
        app._orb_range_syncing = False


def _orb_screen_html(fig: Any) -> str:
    """Energy diagram HTML for the panel: fills the panel up to 900 px (it
    was a fixed 560 px inside a 1,370 px panel, UX-19), and never narrower
    than 360 px (the panel scrolls sideways rather than clipping levels)."""

    html_str = _plotly_figure_html(
        fig,
        full_html=False,
        config={"responsive": True},
    )
    return (
        '<div style="overflow-x:auto;max-width:100%">'
        f'<div style="width:100%;max-width:900px;min-width:360px">{html_str}</div>'
        "</div>"
    )


def on_orb_show_core_changed(app: Any, _change: Any = None) -> None:
    """Show/hide core orbitals and re-fit the Y range to what is shown."""
    info = getattr(app, "_last_orb_info", None)
    if info is None:
        return
    try:

        from quantui.orbital_visualization import plot_orbital_diagram_plotly

        fig = plot_orbital_diagram_plotly(
            info,
            max_orbitals=app._orb_n_orb_input.value,
            font_scale=app._orb_font_scale_slider.value,
            show_core=_orb_show_core(app),
            **_orb_view_kwargs(app),
        )
        _sync_orb_range_inputs(app, fig)
        app._apply_plotly_theme(fig)
        app._last_orb_fig = fig
        app._set_html_output(app._orb_diagram_html, _orb_screen_html(fig))
    except Exception:
        app._last_orb_fig = None


def on_orb_range_changed(app: Any, _change: Any = None) -> None:
    """Live-update orbital diagram for axis limits or orbital count changes."""
    info = getattr(app, "_last_orb_info", None)
    if info is None or getattr(app, "_orb_range_syncing", False):
        return
    ymin = app._orb_ymin_input.value
    ymax = app._orb_ymax_input.value
    if ymin >= ymax:
        return
    try:

        from quantui.orbital_visualization import plot_orbital_diagram_plotly

        fig = plot_orbital_diagram_plotly(
            info,
            max_orbitals=app._orb_n_orb_input.value,
            yrange=(ymin, ymax),
            font_scale=app._orb_font_scale_slider.value,
            show_core=_orb_show_core(app),
            width=None,
        )
        app._apply_plotly_theme(fig)
        app._last_orb_fig = fig
        app._set_html_output(app._orb_diagram_html, _orb_screen_html(fig))
    except Exception:
        app._last_orb_fig = None
        pass


def _iso_temp_dir(result_dir: Path) -> Path:
    """Per-result scratch folder for cubes that must not go in the result.

    Used when the result folder is read-only (the Viewer on a shared folder)
    and for cubes decompressed from ``frontier_cubes/`` (derived copies of
    files already in the result). Keyed on the result path, so one result's
    cubes never shadow another's (audit VIZ-6).
    """
    import hashlib
    import tempfile

    key = hashlib.sha256(str(Path(result_dir).resolve()).encode()).hexdigest()[:16]
    d = Path(tempfile.gettempdir()) / "quantui-isosurfaces" / key
    d.mkdir(parents=True, exist_ok=True)
    return d


def _iso_cube_dir(result_dir: Path) -> Path:
    """``<result_dir>/isosurfaces`` when writable, else :func:`_iso_temp_dir`.

    Cubes written here use deterministic names (formula + orbital/surface),
    so regenerating a surface overwrites its cube instead of adding another
    multi-MB timestamped file to the result and its export bundle (VIZ-6).
    """
    import os

    d = Path(result_dir) / "isosurfaces"
    try:
        d.mkdir(parents=True, exist_ok=True)
        if os.access(d, os.W_OK):
            return d
    except OSError:
        pass
    return _iso_temp_dir(result_dir)


def render_orbital_isosurface(
    app: Any, orbital_label: str, render_token: int | None = None
) -> None:
    """Generate cube file and render orbital isosurface (Linux/WSL only)."""
    import re as _re

    def _is_stale() -> bool:
        return render_token is not None and render_token != int(
            getattr(app, "_iso_render_token", 0)
        )

    orb_info = getattr(app, "_last_orb_info", None)
    if orb_info is None:
        return

    _mode = _surface_mode(app)
    if _mode != "orbital":
        render_density_surface(app, _mode, orbital_label, render_token=render_token)
        return

    n_occ = orb_info.n_occupied
    n_total = len(orb_info.mo_energies_ev)
    # Unrestricted results: the beta channel has its own orbitals and its
    # own HOMO. The diagram and orb_info describe alpha.
    _beta = (
        _orbitals_unrestricted(app)
        and getattr(getattr(app, "_orb_spin_toggle", None), "value", "alpha") == "beta"
    )
    if _beta:
        try:
            import numpy as _np

            _occ_b = _np.asarray(getattr(app, "_last_orb_mo_occ", None))[1]
            n_occ = int((_occ_b > 0.5).sum())
        except Exception:  # noqa: BLE001 — fall back to alpha counting
            _beta = False
    idx_map = {
        "HOMO-1": n_occ - 2,
        "HOMO": n_occ - 1,
        "LUMO": n_occ,
        "LUMO+1": n_occ + 1,
    }
    orb_idx = idx_map.get(orbital_label)
    # "MO <n>" labels carry a 1-based MO number from By-index mode.
    if orb_idx is None:
        _m = _re.match(r"MO\s+(\d+)$", orbital_label)
        if _m:
            orb_idx = int(_m.group(1)) - 1
    if orb_idx is None or orb_idx < 0 or orb_idx >= n_total:
        # Out-of-range (now user-reachable via free index entry) — surface it
        # instead of silently leaving the "Generating…" placeholder in place.
        def _show_range_err() -> None:
            if _is_stale():
                return
            app._set_html_output(
                app._orb_iso_output,
                '<p style="color:var(--q-accent-error,#b91c1c);padding:8px">'
                f"⚠ Orbital number out of range. This calculation has "
                f"{n_total} molecular orbitals (valid MO numbers 1–"
                f"{n_total}; HOMO = MO {n_occ}).</p>",
            )

        app._queue_main_thread_callback(_show_range_err)
        return

    mo_coeff = getattr(app, "_last_orb_mo_coeff", None)
    mol_atom = getattr(app, "_last_orb_mol_atom", None)
    mol_basis = getattr(app, "_last_orb_mol_basis", None)
    mo_occ_for_charge = getattr(app, "_last_orb_mo_occ", None)
    if mo_coeff is None or mol_atom is None or mol_basis is None:
        return

    try:

        from quantui.orbital_visualization import (
            generate_cube_from_arrays,
            generate_pyfock_cube_from_arrays,
            infer_charge_and_spin,
            plot_cube_isosurface,
            render_orbital_isosurface_py3dmol,
        )
        from quantui.viz_backend_router import VizTask as _VT

        result_dir = getattr(app, "_last_result_dir", None)
        if not isinstance(result_dir, Path):
            try:
                result_dir = app._get_results_dir()
            except Exception:
                result_dir = Path.cwd()

        cube_dir = _iso_cube_dir(Path(result_dir))

        formula = str(getattr(orb_info, "formula", "") or "molecule")
        safe_formula = _re.sub(r"[^A-Za-z0-9_.-]+", "_", formula).strip("._")
        if not safe_formula:
            safe_formula = "molecule"
        safe_orb = _re.sub(r"[^A-Za-z0-9_.-]+", "_", orbital_label).strip("._")
        if not safe_orb:
            safe_orb = "orbital"
        # Deterministic: regenerating this orbital overwrites its cube.
        cube_path = cube_dir / f"{safe_formula}_{safe_orb}.cube"

        # Charge/spin aren't carried on the app's orbital-state attributes —
        # infer them from the MO occupations so charged/open-shell molecules
        # (H3O+, OH-, radicals, ...) don't fail to build in PySCF. Passing
        # mol_basis lets the ECP-aware charge inference apply.
        _charge, _spin = infer_charge_and_spin(
            mol_atom, mo_occ_for_charge, basis=mol_basis
        )

        # The user-chosen cubegen grid. Read at generate time rather
        # than cached, so changing the dropdown affects the next Generate
        # without any extra wiring. Falls back to the default if the widget is
        # absent (older layouts, tests constructing a partial app).
        from quantui.orbital_visualization import (
            DEFAULT_ISO_RESOLUTION,
            ISO_RESOLUTION_PRESETS,
            max_render_points,
        )

        _res_key = getattr(
            getattr(app, "_iso_resolution_dd", None), "value", DEFAULT_ISO_RESOLUTION
        )
        _grid = ISO_RESOLUTION_PRESETS.get(
            _res_key, ISO_RESOLUTION_PRESETS[DEFAULT_ISO_RESOLUTION]
        )
        # This used to read the LIVE method dropdown, which is not
        # necessarily what actually produced the stored mo_coeff (e.g.
        # after a History replay of a differently-computed result, or if
        # the dropdown is changed between loading the orbitals and
        # pressing Generate). ``_last_orb_method`` is snapshotted from the
        # result object itself at the moment its orbitals were loaded
        # (show_orbital_diagram), so it stays correct regardless of what
        # the dropdown shows later — immutable result provenance instead
        # of a mutable, disconnectable UI control.
        _method_for_provenance = str(getattr(app, "_last_orb_method", "") or "")
        # The PySCF and PyFock generators have intentionally different
        # optional keyword sets; both accept this shared call shape.
        _cube_generator: Any = (
            generate_pyfock_cube_from_arrays
            if getattr(app, "_last_orb_engine_id", "pyscf") == "pyfock"
            else generate_cube_from_arrays
        )
        if _beta:
            import numpy as _np

            mo_coeff = _np.asarray(mo_coeff)[1]
            orbital_label = f"{orbital_label} (β)"
            cube_path = cube_path.with_name(cube_path.stem + "_beta.cube")
        try:
            _cube_generator(
                mol_atom,
                mol_basis,
                mo_coeff,
                orb_idx,
                cube_path,
                nx=_grid,
                ny=_grid,
                nz=_grid,
                charge=_charge,
                spin=_spin,
                method=_method_for_provenance,
            )
        except ImportError:
            # The Viewer has no PySCF: draw the HOMO/LUMO cube saved
            # with the calculation, if this is one of them. Decompress it to
            # scratch, not into the result folder: the folder may be a
            # read-only share, and the copy is derived data (audit VIZ-6).
            from quantui.orbital_visualization import (
                frontier_cube_labels,
                load_frontier_cube,
            )

            cube_path = _iso_temp_dir(Path(result_dir)) / cube_path.name

            if not load_frontier_cube(result_dir, orb_idx, beta=_beta, dest=cube_path):
                saved = frontier_cube_labels(result_dir)
                raise ImportError(
                    "the Viewer cannot compute orbital surfaces (no PySCF). "
                    + (
                        f"It can show the orbitals saved with this calculation: "
                        f"{', '.join(saved)}."
                        if saved
                        else "This result was saved without orbital surfaces."
                    )
                    + " Open it in the full QuantUI for other orbitals."
                ) from None
        scene_bgcolor = app._plotly_theme_colors()["scene_bgcolor"]

        # Route the render: py3Dmol does native, full-resolution in-browser
        # isosurfacing (primary); the Plotly path is the fallback (downsampled).
        # Both consume the same full-resolution cube on disk. Plotly is the
        # universal fallback whenever py3Dmol is not the chosen backend.
        chosen = app._resolve_backend(_VT.ORBITAL_ISOSURFACE)
        use_py3dmol = str(chosen) == "py3dmol"
        backend_label = "py3dmol" if use_py3dmol else "plotlymol"

        with _viz_render_event(app, task=_VT.ORBITAL_ISOSURFACE, backend=backend_label):
            if use_py3dmol:
                # Same options the sliders and the theme path use, so a fresh
                # render cannot disagree with a redraw of the same orbital.
                # ``esp_range`` only colours ESP surfaces; the orbital renderer
                # does not take it.
                _orb_opts = iso_render_options(app)
                _orb_opts.pop("esp_range", None)
                html_str = render_orbital_isosurface_py3dmol(cube_path, **_orb_opts)
            else:
                _tc = app._plotly_theme_colors()
                axis_color = _tc["font_color"]
                bond_color = _tc["axis_line_color"]
                title_color = _tc["font_color"]
                fig = plot_cube_isosurface(
                    cube_path,
                    # The second knob. Without this the Plotly fallback would
                    # stride a finer grid straight back down to the 60³ cap and
                    # the extra wait would buy nothing. py3Dmol above needs no
                    # equivalent — it isosurfaces at full resolution in-browser.
                    max_points=max_render_points(_grid),
                    title=f"{orbital_label} Isosurface",
                    show_molecule=True,
                    show_grid=False,
                    scene_bgcolor=scene_bgcolor,
                    axis_color=axis_color,
                    title_color=title_color,
                    bond_color=bond_color,
                )
                html_str = _plotly_figure_html(
                    fig,
                    full_html=False,
                    config={"responsive": True},
                )
    except Exception as exc:
        if _is_stale():
            return
        err_msg = f"{type(exc).__name__}: {exc}"
        try:
            from quantui import calc_log as _clog

            _clog.log_event(
                "iso_render_error",
                f"{orbital_label}: {err_msg}"[:300],
            )
        except Exception:
            pass

        def _show_err(msg: str = err_msg) -> None:
            app._set_html_output(
                app._orb_iso_output,
                f'<p style="color:var(--q-accent-error,#b91c1c);padding:8px">'
                f"⚠ Orbital isosurface failed: {html.escape(msg)}</p>",
            )

        app._queue_main_thread_callback(_show_err)
        return
    if _is_stale():
        return
    # Track the last-generated cube + its orbital
    # label so the "Export cube" button can copy it to the top-level
    # result dir with a friendly name without re-deriving the path.
    app._last_cube_path = cube_path
    app._last_cube_kind = "orbital"
    app._last_esp_cube_path = None
    # The enclosed-density readout depends on the cube that was just written,
    # so it can only be filled in now — not when the slider was last moved.
    update_iso_enclosed_label(app)
    app._last_cube_orbital = orbital_label
    try:
        from quantui import calc_log as _clog

        _clog.log_event(
            "iso_cube_saved",
            cube_path.name,
            cube_path=str(cube_path),
            orbital=orbital_label,
            session_id=app._session_id,
        )
        _clog.log_event("iso_render_done", orbital_label)
    except Exception:
        pass

    app._queue_main_thread_callback(
        app._set_html_output,
        app._orb_iso_output,
        html_str,
    )

    # Now that ``_last_cube_path`` is populated, the
    # "Export cube" button has something to copy. Enable it on the main
    # thread alongside the iso render swap.
    def _enable_cube_btn() -> None:
        try:
            app._iso_export_cube_btn.disabled = False
        except Exception:
            pass

    app._queue_main_thread_callback(_enable_cube_btn)


def render_density_surface(
    app: Any, mode: str, label: str, render_token: int | None = None
) -> None:
    """Total density, spin density or ESP map.

    Built from the stored orbitals and occupations — no new SCF. Runs on the
    isosurface worker thread like the orbital path, and shares its viewer,
    sliders, PNG capture and cube export.
    """
    import re as _re

    import numpy as _np

    def _is_stale() -> bool:
        return render_token is not None and render_token != int(
            getattr(app, "_iso_render_token", 0)
        )

    def _show_msg(msg: str) -> None:
        if _is_stale():
            return
        app._queue_main_thread_callback(
            app._set_html_output,
            app._orb_iso_output,
            # Plain text: messages carry exception text (audit VIZ-12).
            f'<p style="color:var(--q-accent-error,#b91c1c);padding:8px">⚠ {html.escape(msg)}</p>',
        )

    mo_coeff = getattr(app, "_last_orb_mo_coeff", None)
    mo_occ = getattr(app, "_last_orb_mo_occ", None)
    mol_atom = getattr(app, "_last_orb_mol_atom", None)
    mol_basis = getattr(app, "_last_orb_mol_basis", None)
    if mo_coeff is None or mo_occ is None or mol_atom is None or mol_basis is None:
        _show_msg("This result has no stored orbitals to build a density from.")
        return
    if getattr(app, "_last_orb_engine_id", "pyscf") == "pyfock":
        _show_msg(
            "Density surfaces need a PySCF result (PyFock orbitals use another AO order)."
        )
        return
    occ = _np.asarray(mo_occ, dtype=float)
    if mode == "spin":
        n_unpaired = (
            float(abs(occ[0].sum() - occ[1].sum()))
            if occ.ndim == 2
            else float((_np.abs(occ - 1.0) < 0.5).sum())
        )
        if n_unpaired < 0.5:
            _show_msg(
                "This is a closed-shell result: the alpha and beta densities are "
                "identical, so the spin density is zero everywhere."
            )
            return

    try:

        from quantui.orbital_visualization import (
            DEFAULT_ISO_RESOLUTION,
            ISO_RESOLUTION_PRESETS,
            generate_surface_cubes,
            infer_charge_and_spin,
            max_render_points,
            plot_cube_isosurface,
            render_surface_py3dmol,
        )
        from quantui.viz_backend_router import VizTask as _VT

        result_dir = getattr(app, "_last_result_dir", None)
        if not isinstance(result_dir, Path):
            try:
                result_dir = app._get_results_dir()
            except Exception:
                result_dir = Path.cwd()
        cube_dir = _iso_cube_dir(Path(result_dir))
        orb_info = getattr(app, "_last_orb_info", None)
        formula = str(getattr(orb_info, "formula", "") or "molecule")
        safe_formula = (
            _re.sub(r"[^A-Za-z0-9_.-]+", "_", formula).strip("._") or "molecule"
        )
        # Deterministic: regenerating this surface overwrites its cube(s).
        stem = f"{safe_formula}_{mode}"
        cube_path = cube_dir / f"{stem}.cube"

        _charge, _spin = infer_charge_and_spin(mol_atom, occ, basis=mol_basis)
        _res_key = getattr(
            getattr(app, "_iso_resolution_dd", None), "value", DEFAULT_ISO_RESOLUTION
        )
        _grid = ISO_RESOLUTION_PRESETS.get(
            _res_key, ISO_RESOLUTION_PRESETS[DEFAULT_ISO_RESOLUTION]
        )
        if mode == "esp":
            # The potential costs far more per point than the density, and
            # the viewer carries both cubes; the 60³ default is plenty for
            # colouring a surface.
            _grid = min(_grid, 60)
        cubes = generate_surface_cubes(
            mode,
            mol_atom,
            mol_basis,
            mo_coeff,
            occ,
            cube_path,
            esp_output_path=cube_dir / f"{stem}_esp.cube",
            nx=_grid,
            ny=_grid,
            nz=_grid,
            charge=_charge,
            spin=_spin,
            method=str(getattr(app, "_last_orb_method", "") or ""),
        )
        opts = iso_render_options(app)
        esp_range = cubes.get("esp_range") or opts["esp_range"]
        chosen = app._resolve_backend(_VT.ORBITAL_ISOSURFACE)
        use_py3dmol = str(chosen) == "py3dmol"
        backend_label = "py3dmol" if use_py3dmol else "plotlymol"
        with _viz_render_event(app, task=_VT.ORBITAL_ISOSURFACE, backend=backend_label):
            if use_py3dmol:
                html_str = render_surface_py3dmol(
                    cube_path,
                    mode=mode,
                    esp_cube_path=cubes.get("esp_cube"),
                    esp_range=float(esp_range),
                    isovalue=opts["isovalue"],
                    opacity=opts["opacity"],
                    wireframe=opts["wireframe"],
                    color_scheme=opts["color_scheme"],
                    bgcolor=opts["bgcolor"],
                    capture_class=opts["capture_class"],
                )
            else:
                # The Plotly fallback draws the surface but cannot colour it by
                # a second volume; say so rather than show a plain density as
                # if it were an ESP map.
                fig = plot_cube_isosurface(
                    cube_path,
                    max_points=max_render_points(_grid),
                    title=f"{label}",
                    show_molecule=True,
                    show_grid=False,
                    scene_bgcolor=app._plotly_theme_colors()["scene_bgcolor"],
                )
                html_str = _plotly_figure_html(fig, full_html=False)
                if mode == "esp":
                    html_str = (
                        '<p style="color:var(--q-accent-warning,#92400e);padding:4px 8px">ESP colouring '
                        "needs the py3Dmol backend; showing the density surface "
                        "only.</p>" + html_str
                    )
    except Exception as exc:  # noqa: BLE001 — surface the failure in the panel
        _show_msg(f"{label} failed: {type(exc).__name__}: {exc}")
        return
    if _is_stale():
        return

    app._last_cube_path = cube_path
    app._last_cube_kind = mode
    app._last_esp_cube_path = cubes.get("esp_cube")
    app._last_cube_orbital = label.replace(" ", "_")
    update_iso_enclosed_label(app)

    def _finish() -> None:
        if mode == "esp":
            slider = getattr(app, "_iso_esp_range_slider", None)
            if slider is not None and cubes.get("esp_range"):
                # Suggested range for THIS molecule; the user can still drag it.
                slider.value = float(cubes["esp_range"])
            _update_esp_legend(app)
        sync_iso_surface_controls(app)
        try:
            app._iso_export_cube_btn.disabled = False
        except Exception:
            pass

    app._queue_main_thread_callback(app._set_html_output, app._orb_iso_output, html_str)
    app._queue_main_thread_callback(_finish)


def _swap_vib_output(app: Any, html_str: str) -> None:
    """Atomically replace ``app.vib_output``'s content with one HTML payload.

    Single widget-state assignment → single browser update message → no
    transient empty state → no layout reflow → no page-scroll jump on
    every mode switch. Matches the atomic-swap pattern proven for
    ``frame_out`` in the trajectory carousel.
    """
    app.vib_output.outputs = (
        {
            "output_type": "display_data",
            "data": {"text/html": html_str},
            "metadata": {},
        },
    )


def _vib_err(app: Any, msg: str) -> None:
    """Show a plain-text error message in the vibrational animation panel.

    Escaped: callers pass exception text (audit VIZ-12)."""
    _swap_vib_output(
        app,
        f'<p style="color:var(--q-accent-error,#b91c1c);padding:8px">⚠ {html.escape(msg)}</p>',
    )


# JS snippet appended to every py3Dmol vib HTML payload. Patches
# ``$3Dmol.createViewer`` once per page so each new viewer:
#   1. Hijacks its own ``zoomTo`` — if ``window._quantuiVibCamera`` is set
#      (from a previous mode's pan/rotate state) apply it via ``setView``
#      instead of recomputing the default fit. Falls back to the original
#      zoomTo when no camera is saved.
#   2. Starts a periodic interval that writes ``viewer.getView()`` into
#      ``window._quantuiVibCamera``, so the user's interactive pan/zoom
#      survives mode switches.
# The script is idempotent (``_quantuiVibCameraHookInstalled`` guard), so
# it can ship inside every cached HTML blob without doubling the hook.
_VIB_CAMERA_PERSISTENCE_JS = """
<script>
(function() {
    if (window._quantuiVibCameraHookInstalled) return;
    function install() {
        if (!window.$3Dmol || !window.$3Dmol.createViewer) {
            setTimeout(install, 50);
            return;
        }
        if (window._quantuiVibCameraHookInstalled) return;
        window._quantuiVibCameraHookInstalled = true;
        var origCreate = window.$3Dmol.createViewer;
        window.$3Dmol.createViewer = function(element, config) {
            var v = origCreate.call(this, element, config);
            try {
                var origZoomTo = v.zoomTo ? v.zoomTo.bind(v) : null;
                v.zoomTo = function() {
                    if (window._quantuiVibCamera) {
                        try { return v.setView(window._quantuiVibCamera); }
                        catch (e) {}
                    }
                    if (origZoomTo) return origZoomTo.apply(this, arguments);
                };
                var iv = setInterval(function() {
                    try {
                        var el = (element && (element[0] || element));
                        if (el && !document.body.contains(el)) {
                            clearInterval(iv);
                            return;
                        }
                        var view = v.getView();
                        if (view) window._quantuiVibCamera = view;
                    } catch (e) {}
                }, 350);
            } catch (e) {}
            return v;
        };
    }
    install();
})();
</script>
"""

# Tiny one-shot reset injected when a NEW freq result begins, so the
# first mode of a new molecule opens at default zoom-to-fit instead of a
# stale camera from a previous molecule. Mode switches WITHIN the same
# freq result do not reset.
_VIB_CAMERA_RESET_JS = "<script>window._quantuiVibCamera = null;</script>"


def _ensure_vib_camera_hook(html: str) -> str:
    """Prepend ``_VIB_CAMERA_PERSISTENCE_JS`` to ``html`` only when not
    already present. Lets us serve both new cache entries (which embed
    the hook) and old cache entries (written before this feature) with
    a single code path — avoids redundant script tags and keeps cache
    HTML byte-stable across miss/hit cycles."""
    if "_quantuiVibCameraHookInstalled" in html:
        return html
    return _VIB_CAMERA_PERSISTENCE_JS + html


def _is_vib_stale(app: Any, render_token: int | None) -> bool:
    """True when a newer vib render has started; used to bail out of an
    older background render thread before it stomps the newer one's
    output. Returns False when no token was supplied (call-site opt-out)."""
    if render_token is None:
        return False
    return render_token != int(getattr(app, "_vib_render_token", 0))


def _try_vib_cache_hit_sync(
    app: Any, mode_number: int, *, reset_camera: bool = False
) -> bool:
    """Synchronous cache lookup + swap. Returns True iff a cached HTML blob
    matching the current render params was found and injected directly
    into ``app.vib_output``.

    Why: without this, every mode switch sets a "Rendering…" placeholder,
    spawns a thread, the thread checks the cache, then writes the cached
    HTML — visible as a brief placeholder flash even when the result is
    on disk. Doing the cache check on the main thread before the
    placeholder avoids the flash entirely for cache hits.

    When ``reset_camera`` is True a tiny inline script clears
    ``window._quantuiVibCamera`` before the cached HTML runs, so the
    first mode of a new molecule opens at default zoom rather than at a
    stale camera from a previous molecule.

    Bumps ``_vib_render_token`` so any in-flight render thread bails out
    before stomping the swapped cached output.
    """
    result_dir = getattr(app, "_last_result_dir", None)
    if result_dir is None:
        return False

    try:
        from quantui.viz_backend_router import VizBackend as _VB
        from quantui.viz_backend_router import VizTask as _VT

        chosen = app._resolve_backend(_VT.VIB_INTERACTIVE)
        if chosen != _VB.PY3DMOL:
            # Plotlymol path doesn't write to the disk cache.
            return False

        viz_settings = getattr(getattr(app, "_user_settings", None), "viz", None)
        fps = int(getattr(viz_settings, "vib_framerate_fps", 10))
        fps = max(1, fps)

        from quantui import vib_cache

        cached_html = vib_cache.get_cached_html(
            Path(result_dir),
            mode_number,
            n_frames=24,
            amplitude=0.4,
            renderer="py3dmol",
            fps=fps,
            bgcolor=_theme.plotly_colors(app.theme_btn.value)["scene_bgcolor"],
        )
    except Exception:
        return False

    if cached_html is None:
        return False

    payload = _ensure_vib_camera_hook(cached_html)
    if reset_camera:
        payload = _VIB_CAMERA_RESET_JS + payload

    app._vib_render_token = int(getattr(app, "_vib_render_token", 0)) + 1
    with _viz_render_event(
        app,
        task="vib_interactive",
        backend="py3dmol",
        mode=mode_number,
        source="cache_sync",
    ):
        _swap_vib_output(app, payload)
        try:
            from quantui import calc_log as _clog_sync_hit

            _clog_sync_hit.log_event(
                "vib_cache_hit",
                f"mode {mode_number} backend=py3dmol fps={fps} path=sync",
            )
        except Exception:
            pass
    return True


def _render_vib_mode_py3dmol(
    app: Any,
    molecule: Any,
    mode_number: int,
    *,
    n_frames: int = 24,
    amplitude: float = 0.4,
    fps: int | None = None,
    render_token: int | None = None,
) -> None:
    """Render vibrational animation via py3Dmol multi-frame XYZ.

    Pure-numpy frame generation (no plotlymol3d
    dependency); 24 sinusoidal-phase frames over one full oscillation;
    py3Dmol view with ``addModelsAsFrames`` + ``animate``; serialized to
    HTML and atomically swapped into ``app.vib_output``.

    ``fps`` controls the playback rate of ``view.animate`` (interval =
    1000 / fps ms). When ``None``, reads from
    ``app._user_settings.viz.vib_framerate_fps``.

    ``render_token`` is checked at every output-write site so a stale
    background render thread can bail out before stomping a newer
    render's output. See ``_is_vib_stale``.
    """
    import numpy as np

    if fps is None:
        fps = int(
            getattr(
                getattr(app, "_user_settings", None) and app._user_settings.viz,
                "vib_framerate_fps",
                10,
            )
        )
    fps = max(1, int(fps))

    try:
        import py3Dmol  # noqa: F401 — probe for a friendly error; make_view imports it
    except ImportError as exc:
        if not _is_vib_stale(app, render_token):
            _vib_err(app, f"py3Dmol unavailable: {exc}")
        return

    freq_result = getattr(app, "_last_vib_freq_result", None)
    if freq_result is None:
        if not _is_vib_stale(app, render_token):
            _vib_err(app, "No frequency result cached for vibrational animation.")
        return

    # Cache hit short-circuit. The cache key includes ``fps`` and the scene
    # background, so a framerate change or a Light/Dark toggle rebuilds rather
    # than playing back HTML baked with the old interval/background.
    bg = _theme.plotly_colors(app.theme_btn.value)["scene_bgcolor"]
    result_dir = getattr(app, "_last_result_dir", None)
    if result_dir is not None:
        try:
            from quantui import vib_cache

            cached_html = vib_cache.get_cached_html(
                Path(result_dir),
                mode_number,
                n_frames=n_frames,
                amplitude=amplitude,
                renderer="py3dmol",
                fps=fps,
                bgcolor=bg,
            )
        except Exception:
            cached_html = None
        if cached_html is not None:
            if _is_vib_stale(app, render_token):
                return
            _swap_vib_output(app, _ensure_vib_camera_hook(cached_html))
            try:
                from quantui import calc_log as _clog_cache_hit

                _clog_cache_hit.log_event(
                    "vib_cache_hit",
                    f"mode {mode_number} backend=py3dmol fps={fps}",
                )
            except Exception:
                pass
            return

    try:
        from quantui import calc_log as _clog_cache_miss

        _clog_cache_miss.log_event(
            "vib_cache_miss",
            f"mode {mode_number} backend=py3dmol fps={fps}",
        )
    except Exception:
        pass

    try:
        displ = np.array(freq_result.displacements[mode_number - 1], dtype=float)
    except (AttributeError, IndexError, ValueError, TypeError) as exc:
        if not _is_vib_stale(app, render_token):
            _vib_err(
                app,
                f"Could not read displacements for mode {mode_number}: {exc}",
            )
        return

    atoms = list(molecule.atoms)
    base_coords = np.array(molecule.coordinates, dtype=float)
    if base_coords.shape != displ.shape:
        if not _is_vib_stale(app, render_token):
            _vib_err(
                app,
                f"Shape mismatch: base coords {base_coords.shape} vs "
                f"displacements {displ.shape}",
            )
        return

    # One full oscillation: n_frames evenly-spaced phases over [0, 2π).
    phases = np.sin(np.linspace(0, 2 * np.pi, n_frames, endpoint=False))
    n_atoms = len(atoms)
    xyz_lines: list[str] = []
    for phase in phases:
        coords = base_coords + amplitude * float(phase) * displ
        xyz_lines.append(f"{n_atoms}")
        xyz_lines.append(f"mode {mode_number} phase {float(phase):+.3f}")
        for sym, xyz in zip(atoms, coords):
            xyz_lines.append(f"{sym} {xyz[0]:.6f} {xyz[1]:.6f} {xyz[2]:.6f}")
    xyz_string = "\n".join(xyz_lines) + "\n"

    try:
        from quantui.viz_assets import make_view

        interval_ms = max(1, int(round(1000.0 / fps)))
        vib_width = 460
        view = make_view(width=vib_width, height=420)
        view.addModelsAsFrames(xyz_string, "xyz")
        view.setStyle({"stick": {}, "sphere": {"scale": 0.3}})
        view.setBackgroundColor(bg)
        view.zoomTo()  # not oriented: the camera hook below may restore a view
        view.animate({"loop": "forward", "interval": interval_ms, "reps": 0})
        # Prepend the camera-persistence hook so the user's interactive
        # pan/rotate state survives mode switches. The hook is idempotent
        # (guarded by ``_quantuiVibCameraHookInstalled``) and ships inside
        # the cached HTML too — so disk-cache hits also persist the camera.
        html_str = _theme.frame_viewer_html(
            _VIB_CAMERA_PERSISTENCE_JS + view._make_html(), width=vib_width
        )
    except Exception as exc:
        if not _is_vib_stale(app, render_token):
            _vib_err(app, f"Vibrational animation render failed: {exc}")
        raise

    if _is_vib_stale(app, render_token):
        # A newer render has superseded this one; do NOT write to vib_output
        # (would stomp the newer render's content).
        return

    _swap_vib_output(app, html_str)

    # Persist to disk cache so future visits and history replay can hit
    # this mode instantly. Non-fatal on failure — render still
    # succeeded, cache is purely an optimization.
    if result_dir is not None:
        try:
            freqs = getattr(freq_result, "frequencies_cm1", None) or []
            freq_cm1 = (
                float(freqs[mode_number - 1]) if 0 < mode_number <= len(freqs) else None
            )
            from quantui import vib_cache

            vib_cache.save_cached_html(
                Path(result_dir),
                mode_number,
                html_str,
                freq_cm1=freq_cm1,
                n_frames=n_frames,
                amplitude=amplitude,
                renderer="py3dmol",
                fps=fps,
                bgcolor=bg,
            )
        except Exception as exc:
            try:
                from quantui import calc_log as _clog_cache_err

                _clog_cache_err.log_event(
                    "vib_cache_write_error",
                    f"mode {mode_number}: {type(exc).__name__}: {exc}"[:300],
                )
            except Exception:
                pass


def _render_vib_mode_plotlymol(
    app: Any,
    vib_data: Any,
    molecule: Any,
    mode_number: int,
    *,
    render_token: int | None = None,
) -> None:
    """Render vibrational animation via the plotlymol3d path (PlotlyMol +
    RDKit bond perception + Plotly figure). Used when user explicitly
    prefers plotlymol or when py3Dmol is unavailable."""
    if vib_data is None:
        if not _is_vib_stale(app, render_token):
            _vib_err(
                app,
                "PlotlyMol vibrational animation requires plotlymol3d, "
                "which is not installed.",
            )
        return

    try:
        from plotlymol3d import create_vibration_animation, xyzblock_to_rdkitmol
    except ImportError as exc:
        if not _is_vib_stale(app, render_token):
            _vib_err(
                app,
                "PlotlyMol vibrational animation requires plotlymol3d "
                f"(pip install plotlymol3d): {exc}",
            )
        return

    xyzblock = (
        f"{len(molecule.atoms)}\n{molecule.get_formula()}\n"
        f"{molecule.to_xyz_string()}"
    )
    try:
        rdmol = xyzblock_to_rdkitmol(xyzblock, charge=molecule.charge)
    except Exception as exc:
        if not _is_vib_stale(app, render_token):
            _vib_err(app, f"Could not parse molecule for bond connectivity: {exc}")
        return

    try:
        anim_fig = create_vibration_animation(
            vib_data=vib_data,
            mode_number=mode_number,
            mol=rdmol,
            amplitude=0.4,
            n_frames=20,
            mode="ball+stick",
            resolution=12,
        )
        # Explicit width, not just height: the frame is sized in pixels, and a
        # responsive-width figure would otherwise render this mode at a
        # different size than the py3Dmol path. 460 matches the viewer in
        # _render_vib_mode_py3dmol so the two backends look the same.
        anim_fig.update_layout(width=460, height=420)
    except Exception as exc:
        if not _is_vib_stale(app, render_token):
            _vib_err(app, f"Animation generation failed: {exc}")
        raise

    anim_html = _plotly_figure_html(
        anim_fig,
        full_html=False,
        config={"responsive": True},
    )
    if _is_vib_stale(app, render_token):
        return
    _swap_vib_output(app, _theme.frame_viewer_html(anim_html, width=460))


def render_vib_mode(
    app: Any,
    vib_data: Any,
    molecule: Any,
    mode_number: int,
    *,
    render_token: int | None = None,
) -> None:
    """Render vibrational animation for mode_number into ``app.vib_output``.

    Backend dispatch goes through the router (``VizTask.VIB_INTERACTIVE``):
    py3Dmol primary, plotlymol3d fallback. The py3Dmol path is preferred for
    speed and doesn't require plotlymol3d to be installed.

    ``render_token`` lets a caller (e.g. ``on_vib_mode_changed``) bump
    ``app._vib_render_token`` before spawning a worker thread, so any
    stale worker can bail out before stomping the newer render's output.
    """
    from quantui.viz_backend_router import VizBackend as _VB
    from quantui.viz_backend_router import VizTask as _VT

    chosen = app._resolve_backend(_VT.VIB_INTERACTIVE)
    if chosen == _VB.PY3DMOL:
        try:
            with _viz_render_event(
                app, task="vib_interactive", backend="py3dmol", mode=mode_number
            ):
                _render_vib_mode_py3dmol(
                    app, molecule, mode_number, render_token=render_token
                )
        except Exception:
            # viz_render_error was already logged by the context manager;
            # swallow here so a worker-thread render failure doesn't crash
            # the thread. The inner function already wrote a user-facing
            # error message via ``_vib_err``.
            pass
    elif chosen == _VB.PLOTLYMOL:
        try:
            with _viz_render_event(
                app, task="vib_interactive", backend="plotlymol", mode=mode_number
            ):
                _render_vib_mode_plotlymol(
                    app, vib_data, molecule, mode_number, render_token=render_token
                )
        except Exception:
            pass
    else:
        if not _is_vib_stale(app, render_token):
            _vib_err(
                app,
                "No vibrational animation backend available "
                "(neither py3Dmol nor plotlymol3d installed).",
            )


def iso_render_options(app: Any) -> dict:
    """Current isosurface settings, read straight off the widgets.

    One place, so the first render and every live update agree.

    ``transparent_bg`` is deliberately absent: transparency is an EXPORT
    property, applied by ``__quantuiIsoCapture`` at the moment of capture and
    undone immediately after. Putting it here would change the live viewer,
    which is exactly what the user asked it not to do.
    """

    def _val(name: str, default):
        """Widget value coerced to the default's type, or the default.

        The coercion is the point. A widget that exists but holds something
        uncoercible — a partially-built app, a stub — would otherwise raise out
        of here and take the whole render with it.
        """
        raw = getattr(getattr(app, name, None), "value", default)
        try:
            return type(default)(raw)
        except (TypeError, ValueError):
            return default

    return {
        "isovalue": _val("_iso_isovalue_slider", 0.02),
        "opacity": _val("_iso_opacity_slider", 0.85),
        "wireframe": _val("_iso_wireframe_cb", False),
        "color_scheme": _val("_iso_colors_dd", "blue-red"),
        "esp_range": _val("_iso_esp_range_slider", 0.05),
        "bgcolor": app._plotly_theme_colors()["scene_bgcolor"],
        "capture_class": (
            _ORB_PNG_INBOX_CLASS
            if getattr(app, "_orb_png_inbox", None) is not None
            else ""
        ),
    }


def _show_iso_placeholder(app: Any) -> None:
    """Molecule-only viewer in the isosurface panel, before any cube exists."""
    # On the Analysis tab app._molecule is usually None — the result came from
    # history, not the Calculate-tab molecule — so this silently did nothing and
    # the panel stayed empty. Prefer what the analysis viewer is already showing.
    mol = (
        getattr(app, "_analysis_displayed_molecule", None)
        or getattr(app, "_last_vib_molecule", None)
        or getattr(app, "_molecule", None)
    )
    if mol is None:
        app._orb_iso_output.clear_output()
        return
    try:
        from quantui.orbital_visualization import render_molecule_placeholder_py3dmol

        app._set_html_output(
            app._orb_iso_output,
            render_molecule_placeholder_py3dmol(
                mol, bgcolor=app._plotly_theme_colors()["scene_bgcolor"]
            ),
        )
    except Exception as exc:  # noqa: BLE001 — a placeholder must never block
        logger.debug("iso placeholder failed: %s", exc)
        app._orb_iso_output.clear_output()


def _show_cancel(app: Any, visible: bool) -> None:
    btn = getattr(app, "_iso_cancel_btn", None)
    if btn is not None:
        btn.layout.display = "" if visible else "none"


def iso_bridge_busy(app: Any, busy: bool) -> None:
    """Dim (or restore) the live viewer while a new cube is computed."""
    bridge = getattr(app, "_iso_js_bridge", None)
    if bridge is None:
        return
    from IPython.display import Javascript, display

    js = (
        "(function(){"  # noqa: UP031 — JS is brace-dense
        "var seq=(window.__quantuiIsoBusySeq||0)+1;window.__quantuiIsoBusySeq=seq;"
        "var n=0;function go(){n++;"
        # Abandon if a newer busy call has been issued. The retry loop waits up
        # to 2 s for the hook to exist, so a busy(true) issued while no viewer
        # was present kept polling and then fired against the NEXT viewer —
        # after busy(false) had already run. That is the overlay that appeared
        # right after the surface and never went away (reported 2026-08-04).
        "if(window.__quantuiIsoBusySeq!==seq){return;}"
        "if(window.__quantuiIsoBusy){window.__quantuiIsoBusy(%s);}"
        "else if(n<40){setTimeout(go,50);}}go();})();" % ("true" if busy else "false")
    )
    try:
        bridge.clear_output(wait=True)
        with bridge:
            display(Javascript(js))
    except Exception as exc:  # noqa: BLE001
        logger.debug("iso busy update failed: %s", exc)


def on_iso_cancel(app: Any, btn: Any = None) -> None:
    """Abandon the in-flight isosurface generation.

    cubegen is a blocking PySCF call that cannot be interrupted, so this does
    not stop the computation — it bumps ``_iso_render_token``, which every
    completion path already checks, so the worker's result is discarded when it
    arrives. From the user's side that is what cancel means: the controls come
    back now and the stale surface never appears.
    """
    app._iso_render_token = int(getattr(app, "_iso_render_token", 0)) + 1
    _show_cancel(app, False)
    iso_bridge_busy(app, False)
    gen = getattr(app, "_iso_generate_btn", None)
    if gen is not None:
        gen.disabled = False
        gen.description = "Generate Isosurface"
    sp = getattr(app, "_iso_spinner", None)
    if sp is not None:
        sp.layout.display = "none"
    # End THIS generation's activity via its own once-only hook (set by
    # on_iso_generate). Calling _activity_end directly decremented the
    # counter here and again when the worker finished (audit VIZ-9).
    finish = getattr(app, "_iso_finish_activity", None)
    app._iso_finish_activity = None
    if callable(finish):
        try:
            finish()
        except Exception:  # noqa: BLE001 — cancelling must never raise
            pass
    status = getattr(app, "_iso_export_status", None)
    if status is not None:
        status.value = (
            '<span style="color:var(--q-text-secondary,#555)">Cancelled.</span>'
        )


def iso_bridge_update(app: Any, **opts: Any) -> None:
    """Push appearance changes to the LIVE viewer — no Python re-render.

    This is what keeps the camera. A Python re-render replaces the viewer
    wholesale, so the orientation the user rotated into is lost
    (camera state does not persist across atomic HTML swaps); the JS side
    instead saves getView()/setView() around a surface rebuild.

    It also stops the panel collapsing and the page jumping on every slider
    tweak, because no output is swapped at all.
    """
    bridge = getattr(app, "_iso_js_bridge", None)
    if bridge is None:
        return

    from IPython.display import Javascript, display

    payload = _script_json(opts)
    # Retry-until-present mirrors _vib_bridge_set_mode: at the moment a slider
    # fires, the viewer may still be loading its async 3Dmol bundle.
    js = (
        "(function(){var n=0;function go(){n++;"  # noqa: UP031 — JS is brace-dense
        "if(window.__quantuiIsoUpdate){window.__quantuiIsoUpdate(%s);}"
        "else if(n<40){setTimeout(go,50);}}go();})();" % payload
    )
    try:
        bridge.clear_output(wait=True)
        with bridge:
            display(Javascript(js))
    except Exception as exc:  # noqa: BLE001 — a slider must never raise
        logger.debug("iso bridge update failed: %s", exc)


def update_iso_enclosed_label(app: Any) -> None:
    """Show what fraction of the orbital's density the current isovalue holds."""
    label = getattr(app, "_iso_enclosed_label", None)
    if label is None:
        return
    cube = getattr(app, "_last_cube_path", None)
    iso = float(getattr(getattr(app, "_iso_isovalue_slider", None), "value", 0.02))
    if cube is None or not Path(cube).exists():
        label.value = ""
        return
    from quantui.orbital_visualization import (
        enclosed_density_fraction,
        enclosed_electron_fraction,
    )

    kind = getattr(app, "_last_cube_kind", "orbital")
    if kind == "spin":
        label.value = ""
        return
    if kind in ("density", "esp"):
        frac = enclosed_electron_fraction(Path(cube), iso)
        what = "of the electrons"
    else:
        frac = enclosed_density_fraction(Path(cube), iso)
        what = "of the density"
    label.value = (
        ""
        if frac is None
        else (
            f'<span style="font-size:12px;color:var(--q-text-secondary,#555)">encloses '
            f"<b>{frac * 100:.1f}%</b> {what}</span>"
        )
    )


def on_iso_appearance_changed(app: Any, change: dict | None = None) -> None:
    """Isovalue / opacity / colours changed — update the live viewer in place."""
    from quantui.orbital_visualization import orbital_colors

    opts = iso_render_options(app)
    pos, neg = orbital_colors(str(opts["color_scheme"]))
    iso_bridge_update(
        app,
        iso=opts["isovalue"],
        op=opts["opacity"],
        wf=opts["wireframe"],
        pos=pos,
        neg=neg,
        range=opts["esp_range"],
    )
    _update_esp_legend(app)
    update_iso_enclosed_label(app)


def _update_esp_legend(app: Any) -> None:
    legend = getattr(app, "_iso_esp_legend", None)
    if legend is None:
        return
    from quantui.orbital_visualization import esp_legend_html

    try:
        rng = float(getattr(getattr(app, "_iso_esp_range_slider", None), "value", 0.05))
    except (TypeError, ValueError):
        return
    legend.value = esp_legend_html(rng)


def rerender_3d_scenes_for_theme(app: Any) -> None:
    """Re-render the isosurface and vibrational viewers after a theme change.

    Both bake their background into the generated HTML at render time — the
    colour comes from ``_plotly_theme_colors()["scene_bgcolor"]``, and py3Dmol
    paints it into the WebGL scene rather than reading it from CSS. Nothing
    re-reads it later, so switching Light/Dark left the old background in place
    until the user happened to regenerate. Reported 2026-08-04: *"the background
    ... is sticky to the theme ... but will [change] if I calculate a new
    isosurface."*

    Both re-renders are CHEAP by construction and must stay that way:

    - The isosurface re-reads the cube already on disk. It does NOT re-run
      cubegen, which is the slow part (15-30 s, and up to 4.6x that at the
      finest grid). Re-generating on a theme toggle would be unusable.
    - The vibrational viewer rebuilds from cached displacements, not from a new
      frequency calculation.
    - The trajectory viewer rebuilds from ``_last_traj_result``, not from a new
      optimization.

    The two molecule viewers (Calculate and Analysis tabs) are NOT handled here
    — ``_rerender_plotly_theme`` routes those through ``_rerender_3d_views``,
    which already knew how to redraw them. It simply was not being called on a
    theme change, which is why the Analysis-tab viewer stayed dark while the
    Calculate-tab one updated.

    ⚠️ The vib path needs a full rebuild, not ``__quantuiVibSetMode``. That
    bridge switches frames on the existing viewer client-side — which is exactly
    why the camera survives a mode change — but it never touches the scene
    background, so it cannot fix this.
    """
    # (the isosurface reads its colour via iso_render_options below)

    # ── Orbital isosurface ──────────────────────────────────────────────
    # A background colour is not geometry, so this is one JS call on the live
    # viewer rather than a re-render. Re-rendering was measurably slow — the
    # viewer HTML is megabytes at the finer grids — and it also threw away the
    # camera on every theme toggle.
    try:
        if getattr(app, "_last_cube_path", None) is not None:
            iso_bridge_update(app, bg=app._plotly_theme_colors()["scene_bgcolor"])
    except Exception as exc:  # noqa: BLE001 — a theme toggle must never raise
        logger.warning("isosurface theme update failed: %s", exc)

    # ── Reorganization-energy geometries ────────────────────────────────
    # Same bake-in as every other py3Dmol viewer: bgcolor is painted into the
    # scene at render time. Redrawing is cheap here — the geometries are a few
    # dozen coordinates already in memory, no file read and no recomputation.
    try:
        if getattr(app, "_reorg_geometries", None):
            from quantui.app_analysis import render_reorg_geometries

            render_reorg_geometries(app)
    except Exception as exc:  # noqa: BLE001 — a theme toggle must never raise
        logger.warning("reorg geometry theme re-render failed: %s", exc)

    # ── Optimization trajectory ─────────────────────────────────────────
    # Only when the panel is actually populated: re-rendering an empty
    # trajectory viewer would build one on a tab the user has never opened.
    # The populated-check is INSIDE the try. It reads app.traj_output.children,
    # and this function promises never to raise on a theme toggle — a guard that
    # can itself throw is not a guard. (Caught by a test whose app stub had no
    # traj_output: len() on the auto-Mock raised straight through.)
    try:
        traj = getattr(app, "_last_traj_result", None)
        children = getattr(getattr(app, "traj_output", None), "children", ())
        if traj is not None and len(children) > 0:
            app._show_opt_trajectory(traj)
    except Exception as exc:  # noqa: BLE001 — a theme toggle must never raise
        logger.warning("trajectory theme re-render failed: %s", exc)

    # ── Vibrational animation ───────────────────────────────────────────
    molecule = getattr(app, "_last_vib_molecule", None)
    freq_result = getattr(app, "_last_vib_freq_result", None)
    mode_dd = getattr(app, "vib_mode_dd", None)
    if molecule is not None and freq_result is not None and mode_dd is not None:
        # The persistent single viewer must be rebuilt as a single viewer:
        # the mode/amplitude/fps observers keep calling its JS bridge while
        # ``_vib_single_viewer_active`` is True, and the legacy one-mode HTML
        # does not define it. On build failure the flag drops to False and
        # the legacy renderer below takes over consistently.
        if getattr(app, "_vib_single_viewer_active", False):
            try:
                if _render_vib_single_viewer(
                    app,
                    freq_result,
                    molecule,
                    int(mode_dd.value),
                    [m for _, m in mode_dd.options],
                ):
                    return
            except Exception as exc:  # noqa: BLE001 — same
                logger.warning("vib single-viewer theme re-render failed: %s", exc)
                app._vib_single_viewer_active = False
        try:
            render_vib_mode(
                app,
                getattr(app, "_last_vib_data", None),
                molecule,
                int(mode_dd.value),
            )
        except Exception as exc:  # noqa: BLE001 — same
            logger.warning("vib theme re-render failed: %s", exc)


def on_vib_mode_changed(app: Any, change: dict[str, Any]) -> None:
    """Re-render vibrational animation when mode dropdown changes."""
    mode_number = change["new"]
    vib_data = getattr(app, "_last_vib_data", None)
    molecule = getattr(app, "_last_vib_molecule", None)
    freq_result = getattr(app, "_last_vib_freq_result", None)
    # vib_data may be None when plotlymol3d is unavailable — the py3Dmol
    # render path doesn't need it. Bail only if we can't render at all.
    if molecule is None or freq_result is None:
        return

    # Single-viewer path: switch modes client-side on the one persistent viewer
    # (camera preserved, no rebuild). Export + prev/next still drive vib_mode_dd,
    # so they keep working unchanged.
    if getattr(app, "_vib_single_viewer_active", False):
        _vib_bridge_set_mode(app, mode_number)
        return

    # Cache-hit fast path: swap cached HTML synchronously, no placeholder,
    # no thread. Bumps the render token internally to invalidate any
    # in-flight render.
    if _try_vib_cache_hit_sync(app, mode_number):
        return

    label = next(
        (lbl for lbl, num in app.vib_mode_dd.options if num == mode_number),
        f"mode {mode_number}",
    )
    # Bump render token so older in-flight render threads bail before they
    # stomp the newer render's output. Eliminates the intermittent
    # missing-render symptom from rapid mode switching.
    app._vib_render_token = int(getattr(app, "_vib_render_token", 0)) + 1
    token = app._vib_render_token
    _swap_vib_output(
        app,
        f'<p style="color:var(--q-text-secondary,#555);font-style:italic;padding:8px">'
        f'<i class="fa fa-spinner fa-spin" aria-hidden="true"></i> '
        f"Rendering vibrational animation ({label})…</p>",
    )
    _start_daemon(
        app._render_vib_mode, vib_data, molecule, mode_number, render_token=token
    )


_STEPPER_BTN_STYLE = (
    f"padding:2px 9px;border:1px solid {_theme.css.BORDER};border-radius:4px;"
    "background:var(--q-bg-panel,#f8fafc);color:var(--q-text-body,#334155);cursor:pointer;font-size:13px;line-height:1.4;"
)

# Reorg geometry Save-PNG bridge: appends the active stepper slug after the URI
# so the kernel can name the file (e.g. R_neutral vs R_hole).
_REORG_PNG_BRIDGE_JS = """
(function(){
  var UID="__UID__", CLS="__CLS__", SLUGS=__SLUGS__;
  var btn=document.getElementById("orb_png_"+UID);
  if(!btn){ return; }
  btn.addEventListener("click", function(){
    var cap=window["__CAPFN__"];
    if(!cap){ btn.textContent="\\u26a0 viewer not ready"; return; }
    var uri=null;
    try{ uri=cap(false); }catch(e){ btn.textContent="\\u26a0 capture failed"; return; }
    if(!uri){ btn.textContent="\\u26a0 capture failed"; return; }
    var box=document.querySelector("."+CLS+" textarea");
    if(!box){ btn.textContent="\\u26a0 no inbox"; return; }
    var idx=window["__quantuiStepCur_"+UID]||0;
    var tag=SLUGS[idx]||"geometry";
    box.value=uri+"\\n"+tag;
    box.dispatchEvent(new Event("input", {bubbles:true}));
    var old=btn.textContent;
    btn.textContent="\\u2713 saved";
    setTimeout(function(){ btn.textContent=old; }, 2000);
  });
})();
"""

# Shared single-viewer stepper logic. Drives ``viewer.setFrame()`` on a viewer
# whose frames are ALL already loaded client-side via ``addModelsAsFrames`` — so
# navigation never rebuilds the viewer, the camera (rotation/zoom) stays put
# across frames, and there is no per-frame HTML/network round-trip. Play/pause is
# a self-managed setInterval (not 3Dmol's animate(), so manual stepping and play
# never fight). Tokens are substituted in :func:`_frame_stepper_controls`.
_STEPPER_JS = """
(function(){
  var UID="__UID__", N=__N__, IV=__IV__, LOOP=__LOOP__;
  var AB_START=__AB_START__, AB_OTHER=__AB_OTHER__;
  __EXTRA__
  function g(p){return document.getElementById(p+UID);}
  var slider=g("st_slider_"), lbl=g("st_lbl_"), prevB=g("st_prev_"),
      nextB=g("st_next_"), playB=g("st_play_"), abB=g("st_ab_");
  var cur=__START__, timer=null;
  window["__quantuiStepCur_"+UID]=cur;
  function vw(){return window["viewer_"+UID];}
  function label(i){ __LABEL_BODY__ }
  function draw(i){
    i=Math.max(0,Math.min(N-1,i)); cur=i;
    window["__quantuiStepCur_"+UID]=i;
    var v=vw();
    if(v){ try{ var p=v.setFrame(i);
      if(p&&p.then){ p.then(function(){v.render();}); } else { v.render(); }
    }catch(e){ try{ v.render(); }catch(_){} } }
    if(slider) slider.value=i;
    if(lbl) lbl.innerHTML=label(i);
    if(prevB) prevB.disabled=(i<=0);
    if(nextB) nextB.disabled=(i>=N-1);
    if(abB) abB.innerHTML=(i===0)?AB_START:AB_OTHER;
  }
  function stop(){ if(timer){clearInterval(timer);timer=null;}
    if(playB) playB.innerHTML="\\u25b6 Play"; }
  function play(){ if(N<=1) return;
    if(cur>=N-1) draw(0);  // at the end → replay from the first frame
    if(playB) playB.innerHTML="\\u23f8 Pause";
    timer=setInterval(function(){
      if(cur>=N-1){ if(LOOP){ draw(0); return; } stop(); return; }
      draw(cur+1);
    }, IV); }
  if(prevB) prevB.onclick=function(){stop();draw(cur-1);};
  if(nextB) nextB.onclick=function(){stop();draw(cur+1);};
  if(playB) playB.onclick=function(){ timer?stop():play(); };
  if(abB)   abB.onclick  =function(){ stop();draw(cur===0?N-1:0); };
  if(slider)slider.oninput=function(){ stop();draw(parseInt(slider.value,10)); };
  window["__quantuiTrajGoTo_"+UID]=function(i){ stop(); draw(i); };
  __GOTO_GLOBAL__
  var t=0, poll=setInterval(function(){ t++;
    if(vw()){ clearInterval(poll); draw(cur); }
    else if(t>200){ clearInterval(poll);
      // With the workspace on, the viewer may be in the pane later (or not
      // on the page at all while the pane shows the structure): only a
      // viewer that is on the page and never loaded is a failure.
      if(lbl && document.getElementById("3dmolviewer_"+UID))
        lbl.innerHTML="3D viewer failed to load"; }
  },50);
})();
"""

# The viewer half of a stepper split between the pane and its panel
# (``app_pane_views``): the pane's viewer is re-created whenever it moves, so on
# (re)load it shows the frame the panel's stepper is on.
_STEPPER_VIEWER_SYNC_JS = """
(function(){
  var UID="__UID__", START=__START__;
  var t=0, poll=setInterval(function(){ t++;
    var v=window["viewer_"+UID];
    if(v){ clearInterval(poll);
      var c=window["__quantuiStepCur_"+UID]; if(c==null) c=START;
      try{ var p=v.setFrame(c);
        if(p&&p.then){ p.then(function(){v.render();}); } else { v.render(); }
      }catch(e){}
    } else if(t>200){ clearInterval(poll); }
  },50);
})();
"""


class ViewerParts(NamedTuple):
    """A stepper viewer as one fragment, or split for the workspace pane.

    ``combined`` is the classic framed viewer with its controls inside (the
    single-column layout and exports). With the workspace on, ``viewer`` goes
    to the pane and ``controls`` (prev/play/next, slider, frame label) stay
    in the panel; the two halves talk through page globals keyed by the
    viewer id, so stepping in the panel drives the pane with no kernel round
    trip.
    """

    combined: str
    viewer: str
    controls: str


def _split_viewer_parts(
    view_html: str, controls: str, *, width: int, uid: Optional[str], start: int
) -> ViewerParts:
    combined = _theme.frame_viewer_html(view_html, width=width, controls=controls)
    if not controls or uid is None:
        return ViewerParts(combined, combined, "")
    sync = _STEPPER_VIEWER_SYNC_JS.replace("__UID__", uid).replace(
        "__START__", str(int(start))
    )
    viewer = _theme.frame_viewer_html(
        view_html + f"<script>{sync}</script>", width=width
    )
    panel = f'<div style="width:{width}px;max-width:100%">{controls}</div>'
    return ViewerParts(combined, viewer, panel)


def _frame_stepper_controls(
    uid: str,
    n: int,
    interval_ms: int,
    *,
    label_js: str,
    initial_label: str,
    loop: bool,
    ab_at_start: str | None = None,
    ab_other: str | None = None,
    scrub_title: str = "Scrub frames",
    start_index: int | None = None,
    extra_decls: str = "",
    register_goto: bool = False,
) -> str:
    """Build in-HTML stepper controls (prev/play/next, scrub slider, optional
    A/B flip, live label) for a single multi-frame py3Dmol viewer.

    Element ids are namespaced with the viewer's ``uid`` so multiple viewers on
    one page never collide. The script polls for the global ``viewer_<uid>``
    (py3Dmol creates it after the async 3Dmol.js load resolves) before wiring up.

    ``label_js`` is the JS body of ``function label(i){…}`` returning the label
    HTML for frame ``i``; ``extra_decls`` is JS injected at the top of the IIFE
    (e.g. per-frame energy arrays). ``loop`` makes Play cycle forever, else it
    runs once and stops on the last frame.

    ``register_goto`` also publishes the stepper as the unqualified
    ``window.__quantuiTrajGoTo`` that a PES-plot click calls. Only the
    trajectory panel's viewer sets it: when every stepper did, the click drove
    whichever was built last (a reorg or pre-opt preview, say) (audit VIZ-8).
    """

    btn = _STEPPER_BTN_STYLE
    start = (n - 1) if start_index is None else start_index
    ab_html = ""
    if ab_at_start is not None:
        ab_html = (
            f'<button id="st_ab_{uid}" type="button" '
            'title="Jump between the first and last frame" '
            # start index is the last frame, so the button initially offers the
            # "other" (first-frame) action.
            f'style="{btn}">{ab_other}</button>'
        )
    bar = (
        '<div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;'
        'margin:4px 0 2px;font-size:13px;">'
        f'<button id="st_prev_{uid}" type="button" title="Previous frame" '
        f'style="{btn}">&#9664;</button>'
        f'<button id="st_play_{uid}" type="button" '
        f'style="{btn}">&#9654; Play</button>'
        f'<button id="st_next_{uid}" type="button" title="Next frame" '
        f'style="{btn}">&#9654;</button>'
        f'<input id="st_slider_{uid}" class="quantui-range" type="range" min="0" max="{n - 1}" '
        f'value="{start}" step="1" title="{scrub_title}" '
        'style="flex:1;min-width:110px;vertical-align:middle;">'
        f"{ab_html}"
        "</div>"
        f'<div id="st_lbl_{uid}" '
        'style="font-size:12px;color:var(--q-text-secondary,#64748b);margin:0 0 4px 2px;">'
        f"{initial_label}</div>"
    )
    js = (
        _STEPPER_JS.replace("__UID__", uid)
        .replace("__N__", str(n))
        .replace("__IV__", str(interval_ms))
        .replace("__LOOP__", "1" if loop else "0")
        .replace("__START__", str(start))
        .replace("__AB_START__", _script_json(ab_at_start or ""))
        .replace("__AB_OTHER__", _script_json(ab_other or ""))
        .replace("__EXTRA__", extra_decls)
        .replace("__LABEL_BODY__", label_js)
        .replace(
            "__GOTO_GLOBAL__",
            (
                'window.__quantuiTrajGoTo=window["__quantuiTrajGoTo_"+UID];'
                if register_goto
                else ""
            ),
        )
    )
    return bar + f"<script>{js}</script>"


def build_reorg_geometry_viewer_html(
    geometries: list[dict],
    *,
    bgcolor: str = "white",
    width: int = 560,
    height: int = 420,
    capture_class: str = "",
) -> str:
    """Step through the DISTINCT geometries behind a Marcus 4-point run.

    ``geometries`` is ``[{"label", "atoms", "coordinates", "note"}, ...]``.

    Not four steps. The scheme evaluates four energies on **two** geometries per
    channel (three across both channels) — E_ion(R_neutral) shares its geometry
    with E_neutral(R_neutral), and likewise for R_ion. A four-step control would
    show each geometry twice and invite the reading that all four differ, which
    is why each step is labelled by geometry with the energies computed on it
    listed underneath.

    Deliberately NOT animated (user request): λ is a comparison between two
    states, not a trajectory through them, and looping would imply a path that
    was never computed. Built on ``_frame_stepper_controls`` so the camera
    behaviour, offline loading and control styling match the trajectory viewer
    rather than being reinvented.

    ``capture_class`` wires a "Save PNG" button, mirroring
    the isosurface viewer's capture bridge but with a uid-scoped
    capture function — see ``_GENERIC_CAPTURE_JS``. Empty omits the button.

    :func:`build_reorg_geometry_viewer_parts` is the same viewer split into a
    pane half and a panel half (the workspace layout).
    """
    if not geometries:
        return '<p style="color:var(--q-text-secondary,#555);padding:8px">No geometries available.</p>'
    view_html, controls, _uid = _reorg_geometry_viewer_core(
        geometries,
        bgcolor=bgcolor,
        width=width,
        height=height,
        capture_class=capture_class,
    )
    return _theme.frame_viewer_html(view_html, width=width, controls=controls)


def build_reorg_geometry_viewer_parts(
    geometries: list[dict],
    *,
    bgcolor: str = "white",
    width: int = 560,
    height: int = 420,
    capture_class: str = "",
) -> ViewerParts:
    """:func:`build_reorg_geometry_viewer_html`, also split for the pane."""
    if not geometries:
        empty = build_reorg_geometry_viewer_html(geometries)
        return ViewerParts(empty, empty, "")
    view_html, controls, uid = _reorg_geometry_viewer_core(
        geometries,
        bgcolor=bgcolor,
        width=width,
        height=height,
        capture_class=capture_class,
    )
    return _split_viewer_parts(view_html, controls, width=width, uid=uid, start=0)


def _reorg_geometry_viewer_core(
    geometries: list[dict],
    *,
    bgcolor: str,
    width: int,
    height: int,
    capture_class: str,
) -> tuple[str, str, Optional[str]]:
    """(viewer HTML, stepper controls or "", viewer id); *geometries* non-empty."""
    import re

    from quantui.viz_assets import make_view

    blocks = []
    for g in geometries:
        atoms, coords = g["atoms"], g["coordinates"]
        lines = [str(len(atoms)), g.get("label", "")]
        for sym, xyz in zip(atoms, coords):
            lines.append(f"{sym} {xyz[0]:.6f} {xyz[1]:.6f} {xyz[2]:.6f}")
        blocks.append("\n".join(lines))

    view = make_view(width=width, height=height)
    view.addModelsAsFrames("\n".join(blocks) + "\n", "xyz")
    view.setStyle({"stick": {}, "sphere": {"scale": 0.3}})
    view.setBackgroundColor(bgcolor)
    view.zoomTo()
    orient_view(view, geometries[0]["coordinates"])
    fit_zoom(view, geometries[0]["coordinates"])
    view_html = view._make_html()

    m = re.search(r"3dmolviewer_(\w+)", view_html)
    if m is None:
        return view_html, "", None
    uid = m.group(1)

    slugs = _script_json(
        [
            g.get("label", f"geometry_{i + 1}").split(" — ")[0]
            for i, g in enumerate(geometries)
        ]
    )

    if capture_class:
        capture_fn = f"__quantuiReorgCapture_{uid}"
        capture_js = (
            _GENERIC_CAPTURE_JS.replace("__UID__", uid)
            .replace("__CAPFN__", capture_fn)
            .replace("__BG__", _script_json(bgcolor))
        )
        bridge_js = (
            _REORG_PNG_BRIDGE_JS.replace("__UID__", uid)
            .replace("__CLS__", capture_class)
            .replace("__SLUGS__", slugs)
            .replace("__CAPFN__", capture_fn)
        )
        btn_style = _STEPPER_BTN_STYLE
        view_html = (
            view_html
            + f"<script>{capture_js}</script>"
            + f'<div style="margin:4px 0 2px;padding:0 8px 6px;font-size:13px;">'
            f'<button id="orb_png_{uid}" type="button" '
            f'title="Save this geometry view as a PNG" '
            f'style="{btn_style}">\u2b07 Save PNG</button>'
            f"</div><script>{bridge_js}</script>"
        )

    if len(geometries) < 2:
        return view_html, "", uid

    labels = _script_json(
        [g.get("label", f"Geometry {i + 1}") for i, g in enumerate(geometries)]
    )
    notes = _script_json([g.get("note", "") for g in geometries])
    controls = _frame_stepper_controls(
        uid,
        len(geometries),
        1000,  # unused: loop=False and Play is not the point here
        label_js=(
            'var s="<b>"+LBL[i]+"</b>";'
            'if(NOTE[i]) s+="<br><span style=\'color:var(--q-text-secondary,#555)\'>"+NOTE[i]+"</span>";'
            "return s;"
        ),
        initial_label=geometries[0].get("label", "Geometry 1"),
        loop=False,
        ab_at_start="⇄ Compare first/last",
        ab_other="⇄ Back to first",
        scrub_title="Step between geometries",
        start_index=0,
        extra_decls=f"var LBL={labels}; var NOTE={notes};",
    )
    return view_html, controls, uid


def build_reorg_overlay_html(
    reference: dict,
    other: dict,
    *,
    bgcolor: str = "white",
    width: int = 560,
    height: int = 420,
    exaggerate: float = 1.0,
) -> str:
    """Both geometries superimposed, with displacement arrows.

    First attempt drew two full ball-and-stick models in solid colours. For a
    molecule whose geometries nearly coincide — which is most of them, since λ
    is usually a small relaxation — that produces two interpenetrating solids
    and no legible answer to "what moved". Reported 2026-08-05.

    So the visual hierarchy now matches the question:

    - the **reference** is a thin grey wireframe — context, not content;
    - the **relaxed** geometry is a thin coloured wireframe;
    - **arrows** run from each reference atom to its relaxed position, and they
      are the actual signal. An arrow has direction and length, which is what a
      displacement is; two overlapping blobs have neither.

    ``exaggerate`` scales the arrows (not the structures) for relaxations too
    small to see at 1:1 — the same convention as vibrational-mode arrows. The
    structures always show true positions, so nothing displayed is fictional;
    only the arrows are amplified, and the legend says by how much.

    No alignment is performed. Both geometries came from optimizations seeded
    from the same structure with the same atom ordering, so the displacement is
    physical; superimposing (Kabsch) would rotate away part of what λ measures.
    """
    import re

    from quantui.viz_assets import make_view

    def _xyz(g: dict) -> str:
        lines = [str(len(g["atoms"])), g.get("label", "")]
        for sym, c in zip(g["atoms"], g["coordinates"]):
            lines.append(f"{sym} {c[0]:.6f} {c[1]:.6f} {c[2]:.6f}")
        return "\n".join(lines) + "\n"

    view = make_view(width=width, height=height)
    # Thin lines, not spheres and thick sticks: the structures are here to give
    # the arrows something to hang on, and bulk is exactly what obscured them.
    view.addModel(_xyz(reference), "xyz")
    view.setStyle({"model": 0}, {"stick": {"radius": 0.05, "color": "#94a3b8"}})
    view.addModel(_xyz(other), "xyz")
    view.setStyle({"model": 1}, {"stick": {"radius": 0.05, "color": "#2166ac"}})

    ref_c = reference["coordinates"]
    oth_c = other["coordinates"]
    n_drawn = 0
    max_d = 0.0
    if len(ref_c) == len(oth_c):
        for a, b in zip(ref_c, oth_c):
            d = sum((float(b[i]) - float(a[i])) ** 2 for i in range(3)) ** 0.5
            max_d = max(max_d, d)
            # Skip atoms that did not move: a zero-length arrow renders as a
            # dot and reads as noise.
            if d < 1e-4:
                continue
            tip = [
                float(a[i]) + (float(b[i]) - float(a[i])) * exaggerate for i in range(3)
            ]
            view.addArrow(
                {
                    "start": {"x": float(a[0]), "y": float(a[1]), "z": float(a[2])},
                    "end": {"x": tip[0], "y": tip[1], "z": tip[2]},
                    "radius": 0.06,
                    "radiusRatio": 2.5,
                    "mid": 0.75,
                    "color": "#b2182b",
                }
            )
            n_drawn += 1

    view.setBackgroundColor(bgcolor)
    view.zoomTo()
    orient_view(view, ref_c)
    fit_zoom(view, ref_c)
    # py3Dmol has no type stubs (ignore_missing_imports); _make_html()
    # genuinely returns str.
    view_html = cast(str, view._make_html())
    if re.search(r"3dmolviewer_(\w+)", view_html) is None:
        return view_html

    scale_note = (
        "" if exaggerate == 1.0 else f" &mdash; arrows scaled &times;{exaggerate:g}"
    )
    moved = (
        "no atom moved measurably"
        if n_drawn == 0
        else f"largest shift {max_d:.3f} &Aring;"
    )
    legend = (
        '<div style="margin:4px 0 2px;font-size:12px;padding:0 2px;line-height:1.5">'
        '<span style="color:var(--q-text-muted,#94a3b8);font-weight:700">&#9473;</span> '
        f'{reference.get("label", "reference").split(" — ")[0]}'
        '&ensp;<span style="color:#2166ac;font-weight:700">&#9473;</span> '
        f'{other.get("label", "other").split(" — ")[0]}'
        '&ensp;<span style="color:#b2182b;font-weight:700">&#10230;</span> '
        f"displacement ({moved}){scale_note}"
        '<br><span style="color:var(--q-text-secondary,#555)">Shown as computed, not superimposed &mdash; '
        "the displacement is the quantity of interest.</span>"
        "</div>"
    )
    return _theme.frame_viewer_html(view_html, width=width, controls=legend)


def _preopt_controls_html(uid: str, n: int, interval_ms: int) -> str:
    """Stepper controls for the pre-opt preview (input → relaxed)."""
    label_js = (
        'if(i===0) return "Frame 1/"+N+" \\u2022 Input (your geometry)";'
        'if(i===N-1) return "Frame "+N+"/"+N+" \\u2022 Relaxed (final)";'
        'return "Frame "+(i+1)+"/"+N+" \\u2022 relaxing\\u2026";'
    )
    return _frame_stepper_controls(
        uid,
        n,
        interval_ms,
        label_js=label_js,
        initial_label=f"Frame {n}/{n} &bull; Relaxed (final)",
        loop=False,  # one-shot: stop on the relaxed frame (no lingering "relaxing…")
        ab_at_start="⇄ Show relaxed",
        ab_other="⇄ Show input",
        scrub_title="Scrub the relaxation",
    )


def build_preopt_preview_html(
    atoms: list[str],
    frames: list[list[list[float]]],
    *,
    bgcolor: str = "white",
    fps: int = 8,
) -> str:
    """Build an interactive py3Dmol view of a classical pre-opt relaxation.

    ``frames`` is a list of per-iteration coordinate snapshots (from
    ``preopt.preoptimize_with_trajectory``); ``atoms`` is the element list.
    Returns self-contained, offline-safe HTML (3Dmol.js loaded from the vendored
    bundle via ``make_view``). All frames are loaded client-side via
    ``addModelsAsFrames``, and a stepper UI (prev/next, play/pause, scrub
    slider, and an input&hairsp;&#8644;&hairsp;relaxed A/B flip) drives
    ``viewer.setFrame`` so the user can compare geometries without re-rendering.
    A single-frame trajectory (no relaxation / FF fallback) renders as a static
    structure with no controls. Used by the interactive "Preview
    pre-optimization" flow.
    """
    import re

    from quantui.viz_assets import make_view

    n = len(atoms)
    lines: list[str] = []
    for coords in frames:
        lines.append(str(n))
        lines.append("preopt")
        for sym, xyz in zip(atoms, coords):
            lines.append(f"{sym} {xyz[0]:.6f} {xyz[1]:.6f} {xyz[2]:.6f}")
    xyz_string = "\n".join(lines) + "\n"

    width = 460
    view = make_view(width=width, height=290)
    view.addModelsAsFrames(xyz_string, "xyz")
    view.setStyle({"stick": {}, "sphere": {"scale": 0.3}})
    view.setBackgroundColor(bgcolor)
    view.zoomTo()
    orient_view(view, frames[0])
    fit_zoom(view, frames[0])
    view_html = view._make_html()

    n_frames = len(frames)
    # Single frame (FF no-op / RDKit absent): nothing to step through.
    if n_frames <= 1:
        return _theme.frame_viewer_html(view_html, width=width)

    m = re.search(r"3dmolviewer_(\w+)", view_html)
    if m is None:
        # Couldn't find the viewer id to wire controls to — fall back to a
        # plain auto-loop animation so the relaxation is still visible.
        interval_ms = max(1, int(round(1000.0 / max(1, fps))))
        view.animate({"loop": "forward", "interval": interval_ms, "reps": 0})
        return _theme.frame_viewer_html(view._make_html(), width=width)

    interval_ms = max(1, int(round(1000.0 / max(1, fps))))
    controls = _preopt_controls_html(m.group(1), n_frames, interval_ms)
    return _theme.frame_viewer_html(view_html, width=width, controls=controls)


def build_trajectory_viewer_html(
    xyzblocks: list[str],
    *,
    formula: str = "",
    energies: list[float] | None = None,
    rel_e: list[float] | None = None,
    bgcolor: str = "white",
    width: int = 460,
    height: int = 340,
    fps: int = 8,
    capture_class: str = "",
) -> str:
    """Build an interactive py3Dmol view of a geometry-optimization trajectory.

    Loads every step as a frame of ONE viewer (``addModelsAsFrames``) and wires
    an in-HTML stepper (prev/next, play/pause, scrub slider, start↔final flip,
    per-step energy label) that navigates with ``viewer.setFrame`` — so the
    camera stays put across steps and there is no per-frame HTML rebuild
    (the previous carousel rebuilt a fresh viewer each step, resetting the
    rotation/zoom and flickering). Offline-safe via the vendored 3Dmol loader
    (``make_view``). ``energies`` (Hartree) and ``rel_e`` (kcal/mol) are optional
    per-step annotations; a <2-frame trajectory renders as a static structure.

    ``capture_class`` wires a "Save PNG" button, the same
    bridge as the reorg-geometry viewer (``_GENERIC_CAPTURE_JS`` reads off
    ``window["viewer_"+UID]``, which 3Dmol.js sets regardless of what is
    displayed in it — nothing trajectory-specific needed). Empty omits the
    button.

    :func:`build_trajectory_viewer_parts` is the same viewer split into a
    pane half and a panel half (the workspace layout).
    """
    view_html, controls, _uid, _start = _trajectory_viewer_core(
        xyzblocks,
        formula=formula,
        energies=energies,
        rel_e=rel_e,
        bgcolor=bgcolor,
        width=width,
        height=height,
        fps=fps,
        capture_class=capture_class,
    )
    return _theme.frame_viewer_html(view_html, width=width, controls=controls)


def build_trajectory_viewer_parts(
    xyzblocks: list[str],
    *,
    formula: str = "",
    energies: list[float] | None = None,
    rel_e: list[float] | None = None,
    bgcolor: str = "white",
    width: int = 460,
    height: int = 340,
    fps: int = 8,
    capture_class: str = "",
    start_index: int | None = None,
) -> ViewerParts:
    """:func:`build_trajectory_viewer_html`, also split for the pane.

    ``start_index`` opens the stepper on that frame (default: the last), e.g.
    the scan point a PES-plot click asked for before the viewer existed.
    """
    view_html, controls, uid, start = _trajectory_viewer_core(
        xyzblocks,
        formula=formula,
        energies=energies,
        rel_e=rel_e,
        bgcolor=bgcolor,
        width=width,
        height=height,
        fps=fps,
        capture_class=capture_class,
        start_index=start_index,
    )
    return _split_viewer_parts(view_html, controls, width=width, uid=uid, start=start)


def _trajectory_viewer_core(
    xyzblocks: list[str],
    *,
    formula: str,
    energies: list[float] | None,
    rel_e: list[float] | None,
    bgcolor: str,
    width: int,
    height: int,
    fps: int,
    capture_class: str,
    start_index: int | None = None,
) -> tuple[str, str, Optional[str], int]:
    """(viewer HTML, stepper controls or "", viewer id, first frame)."""
    import re

    from quantui.viz_assets import make_view

    n = len(xyzblocks)
    xyz_string = "\n".join(b.rstrip("\n") for b in xyzblocks) + "\n"

    view = make_view(width=width, height=height)
    view.addModelsAsFrames(xyz_string, "xyz")
    view.setStyle({"stick": {}, "sphere": {"scale": 0.3}})
    view.setBackgroundColor(bgcolor)
    view.zoomTo()
    orient_view(view, _xyz_block_coords(xyzblocks[0]))
    fit_zoom(view, _xyz_block_coords(xyzblocks[0]))
    view_html = view._make_html()

    m = re.search(r"3dmolviewer_(\w+)", view_html)
    uid = m.group(1) if m is not None else None

    if uid is not None and capture_class:
        capture_fn = f"__quantuiTrajCapture_{uid}"
        capture_js = (
            _GENERIC_CAPTURE_JS.replace("__UID__", uid)
            .replace("__CAPFN__", capture_fn)
            .replace("__BG__", _script_json(bgcolor))
        )
        view_html = (
            view_html
            + f"<script>{capture_js}</script>"
            + _png_capture_controls(uid, capture_class, capture_fn=capture_fn)
        )

    start = n - 1
    if start_index is not None:
        start = max(0, min(n - 1, int(start_index)))
    if n <= 1 or uid is None:
        # n<=1: static structure, no stepper needed. uid is None: can't wire
        # controls without the viewer id either way.
        return view_html, "", uid, start

    interval_ms = max(1, int(round(1000.0 / max(1, fps))))
    eabs = _script_json([float(e) for e in energies]) if energies else "null"
    erel = _script_json([float(e) for e in rel_e]) if rel_e else "null"
    fjs = _script_json(formula or "")
    label_js = (
        'var s="Step "+i+" / "+(N-1);'
        f'if({fjs}) s+=" \\u00b7 "+{fjs};'
        'if(EABS&&EABS[i]!=null) s+=" \\u00b7 E = "+EABS[i].toFixed(8)+" Ha";'
        "if(EREL&&EREL[i]!=null) s+="
        '" \\u00b7 \\u0394E = "+(EREL[i]>=0?"+":"")+EREL[i].toFixed(3)+" kcal/mol";'
        "return s;"
    )
    controls = _frame_stepper_controls(
        uid,
        n,
        interval_ms,
        label_js=label_js,
        initial_label=f"Step {start} / {n - 1}",
        loop=True,  # optimization animation: loop continuously
        ab_at_start="⇄ Final geometry",
        ab_other="⇄ First step (input)",
        scrub_title="Scrub the optimization steps",
        start_index=start,
        extra_decls=f"var EABS={eabs}; var EREL={erel};",
        register_goto=True,  # the PES plot's click target
    )
    return view_html, controls, uid, start


# Single-viewer vibrational animation. ONE py3Dmol viewer holds every mode; the
# per-mode oscillation frames are computed client-side from the embedded
# displacement vectors (tiny: n_atoms×3 per mode) on demand, and a mode switch
# calls ``window.__quantuiVibSetMode`` to swap frames on the SAME viewer instance
# — so the camera (rotation/zoom) is preserved exactly across modes, with no
# rebuild/flash. ``fit`` is true only for the initial mode (zoom-to-fit); switches
# never re-fit. Replaces the old per-mode rebuild + fragile getView/setView hook.
_VIB_VIEWER_JS = """
(function(){
  var UID="__UID__";
  var SYM=__SYM__, BASE=__BASE__, DISPL=__DISPL__;
  var NAT=__NAT__, NF=__NF__, AMP=__AMP__, IV=__IV__, BG=__BG__, INIT=__INIT__;
  var ARROWS=__ARROWS__, CUR=INIT, arrowShapes=[];
  function vw(){ return window["viewer_"+UID]; }
  // Static displacement arrows, drawn as fixed 3Dmol
  // shapes, so they stay put while the frames animate. Length follows the
  // animation amplitude; atoms that barely move get no arrow.
  function drawArrows(v, m){
    for(var i=0;i<arrowShapes.length;i++){ try{ v.removeShape(arrowShapes[i]); }catch(e){} }
    arrowShapes=[];
    if(!ARROWS) return;
    var d=DISPL[m]; if(!d) return;
    var norms=[], maxn=0;
    for(var a=0;a<NAT;a++){
      var n=Math.sqrt(d[a][0]*d[a][0]+d[a][1]*d[a][1]+d[a][2]*d[a][2]);
      norms.push(n); if(n>maxn) maxn=n;
    }
    var s=2.5*AMP;
    for(var a=0;a<NAT;a++){
      if(norms[a] < 0.08*maxn) continue;
      var b=BASE[a];
      arrowShapes.push(v.addArrow({
        start:{x:b[0], y:b[1], z:b[2]},
        end:{x:b[0]+s*d[a][0], y:b[1]+s*d[a][1], z:b[2]+s*d[a][2]},
        radius:0.06, radiusRatio:2.0, mid:0.72, color:"#059669"}));
    }
  }
  function frames(m){
    var d=DISPL[m]; if(!d) return null;
    var out="";
    for(var f=0; f<NF; f++){
      var ph=Math.sin(2*Math.PI*f/NF);
      out += NAT+"\\nmode "+m+"\\n";
      for(var a=0; a<NAT; a++){
        out += SYM[a]+" "+(BASE[a][0]+AMP*ph*d[a][0]).toFixed(5)+" "+
               (BASE[a][1]+AMP*ph*d[a][1]).toFixed(5)+" "+
               (BASE[a][2]+AMP*ph*d[a][2]).toFixed(5)+"\\n";
      }
    }
    return out;
  }
  window.__quantuiVibSetMode=function(m, fit){
    var v=vw(); if(!v) return false;
    var xyz=frames(m); if(xyz===null) return false;
    try{
      // stopAnimate FIRST: setMode may be called more than once for the same
      // viewer (initial render + the dropdown observer + each mode switch).
      // Without stopping the running loop, animate() stacks additional loops,
      // advancing frames several times per tick — glitchy, too-fast playback
      // that ignores the fps interval. Stopping guarantees exactly one loop.
      if(v.stopAnimate) v.stopAnimate();
      v.removeAllModels();
      v.addModelsAsFrames(xyz,"xyz");
      v.setStyle({"stick":{},"sphere":{"scale":0.3}});
      CUR=m;
      drawArrows(v, m);
      v.setBackgroundColor(BG);
      if(fit){ v.zoomTo(); __ORIENT__ }   // fit + face the camera on the first mode only
      v.animate({"loop":"forward","interval":IV,"reps":0});
      v.render();
    }catch(e){ return false; }
    return true;
  };
  // Live framerate change (custom fps setting): update the interval and restart
  // the loop on the current frames — no rebuild, so the camera is preserved.
  window.__quantuiVibSetFps=function(fps){
    IV=Math.max(1,Math.round(1000/Math.max(1,fps)));
    var v=vw(); if(!v) return;
    try{ if(v.stopAnimate) v.stopAnimate();
      v.animate({"loop":"forward","interval":IV,"reps":0}); v.render();
    }catch(e){}
  };
  // Live amplitude / arrows (camera preserved: same viewer, new frames).
  window.__quantuiVibSetAmp=function(a){
    AMP=Math.max(0.01, +a); return window.__quantuiVibSetMode(CUR, false);
  };
  window.__quantuiVibSetArrows=function(on){
    ARROWS=!!on; var v=vw(); if(!v) return false;
    drawArrows(v, CUR); v.render(); return true;
  };
  var t=0, poll=setInterval(function(){ t++;
    if(vw()){ clearInterval(poll); window.__quantuiVibSetMode(INIT, true); }
    else if(t>200){ clearInterval(poll); }
  },50);
})();
"""


def build_vib_viewer_html(
    molecule: Any,
    freq_result: Any,
    mode_numbers: list[int],
    initial_mode: int,
    *,
    amplitude: float = 0.4,
    n_frames: int = 24,
    fps: int = 10,
    bgcolor: str = "white",
    width: int = 460,
    height: int = 420,
    capture_class: str = "",
    arrows: bool = False,
) -> str:
    """Build a single py3Dmol viewer that holds every vibrational mode.

    All modes share ONE viewer instance; oscillation frames are generated
    client-side from the embedded per-mode displacement vectors, and switching
    modes (``window.__quantuiVibSetMode``) swaps frames on that same viewer so
    the camera is preserved across modes. Offline-safe via the vendored 3Dmol
    loader (``make_view``). Raises if displacements are missing/misshaped so the
    caller can fall back to the legacy per-mode renderer.

    ``capture_class`` wires a "Save PNG" button, the same
    viewer-agnostic bridge as the trajectory/reorg viewers (``_GENERIC_CAPTURE_JS``
    reads ``window["viewer_"+UID]`` directly, so it works whether or not the
    viewer has finished loading its initial mode by the time the button
    renders — capture just reads whatever is on screen when clicked). Empty
    omits the button. Deliberately not offered on the legacy per-mode
    plotlymol3d fallback (``_render_vib_mode_plotlymol``) — that backend has no
    equivalent client-side capture global, same reasoning as the main molecule
    viewer.
    """
    import re

    import numpy as np

    from quantui.viz_assets import make_view

    displacements = getattr(freq_result, "displacements", None)
    if not displacements:
        raise ValueError("freq_result has no displacements for single-viewer vib")

    atoms = list(molecule.atoms)
    base = np.asarray(molecule.coordinates, dtype=float)
    n_atoms = len(atoms)
    displ_map: dict[int, list] = {}
    for m in mode_numbers:
        d = np.asarray(displacements[m - 1], dtype=float)
        if d.shape != base.shape:
            raise ValueError(
                f"mode {m} displacement shape {d.shape} != coords {base.shape}"
            )
        displ_map[int(m)] = d.tolist()

    view = make_view(width=width, height=height)
    view.setBackgroundColor(bgcolor)
    view_html = view._make_html()  # empty viewer; JS populates the initial mode
    m_uid = re.search(r"3dmolviewer_(\w+)", view_html)
    if m_uid is None:
        raise ValueError("could not find py3Dmol viewer id")

    uid = m_uid.group(1)
    interval_ms = max(1, int(round(1000.0 / max(1, fps))))
    js = (
        _VIB_VIEWER_JS.replace("__UID__", uid)
        .replace("__SYM__", _script_json(atoms))
        .replace("__BASE__", _script_json(base.tolist()))
        .replace("__DISPL__", _script_json(displ_map))
        .replace("__NAT__", str(n_atoms))
        .replace("__NF__", str(int(n_frames)))
        .replace("__AMP__", repr(float(amplitude)))
        .replace("__IV__", str(interval_ms))
        .replace("__BG__", _script_json(bgcolor))
        .replace("__INIT__", str(int(initial_mode)))
        .replace("__ARROWS__", "true" if arrows else "false")
        .replace("__ORIENT__", orient_js("v", base) + fit_zoom_js("v", base, pad=2.0))
    )
    body = f"{view_html}<script>{js}</script>"
    if capture_class:
        capture_fn = f"__quantuiVibCapture_{uid}"
        capture_js = (
            _GENERIC_CAPTURE_JS.replace("__UID__", uid)
            .replace("__CAPFN__", capture_fn)
            .replace("__BG__", _script_json(bgcolor))
        )
        body = (
            body
            + f"<script>{capture_js}</script>"
            + _png_capture_controls(uid, capture_class, capture_fn=capture_fn)
        )
    return _theme.frame_viewer_html(body, width=width)


def _vib_single_viewer_supported(app: Any, freq_result: Any) -> bool:
    """True when the single-persistent-viewer vib path applies: py3Dmol backend
    is selected and the result carries per-mode displacement vectors."""
    try:
        from quantui.viz_backend_router import VizBackend as _VB
        from quantui.viz_backend_router import VizTask as _VT

        if app._resolve_backend(_VT.VIB_INTERACTIVE) != _VB.PY3DMOL:
            return False
        return bool(getattr(freq_result, "displacements", None))
    except Exception:
        return False


def _render_vib_single_viewer(
    app: Any,
    freq_result: Any,
    molecule: Any,
    initial_mode: int,
    mode_numbers: list[int],
) -> bool:
    """Build + swap in the single-viewer vib animation. Returns True on success
    (sets ``app._vib_single_viewer_active``); False to fall back to legacy."""
    try:
        viz_settings = getattr(getattr(app, "_user_settings", None), "viz", None)
        fps = max(1, int(getattr(viz_settings, "vib_framerate_fps", 10)))
        bg = _theme.plotly_colors(app.theme_btn.value)["scene_bgcolor"]
        with _viz_render_event(
            app, task="vib_interactive", backend="py3dmol", source="single_viewer"
        ):
            html = build_vib_viewer_html(
                molecule,
                freq_result,
                mode_numbers,
                initial_mode,
                amplitude=vib_amplitude(app),
                fps=fps,
                bgcolor=bg,
                capture_class=_VIB_PNG_INBOX_CLASS,
                arrows=bool(
                    getattr(getattr(app, "_vib_arrows_cb", None), "value", False)
                ),
            )
    except Exception as exc:  # noqa: BLE001 — fall back to the legacy renderer
        try:
            from quantui import calc_log as _clog_sv

            _clog_sv.log_event(
                "vib_single_viewer_fallback", f"{type(exc).__name__}: {exc}"[:200]
            )
        except Exception:
            pass
        app._vib_single_viewer_active = False
        return False
    _swap_vib_output(app, html)
    app._vib_single_viewer_active = True
    return True


def _vib_bridge_set_mode(app: Any, mode_number: int) -> None:
    """Switch the live single-viewer to ``mode_number`` client-side (camera kept).

    Emits a one-shot JS call to ``window.__quantuiVibSetMode`` via a hidden
    bridge Output; retries briefly in case the viewer is still loading."""
    bridge = getattr(app, "_vib_js_bridge", None)
    if bridge is None:
        return
    from IPython.display import Javascript, display

    # %-formatting is deliberate here: the payload is JavaScript, which is dense
    # with braces, so an f-string or .format() would require doubling every one.
    js = (
        "(function(){var n=0;function go(){n++;"  # noqa: UP031 — see above
        "if(window.__quantuiVibSetMode){window.__quantuiVibSetMode(%d,false);}"
        "else if(n<40){setTimeout(go,50);}}go();})();" % int(mode_number)
    )
    try:
        bridge.clear_output(wait=True)
        with bridge:
            display(Javascript(js))
    except Exception:
        pass


def vib_amplitude(app: Any) -> float:
    """Animation amplitude (Å per unit displacement) from the panel slider."""
    try:
        return float(getattr(getattr(app, "_vib_amp_slider", None), "value", 0.4))
    except (TypeError, ValueError):
        return 0.4


def _vib_bridge_call(app: Any, fn: str, arg: str) -> None:
    """One-shot call of ``window.<fn>(<arg>)`` on the live vib viewer."""
    bridge = getattr(app, "_vib_js_bridge", None)
    if bridge is None:
        return
    from IPython.display import Javascript, display

    js = (
        "(function(){var n=0;function go(){n++;"  # noqa: UP031 — JS is brace-dense
        "if(window.%s){window.%s(%s);}"
        "else if(n<40){setTimeout(go,50);}}go();})();" % (fn, fn, arg)
    )
    try:
        bridge.clear_output(wait=True)
        with bridge:
            display(Javascript(js))
    except Exception:
        pass


def on_vib_amplitude_changed(app: Any, change: Any = None) -> None:
    _vib_bridge_call(app, "__quantuiVibSetAmp", repr(vib_amplitude(app)))


def on_vib_arrows_changed(app: Any, change: Any = None) -> None:
    on = bool(getattr(getattr(app, "_vib_arrows_cb", None), "value", False))
    _vib_bridge_call(app, "__quantuiVibSetArrows", "true" if on else "false")


def vib_mode_table_html(freq_result: Any, irreps: Any = None) -> str:
    """Every normal mode with its frequency, IR intensity and Raman activity.

    With *irreps* (:class:`~quantui.symmetry.ModeIrreps`), a symmetry column
    and the molecule's Γvib caption.
    """
    freqs = list(getattr(freq_result, "frequencies_cm1", None) or [])
    ir = list(getattr(freq_result, "ir_intensities", None) or [])
    raman = list(getattr(freq_result, "raman_activities", None) or [])
    if not freqs:
        return ""
    has_ir = len(ir) == len(freqs)
    has_raman = len(raman) == len(freqs)
    has_sym = irreps is not None and len(irreps.labels) == len(freqs)
    cell = "padding:2px 10px;text-align:right"
    sym_cell = "padding:2px 10px;text-align:left"
    head = (
        f'<th style="{cell}">Mode</th><th style="{cell}">ν (cm⁻¹)</th>'
        + (f'<th style="{sym_cell}">Sym.</th>' if has_sym else "")
        + (f'<th style="{cell}">IR (km/mol)</th>' if has_ir else "")
        + (f'<th style="{cell}">Raman (Å⁴/amu)</th>' if has_raman else "")
    )
    rows = []
    for i, f in enumerate(freqs, start=1):
        if abs(f) < 10:
            continue
        nu = f"{abs(f):.1f}i" if f < 0 else f"{f:.1f}"
        style = f' style="color:{_theme.css.ACCENT_ERROR_ALT}"' if f < 0 else ""
        sym = irreps.labels[i - 1] if has_sym else None
        rows.append(
            f"<tr{style}><td style='{cell}'>{i}</td><td style='{cell}'>{nu}</td>"
            + (
                f"<td style='{sym_cell}'>{html_irrep(sym or '')}</td>"
                if has_sym
                else ""
            )
            + (f"<td style='{cell}'>{ir[i - 1]:.1f}</td>" if has_ir else "")
            + (f"<td style='{cell}'>{raman[i - 1]:.2f}</td>" if has_raman else "")
            + "</tr>"
        )
    # Γvib sits above the scrolling table so it is always in view.
    caption = (
        f'<div style="margin:6px 0 0;font-size:12px">{irreps.caption_html()}</div>'
        if has_sym
        else ""
    )
    return (
        caption
        + '<div style="max-height:240px;overflow-y:auto;margin:6px 0;font-size:12px">'
        f'<table style="border-collapse:collapse"><tr>{head}</tr>{"".join(rows)}</table>'
        + (
            "<small>Imaginary modes (ν shown with i) are in red.</small>"
            if any(f <= -10 for f in freqs)
            else ""
        )
        + "</div>"
    )


def show_thermo_box(
    app: Any,
    molecule: Any,
    energy_hartree: Any,
    frequencies_cm1: Any,
    *,
    max_force_ev_per_ang: float | None = None,
    saved_thermo: Any = None,
) -> None:
    """Remember what thermochemistry needs and show it at the current T/P.

    *max_force_ev_per_ang* (D1) puts the not-a-stationary-point warning above
    the table, as on the result card. *saved_thermo* (the result's own
    values, a dict from result.json or a live ``ThermoData``) is what is shown
    when PySCF is not installed (the Viewer) and nothing can be recomputed.
    """
    box = getattr(app, "_thermo_box", None)
    app._thermo_max_force = max_force_ev_per_ang
    app._thermo_saved = _thermo_from_saved(saved_thermo)
    if molecule is None or energy_hartree is None or not frequencies_cm1:
        app._thermo_source = None
        if box is not None:
            box.layout.display = "none"
        return
    app._thermo_source = (molecule, float(energy_hartree), list(frequencies_cm1))
    if box is not None:
        box.layout.display = ""
    # Start from the sigma the result was computed with: the user's own
    # value if they set one (audit SCF-4), else 0 = detect it.
    sigma_w = getattr(app, "_thermo_sigma", None)
    if sigma_w is not None:
        saved = app._thermo_saved
        sigma = (
            getattr(saved, "symmetry_number", None)
            if saved is not None and getattr(saved, "symmetry_overridden", False)
            else None
        )
        sigma_w.value = int(sigma or 0)
    if not _pyscf_available():
        # T and P only change anything when they can be recomputed.
        saved = app._thermo_saved
        for name, attr in (
            ("_thermo_T", "temperature_k"),
            ("_thermo_P", "pressure_atm"),
        ):
            widget = getattr(app, name, None)
            if widget is None:
                continue
            value = getattr(saved, attr, None) if saved is not None else None
            if value is not None:
                widget.value = float(value)
            widget.disabled = True
        if sigma_w is not None:
            sigma_w.disabled = True
    on_thermo_inputs_changed(app)


def _has_saved_frontier_cubes(app: Any) -> bool:
    """True when the current result folder has HOMO/LUMO cubes saved (VW.7)."""
    result_dir = getattr(app, "_last_result_dir", None)
    if not isinstance(result_dir, Path):
        return False
    try:
        from quantui.orbital_visualization import frontier_cube_labels

        return bool(frontier_cube_labels(result_dir))
    except Exception:  # noqa: BLE001 — treat as none saved
        return False


def _pyscf_available() -> bool:
    try:
        from quantui.engines import is_pyscf_available

        return bool(is_pyscf_available())
    except Exception:  # noqa: BLE001 — treat as unavailable
        return False


def _thermo_from_saved(saved: Any) -> Any:
    """result.json ``thermo`` dict (or a live ThermoData) → attribute object."""
    if saved is None:
        return None
    if not isinstance(saved, dict):
        return saved if getattr(saved, "G_hartree", None) is not None else None
    if saved.get("G_hartree") is None or saved.get("H_hartree") is None:
        return None
    from types import SimpleNamespace

    fields = (
        "zpve_hartree",
        "E_thermal_hartree",
        "H_hartree",
        "S_jmol",
        "G_hartree",
        "Cv_jmolk",
        "Cp_jmolk",
        "symmetry_number",
        "symmetry_group",
        "symmetry_group_nearly",
        "symmetry_number_detected",
        "temperature_k",
    )
    ns = SimpleNamespace(**{f: saved.get(f) for f in fields})
    ns.symmetry_overridden = bool(saved.get("symmetry_overridden"))
    ns.pressure_atm = saved.get("pressure_atm") or 1.0
    if ns.temperature_k is None:
        ns.temperature_k = 298.15
    if ns.zpve_hartree is None:
        ns.zpve_hartree = 0.0
    return ns


def _not_minimum_warning(app: Any) -> str:
    from quantui.freq_calc import is_stationary

    max_force = getattr(app, "_thermo_max_force", None)
    if is_stationary(max_force) is not False:
        return ""
    return (
        f'<div style="color:{_theme.css.ACCENT_WARNING};margin:0 0 6px 0">'
        f"&#9888; Not a minimum (max force {max_force:.3f} eV/Å), so these "
        "values aren't meaningful. Optimize the geometry first.</div>"
    )


def on_thermo_inputs_changed(app: Any, change: Any = None) -> None:
    """Recompute thermochemistry at the T/P in the panel (no new calculation)."""
    out = getattr(app, "_thermo_html", None)
    src = getattr(app, "_thermo_source", None)
    if out is None or src is None:
        return
    molecule, energy, freqs = src
    warning = _not_minimum_warning(app)
    if not _pyscf_available():
        saved = getattr(app, "_thermo_saved", None)
        if saved is None:
            out.value = warning + (
                f'<div style="color:{_theme.css.TEXT_MUTED};font-size:12px">'
                "Thermochemistry is computed with PySCF, which this copy of "
                "QuantUI doesn't include, and this result has no saved values."
                "</div>"
            )
            return
        out.value = (
            warning
            + thermo_table_html(saved, energy)
            + f'<div style="color:{_theme.css.TEXT_MUTED};font-size:12px">'
            "Saved with the result. Other temperatures or pressures need "
            "PySCF (the full QuantUI).</div>"
        )
        return
    try:
        temp = float(app._thermo_T.value)
        pres = float(app._thermo_P.value)
        # 0 = detect sigma from the point group; else the user's (SCF-4).
        sigma_w = getattr(app, "_thermo_sigma", None)
        sigma = int(sigma_w.value or 0) if sigma_w is not None else 0
        from quantui.freq_calc import compute_thermochemistry

        td = compute_thermochemistry(
            list(molecule.atoms),
            [list(c) for c in molecule.coordinates],
            energy_hartree=energy,
            frequencies_cm1=freqs,
            charge=int(getattr(molecule, "charge", 0)),
            multiplicity=int(getattr(molecule, "multiplicity", 1)),
            temperature_k=temp,
            pressure_atm=pres,
            symmetry_number=sigma or None,
        )
    except Exception as exc:  # noqa: BLE001 — show, never raise from an input
        out.value = warning + (
            f'<span style="color:{_theme.css.ACCENT_ERROR}">'
            f"Thermochemistry failed: {html.escape(str(exc))}</span>"
        )
        return
    out.value = warning + thermo_table_html(td, energy)


def thermo_table_html(td: Any, energy_hartree: float) -> str:
    """ZPE, U, H, S, G, Cv, Cp, sigma — Hartree and kJ/mol corrections."""
    kj = 2625.4996
    cell = "padding:2px 12px 2px 0"

    def _row(label: str, value: str, note: str = "") -> str:
        return (
            f"<tr><td style='{cell};color:{_theme.css.TEXT_LABEL}'>{label}</td>"
            f"<td style='{cell}'>{value}</td>"
            f"<td style='color:{_theme.css.TEXT_MUTED};font-size:12px'>{note}</td></tr>"
        )

    def _corr(value: float) -> str:
        return f"correction {(value - energy_hartree) * kj:+.2f} kJ/mol"

    rows = [
        _row("Electronic energy E₀", f"{energy_hartree:.6f} Ha"),
        _row(
            "Zero-point energy",
            f"{td.zpve_hartree:.6f} Ha",
            f"{td.zpve_hartree * kj:.2f} kJ/mol",
        ),
    ]
    if td.E_thermal_hartree is not None:
        rows.append(
            _row(
                "Thermal energy U",
                f"{td.E_thermal_hartree:.6f} Ha",
                _corr(td.E_thermal_hartree),
            )
        )
    rows += [
        _row("Enthalpy H", f"{td.H_hartree:.6f} Ha", _corr(td.H_hartree)),
        _row("Entropy S", f"{td.S_jmol:.2f} J/(mol·K)"),
        _row("Gibbs energy G", f"{td.G_hartree:.6f} Ha", _corr(td.G_hartree)),
    ]
    if td.Cv_jmolk is not None:
        rows.append(_row("Heat capacity Cv", f"{td.Cv_jmolk:.2f} J/(mol·K)"))
    if td.Cp_jmolk is not None:
        rows.append(_row("Heat capacity Cp", f"{td.Cp_jmolk:.2f} J/(mol·K)"))
    if td.symmetry_number is not None:
        from quantui.app_formatters import symmetry_number_note

        _sigma_note = symmetry_number_note(
            getattr(td, "symmetry_group", None),
            bool(getattr(td, "symmetry_overridden", False)),
            getattr(td, "symmetry_number_detected", None),
            getattr(td, "symmetry_group_nearly", None),
        )
        rows.append(
            _row("Rotational symmetry number σ", str(td.symmetry_number), _sigma_note)
        )
    return (
        f"<div style='font-size:12px;margin:4px 0'><b>At {td.temperature_k:.2f} K, "
        f"{td.pressure_atm:g} atm</b> (ideal gas, rigid rotor, harmonic "
        "oscillator; imaginary modes excluded)"
        f"<table style='border-collapse:collapse;margin-top:4px'>{''.join(rows)}</table></div>"
    )


def _vib_bridge_set_fps(app: Any, fps: int) -> None:
    """Update the live single-viewer's animation framerate client-side (no
    rebuild, camera preserved) via ``window.__quantuiVibSetFps``."""
    bridge = getattr(app, "_vib_js_bridge", None)
    if bridge is None:
        return
    from IPython.display import Javascript, display

    # %-formatting is deliberate here — same JavaScript brace-density reason as
    # ``_vib_bridge_set_mode`` above.
    js = (
        "(function(){var n=0;function go(){n++;"  # noqa: UP031 — see above
        "if(window.__quantuiVibSetFps){window.__quantuiVibSetFps(%d);}"
        "else if(n<40){setTimeout(go,50);}}go();})();" % int(fps)
    )
    try:
        bridge.clear_output(wait=True)
        with bridge:
            display(Javascript(js))
    except Exception:
        pass


def show_pes_scan_result(app: Any, result: Any) -> bool:
    """Render PES energy profile chart and stash latest PES result."""
    import math

    if int(getattr(result, "dimensions", 1) or 1) == 2:
        from quantui.app_pes2d import show_pes_scan_2d_result

        return show_pes_scan_2d_result(app, result)

    app._last_pes_result = result
    try:
        import plotly.graph_objects as go

        e_rel = result.energies_relative_kcal
        x_vals = result.scan_parameter_values
        energies = result.energies_hartree
        _link = bool(getattr(result, "link_trajectory", True))
        _click_hint = " — click to view geometry" if _link else ""

        valid_x: list = []
        valid_y: list = []
        valid_hover: list = []
        valid_idx: list = []
        fail_x: list = []
        fail_y: list = []
        fail_hover: list = []
        y_top = 0.0
        for i, (x, de, e) in enumerate(zip(x_vals, e_rel, energies)):
            if math.isfinite(de) and math.isfinite(e):
                valid_x.append(x)
                valid_y.append(de)
                valid_idx.append(i)
                y_top = max(y_top, de)
                valid_hover.append(
                    f"{result.scan_coordinate_label}: {x:.4f}<br>"
                    f"ΔE = {de:.3f} kcal/mol<br>"
                    f"E = {e:.8f} Ha<br>"
                    f"Point {i + 1}/{len(x_vals)}{_click_hint}"
                )
            else:
                fail_x.append(x)
                fail_hover.append(
                    f"{result.scan_coordinate_label}: {x:.4f}<br>"
                    f"Point {i + 1}: <b>failed to converge</b>"
                )
        fail_y = [(y_top + 2.0) if valid_y else 0.0] * len(fail_x)

        fig = go.Figure()
        if valid_x:
            fig.add_trace(
                go.Scatter(
                    x=valid_x,
                    y=valid_y,
                    customdata=valid_idx,
                    mode="lines+markers",
                    name="Profile",
                    line=dict(color=_theme.PLOT_DATA_COLORS["blue"], width=2),
                    marker=dict(size=8, color=_theme.PLOT_DATA_COLORS["blue"]),
                    hovertext=valid_hover,
                    hoverinfo="text",
                )
            )
            # A caller can star another point (the TS guess of an
            # interpolated path) instead of the minimum.
            _hl = getattr(result, "highlight_index", None)
            if isinstance(_hl, int) and _hl in valid_idx:
                star_idx = valid_idx.index(_hl)
                star_name = str(getattr(result, "highlight_name", "") or "Selected")
            else:
                star_idx = valid_y.index(min(valid_y))
                star_name = "Minimum energy"
            fig.add_trace(
                go.Scatter(
                    x=[valid_x[star_idx]],
                    y=[valid_y[star_idx]],
                    # Its scan-point index, so a click on the star opens that
                    # point (without it the click fell back to frame 0).
                    customdata=[valid_idx[star_idx]],
                    mode="markers",
                    name=star_name.replace(" energy", ""),
                    # Gold star with a text-coloured outline, so its edge
                    # keeps 3:1 contrast on light and dark palettes.
                    marker=dict(
                        size=14,
                        color="#ca8a04",
                        symbol="star",
                        line=dict(
                            width=1.5,
                            color=app._plotly_theme_colors()["font_color"],
                        ),
                    ),
                    hovertext=[valid_hover[star_idx] + f"<br><b>{star_name}</b>"],
                    hoverinfo="text",
                )
            )
        if fail_x:
            fig.add_trace(
                go.Scatter(
                    x=fail_x,
                    y=fail_y,
                    mode="markers",
                    name="Failed",
                    marker=dict(
                        size=11, color=_theme.PLOT_DATA_COLORS["red"], symbol="x"
                    ),
                    hovertext=fail_hover,
                    hoverinfo="text",
                )
            )

        fig.update_layout(
            xaxis_title=result.scan_coordinate_label,
            yaxis_title="Relative energy / kcal mol⁻¹",
            height=380,
            margin=dict(l=60, r=20, t=30, b=50),
            hovermode="closest",
            showlegend=len(fig.data) > 1,
        )
        app._apply_plotly_theme(fig)
        fig.update_xaxes(showgrid=True)
        fig.update_yaxes(showgrid=True)
        app._last_pes_fig = fig
        plot_html = _plotly_figure_html(
            fig,
            full_html=False,
            config={"responsive": True},
            div_id="quantui-pes-plot",
        )
        link_js = """
<script>
(function(){
  function attach(){
    var gd=document.getElementById("quantui-pes-plot");
    // gd.on exists once Plotly.newPlot has run; the figure may still be
    // waiting for the page's plotly.js bootstrap (quantui.plotly_embed).
    if(!gd || !gd.on){ setTimeout(attach,100); return; }
    gd.on("plotly_click", function(ev){
      if(!ev.points||!ev.points.length) return;
      var pt=ev.points[0];
      // Only markers that carry a scan-point index open a geometry; a
      // failed point has none (its pointIndex is not a scan index).
      if(typeof pt.customdata!=="number") return;
      var i=pt.customdata;
      if(window.__quantuiTrajGoTo){ window.__quantuiTrajGoTo(i); }
      __PANE_PICK__
    });
  }
  attach();
})();
</script>"""
        # With the workspace on, the click also tells the kernel, which shows
        # the point's geometry in the viewer pane (app_pane_views).
        from quantui.app_pane_views import pes_pick_js, set_pes_linked

        link_js = link_js.replace("__PANE_PICK__", pes_pick_js("i"))
        app._set_html_output(app._pes_plot_html, plot_html + (link_js if _link else ""))
        set_pes_linked(app, _link)
    except Exception as exc:  # noqa: BLE001
        app._last_pes_fig = None
        _show_plot_error(
            app, getattr(app, "_pes_plot_html", None), "PES energy profile", exc
        )

    return True


def build_vib_export_html(app: Any, mode_number: int) -> tuple[str, str]:
    """Build a self-contained HTML string for the given vibrational mode.

    **py3Dmol only, as of 2026-08-04** (user decision). This used to prefer
    plotlymol3d on the reasoning that a self-contained Plotly animation with
    embedded controls is the canonical "export quality" artifact. That reasoning
    optimised the wrong thing: the file someone exports should be the animation
    they were just watching. py3Dmol renders the live vibrational viewer, so
    py3Dmol is what gets exported — same frame construction, same amplitude,
    same frame count, same fps as the on-screen viewer.

    Backend resolution stays preference-independent, and is now trivially so:
    ``VizTask.VIB_EXPORT`` is single-backend in the router. The Plotly export
    branch is removed rather than left unreachable, because unlike the Plotly
    isosurface path (kept, tested, one line from being restored) it duplicated
    animation-building logic that would rot silently behind a flag.

    Returns ``(backend_name, html_string)``.

    Raises ``ValueError`` when vib state is missing or py3Dmol is unavailable.
    """
    freq_result = getattr(app, "_last_vib_freq_result", None)
    molecule = getattr(app, "_last_vib_molecule", None)
    if freq_result is None or molecule is None:
        raise ValueError(
            "No vibrational data available — run a Frequency calculation "
            "and open the Vibrational panel first."
        )

    availability = getattr(app, "_viz_availability", None)
    if availability is None:
        raise ValueError("Visualization availability not initialised.")

    # The one and only export path. Mirrors _render_vib_mode_py3dmol's frame
    # construction but emits stand-alone HTML rather than swapping into
    # vib_output, so the file matches what was on screen.
    if availability.py3dmol:
        try:
            import numpy as np
            import py3Dmol  # noqa: F401 — probe; make_view imports it for the export
        except ImportError as exc:
            raise ValueError(f"py3Dmol unavailable for fallback export: {exc}") from exc

        try:
            displ = np.array(freq_result.displacements[mode_number - 1], dtype=float)
        except (AttributeError, IndexError, ValueError, TypeError) as exc:
            raise ValueError(
                f"Could not read displacements for mode {mode_number}: {exc}"
            ) from exc

        atoms = list(molecule.atoms)
        base_coords = np.array(molecule.coordinates, dtype=float)
        if base_coords.shape != displ.shape:
            raise ValueError(
                f"Shape mismatch: base coords {base_coords.shape} vs "
                f"displacements {displ.shape}"
            )

        n_frames = 24
        amplitude = vib_amplitude(app)
        fps = int(
            getattr(
                getattr(app, "_user_settings", None) and app._user_settings.viz,
                "vib_framerate_fps",
                10,
            )
        )
        fps = max(1, fps)
        interval_ms = max(1, int(round(1000.0 / fps)))

        phases = np.sin(np.linspace(0, 2 * np.pi, n_frames, endpoint=False))
        n_atoms = len(atoms)
        xyz_lines: list[str] = []
        for phase in phases:
            coords = base_coords + amplitude * float(phase) * displ
            xyz_lines.append(f"{n_atoms}")
            xyz_lines.append(f"mode {mode_number} phase {float(phase):+.3f}")
            for sym, xyz in zip(atoms, coords):
                xyz_lines.append(f"{sym} {xyz[0]:.6f} {xyz[1]:.6f} {xyz[2]:.6f}")
        xyz_string = "\n".join(xyz_lines) + "\n"

        from quantui.viz_assets import make_view, standalone_html

        view = make_view(width=640, height=520)
        view.addModelsAsFrames(xyz_string, "xyz")
        view.setStyle({"stick": {}, "sphere": {"scale": 0.3}})
        view.setBackgroundColor("white")
        view.zoomTo()
        orient_view(view, base_coords)
        view.animate({"loop": "forward", "interval": interval_ms, "reps": 0})
        # Exported HTML is opened outside the app (no page bootstrap), so embed
        # the offline 3Dmol.js loader inline to make the file self-contained.
        return ("py3dmol", standalone_html(view._make_html()))

    raise ValueError(
        "py3Dmol is unavailable, so the vibrational animation cannot be "
        "exported. py3Dmol is a required QuantUI dependency — reinstall with "
        "pip install --force-reinstall 'py3Dmol>=2,<3'."
    )


# ── Orbital gallery ──────────────────────────────────────────────────────────


def build_gallery_for_app(app: Any, each_side: int = 3) -> str:
    """Cubes for HOMO−(n−1)…LUMO+(n−1) of the loaded result, as a tile grid.

    Runs in a worker thread (several cubegen calls). Follows the α/β toggle
    for unrestricted results and the current isovalue / colour scheme.
    """
    import re as _re

    import numpy as _np

    from quantui.orbital_visualization import (
        GALLERY_GRID,
        GalleryTile,
        build_orbital_gallery_html,
        compact_cube_text,
        gallery_caption,
        gallery_orbital_indices,
        generate_cube_from_arrays,
        generate_pyfock_cube_from_arrays,
        infer_charge_and_spin,
    )
    from quantui.viz_backend_router import VizTask as _VT

    info = getattr(app, "_last_orb_info", None)
    mo_coeff = getattr(app, "_last_orb_mo_coeff", None)
    mol_atom = getattr(app, "_last_orb_mol_atom", None)
    mol_basis = getattr(app, "_last_orb_mol_basis", None)
    mo_occ = getattr(app, "_last_orb_mo_occ", None)
    if info is None or mo_coeff is None or mol_atom is None or mol_basis is None:
        return (
            '<p style="padding:8px">The gallery needs orbitals: run or load a '
            "result that has them first.</p>"
        )
    if str(app._resolve_backend(_VT.ORBITAL_ISOSURFACE)) != "py3dmol":
        return (
            '<p style="padding:8px">The gallery needs the interactive 3D viewer '
            "(py3Dmol), which is not available here.</p>"
        )

    coeff = _np.asarray(mo_coeff)
    energies = getattr(app, "_last_orb_mo_energy", None)
    energies = _np.asarray(energies) if energies is not None else None
    occ = _np.asarray(mo_occ) if mo_occ is not None else None
    beta = (
        _orbitals_unrestricted(app)
        and getattr(getattr(app, "_orb_spin_toggle", None), "value", "alpha") == "beta"
    )
    channel = 1 if beta else 0
    if coeff.ndim == 3:
        coeff = coeff[channel]
    if energies is not None and energies.ndim == 2:
        energies = energies[channel]
    if occ is not None and occ.ndim == 2:
        n_occ = int((occ[channel] > 0.5).sum())
    else:
        n_occ = int(info.n_occupied)
    n_total = int(coeff.shape[-1])
    # Symmetry labels describe the alpha orbitals (see _attach_mo_irreps).
    irreps = None if beta else getattr(info, "irreps", None)

    charge, spin = infer_charge_and_spin(mol_atom, mo_occ, basis=mol_basis)
    generator: Any = (
        generate_pyfock_cube_from_arrays
        if getattr(app, "_last_orb_engine_id", "pyscf") == "pyfock"
        else generate_cube_from_arrays
    )
    result_dir = getattr(app, "_last_result_dir", None)
    if not isinstance(result_dir, Path):
        try:
            result_dir = app._get_results_dir()
        except Exception:  # noqa: BLE001 — fall back to the working directory
            result_dir = Path.cwd()
    # One gallery folder per result; tiles are named by orbital, so a new
    # gallery overwrites the last one instead of accumulating (VIZ-6).
    out_dir = _iso_cube_dir(Path(result_dir)) / "gallery"
    out_dir.mkdir(parents=True, exist_ok=True)

    tiles = []
    for label, idx in gallery_orbital_indices(n_occ, n_total, each_side):
        safe = _re.sub(r"[^A-Za-z0-9_+-]+", "_", label.replace("−", "-"))
        path = out_dir / f"{safe}{'_beta' if beta else ''}.cube"
        generator(
            mol_atom,
            mol_basis,
            coeff,
            idx,
            path,
            nx=GALLERY_GRID,
            ny=GALLERY_GRID,
            nz=GALLERY_GRID,
            charge=charge,
            spin=spin,
            method=str(getattr(app, "_last_orb_method", "") or ""),
        )
        e = float(energies[idx]) if energies is not None else None
        irrep = irreps[idx] if irreps is not None and idx < len(irreps) else None
        title, detail = gallery_caption(label + (" (β)" if beta else ""), idx, e, irrep)
        tiles.append(
            GalleryTile(
                label=label,
                caption=title,
                detail=detail,
                cube_text=compact_cube_text(path.read_text()),
            )
        )

    opts = iso_render_options(app)
    return build_orbital_gallery_html(
        tiles,
        isovalue=opts["isovalue"],
        color_scheme=opts["color_scheme"],
        bgcolor=opts["bgcolor"],
    )


def on_orbital_gallery(app: Any, btn: Any = None) -> None:
    """Build the orbital gallery in the background, then show it."""
    each_side = int(getattr(getattr(app, "_orb_gallery_span_dd", None), "value", 3))
    button = getattr(app, "_orb_gallery_btn", None)
    app._gallery_token = int(getattr(app, "_gallery_token", 0)) + 1
    token = app._gallery_token
    if button is not None:
        button.disabled = True
        button.description = "Building gallery…"
    app._set_html_output(
        app._orb_gallery_output,
        f'<p style="padding:8px;font-style:italic"><i class="fa fa-spinner fa-spin" aria-hidden="true"></i> Computing {2 * each_side} '
        "orbitals…</p>",
    )

    def _work() -> None:
        try:
            html_str = build_gallery_for_app(app, each_side)
        except Exception as exc:  # noqa: BLE001 — shown in the panel
            html_str = (
                '<p style="color:var(--q-accent-error,#b91c1c);padding:8px">⚠ Orbital gallery failed: '
                f"{html.escape(f'{type(exc).__name__}: {exc}')}</p>"
            )

        def _done() -> None:
            if token != getattr(app, "_gallery_token", 0):
                return  # superseded by a newer click
            app._set_html_output(app._orb_gallery_output, html_str)
            if button is not None:
                button.disabled = False
                button.description = "Orbital gallery"

        app._queue_main_thread_callback(_done)

    _start_daemon(_work)
