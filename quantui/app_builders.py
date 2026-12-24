"""UI builder helpers used by QuantUIApp."""

from __future__ import annotations

import html as _html
import os
import sys
from typing import Any

import ipywidgets as widgets
from IPython.display import HTML, display

import quantui
from quantui import app_measurement as _measure
from quantui import molecule_library as _ml
from quantui import theme as _theme
from quantui.app_xyz_input import (
    build_xyz_interactive_widgets,
    sync_textarea_from_table,
)
from quantui.backends.cluster_config import max_concurrent_jobs
from quantui.backends.dispatch import slurm_unavailable_note
from quantui.help_content import HELP_TOPICS
from quantui.live_log import LiveLog
from quantui.orbital_visualization import (
    DEFAULT_ORBITAL_COLORS as _DEFAULT_ORBITAL_COLORS,
)
from quantui.orbital_visualization import (
    ISO_RESOLUTION_OPTIONS as _ISO_RESOLUTION_OPTIONS,
)
from quantui.orbital_visualization import (
    ORBITAL_COLOR_OPTIONS as _ORBITAL_COLOR_OPTIONS,
)

# Class on the hidden Textarea that receives PNG data URIs from the
# viewer's Save-PNG button. Shared with the JS that writes into it, so
# it is defined once here and passed down rather than spelled twice.
_ORB_PNG_INBOX_CLASS = "quantui-orb-png-inbox"

# Same pattern, own inbox: the reorg-geometry viewer's Save-PNG button
# writes here rather than sharing _ORB_PNG_INBOX_CLASS, so
# a capture from one viewer can never be mistaken for the other's.
_REORG_PNG_INBOX_CLASS = "quantui-reorg-png-inbox"

# Same pattern again for the geometry-optimization trajectory viewer.
# Its inbox is built per-render in
# app_visualization.show_opt_trajectory rather than once here, since that
# panel's own widgets (export button/status) are already rebuilt on every
# render — this just follows that existing convention.
_TRAJ_PNG_INBOX_CLASS = "quantui-traj-png-inbox"

# Same pattern again for the single-persistent-viewer vibrational mode
# animation. Built once here, like the isosurface/reorg
# inboxes — the vib panel's mode dropdown/export button/js bridge are already
# one-time app_builders widgets, unlike the trajectory panel's.
_VIB_PNG_INBOX_CLASS = "quantui-vib-png-inbox"

# Same pattern for the molecule (top) viewer — but this
# viewer renders into up to THREE independent output slots (Calculate-tab
# preview, Results-tab viewer, Analysis-tab viewer), and up to two of those
# can show the same molecule simultaneously (a post-calc render populates
# both Results and Analysis at once). Each slot needs its OWN class: the
# capture JS finds its inbox with document.querySelector, which matches the
# first element with that class anywhere on the page — sharing a class
# across concurrently-visible viewers would let one viewer's button post
# into a different viewer's inbox. Only wired for the py3Dmol backend; see
# visualization_py3dmol.render_molecule_html's capture_class docstring.
_MOL_CALC_PNG_INBOX_CLASS = "quantui-mol-calc-png-inbox"
_MOL_RESULTS_PNG_INBOX_CLASS = "quantui-mol-results-png-inbox"
_MOL_ANALYSIS_PNG_INBOX_CLASS = "quantui-mol-analysis-png-inbox"

# Friendlier labels for the library category filter.
_CATEGORY_LABELS = {
    "diatomic": "Diatomics",
    "triatomic": "Triatomics",
    "small-organic": "Small organics",
    "aromatic": "Aromatics",
    "amino-acid": "Amino acids",
    "nucleobase": "Nucleobases",
    "biomolecule": "Biomolecules",
    "solvent": "Solvents",
    "functional-group": "Functional groups",
    "hydrocarbon": "Hydrocarbons",
    "drug": "Drugs",
    "inorganic": "Inorganics",
    "ion": "Ions",
    "bulk-qm9": "Bulk (QM9)",
}


#: ``_ts_product_dd`` value meaning "use the pasted XYZ as the product"
#: (Transition State from reactant + product, TS.4).
TS_PRODUCT_XYZ = "__xyz__"

#: Tooltip of the two thermochemistry sigma inputs (audit SCF-4).
SIGMA_OVERRIDE_TOOLTIP = (
    "Rotational symmetry number σ used for the rotational entropy. 0 = "
    "detect it from the point group. Set it when a slightly distorted "
    "geometry hides the true symmetry, e.g. 12 for benzene (D6h), 2 for "
    "water (C2v), 3 for NH3 (C3v)."
)


def _category_label(cat: str) -> str:
    return _CATEGORY_LABELS.get(cat, cat.replace("-", " ").title())


def side_by_side(
    left: list[Any],
    right: list[Any],
    *,
    layout_fn: Any,
    left_basis: str = "600px",
    right_basis: str = "360px",
) -> Any:
    """Two columns that wrap into one on narrow screens.

    Viewers sat at ~600 px with everything else stacked underneath, leaving
    the right half of a wide window empty.
    """
    return widgets.HBox(
        [
            widgets.VBox(
                left, layout=layout_fn(flex=f"0 1 {left_basis}", min_width="0")
            ),
            widgets.VBox(
                right, layout=layout_fn(flex=f"1 1 {right_basis}", min_width="0")
            ),
        ],
        layout=layout_fn(flex_flow="row wrap", align_items="flex-start", gap="0 24px"),
    )


def _collapsed(title: str, children: list[Any], *, layout_fn: Any) -> Any:
    """A closed one-section accordion for rarely used options."""
    acc = widgets.Accordion(
        children=[widgets.VBox(children, layout=layout_fn(padding="4px"))],
        layout=layout_fn(margin="8px 0 0"),
    )
    acc.set_title(0, title)
    acc.selected_index = None
    return acc


def library_result_options(query: str = "", category: str | None = None):
    """Build (label, id) options for the library results dropdown + a count note.

    Returns ``(options, note)``. ``options`` always leads with a placeholder so
    the dropdown's value can be reset without triggering a load.
    """
    limit = 200
    rows = _ml.search(query, category=category, limit=limit)
    opts = [("— select a molecule —", "")]
    for r in rows:
        opts.append((f"{r['name']}  ·  {r['formula']}", r["id"]))
    note = f"{len(rows)} match" + ("" if len(rows) == 1 else "es")
    if len(rows) >= limit:
        note = f"showing first {limit} — narrow with search/category"
    return opts, note


def build_status_panel(
    app: Any,
    *,
    layout_fn: Any,
    get_session_resources_fn: Any,
    load_last_calibration_label_fn: Any,
    pyscf_available: bool,
    pyfock_available: bool,
    psi4_available: bool = False,
    xtb_available: bool = False,
    ase_available: bool,
    pubchem_available: bool,
    visualization_available: bool,
    viz_default_backend: str = "auto",
    vib_framerate_fps: int = 10,
    gpu_enabled: bool = True,
    density_fit_enabled: bool = False,
    freq_parallel_enabled: bool = False,
    freq_parallel_env_locked: bool = False,
    execution_backend: str = "local",
    slurm_available: bool = False,
    quantum_engine: str = "auto",
    slurm_job_root: str = "",
    slurm_job_root_env_locked: bool = False,
    slurm_job_root_effective: str = "",
    workspace_layout: bool = True,
    menu_bar: bool = True,
) -> None:
    """Build the System Settings tab panel."""
    cores, mem_gb = get_session_resources_fn()
    mem = f"{mem_gb} GB" if mem_gb is not None else "unknown"
    py_ver = (
        f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    )
    env = os.environ.get("CONDA_DEFAULT_ENV", "") or os.path.basename(
        os.environ.get("VIRTUAL_ENV", "")
    )
    cal_label = load_last_calibration_label_fn()

    def _ok(flag: bool, extra: str = "") -> str:
        tick = f'<span style="color:{_theme.css.ACCENT_SUCCESS}">&#10003;</span>'
        cross = f'<span style="color:{_theme.css.ACCENT_ERROR}">&#10007;</span>'
        return (tick if flag else cross) + (" " + extra if extra else "")

    # Optional parts a lab machine usually lacks (GPU, PyFock) get a neutral
    # chip, not a red cross: a missing extra is not a fault (UX-27). Install
    # hints sit behind a disclosure for instructors.
    def _optional(flag: bool, extra: str = "", details: str = "") -> str:
        if flag:
            return _ok(True, extra)
        chip = (
            f'<span style="display:inline-block;padding:0 8px;border-radius:10px;'
            f"border:1px solid {_theme.css.BORDER};color:{_theme.css.TEXT_SECONDARY};"
            'font-size:12px">Not installed (optional)</span>'
        )
        if details:
            chip += (
                '<details style="margin-top:2px;font-size:12px">'
                f'<summary style="cursor:pointer;color:{_theme.css.TEXT_SECONDARY}">'
                "Details for instructors</summary>"
                f'<div style="color:{_theme.css.TEXT_SUBTLE};margin-top:2px">'
                f"{details}</div></details>"
            )
        return chip

    env_badge = (
        f'&nbsp;&nbsp;<code style="font-size:12px;background:{_theme.css.SURFACE_MUTED_BG};'
        f'padding:1px 5px;border-radius:3px;color:{_theme.css.TEXT_BODY}">{_html.escape(env)}</code>'
        if env and env not in ("base", "")
        else ""
    )
    cal_line = (
        f'<div style="margin-top:6px;font-size:12px;color:{_theme.css.TEXT_SUBTLE}">'
        f"Timing calibration: {_html.escape(cal_label)}</div>"
        if cal_label
        else f'<div style="margin-top:6px;font-size:12px;color:{_theme.css.TEXT_SUBTLE}">'
        "Timing calibration: not yet run &mdash; use <b>Calibrate time estimates</b> below</div>"
    )

    # GPU offload indicator. Detecting GPUs imports gpu4pyscf +
    # cupy and queries CUDA, which costs ~7 s — far too slow to block startup.
    # So the status HTML is rendered via this closure with the GPU row as a
    # "checking…" placeholder; the app re-renders it (via app._render_status_html)
    # once a background thread resolves is_gpu_available(). The detection helper
    # is the same one the run dispatcher uses, so the badge can't drift from
    # actual behavior.
    def _gpu_cell(gpu_state: Any) -> str:
        if gpu_state is None:
            return f'<span style="color:{_theme.css.TEXT_SUBTLE}">&#8987; checking&hellip;</span>'
        # Accepts the 2-tuple from is_gpu_available() or the 3-tuple from
        # probe_gpu() — the app passes the latter so the real reason can be
        # shown instead of a guess.
        avail, name = gpu_state[0], gpu_state[1]
        reason = gpu_state[2] if len(gpu_state) > 2 else ""
        if avail:
            cell = _ok(True, f"&mdash; <code>{_html.escape(str(name))}</code>")
            from quantui.gpu_offload import is_low_fp64_device

            if is_low_fp64_device(name):
                # Detected is not the same as beneficial. Consumer cards gate
                # FP64 to ~1/32–1/64 of FP32 and PySCF SCF is FP64 throughout,
                # so offload can be slower than the CPU. Warn in place rather
                # than let it look like free speed.
                cell += (
                    f'<div style="color:{_theme.css.ACCENT_WARNING};font-size:12px;margin-top:2px">'
                    "&#9888; consumer-class GPU &mdash; weak double precision; "
                    "may run <b>slower</b> than CPU. Benchmark before relying "
                    "on it.</div>"
                )
            return cell
        detail = reason if reason else "not installed or no CUDA device"
        from quantui.gpu_offload import _REASON_NOT_INSTALLED

        if detail == _REASON_NOT_INSTALLED or not reason:
            return _optional(False, details=_html.escape(str(detail)))
        # Installed but not in use (switched off, no device): say so plainly.
        return (
            f'<span style="color:{_theme.css.TEXT_SECONDARY}">Not in use</span> '
            f'&mdash; <span style="font-size:12px">{_html.escape(str(detail))}</span>'
        )

    def _render_status(gpu_state: Any) -> str:
        items = [
            (
                "PySCF (calculations)",
                _ok(
                    pyscf_available,
                    "" if pyscf_available else "&mdash; Linux / macOS / WSL required",
                ),
            ),
            (
                "PyFock (Windows SP)",
                _optional(
                    pyfock_available,
                    "&mdash; Phase-1 PBE",
                    "PyFock is a second quantum engine for native Windows "
                    "(single points). Install with "
                    "<code>pip install 'quantui[pyfock]'</code>.",
                ),
            ),
            (
                "Psi4 (second engine)",
                _optional(
                    psi4_available,
                    "&mdash; HF/DFT/post-HF, opt + freq",
                    "Psi4 is a second full molecular engine. Install with "
                    "<code>conda install -c conda-forge psi4</code>.",
                ),
            ),
            (
                "xTB (semiempirical)",
                _optional(
                    xtb_available,
                    "&mdash; GFN2/GFN1-xTB, opt + freq",
                    "xTB (tblite) runs fast semiempirical GFN2/GFN1-xTB "
                    "calculations. Install with <code>pip install tblite</code>.",
                ),
            ),
            ("ASE (structure I/O, opt.)", _ok(ase_available)),
            ("PubChem search", _optional(pubchem_available)),
            ("3D viewer (py3Dmol)", _ok(visualization_available)),
            ("GPU offload (gpu4pyscf)", _gpu_cell(gpu_state)),
            ("CPU cores / Memory", f"<b>{cores}</b> cores / <b>{mem}</b>"),
        ]
        # Labels on one line (they wrapped: "PyFock (Windows / SP)").
        rows = "".join(
            f'<tr><td style="padding:3px 16px 3px 0;color:{_theme.css.TEXT_SLATE};'
            'font-size:13px;white-space:nowrap;vertical-align:top">'
            f'{k}</td><td style="font-size:13px">{v}</td></tr>'
            for k, v in items
        )
        return (
            f'<div style="background:{_theme.css.BG_PANEL};border:1px solid {_theme.css.BORDER};'
            'padding:12px 16px;border-radius:6px;margin:4px 0 8px">'
            f'<div style="font-weight:600;font-size:14px;color:{_theme.css.TEXT_STRONG}">'
            f"QuantUI {quantui.__version__}"
            f'<span style="font-weight:400;font-size:12px;color:{_theme.css.TEXT_SUBTLE};'
            f'margin-left:10px">Python {py_ver}{env_badge}</span></div>'
            f'<table style="margin-top:10px;border-collapse:collapse">{rows}</table>'
            f"{cal_line}</div>"
        )

    # Exposed so the app's background GPU-detection task can refresh the badge.
    app._render_status_html = _render_status
    app._status_html = widgets.HTML(_render_status(None))

    # ── Settings section ──────────────────────────────────────────────────
    # "Default 3D backend" — user preference persisted via UserSettings.
    # Drives viz_backend_router resolution. Distinct from the Calculate-tab
    # `viz_backend_toggle` (which selects the current effective backend for
    # interactive use).
    app.viz_default_backend_dd = widgets.ToggleButtons(
        options=[
            ("Auto", "auto"),
            ("py3Dmol", "py3dmol"),
            # Same name as the Calculate-tab toggle ("plotlymol3d" here before).
            ("PlotlyMol", "plotlymol"),
        ],
        value=viz_default_backend,
        style={"button_width": "110px"},
        tooltips=[
            "Use the recommended backend per task (py3Dmol-first where supported).",
            "Always prefer py3Dmol when available.",
            "Always prefer PlotlyMol when available.",
        ],
    )
    # The "Settings" card used to be a self-contained HTML box that
    # wrapped only the title and the first label, leaving the backend toggle
    # (and everything else) outside it. Now the whole settings column is the
    # card (see settings_box below) and each label sits above its control.
    settings_html = widgets.HTML(
        f'<div style="font-weight:600;font-size:14px;color:{_theme.css.TEXT_STRONG}">'
        "Settings</div>"
        f'<div style="font-size:12px;color:{_theme.css.TEXT_SUBTLE};margin-top:2px">'
        "Changes are saved automatically and kept for next time.</div>"
    )
    viz_backend_label = widgets.HTML(
        f'<div style="font-size:12px;color:{_theme.css.TEXT_SLATE_DARK};margin-top:8px;'
        'margin-bottom:0px">Default 3D backend '
        "</div>"
    )
    # Two-pane workspace on/off — persisted in ui.*; the
    # handler (app_workspace.on_workspace_layout_changed) re-arranges live.
    workspace_label = widgets.HTML(
        f'<div style="font-size:12px;color:{_theme.css.TEXT_SLATE_DARK};margin-top:12px;'
        'margin-bottom:0px">Workspace layout '
        f'<span style="color:{_theme.css.TEXT_SUBTLE};font-size:12px">'
        "(3D viewer, view toolbar and atom list beside the tabs; off puts the "
        "viewer back at the top of the Analysis tab)</span></div>"
    )
    app.workspace_layout_cb = widgets.Checkbox(
        value=bool(workspace_layout),
        description="Two-pane workspace",
        indent=False,
        layout=layout_fn(width="320px", margin="2px 0 0 0"),
    )
    # Menu bar on/off — persisted in ui.*; the handler
    # (app_menubar.on_menu_bar_setting_changed) shows/hides it live.
    app.menu_bar_cb = widgets.Checkbox(
        value=bool(menu_bar),
        description="Menu bar",
        indent=False,
        tooltip="File / Calculate / View / Results / Help menus under the header",
        layout=layout_fn(width="320px", margin="2px 0 0 0"),
    )
    engine_options = [
        ("Automatic (PySCF preferred)", "auto"),
        (
            "PySCF — full feature set" if pyscf_available else "PySCF — not installed",
            "pyscf",
        ),
        (
            (
                "PyFock — PBE single points"
                if pyfock_available
                else "PyFock — not installed"
            ),
            "pyfock",
        ),
        (
            (
                "Psi4 — HF, DFT, MP2, CC; opt + frequencies"
                if psi4_available
                else "Psi4 — not installed (conda)"
            ),
            "psi4",
        ),
        (
            (
                "xTB — GFN2/GFN1 semiempirical; opt + frequencies"
                if xtb_available
                else "xTB — not installed (pip install tblite)"
            ),
            "xtb",
        ),
    ]
    engine_label = widgets.HTML(
        f'<div style="font-size:12px;color:{_theme.css.TEXT_SLATE_DARK};margin-top:8px;'
        'margin-bottom:0px">Quantum engine '
        f'<span style="color:{_theme.css.TEXT_SUBTLE};font-size:12px">'
        "(menus follow engine capabilities)</span></div>"
    )
    app.quantum_engine_dd = widgets.Dropdown(
        options=engine_options,
        value=quantum_engine,
        description="",
        # No visible description: the tooltip is its accessible name.
        tooltip="Quantum engine",
        layout=layout_fn(width="360px"),
    )
    app.quantum_engine_note = widgets.HTML(value="")
    # Vibrational animation framerate (persists across launches).
    app.vib_framerate_si = widgets.IntSlider(
        value=vib_framerate_fps,
        min=5,
        max=60,
        step=1,
        description="",
        style={"description_width": "60px"},
        layout=layout_fn(width="320px", margin="6px 0 0 0"),
        readout=True,
        readout_format="d",
        tooltip=(
            "Frames per second for the py3Dmol vibrational animation. "
            "Higher = smoother + faster oscillation. Cached HTML is "
            "invalidated when this changes."
        ),
    )
    vib_fps_label = widgets.HTML(
        f'<div style="font-size:12px;color:{_theme.css.TEXT_SLATE_DARK};margin-top:10px;'
        'margin-bottom:0px">Vibrational animation framerate '
        "</div>"
    )

    # GPU offload toggle (persists across launches). Off is a legitimate choice
    # on consumer cards, where FP64 offload can be slower than the CPU — see
    # gpu_offload.is_low_fp64_device. QUANTUI_DISABLE_GPU=1 overrides this.
    gpu_toggle_label = widgets.HTML(
        f'<div style="font-size:12px;color:{_theme.css.TEXT_SLATE_DARK};margin-top:12px;'
        'margin-bottom:0px">GPU offload '
        f'<span style="color:{_theme.css.TEXT_SUBTLE};font-size:12px">'
        "(only applies when a CUDA device is "
        "detected)</span></div>"
    )
    app.gpu_enabled_cb = widgets.Checkbox(
        value=gpu_enabled,
        description="Use GPU when available",
        indent=False,
        layout=layout_fn(width="320px", margin="2px 0 0 0"),
    )

    # Density fitting (RI) toggle (persists across launches). Off by default:
    # DF is a targeted speedup — a large win for TD-DFT and larger systems,
    # roughly neutral or slightly slower for small single points — and a
    # teaching tool should not silently approximate integrals. See the
    # "density_fitting" help topic for the measured trade-off.
    df_toggle_label = widgets.HTML(
        f'<div style="font-size:12px;color:{_theme.css.TEXT_SLATE_DARK};margin-top:12px;'
        'margin-bottom:0px">Density fitting (RI) '
        f'<span style="color:{_theme.css.TEXT_SUBTLE};font-size:12px">'
        "(faster TD-DFT / large systems; a small integral approximation "
        "— see Help → Density fitting)</span></div>"
    )
    app.density_fit_enabled_cb = widgets.Checkbox(
        value=density_fit_enabled,
        description="Use density fitting (RI)",
        indent=False,
        layout=layout_fn(width="320px", margin="2px 0 0 0"),
    )

    fp_toggle_label = widgets.HTML(
        f'<div style="font-size:12px;color:{_theme.css.TEXT_SLATE_DARK};margin-top:12px;'
        'margin-bottom:0px">Parallel IR/Raman finite differences '
        f'<span style="color:{_theme.css.TEXT_SUBTLE};font-size:12px">'
        "(CPU workers for IR + Raman displacements on "
        "multi-core hosts — see Help → Parallel IR/Raman finite differences)</span></div>"
    )
    app.freq_parallel_enabled_cb = widgets.Checkbox(
        value=freq_parallel_enabled,
        description="Parallelize IR/Raman displacements (CPU)",
        indent=False,
        disabled=freq_parallel_env_locked,
        layout=layout_fn(width="320px", margin="2px 0 0 0"),
    )
    if freq_parallel_env_locked:
        fp_env_note = widgets.HTML(
            f'<div style="font-size:12px;color:{_theme.css.TEXT_SUBTLE};margin:2px 0 0 0">'
            "Controlled by deployment (<code>QUANTUI_FREQ_PARALLEL</code> in the "
            "container or session environment).</div>"
        )
    else:
        fp_env_note = None

    exec_backend_label = widgets.HTML(
        f'<div style="font-size:12px;color:{_theme.css.TEXT_SLATE_DARK};margin-top:12px;'
        'margin-bottom:0px">Execution backend '
        "</div>"
    )
    exec_options = [("Local (this Jupyter kernel)", "local")]
    if slurm_available:
        exec_options.append(("SLURM batch (cluster)", "slurm"))
    elif execution_backend == "slurm":
        execution_backend = "local"
    app.execution_backend_dd = widgets.Dropdown(
        options=exec_options,
        value=execution_backend if execution_backend in ("local", "slurm") else "local",
        description="",
        tooltip="Where calculations run",
        layout=layout_fn(width="320px"),
    )
    if not slurm_available:
        exec_backend_note = widgets.HTML(
            f'<div style="font-size:12px;color:{_theme.css.TEXT_SUBTLE};margin:2px 0 0 0">'
            f"{slurm_unavailable_note()}</div>"
        )
    else:
        limit = max_concurrent_jobs()
        exec_backend_note = widgets.HTML(
            f'<div style="font-size:12px;color:{_theme.css.TEXT_SUBTLE};margin:2px 0 0 0">'
            f"Cluster mode allows up to {limit} concurrent job(s). "
            "Use the Cluster Jobs tab to monitor and cancel runs.</div>"
        )

    # SLURM job folder root. Built unconditionally so the
    # app can wire it; only shown when SLURM is available.
    app.slurm_job_root_txt = widgets.Text(
        value=slurm_job_root_effective if slurm_job_root_env_locked else slurm_job_root,
        placeholder="~/.quantui/staging (default)",
        continuous_update=False,
        disabled=slurm_job_root_env_locked,
        layout=layout_fn(width="420px"),
    )
    if slurm_job_root_env_locked:
        _root_note_text = (
            "Set by <code>QUANTUI_STAGING_DIR</code> in the container or "
            "session environment."
        )
    else:
        _root_note_text = (
            "Each cluster job gets its own folder here, with one subfolder per "
            "attempt. Leave blank for the default; on clusters with a small "
            "home quota, use a scratch or project folder. Applies to new "
            "submissions."
        )
    app.slurm_job_root_note = widgets.HTML(
        f'<div style="font-size:12px;color:{_theme.css.TEXT_SUBTLE};margin:2px 0 0 0">'
        f"{_root_note_text}</div>"
    )
    slurm_root_rows: list[Any] = []
    if slurm_available:
        slurm_root_rows = [
            widgets.HTML(
                f'<div style="font-size:12px;color:{_theme.css.TEXT_SLATE_DARK};'
                'margin-top:12px;margin-bottom:0px">SLURM job folder</div>'
            ),
            app.slurm_job_root_txt,
            app.slurm_job_root_note,
        ]

    fp_settings_rows: list[Any] = [
        fp_toggle_label,
        app.freq_parallel_enabled_cb,
    ]
    if fp_env_note is not None:
        fp_settings_rows.append(fp_env_note)

    settings_box = widgets.VBox(
        [
            settings_html,
            viz_backend_label,
            app.viz_default_backend_dd,
            workspace_label,
            app.workspace_layout_cb,
            app.menu_bar_cb,
            engine_label,
            app.quantum_engine_dd,
            app.quantum_engine_note,
            vib_fps_label,
            app.vib_framerate_si,
            gpu_toggle_label,
            app.gpu_enabled_cb,
            df_toggle_label,
            app.density_fit_enabled_cb,
            *fp_settings_rows,
            exec_backend_label,
            app.execution_backend_dd,
            exec_backend_note,
            *slurm_root_rows,
        ],
        layout=layout_fn(
            margin="8px 0 8px 0",
            padding="12px 16px",
            # One thin border, no side stripe (UX-33).
            border=f"1px solid {_theme.css.BORDER}",
        ),
    )

    app._status_tab_panel = widgets.VBox(
        [app._status_html, settings_box],
        layout=layout_fn(padding="8px 0"),
    )


def build_history_section(
    app: Any,
    *,
    layout_fn: Any,
    pyscf_available: bool,
    benchmark_suite: list[Any],
    benchmark_suite_long: list[Any],
    load_last_calibration_label_fn: Any,
) -> None:
    """Build the History tab panel including calibration and perf widgets."""
    # The Load row wraps on narrow windows instead of squeezing the buttons
    # to nothing (viewer audit VA.8): the dropdown shrinks to a floor and
    # the buttons keep their size.
    app.past_dd = widgets.Dropdown(
        description="Load:",
        options=[("(no saved results)", "")],
        style={"description_width": "50px"},
        layout=layout_fn(width="500px", flex="0 1 500px", min_width="240px"),
    )
    app.past_refresh_btn = widgets.Button(
        description="Refresh",
        button_style="",
        icon="refresh",
        layout=layout_fn(width="100px", flex="0 0 auto"),
        tooltip="Rescan the results directory",
    )
    app.copy_path_btn = widgets.Button(
        description="Copy path",
        button_style="",
        icon="clipboard",
        layout=layout_fn(width="120px", flex="0 0 auto"),
        tooltip="Copy the results directory path to clipboard",
    )
    app.results_path_lbl = widgets.HTML()
    # Batch jobs still running: filled by History Refresh / app start.
    app._batch_jobs_html = widgets.HTML(layout=layout_fn(display="none"))
    app.past_output = widgets.Output()
    app.view_log_btn = widgets.Button(
        description="View log",
        button_style="",
        icon="file-text-o",
        layout=layout_fn(width="110px", flex="0 0 auto"),
        tooltip="Show the full PySCF output log (History → PySCF output log)",
    )

    # 4-tier calibration selector. ToggleButtons works for
    # 4 options; switch to a Dropdown if a 5th tier is ever added. Tier 3
    # / tier 4 require PySCF (the geom-opt + freq dispatch); tier 1 / 2
    # are SP-only and gated separately by the run button.
    app._cal_mode_toggle = widgets.ToggleButtons(
        options=[
            ("Tier 1 — Quick (~15 s)", "tier1"),
            ("Tier 2 — Standard (~3–5 min)", "tier2"),
            ("Tier 3 — Mixed (~10–15 min)", "tier3"),
            ("Tier 4 — Deep (~30 min)", "tier4"),
        ],
        value="tier1",
        description="",
        button_style="",
        style={"description_width": "0px", "button_width": "200px"},
        layout=layout_fn(margin="0 0 8px"),
    )
    app._cal_run_btn = widgets.Button(
        description="Run Calibration",
        button_style="primary",
        icon="play",
        disabled=not pyscf_available,
        tooltip=(
            "Run the benchmark suite to calibrate time estimates"
            if pyscf_available
            else "PySCF required (Linux / macOS / WSL)"
        ),
        layout=layout_fn(width="180px"),
    )
    app._cal_stop_btn = widgets.Button(
        description="Stop",
        button_style="warning",
        icon="stop",
        tooltip="Abandon the rest of the calibration (current step is also killed).",
        layout=layout_fn(width="90px", display="none"),
    )
    # Replaced the hard 1800 s per-step timeout with a Skip button so the
    # user can abandon ONE step that's running too long without losing the
    # whole run. Distinct from Stop (which abandons everything remaining).
    app._cal_skip_btn = widgets.Button(
        description="Skip step",
        button_style="info",
        icon="step-forward",
        tooltip=(
            "Abandon the current step and move on to the next. Other "
            "completed steps stay; the calibration continues."
        ),
        layout=layout_fn(width="120px", display="none"),
    )
    app._cal_progress = widgets.IntProgress(
        min=0,
        max=len(benchmark_suite),
        value=0,
        description="",
        bar_style="info",
        layout=layout_fn(width="300px", display="none"),
    )
    app._cal_step_label = widgets.HTML(
        value="",
        layout=layout_fn(display="none"),
    )
    app._cal_results_html = widgets.HTML(value="")

    app._perf_stats_html = widgets.HTML()
    app._perf_events_html = widgets.HTML()
    app._reset_btn = widgets.Button(
        description="Reset performance database",
        button_style="danger",
        icon="trash",
        layout=layout_fn(width="230px"),
    )
    app._reset_confirm_html = widgets.HTML(
        f'<span style="color:{_theme.css.ACCENT_ERROR};font-size:13px">'
        "<b>Warning:</b> This will permanently delete all performance records. "
        "Time estimates will reset to &ldquo;no data&rdquo;.</span>"
    )
    app._reset_confirm_yes = widgets.Button(
        description="Yes, delete all records",
        button_style="danger",
        icon="check",
        layout=layout_fn(width="190px"),
    )
    app._reset_confirm_no = widgets.Button(
        description="Cancel",
        button_style="",
        icon="times",
        layout=layout_fn(width="90px"),
    )
    app._reset_confirm_box = widgets.VBox(
        [
            app._reset_confirm_html,
            widgets.HBox(
                [app._reset_confirm_yes, app._reset_confirm_no],
                layout=layout_fn(gap="8px", margin="4px 0 0"),
            ),
        ],
        layout=layout_fn(
            display="none",
            border=f"1px solid {_theme.css.ACCENT_ERROR}",
            padding="8px 10px",
            margin="6px 0 0",
        ),
    )

    perf_stats_panel = widgets.VBox(
        [
            app._perf_stats_html,
            widgets.HTML(
                f'<p style="margin:10px 0 4px;color:{_theme.css.TEXT_SLATE_DARK};font-size:13px;font-weight:600">'
                "Recent events (last 20)</p>"
            ),
            app._perf_events_html,
            widgets.HBox(
                [app._reset_btn],
                layout=layout_fn(margin="14px 0 4px"),
            ),
            app._reset_confirm_box,
        ]
    )
    app._perf_accordion = widgets.Accordion(
        children=[perf_stats_panel], selected_index=None
    )
    app._perf_accordion.set_title(0, "Performance stats")

    cal_last = load_last_calibration_label_fn()
    cal_note = (
        f'<p style="color:{_theme.css.TEXT_SLATE};font-size:12px;margin:0 0 6px">'
        f"Last run: {cal_last}</p>"
        if cal_last
        else ""
    )
    # Import tier sizes lazily so we can refer to all four
    # in the panel blurb. ``benchmark_suite`` / ``benchmark_suite_long``
    # are kept as positional args for back-compat but new code prefers
    # the four named tiers.
    from quantui.benchmarks import (
        BENCHMARK_SUITE_TIER3 as _T3,
    )
    from quantui.benchmarks import (
        BENCHMARK_SUITE_TIER4 as _T4,
    )

    cal_panel = widgets.VBox(
        [
            widgets.HTML(
                f'<p style="color:{_theme.css.TEXT_SECONDARY};font-size:13px;margin:0 0 6px">'
                f"Benchmark this machine so the time estimator uses basis-function "
                f"scaling (N<sup>β</sup>) rather than generic defaults. "
                f"Tier 1 ({len(benchmark_suite)} calcs, ~15&nbsp;s) is a quick "
                f"SP-only smoke test; tier 2 ({len(benchmark_suite_long)} calcs, "
                f"~3–5&nbsp;min) expands the SP grid; "
                f"tier 3 ({len(_T3)} calcs, ~10–15&nbsp;min) adds small geometry "
                f"optimizations + frequency calcs; "
                f"tier 4 ({len(_T4)} calcs, up to ~30&nbsp;min) anchors every "
                f"calc-type × device combo for the most accurate predictions.</p>"
                + cal_note
            ),
            app._cal_mode_toggle,
            widgets.HBox(
                [app._cal_run_btn, app._cal_skip_btn, app._cal_stop_btn],
                layout=layout_fn(gap="6px", align_items="center"),
            ),
            app._cal_progress,
            app._cal_step_label,
            app._cal_results_html,
        ],
        layout=layout_fn(padding="4px 0"),
    )
    app._cal_accordion = widgets.Accordion(children=[cal_panel], selected_index=None)
    app._cal_accordion.set_title(0, "Calibrate time estimates")

    # ── Search / faceted filters ───────────────────────────────────────
    # All filtering is client-side over the cached ``app._history_entries``
    # list; widgets here only hold facet state. See app_history.apply_history_filter.
    from quantui.app_history import HISTORY_CALC_TYPE_FACETS, HISTORY_STATUS_FACETS

    app._history_entries = []
    app._history_filter_suspend = False
    app.history_search = widgets.Text(
        placeholder="search name or formula (e.g. benzene, C6H6)",
        continuous_update=True,  # type-to-narrow
        layout=layout_fn(width="300px"),
    )
    app.history_filter_clear_btn = widgets.Button(
        icon="times",
        tooltip="Clear all history filters",
        layout=layout_fn(width="40px"),
    )
    app.history_count_lbl = widgets.HTML(
        f'<span style="color:{_theme.css.TEXT_FAINT};font-size:12px"></span>'
    )
    app._history_calc_chips = {
        key: widgets.ToggleButton(
            value=False,
            description=label,
            tooltip=f"Show only {label} calculations",
            layout=layout_fn(width="auto"),
        )
        for label, key in HISTORY_CALC_TYPE_FACETS
    }
    app.history_method_dd = widgets.Dropdown(
        options=[("Any method", "")],
        value="",
        description="Method:",
        style={"description_width": "55px"},
        layout=layout_fn(width="200px"),
    )
    app.history_basis_dd = widgets.Dropdown(
        options=[("Any basis", "")],
        value="",
        description="Basis:",
        style={"description_width": "55px"},
        layout=layout_fn(width="200px"),
    )
    app.history_date_from = widgets.DatePicker(
        description="From:",
        style={"description_width": "45px"},
        layout=layout_fn(width="200px"),
    )
    app.history_date_to = widgets.DatePicker(
        description="To:",
        style={"description_width": "35px"},
        layout=layout_fn(width="190px"),
    )
    app._history_status_chips = {
        key: widgets.ToggleButton(
            value=False,
            description=label,
            layout=layout_fn(width="auto"),
        )
        for label, key in HISTORY_STATUS_FACETS
    }

    def _facet_label(text: str, width: str = "60px") -> widgets.HTML:
        return widgets.HTML(
            f'<span style="color:{_theme.css.TEXT_SECONDARY};font-size:12px;width:{width};'
            f'display:inline-block">{text}</span>'
        )

    app._history_filter_box = widgets.VBox(
        [
            widgets.HBox(
                [
                    app.history_search,
                    app.history_filter_clear_btn,
                    app.history_count_lbl,
                ],
                layout=layout_fn(align_items="center", gap="6px"),
            ),
            # Type / method / date / status facets in a closed section: four
            # rows of filters sat above the result picker.
            _collapsed(
                "More filters (type, method, basis, date, status)",
                [
                    widgets.HBox(
                        [_facet_label("Type:"), *app._history_calc_chips.values()],
                        layout=layout_fn(
                            align_items="center", gap="4px", flex_wrap="wrap"
                        ),
                    ),
                    widgets.HBox(
                        [app.history_method_dd, app.history_basis_dd],
                        layout=layout_fn(align_items="center", gap="8px"),
                    ),
                    widgets.HBox(
                        [
                            app.history_date_from,
                            app.history_date_to,
                            _facet_label("Status:", "55px"),
                            *app._history_status_chips.values(),
                        ],
                        layout=layout_fn(
                            align_items="center", gap="6px", flex_wrap="wrap"
                        ),
                    ),
                ],
                layout_fn=layout_fn,
            ),
        ],
        layout=layout_fn(margin="0 0 8px", gap="4px"),
    )

    # The newest results as one-click buttons above the full picker.
    app._history_recent_box = widgets.VBox(
        layout=layout_fn(margin="0 0 8px", align_items="flex-start")
    )

    def _sync_recent(_change: Any = None) -> None:
        rows: list[Any] = []
        for label, value in list(app.past_dd.options)[:8]:
            if not value:
                continue
            btn = widgets.Button(
                description=str(label),
                tooltip="Open this result",
                layout=layout_fn(width="auto", max_width="100%", margin="1px 0"),
            )
            btn.add_class("quantui-history-recent")
            btn.on_click(lambda _b, v=value: setattr(app.past_dd, "value", v))
            rows.append(btn)
        if len(rows) > 6:
            rows = rows[:6]
        head = widgets.HTML(
            f'<div style="font-size:13px;color:{_theme.css.TEXT_SECONDARY};margin:2px 0 4px">'
            "Recent</div>"
        )
        app._history_recent_box.children = tuple([head] + rows) if rows else ()

    app.past_dd.observe(app._safe_cb(_sync_recent), names="options")

    # Zip export/import + "Pull from NCShare" (M-NCPULL). The Viewer stays
    # read-only, so it never gets them.
    transfer: list[Any] = []
    if not getattr(app, "_viewer_mode", False):
        from quantui.app_transfer import build_transfer_section

        transfer.append(build_transfer_section(app, layout_fn=layout_fn))

    # The History tab is now purely the result-browser. Performance stats
    # + Calibrate accordions moved to the System Settings tab — see below —
    # so the user finds benchmarking + system state in one logical place.
    app.history_panel = widgets.VBox(
        [
            widgets.HTML(
                f'<p style="color:{_theme.css.TEXT_SECONDARY};font-size:13px;margin:0 0 8px">'
                "Calculations are saved automatically. Pick a recent one, or search "
                "and choose below.</p>"
            ),
            app._history_recent_box,
            app._history_filter_box,
            widgets.HBox(
                [
                    app.past_dd,
                    app.past_refresh_btn,
                    app.copy_path_btn,
                    app.view_log_btn,
                ],
                layout=layout_fn(align_items="center", gap="8px", flex_wrap="wrap"),
            ),
            app.results_path_lbl,
            app._batch_jobs_html,
            app.past_output,
            *transfer,
        ]
    )

    # Now that the calibration + performance accordions exist
    # (created above in this function), append them to the System
    # Settings tab. ``_status_tab_panel`` was built earlier in
    # ``build_status_panel`` without these — extend its children tuple.
    app._status_tab_panel.children = (
        *app._status_tab_panel.children,
        app._cal_accordion,
        app._perf_accordion,
    )

    # History population (loads every saved result) is deferred to a background
    # task after the UI paints — see app._start_deferred_startup_tasks. Show a
    # placeholder until then.
    app.past_dd.options = [("Loading saved results…", "")]
    app._refresh_perf_stats()


def build_shared_widgets(
    app: Any,
    *,
    layout_fn: Any,
    step_progress_cls: Any,
    supported_methods: list[Any],
    supported_basis_sets: list[Any],
    default_method: str,
    default_basis: str,
    default_charge: int,
    default_multiplicity: int,
    default_fmax: float,
    default_opt_steps: int,
    preopt_available: bool,
    visualization_available: bool,
    both_viz_available: bool,
    default_viz_backend: Any,
    default_viz_style: str,
    default_lighting: str,
    viz_style_options: list[Any],
    plotlymol_viz: bool,
    lighting_options: list[Any],
    rdkit_available: bool,
) -> None:
    """Build shared widgets used across tabs and callbacks."""
    app.mol_info_html = widgets.HTML(
        value=f'<i style="color:{_theme.css.TEXT_MUTED}">No molecule loaded yet.</i>'
    )
    app.mol_summary_compact = widgets.HTML(value="")
    # Fixed heights reserve space so swapping content (backend/palette toggle)
    # or streaming output never resizes the container — which would reflow the
    # page and jump the scrollbar. The molecule viewer renders at
    # render_molecule_html's default 500px; the run log scrolls internally.
    # overflow hidden (not auto): the 3D viewer is a fixed-size canvas, so it
    # needs no scrollbar — clipping a few px of margin avoids an internal
    # scrollbar that resets to the top on every backend/palette swap.
    # min_height, not height: a fixed height sized for the canvas alone
    # clipped the bottom border off. It starts at 0 so the empty tab has no
    # blank block; _refresh_calc_mol_viewer reserves the viewer's height once
    # a molecule renders, so later re-renders (backend/palette swaps) don't
    # make the page jump.
    app.viz_output = widgets.Output(
        layout=layout_fn(min_height="0px", overflow="hidden")
    )
    # No .quantui-viewer-frame here: this output renders via
    # render_molecule_html, whose fragment now carries its own border sized
    # to the viewer's exact pixel width. The class's border would sit on the
    # Output widget, which CANNOT shrink-wrap (JupyterLab's Lumino layout
    # pins its children to the full window width — measured 2026-08-03), so
    # it would draw a second, full-width box around the tight one.
    # Live calc log — a QuantUI-owned scroll container, not a
    # widgets.Output. An Output rebuilds its DOM subtree and resets
    # scrollTop on every appended line, which made it impossible to scroll up
    # during a run; LiveLog appends text nodes to a node that is never
    # re-rendered, so native overflow-anchor holds the user's position. It
    # exposes the same append_stdout / clear_output / .outputs surface the app
    # already used, so the write paths are unchanged. Border, height, padding
    # and the monospace stack live in LiveLog's own container style.
    # No marshaller needed: LiveLog ships text over a traitlet, which is
    # thread-safe and independent of message parentage. (An earlier revision
    # pushed display(Javascript(...)) per chunk and silently dropped every
    # streaming line — see the module docstring.)
    app.run_output = LiveLog(uid=str(id(app)), layout=layout_fn(margin="0"))
    app.run_output.add_class("quantui-run-output")
    app.result_output = widgets.Output()
    app.result_viz_output = widgets.Output()
    # Same as viz_output above — bordered by the rendered fragment itself.
    # overflow is set on the layout since the class no longer supplies it.
    app.result_viz_output.layout.overflow = "hidden"
    app.comparison_output = widgets.Output()
    app._last_result_dir = None

    app._viz_backend = default_viz_backend
    if both_viz_available:
        app.viz_backend_toggle = widgets.ToggleButtons(
            options=[("PlotlyMol", "plotlymol"), ("py3Dmol", "py3dmol")],
            value=default_viz_backend,
            tooltips=["Plotly-based interactive viewer", "WebGL viewer (py3Dmol)"],
            style={"button_width": "90px"},
            layout=layout_fn(margin="2px 0 0 0"),
        )
    else:
        app.viz_backend_toggle = None  # type: ignore[assignment]

    app._viz_style = default_viz_style
    app._viz_lighting = default_lighting
    app.viz_style_dd = widgets.Dropdown(
        options=viz_style_options,
        value=default_viz_style,
        description="Style:",
        style={"description_width": "40px"},
        layout=layout_fn(width="180px"),
        disabled=not visualization_available,
    )
    lighting_available = visualization_available and plotlymol_viz
    app.viz_lighting_dd = widgets.Dropdown(
        options=lighting_options,
        value=default_lighting,
        description="Lighting:",
        style={"description_width": "58px"},
        layout=layout_fn(width="170px"),
        disabled=not lighting_available,
    )
    if not lighting_available:
        app.viz_lighting_dd.layout.visibility = "hidden"
    app.viz_controls_box = widgets.HBox(
        [app.viz_style_dd, app.viz_lighting_dd],
        layout=layout_fn(gap="8px", margin="2px 0 0 0", align_items="center"),
    )
    # Method / basis descriptor cards replace the old inline
    # ``notes_output`` educational-notes block. Two compact HTML cards
    # (icon + one-line) sit to the right of the dropdowns; populated here with
    # the defaults and refreshed by ``update_notes`` on every dropdown change.
    from quantui.descriptor_cards import basis_card_html, method_card_html

    app._method_card_html = widgets.HTML(value=method_card_html(default_method))
    app._basis_card_html = widgets.HTML(value=basis_card_html(default_basis))
    # Cards sit side-by-side (horizontal) so the setup row stays short — a
    # vertical stack made the row tall and left a large gap above Calc. Type.
    # flex_wrap lets the pair wrap gracefully on a narrow window.
    app._descriptor_cards_box = widgets.HBox(
        [app._method_card_html, app._basis_card_html],
        layout=layout_fn(
            gap="8px",
            align_items="flex-start",
            flex_wrap="wrap",
            margin="0 0 0 4px",
        ),
    )
    # Open-shell hint — shown only when multiplicity > 1 (updated by
    # ``update_notes``). Restores the guidance the old notes block carried.
    app._open_shell_hint = widgets.HTML(
        value="", layout=layout_fn(display="none", margin="2px 0 0 0")
    )
    app.perf_estimate_html = widgets.HTML()

    # Resume-from-checkpoint offer. Both widgets stay
    # hidden until the configured calculation actually has stored progress —
    # a permanently-visible "Resume" control that is almost never applicable
    # is worse than none, because it invites the user to wonder what it would
    # have done.
    app._resume_notice_html = widgets.HTML(
        value="", layout=layout_fn(display="none", margin="2px 0 0 0")
    )
    app._resume_cb = widgets.Checkbox(
        value=True,
        description="Resume from checkpoint",
        indent=False,
        layout=layout_fn(display="none", width="auto", margin="0 0 6px 0"),
    )

    app.step_progress = step_progress_cls(
        ["Choose molecule", "Set method", "Run", "Results"], horizontal=True
    )
    app.step_progress.start(0)

    app.method_dd = widgets.Dropdown(
        options=supported_methods,
        value=default_method,
        description="Method:",
        style={"description_width": "100px"},
        layout=layout_fn(width="260px"),
    )
    app.basis_dd = widgets.Dropdown(
        options=supported_basis_sets,
        value=default_basis,
        description="Basis Set:",
        style={"description_width": "100px"},
        layout=layout_fn(width="260px"),
    )
    app.charge_si = widgets.BoundedIntText(
        value=default_charge,
        min=-10,
        max=10,
        description="Charge:",
        style={"description_width": "100px"},
        layout=layout_fn(width="190px"),
    )
    app.mult_si = widgets.BoundedIntText(
        value=default_multiplicity,
        min=1,
        max=10,
        description="Multiplicity:",
        style={"description_width": "100px"},
        layout=layout_fn(width="190px"),
    )
    app.charge_mult_suggest_btn = widgets.Button(
        description="Suggest from geometry",
        icon="magic",
        button_style="",
        layout=layout_fn(width="180px", height="28px"),
        tooltip="Suggest neutral charge and parity-compatible multiplicity from "
        "the loaded structure (you must apply the suggestion)",
    )
    app.charge_mult_suggest_output = widgets.HTML(value="")
    app.charge_mult_apply_btn = widgets.Button(
        description="Apply suggestion",
        icon="check",
        button_style="success",
        layout=layout_fn(width="170px", height="28px", display="none"),
    )
    app._charge_mult_suggestion = None

    # Spin-state helper: suggest a multiplicity for a metal centre from its
    # oxidation state (d-count) + geometry. Suggests, never sets — the student
    # clicks an Apply button. Charge is not touched (depends on the ligands).
    from quantui.spin_presets import supported_metals

    app.spin_metal_dd = widgets.Dropdown(
        options=supported_metals(),
        value="Fe",
        description="Metal:",
        style={"description_width": "90px"},
        layout=layout_fn(width="160px"),
    )
    app.spin_ox_si = widgets.BoundedIntText(
        value=3,
        min=-4,
        max=8,
        description="Oxidation:",
        style={"description_width": "90px"},
        layout=layout_fn(width="160px"),
    )
    app.spin_geom_dd = widgets.Dropdown(
        options=[
            ("Octahedral", "octahedral"),
            ("Tetrahedral", "tetrahedral"),
            ("Square-planar", "square_planar"),
        ],
        value="octahedral",
        description="Geometry:",
        style={"description_width": "90px"},
        layout=layout_fn(width="200px"),
    )
    app.spin_suggest_btn = widgets.Button(
        description="Suggest multiplicity",
        icon="magic",
        button_style="info",
        layout=layout_fn(width="200px"),
    )
    app.spin_helper_output = widgets.HTML(value="")
    # Up to two candidate spin states (high/low-spin); hidden until suggested.
    app.spin_apply_btns = tuple(
        widgets.Button(
            description="Apply",
            icon="check",
            button_style="success",
            layout=layout_fn(width="260px", display="none"),
        )
        for _ in range(2)
    )
    app._spin_suggested_mults = []
    app.spin_helper_box = widgets.Accordion(
        children=[
            widgets.VBox(
                [
                    widgets.HTML(
                        f'<span style="font-size:12px;color:{_theme.css.TEXT_SLATE_DARK}">Suggests a '
                        "spin multiplicity for a transition-metal centre from its "
                        "oxidation state and geometry. It never sets anything on "
                        "its own — review the note, then click Apply. Charge is "
                        "not changed (it depends on your ligands).</span>"
                    ),
                    widgets.HBox(
                        [app.spin_metal_dd, app.spin_ox_si, app.spin_geom_dd],
                        layout=layout_fn(flex_wrap="wrap", gap="6px"),
                    ),
                    app.spin_suggest_btn,
                    app.spin_helper_output,
                    app.spin_apply_btns[0],
                    app.spin_apply_btns[1],
                ],
                layout=layout_fn(gap="6px"),
            )
        ],
        # Hidden until a molecule with a supported transition metal is
        # loaded; _sync_spin_helper shows it and preselects the metal.
        layout=layout_fn(display="none"),
    )
    app.spin_helper_box.set_title(0, "Spin-state helper (metal complexes)")
    app.spin_helper_box.selected_index = None  # collapsed by default
    # Classical (MMFF/UFF) pre-optimization is an explicit, transparent tool —
    # Preview → Keep/Revert — NOT a silent checkbox baked into the run. This
    # avoids the confusing dual path (accepting a previewed geometry while a
    # checkbox would re-run the same step) and means nothing pre-optimizes
    # invisibly. (Distinct from the QM "Geometry optimization before
    # calculation" checkbox below, which is a full DFT/HF opt.)
    app.preopt_preview_label = widgets.HTML(
        f'<span style="font-size:13px;color:{_theme.css.TEXT_BODY}">'
        "Quick clean-up (force field)</span>"
        f'<span style="font-size:12px;color:{_theme.css.TEXT_SUBTLE}"> &mdash; MMFF/UFF, '
        "for rough structures</span>"
    )
    # Interactive pre-opt: run the bonded-FF pre-opt on
    # demand, watch it relax in-place, then keep or revert.
    app.preopt_preview_btn = widgets.Button(
        description="Preview",
        icon="eye",
        button_style="",
        disabled=not preopt_available,
        layout=layout_fn(width="110px", height="28px"),
        tooltip="Watch the classical pre-optimization relax this geometry, "
        "then keep or revert it"
        + ("" if preopt_available else " (requires RDKit — not installed)"),
    )
    app.preopt_accept_btn = widgets.Button(
        description="Keep this geometry",
        icon="check",
        button_style="success",
        layout=layout_fn(width="190px", height="30px"),
        tooltip="Make the relaxed geometry the active molecule",
    )
    app.preopt_reset_btn = widgets.Button(
        description="Revert",
        icon="undo",
        button_style="warning",
        layout=layout_fn(width="110px", height="30px"),
        tooltip="Discard the preview and keep your original geometry",
    )
    app.preopt_preview_status = widgets.HTML("")
    app.preopt_preview_output = widgets.Output(
        layout=layout_fn(
            # 290px viewer + stepper controls (slider / play / compare) below.
            # min_height, not height: build_preopt_preview_html now returns a
            # framed fragment, and a fixed height would clip its bottom border
            # off under overflow:hidden.
            min_height="380px",
            width="100%",
            max_width="480px",
            overflow="hidden",
        )
    )
    # Keep/Revert live in their own box so the preview handler can hide them
    # independently of the status line. When the relaxation moves the geometry
    # negligibly there is nothing to keep or revert, and offering the choice is
    # just confusing — see app_runflow._preopt_preview_done.
    app._preopt_actions_box = widgets.HBox(
        [app.preopt_accept_btn, app.preopt_reset_btn],
        layout=layout_fn(gap="8px", margin="6px 0 0"),
    )
    # Whole preview block hidden until the user clicks Preview.
    app.preopt_preview_box = widgets.VBox(
        [
            app.preopt_preview_status,
            app.preopt_preview_output,
            app._preopt_actions_box,
        ],
        layout=layout_fn(display="none", margin="6px 0 4px", max_width="480px"),
    )
    app.preopt_preview_row = widgets.HBox(
        [app.preopt_preview_label, app.preopt_preview_btn],
        layout=layout_fn(align_items="center", gap="10px", margin="6px 0 0"),
    )

    from quantui.config import SOLVENT_OPTIONS as _SOLVENT_OPTS

    # Drop the default Checkbox description gutter + explicit width
    # (style description_width "initial" + indent=False) that produced the
    # indent + horizontal scrollbar.
    app.solvent_cb = widgets.Checkbox(
        value=False,
        description="Implicit solvent (PCM)",
        style={"description_width": "initial"},
        indent=False,
        # Size to the label: per-type reasons ("— Raman is not computed in
        # solvent") were cut off at ipywidgets' 300 px default.
        layout=layout_fn(width="auto"),
    )
    app.solvent_dd = widgets.Dropdown(
        options=list(_SOLVENT_OPTS.keys()),
        value="Water",
        description="Solvent:",
        style={"description_width": "70px"},
        layout=layout_fn(width="200px", display="none"),
    )

    app.calc_type_dd = widgets.Dropdown(
        options=[
            "Single Point",
            "Geometry Opt",
            "Transition State",
            "IRC",
            "Frequency",
            "UV-Vis (TD-DFT)",
            "NMR Shielding",
            "PES Scan",
            "Reorganization Energy",
        ],
        value="Single Point",
        description="Calc. Type:",
        style={"description_width": "100px"},
        layout=layout_fn(width="310px"),
    )
    app.fmax_fi = widgets.BoundedFloatText(
        value=default_fmax,
        min=0.001,
        max=1.0,
        step=0.005,
        description="Force limit (eV/Å):",
        style={"description_width": "130px"},
        layout=layout_fn(width="270px"),
    )
    app.max_steps_si = widgets.BoundedIntText(
        value=default_opt_steps,
        min=10,
        max=1000,
        description="Max steps:",
        style={"description_width": "100px"},
        layout=layout_fn(width="200px"),
    )
    # Atoms held fixed during a Geometry Opt: 1-based, ranges ok.
    app.frozen_atoms_txt = widgets.Text(
        value="",
        placeholder="e.g. 1, 2, 5-7",
        description="Freeze atoms:",
        tooltip=(
            "Atom numbers kept fixed while the rest of the structure is "
            "optimized (constrained optimization). Leave empty to optimize "
            "every atom. The Edit Structure panel can fill this from picks."
        ),
        style={"description_width": "100px"},
        layout=layout_fn(width="330px"),
    )
    # Geometry Opt: symmetrize the start to its point group and keep it.
    app.keep_symmetry_cb = widgets.Checkbox(
        value=False,
        description="Keep symmetry",
        indent=False,
        tooltip=(
            "Symmetrize the starting structure to its point group (atoms "
            "within 0.01 Å of symmetric positions) and keep that point group "
            "at every optimization step. A structure with no symmetry (C1) "
            "has nothing to keep."
        ),
        layout=layout_fn(width="auto"),
    )
    app.nstates_si = widgets.BoundedIntText(
        value=10,
        min=1,
        max=50,
        description="Excited states:",
        style={"description_width": "100px"},
        layout=layout_fn(width="180px"),
    )

    # Seed geometry — shared across Geometry Opt / Frequency / UV-Vis (TD-DFT):
    # start a run from a previously optimised geometry instead of the current
    # molecule (e.g. optimise cheaply, then refine at a higher level of
    # theory). Only one of these three calc types is ever visible at a time,
    # so ONE widget group is built here and referenced under all three
    # historical per-calc-type attribute names below — this used to be three
    # near-identical widget groups. Real object count is one; the aliases exist so app.py, app_runflow.py,
    # and the existing per-calc-type tests keep working unchanged.
    app._seed_dd = widgets.Dropdown(
        options=[("(use current molecule)", "")],
        description="Start from:",
        style={"description_width": "110px"},
        # max_width: long History labels stretched it across the page.
        layout=layout_fn(
            width="auto", flex="1 1 auto", min_width="260px", max_width="620px"
        ),
        tooltip=(
            "Optionally start from a previous result: Geo Opt final geometry, "
            "or a Frequency result perturbed along a normal mode (imaginary "
            "modes help leave a saddle point)"
        ),
    )
    app._freq_perturb_mode_dd = widgets.Dropdown(
        description="Perturb mode:",
        options=[],
        style={"description_width": "90px"},
        layout=layout_fn(width="360px"),
        tooltip="Normal mode to displace along when a Frequency result is selected as seed",
    )
    app._freq_perturb_fraction = widgets.BoundedFloatText(
        value=0.75,
        min=0.05,
        max=1.0,
        step=0.05,
        description="Scale:",
        style={"description_width": "40px"},
        layout=layout_fn(width="120px"),
        tooltip=(
            "Fraction of 0.4 Å: the total length of the step taken along "
            "the selected (normalised) mode"
        ),
    )
    app._freq_perturb_box = widgets.HBox(
        [app._freq_perturb_mode_dd, app._freq_perturb_fraction],
        layout=layout_fn(
            align_items="center",
            gap="8px",
            width="100%",
            display="none",
        ),
    )
    app._seed_refresh_btn = widgets.Button(
        description="",
        icon="refresh",
        layout=layout_fn(width="32px", height="32px", padding="0"),
        tooltip="Refresh the list of saved geometry optimisations",
    )
    app._seed_note = widgets.HTML("")
    app._geo_seed_dd = app._freq_seed_dd = app._tddft_seed_dd = app._seed_dd
    app._geo_seed_refresh_btn = app._freq_seed_refresh_btn = (
        app._tddft_seed_refresh_btn
    ) = app._seed_refresh_btn
    app._geo_seed_note = app._freq_seed_note = app._tddft_seed_note = app._seed_note

    # Thermochemistry sigma for a Frequency run (audit SCF-4): 0 = detect it.
    app._freq_sigma_si = widgets.BoundedIntText(
        value=0,
        min=0,
        max=120,
        step=1,
        description="Symmetry number σ:",
        tooltip=SIGMA_OVERRIDE_TOOLTIP,
        style={"description_width": "130px"},
        layout=layout_fn(width="210px"),
    )
    app._freq_sigma_note = widgets.HTML(
        f'<span style="color:{_theme.css.TEXT_SECONDARY};font-size:12px">'
        "0 = detect from the point group (thermochemistry only).</span>"
    )

    app._freq_preopt_cb = widgets.Checkbox(
        value=False,
        description="Geometry optimization before calculation (QM, slower)",
        style={"description_width": "initial"},
        indent=False,
        layout=layout_fn(width="auto"),
    )

    app._scan_type_dd = widgets.Dropdown(
        options=["Bond", "Angle", "Dihedral"],
        value="Bond",
        description="Scan type:",
        style={"description_width": "80px"},
        layout=layout_fn(width="220px"),
    )
    atom_idx_layout = layout_fn(width="155px")
    atom_idx_style = {"description_width": "50px"}
    _scan_atom_opts = [("1", 1), ("2", 2)]
    app._scan_atom1 = widgets.Dropdown(
        options=_scan_atom_opts,
        value=1,
        description="Atom 1:",
        style=atom_idx_style,
        layout=atom_idx_layout,
    )
    app._scan_atom2 = widgets.Dropdown(
        options=_scan_atom_opts,
        value=2,
        description="Atom 2:",
        style=atom_idx_style,
        layout=atom_idx_layout,
    )
    app._scan_atom3 = widgets.Dropdown(
        options=_scan_atom_opts + [("3", 3)],
        value=3,
        description="Atom 3:",
        style=atom_idx_style,
        layout=atom_idx_layout,
    )
    app._scan_atom4 = widgets.Dropdown(
        options=_scan_atom_opts + [("3", 3), ("4", 4)],
        value=4,
        description="Atom 4:",
        style=atom_idx_style,
        layout=atom_idx_layout,
    )
    app._scan_atom34_box = widgets.HBox(
        [app._scan_atom3, app._scan_atom4],
        layout=layout_fn(gap="4px"),
    )
    app._scan_atom_list_html = widgets.HTML(
        value=(
            f'<span style="font-size:12px;color:{_theme.css.TEXT_SECONDARY}">'
            "Load a molecule to see atom numbers.</span>"
        )
    )
    app._scan_coord_summary = widgets.HTML(value="")
    app._scan_suggest_btn = widgets.Button(
        description="Suggest range",
        icon="magic",
        tooltip="Fill Start/Stop from the current geometry",
        layout=layout_fn(width="130px"),
    )
    app._scan_start = widgets.FloatText(
        value=0.8,
        step=0.1,
        description="Start:",
        style={"description_width": "40px"},
        layout=layout_fn(width="140px"),
    )
    app._scan_stop = widgets.FloatText(
        value=2.0,
        step=0.1,
        description="Stop:",
        style={"description_width": "40px"},
        layout=layout_fn(width="140px"),
    )
    app._scan_steps = widgets.BoundedIntText(
        value=10,
        min=2,
        max=100,
        description="Points:",
        style={"description_width": "50px"},
        layout=layout_fn(width="120px"),
    )
    app._scan_unit_lbl = widgets.HTML(
        f'<span style="font-size:12px;color:{_theme.css.TEXT_SECONDARY}">Å</span>'
    )
    app._scan_current_value_html = widgets.HTML(value="")
    app._scan_pick_readout = widgets.HTML(
        value=(
            f'<span style="font-size:12px;color:{_theme.css.TEXT_SECONDARY}">'
            "Click atoms in the 3D viewer (py3Dmol) to fill the fields.</span>"
        )
    )
    app._scan_pick_clear_btn = widgets.Button(
        description="Clear picks",
        icon="eraser",
        layout=layout_fn(width="110px"),
        tooltip="Clear click-to-pick progress",
    )
    app._scan_help_btn = widgets.Button(
        description="?",
        layout=layout_fn(width="28px", height="28px", padding="0"),
        tooltip="PES Scan setup help",
    )
    app._scan_preopt_note = widgets.HTML(
        value=(
            f'<span style="font-size:12px;color:{_theme.css.TEXT_SECONDARY}">'
            "Each scan point runs its own constrained optimization.</span>"
        )
    )
    app._scan_seed_dd = widgets.Dropdown(
        options=[("(use current molecule)", "")],
        value="",
        description="Start from:",
        style={"description_width": "80px"},
        layout=layout_fn(width="auto", flex="1 1 auto", max_width="620px"),
        tooltip="Optional optimized geometry from history",
    )
    app._scan_seed_refresh_btn = widgets.Button(
        description="",
        icon="refresh",
        layout=layout_fn(width="32px", height="28px", padding="0"),
        tooltip="Refresh seed geometry list",
    )
    app._scan_suggest_around_btn = widgets.Button(
        description="± around current",
        icon="crosshairs",
        tooltip="Set Start/Stop in a window around the current coordinate value",
        layout=layout_fn(width="150px"),
    )
    app._scan_around_margin = widgets.BoundedFloatText(
        value=20.0,
        min=0.1,
        max=180.0,
        step=1.0,
        description="± window:",
        style={"description_width": "72px"},
        layout=layout_fn(width="170px"),
        tooltip="Half-width for ± around current (° for angle/dihedral; % of current for bond)",
    )
    app._scan_around_margin_unit = widgets.HTML(
        value=f'<span style="font-size:12px;color:{_theme.css.TEXT_SLATE}">°</span>'
    )
    app._scan_grid_dd = widgets.Dropdown(
        options=[("Linear spacing", "linear"), ("Log spacing (bond)", "log")],
        value="linear",
        description="Grid:",
        style={"description_width": "40px"},
        layout=layout_fn(width="200px"),
    )
    app._scan_pick_inbox = widgets.Textarea(
        value="", layout=layout_fn(width="1px", height="1px", visibility="hidden")
    )
    app._scan_pick_inbox.add_class("quantui-pes-pick-inbox")
    app._scan_pick_bridge = widgets.Output(
        layout=layout_fn(width="1px", height="1px", visibility="hidden")
    )
    app._scan_plotly_note = widgets.HTML(
        value=(
            f'<span style="font-size:12px;color:{_theme.css.TEXT_MUTED_LIGHT};'
            f'display:none">Number labels in the viewer require py3Dmol — '
            f"switch backends above or use the atom list.</span>"
        )
    )

    # NMR: opt-in spin-spin coupling constants (several times the cost).
    app._nmr_j_cb = widgets.Checkbox(
        value=False,
        description="Also compute J couplings (slower)",
        indent=False,
        layout=layout_fn(width="auto"),
        tooltip="Spin-spin coupling constants J (Hz) for H–H, C–H and C–C "
        "pairs (FC + SD + PSO + DSO); several times the cost of the shifts",
    )

    # 2-D relaxed scan: a second coordinate, hidden until switched on.
    from quantui.app_pes2d import build_scan2d_widgets

    build_scan2d_widgets(app, layout_fn)

    # Reorganization energy (Marcus 4-point). The mode selector chooses which
    # charge-transfer channel(s) to compute; "Both" shares the neutral geometry
    # optimization across the hole and electron channels.
    app._reorg_mode_dd = widgets.Dropdown(
        options=[
            ("Both (hole + electron)", "both"),
            ("Hole (cation, +1)", "hole"),
            ("Electron (anion, −1)", "electron"),
        ],
        value="both",
        description="Channel:",
        style={"description_width": "80px"},
        layout=layout_fn(width="320px"),
        tooltip="Which reorganization energy channel(s) to compute",
    )
    # Transition State: its own force threshold, tighter than a
    # minimization's, so switching calc types never changes the other's.
    from quantui.ts_search import DEFAULT_TS_FMAX, sella_available

    app._ts_fmax_fi = widgets.BoundedFloatText(
        value=DEFAULT_TS_FMAX,
        min=0.001,
        max=0.2,
        step=0.005,
        description="Force limit (eV/Å):",
        style={"description_width": "130px"},
        layout=layout_fn(width="250px"),
    )
    _ts_avail = (
        ""
        if sella_available()
        else (
            f'<br><span style="color:{_theme.css.ACCENT_WARNING}">⚠ Needs the '
            "optional Sella package, which is not installed here: "
            '<code>pip install "quantui[ts]"</code></span>'
        )
    )
    app._ts_note = widgets.HTML(
        f'<span style="color:{_theme.css.TEXT_SECONDARY};font-size:12px">'
        "Finds a saddle point near this geometry, then checks it has exactly "
        "<b>one imaginary frequency</b>. Start near the barrier top (e.g. the "
        "highest PES-scan point), or give a <b>product</b> below to build the "
        "starting guess from reactant + product." + _ts_avail + "</span>"
    )
    # Optional product structure (TS.4, interpolated guess): the current
    # molecule is the reactant; the run interpolates to the product (IDPP)
    # and starts the search from the highest-energy image.
    from quantui.ts_guess import DEFAULT_N_IMAGES, MAX_N_IMAGES, MIN_N_IMAGES

    app._ts_product_dd = widgets.Dropdown(
        options=[
            ("(none — search from the current geometry)", ""),
            ("Paste product XYZ…", TS_PRODUCT_XYZ),
        ],
        value="",
        description="Product:",
        style={"description_width": "110px"},
        layout=layout_fn(
            width="auto", flex="1 1 auto", min_width="260px", max_width="620px"
        ),
        tooltip=(
            "Optional product structure. The current molecule is the reactant; "
            "the run builds the starting guess from the path between them."
        ),
    )
    app._ts_product_refresh_btn = widgets.Button(
        description="",
        icon="refresh",
        layout=layout_fn(width="32px", height="28px", padding="0"),
        tooltip="Refresh the list of saved Geometry Opt results",
    )
    app._ts_product_xyz = widgets.Textarea(
        value="",
        placeholder=(
            "Product XYZ: the same atoms in the same order as the current "
            "molecule, e.g.\nC  0.000  0.000  0.000\nN  0.000  0.000  1.169\n"
            "H  0.000  0.000  2.164"
        ),
        layout=layout_fn(width="440px", height="110px", display="none"),
    )
    app._ts_n_images_si = widgets.BoundedIntText(
        value=DEFAULT_N_IMAGES,
        min=MIN_N_IMAGES,
        max=MAX_N_IMAGES,
        description="Images:",
        style={"description_width": "110px"},
        layout=layout_fn(width="190px", display="none"),
        tooltip=(
            "Interpolated geometries between reactant and product; each costs "
            "one single point (plus two for the endpoints)"
        ),
    )
    app._ts_product_note = widgets.HTML("")

    app._irc_note = widgets.HTML(
        f'<span style="color:{_theme.css.TEXT_SECONDARY};font-size:12px">'
        "Follows the <b>reaction path</b> downhill from a transition state in "
        "both directions, to the two minima it connects. Pick your Transition "
        "State result under <b>Start from</b> and keep its method and basis. "
        "The step limit applies to each direction." + _ts_avail + "</span>"
    )

    app._reorg_note = widgets.HTML(
        f'<span style="color:{_theme.css.TEXT_SECONDARY};font-size:12px">'
        "Four-point scheme for λ: optimizes the neutral and ion, then four "
        "single points (2–3 optimizations, so slower).</span>"
    )

    app.calc_extra_opts = widgets.VBox([])
    from .app_scf_options import build_scf_options

    build_scf_options(app, layout_fn=layout_fn)

    app.method_help_btn = widgets.Button(
        description="?",
        button_style="",
        layout=layout_fn(width="28px", height="28px", padding="0"),
        tooltip="RHF vs UHF — opens Help tab",
    )
    app.basis_help_btn = widgets.Button(
        description="?",
        button_style="",
        layout=layout_fn(width="28px", height="28px", padding="0"),
        tooltip="Choosing a basis set — opens Help tab",
    )
    app.calc_type_help_btn = widgets.Button(
        description="?",
        button_style="",
        layout=layout_fn(width="28px", height="28px", padding="0"),
        tooltip="What each calculation type computes — opens Help tab",
    )

    app.run_btn = widgets.Button(
        description="Run Calculation",
        button_style="success",
        icon="play",
        disabled=True,
        layout=layout_fn(width="200px", height="36px"),
    )
    app.run_status = widgets.Label()
    app.run_status.add_class("quantui-run-status")  # wraps (UX-6)
    # Live elapsed-time chip next to the status text — a bg-thread
    # ticker updates it every ~1 s while a calc runs, so even a fully silent
    # native phase (first gradient / Hessian) visibly advances.
    app._run_elapsed_lbl = widgets.HTML(value="")

    # Optional job folder / SLURM job name. Shown only in
    # SLURM mode; blank uses <formula>_<calc>_<method>_<basis>.
    app._slurm_job_name_txt = widgets.Text(
        value="",
        placeholder="default: <formula>_<calc>_<method>_<basis>",
        description="Job name:",
        style={"description_width": "80px"},
        layout=layout_fn(width="460px"),
        tooltip=(
            "Names this job's folder and its SLURM job. A name already in use "
            "gets _2, _3, ... appended."
        ),
    )
    app._slurm_job_name_row = widgets.VBox(
        [
            app._slurm_job_name_txt,
            widgets.HTML(
                f'<div style="font-size:12px;color:{_theme.css.TEXT_SUBTLE};'
                'margin:0 0 6px 84px">Optional. Letters, digits, - and _ are kept; '
                "other characters become _.</div>"
            ),
        ],
        layout=layout_fn(display="none"),
    )

    app._slurm_job_banner = widgets.HTML(value="", layout=layout_fn(display="none"))
    app._slurm_reconnect_btn = widgets.Button(
        description="View SLURM progress",
        button_style="info",
        icon="refresh",
        layout=layout_fn(width="200px", height="32px", display="none"),
    )

    # Gracefully stops a running calculation at the next SCF cycle / opt step.
    # Disabled unless a calc is in flight (toggled by _do_run).
    app.cancel_btn = widgets.Button(
        description="Cancel",
        button_style="",
        icon="stop",
        disabled=True,
        layout=layout_fn(width="110px", height="36px"),
        tooltip=("Stop the running calculation at the next SCF cycle / optimizer step"),
    )

    # Red only while there is something to cancel; a disabled "danger" button
    # still read as live.
    def _cancel_style(change: Any) -> None:
        app.cancel_btn.button_style = "" if change["new"] else "danger"

    app.cancel_btn.observe(app._safe_cb(_cancel_style), names="disabled")

    # One-click fix shown only when a metal's basis blocks the run.
    # Hidden until the pre-run guard reveals it; sets the basis to def2-SVP.
    app.basis_fix_btn = widgets.Button(
        description="Switch basis to def2-SVP",
        button_style="warning",
        icon="wrench",
        layout=layout_fn(width="220px", height="36px", display="none"),
        tooltip="Set the basis set to def2-SVP, which covers transition metals",
    )

    app.log_clear_btn = widgets.Button(
        description="Clear",
        button_style="",
        icon="times",
        layout=layout_fn(width="90px", height="26px"),
        tooltip="Clear calculation output (disabled while a calc is running)",
    )

    app.accumulate_btn = widgets.Button(
        description="Add to Comparison",
        button_style="info",
        icon="plus",
        disabled=True,
        layout=layout_fn(width="190px"),
    )
    app.clear_btn = widgets.Button(
        description="Clear",
        button_style="warning",
        icon="trash",
        layout=layout_fn(width="100px"),
    )
    app.export_btn = widgets.Button(
        description="Export Script",
        button_style="",
        icon="download",
        disabled=True,
        layout=layout_fn(width="160px"),
    )
    app.export_gjf_btn = widgets.Button(
        description="Export Gaussian input (.gjf)",
        icon="download",
        disabled=True,
        tooltip=(
            "A Gaussian-format input file (.gjf) with this method, basis, "
            "calculation type and solvent, for use with other software."
        ),
        layout=layout_fn(width="230px"),
    )
    app.export_status = widgets.Label()
    rdkit_tip = (
        "" if rdkit_available else "Requires RDKit (conda install -c conda-forge rdkit)"
    )
    app.export_xyz_btn = widgets.Button(
        description="Export XYZ",
        icon="download",
        disabled=True,
        layout=layout_fn(width="130px"),
    )
    app.export_mol_btn = widgets.Button(
        description="Export MOL",
        icon="download",
        disabled=True,
        tooltip=rdkit_tip,
        layout=layout_fn(width="130px"),
    )
    app.export_pdb_btn = widgets.Button(
        description="Export PDB",
        icon="download",
        disabled=True,
        tooltip=rdkit_tip,
        layout=layout_fn(width="130px"),
    )
    app.struct_export_status = widgets.Label()
    # Zip the entire result folder for emailing /
    # attaching to a writeup. Disabled until ``_last_result_dir`` is set.
    app._export_bundle_btn = widgets.Button(
        description="Export bundle (.zip)",
        icon="file-archive-o",
        disabled=True,
        tooltip=(
            "Zip the entire result folder (geometry, log, orbitals, cubes, "
            "spectra) for sharing."
        ),
        layout=layout_fn(width="180px"),
    )
    app._export_bundle_status = widgets.Label()
    app._download_html = widgets.HTML(value="", layout=layout_fn(margin="6px 0 0 0"))


def completion_status_html(*, warned: bool) -> str:
    """The completion banner's leading status words (UX-2)."""
    if warned:
        return (
            f'<span style="color:{_theme.css.ACCENT_WARNING};font-weight:600;'
            'font-size:13px">&#9888; Completed with warnings — </span>'
        )
    return (
        f'<span style="color:{_theme.css.ACCENT_SUCCESS};font-weight:600;font-size:13px">'
        "✓ Calculation complete — </span>"
    )


def build_theme_selector(app: Any, *, layout_fn: Any) -> None:
    """Build the theme selector widgets and apply default theme CSS."""
    app._theme_style = widgets.Output(
        layout=layout_fn(height="0px", overflow="hidden", margin="0", padding="0")
    )
    # A status indicator, not a control (UX-4): plain HTML, so it is not a
    # Tab stop and does not look clickable. It shows the same job state as
    # the workspace footer (app_workspace.job_state), so the two always agree.
    # Kept under its old name: app_viewer hides it in viewer mode.
    from quantui.app_workspace import status_chip_html

    app._activity_btn = widgets.HTML(
        value=status_chip_html("idle", "Idle"),
        layout=layout_fn(margin="0 8px 0 0"),
    )
    app._activity_btn.add_class("quantui-status-chip")
    default_palette = getattr(app, "_user_settings", None)
    initial = (
        default_palette.theme.palette
        if default_palette is not None
        else _theme.DEFAULT_PALETTE_ID
    )
    initial = _theme.resolve_palette_id(initial)
    if initial not in _theme.PALETTE_IDS:
        initial = _theme.DEFAULT_PALETTE_ID
    app.theme_btn = widgets.Dropdown(
        options=list(_theme.PALETTE_IDS),
        value=initial,
        description="Theme:",
        style={"description_width": "48px"},
        layout=layout_fn(width="200px", margin="0"),
    )
    with app._theme_style:
        display(HTML(app._theme_css(initial)))


def build_welcome_header(app: Any, *, layout_fn: Any = None) -> None:
    """Build the QuantUI welcome banner.

    Third iteration (2026-05-25): the
    ``<img src="data:image/svg+xml;base64,...">`` approach failed too
    — Voilà's HTML sanitizer (stricter than JupyterLab's) strips
    ``data:`` URIs from ``<img src>`` attributes. The third iteration
    uses ``widgets.Image(value=svg_bytes, format="svg+xml")`` which
    routes the SVG through Jupyter's binary widget channel, bypassing
    the HTML sanitizer entirely. CSS animations inside the SVG still
    run because the front-end serves it as an external SVG document.

    The original ``_welcome_html`` widget remains (the exit handler at
    ``app_runflow.on_exit_clicked`` rewrites its ``.value`` with the
    shutdown message; an HBox-based wrapper would break that path).
    A new ``_welcome_header`` HBox combines the logo widget + text
    widget for the display() entry point.
    """
    # Full SVG. Includes the orbital animations ported from
    # ``docs/logo.svg`` — three rings spinning at 9 s / 13 s reverse /
    # 17 s with prefers-reduced-motion respected.
    _logo_svg_raw = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 280 280">'
        "<defs>"
        "<style>"
        ".qring{transform-origin:140px 140px}"
        ".qring--1{animation:qspin1 9s linear infinite}"
        ".qring--2{animation:qspin2 13s linear infinite reverse;"
        "transform:rotate(60deg)}"
        ".qring--3{animation:qspin3 17s linear infinite;"
        "transform:rotate(120deg)}"
        "@keyframes qspin1{to{transform:rotate(360deg)}}"
        "@keyframes qspin2{to{transform:rotate(-300deg)}}"
        "@keyframes qspin3{to{transform:rotate(480deg)}}"
        "@media (prefers-reduced-motion:reduce){"
        ".qring{animation-play-state:paused}}"
        "</style>"
        '<filter id="q-glow" x="-50%" y="-50%" width="200%" height="200%">'
        '<feGaussianBlur stdDeviation="7" result="blur"/>'
        "<feMerge>"
        '<feMergeNode in="blur"/><feMergeNode in="SourceGraphic"/>'
        "</feMerge></filter>"
        '<filter id="q-halo" x="-80%" y="-80%" width="260%" height="260%">'
        '<feGaussianBlur stdDeviation="22" result="blur"/>'
        "<feMerge>"
        '<feMergeNode in="blur"/><feMergeNode in="SourceGraphic"/>'
        "</feMerge></filter>"
        "</defs>"
        '<circle cx="140" cy="140" r="48"'
        ' fill="rgba(37,99,235,0.20)" filter="url(#q-halo)"/>'
        '<g class="qring qring--1">'
        '<ellipse cx="140" cy="140" rx="115" ry="33" fill="none"'
        ' stroke="#0891b2" stroke-width="1.4" opacity="0.70"/>'
        '<circle cx="255" cy="140" r="5.5" fill="#67e8f9"/>'
        "</g>"
        '<g class="qring qring--2">'
        '<ellipse cx="140" cy="140" rx="115" ry="33" fill="none"'
        ' stroke="#0891b2" stroke-width="1.4" opacity="0.55"/>'
        '<circle cx="255" cy="140" r="4.5" fill="#93c5fd"/>'
        "</g>"
        '<g class="qring qring--3">'
        '<ellipse cx="140" cy="140" rx="115" ry="33" fill="none"'
        ' stroke="#3b82f6" stroke-width="1.4" opacity="0.42"/>'
        '<circle cx="255" cy="140" r="4" fill="#60a5fa"/>'
        "</g>"
        '<circle cx="140" cy="140" r="20"'
        ' fill="rgba(37,99,235,0.25)" filter="url(#q-glow)"/>'
        f'<circle cx="140" cy="140" r="14"'
        f' fill="{_theme.ACCENT_INFO}" filter="url(#q-glow)"/>'
        '<circle cx="140" cy="140" r="8" fill="#60a5fa"/>'
        '<circle cx="137" cy="137" r="3" fill="rgba(255,255,255,0.45)"/>'
        "</svg>"
    )
    # widgets.Image takes the raw SVG bytes and serves them as
    # ``format="svg+xml"`` over Jupyter's BINARY widget channel — no
    # HTML sanitizer touches the bytes, no ``data:`` URI restriction.
    # The browser renders the SVG natively as an image (CSS animations
    # inside the SVG still play).
    app._welcome_logo = widgets.Image(
        value=_logo_svg_raw.encode("utf-8"),
        format="svg+xml",
        width=44,
        height=44,
    )
    # Dark palettes put a soft light disc behind it (theme.logo_css): the
    # blue core read as a dim dot on navy (UX-35).
    app._welcome_logo.add_class(_theme.LOGO_CLASS)

    # Text-only HTML. ``_welcome_html`` is kept as a pure HTML widget so
    # ``app_runflow.on_exit_clicked`` can still ``.value = ...`` it with
    # the shutdown message.
    # One line: the 44 px title, tagline and a help line used
    # ~180 px, so at 1024 x 768 the first screen held no controls at all.
    text_html = (
        '<div style="display:flex;align-items:baseline;flex-wrap:wrap;gap:4px 14px">'
        '<span style="font-size:26px;font-weight:700;letter-spacing:-0.4px;'
        f'color:{_theme.css.TEXT_STRONG};line-height:1.1">QuantUI</span>'
        f'<span style="font-size:15px;color:{_theme.css.TEXT_SLATE_DARK}">'
        "Free, open, and interactive quantum chemistry</span>"
        f'<span style="font-size:12px;color:{_theme.css.TEXT_SUBTLE}">'
        f"v{quantui.__version__}</span>"
        "</div>"
    )
    app._welcome_html = widgets.HTML(value=text_html)

    # Container that combines logo + text. ``display()`` mounts this
    # instead of ``_welcome_html`` directly (see app.py:1001).
    _layout = (
        layout_fn if layout_fn is not None else (lambda **kw: widgets.Layout(**kw))
    )
    app._welcome_header = widgets.HBox(
        [app._welcome_logo, app._welcome_html],
        layout=_layout(
            align_items="center",
            justify_content="flex-start",
            padding="8px 4px 8px",
            margin="0",
        ),
    )


def _isosurfaces_available() -> bool:
    """True when PySCF (which computes every cube file) is installed."""
    try:
        from quantui.engines import is_pyscf_available

        return bool(is_pyscf_available())
    except Exception:  # noqa: BLE001 — treat as unavailable
        return False


def build_molecule_section(
    app: Any,
    *,
    layout_fn: Any,
    pubchem_available: bool,
    visualization_available: bool,
) -> None:
    """Build molecule input widgets and collapsed summary container."""
    # ── Library browse/search — category filter + search + results.
    cat_opts = [("All categories", "")] + [
        (_category_label(c), c) for c in _ml.categories()
    ]
    app.lib_category_dd = widgets.Dropdown(
        options=cat_opts,
        value="",
        description="Category:",
        style={"description_width": "70px"},
        layout=layout_fn(width="260px"),
    )
    app.lib_search_txt = widgets.Text(
        placeholder="search name or formula (e.g. aspirin, C6H6)",
        continuous_update=False,  # fire on Enter/blur, not per keystroke
        layout=layout_fn(width="300px"),
    )
    init_opts, init_note = library_result_options()
    app.lib_results_dd = widgets.Dropdown(
        options=init_opts,
        value="",
        description="Molecule:",
        style={"description_width": "70px"},
        layout=layout_fn(width="420px"),
    )
    app.lib_count_lbl = widgets.HTML(
        f'<span style="color:{_theme.css.TEXT_MUTED};font-size:12px">{init_note}</span>'
    )

    app.xyz_area = widgets.Textarea(
        placeholder=(
            "Paste XYZ coordinates (symbol  x  y  z):\n"
            "O  0.000  0.000  0.000\n"
            "H  0.757  0.587  0.000\n"
            "H -0.757  0.587  0.000"
        ),
        layout=layout_fn(width="440px", height="130px"),
    )
    app.xyz_btn = widgets.Button(
        description="Load XYZ", button_style="info", icon="upload"
    )
    # HTML on its own row (not a Label beside the buttons): an error lists
    # every bad line and must wrap, not run off the panel (UX-16).
    app.xyz_msg = widgets.HTML(value="", layout=layout_fn(width="100%"))

    # File upload: the bytes travel over the widget
    # channel, so it works on a remote Voilà/OnDemand session too.
    from quantui.structure_upload import SUPPORTED_SUFFIXES as _UPLOAD_SUFFIXES

    app.structure_upload = widgets.FileUpload(
        accept=",".join(_UPLOAD_SUFFIXES),
        multiple=False,
        description="Choose file",
        layout=layout_fn(width="180px"),
    )
    app.upload_msg = widgets.HTML(value="")

    build_xyz_interactive_widgets(app, layout_fn=layout_fn)
    try:
        sync_textarea_from_table(app)
    except ValueError:
        pass  # empty atom table ("Add at least one atom") — nothing to sync yet

    app.pubchem_txt = widgets.Text(
        placeholder="name, SMILES, CID, or InChI  (e.g. aspirin, CC(=O)O, 2244)",
        layout=layout_fn(width="380px"),
    )
    app.pubchem_btn = widgets.Button(
        description="Search",
        button_style="info",
        icon="search",
        disabled=not pubchem_available,
        layout=layout_fn(width="100px"),
    )
    app.pubchem_msg = widgets.Label(
        value=(
            ""
            if pubchem_available
            else "PubChem unavailable — check internet connection"
        )
    )
    # Disambiguation pick-list — hidden until a query has >1 match.
    app.pubchem_candidates_dd = widgets.Dropdown(
        options=[("— pick a match —", "")],
        value="",
        description="Matches:",
        style={"description_width": "70px"},
        layout=layout_fn(width="460px"),
    )
    app.pubchem_candidates_dd.layout.display = "none"

    hint = f'<p style="margin:4px 0 8px;color:{_theme.css.TEXT_MUTED};font-size:13px">'
    tab_preset = widgets.VBox(
        [
            widgets.HTML(
                hint + "Search by name or formula, or pick a category. "
                "Works offline.</p>"
            ),
            widgets.HBox([app.lib_category_dd, app.lib_search_txt]),
            app.lib_results_dd,
            app.lib_count_lbl,
        ]
    )
    tab_xyz = widgets.VBox(
        [
            widgets.HTML(
                hint + "Paste coordinates (symbol x y z, in Å) or edit the table. "
                "Charge and multiplicity stay as set below.</p>"
            ),
            app.xyz_area,
            widgets.HBox(
                [app.xyz_btn, app.xyz_cleanup_btn],
                layout=layout_fn(gap="8px", align_items="center", flex_wrap="wrap"),
            ),
            app.xyz_msg,
            app.xyz_table_note,
            app.xyz_table_header,
            app.xyz_table_box,
            widgets.HBox(
                [
                    app.xyz_add_atom_btn,
                    app.xyz_fill_table_btn,
                    app.xyz_apply_table_btn,
                ],
                layout=layout_fn(gap="8px", flex_wrap="wrap"),
            ),
            app.xyz_cleanup_preview_box,
        ]
    )
    tab_pubchem = widgets.VBox(
        [
            widgets.HTML(
                hint + "Name, SMILES, PubChem CID or InChI. Searches online "
                "databases (offline: the bundled library).</p>"
            ),
            widgets.HBox([app.pubchem_txt, app.pubchem_btn]),
            app.pubchem_msg,
            app.pubchem_candidates_dd,
        ]
    )
    tab_upload = widgets.VBox(
        [
            widgets.HTML(
                hint + "XYZ, MOL, SDF, MOL2, PDB, CIF, or Gaussian input/output "
                "(.gjf, .com, .log, .out).</p>"
            ),
            app.structure_upload,
            app.upload_msg,
        ]
    )
    input_tab = widgets.Tab(children=[tab_preset, tab_xyz, tab_pubchem, tab_upload])
    for i, title in enumerate(["Library", "XYZ Input", "Online Search", "Upload File"]):
        input_tab.set_title(i, title)

    app.mol_input_expanded = widgets.VBox(
        [
            widgets.HTML('<h3 style="margin:8px 0 6px">Molecule Input</h3>'),
            input_tab,
        ]
    )
    app.change_mol_btn = widgets.Button(
        description="Change",
        button_style="",
        icon="pencil",
        layout=layout_fn(width="100px", height="32px"),
        tooltip="Re-expand the molecule input panel",
    )
    # Way back from the expanded editor to the compact summary once a molecule
    # is loaded ("Change" used to be one-way).
    app.collapse_mol_btn = widgets.Button(
        description="Done",
        icon="check",
        layout=layout_fn(width="90px", height="30px", margin="4px 0"),
        tooltip="Hide the molecule editor and show the compact summary",
    )
    app.mol_input_collapsed = widgets.HBox(
        [app.mol_summary_compact, app.change_mol_btn],
        layout=layout_fn(align_items="center", gap="12px", padding="6px 0"),
    )
    # Hidden inbox + status for the Calculate-tab preview viewer's Save-PNG
    # button — same bridge as the isosurface/reorg/vib
    # viewers, own class since this slot can be visible at the same time as
    # the Results/Analysis molecule viewers.
    app._mol_calc_png_inbox = widgets.Textarea(
        value="",
        layout=layout_fn(
            width="0px", height="0px", overflow="hidden", margin="0", padding="0"
        ),
    )
    app._mol_calc_png_inbox.add_class(_MOL_CALC_PNG_INBOX_CLASS)
    app._mol_calc_png_status = widgets.HTML(value="")

    # Edit Structure: works on typed atom numbers even
    # without a viewer; clicking atoms needs py3Dmol.
    from quantui.app_structure_edit import build_edit_widgets

    build_edit_widgets(app, layout_fn=layout_fn)
    app.mol_input_container = widgets.VBox(
        mol_input_children(
            app, expanded=True, visualization_available=visualization_available
        ),
        layout=layout_fn(margin="0 0 4px 0"),
    )


def mol_input_children(
    app: Any, *, expanded: bool, visualization_available: bool
) -> list[Any]:
    """Children of ``mol_input_container`` for the expanded or compact view.

    Only the header differs between the two views (full input editor vs the
    one-line summary + Change button). Everything below it — viewer, its PNG
    inbox, backend toggle, style controls, Edit Structure — is shared, and
    must stay that way: when the collapse/expand paths each kept their own
    list, Edit Structure fell out of both.
    """
    if not expanded:
        head = [app.mol_input_collapsed]
    else:
        head = [app.mol_input_expanded, app.mol_info_html]
        if getattr(app, "_molecule", None) is not None:
            head.append(app.collapse_mol_btn)
    children = head + [
        app._mol_calc_png_inbox,
        app.viz_output,
        app._mol_calc_png_status,
    ]
    # Viewer controls, Edit Structure and the force-field clean-up act on a
    # molecule; before one is loaded they were just clutter.
    if getattr(app, "_molecule", None) is None:
        return children
    if app.viz_backend_toggle is not None:
        children.append(app.viz_backend_toggle)
    if visualization_available:
        children.append(app.viz_controls_box)
    children.append(app._edit_accordion)
    # The clean-up changes the geometry, so it lives with the molecule, not
    # in Calculation Setup.
    children += [app.preopt_preview_row, app.preopt_preview_box]
    return children


def build_calc_setup(app: Any, *, layout_fn: Any) -> None:
    """Build the calculation setup panel."""
    app.engine_capability_html = widgets.HTML(value="")
    app.calc_setup_panel = widgets.VBox(
        [
            widgets.HTML('<h3 style="margin:14px 0 6px">Calculation Setup</h3>'),
            app.engine_capability_html,
            widgets.HBox(
                [
                    widgets.VBox(
                        [
                            widgets.HBox(
                                [app.method_dd, app.method_help_btn],
                                layout=layout_fn(align_items="center", gap="4px"),
                            ),
                            widgets.HBox(
                                [app.basis_dd, app.basis_help_btn],
                                layout=layout_fn(align_items="center", gap="4px"),
                            ),
                        ]
                    ),
                    widgets.HTML("&ensp;&ensp;"),
                    widgets.VBox(
                        [
                            widgets.VBox([app.charge_si, app.mult_si]),
                            widgets.HBox(
                                [
                                    app.charge_mult_suggest_btn,
                                    app.charge_mult_apply_btn,
                                ],
                                layout=layout_fn(gap="6px", margin="4px 0 0"),
                            ),
                            app.charge_mult_suggest_output,
                        ]
                    ),
                    widgets.HTML("&ensp;"),
                    # Descriptor cards — to the right of the inputs so
                    # they don't displace charge/multiplicity.
                    app._descriptor_cards_box,
                ],
                layout=layout_fn(flex_wrap="wrap", align_items="flex-start"),
            ),
            app._open_shell_hint,
            app.spin_helper_box,
            widgets.HBox(
                [app.calc_type_dd, app.calc_type_help_btn],
                layout=layout_fn(align_items="center", gap="4px"),
            ),
            app._freq_preopt_cb,
            app.calc_extra_opts,
            widgets.HBox(
                [app.solvent_cb, app.solvent_dd],
                layout=layout_fn(align_items="center", gap="4px"),
            ),
        ]
    )


def build_run_section(app: Any, *, layout_fn: Any) -> None:
    """Build the run panel shown in the Calculate tab."""
    app._engine_run_intro = widgets.HTML(
        f'<p style="color:{_theme.css.TEXT_SECONDARY};font-size:13px;margin:0 0 8px">'
        "The selected quantum engine runs in this kernel. Output appears live "
        "below.</p>"
    )
    app.run_panel = widgets.VBox(
        [
            widgets.HTML('<h3 style="margin:14px 0 6px">Run Calculation</h3>'),
            app._engine_run_intro,
            app.perf_estimate_html,
            app._resume_notice_html,
            app._resume_cb,
            app._slurm_job_name_row,
            app._slurm_job_banner,
            widgets.HBox(
                [app._slurm_reconnect_btn],
                layout=layout_fn(margin="0 0 4px 0"),
            ),
            widgets.HBox(
                [
                    app.run_btn,
                    app.cancel_btn,
                    app.basis_fix_btn,
                    # Status + elapsed/remaining chip stacked vertically so the
                    # timer never crowds/truncates the (longer) status line.
                    widgets.VBox(
                        [app.run_status, app._run_elapsed_lbl],
                        # Takes the rest of the row and may shrink, so a
                        # long status wraps inside it (UX-6).
                        layout=layout_fn(gap="0px", flex="1 1 0%", min_width="0"),
                    ),
                ],
                layout=layout_fn(align_items="center", gap="8px"),
            ),
            widgets.HBox(
                [
                    widgets.HTML(
                        f'<span style="font-size:13px;font-weight:600;color:{_theme.css.TEXT_LABEL}">'
                        "Calculation Output</span>"
                    ),
                    app.log_clear_btn,
                ],
                layout=layout_fn(
                    align_items="center",
                    justify_content="space-between",
                    margin="10px 0 4px",
                    max_width="460px",
                ),
            ),
            app.run_output,
        ]
    )


def _persisted_iso_resolution(app: Any) -> str:
    """The saved isosurface grid preset, or the default if anything is off.

    Read off the app rather than threaded in as a parameter: this builder takes
    no settings arguments, and adding one for a single control would mean
    touching every caller. A missing or invalid value must never stop the panel
    from building — a broken preference should cost the preference, not the UI.
    """
    try:
        return str(app._user_settings.viz.iso_resolution)
    except Exception:  # noqa: BLE001 — settings must never gate widget creation
        return "medium"


def _persisted_ir_axis(app: Any) -> str:
    """The saved IR axis direction, or the default; same contract as above."""
    try:
        return str(app._user_settings.viz.ir_axis)
    except Exception:  # noqa: BLE001 — settings must never gate widget creation
        return "descending"


def build_results_section(app: Any, *, layout_fn: Any) -> None:
    """Build results and analysis tab panels/widgets."""

    def _plot_export_row(prefix: str) -> widgets.HBox:
        fmt_dd = widgets.Dropdown(
            options=[("HTML", "html"), ("PNG", "png")],
            value="html",
            description="Export:",
            style={"description_width": "55px"},
            layout=layout_fn(width="170px"),
        )
        btn = widgets.Button(
            description="Save Plot",
            icon="download",
            layout=layout_fn(width="130px"),
            tooltip="Export the current plot as HTML or PNG",
        )
        # Per-panel "Copy data" button that exports
        # the underlying numerical data to CSV (saved to result_dir) and
        # also attempts to copy to the system clipboard via the browser
        # API. Status widget below is shared with the Save Plot path —
        # whichever action runs last updates the visible status string.
        copy_btn = widgets.Button(
            description="Copy data",
            icon="clipboard",
            layout=layout_fn(width="120px"),
            tooltip=(
                "Save the plot's underlying (x, y) data to CSV in the "
                "result folder and copy it to the system clipboard"
            ),
        )
        status = widgets.HTML(value="", layout=layout_fn(margin="0 0 0 8px"))
        setattr(app, f"_{prefix}_export_fmt_dd", fmt_dd)
        setattr(app, f"_{prefix}_export_btn", btn)
        setattr(app, f"_{prefix}_copy_data_btn", copy_btn)
        setattr(app, f"_{prefix}_export_status", status)
        return widgets.HBox(
            [fmt_dd, btn, copy_btn, status],
            layout=layout_fn(align_items="center", margin="0 0 6px 0", gap="6px"),
        )

    pes_export_row = _plot_export_row("pes")
    app._pes_export_min_btn = widgets.Button(
        description="Save lowest-energy geometry",
        icon="download",
        layout=layout_fn(width="auto"),
        tooltip="Export the lowest-energy scan point as XYZ",
    )
    app._pes_plot_hint = widgets.HTML(
        value=(
            f'<span style="font-size:12px;color:{_theme.css.TEXT_SECONDARY}">'
            "Click a point to jump the Trajectory viewer to that scan step.</span>"
        )
    )
    app._pes_plot_html = widgets.Output(layout=layout_fn(width="100%"))
    app._pes_scan_accordion = widgets.Accordion(
        children=[
            widgets.VBox(
                [
                    pes_export_row,
                    app._pes_export_min_btn,
                    app._pes_plot_hint,
                    app._pes_plot_html,
                ],
                layout=layout_fn(padding="8px"),
            )
        ],
        layout=layout_fn(display="none", margin="8px 0"),
    )
    app._pes_scan_accordion.set_title(0, "PES Energy Profile")
    app._pes_scan_accordion.selected_index = None

    # traj_output is a VBox container (NOT widgets.Output) so widget content
    # can be added as direct children via `traj_output.children = (...)`.
    # Using `widgets.Output` here previously caused widget references inside
    # `with output: display(widget)` to be deferred/asynchronous, leaving the
    # accordion visibly empty even after _show_opt_trajectory logged success.
    app.traj_output = widgets.VBox(layout=layout_fn(margin="0"))
    # The trajectory viewer and its stepper controls live for the app's
    # lifetime (each render refills them) so the workspace can move the
    # viewer into the pane while the controls stay in the panel
    # (app_pane_views). min_height, not height: the framed fragment would
    # lose its bottom border.
    app._traj_viewer_output = widgets.Output(
        layout=layout_fn(
            min_height="420px", width="100%", max_width="500px", overflow="hidden"
        )
    )
    app._traj_controls_output = widgets.Output(layout=layout_fn(margin="0"))
    app.traj_accordion = widgets.Accordion(
        children=[app.traj_output],
        layout=layout_fn(display="none", margin="8px 0"),
    )
    app.traj_accordion.set_title(0, "Trajectory Viewer")
    app.traj_accordion.selected_index = None
    app.traj_accordion.observe(
        app._safe_cb(app._on_traj_expand), names=["selected_index"]
    )

    app.vib_mode_dd = widgets.Dropdown(
        description="Mode:",
        options=[],
        style={"description_width": "50px"},
        layout=layout_fn(width="360px"),
    )
    # Prev/next arrow buttons for one-step navigation through modes. Click
    # handlers step ``vib_mode_dd.value`` to the adjacent option; the
    # existing dropdown observer then drives the re-render. Mirrors the
    # trajectory-viewer prev/next pattern.
    app.vib_prev_btn = widgets.Button(
        icon="arrow-left",
        tooltip="Previous mode",
        layout=layout_fn(width="40px", margin="0 4px 0 0"),
        disabled=True,
    )
    app.vib_next_btn = widgets.Button(
        icon="arrow-right",
        tooltip="Next mode",
        layout=layout_fn(width="40px", margin="0 8px 0 4px"),
        disabled=True,
    )
    vib_mode_row = widgets.HBox(
        [app.vib_prev_btn, app.vib_mode_dd, app.vib_next_btn],
        layout=layout_fn(align_items="center", margin="0 0 4px 0"),
    )
    # Amplitude + displacement arrows (live on the py3Dmol viewer, camera kept).
    app._vib_amp_slider = widgets.FloatSlider(
        value=0.4,
        min=0.1,
        max=1.5,
        step=0.05,
        description="Amplitude:",
        readout_format=".2f",
        continuous_update=False,
        tooltip="How far the atoms swing in the animation (and export).",
        style={"description_width": "75px"},
        layout=layout_fn(width="300px"),
    )
    app._vib_arrows_cb = widgets.Checkbox(
        value=False,
        description="Displacement arrows",
        indent=False,
        tooltip="Show each atom's direction of motion in this mode.",
        layout=layout_fn(width="200px"),
    )
    vib_appearance_row = widgets.HBox(
        [app._vib_amp_slider, app._vib_arrows_cb],
        layout=layout_fn(align_items="center", margin="0 0 4px 0"),
    )
    app._vib_mode_table = widgets.HTML(value="")
    # Thermochemistry at any T/P, recomputed from the stored frequencies.
    app._thermo_T = widgets.BoundedFloatText(
        value=298.15,
        min=1.0,
        max=5000.0,
        step=10.0,
        description="T (K):",
        style={"description_width": "45px"},
        layout=layout_fn(width="170px"),
    )
    app._thermo_P = widgets.BoundedFloatText(
        value=1.0,
        min=0.0001,
        max=1000.0,
        step=0.1,
        description="P (atm):",
        style={"description_width": "55px"},
        layout=layout_fn(width="170px"),
    )
    # Rotational symmetry number override (audit SCF-4): 0 = detect it.
    app._thermo_sigma = widgets.BoundedIntText(
        value=0,
        min=0,
        max=120,
        step=1,
        description="σ:",
        tooltip=SIGMA_OVERRIDE_TOOLTIP,
        style={"description_width": "20px"},
        layout=layout_fn(width="110px"),
    )
    app._thermo_html = widgets.HTML(value="")
    app._thermo_box = widgets.VBox(
        [
            widgets.HTML(
                f'<div style="font-size:15px;color:{_theme.css.TEXT_STRONG};'
                'font-weight:600;margin:4px 0 4px">Thermochemistry</div>'
            ),
            widgets.HBox([app._thermo_T, app._thermo_P, app._thermo_sigma]),
            app._thermo_html,
        ],
        layout=layout_fn(display="none", margin="8px 0 0 0"),
    )
    app._vib_apply_mode_btn = widgets.Button(
        description="Use mode → new Frequency calc",
        icon="share",
        # Shown only when there are imaginary modes to step off;
        # align_self keeps it button-sized instead of stretching full width.
        layout=layout_fn(
            width="auto", margin="0 0 8px 0", align_self="flex-start", display="none"
        ),
        tooltip=(
            "Displace the structure 0.3 Å in total (75% of 0.4 Å) along the "
            "selected normal mode and switch to a new Frequency run"
        ),
    )
    # Fixed-dimension Output container so the box never resizes between
    # content swaps (placeholder ↔ 3Dmol HTML). Without this, the empty
    # state between atomic outputs assignments briefly collapses the
    # container, the page reflows up, then reflows back when the new
    # content arrives — visible as a scroll-jump flicker on every mode
    # switch. Matches the trajectory frame_out fix pattern. 460+20=480
    # accommodates the py3Dmol view (460px) plus a small horizontal pad;
    # 420+20=440 likewise for the 420px view height.
    # min_height: the vib renderers return a framed fragment, and a fixed
    # height clips its bottom border off under the tab's overflow rules.
    app.vib_output = widgets.Output(layout=layout_fn(min_height="450px", width="480px"))

    # Vibration animation export: writes the current mode as a self-contained
    # HTML file. Backend selection is independent of the user's default — see
    # _on_vib_export_animation: plotlymol3d is preferred for export quality,
    # py3Dmol is the fallback when plotlymol3d isn't installed.
    app._vib_export_btn = widgets.Button(
        description="Export Animation",
        icon="download",
        tooltip=(
            "Save the current vibrational mode as a self-contained HTML "
            "file (PlotlyMol preferred for export quality; py3Dmol "
            "fallback if PlotlyMol is not installed)"
        ),
        layout=layout_fn(width="180px"),
    )
    app._vib_export_status = widgets.HTML(
        value="",
        layout=layout_fn(flex="1 1 auto", margin="0 0 0 8px"),
    )
    vib_export_row = widgets.HBox(
        [app._vib_export_btn, app._vib_export_status],
        layout=layout_fn(align_items="center", margin="6px 0 0 0"),
    )

    # Hidden sink for Python→JS calls that switch the single-viewer's mode
    # client-side (window.__quantuiVibSetMode). Kept in the DOM (not display:none)
    # so the injected Javascript executes; empty/cleared between calls so it
    # takes no visible space. See app_visualization._vib_bridge_set_mode.
    app._vib_js_bridge = widgets.Output(layout=layout_fn(margin="0", padding="0"))

    # Hidden inbox for the single-viewer's Save-PNG button —
    # same write-into-DOM-node-then-sync-to-kernel bridge as the isosurface/
    # reorg viewers. Only wired for the single-viewer (py3Dmol) path; the
    # legacy plotlymol3d fallback has no equivalent capture global.
    app._vib_png_inbox = widgets.Textarea(
        value="", layout=layout_fn(width="1px", height="1px", visibility="hidden")
    )
    app._vib_png_inbox.add_class(_VIB_PNG_INBOX_CLASS)
    app._vib_png_status = widgets.HTML(value="", layout=layout_fn(margin="0 0 0 8px"))

    app.vib_accordion = widgets.Accordion(
        children=[
            widgets.VBox(
                [
                    # Animation on the left; mode table and thermochemistry
                    # beside it instead of far below.
                    side_by_side(
                        [
                            vib_mode_row,
                            vib_appearance_row,
                            app._vib_apply_mode_btn,
                            app.vib_output,
                            vib_export_row,
                            app._vib_png_status,
                        ],
                        [app._vib_mode_table, app._thermo_box],
                        layout_fn=layout_fn,
                        left_basis="500px",
                    ),
                    app._vib_js_bridge,
                    app._vib_png_inbox,
                ],
                layout=layout_fn(padding="8px"),
            )
        ],
        layout=layout_fn(display="none", margin="8px 0"),
    )
    app.vib_accordion.set_title(0, "Vibrational Mode Viewer")
    app.vib_accordion.selected_index = None

    app._ir_mode_toggle = widgets.ToggleButtons(
        options=["Stick", "Broadened"],
        value="Stick",
        style={"button_width": "96px"},  # "Broadened" was cut off at 80px
        layout=layout_fn(margin="0 8px 0 0"),
    )
    app._ir_fwhm_slider = widgets.FloatSlider(
        value=20.0,
        min=5.0,
        max=100.0,
        step=5.0,
        description="Line width (cm⁻¹):",
        readout_format=".0f",
        style={"description_width": "120px"},
        layout=layout_fn(width="300px", display="none"),
        # continuous_update=False so dragging the slider only fires on
        # release, not 30-60 times per second during the drag.
        # Combined with the atomic outputs swap in _set_html_output this
        # eliminates the IR re-render storm that caused visible flicker.
        continuous_update=False,
    )
    # min_height matches the Plotly IR figure's intrinsic height (300px in
    # ir_plot.plot_ir_spectrum) so the Output container does not collapse
    # to 0px between renders. Pairs with the atomic outputs swap in
    # _set_html_output to keep mode toggle / slider changes flicker-free.
    app._ir_fig = widgets.Output(
        layout=layout_fn(width="100%", min_height="300px"),
    )
    ir_export_row = _plot_export_row("ir")
    # Both directions stay available; the choice is
    # saved in user settings.
    app._ir_axis_dd = widgets.Dropdown(
        options=[
            # Direction only: the range always covers every computed mode,
            # which can lie above 4000 cm⁻¹ (UX-20).
            ("High → low wavenumber", "descending"),
            ("Low → high wavenumber", "ascending"),
        ],
        value=_persisted_ir_axis(app),
        description="Axis:",
        style={"description_width": "40px"},
        layout=layout_fn(width="270px", margin="0 8px 0 0"),
        tooltip=(
            "Wavenumber direction for the IR and Raman plots; high → low is "
            "the FTIR convention"
        ),
    )

    # Line shape (Broadened only), frequency scale factor and y axis.
    app._ir_shape_dd = widgets.Dropdown(
        options=[("Lorentzian", "lorentzian"), ("Gaussian", "gaussian")],
        value="lorentzian",
        description="Shape:",
        style={"description_width": "45px"},
        layout=layout_fn(width="170px", margin="0 0 0 8px", display="none"),
        tooltip="Band shape for the broadened spectrum (same line width)",
    )
    app._ir_scale_fi = widgets.BoundedFloatText(
        value=1.0,
        min=0.5,
        max=1.5,
        step=0.001,
        description="Scale factor:",
        style={"description_width": "85px"},
        layout=layout_fn(width="175px", margin="0 8px 0 0"),
        tooltip="Multiply every frequency by this factor (1 = unscaled)",
    )
    app._ir_yaxis_dd = widgets.Dropdown(
        options=[
            ("Intensity (km/mol)", "intensity"),
            ("Transmittance (%T)", "transmittance"),
        ],
        value="intensity",
        description="Y axis:",
        style={"description_width": "50px"},
        layout=layout_fn(width="240px"),
    )
    from quantui.ir_scale_factors import scale_hint_html

    # Names CCCBDB's factor for the result's method/basis once one is shown
    # (DEC-038); the box itself stays at 1.0.
    app._ir_scale_hint = widgets.HTML(
        value=scale_hint_html(None, None, color=_theme.css.TEXT_SECONDARY)
    )

    ir_controls = widgets.HBox(
        [app._ir_mode_toggle, app._ir_axis_dd, app._ir_fwhm_slider, app._ir_shape_dd],
        layout=layout_fn(align_items="center", margin="0 0 6px 0", flex_wrap="wrap"),
    )
    ir_options = widgets.HBox(
        [app._ir_scale_fi, app._ir_yaxis_dd],
        layout=layout_fn(align_items="center", margin="0 0 2px 0", flex_wrap="wrap"),
    )
    ir_body_children = [
        ir_controls,
        ir_options,
        app._ir_scale_hint,
        ir_export_row,
        app._ir_fig,
    ]
    app._ir_accordion = widgets.Accordion(
        children=[
            widgets.VBox(
                ir_body_children,
                layout=layout_fn(padding="8px"),
            )
        ],
        layout=layout_fn(display="none", margin="8px 0"),
    )
    app._ir_accordion.set_title(0, "IR Spectrum")
    app._ir_accordion.selected_index = None

    app._raman_mode_toggle = widgets.ToggleButtons(
        options=["Stick", "Broadened"],
        value="Stick",
        style={"button_width": "96px"},
        layout=layout_fn(margin="0 8px 0 0"),
    )
    app._raman_fwhm_slider = widgets.FloatSlider(
        value=20.0,
        min=5.0,
        max=100.0,
        step=5.0,
        description="Line width (cm⁻¹):",
        readout_format=".0f",
        style={"description_width": "120px"},
        layout=layout_fn(width="300px", display="none"),
        continuous_update=False,
    )
    app._raman_fig = widgets.Output(
        layout=layout_fn(width="100%", min_height="300px"),
    )
    raman_export_row = _plot_export_row("raman")
    raman_controls = widgets.HBox(
        [app._raman_mode_toggle, app._raman_fwhm_slider],
        layout=layout_fn(align_items="center", margin="0 0 6px 0"),
    )
    raman_body_children = [raman_controls, raman_export_row, app._raman_fig]
    app._raman_accordion = widgets.Accordion(
        children=[
            widgets.VBox(
                raman_body_children,
                layout=layout_fn(padding="8px"),
            )
        ],
        layout=layout_fn(display="none", margin="8px 0"),
    )
    app._raman_accordion.set_title(0, "Raman Spectrum")
    app._raman_accordion.selected_index = None

    # Bounds wide enough for core levels (O 1s ≈ −560 eV, heavier atoms far
    # lower): at −500 the "Show core orbitals" view was silently clamped.
    app._orb_ymin_input = widgets.BoundedFloatText(
        value=-30.0,
        min=-100000.0,
        max=200.0,
        step=1.0,
        description="Y min:",
        layout=layout_fn(width="140px"),
        style={"description_width": "45px"},
    )
    app._orb_ymax_input = widgets.BoundedFloatText(
        value=5.0,
        min=-100000.0,
        max=500.0,
        step=1.0,
        description="Y max:",
        layout=layout_fn(width="140px"),
        style={"description_width": "45px"},
    )
    app._orb_n_orb_input = widgets.BoundedIntText(
        value=20,
        min=4,
        max=200,
        step=2,
        # Labelled by the "Levels shown:" text before it; its own "Show N:"
        # description was truncated to "Show …". The tooltip names it for
        # screen readers.
        tooltip="Levels shown",
        layout=layout_fn(width="70px"),
    )
    # D2: core levels (hundreds of eV down) squeezed the valence orbitals into
    # a sliver of the default view; hide them unless asked.
    app._orb_show_core_cb = widgets.Checkbox(
        value=False,
        description="Show core orbitals",
        indent=False,
        layout=layout_fn(width="auto", margin="0 8px 0 4px"),
        tooltip="Include inner-shell orbitals (e.g. O 1s) and re-fit the Y range",
    )
    app._orb_font_scale_slider = widgets.FloatSlider(
        value=1.0,
        min=0.75,
        max=2.0,
        step=0.05,
        readout_format=".2f",
        description="Font scale:",
        layout=layout_fn(width="220px"),
        style={"description_width": "72px"},
        tooltip="Scale axis labels, title, and MO annotations",
    )
    orb_controls_row = widgets.HBox(
        [
            widgets.HTML(
                f'<span style="font-size:13px;color:{_theme.css.TEXT_BODY}">Y range:</span>'
            ),
            app._orb_ymin_input,
            app._orb_ymax_input,
            widgets.HTML(
                f'<span style="font-size:13px;color:{_theme.css.TEXT_BODY};margin-left:8px">'
                "Levels shown:</span>"
            ),
            app._orb_n_orb_input,
            app._orb_show_core_cb,
            app._orb_font_scale_slider,
        ],
        layout=layout_fn(
            align_items="center",
            flex_wrap="wrap",
            gap="4px",
            margin="0 0 6px 0",
        ),
    )
    app._orb_diagram_html = widgets.Output(layout=layout_fn(width="100%"))
    orb_export_row = _plot_export_row("orb")
    orb_diagram_content: list[Any] = [
        orb_controls_row,
        orb_export_row,
        app._orb_diagram_html,
    ]
    app._orb_diagram_box = widgets.VBox(
        orb_diagram_content,
        layout=layout_fn(width="100%"),
    )
    # Widen the preset buttons and add a "By index" mode that reveals a
    # free-entry MO number input, so any orbital (not just the HOMO/LUMO
    # neighbourhood) can be rendered as an isosurface. The number is 1-based,
    # like the diagram's "MO #n" hover and the gallery captions (audit VIZ-5);
    # on_iso_generate / render_orbital_isosurface convert it to an index.
    app._orb_toggle = widgets.ToggleButtons(
        options=["HOMO-1", "HOMO", "LUMO", "LUMO+1", "By index"],
        value="HOMO",
        style={"button_width": "92px"},
        layout=layout_fn(margin="8px 0 4px 0"),
    )
    app._orb_index_input = widgets.BoundedIntText(
        value=1,
        min=1,
        max=100000,
        description="MO #",
        tooltip="Molecular-orbital number (1 = lowest-energy MO), as in the diagram",
        style={"description_width": "40px"},
        layout=layout_fn(display="none", width="150px", margin="0 0 4px 0"),
    )
    # Surface type: what to draw. Orbitals are the original panel; the density
    # surfaces are built from the same stored orbitals + occupations.
    app._iso_surface_dd = widgets.Dropdown(
        options=[
            ("Molecular orbital", "orbital"),
            ("Electron density", "density"),
            ("Spin density (α − β)", "spin"),
            ("Electrostatic potential on density (ESP map)", "esp"),
        ],
        value="orbital",
        description="Surface:",
        style={"description_width": "60px"},
        layout=layout_fn(width="420px", margin="4px 0"),
    )
    # Spin channel for unrestricted (UHF/UKS) results; hidden otherwise.
    app._orb_spin_toggle = widgets.ToggleButtons(
        options=[("α spin", "alpha"), ("β spin", "beta")],
        value="alpha",
        tooltip="Unrestricted results have separate alpha and beta orbitals.",
        style={"button_width": "80px"},
        layout=layout_fn(display="none", margin="4px 0"),
    )
    app._orb_iso_output = widgets.Output()
    app._orb_iso_controls = widgets.VBox(
        [
            app._iso_surface_dd,
            app._orb_spin_toggle,
            app._orb_toggle,
            app._orb_index_input,
            # The viewer is NOT here. It sits below the Generate button in
            # iso_body, so the button stays next to the orbital selector rather
            # than being pushed ~620px down the page by the rendered viewer.
        ],
        layout=layout_fn(display="none", margin="8px 0 0 0"),
    )
    app._orb_accordion = widgets.Accordion(
        children=[
            widgets.VBox(
                [app._orb_diagram_box],
                layout=layout_fn(padding="8px"),
            )
        ],
        layout=layout_fn(display="none", margin="8px 0"),
    )
    app._orb_accordion.set_title(0, "Energy-level Diagram")
    app._orb_accordion.selected_index = None

    # Orbital gallery: small linked viewers for the
    # orbitals around the gap, built on demand.
    app._orb_gallery_btn = widgets.Button(
        description="Orbital gallery",
        icon="th",
        tooltip=(
            "Show the orbitals around the HOMO-LUMO gap side by side "
            "(small viewers that rotate together)."
        ),
        layout=layout_fn(width="160px", margin="4px 8px 4px 0"),
    )
    app._orb_gallery_span_dd = widgets.Dropdown(
        options=[
            ("HOMO−1 … LUMO+1 (4)", 2),
            ("HOMO−2 … LUMO+2 (6)", 3),
            ("HOMO−3 … LUMO+3 (8)", 4),
        ],
        value=3,
        tooltip="Orbitals in the gallery",
        layout=layout_fn(width="220px"),
    )
    app._orb_gallery_box = widgets.HBox(
        [app._orb_gallery_btn, app._orb_gallery_span_dd],
        layout=layout_fn(align_items="center", margin="8px 0 0 0"),
    )
    app._orb_gallery_output = widgets.Output()

    app._iso_generate_btn = widgets.Button(
        description="Generate Isosurface",
        button_style="primary",
        icon="flask",
        disabled=True,
        tooltip=(
            "Generate a 3D orbital isosurface. "
            "Available after running or loading a Single Point or Geometry Optimization."
        ),
        layout=layout_fn(width="200px", margin="8px 0 4px 0"),
    )
    # Copy the last-generated cube to the top-level
    # result dir under a friendly name (HOMO.cube / LUMO.cube / etc.).
    # Disabled until the first isosurface generation populates
    # ``app._last_cube_path``.
    # Cancel abandons an in-flight generation. cubegen itself cannot be
    # interrupted mid-call, so this bumps the render token — the worker's
    # result is discarded on arrival and the UI is freed immediately, which is
    # what "cancel" means to the person waiting.
    app._iso_cancel_btn = widgets.Button(
        description="Cancel",
        icon="times",
        button_style="warning",
        tooltip="Abandon this isosurface generation and restore the controls.",
        layout=layout_fn(width="110px", display="none", margin="8px 0 4px 0"),
    )
    app._iso_export_cube_btn = widgets.Button(
        description="Export cube",
        icon="download",
        disabled=True,
        tooltip=(
            "Copy the last-generated cube file to the result folder under a "
            "friendly name (e.g. HOMO.cube) for use in Avogadro / VMD / Multiwfn."
        ),
        layout=layout_fn(width="160px", margin="8px 0 4px 8px"),
    )
    # Cubegen grid. Persisted, so someone who works at "fine" does not
    # re-pick it every launch. The labels carry the cost multiplier because the
    # jump is steep — 100³ is ~4.6× the grid work of the 60³ default — and the
    # wait is the thing users are choosing between.
    _iso_res_opts = list(_ISO_RESOLUTION_OPTIONS)
    app._iso_resolution_dd = widgets.Dropdown(
        options=_iso_res_opts,
        value=_persisted_iso_resolution(app),
        description="Grid:",
        style={"description_width": "45px"},
        tooltip=(
            "Cube grid density. Higher is smoother but slower to compute; "
            "cost scales with the cube of this number."
        ),
        layout=layout_fn(width="290px", margin="8px 0 4px 0"),
    )

    # ── Isosurface appearance ───────────────────────────────────────────
    # Both re-render from the cube already on disk — no cubegen — so dragging
    # either is fast. That is the whole reason they can be sliders rather than
    # an "apply" button.
    app._iso_isovalue_slider = widgets.FloatLogSlider(
        value=0.02,
        base=10,
        min=-4.0,  # 0.0001 (density surfaces go this low)
        max=-0.7,  # ~0.2
        step=0.02,
        description="Isovalue:",
        readout_format=".4f",
        continuous_update=False,  # re-render on release, not per pixel
        style={"description_width": "70px"},
        layout=layout_fn(width="330px"),
    )
    # An isovalue is an amplitude threshold, which is not the question people
    # actually have — "how much of the orbital is inside this surface?" is.
    # That is the integral of |psi|^2 enclosed, computed from the same cube.
    app._iso_enclosed_label = widgets.HTML(
        value="", layout=layout_fn(margin="0 0 0 6px")
    )
    # ESP colour range (± a.u.); shown only for the ESP map. Filled with a
    # suggested value from the potential on the surface after each generate.
    app._iso_esp_range_slider = widgets.FloatLogSlider(
        value=0.05,
        base=10,
        min=-3.0,  # 0.001
        max=-0.5,  # ~0.32
        step=0.02,
        description="ESP ±:",
        readout_format=".3f",
        continuous_update=False,
        tooltip="Colour range of the ESP map in atomic units (1 a.u. = 627.5 kcal/mol).",
        style={"description_width": "70px"},
        layout=layout_fn(width="330px", display="none"),
    )
    app._iso_esp_legend = widgets.HTML(value="", layout=layout_fn(display="none"))
    app._iso_colors_dd = widgets.Dropdown(
        options=list(_ORBITAL_COLOR_OPTIONS),
        value=_DEFAULT_ORBITAL_COLORS,
        description="Colours:",
        style={"description_width": "70px"},
        layout=layout_fn(width="330px"),
    )
    app._iso_opacity_slider = widgets.FloatSlider(
        value=0.85,
        min=0.1,
        max=1.0,
        step=0.05,
        description="Opacity:",
        readout_format=".2f",
        continuous_update=False,
        style={"description_width": "70px"},
        layout=layout_fn(width="330px"),
    )
    # Surface finish. Re-scoped from the original
    # "metallic" request: the vendored 3Dmol.js is Lambert-only (no specular
    # term), so glossy/metallic isn't reachable on this backend; wireframe is
    # what the renderer can actually do.
    app._iso_wireframe_cb = widgets.Checkbox(
        value=False,
        description="Wireframe",
        indent=False,
        tooltip=(
            "Show the isosurface mesh instead of a solid surface — useful for "
            "seeing the atoms through a lobe, or for a slide."
        ),
        layout=layout_fn(width="330px"),
    )

    # ── PNG export options ──────────────────────────────────────────────
    app._iso_png_name = widgets.Text(
        value="",
        placeholder="default: orbital label",
        description="PNG name:",
        style={"description_width": "70px"},
        layout=layout_fn(width="330px"),
    )
    app._iso_png_transparent = widgets.Checkbox(
        value=False,
        description="Transparent background (export only)",
        indent=False,
        tooltip=(
            "The saved PNG has no background, so the figure drops onto a slide "
            "or a coloured page. The viewer on screen is unchanged — "
            "transparency is applied at capture, then undone."
        ),
        layout=layout_fn(width="330px"),
    )
    # Read by the capture JS (see _PNG_CAPTURE_JS), which looks for
    # "<inbox-class>-transparent input". That keeps the decision on the browser
    # side at the moment of capture, with no kernel round-trip.
    app._iso_png_transparent.add_class(f"{_ORB_PNG_INBOX_CLASS}-transparent")
    # DPI is metadata (the PNG pHYs chunk): it sets the PRINT size, not the
    # pixel count. 300 dpi is the usual journal floor. Labelled with the
    # resulting print width so the number means something.
    app._iso_png_dpi = widgets.Dropdown(
        options=[
            ("72 dpi — screen", 72),
            ("150 dpi — draft print", 150),
            ("300 dpi — journal standard", 300),
            ("600 dpi — high-res print", 600),
        ],
        value=300,
        description="PNG dpi:",
        style={"description_width": "70px"},
        layout=layout_fn(width="330px"),
    )

    # Hidden inbox for client-side PNG capture. The JS in the rendered
    # isosurface writes a data URI into this Textarea's DOM node and dispatches
    # an 'input' event; ipywidgets' own view then syncs `value` to the kernel.
    # It is a real widget (not display:none on the outer box) because the view
    # must exist in the DOM for that sync to happen at all.
    app._orb_png_inbox = widgets.Textarea(
        value="", layout=layout_fn(width="1px", height="1px", visibility="hidden")
    )
    app._orb_png_inbox.add_class(_ORB_PNG_INBOX_CLASS)

    # Hidden Output that carries one-shot Javascript to the live viewer
    # (isovalue / opacity / colours / background). Mirrors _vib_js_bridge.
    app._iso_js_bridge = widgets.Output(
        layout=layout_fn(width="0px", height="0px", visibility="hidden")
    )

    app._iso_export_status = widgets.HTML(
        value="", layout=layout_fn(margin="0 0 0 8px")
    )
    # Inline "calculating" spinner shown while a cube is being computed.
    # Hidden until on_iso_generate reveals it; hidden again on completion.
    app._iso_spinner = widgets.HTML(
        value='<span class="quantui-spinner"></span>',
        layout=layout_fn(display="none", margin="0 0 0 4px"),
    )
    iso_body = widgets.VBox(
        [
            widgets.HTML(
                f'<p style="color:{_theme.css.TEXT_SECONDARY};font-size:12px;margin:0 0 8px">'
                "Choose a surface and click <b>Generate</b>. Needs PySCF "
                "(Linux, macOS or WSL).</p>"
            ),
            app._orb_iso_controls,
            widgets.HBox(
                [
                    app._iso_generate_btn,
                    app._iso_cancel_btn,
                    app._iso_spinner,
                    app._iso_export_cube_btn,
                    app._iso_export_status,
                ],
                layout=layout_fn(align_items="center", gap="6px"),
            ),
            # Surface controls beside the viewer; PNG options folded away.
            side_by_side(
                [app._orb_iso_output],
                [
                    app._iso_resolution_dd,
                    widgets.HBox(
                        [app._iso_isovalue_slider, app._iso_enclosed_label],
                        layout=layout_fn(align_items="center", flex_wrap="wrap"),
                    ),
                    app._iso_esp_range_slider,
                    app._iso_esp_legend,
                    app._iso_opacity_slider,
                    app._iso_wireframe_cb,
                    app._iso_colors_dd,
                    _collapsed(
                        "PNG export options",
                        [
                            widgets.HTML(
                                f'<p style="color:{_theme.css.TEXT_SECONDARY};'
                                'font-size:12px;margin:0 0 4px">Save PNG (under the '
                                "viewer) captures the view as you have rotated it.</p>"
                            ),
                            app._iso_png_name,
                            app._iso_png_dpi,
                            app._iso_png_transparent,
                        ],
                        layout_fn=layout_fn,
                    ),
                ],
                layout_fn=layout_fn,
                left_basis="760px",
                right_basis="320px",
            ),
            app._orb_gallery_box,
            app._orb_gallery_output,
            app._orb_png_inbox,
            app._iso_js_bridge,
        ],
        layout=layout_fn(padding="8px"),
    )
    if not _isosurfaces_available():
        # Surfaces are computed by PySCF's cubegen. Without it (the Viewer,
        # a PyFock-only Windows install) only the HOMO/LUMO cubes saved with
        # a result can be drawn (VW.7); density, spin, ESP and the gallery
        # could only fail, so they are removed and the panel says so (viewer
        # audit VA.2). The orbital controls stay: show_orbital_diagram only
        # reveals them when the result has saved cubes. The surface kind is
        # pinned by hiding its dropdown (value stays "orbital"); its options
        # are left intact so the dispatch code and its tests see one widget
        # shape with or without PySCF.
        app._iso_surface_dd.value = "orbital"
        app._iso_surface_dd.layout.display = "none"
        iso_body.children = (
            widgets.HTML(
                f'<p style="color:{_theme.css.TEXT_SECONDARY};font-size:12px;margin:0 0 8px">'
                "This copy of QuantUI has no PySCF, so it can only draw the "
                "HOMO and LUMO saved with a result (pick one and click "
                "<b>Generate</b>). Other orbitals, density and ESP surfaces "
                "and the orbital gallery need the full QuantUI (Linux, macOS "
                "or WSL).</p>"
            ),
            *[
                child
                for child in iso_body.children[1:]
                if child is not app._orb_gallery_box
                and child is not app._orb_gallery_output
            ],
        )
    app._iso_accordion = widgets.Accordion(
        children=[iso_body],
        layout=layout_fn(display="none", margin="8px 0"),
    )
    app._iso_accordion.set_title(0, "Orbital Isosurface")
    app._iso_accordion.selected_index = None

    # ── Reorganization-energy geometries ────────────────────────────────
    # Two views of the same data, because they answer different questions:
    # stepping shows what each geometry looks like, overlaying shows what
    # MOVED — and displacement is what λ actually measures.
    app._reorg_geom_output = widgets.Output(
        layout=layout_fn(min_height="470px", overflow="hidden")
    )
    # The stepper's controls when the viewer is in the workspace pane
    # (app_pane_views); empty in the single-column layout.
    app._reorg_controls_output = widgets.Output(layout=layout_fn(margin="0"))
    app._reorg_view_toggle = widgets.ToggleButtons(
        options=[("Step through", "step"), ("Overlay", "overlay")],
        value="step",
        style={"button_width": "120px"},
        layout=layout_fn(margin="0 0 6px 0"),
    )
    app._reorg_overlay_pair = widgets.Dropdown(
        options=[],
        description="Compare:",
        style={"description_width": "70px"},
        layout=layout_fn(width="380px", display="none"),
    )
    # λ relaxations are often a few hundredths of an Ångström — real, and
    # invisible at 1:1. Scaling the ARROWS (never the structures) is the same
    # convention vibrational-mode displays use, so nothing shown is fictional.
    app._reorg_exaggerate = widgets.Dropdown(
        options=[("True scale (×1)", 1.0), ("×3", 3.0), ("×5", 5.0), ("×10", 10.0)],
        value=1.0,
        description="Arrows:",
        style={"description_width": "70px"},
        layout=layout_fn(width="380px", display="none"),
    )
    # Export the retained geometries as XYZ — one file per
    # distinct geometry (R_neutral + each R_ion), not per energy.
    app._reorg_export_btn = widgets.Button(
        description="Export XYZ",
        icon="download",
        layout=layout_fn(width="130px", margin="4px 0 0 0"),
        tooltip="Save each geometry (R_neutral, R_ion, ...) as its own XYZ file",
    )
    app._reorg_export_status = widgets.HTML(
        value="", layout=layout_fn(margin="4px 0 0 8px")
    )
    # Hidden inbox for the viewer's Save-PNG button — same
    # write-into-DOM-node-then-sync-to-kernel bridge as _orb_png_inbox, own
    # class so the two capture flows can never cross-fire each other.
    app._reorg_png_inbox = widgets.Textarea(
        value="", layout=layout_fn(width="1px", height="1px", visibility="hidden")
    )
    app._reorg_png_inbox.add_class(_REORG_PNG_INBOX_CLASS)
    app._reorg_geom_body = widgets.VBox(
        [
            widgets.HTML(
                f'<p style="color:{_theme.css.TEXT_SECONDARY};font-size:12px;margin:0 0 8px">'
                "The Marcus 4-point scheme evaluates <b>four energies on two "
                "geometries per channel</b> — the optimized neutral and the "
                "optimized ion. λ is how far the molecule relaxed between "
                "them.</p>"
            ),
            app._reorg_view_toggle,
            app._reorg_overlay_pair,
            app._reorg_exaggerate,
            app._reorg_geom_output,
            app._reorg_controls_output,
            widgets.HBox(
                [app._reorg_export_btn, app._reorg_export_status],
                layout=layout_fn(align_items="center"),
            ),
            app._reorg_png_inbox,
        ],
        layout=layout_fn(padding="8px"),
    )
    app._reorg_geom_accordion = widgets.Accordion(
        children=[app._reorg_geom_body],
        layout=layout_fn(display="none", margin="8px 0"),
    )
    app._reorg_geom_accordion.set_title(0, "Geometries (λ relaxation)")
    app._reorg_geom_accordion.selected_index = None

    app._uv_mode_toggle = widgets.ToggleButtons(
        options=["Stick", "Broadened"],
        value="Stick",
        style={"button_width": "96px"},  # "Broadened" was cut off at 80px
        layout=layout_fn(margin="0 8px 0 0"),
    )
    app._uv_fwhm_slider = widgets.FloatSlider(
        value=20.0,
        min=5.0,
        max=100.0,
        step=5.0,
        description="Line width (nm):",
        readout_format=".0f",
        style={"description_width": "110px"},
        layout=layout_fn(width="290px", display="none"),
        # Fire only on slider release — avoids a re-render storm during drag
        # that, combined with the full HTML output swap, causes the page
        # to scroll back to the top mid-drag.
        continuous_update=False,
    )
    # Energy axis: Gaussian bands in eV (constant width in energy), the
    # physically consistent broadening; its width slider replaces the nm one.
    app._uv_xunit_dd = widgets.Dropdown(
        options=[("Wavelength (nm)", "nm"), ("Energy (eV)", "ev")],
        value="nm",
        description="X axis:",
        style={"description_width": "50px"},
        layout=layout_fn(width="210px", margin="0 8px 0 0"),
    )
    app._uv_fwhm_ev_slider = widgets.FloatSlider(
        value=0.3,
        min=0.05,
        max=1.0,
        step=0.05,
        description="Line width (eV):",
        readout_format=".2f",
        style={"description_width": "110px"},
        layout=layout_fn(width="290px", display="none"),
        continuous_update=False,
    )
    app._uv_xmin_input = widgets.BoundedFloatText(
        value=200.0,
        min=1.0,
        max=2000.0,
        step=1.0,
        description="λ min (nm):",
        style={"description_width": "78px"},
        layout=layout_fn(width="165px"),
    )
    app._uv_xmax_input = widgets.BoundedFloatText(
        value=400.0,
        min=1.0,
        max=2000.0,
        step=1.0,
        description="λ max (nm):",
        style={"description_width": "78px"},
        layout=layout_fn(width="165px"),
    )
    app._uv_range_hint = widgets.HTML(
        value=(
            f'<p style="font-size:12px;color:{_theme.css.TEXT_SECONDARY};margin:0 0 6px">'
            "Drag an end of the axis to zoom, or type exact λ bounds above "
            "(they also set the eV window). Broadening: Lorentzian of fixed "
            "width in nm, or Gaussian of fixed width in eV on the energy "
            "axis.</p>"
        )
    )
    # min_height matches the Plotly UV-Vis figure height (320px) so the
    # Output container does not briefly collapse to 0px during the atomic
    # outputs swap on mode/slider changes — same fix as the IR Output above.
    app._tddft_fig = widgets.Output(
        layout=layout_fn(width="100%", min_height="320px"),
    )
    uv_export_row = _plot_export_row("uv")
    uv_controls = widgets.HBox(
        [
            app._uv_mode_toggle,
            app._uv_xunit_dd,
            app._uv_fwhm_slider,
            app._uv_fwhm_ev_slider,
        ],
        layout=layout_fn(align_items="center", margin="0 0 4px 0", flex_wrap="wrap"),
    )
    uv_range_row = widgets.HBox(
        [app._uv_xmin_input, app._uv_xmax_input],
        layout=layout_fn(align_items="center", gap="8px", margin="0 0 2px 0"),
    )
    app._tddft_accordion = widgets.Accordion(
        children=[
            widgets.VBox(
                [
                    uv_controls,
                    uv_range_row,
                    app._uv_range_hint,
                    uv_export_row,
                    app._tddft_fig,
                ],
                layout=layout_fn(padding="8px"),
            )
        ],
        layout=layout_fn(display="none", margin="8px 0"),
    )
    app._tddft_accordion.set_title(0, "UV-Vis Absorption Spectrum")
    app._tddft_accordion.selected_index = None

    # ECD (electronic circular dichroism) — same TD-DFT run as UV-Vis, so it
    # sits right after it. Stick = rotatory strengths R_n; Broadened = Δε
    # (Gaussian in energy, Stephens–Harada convention; see ecd_plot.py).
    from quantui.ecd_plot import DEFAULT_SIGMA_EV as _ECD_SIGMA

    app._ecd_mode_toggle = widgets.ToggleButtons(
        options=["Stick", "Broadened"],
        value="Broadened",
        style={"button_width": "96px"},
        layout=layout_fn(margin="0 8px 0 0"),
    )
    app._ecd_sigma_slider = widgets.FloatSlider(
        value=_ECD_SIGMA,
        min=0.05,
        max=1.0,
        step=0.05,
        description="Width σ (eV):",
        readout_format=".2f",
        style={"description_width": "110px"},
        layout=layout_fn(width="290px"),
        tooltip=(
            "Gaussian half-width at 1/e of the peak height "
            "(FWHM ≈ 1.665 σ). Typical: 0.2–0.4 eV."
        ),
        continuous_update=False,
    )
    app._ecd_hint = widgets.HTML(
        value=(
            f'<p style="font-size:12px;color:{_theme.css.TEXT_SECONDARY};margin:0 0 6px">'
            "Positive Δε: left-circularly polarized light is absorbed more. "
            "The mirror-image molecule (other enantiomer) gives the "
            "mirror-image spectrum. Velocity-gauge rotatory strengths.</p>"
        )
    )
    app._ecd_fig = widgets.Output(
        layout=layout_fn(width="100%", min_height="320px"),
    )
    ecd_export_row = _plot_export_row("ecd")
    app._ecd_accordion = widgets.Accordion(
        children=[
            widgets.VBox(
                [
                    widgets.HBox(
                        [app._ecd_mode_toggle, app._ecd_sigma_slider],
                        layout=layout_fn(align_items="center", margin="0 0 4px 0"),
                    ),
                    app._ecd_hint,
                    ecd_export_row,
                    app._ecd_fig,
                ],
                layout=layout_fn(padding="8px"),
            )
        ],
        layout=layout_fn(display="none", margin="8px 0"),
    )
    app._ecd_accordion.set_title(0, "ECD (Circular Dichroism) Spectrum")
    app._ecd_accordion.selected_index = None

    app._nmr_nucleus_toggle = widgets.ToggleButtons(
        options=["¹H", "¹³C"],
        value="¹H",
        style={"button_width": "72px"},
        layout=layout_fn(margin="0 0 6px 0"),
    )
    app._nmr_fig = widgets.Output(
        layout=layout_fn(width="100%", min_height="300px"),
    )
    # First-order ¹H multiplets from computed H–H couplings; shown only for
    # a result that has them.
    app._nmr_split_cb = widgets.Checkbox(
        value=False,
        description="Split ¹H peaks by J (first order, 400 MHz)",
        indent=False,
        layout=layout_fn(width="auto", display="none"),
    )
    app._nmr_summary = widgets.HTML(value="", layout=layout_fn(width="100%"))
    nmr_export_row = _plot_export_row("nmr")
    app._nmr_accordion = widgets.Accordion(
        children=[
            widgets.VBox(
                [
                    app._nmr_nucleus_toggle,
                    app._nmr_split_cb,
                    nmr_export_row,
                    app._nmr_fig,
                    app._nmr_summary,
                ],
                layout=layout_fn(padding="8px"),
            )
        ],
        layout=layout_fn(display="none", margin="8px 0"),
    )
    app._nmr_accordion.set_title(0, "NMR Chemical Shifts")
    app._nmr_accordion.selected_index = None
    # Legacy alias — older code/tests referenced a single HTML sink.
    app._nmr_output = app._nmr_summary

    # Bands & DOS — crystal runs (Quantum ESPRESSO, QE.7b): summary, band
    # structure + DOS figure and the unit cell, filled by _pop_bands_dos.
    app._bands_summary = widgets.HTML(value="", layout=layout_fn(width="100%"))
    app._bands_fig = widgets.HTML(value="", layout=layout_fn(width="100%"))
    app._bands_cell = widgets.HTML(value="", layout=layout_fn(width="100%"))
    app._bands_accordion = widgets.Accordion(
        children=[
            widgets.VBox(
                [
                    app._bands_summary,
                    app._bands_fig,
                    widgets.HTML(
                        '<div style="font-weight:600;margin:10px 0 4px">'
                        "Unit cell</div>"
                    ),
                    app._bands_cell,
                ],
                layout=layout_fn(padding="8px"),
            )
        ],
        layout=layout_fn(display="none", margin="8px 0"),
    )
    app._bands_accordion.set_title(0, "Band Structure & DOS (crystal)")
    app._bands_accordion.selected_index = None

    # Mulliken Populations — table + Plotly bar chart + 3D overlay toggles
    # (always-mounted; content swapped when activated).
    app._mulliken_summary = widgets.HTML(value="", layout=layout_fn(width="100%"))
    app._mulliken_table = widgets.HTML(value="", layout=layout_fn(width="100%"))
    # min_height matches plot_mulliken_charges height so the Output does not
    # collapse to 0px during the atomic outputs swap (same fix as IR/UV-Vis).
    app._mulliken_fig = widgets.Output(
        layout=layout_fn(width="100%", min_height="320px"),
    )
    app._mulliken_help_btn = widgets.Button(
        description="?",
        button_style="",
        layout=layout_fn(width="28px", height="28px", padding="0"),
        tooltip="Mulliken vs. NPA charges, Mayer vs. Wiberg bond orders — opens Help",
    )
    app._mulliken_color_cb = widgets.Checkbox(
        value=True,
        description="Color atoms by charge",
        indent=False,
        tooltip="Red = electron-rich (−); blue = electron-deficient (+)",
        layout=layout_fn(width="auto", margin="0 12px 0 0"),
    )
    app._mulliken_dipole_cb = widgets.Checkbox(
        value=True,
        description="Show dipole arrow",
        indent=False,
        tooltip="Green arrow along μ through the molecular centre of mass",
        layout=layout_fn(width="auto"),
    )
    app._mulliken_vividness_slider = widgets.FloatSlider(
        value=1.0,
        min=0.0,
        max=1.0,
        step=0.05,
        readout_format=".0%",
        description="Color vividness:",
        style={"description_width": "112px"},
        layout=layout_fn(width="300px", margin="0 0 6px 0"),
        continuous_update=False,
    )
    # Both dipole-arrow conventions are in use; say which one is drawn and let
    # the user switch (remembered in settings).
    try:
        _arrow_pref = str(app._user_settings.viz.dipole_arrow)
    except Exception:  # noqa: BLE001 — settings must never gate widget creation
        _arrow_pref = "physics"
    app._mulliken_dipole_dir_dd = widgets.Dropdown(
        options=[
            ("− → + (IUPAC / physics)", "physics"),
            ("+ → − (chemistry)", "chemistry"),
        ],
        value=_arrow_pref if _arrow_pref in ("physics", "chemistry") else "physics",
        description="Arrow:",
        style={"description_width": "45px"},
        layout=layout_fn(width="240px", margin="0 0 0 12px"),
    )
    from quantui.populations_overlay import dipole_caption_html

    app._mulliken_dipole_caption = widgets.HTML(
        value=dipole_caption_html(app._mulliken_dipole_dir_dd.value),
        layout=layout_fn(width="100%", margin="0 0 4px 0"),
    )
    # Dedicated structure viewer for charge colouring — decoupled from the
    # top Analysis-tab viewer used for click-to-measure.
    app._mulliken_mol_output = widgets.Output(
        layout=layout_fn(width="100%", min_height="320px", margin="0 0 8px 0"),
    )
    # Mulliken / NPA charge-scheme toggle (CHEM.2). Drives the bar chart, the
    # 3D colours and the summary sum; the table always lists both columns.
    # Disabled (and reset to Mulliken) when the result has no NPA charges.
    app._pop_scheme_tb = widgets.ToggleButtons(
        options=[("Mulliken", "mulliken"), ("NPA", "npa")],
        value="mulliken",
        description="Charges:",
        tooltips=[
            "Mulliken: AO populations split by overlap (basis-set sensitive)",
            "NPA: natural population analysis (natural atomic orbitals)",
        ],
        style={"description_width": "60px", "button_width": "82px"},
        layout=layout_fn(width="auto", margin="0 0 4px 0"),
    )
    app._pop_scheme_note = widgets.HTML(
        value="",
        layout=layout_fn(width="100%", margin="0"),
    )
    # Mayer / Wiberg bond orders (CHEM.3): table + optional 3D bond labels.
    app._bond_label_dd = widgets.Dropdown(
        options=[("Off", "off"), ("Mayer", "mayer"), ("Wiberg", "wiberg")],
        value="off",
        description="Bond labels:",
        tooltip="Label bonds (index ≥ 0.30) with their Mayer or Wiberg bond order",
        style={"description_width": "80px"},
        layout=layout_fn(width="200px", margin="0 0 4px 0"),
    )
    app._bond_order_table = widgets.HTML(
        value="",
        layout=layout_fn(width="100%"),
    )
    # Soft notice under the overlay toggles (e.g. older History without μ vector).
    app._mulliken_overlay_note = widgets.HTML(
        value="",
        layout=layout_fn(width="100%", margin="0 0 6px 0"),
    )
    # Hidden Output that carries one-shot Javascript for Mulliken/dipole
    # overlays on the live Analysis viewer (same bridge pattern as measure).
    app._populations_js_bridge = widgets.Output(
        layout=layout_fn(width="0px", height="0px", visibility="hidden")
    )
    mulliken_header = widgets.HBox(
        [
            widgets.HTML(
                f'<span style="font-size:12px;color:{_theme.css.TEXT_SECONDARY};'
                'font-weight:600">Partial charges and bond orders from the '
                "SCF density</span>"
            ),
            app._mulliken_help_btn,
        ],
        layout=layout_fn(align_items="center", gap="8px", margin="0 0 6px 0"),
    )
    mulliken_overlay_row = widgets.HBox(
        [
            app._mulliken_color_cb,
            app._mulliken_dipole_cb,
            app._mulliken_dipole_dir_dd,
        ],
        layout=layout_fn(align_items="center", flex_wrap="wrap", margin="0 0 4px 0"),
    )
    # Viewer beside its controls and the charge table; the bar chart below
    # is capped so 3 atoms no longer get 1300 px.
    app._mulliken_fig.layout.max_width = "720px"
    app._mulliken_accordion = widgets.Accordion(
        children=[
            widgets.VBox(
                [
                    mulliken_header,
                    side_by_side(
                        [app._mulliken_mol_output],
                        [
                            app._pop_scheme_tb,
                            app._pop_scheme_note,
                            mulliken_overlay_row,
                            app._mulliken_dipole_caption,
                            app._mulliken_vividness_slider,
                            app._bond_label_dd,
                            app._mulliken_overlay_note,
                            app._mulliken_summary,
                            app._mulliken_table,
                            app._bond_order_table,
                        ],
                        layout_fn=layout_fn,
                    ),
                    app._mulliken_fig,
                    app._populations_js_bridge,
                ],
                layout=layout_fn(padding="8px"),
            )
        ],
        layout=layout_fn(display="none", margin="8px 0"),
    )
    app._mulliken_accordion.set_title(0, "Populations & Bond Orders")
    app._mulliken_accordion.selected_index = None

    app._result_dir_label = widgets.HTML(
        value="",
        layout=layout_fn(display="none", margin="4px 0 0 0"),
    )

    app._result_log_output = widgets.Output()
    app._result_log_accordion = widgets.Accordion(
        children=[app._result_log_output],
        layout=layout_fn(display="none", margin="8px 0 0 0"),
    )
    app._result_log_accordion.set_title(0, "Full output log (pyscf.log)")
    app._result_log_accordion.selected_index = None

    app._go_results_btn = widgets.Button(
        description="→ View Results",
        button_style="success",
        layout=layout_fn(width="130px"),
    )
    app._go_analysis_btn = widgets.Button(
        description="→ View Analysis",
        button_style="info",
        layout=layout_fn(width="140px"),
    )
    app._completion_mol_lbl = widgets.HTML(value="")
    # Status word: green "Calculation complete", or amber "Completed with
    # warnings" when the result carries a warning (app_runflow
    # .show_completion_banner, UX-2). The note under it names the warning.
    app._completion_status_html = widgets.HTML(
        value=completion_status_html(warned=False)
    )
    app._completion_note_html = widgets.HTML(
        value="", layout=layout_fn(display="none", flex="1 1 100%")
    )
    app._completion_banner = widgets.HBox(
        [
            app._completion_status_html,
            app._completion_mol_lbl,
            app._go_results_btn,
            app._go_analysis_btn,
            app._completion_note_html,
        ],
        layout=layout_fn(
            display="none",
            align_items="center",
            gap="8px",
            flex_flow="row wrap",
        ),
    )
    app._completion_banner.add_class("quantui-completion-banner")

    app._to_analysis_btn = widgets.Button(
        description="→ View Analysis",
        button_style="",
        icon="bar-chart",
        layout=layout_fn(display="none", width="160px", margin="8px 0 0 0"),
    )
    app._viz_label = widgets.HTML(
        value="",
        layout=layout_fn(display="none"),
    )
    # Hidden inbox + status for the Results-tab viewer's Save-PNG button:
    # own class, same reasoning as the Calculate-tab one
    # above (this slot and the Analysis-tab one can both show the same
    # molecule at once, right after a calculation completes).
    app._mol_results_png_inbox = widgets.Textarea(
        value="", layout=layout_fn(width="1px", height="1px", visibility="hidden")
    )
    app._mol_results_png_inbox.add_class(_MOL_RESULTS_PNG_INBOX_CLASS)
    app._mol_results_png_status = widgets.HTML(value="")

    # Result card beside the structure; stacks when narrow.
    app.results_tab_panel = widgets.VBox(
        [
            widgets.HBox(
                [
                    widgets.VBox(
                        [app.result_output, app._result_dir_label],
                        layout=layout_fn(flex="1 1 460px", min_width="0"),
                    ),
                    widgets.VBox(
                        [
                            app._viz_label,
                            app.result_viz_output,
                            app._mol_results_png_status,
                            app._mol_results_png_inbox,
                        ],
                        layout=layout_fn(flex="0 1 620px", min_width="0"),
                    ),
                ],
                layout=layout_fn(
                    flex_flow="row wrap", align_items="flex-start", gap="0 24px"
                ),
            ),
            app._to_analysis_btn,
        ],
        layout=layout_fn(padding="8px 0"),
    )
    app.results_panel = app.results_tab_panel

    # No .quantui-viewer-frame: this renders via render_molecule_html (see
    # app_visualization._show_result_3d), so the fragment carries its own
    # border fitted to the viewer. The class would add a second, full-width
    # box around it — the Output widget cannot shrink-wrap.
    app._analysis_mol_output = widgets.Output()

    # Hidden inbox + status for the Analysis-tab viewer's Save-PNG button:
    # own class per the same cross-talk reasoning as the
    # Calculate/Results slots. This viewer has two render paths (post-calc
    # via show_result_3d, and the backend-toggle re-render in
    # app._rerender_3d_views) — both must pass this same capture_class.
    app._mol_analysis_png_inbox = widgets.Textarea(
        value="", layout=layout_fn(width="1px", height="1px", visibility="hidden")
    )
    app._mol_analysis_png_inbox.add_class(_MOL_ANALYSIS_PNG_INBOX_CLASS)
    app._mol_analysis_png_status = widgets.HTML(value="")

    # ── Click-to-measure ────────────────────────────────────────────────
    # Hidden inbox for the click JS injected into the py3Dmol-rendered
    # Analysis viewer (app_measurement.inject_click_js) — same JS->kernel
    # "write into a hidden Textarea's DOM node, dispatch 'input'" trick
    # the isosurface PNG capture uses, new inbox.
    app._measure_inbox = widgets.Textarea(
        value="", layout=layout_fn(width="1px", height="1px", visibility="hidden")
    )
    app._measure_inbox.add_class(_measure.MEASURE_INBOX_CLASS)
    # Hidden Output that carries one-shot Javascript pushing highlight
    # updates to the live viewer. Mirrors _iso_js_bridge.
    app._measure_js_bridge = widgets.Output(
        layout=layout_fn(width="0px", height="0px", visibility="hidden")
    )
    app._measure_readout = widgets.HTML(
        value=_measure._readout_html(_measure._PLACEHOLDER_TEXT)
    )
    app._measure_heading = widgets.HTML(
        value=(
            f'<div style="font-size:13px;font-weight:600;color:{_theme.css.TEXT_BODY};'
            f'margin:8px 0 2px">Measurement</div>'
            f'<div style="font-size:12px;color:{_theme.css.TEXT_SECONDARY};margin:0 0 2px">'
            "Click atoms in the viewer — bond, angle, then dihedral</div>"
        )
    )
    app._measure_clear_btn = widgets.Button(
        description="Clear",
        button_style="",
        tooltip="Clear the picked atoms and their highlights",
        layout=layout_fn(width="70px"),
    )
    app._measure_help_btn = widgets.Button(
        description="?",
        button_style="",
        layout=layout_fn(width="28px", height="28px", padding="0"),
        tooltip="Click-to-measure bond length / angle / dihedral — opens Help tab",
    )
    app._measure_controls = widgets.VBox(
        [
            app._measure_heading,
            widgets.HBox(
                [app._measure_readout],
                layout=layout_fn(align_items="center"),
            ),
            widgets.HBox(
                [app._measure_clear_btn, app._measure_help_btn],
                layout=layout_fn(align_items="center", gap="6px", margin="2px 0 0"),
            ),
        ]
    )
    # The panel stays visible regardless of backend — only its
    # content swaps. Shown when the resolved backend can't support
    # native clicking (plotlymol, or py3Dmol simply unavailable).
    app._measure_fallback_msg = widgets.HTML(
        value=(
            f'<p style="color:{_theme.css.TEXT_SECONDARY};font-size:12px;margin:4px 0">'
            "Click-to-measure needs the py3Dmol viewer — switch backends above "
            "(or in Settings) to use it.</p>"
        ),
        layout=layout_fn(display="none"),
    )
    app._measure_panel = widgets.VBox(
        [
            app._measure_controls,
            app._measure_fallback_msg,
            app._measure_inbox,
            app._measure_js_bridge,
        ],
        layout=layout_fn(margin="4px 0 8px"),
    )

    # Analysis-tab backend toggle — mirrors the Calculate-tab `viz_backend_toggle`.
    # Created only when both backends are available (matches Calculate-tab
    # convention). Synchronized with the Calculate-tab toggle via
    # `_set_viz_preference` + `_viz_sync_in_progress` flag in app.py.
    if app.viz_backend_toggle is not None:
        app.viz_backend_toggle_ana = widgets.ToggleButtons(
            options=[("PlotlyMol", "plotlymol"), ("py3Dmol", "py3dmol")],
            value=app._viz_backend,
            tooltips=["Plotly-based interactive viewer", "WebGL viewer (py3Dmol)"],
            style={"button_width": "90px"},
            layout=layout_fn(margin="2px 0 4px 0"),
        )
        # Small "Rendering with: X" label — updated by _update_analysis_backend_label
        # after each render so the user can see what's actually rendering even
        # when preference is "auto" (per-task routing may select different
        # backends than the toggle suggests).
        app.viz_backend_label_ana = widgets.HTML(
            value=(
                f'<span style="font-size:12px;color:{_theme.css.TEXT_SUBTLE};font-style:italic">'
                "Rendering with: —</span>"
            ),
            # Hidden: it repeated the backend toggle right above it (the
            # widget is still kept up to date for diagnostics).
            layout=layout_fn(margin="0 0 8px 0", display="none"),
        )
        ana_backend_row = widgets.VBox(
            [
                widgets.HBox(
                    [
                        widgets.HTML(
                            f'<span style="font-size:12px;color:{_theme.css.TEXT_SUBTLE};'
                            'margin-right:6px;align-self:center">Backend:</span>'
                        ),
                        app.viz_backend_toggle_ana,
                    ],
                    layout=layout_fn(align_items="center"),
                ),
                app.viz_backend_label_ana,
            ],
        )
    else:
        app.viz_backend_toggle_ana = None  # type: ignore[assignment]
        app.viz_backend_label_ana = None  # type: ignore[assignment]
        ana_backend_row = None

    app._analysis_context_lbl = widgets.HTML(
        value=(
            f'<p style="color:{_theme.css.TEXT_SECONDARY};font-size:13px;margin:4px 0 12px">'
            "No result loaded yet. Run a calculation or load one from History.</p>"
        )
    )
    app._analysis_empty_html = widgets.HTML(
        value=(
            f'<p style="color:{_theme.css.TEXT_FAINT};font-size:13px;font-style:italic;margin:8px 0">'
            "No interactive analysis is available for this calculation type.<br>"
            "Run a Single Point, Geo Opt, or Frequency calculation to see "
            "energy-level diagrams, trajectory animations, and spectra here.</p>"
        ),
        layout=layout_fn(display="none"),
    )
    app._ana_unavail_html = widgets.HTML(value="", layout=layout_fn(display="none"))
    app._analysis_scroll_bridge = widgets.Output(
        layout=layout_fn(width="0px", height="0px", visibility="hidden")
    )
    app._build_ana_switcher()

    # Viewer beside Measurement. (app_workspace moves the backend toggle into
    # its view toolbar and drops this row.)
    app._ana_backend_row = ana_backend_row
    ana_right: list[Any] = [app._measure_panel]
    if ana_backend_row is not None:
        ana_right.append(ana_backend_row)
    # Kept as an attribute: app_workspace wraps this row (with the view
    # toolbar and atom list) into the viewer block that lives either in the
    # persistent workspace pane or here at the top of the Analysis tab.
    app._ana_viewer_row = side_by_side(
        [
            app._analysis_mol_output,
            app._mol_analysis_png_status,
            app._mol_analysis_png_inbox,
        ],
        ana_right,
        layout_fn=layout_fn,
    )
    ana_children = [
        app._analysis_scroll_bridge,
        app._analysis_context_lbl,
        app._ana_viewer_row,
    ]
    ana_children.extend(
        [
            app._analysis_empty_html,
            app._ana_unavail_html,
            app._orb_accordion,
            app._mulliken_accordion,
            app._pes_scan_accordion,
            app.traj_accordion,
            app.vib_accordion,
            app._ir_accordion,
            app._raman_accordion,
            app._iso_accordion,
            # Creating the accordion and registering it in _PANEL_META is not
            # enough — it also has to be a child of this VBox or it can never
            # render. Missed on the first pass (2026-08-05): the panel existed,
            # the registry knew about it, and the Analysis tab showed nothing.
            app._reorg_geom_accordion,
            app._tddft_accordion,
            app._ecd_accordion,
            app._nmr_accordion,
            app._bands_accordion,
        ]
    )
    app.analysis_tab_panel = widgets.VBox(
        ana_children,
        layout=layout_fn(padding="8px 0"),
    )
    app.analysis_tab_panel.add_class("quantui-analysis-tab-panel")
    app.post_calc_panel = app.analysis_tab_panel


def build_compare_section(app: Any, *, layout_fn: Any, rdkit_available: bool) -> None:
    """Build compare tab widgets and export accordion."""
    from quantui.app_compare_tools import build_compare_tools
    from quantui.checklist_widget import CheckList

    # Checkboxes, not a Ctrl/Shift-click list box.
    app.compare_select = CheckList(
        options=[("(no saved results)", "")],
        safe_cb=getattr(app, "_safe_cb", None),
    )
    # Before any saved result: what to do, instead of an empty list and a
    # Compare button (UX-17). After: a hint until two are ticked.
    app._compare_empty_html = widgets.HTML(
        f'<p style="font-size:14px;color:{_theme.css.TEXT_BODY};margin:4px 0 8px">'
        "No saved calculations yet. Run or load at least two calculations; "
        "they appear here automatically.</p>",
        layout=layout_fn(display="none"),
    )
    app._compare_hint_html = widgets.HTML(
        f'<span style="font-size:12px;color:{_theme.css.TEXT_SECONDARY}">'
        "Tick at least two results to compare them.</span>",
        layout=layout_fn(display="none"),
    )
    app.compare_refresh_btn = widgets.Button(
        description="Refresh",
        button_style="",
        icon="refresh",
        layout=layout_fn(width="100px"),
    )
    app.compare_btn = widgets.Button(
        description="Compare selected",
        button_style="primary",
        icon="bar-chart",
        disabled=True,
        layout=layout_fn(width="180px"),
    )
    app.compare_clear_btn = widgets.Button(
        description="Clear",
        button_style="",  # neutral: clearing a selection is not a warning
        icon="times",
        layout=layout_fn(width="90px"),
    )
    app.compare_output = widgets.Output()

    app.compare_panel = widgets.VBox(
        [
            widgets.HTML(
                f'<p style="color:{_theme.css.TEXT_SECONDARY};font-size:13px;margin:4px 0 8px">'
                "Tick two or more saved calculations to compare them side by side. "
                "Energies are shown relative to the first one ticked.</p>"
            ),
            widgets.HBox([app.compare_refresh_btn]),
            app._compare_empty_html,
            app.compare_select,
            app._compare_hint_html,
            widgets.HBox(
                [app.compare_btn, app.compare_clear_btn],
                layout=layout_fn(gap="8px", margin="6px 0"),
            ),
            app.compare_output,
            # Spectrum / structure overlay and reaction energies.
            build_compare_tools(app, layout_fn=layout_fn),
        ],
        layout=layout_fn(padding="8px 0"),
    )

    rdkit_note = (
        ""
        if rdkit_available
        else f'<p style="color:{_theme.css.TEXT_FAINT};font-size:12px;margin:4px 0 0">MOL/PDB export requires RDKit '
        "(<code>conda install -c conda-forge rdkit</code>).</p>"
    )
    export_content = widgets.VBox(
        [
            widgets.HTML(
                f'<p style="color:{_theme.css.TEXT_SECONDARY};font-size:13px;margin:0 0 8px">'
                "Download a self-contained PySCF script you can study or run outside "
                "the notebook, or a Gaussian-format input file (.gjf) for the same setup.</p>"
            ),
            widgets.HBox(
                [app.export_btn, app.export_gjf_btn],
                layout=layout_fn(flex_wrap="wrap", gap="6px"),
            ),
            app.export_status,
            widgets.HTML('<hr style="margin:10px 0 8px">'),
            widgets.HTML(
                f'<p style="color:{_theme.css.TEXT_SECONDARY};font-size:13px;margin:0 0 6px">'
                "Download the molecular structure in a standard chemistry file format.</p>"
                + rdkit_note
            ),
            widgets.HBox(
                [app.export_xyz_btn, app.export_mol_btn, app.export_pdb_btn],
                layout=layout_fn(flex_wrap="wrap", gap="6px"),
            ),
            app.struct_export_status,
            widgets.HTML('<hr style="margin:10px 0 8px">'),
            widgets.HTML(
                f'<p style="color:{_theme.css.TEXT_SECONDARY};font-size:13px;margin:0 0 6px">'
                "Bundle every file in this result folder into a single zip "
                "for sharing.</p>"
            ),
            widgets.HBox(
                [app._export_bundle_btn, app._export_bundle_status],
                layout=layout_fn(align_items="center", gap="6px"),
            ),
            # Download link for whatever was exported last (to the user's
            # own computer — exports are written where the kernel runs).
            app._download_html,
        ]
    )
    app.advanced_accordion = widgets.Accordion(children=[export_content])
    app.advanced_accordion.set_title(0, "Export")
    app.advanced_accordion.selected_index = None

    # Deferred to a background startup task (loads every saved result) — see
    # app._start_deferred_startup_tasks. Placeholder until then.
    app.compare_select.options = [("Loading saved results…", "")]
    from quantui.app_runflow import sync_compare_controls

    app.compare_select.on_change(lambda: sync_compare_controls(app))
    sync_compare_controls(app)


def build_output_tab(app: Any, *, layout_fn: Any) -> None:
    """Build the Output tab panel widgets."""
    app._log_output_html = widgets.HTML(
        f'<span style="color:{_theme.css.TEXT_SUBTLE};font-size:13px">'
        "No log yet — run a calculation first, or use "
        "<b>View log</b> in the History tab.</span>"
    )
    app._log_source_lbl = widgets.HTML()
    app._log_clear_btn = widgets.Button(
        description="Clear",
        button_style="",
        icon="times",
        layout=layout_fn(width="80px"),
    )
    app._clear_log_cache_btn = widgets.Button(
        description="Clear Log Cache",
        button_style="",
        icon="trash",
        tooltip=(
            "Delete the session event log (event_log.jsonl). "
            "Calculation performance data is preserved."
        ),
        layout=layout_fn(width="160px"),
    )
    app._clear_log_cache_confirm_btn = widgets.Button(
        description="Confirm clear?",
        button_style="danger",
        layout=layout_fn(width="140px", display="none"),
    )
    # The Log tab moved to be an Accordion inside the History tab. The
    # explanatory text no longer needs to say "Use View log in the
    # History tab" since the user IS in the History tab now.
    app.log_tab_panel = widgets.VBox(
        [
            widgets.HTML(
                f'<p style="color:{_theme.css.TEXT_SECONDARY};font-size:13px;margin:4px 0 8px">'
                "Raw PySCF output for the most recent calculation or the "
                "currently-selected history result. "
                "Energy-level diagrams, trajectories, and spectra are in the "
                "<b>Analysis</b> tab.</p>"
            ),
            widgets.HBox(
                [app._log_clear_btn],
                layout=layout_fn(margin="0 0 8px"),
            ),
            app._log_source_lbl,
            app._log_output_html,
            app._result_log_accordion,
            widgets.HTML(
                f'<hr style="border:none;border-top:1px solid {_theme.css.BORDER};margin:16px 0 10px"/>'
                f'<p style="color:{_theme.css.TEXT_SUBTLE};font-size:12px;margin:0 0 6px">'
                "Session event log — records molecule loads, calculations, "
                "and issue reports across this session.</p>"
            ),
            widgets.HBox(
                [app._clear_log_cache_btn, app._clear_log_cache_confirm_btn],
                layout=layout_fn(align_items="center", gap="8px"),
            ),
        ],
        layout=layout_fn(padding="8px 0"),
    )

    # Wrap the log panel in an Accordion + append to the
    # History tab. ``history_panel`` was built in
    # ``build_history_section`` earlier in the app-init sequence
    # (see app.py: _build_history_section runs BEFORE _build_output_tab).
    app._history_log_accordion = widgets.Accordion(
        children=[app.log_tab_panel],
        selected_index=None,
    )
    app._history_log_accordion.set_title(0, "PySCF output log")

    # Unfinished work. History is where "things I did
    # earlier" already lives, and an interrupted run is exactly that — it
    # just never produced a result to save. The whole box hides when nothing
    # is resumable, so it costs an empty tab nothing.
    app._resume_list_html = widgets.HTML(value="")
    app._resume_list_dd = widgets.Dropdown(
        options=[("(none)", "")],
        value="",
        description="Unfinished:",
        style={"description_width": "80px"},
        layout=layout_fn(width="460px"),
    )
    app._resume_restore_btn = widgets.Button(
        description="Load these settings",
        icon="rotate-left",
        tooltip=(
            "Put the molecule and settings from this interrupted run back into "
            "the Calculate tab so it can be resumed"
        ),
        layout=layout_fn(width="200px"),
    )
    app._resume_discard_btn = widgets.Button(
        description="Discard",
        tooltip="Delete this checkpoint. The interrupted run can no longer be resumed.",
        layout=layout_fn(width="110px"),
    )
    app._resume_list_box = widgets.VBox(
        [
            widgets.HTML(
                '<h4 style="margin:12px 0 4px">Unfinished calculations</h4>'
                f'<p style="color:{_theme.css.TEXT_SECONDARY};font-size:13px;margin:0 0 6px">Runs that '
                "stopped before finishing. Load one to put its settings back on "
                "the Calculate tab, then press Run to continue it.</p>"
            ),
            app._resume_list_dd,
            app._resume_list_html,
            widgets.HBox(
                [app._resume_restore_btn, app._resume_discard_btn],
                layout=layout_fn(gap="6px"),
            ),
        ],
        layout=layout_fn(display="none"),
    )

    app.history_panel.children = (
        *app.history_panel.children,
        app._resume_list_box,
        app._history_log_accordion,
    )


def build_slurm_jobs_tab(app: Any, *, layout_fn: Any) -> None:
    """Build the Cluster Jobs tab (shown when execution backend is SLURM)."""
    app._slurm_jobs_summary_html = widgets.HTML(
        value=(
            f'<div style="font-size:13px;color:{_theme.css.TEXT_STRONG};margin:4px 0 8px">'
            "Loading cluster jobs…</div>"
        )
    )
    app._slurm_jobs_table_html = widgets.HTML(value="")
    app._slurm_jobs_select = widgets.Dropdown(
        options=[("(no jobs)", "")],
        value="",
        description="Select job:",
        style={"description_width": "80px"},
        layout=layout_fn(width="100%"),
        disabled=True,
    )
    app._slurm_jobs_refresh_btn = widgets.Button(
        description="Refresh",
        icon="refresh",
        layout=layout_fn(width="110px"),
        tooltip="Refresh job statuses from SLURM and the registry",
    )
    app._slurm_jobs_view_btn = widgets.Button(
        description="View progress",
        button_style="primary",
        icon="play",
        layout=layout_fn(width="140px"),
        tooltip="Open Calculate tab and monitor the selected job",
    )
    app._slurm_jobs_cancel_btn = widgets.Button(
        description="Cancel job",
        button_style="warning",
        icon="stop",
        layout=layout_fn(width="120px"),
        tooltip="Cancel the selected active cluster job",
    )
    app._slurm_jobs_resubmit_btn = widgets.Button(
        description="Resubmit",
        icon="redo",
        layout=layout_fn(width="120px"),
        tooltip=(
            "Run a finished or failed job again in the same job folder, as a "
            "new attempt. Earlier attempts' files are kept."
        ),
    )
    app._slurm_jobs_remove_btn = widgets.Button(
        description="Remove",
        icon="trash",
        layout=layout_fn(width="110px"),
        tooltip="Remove a finished or error job from your registry",
    )
    app._slurm_jobs_status_html = widgets.HTML(
        value=(
            f'<span style="font-size:12px;color:{_theme.css.TEXT_SUBTLE}">'
            "Select a job and use View progress, Cancel, or Resubmit.</span>"
        )
    )

    app.slurm_jobs_tab_panel = widgets.VBox(
        [
            widgets.HTML(
                f'<p style="color:{_theme.css.TEXT_SECONDARY};font-size:13px;margin:4px 0 8px">'
                "Track SLURM batch jobs submitted from QuantUI. "
                "Active jobs count toward your concurrent limit — cancel or wait "
                "before submitting more.</p>"
            ),
            app._slurm_jobs_summary_html,
            app._slurm_jobs_refresh_btn,
            app._slurm_jobs_table_html,
            app._slurm_jobs_select,
            widgets.HBox(
                [
                    app._slurm_jobs_view_btn,
                    app._slurm_jobs_cancel_btn,
                    app._slurm_jobs_resubmit_btn,
                    app._slurm_jobs_remove_btn,
                ],
                layout=layout_fn(gap="8px", margin="6px 0"),
            ),
            app._slurm_jobs_status_html,
        ],
        layout=layout_fn(padding="8px 0"),
    )


def build_files_tab(app: Any, *, layout_fn: Any) -> None:
    """Build the read-only Files tab widgets."""
    app._files_root_dd = widgets.Dropdown(
        options=[("(loading)", "")],
        value="",
        description="Root:",
        style={"description_width": "40px"},
        layout=layout_fn(width="520px"),
    )
    app._files_path_html = widgets.HTML(
        value=(
            f'<span style="font-size:12px;color:{_theme.css.TEXT_SLATE}">'
            "Current folder: (not set)</span>"
        )
    )
    app._files_entries = widgets.Select(
        options=[("(no files)", "")],
        rows=12,
        description="",
        tooltip="Files in this folder",
        layout=layout_fn(width="100%"),
    )
    app._files_up_btn = widgets.Button(
        description="Up",
        icon="arrow-up",
        layout=layout_fn(width="80px"),
        tooltip="Go to parent folder",
    )
    app._files_open_btn = widgets.Button(
        description="Open",
        button_style="primary",
        icon="folder-open",
        layout=layout_fn(width="100px"),
        tooltip="Open selected folder or preview selected file",
    )
    app._files_refresh_btn = widgets.Button(
        description="Refresh",
        icon="refresh",
        layout=layout_fn(width="100px"),
        tooltip="Refresh roots, folder contents, and preview",
    )
    app._files_download_btn = widgets.Button(
        description="Download",
        icon="download",
        disabled=True,
        layout=layout_fn(width="120px"),
        tooltip="Download the selected file to this computer",
    )
    app._files_load_btn = widgets.Button(
        description="Load as molecule",
        icon="upload",
        disabled=True,
        layout=layout_fn(width="160px"),
        tooltip="Load the selected structure file (XYZ, MOL, SDF, PDB, …) into Calculate",
    )
    app._files_download_html = widgets.HTML(value="")
    app._files_status_html = widgets.HTML(
        value=(
            f'<span style="font-size:12px;color:{_theme.css.TEXT_SUBTLE}">'
            "Select a file to preview it; use Open to enter a folder.</span>"
        )
    )
    app._files_preview_output = widgets.Output(
        layout=layout_fn(
            border=f"1px solid {_theme.css.BORDER}",
            min_height="220px",
            max_height="420px",
            overflow="auto",
            padding="6px",
        )
    )

    app.files_tab_panel = widgets.VBox(
        [
            widgets.HTML(
                f'<p style="color:{_theme.css.TEXT_SECONDARY};font-size:13px;margin:4px 0 8px">'
                "Browse saved results and logs (read-only).</p>"
            ),
            app._files_root_dd,
            app._files_path_html,
            widgets.HBox(
                [
                    app._files_up_btn,
                    app._files_open_btn,
                    app._files_refresh_btn,
                    app._files_download_btn,
                    app._files_load_btn,
                ],
                layout=layout_fn(gap="8px", margin="6px 0", flex_wrap="wrap"),
            ),
            app._files_entries,
            app._files_status_html,
            app._files_download_html,
            app._files_preview_output,
        ],
        layout=layout_fn(padding="8px 0"),
    )


def build_help_section(app: Any, *, layout_fn: Any) -> None:
    """Build the floating help panel and top-bar help/exit buttons."""
    help_keys = list(HELP_TOPICS.keys())
    help_labels = [HELP_TOPICS[k]["title"] for k in help_keys]
    app.help_topic_dd = widgets.Dropdown(
        options=list(zip(help_labels, help_keys)),
        description="Topic:",
        style={"description_width": "60px"},
        layout=layout_fn(width="460px"),
    )
    app.help_content_html = widgets.HTML()
    app._render_help_topic()

    # The single-character "?" was visually noisy and hard to recognise
    # as the global help toggle.
    # Field-level "?" buttons (method_help_btn / basis_help_btn earlier
    # in this file) keep the symbol — for inline-with-input help it's
    # universally understood.
    app._help_btn = widgets.Button(
        description="Help",
        button_style="",
        icon="question-circle",
        tooltip="Help topics",
        layout=layout_fn(width="80px", margin="0 0 0 8px"),
    )

    app._exit_btn = widgets.Button(
        description="Exit",
        # Neutral until armed; the confirm step turns it red.
        button_style="",
        icon="power-off",
        tooltip="Shut down the QuantUI server and end this session",
        layout=layout_fn(width="80px", margin="0 0 0 8px"),
    )
    # Two-stage exit confirm: the first Exit click reveals this warning + the
    # Cancel button and re-labels Exit to "Confirm shutdown"; only a second
    # click shuts down. Prevents a single stray click from tearing down a
    # cluster/Voilà session — on NCShare the server process IS the interactive
    # job. Both start hidden; ``app_runflow._arm_exit`` shows them.
    app._exit_warn_html = widgets.HTML(value="", layout=layout_fn(display="none"))
    app._exit_cancel_btn = widgets.Button(
        description="Cancel",
        button_style="",
        tooltip="Keep the session running",
        layout=layout_fn(width="72px", margin="0 0 0 8px", display="none"),
    )
    app._exit_output = widgets.Output(layout=layout_fn(height="0px", overflow="hidden"))

    # The panel could only be closed by finding the Help button
    # again; give it its own close control.
    app._help_close_btn = widgets.Button(
        description="Close",
        icon="times",
        tooltip="Close the help panel (Esc)",
        layout=layout_fn(width="80px", margin="4px 12px 0 auto"),
    )
    # Target for the page-level Esc handler (app._HELP_ESC_JS).
    app._help_close_btn.add_class("quantui-help-close")
    app._help_intro_html = widgets.HTML(
        f'<p style="color:{_theme.css.TEXT_SECONDARY};font-size:13px;'
        'margin:4px 0 12px">'
        "Pick a topic. The <b>?</b> buttons in the Calculate tab "
        "open the matching one.</p>"
    )
    app.help_tab_panel = widgets.VBox(
        [
            widgets.HBox(
                [
                    app._help_intro_html,
                    app._help_close_btn,
                ],
                layout=layout_fn(width="100%", align_items="flex-start"),
            ),
            app.help_topic_dd,
            app.help_content_html,
        ],
        layout=layout_fn(
            display="none",
            padding="8px 0",
            border=f"1px solid {_theme.css.BORDER}",
            border_radius="6px",
            padding_left="12px",
            margin="0 0 8px",
        ),
    )
    # A side drawer over the app instead of a block that pushed every tab
    # down; see .quantui-drawer in app._APP_CSS.
    app.help_tab_panel.add_class("quantui-drawer")


def issue_intro_html() -> str:
    """Report Issue heading plus who will see the report (DEC-035 item 8)."""
    from quantui import issue_tracker

    audience = issue_tracker.issue_audience()
    if audience == issue_tracker.AUDIENCE_INSTRUCTOR:
        who = (
            "Sent to <b>your instructor</b>, with your username and a snapshot "
            "of this session (molecule, settings, recent steps). A copy stays "
            "on this computer."
        )
    elif audience == issue_tracker.AUDIENCE_CLUSTER_LOCAL:
        who = (
            "Saved in your own QuantUI folder on this cluster, with a snapshot "
            "of this session. It is <b>not sent to anyone</b> automatically: "
            "tell your instructor the issue number shown after you submit."
        )
    else:
        who = (
            "Saved <b>on this computer</b> with a snapshot of the session. "
            "It is not sent anywhere."
        )
    # Theme tokens, not fixed light-theme browns: on dark palettes the panel
    # background follows the theme and #92400e/#78350f text was unreadable.
    return (
        '<p style="font-size:13px;font-weight:600;margin:0 0 6px;'
        f'color:{_theme.css.ACCENT_WARNING}">&#9872; Report Issue</p>'
        f'<p style="font-size:12px;color:{_theme.css.TEXT_BODY};margin:0 0 8px">'
        f"{who}</p>"
    )


def build_issue_widgets(app: Any, *, layout_fn: Any) -> None:
    """Build issue-report widgets shown from the top toolbar."""
    app._issue_btn = widgets.Button(
        description="Report Issue",
        # Neutral, not "warning" yellow: it was the most eye-catching control
        # on every screen.
        button_style="",
        icon="flag",
        tooltip="Report a bug or unexpected behaviour observed in this session",
        layout=layout_fn(width="140px", margin="0 0 0 8px"),
    )
    app._issue_textarea = widgets.Textarea(
        placeholder=(
            "Describe what you observed — what you did, what you expected, "
            "and what actually happened."
        ),
        layout=layout_fn(width="100%", height="90px"),
    )
    app._issue_submit_btn = widgets.Button(
        description="Submit",
        button_style="success",
        layout=layout_fn(width="90px"),
    )
    app._issue_cancel_btn = widgets.Button(
        description="Cancel",
        button_style="",
        tooltip="Close without saving (Esc)",
        layout=layout_fn(width="80px"),
    )
    app._issue_cancel_btn.add_class("quantui-issue-cancel")  # Esc target
    app._issue_status_html = widgets.HTML()
    # Says who sees the report: the instructor (collection folder set, e.g.
    # on NCShare) or nobody but this computer (DEC-035 item 8).
    app._issue_intro_html = widgets.HTML(issue_intro_html())
    app._issue_overlay = widgets.VBox(
        [
            app._issue_intro_html,
            app._issue_textarea,
            widgets.HBox(
                [app._issue_submit_btn, app._issue_cancel_btn],
                layout=layout_fn(margin="6px 0 0", gap="8px"),
            ),
            app._issue_status_html,
        ],
        layout=layout_fn(
            display="none",
            border=f"1px solid {_theme.css.ACCENT_WARNING_LIGHT}",
            border_radius="6px",
            padding="12px 14px",
            margin="0 0 6px",
        ),
    )
    app._issue_overlay.add_class("quantui-drawer")


# ── Results tab empty state (UX-15) ─────────────────────────────────────────

_RESULTS_EMPTY_TEXT = (
    "No result yet. Load a molecule and press <b>Run Calculation</b> on the "
    "Calculate tab, or open a past calculation from History."
)
_RESULTS_RUNNING_TEXT = (
    "A calculation is running. Its result appears here when it finishes."
)


def _results_empty_html(running: bool) -> str:
    text = _RESULTS_RUNNING_TEXT if running else _RESULTS_EMPTY_TEXT
    return (
        f'<p style="font-size:14px;color:{_theme.css.TEXT_BODY};margin:4px 0 8px">'
        f"{text}</p>"
    )


def build_results_empty_state(app: Any, *, layout_fn: Any) -> None:
    """The Results tab before any result: what to do, with two shortcuts.

    Before UX-15 the tab showed only the Export accordion. Visibility follows
    the result card (``result_output``): see :func:`refresh_results_empty_state`.
    """
    app._results_empty_html = widgets.HTML(_results_empty_html(running=False))
    app._results_empty_calc_btn = widgets.Button(
        description="Go to Calculate",
        icon="flask",
        button_style="",
        layout=layout_fn(width="auto"),
    )
    app._results_empty_history_btn = widgets.Button(
        description="Open History",
        icon="history",
        button_style="",
        layout=layout_fn(width="auto"),
    )
    app._results_empty_box = widgets.VBox(
        [
            app._results_empty_html,
            widgets.HBox(
                [app._results_empty_calc_btn, app._results_empty_history_btn],
                layout=layout_fn(gap="8px", flex_wrap="wrap"),
            ),
        ],
        layout=layout_fn(
            border=f"1px dashed {_theme.css.BORDER}",
            border_radius="6px",
            padding="12px 16px",
            margin="0 0 12px",
        ),
    )
    app._results_empty_box.add_class("quantui-results-empty")

    def _to_tab(name: str) -> None:
        app.root_tab.selected_index = app._tab_index(name)

    app._results_empty_calc_btn.on_click(lambda _b: _to_tab("calculate"))
    app._results_empty_history_btn.on_click(lambda _b: _to_tab("history"))
    safe = getattr(app, "_safe_cb", lambda f: f)
    app.result_output.observe(
        safe(lambda _ch: refresh_results_empty_state(app)), names="outputs"
    )


def refresh_results_empty_state(app: Any, *, has_card: Any = None) -> None:
    """Show the empty state while the Results tab has no result card.

    *has_card* overrides the check of ``result_output.outputs`` (a cleared
    Output only reports empty once the browser syncs it back).
    """
    box = getattr(app, "_results_empty_box", None)
    if box is None:
        return
    if has_card is None:
        has_card = bool(getattr(app.result_output, "outputs", ()))
    running = bool(getattr(app, "_calc_running", False))
    app._results_empty_html.value = _results_empty_html(running=running)
    app._results_empty_calc_btn.layout.display = "none" if running else ""
    app._results_empty_history_btn.layout.display = "none" if running else ""
    box.layout.display = "none" if has_card else ""
