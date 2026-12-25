"""Crystals tab: periodic DFT with Quantum ESPRESSO (M-QE, QE.7).

A self-contained tab controller. It owns its widgets and talks to the app only
through ``app._queue_main_thread_callback`` (widget updates from the run
thread), ``app._get_results_dir()`` and ``app._safe_cb``. Runs go through the
``qe`` engine (:func:`quantui.engines.run_calc`) and are saved under
``<results>/crystals/<timestamp>_<formula>_<calc_type>/``; History, Compare
and the Analysis tab's Bands & DOS panel list them too (QE.7b,
:mod:`quantui.periodic.history`), and the tab's own "Previous runs" list
reloads them.
"""

from __future__ import annotations

import datetime as _dt
import html
import logging
import os
import tempfile
import threading
from pathlib import Path
from typing import Any, Callable, List, Optional, Tuple

import ipywidgets as widgets

from quantui import theme as _theme
from quantui.config import (
    PERIODIC_CALC_TYPES,
    PERIODIC_DEFAULT_KPOINT_PRESET,
    PERIODIC_KPOINT_PRESETS,
    PERIODIC_RESULTS_SUBDIR,
    PERIODIC_UPLOAD_ACCEPT,
)
from quantui.freq_ir_workers import available_cpu_count
from quantui.periodic.workflow import default_mpi_procs

logger = logging.getLogger(__name__)

_TEXT2 = _theme.css.TEXT_SECONDARY


def _p(text: str, *, muted: bool = True, size: int = 13) -> str:
    color = f"color:{_TEXT2};" if muted else ""
    return f'<p style="{color}font-size:{size}px;margin:2px 0 8px">{text}</p>'


def _remove_unfinished_run(workdir: Any) -> None:
    """Delete a crystal run folder that holds no ``result.json``."""
    if not workdir:
        return
    folder = Path(str(workdir))
    try:
        if folder.is_dir() and not (folder / "result.json").exists():
            import shutil

            shutil.rmtree(folder, ignore_errors=True)
    except OSError:
        logger.debug("Could not remove %s", folder, exc_info=True)


class _LogStream:
    """File-like log sink for a run thread; carries the Stop button's flag."""

    def __init__(self, sink: Callable[[str], None], cancel: threading.Event):
        self._sink = sink
        self._cancel = cancel
        self.cancel_check: Callable[[], bool] = cancel.is_set

    def write(self, text: str) -> int:
        if text:
            self._sink(text)
        return len(text)

    def flush(self) -> None:  # pragma: no cover - file protocol
        pass


#: Set by a site to say where Quantum ESPRESSO is offered when this
#: installation has no pw.x (``quantui.def`` points to ``quantui-qe.sif``).
QE_HINT_ENV = "QUANTUI_QE_HINT"


def qe_status() -> Tuple[bool, str]:
    """``(ready, html)``: whether pw.x and pseudopotentials were found."""
    from quantui.periodic.pseudo import PseudoError, find_pseudo_dir
    from quantui.periodic.workflow import pw_command

    if os.environ.get("QUANTUI_DISABLE_QE"):
        return False, "Quantum ESPRESSO is turned off on this system."
    cmd = pw_command()
    if cmd is None:
        hint = os.environ.get(QE_HINT_ENV, "").strip()
        if hint:
            # A site (e.g. the NCShare molecular image, DEC-040) says where
            # QE is offered instead; that beats a conda line that would not
            # work inside a read-only container.
            return False, (
                "<b>Quantum ESPRESSO is not in this installation.</b> "
                f"{html.escape(hint)} You can still browse the crystal library."
            )
        return False, (
            "<b>Quantum ESPRESSO is not installed.</b> Install it with "
            "<code>conda install -c conda-forge qe sssp</code> (Linux, macOS or "
            "WSL), then restart QuantUI. You can still browse the crystal library."
        )
    try:
        pseudo = find_pseudo_dir(pw_command=cmd[-1])
    except PseudoError as exc:
        return False, html.escape(str(exc))
    if pseudo is None:
        return False, (
            "<b>pw.x was found, but no pseudopotentials.</b> Install them with "
            "<code>conda install -c conda-forge sssp</code>, or set "
            "<code>QUANTUI_PSEUDO_DIR</code> to a folder of UPF files."
        )
    return True, (
        f"Quantum ESPRESSO: <code>{html.escape(cmd[-1])}</code> · "
        f"pseudopotentials: <code>{html.escape(str(pseudo))}</code>"
    )


class PeriodicTab:
    """Widgets and callbacks of the Crystals tab."""

    def __init__(self, app: Any, *, layout_fn: Callable[..., Any]):
        from quantui.periodic import list_crystals

        self.app = app
        self._layout = layout_fn
        self.crystal: Any = None
        self.result: Any = None
        self._cancel = threading.Event()
        self._running = False
        # The 3D cell view is drawn only once the tab has been opened: a
        # Plotly figure built before the app is on the page would inline all
        # of plotly.js (≈ 5 MB) into the widget (see quantui.plotly_embed).
        self._shown = False

        ready, status = qe_status()
        self.ready = ready
        self.status_html = widgets.HTML(
            f'<div style="{_theme.alert_box_style("info" if ready else "warning", padding="8px 12px")}">'
            f"{status}</div>"
        )

        # ── Structure ────────────────────────────────────────────────────
        self.source_tb = widgets.ToggleButtons(
            options=[("Crystal library", "library"), ("Upload a file", "upload")],
            value="library",
            style={"button_width": "130px"},
        )
        self.library_dd = widgets.Dropdown(
            options=[(name, key) for key, name in list_crystals()],
            value="Si",
            description="Crystal",
            layout=layout_fn(width="340px"),
        )
        self.upload = widgets.FileUpload(
            accept=PERIODIC_UPLOAD_ACCEPT,
            multiple=False,
            description="Structure file",
            layout=layout_fn(width="200px", display="none"),
        )
        self.upload_hint = widgets.HTML(
            _p(
                "CIF, POSCAR/CONTCAR, XSF, extended XYZ with a lattice, or a pw.x input."
            ),
            layout=layout_fn(display="none"),
        )
        self.structure_html = widgets.HTML()
        self.structure_view = widgets.HTML(layout=layout_fn(min_height="0"))

        # ── Setup ────────────────────────────────────────────────────────
        self.calc_dd = widgets.Dropdown(
            options=list(PERIODIC_CALC_TYPES.items()),
            value="bands_dos",
            description="Calculate",
            layout=layout_fn(width="340px"),
        )
        self.kpoint_dd = widgets.Dropdown(
            options=list(PERIODIC_KPOINT_PRESETS),
            value=PERIODIC_DEFAULT_KPOINT_PRESET,
            description="k-points",
            layout=layout_fn(width="340px"),
        )
        self.spin_cb = widgets.Checkbox(
            value=False, description="Spin-polarized (magnetic)", indent=False
        )
        # Start at the session's cores (Slurm allocation / CPU affinity);
        # the user can lower it. 1 when there is no mpirun (DEC-040, QE.8d).
        ncpu = max(1, available_cpu_count())
        self.mpi_int = widgets.BoundedIntText(
            value=min(ncpu, default_mpi_procs()) if ready else 1,
            min=1,
            max=ncpu,
            description="MPI procs",
            layout=layout_fn(width="180px"),
        )
        self.setup_note = widgets.HTML()

        # ── Run ──────────────────────────────────────────────────────────
        self.run_btn = widgets.Button(
            description="Run",
            button_style="primary",
            icon="play",
            disabled=not ready,
            layout=layout_fn(width="120px"),
        )
        self.stop_btn = widgets.Button(
            description="Stop",
            button_style="warning",
            icon="stop",
            disabled=True,
            layout=layout_fn(width="100px"),
        )
        # Batch (QE.9): shown only where SLURM submission is set up.
        self.submit_btn = widgets.Button(
            description="Submit to SLURM",
            icon="server",
            tooltip=(
                "Run this crystal as a batch job in the Quantum ESPRESSO image; "
                "it is saved to History when it finishes"
            ),
            layout=layout_fn(width="160px", display="none"),
        )
        self.run_status = widgets.HTML()
        self.log = widgets.Textarea(
            value="",
            placeholder="Quantum ESPRESSO output appears here during a run.",
            tooltip="Quantum ESPRESSO run log",
            disabled=True,
            layout=layout_fn(width="100%", height="220px"),
        )

        # ── Results ──────────────────────────────────────────────────────
        self.result_html = widgets.HTML(
            _p(
                "Results appear here after a run: energy, Fermi level, band gap, "
                "and the band structure and DOS plot."
            )
        )
        self.figure_html = widgets.HTML()
        self.previous_dd = widgets.Dropdown(
            options=[], description="Previous runs", layout=layout_fn(width="460px")
        )
        self.load_btn = widgets.Button(
            description="Load", icon="folder-open", layout=layout_fn(width="90px")
        )

        self.panel = self._assemble()
        self._wire()
        self._load_structure()
        self.refresh_previous()

    # ── Layout ───────────────────────────────────────────────────────────

    def _assemble(self) -> Any:
        L = self._layout
        left = widgets.VBox(
            [
                widgets.HTML('<h3 style="margin:14px 0 6px">Crystal structure</h3>'),
                self.source_tb,
                self.library_dd,
                widgets.HBox([self.upload], layout=L(gap="8px")),
                self.upload_hint,
                self.structure_html,
                self.structure_view,
            ],
            layout=L(flex="1 1 420px", min_width="0"),
        )
        right = widgets.VBox(
            [
                widgets.HTML('<h3 style="margin:14px 0 6px">Calculation</h3>'),
                widgets.HTML(
                    _p(
                        "Periodic plane-wave DFT: PBE with SSSP efficiency "
                        "pseudopotentials; cutoffs and k-point grids are chosen "
                        "for you."
                    )
                ),
                self.calc_dd,
                self.kpoint_dd,
                self.spin_cb,
                self.mpi_int,
                self.setup_note,
                widgets.HBox(
                    [self.run_btn, self.stop_btn, self.submit_btn, self.run_status],
                    layout=L(align_items="center", gap="8px", margin="8px 0"),
                ),
                self.log,
            ],
            layout=L(flex="1 1 420px", min_width="0"),
        )
        results = widgets.VBox(
            [
                widgets.HTML('<h3 style="margin:14px 0 6px">Results</h3>'),
                self.result_html,
                self.figure_html,
                widgets.HBox(
                    [self.previous_dd, self.load_btn],
                    layout=L(align_items="center", gap="8px", margin="8px 0"),
                ),
            ]
        )
        return widgets.VBox(
            [
                self.status_html,
                widgets.HBox(
                    [left, right],
                    layout=L(
                        flex_flow="row wrap", align_items="flex-start", gap="0 28px"
                    ),
                ),
                results,
            ],
            layout=L(padding="8px 0"),
        )

    def _wire(self) -> None:
        cb = self.app._safe_cb
        self.source_tb.observe(cb(self._on_source), names="value")
        self.library_dd.observe(cb(lambda _c: self._load_structure()), names="value")
        self.upload.observe(cb(self._on_upload), names="value")
        self.calc_dd.observe(cb(lambda _c: self._update_setup_note()), names="value")
        self.kpoint_dd.observe(cb(lambda _c: self._update_setup_note()), names="value")
        self.run_btn.on_click(lambda _b: self.start_run())
        self.stop_btn.on_click(lambda _b: self.stop_run())
        self.load_btn.on_click(lambda _b: self.load_selected())
        self.submit_btn.on_click(lambda _b: self.submit_batch())
        try:
            from quantui.backends.dispatch import is_slurm_available

            if is_slurm_available():
                self.submit_btn.layout.display = ""
        except Exception:  # noqa: BLE001 — no batch support here
            pass

    # ── Structure ────────────────────────────────────────────────────────

    def _on_source(self, change: Any) -> None:
        upload = change["new"] == "upload"
        self.library_dd.layout.display = "none" if upload else ""
        self.upload.layout.display = "" if upload else "none"
        self.upload_hint.layout.display = "" if upload else "none"
        if not upload:
            self._load_structure()

    def _on_upload(self, change: Any) -> None:
        files = change["new"]
        if not files:
            return
        item = (
            files[0] if isinstance(files, (list, tuple)) else next(iter(files.values()))
        )
        name = str(item.get("name") or item.get("metadata", {}).get("name") or "upload")
        content = item.get("content")
        data = bytes(content) if content is not None else b""
        self.load_file(name, data)

    def load_file(self, name: str, data: bytes) -> bool:
        """Read an uploaded structure file; True when it held a crystal."""
        from quantui.periodic import CrystalError, load_crystal

        safe = Path(name).name or "structure"
        with tempfile.TemporaryDirectory(prefix="quantui-xtal-") as tmp:
            path = Path(tmp) / safe
            path.write_bytes(data)
            try:
                crystal = load_crystal(path)
            except CrystalError as exc:
                self._show_structure_error(str(exc))
                return False
        self._set_crystal(crystal)
        return True

    def _load_structure(self) -> None:
        from quantui.periodic import build_crystal

        try:
            self._set_crystal(build_crystal(self.library_dd.value))
        except Exception as exc:  # noqa: BLE001 — shown to the user
            self._show_structure_error(
                f"Could not build {self.library_dd.value}: {exc}"
            )

    def _show_structure_error(self, message: str) -> None:
        self.crystal = None
        self.structure_view.value = ""
        self.structure_html.value = (
            f'<div style="{_theme.alert_box_style("error", padding="8px 12px")}">'
            f"{html.escape(message)}</div>"
        )
        self._update_setup_note()

    def _set_crystal(self, crystal: Any) -> None:
        from quantui.periodic.library import CRYSTAL_LIBRARY

        self.crystal = crystal
        self.spin_cb.value = crystal.magnetic_moments is not None
        la, lb, lc = crystal.lattice_lengths
        al, be, ga = crystal.lattice_angles
        note = ""
        key = (
            crystal.source.split(":", 1)[1]
            if crystal.source.startswith("library:")
            else ""
        )
        if key in CRYSTAL_LIBRARY:
            note = html.escape(CRYSTAL_LIBRARY[key].notes)
        self.structure_html.value = (
            f"<b>{html.escape(crystal.label or crystal.get_formula())}</b> · "
            f"{html.escape(crystal.get_reduced_formula())}, {crystal.n_atoms} atoms "
            f"in the cell<br>"
            f'<span style="color:{_TEXT2};font-size:13px">'
            f"a, b, c = {la:.3f}, {lb:.3f}, {lc:.3f} Å · "
            f"α, β, γ = {al:.1f}°, {be:.1f}°, {ga:.1f}° · V = {crystal.volume:.2f} Å³"
            f"</span>" + (_p(note) if note else "")
        )
        self.structure_view.value = ""
        self._render_view()
        self._update_setup_note()

    def on_shown(self) -> None:
        """Called when the Crystals tab is selected: draw the cell view."""
        if not self._shown:
            self._shown = True
            self._render_view()

    def _render_view(self) -> None:
        if not self._shown or self.crystal is None:
            return
        try:
            from quantui.periodic.plots import plot_crystal
            from quantui.plotly_embed import figure_html

            self.structure_view.value = figure_html(
                plot_crystal(self.crystal), config={"displaylogo": False}
            )
        except Exception as exc:  # noqa: BLE001 — the view is optional
            logger.debug("crystal view failed: %s", exc)
            self.structure_view.value = ""

    def _update_setup_note(self) -> None:
        if self.crystal is None:
            self.setup_note.value = ""
            self.run_btn.disabled = True
            return
        from quantui.periodic import kgrid_from_spacing
        from quantui.periodic.pseudo import sssp_table

        scf_sp, dos_sp = PERIODIC_KPOINT_PRESETS[self.kpoint_dd.value]
        grid = "×".join(map(str, kgrid_from_spacing(self.crystal, scf_sp)))
        parts = [f"SCF k-grid {grid}"]
        if self.calc_dd.value in ("dos", "bands_dos"):
            parts.append(
                "DOS grid "
                + "×".join(map(str, kgrid_from_spacing(self.crystal, dos_sp)))
            )
        table = sssp_table()
        cut = [float(table[e]["ecutwfc"]) for e in self.crystal.elements if e in table]
        if cut:
            parts.append(f"cutoff {max(cut):g} Ry")
        missing = [e for e in self.crystal.elements if e not in table]
        text = " · ".join(parts)
        if missing:
            text += f" · no SSSP entry for {', '.join(missing)}"
        self.setup_note.value = _p(text)
        self.run_btn.disabled = not self.ready or self._running

    # ── Run ──────────────────────────────────────────────────────────────

    def build_request(self) -> Any:
        from quantui.engines import EngineRequest

        scf_sp, dos_sp = PERIODIC_KPOINT_PRESETS[self.kpoint_dd.value]
        options = {
            "kspacing": scf_sp,
            "dos_kspacing": dos_sp,
            "spin_polarized": bool(self.spin_cb.value),
            "mpi_procs": int(self.mpi_int.value),
            "keep_scratch": False,
        }
        return EngineRequest(
            request_id=_dt.datetime.now().strftime("%Y%m%d%H%M%S%f"),
            calc_type=self.calc_dd.value,
            method="PBE",
            basis="SSSP-efficiency",
            charge=0,
            multiplicity=1,
            molecule=self.crystal.to_dict(),
            options=options,
        )

    def _run_folder(self, request: Any) -> Path:
        stamp = _dt.datetime.now().strftime("%Y-%m-%d_%H-%M-%S-%f")
        name = f"{stamp}_{self.crystal.get_reduced_formula()}_{request.calc_type}"
        base = Path(self.app._get_results_dir()) / PERIODIC_RESULTS_SUBDIR
        return base / name

    def start_run(self, *, wait: bool = False) -> None:
        """Start a run in a background thread (``wait`` joins it; for tests)."""
        if self._running or self.crystal is None:
            return
        request = self.build_request()
        folder = self._run_folder(request)
        request.options["workdir"] = str(folder)
        self._cancel.clear()
        self._running = True
        self.run_btn.disabled = True
        self.stop_btn.disabled = False
        self.log.value = ""
        self.run_status.value = _p("Running…", muted=False)
        stream = _LogStream(self._append_log, self._cancel)
        request.progress_stream = stream

        def work() -> None:
            from quantui.cancellation import CalcCancelled
            from quantui.engines import EngineError, run_calc

            value: Any = None
            error: Optional[str] = None
            try:
                value = run_calc(request).native_result
            except CalcCancelled:
                error = "Stopped."
                # A stopped run has no result.json, so History never lists
                # it: do not leave its folder behind.
                _remove_unfinished_run(request.options.get("workdir"))
            except EngineError as exc:
                error = exc.user_message
            except Exception as exc:  # noqa: BLE001 — shown to the user
                logger.exception("Crystal run failed")
                error = f"{type(exc).__name__}: {exc}"
            self.app._queue_main_thread_callback(self._finish, value, error)

        thread = threading.Thread(target=work, daemon=True, name="quantui-qe-run")
        thread.start()
        if wait:
            thread.join()

    def batch_request(self) -> Any:
        """The SLURM :class:`CalculationRequest` for the current setup (QE.9)."""
        from quantui.backends.base import CalculationRequest
        from quantui.backends.periodic_batch import check_periodic_request

        req = self.build_request()
        options = {
            k: v
            for k, v in req.options.items()
            if k not in ("mpi_procs", "keep_scratch", "workdir")
        }
        molecule = dict(req.molecule)
        molecule["label"] = self.crystal.label or self.crystal.get_reduced_formula()
        request = CalculationRequest(
            request_id="",
            calc_type=req.calc_type,
            method=req.method,
            basis=req.basis,
            charge=0,
            multiplicity=1,
            molecule=molecule,
            options=options,
            run_context={"source": "crystals_tab"},
        )
        check_periodic_request(request)
        return request

    def submit_batch(self) -> Optional[str]:
        """Submit the current crystal as a SLURM job; return its request id."""
        if self.crystal is None:
            return None
        try:
            from quantui.backends.dispatch import slurm_backend_for_app

            request = self.batch_request()
            request_id = slurm_backend_for_app(self.app).dispatch(request)
        except Exception as exc:  # noqa: BLE001 — shown to the user
            logger.warning("crystal batch submit failed", exc_info=True)
            self.run_status.value = (
                f'<span style="color:{_theme.css.ACCENT_ERROR}">Could not submit: '
                f"{html.escape(str(exc))}</span>"
            )
            return None
        self.run_status.value = _p(
            f"Submitted batch job <code>{html.escape(str(request_id))}</code>. "
            "Follow it in Cluster Jobs; it is saved to History when it finishes.",
            muted=False,
        )
        try:
            from quantui.app_slurm import refresh_slurm_jobs_tab_in_background

            refresh_slurm_jobs_tab_in_background(self.app)
        except Exception:  # noqa: BLE001 — the job is submitted either way
            logger.debug("Cluster Jobs refresh failed", exc_info=True)
        return str(request_id)

    def _append_log(self, text: str) -> None:
        def apply() -> None:
            value = self.log.value + text
            self.log.value = value[-60000:]

        self.app._queue_main_thread_callback(apply)

    def stop_run(self) -> None:
        if self._running:
            self._cancel.set()
            self.run_status.value = _p("Stopping…", muted=False)

    def _finish(self, result: Any, error: Optional[str]) -> None:
        self._running = False
        self.stop_btn.disabled = True
        self._update_setup_note()
        if error is not None:
            self.run_status.value = _theme.status_html("error", html.escape(error))
            return
        self.run_status.value = _p("Done.", muted=False)
        self.show_result(result)
        self.refresh_previous()
        self._publish(result)

    def _publish(self, result: Any) -> None:
        """Put a finished run into History, Compare and the Analysis tab.

        Best effort: a stub app (tests) or a broken panel must not turn a
        finished run into an error.
        """
        app = self.app
        for name in ("_refresh_results_browser", "_populate_compare_list"):
            fn = getattr(app, name, None)
            if callable(fn):
                try:
                    fn()
                except Exception:  # noqa: BLE001
                    logger.debug("%s after crystal run failed", name, exc_info=True)
        build = getattr(app, "_build_history_context", None)
        apply = getattr(app, "_apply_analysis_context", None)
        if not (callable(build) and callable(apply) and result.workdir):
            return
        try:
            ctx = build(Path(result.workdir))
            if ctx is not None:
                ctx.live_result = result
                ctx.source = "live"
                apply(ctx)
        except Exception:  # noqa: BLE001
            logger.debug("Analysis update after crystal run failed", exc_info=True)

    # ── Results ──────────────────────────────────────────────────────────

    def show_result(self, result: Any) -> None:
        self.result = result
        lines = "".join(
            f"<li>{html.escape(line)}</li>" for line in result.summary_lines()
        )
        warn = "".join(
            f'<div style="{_theme.alert_box_style("warning", padding="6px 10px")}">'
            f"{html.escape(w)}</div>"
            for w in result.warnings
        )
        folder = (
            _p(f"Files: <code>{html.escape(result.workdir)}</code>")
            if result.workdir
            else ""
        )
        self.result_html.value = (
            f'<ul style="margin:4px 0 8px 18px">{lines}</ul>{warn}{folder}'
        )
        if result.bands is None and result.dos is None:
            self.figure_html.value = _p(
                "This was an energy-only run. Choose “Band structure” or "
                "“Density of states” to see a plot."
            )
            return
        from quantui.periodic.plots import plot_bands_dos
        from quantui.plotly_embed import figure_html

        self.figure_html.value = figure_html(
            plot_bands_dos(result), config={"displaylogo": False}
        )

    def previous_runs(self) -> List[Tuple[str, str]]:
        base = Path(self.app._get_results_dir()) / PERIODIC_RESULTS_SUBDIR
        if not base.is_dir():
            return []
        out = []
        for d in sorted(base.iterdir(), reverse=True):
            if (d / "result.json").is_file():
                out.append((d.name, str(d)))
        return out

    def refresh_previous(self) -> None:
        runs = self.previous_runs()
        self.previous_dd.options = runs
        self.previous_dd.value = runs[0][1] if runs else None
        self.load_btn.disabled = not runs

    def load_selected(self) -> bool:
        from quantui.periodic import PeriodicResult

        path = self.previous_dd.value
        if not path:
            return False
        try:
            result = PeriodicResult.load_json(Path(path) / "result.json")
        except Exception as exc:  # noqa: BLE001 — shown to the user
            self.run_status.value = (
                f'<span style="color:{_theme.css.ACCENT_ERROR}">Could not load '
                f"{html.escape(Path(path).name)}: {html.escape(str(exc))}</span>"
            )
            return False
        self.show_result(result)
        return True


def build_periodic_tab(app: Any, *, layout_fn: Callable[..., Any]) -> None:
    """Create ``app._periodic`` and ``app.periodic_tab_panel``."""
    try:
        app._periodic = PeriodicTab(app, layout_fn=layout_fn)
        app.periodic_tab_panel = app._periodic.panel
    except Exception as exc:  # noqa: BLE001 — a broken tab must not break the app
        logger.exception("Crystals tab failed to build")
        app._periodic = None
        app.periodic_tab_panel = widgets.VBox(
            [
                widgets.HTML(
                    f'<div style="{_theme.alert_box_style("error")}">The Crystals tab '
                    f"could not start: {html.escape(str(exc))}</div>"
                )
            ]
        )
