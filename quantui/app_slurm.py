"""
SLURM execution path for QuantUIApp.

Submits batch jobs via :class:`~quantui.backends.slurm.SlurmBackend`, polls the
on-disk registry + staging logs, and ingests finished single-point results into
History. Local in-kernel runs remain the default.
"""

from __future__ import annotations

import html
import json
import logging
import threading
import time
from pathlib import Path
from typing import Any

from IPython.display import HTML

from quantui import theme as _theme
from quantui.backends import cluster_config as _cluster_cfg
from quantui.backends.base import CALC_TYPES
from quantui.backends.dispatch import (
    build_calculation_request,
    calc_type_key_from_app,
    is_slurm_available,
    slurm_backend_for_app,
    slurm_unavailable_user_message,
)
from quantui.backends.registry import JobRecord, JobRegistry
from quantui.backends.slurm_errors import format_error_html
from quantui.security import SecurityError

logger = logging.getLogger(__name__)

_POLL_INTERVAL_S = 2.0
# Consecutive failed monitor polls before the monitor gives up (and releases Run).
_MONITOR_MAX_FAILURES = 3
_SUPPORTED_SLURM_CALC_TYPES = frozenset(CALC_TYPES)
_ACTIVE_SLURM_STATUSES = frozenset({"queued", "pending", "running", "submitted"})
_DISMISSABLE_SLURM_STATUSES = frozenset({"success", "error", "cancelled", "prepared"})
# One Cluster Jobs refresh at a time: two at once could ingest the same
# finished attempt into History twice.
_REFRESH_LOCK = threading.Lock()


def _in_background(app: Any, work: Any, on_done: Any, *, name: str) -> None:
    """Run *work()* off the kernel thread, then ``on_done(value, error)`` on it.

    squeue/sacct/scancel are subprocesses, and a cancel waits up to
    ``cancel_confirm_timeout_seconds()`` (30 s) for SLURM to confirm, so they
    must not run in a widget callback, which would freeze every other
    widget in the app meanwhile (audit HPC-21). Widget updates go through
    ``app._queue_main_thread_callback``, as the run and monitor threads do.
    Where threads are unavailable (Pyodide) it runs inline.
    """

    def _target() -> None:
        value: Any = None
        error: BaseException | None = None
        try:
            value = work()
        except Exception as exc:  # noqa: BLE001 — handed to on_done to show
            logger.exception("Background SLURM task %s failed", name)
            error = exc
        app._queue_main_thread_callback(on_done, value, error)

    try:
        threading.Thread(target=_target, daemon=True, name=name).start()
    except RuntimeError:
        _target()


def max_concurrent_slurm_jobs() -> int:
    return _cluster_cfg.max_concurrent_jobs()


def submit_cooldown_seconds() -> int:
    return _cluster_cfg.submit_cooldown_seconds()


def _reconcile_slurm_registry(app: Any) -> None:
    """Drop stale active rows before limit/cooldown checks or tab refresh."""
    if not is_slurm_available():
        return
    ensure_job_registry(app)
    try:
        slurm_backend_for_app(app).reconcile_stale_records()
    except Exception:  # noqa: BLE001 — reconciliation must not break the UI
        logger.exception("Failed to reconcile SLURM registry")


def list_slurm_jobs(app: Any) -> list[JobRecord]:
    ensure_job_registry(app)
    return [
        record
        for record in app._job_registry.list_all()
        if record.backend_id == "cluster_slurm"
    ]


def active_slurm_job_count(app: Any) -> int:
    return sum(
        1
        for record in list_slurm_jobs(app)
        if record.status.lower() in _ACTIVE_SLURM_STATUSES
    )


def slurm_submit_block_reason(app: Any) -> str | None:
    """Return a user-facing reason when a new SLURM submit should be blocked."""
    _reconcile_slurm_registry(app)

    cooldown = submit_cooldown_seconds()
    if cooldown > 0:
        registry = ensure_job_registry(app)
        since = registry.seconds_since_last_slurm_submit()
        if since is not None and since < cooldown:
            remaining = max(1, int(cooldown - since + 0.999))
            return f"Please wait {remaining}s before submitting another cluster job."

    limit = max_concurrent_slurm_jobs()
    active = active_slurm_job_count(app)
    if active >= limit:
        return (
            f"Concurrent job limit reached ({active}/{limit}). "
            "Open the Cluster Jobs tab to view running jobs or cancel one."
        )
    return None


def slurm_jobs_tab_visible(app: Any) -> bool:
    return use_slurm_execution(app)


def _reset_run_ui_after_submit_failure(app: Any) -> None:
    app._calc_running = False
    app.run_btn.disabled = False
    app.cancel_btn.disabled = True
    app.log_clear_btn.disabled = False


def ensure_job_registry(app: Any) -> JobRegistry:
    registry = getattr(app, "_job_registry", None)
    if registry is None:
        registry = JobRegistry()
        app._job_registry = registry
    return registry


def ingest_finished_jobs_on_startup(app: Any) -> list[Path]:
    """Save finished batch attempts to History (app start and History Refresh).

    Runs whether or not SLURM is available *here*: ``quantui-batch`` jobs are
    submitted over SSH from a login node, while the app usually runs in an
    OnDemand session where ``sbatch`` is absent and the
    Cluster Jobs tab never refreshes. The History tab's Refresh button runs
    it too, so a job that finishes while the app is open
    appears without a restart. Skipped
    when no job registry exists yet, so the app does not create
    ``~/.quantui/jobs`` for users who have never run a batch job.
    """
    if not _cluster_cfg.default_jobs_root().expanduser().is_dir():
        return []
    try:
        saved = ingest_new_slurm_attempts(app)
    except Exception:  # noqa: BLE001 — startup must not fail over a job folder
        logger.exception("Failed to ingest finished SLURM attempts at startup")
        return []
    refresh_batch_jobs_note(app)
    if saved:
        from quantui.app_runflow import refresh_results_browser

        try:
            refresh_results_browser(app)
        except Exception:  # noqa: BLE001
            logger.exception("Failed to refresh History after SLURM ingest")
    return saved


def batch_jobs_note_html(views: list) -> str:
    """The History panel's list of batch jobs not finished yet."""
    if not views:
        return ""
    rows = []
    for v in views:
        pct = (
            f" ({v.percent:.0f}%)"
            if v.state == "running" and isinstance(v.percent, (int, float))
            else ""
        )
        rows.append(
            f"<li><code>{html.escape(v.name)}</code> "
            f"{html.escape(v.calc_type)} {html.escape(v.method)}/"
            f"{html.escape(v.basis)}: <b>{html.escape(v.state)}</b>{pct} "
            f"<span style='color:{_theme.css.TEXT_SUBTLE}'>"
            f"{html.escape(v.detail)}</span></li>"
        )
    return (
        f'<div style="font-size:12px;color:{_theme.css.TEXT_STRONG};margin:6px 0">'
        f"<b>Batch jobs not finished yet</b> ({len(views)}). Each appears in "
        "History when it finishes; press Refresh to check."
        f'<ul style="margin:4px 0 0 18px;padding:0">{"".join(rows)}</ul></div>'
    )


def refresh_batch_jobs_note(app: Any) -> None:
    """Show batch jobs still waiting or running, read from their job folders.

    The app usually runs where there is no ``squeue`` (OnDemand) while jobs
    are submitted with ``quantui-batch`` over SSH, so the state comes from
    each job folder (``backends/batch_status``), not from Slurm.
    """
    note = getattr(app, "_batch_jobs_html", None)
    if note is None:
        return
    try:
        from quantui.backends.batch_status import job_views

        views = job_views(ensure_job_registry(app), unfinished_only=True)
    except Exception:  # noqa: BLE001 — a bad job folder must not break History
        logger.exception("Failed to read batch job states")
        views = []
    note.value = batch_jobs_note_html(views)
    note.layout.display = "" if views else "none"


def startup_slurm_check(app: Any) -> None:
    """On app load, surface any in-flight SLURM jobs from the registry."""
    ingest_finished_jobs_on_startup(app)
    if not is_slurm_available():
        return
    ensure_job_registry(app)
    _reconcile_slurm_registry(app)
    active = [
        r for r in app._job_registry.list_active() if r.backend_id == "cluster_slurm"
    ]
    if not active:
        return
    refresh_slurm_jobs_tab(app)
    _update_slurm_jobs_tab_title(app)
    record = active[0]
    _show_slurm_banner(
        app,
        f"SLURM job still active (status: {html.escape(record.status)}). "
        f"Click <b>View progress</b> to reconnect.",
        request_id=record.request_id,
    )


def submit_slurm_run(app: Any) -> None:
    """Submit the current configuration to SLURM and start the monitor thread."""
    if not is_slurm_available():
        app.run_status.value = slurm_unavailable_user_message()
        return

    calc_type = calc_type_key_from_app(app)
    if calc_type not in _SUPPORTED_SLURM_CALC_TYPES:
        app.run_status.value = (
            f"SLURM batch mode does not support "
            f"{app.calc_type_dd.value!r} yet. Switch to Local."
        )
        return

    block_reason = slurm_submit_block_reason(app)
    if block_reason:
        app.run_status.value = block_reason
        _append_run_html(app, format_error_html(block_reason))
        return

    ensure_job_registry(app)
    backend = slurm_backend_for_app(app)
    try:
        request = build_calculation_request(app)
        # A reactant + product request the worker would refuse (TS.4).
        from quantui.backends.batch_input import check_ts_product

        check_ts_product(request)
    except ValueError as exc:  # BatchInputError too; an empty product box
        app.run_status.value = str(exc)
        _append_run_html(app, format_error_html(str(exc)))
        return

    app._calc_running = True
    app._slurm_monitor_stop = threading.Event()
    app.cancel_btn.disabled = False
    app.log_clear_btn.disabled = True
    app.run_btn.disabled = True
    app.run_status.value = "Submitting to SLURM…"

    name_widget = getattr(app, "_slurm_job_name_txt", None)
    job_name = (str(name_widget.value).strip() or None) if name_widget else None

    try:
        request_id = backend.dispatch(request, job_name=job_name)
    except SecurityError as exc:
        _reset_run_ui_after_submit_failure(app)
        app.run_status.value = str(exc)
        _append_run_html(app, format_error_html(str(exc)))
        refresh_slurm_jobs_tab(app)
        _update_slurm_jobs_tab_title(app)
        return
    except (RuntimeError, OSError) as exc:
        # OSError: the job folder or record could not be written (disk
        # full, permissions); the Run button must come back either way.
        _reset_run_ui_after_submit_failure(app)
        app.run_status.value = "SLURM submission failed."
        _append_run_html(app, format_error_html(str(exc)))
        return

    if name_widget is not None:
        # A name belongs to one job; clear it so the next submit does not
        # silently reuse it (it would get a _2 suffix).
        name_widget.value = ""
    refresh_slurm_jobs_tab(app)
    _update_slurm_jobs_tab_title(app)

    app._slurm_active_request_id = request_id
    record = app._job_registry.load(request_id)
    slurm_id = record.slurm_job_id if record else "?"
    app.run_status.value = f"Submitted to SLURM (job {slurm_id}). Monitoring…"
    _append_run_stdout(
        app,
        f"\nSubmitted batch job {slurm_id} (request {request_id})\n"
        f"Job directory: {(record.job_dir or record.staging_dir) if record else '?'}\n",
    )
    threading.Thread(
        target=_monitor_slurm_job,
        args=(app, request_id),
        daemon=True,
        name=f"quantui-slurm-monitor-{request_id}",
    ).start()


def cancel_slurm_job(app: Any, request_id: str) -> bool:
    """Cancel a SLURM job by registry request id. Returns True when confirmed.

    Blocks until SLURM confirms (up to the cancel timeout): the UI calls it
    through :func:`cancel_slurm_job_in_background`.
    """
    ensure_job_registry(app)
    return bool(slurm_backend_for_app(app).cancel(request_id))


def cancel_slurm_job_in_background(app: Any, request_id: str, on_done: Any) -> None:
    """:func:`cancel_slurm_job` off the kernel thread; ``on_done(ok)`` on it.

    A cancel that raises counts as not confirmed. A monitor following this
    job keeps running meanwhile; *on_done* decides whether to stop it.
    """

    def _done(ok: Any, error: BaseException | None) -> None:
        on_done(bool(ok) and error is None)

    _in_background(
        app,
        lambda: cancel_slurm_job(app, request_id),
        _done,
        name=f"quantui-slurm-cancel-{request_id}",
    )


def slurm_cancel_user_message(app: Any, request_id: str) -> str:
    """Return a user-facing cancel outcome message for *request_id*."""
    record = ensure_job_registry(app).load(request_id)
    if record is None:
        return "SLURM job record not found."
    if record.status == "cancelled":
        return f"SLURM job {request_id} cancelled."
    err = record.error or {}
    if err.get("user_message"):
        return str(err["user_message"])
    return f"Could not cancel SLURM job {request_id}."


def cancel_slurm_run(app: Any) -> bool:
    """Start cancelling the monitored SLURM job; True when a cancel started.

    Returns at once: scancel and the wait for SLURM's confirmation run on a
    background thread (audit HPC-21). The Cancel button stays disabled
    meanwhile, and the monitor's status lines are held back so they do not
    overwrite "Cancelling…". Confirmed: the monitor stops and Run is
    released. Not confirmed: the error is shown, Cancel comes back and the
    monitor keeps following the job.
    """
    request_id = getattr(app, "_slurm_active_request_id", None)
    if not request_id:
        return False
    if getattr(app, "_slurm_cancel_in_flight", None) == request_id:
        return True
    app._slurm_cancel_in_flight = request_id
    app.cancel_btn.disabled = True
    app.cancel_btn.description = "Cancelling…"
    app.run_status.value = f"Cancelling SLURM job {request_id}…"

    def _done(ok: bool) -> None:
        app._slurm_cancel_in_flight = None
        message = slurm_cancel_user_message(app, request_id)
        still_followed = getattr(app, "_slurm_active_request_id", None) == request_id
        if still_followed or not ok:
            app.run_status.value = message
        if ok:
            if still_followed:
                _finish_slurm_monitor(app, request_id)
            return
        _append_run_html(app, format_error_html(message))
        if still_followed:
            app.cancel_btn.disabled = False
            app.cancel_btn.description = "Cancel"
        refresh_slurm_jobs_tab_in_background(app)

    cancel_slurm_job_in_background(app, request_id, _done)
    return True


def remove_slurm_job_record(app: Any, request_id: str) -> bool:
    """Delete a terminal registry row (does not remove staging files)."""
    registry = ensure_job_registry(app)
    record = registry.load(request_id)
    if record is None:
        return False
    if record.status.lower() in _ACTIVE_SLURM_STATUSES:
        return False
    if getattr(app, "_slurm_active_request_id", None) == request_id:
        _finish_slurm_monitor(app, request_id)
    return registry.delete(request_id)


def slurm_remove_user_message(app: Any, request_id: str, *, removed: bool) -> str:
    if removed:
        return f"Removed job {request_id} from your registry."
    record = ensure_job_registry(app).load(request_id)
    if record is None:
        return f"Job {request_id} is not in your registry."
    if record.status.lower() in _ACTIVE_SLURM_STATUSES:
        return (
            f"Job {request_id} is still active ({record.status}). "
            "Cancel it before removing."
        )
    return f"Could not remove job {request_id}."


def _format_slurm_job_option(record: JobRecord) -> tuple[str, str]:
    req = record.request_obj
    slurm_id = record.slurm_job_id or "pending"
    err = record.error or {}
    err_hint = f" | {err['code']}" if err.get("code") else ""
    label = (
        f"{record.status} | {slurm_id} | "
        f"{req.method}/{req.basis} | {record.request_id[:8]}{err_hint}"
    )
    return label, record.request_id


def _slurm_job_error_cell(record: JobRecord) -> str:
    err = record.error
    if not err:
        return "—"
    code = str(err.get("code") or "error")
    message = str(err.get("user_message") or err.get("technical_message") or code)
    if len(message) > 80:
        message = message[:77] + "…"
    return f"{html.escape(code)}: {html.escape(message)}"


def ingest_new_slurm_attempts(app: Any) -> list[Path]:
    """Save finished, not-yet-ingested attempts to History.

    Picks up hand-run ``sbatch submit.slurm`` attempts (which the app never
    monitored) and tracked successes nobody reconnected to. The attempt the
    app is monitoring right now is left to the monitor, and a tracked
    attempt whose job is still active is skipped.
    """
    from quantui.backends.slurm_ingest import ingest_attempt, uningested_attempts

    registry = ensure_job_registry(app)
    monitored = getattr(app, "_slurm_active_request_id", None)
    saved: list[Path] = []
    for record in list_slurm_jobs(app):
        for attempt in uningested_attempts(record):
            tracked = attempt == record.staging_path
            if tracked and (
                record.request_id == monitored
                or record.status.lower() in _ACTIVE_SLURM_STATUSES
            ):
                continue
            try:
                saved.append(ingest_attempt(registry, record, attempt))
            except Exception:  # noqa: BLE001 — one bad attempt must not block others
                logger.exception("Failed to ingest SLURM attempt %s", attempt)
                continue
            record = registry.load(record.request_id) or record
    return saved


def _slurm_jobs_widgets_present(app: Any) -> bool:
    return all(
        getattr(app, name, None) is not None
        for name in (
            "_slurm_jobs_summary_html",
            "_slurm_jobs_table_html",
            "_slurm_jobs_select",
        )
    )


def _gather_slurm_jobs_view(app: Any) -> dict[str, Any]:
    """The slow half of a Cluster Jobs refresh; touches no widget.

    squeue/sacct status refresh, ingesting finished attempts into History
    (file I/O) and sacct accounting. Safe on a background thread.
    """
    with _REFRESH_LOCK:
        if is_slurm_available():
            _reconcile_slurm_registry(app)
            backend = slurm_backend_for_app(app)
            try:
                backend.refresh_registry_statuses()
            except Exception:  # noqa: BLE001 — UI refresh must not crash the app
                logger.exception("Failed to refresh SLURM registry statuses")

        new_saved = ingest_new_slurm_attempts(app)
        records = list_slurm_jobs(app)

        accounting: dict[str, Any] = {}
        if is_slurm_available():
            slurm_ids = [r.slurm_job_id for r in records if r.slurm_job_id]
            if slurm_ids:
                try:
                    accounting = slurm_backend_for_app(app).batch_job_accounting(
                        slurm_ids  # type: ignore[arg-type]
                    )
                except Exception:  # noqa: BLE001
                    logger.exception("Failed to load SLURM job accounting")
    return {"new_saved": new_saved, "records": records, "accounting": accounting}


def refresh_slurm_jobs_tab(app: Any) -> None:
    """Re-render the Cluster Jobs tab from the on-disk registry.

    Synchronous (squeue/sacct run in the caller's thread). Widget callbacks
    use :func:`refresh_slurm_jobs_tab_in_background` instead.
    """
    if not _slurm_jobs_widgets_present(app):
        return
    _render_slurm_jobs_tab(app, _gather_slurm_jobs_view(app))


def refresh_slurm_jobs_tab_in_background(app: Any) -> None:
    """Refresh the Cluster Jobs tab without blocking the kernel (HPC-21).

    The squeue/sacct half runs on a background thread and the tab is
    re-rendered on the kernel thread. The Refresh button is disabled while
    one runs; a request made meanwhile runs once that one ends.
    """
    if not _slurm_jobs_widgets_present(app):
        return
    if getattr(app, "_slurm_refresh_running", False):
        app._slurm_refresh_again = True
        return
    app._slurm_refresh_running = True
    app._slurm_refresh_again = False
    btn = getattr(app, "_slurm_jobs_refresh_btn", None)
    if btn is not None:
        btn.disabled = True

    def _done(view: Any, error: BaseException | None) -> None:
        app._slurm_refresh_running = False
        if btn is not None:
            btn.disabled = False
        if error is None and view is not None:
            _render_slurm_jobs_tab(app, view)
            _update_slurm_jobs_tab_title(app)
        else:
            status = getattr(app, "_slurm_jobs_status_html", None)
            if status is not None:
                status.value = (
                    f'<span style="color:{_theme.css.ACCENT_ERROR};font-size:12px">'
                    f"Could not refresh cluster jobs: {html.escape(str(error))}"
                    "</span>"
                )
        if getattr(app, "_slurm_refresh_again", False):
            refresh_slurm_jobs_tab_in_background(app)

    _in_background(
        app,
        lambda: _gather_slurm_jobs_view(app),
        _done,
        name="quantui-slurm-refresh",
    )


def _render_slurm_jobs_tab(app: Any, view: dict[str, Any]) -> None:
    """Widget half of a Cluster Jobs refresh (kernel thread)."""
    summary = getattr(app, "_slurm_jobs_summary_html", None)
    table = getattr(app, "_slurm_jobs_table_html", None)
    select = getattr(app, "_slurm_jobs_select", None)
    if summary is None or table is None or select is None:
        return

    new_saved = view["new_saved"]
    if new_saved:
        from quantui.app_runflow import refresh_results_browser

        try:
            refresh_results_browser(app)
        except Exception:  # noqa: BLE001
            logger.exception("Failed to refresh History after SLURM ingest")
        status = getattr(app, "_slurm_jobs_status_html", None)
        if status is not None:
            status.value = (
                f'<span style="color:{_theme.css.TEXT_STRONG};font-size:12px">'
                f"Saved {len(new_saved)} finished cluster run(s) to History.</span>"
            )

    records = view["records"]
    active = sum(
        1 for record in records if record.status.lower() in _ACTIVE_SLURM_STATUSES
    )
    limit = max_concurrent_slurm_jobs()
    accounting = view["accounting"]

    summary.value = (
        f'<div style="font-size:13px;color:{_theme.css.TEXT_STRONG};margin:4px 0 8px">'
        f"<b>{active}</b> active / <b>{limit}</b> max concurrent cluster job(s). "
        f"{len(records)} total in your registry.</div>"
    )

    if not records:
        table.value = (
            f'<div style="font-size:12px;color:{_theme.css.TEXT_SUBTLE};'
            f'padding:8px 0">No cluster jobs yet.</div>'
        )
        select.options = [("(no jobs)", "")]
        select.value = ""
        select.disabled = True
        return

    rows = []
    for record in records:
        req = record.request_obj
        slurm_id = record.slurm_job_id or "—"
        created = record.created_at.replace("T", " ").replace("+00:00", " UTC")
        acct = accounting.get(record.slurm_job_id or "")
        slurm_state = acct.state if acct else "—"
        elapsed = acct.elapsed if acct and acct.elapsed else "—"
        exit_code = acct.exit_code if acct and acct.exit_code else "—"
        rows.append(
            "<tr>"
            f"<td style='padding:4px 8px'>{html.escape(record.status)}</td>"
            f"<td style='padding:4px 8px'>{html.escape(str(slurm_id))}</td>"
            f"<td style='padding:4px 8px'>{html.escape(slurm_state)}</td>"
            f"<td style='padding:4px 8px'>{html.escape(elapsed)}</td>"
            f"<td style='padding:4px 8px'>{html.escape(exit_code)}</td>"
            f"<td style='padding:4px 8px'>{html.escape(f'{req.method}/{req.basis}')}</td>"
            f"<td style='padding:4px 8px'>{html.escape(record.calc_type)}</td>"
            f"<td style='padding:4px 8px'>{html.escape(created)}</td>"
            f"<td style='padding:4px 8px'>{_slurm_job_error_cell(record)}</td>"
            f"<td style='padding:4px 8px'><code>{html.escape(record.request_id)}</code></td>"
            "</tr>"
        )

    table.value = (
        f'<div style="overflow-x:auto;margin:4px 0 8px">'
        f'<table style="border-collapse:collapse;font-size:12px;width:100%">'
        f"<thead><tr style='background:{_theme.css.BG_PANEL}'>"
        "<th style='padding:4px 8px;text-align:left'>Status</th>"
        "<th style='padding:4px 8px;text-align:left'>SLURM ID</th>"
        "<th style='padding:4px 8px;text-align:left'>SLURM state</th>"
        "<th style='padding:4px 8px;text-align:left'>Elapsed</th>"
        "<th style='padding:4px 8px;text-align:left'>Exit</th>"
        "<th style='padding:4px 8px;text-align:left'>Method/Basis</th>"
        "<th style='padding:4px 8px;text-align:left'>Type</th>"
        "<th style='padding:4px 8px;text-align:left'>Submitted</th>"
        "<th style='padding:4px 8px;text-align:left'>Error</th>"
        "<th style='padding:4px 8px;text-align:left'>Request ID</th>"
        "</tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>"
    )

    options = [_format_slurm_job_option(record) for record in records]
    select.options = options
    select.value = options[0][1]
    select.disabled = False


def _update_slurm_jobs_tab_title(app: Any) -> None:
    root_tab = getattr(app, "root_tab", None)
    tab_index = getattr(app, "_slurm_jobs_tab_index", None)
    if root_tab is None or tab_index is None:
        return
    active = active_slurm_job_count(app)
    title = "Cluster Jobs" if active == 0 else f"Cluster Jobs ({active})"
    try:
        root_tab.set_title(tab_index, title)
    except Exception:
        pass


def on_slurm_jobs_refresh_clicked(app: Any, _btn: Any = None) -> None:
    refresh_slurm_jobs_tab_in_background(app)


def on_slurm_jobs_view_clicked(app: Any, _btn: Any = None) -> None:
    select = getattr(app, "_slurm_jobs_select", None)
    request_id = select.value if select is not None else None
    if not request_id:
        return
    attach_slurm_job(app, request_id)
    go_to = getattr(app, "_go_to_calculate_tab", None)
    if callable(go_to):
        go_to()


def on_slurm_jobs_cancel_clicked(app: Any, _btn: Any = None) -> None:
    select = getattr(app, "_slurm_jobs_select", None)
    request_id = select.value if select is not None else None
    if not request_id:
        return
    record = ensure_job_registry(app).load(request_id)
    if record is None:
        return
    if record.status.lower() not in _ACTIVE_SLURM_STATUSES:
        status = getattr(app, "_slurm_jobs_status_html", None)
        if status is not None:
            status.value = (
                f'<span style="color:{_theme.css.TEXT_SUBTLE};font-size:12px">'
                f"Job {request_id} is not active (status: {record.status}).</span>"
            )
        return
    status = getattr(app, "_slurm_jobs_status_html", None)
    if getattr(app, "_slurm_active_request_id", None) == request_id:
        # The job the Calculate tab follows: same path as its Cancel button.
        cancel_slurm_run(app)
        if status is not None:
            status.value = (
                f'<span style="color:{_theme.css.TEXT_SUBTLE};font-size:12px">'
                f"Cancelling job {html.escape(request_id)}; the outcome is "
                "shown on the Calculate tab.</span>"
            )
        return
    btn = getattr(app, "_slurm_jobs_cancel_btn", None)
    if btn is not None:
        btn.disabled = True
    if status is not None:
        status.value = (
            f'<span style="color:{_theme.css.TEXT_SUBTLE};font-size:12px">'
            f"Cancelling job {html.escape(request_id)}…</span>"
        )

    def _done(ok: bool) -> None:
        if btn is not None:
            btn.disabled = False
        if status is not None:
            message = slurm_cancel_user_message(app, request_id)
            color = _theme.css.TEXT_STRONG if ok else _theme.css.ACCENT_ERROR
            status.value = (
                f'<span style="color:{color};font-size:12px">'
                f"{html.escape(message)}</span>"
            )
        refresh_slurm_jobs_tab_in_background(app)

    cancel_slurm_job_in_background(app, request_id, _done)


def resubmit_slurm_job(app: Any, request_id: str) -> tuple[bool, str]:
    """Resubmit a finished job as a new attempt in its job dir.

    Returns ``(ok, user message)``. On success the Calculate tab starts
    monitoring the new attempt.
    """
    if getattr(app, "_calc_running", False):
        return False, (
            "A calculation is already running or being monitored. "
            "Wait for it to finish before resubmitting."
        )
    ensure_job_registry(app)
    backend = slurm_backend_for_app(app)
    try:
        new_job_id = backend.resubmit(request_id)
    except (ValueError, SecurityError) as exc:
        return False, str(exc)
    except RuntimeError as exc:
        return False, f"Resubmit failed: {exc}"
    record = app._job_registry.load(request_id)
    folder = (record.job_dir if record else None) or "?"
    return True, (
        f"Resubmitted as SLURM job {new_job_id}. Its attempt folder appears "
        f"in {folder} when the job starts; earlier attempts are kept."
    )


def on_slurm_jobs_resubmit_clicked(app: Any, _btn: Any = None) -> None:
    select = getattr(app, "_slurm_jobs_select", None)
    request_id = select.value if select is not None else None
    if not request_id:
        return
    ok, message = resubmit_slurm_job(app, request_id)
    refresh_slurm_jobs_tab(app)
    _update_slurm_jobs_tab_title(app)
    status = getattr(app, "_slurm_jobs_status_html", None)
    if status is not None:
        color = _theme.css.TEXT_STRONG if ok else _theme.css.ACCENT_ERROR
        status.value = (
            f'<span style="color:{color};font-size:12px">{html.escape(message)}</span>'
        )
    if ok:
        attach_slurm_job(app, request_id)
        go_to = getattr(app, "_go_to_calculate_tab", None)
        if callable(go_to):
            go_to()


def on_slurm_jobs_remove_clicked(app: Any, _btn: Any = None) -> None:
    select = getattr(app, "_slurm_jobs_select", None)
    request_id = select.value if select is not None else None
    if not request_id:
        return
    removed = remove_slurm_job_record(app, request_id)
    refresh_slurm_jobs_tab(app)
    _update_slurm_jobs_tab_title(app)
    status = getattr(app, "_slurm_jobs_status_html", None)
    if status is not None:
        message = slurm_remove_user_message(app, request_id, removed=removed)
        color = _theme.css.TEXT_STRONG if removed else _theme.css.ACCENT_ERROR
        status.value = (
            f'<span style="color:{color};font-size:12px">{html.escape(message)}</span>'
        )


def attach_slurm_job(app: Any, request_id: str) -> None:
    """Reconnect the UI to an existing SLURM job (browser reopen path)."""
    ensure_job_registry(app)
    record = app._job_registry.load(request_id)
    if record is None:
        app.run_status.value = "SLURM job record not found."
        return
    if record.status in ("success", "error", "cancelled"):
        _ingest_terminal_job(app, record)
        return

    app._calc_running = True
    app._slurm_active_request_id = request_id
    app._slurm_monitor_stop = threading.Event()
    app.cancel_btn.disabled = False
    app.log_clear_btn.disabled = True
    app.run_btn.disabled = True
    app.run_status.value = (
        f"Reconnected to SLURM job {record.slurm_job_id or request_id}."
    )
    _hide_slurm_banner(app)
    threading.Thread(
        target=_monitor_slurm_job,
        args=(app, request_id),
        daemon=True,
        name=f"quantui-slurm-monitor-{request_id}",
    ).start()


def _monitor_slurm_job(app: Any, request_id: str) -> None:
    # Whatever happens in the loop, the UI must be released at the end:
    # an exception escaping this thread used to leave _calc_running True
    # (Run disabled) for the rest of the session.
    try:
        _monitor_slurm_loop(app, request_id)
    except Exception:  # noqa: BLE001 — logged; the finally releases the UI
        logger.exception("SLURM monitor for %s stopped on an error", request_id)
    finally:
        app._queue_main_thread_callback(_finish_slurm_monitor, app, request_id)


def _monitor_slurm_loop(app: Any, request_id: str) -> None:
    backend = slurm_backend_for_app(app)
    stop = getattr(app, "_slurm_monitor_stop", threading.Event())
    last_log_size = 0
    failures = 0

    while not stop.is_set():
        try:
            done, last_log_size = _monitor_slurm_poll(
                app, backend, request_id, last_log_size
            )
            failures = 0
        except Exception:  # noqa: BLE001 — one bad poll must not end monitoring
            failures += 1
            logger.exception(
                "SLURM monitor poll %d for %s failed", failures, request_id
            )
            if failures >= _MONITOR_MAX_FAILURES:
                app._queue_main_thread_callback(
                    _set_run_status,
                    app,
                    "Stopped following the SLURM job after repeated errors; "
                    "check it on the Cluster Jobs tab.",
                )
                return
            done = False
        if done:
            return
        time.sleep(_POLL_INTERVAL_S)


def _read_new_log_text(path: Path, offset: int) -> tuple[str, int]:
    """Text appended to *path* since byte *offset*, and the new offset.

    Reads only the new bytes: the monitor used to re-read the whole
    live.log every poll. A file shorter than *offset* (a new attempt's
    log) is read from the start. An incomplete UTF-8 character at the end
    is left for the next poll rather than decoded as garbage.
    """
    size = path.stat().st_size
    if size < offset:
        offset = 0
    if size == offset:
        return "", offset
    with open(path, "rb") as fh:
        fh.seek(offset)
        data = fh.read(size - offset)
    cut = len(data)
    for back in range(1, min(4, len(data)) + 1):
        byte = data[-back]
        if byte & 0xC0 == 0x80:  # continuation byte: keep looking for the lead
            continue
        if byte >= 0xC0:  # lead byte of a multi-byte character
            needed = 2 if byte < 0xE0 else 3 if byte < 0xF0 else 4
            if needed > back:
                cut = len(data) - back
        break
    data = data[:cut]
    return data.decode("utf-8", errors="replace"), offset + len(data)


def _monitor_slurm_poll(
    app: Any, backend: Any, request_id: str, last_log_size: int
) -> tuple[bool, int]:
    """One monitor pass. Returns (finished, new live.log offset)."""
    # While a cancel of this job is in flight the status reads "Cancelling…".
    cancelling = getattr(app, "_slurm_cancel_in_flight", None) == request_id
    backend.refresh_registry_statuses()
    record = app._job_registry.load(request_id)
    if record is None:
        return True, last_log_size

    log_path = record.live_log_path
    if log_path.exists():
        try:
            chunk, last_log_size = _read_new_log_text(log_path, last_log_size)
        except OSError:
            chunk = ""
        if chunk:
            app._queue_main_thread_callback(_append_run_stdout, app, chunk)

    progress_path = record.progress_path
    if progress_path.exists():
        try:
            prog = json.loads(progress_path.read_text(encoding="utf-8"))
            msg = prog.get("message", "")
            pct = prog.get("percent")
            if msg and not cancelling:
                status = f"SLURM: {msg}"
                if pct is not None:
                    status += f" ({pct:.0f}%)"
                app._queue_main_thread_callback(_set_run_status, app, status)
        except (OSError, ValueError, TypeError, AttributeError):
            pass

    if record.status in ("success", "error", "cancelled"):
        app._queue_main_thread_callback(_ingest_terminal_job, app, record)
        return True, last_log_size

    slurm_id = record.slurm_job_id or "?"
    status_line = f"SLURM job {slurm_id}: {record.status}"
    if not cancelling:
        app._queue_main_thread_callback(_set_run_status, app, status_line)
    return False, last_log_size


def _ingest_terminal_job(app: Any, record: Any) -> None:
    if record.status == "success":
        _ingest_success(app, record)
    elif record.status == "cancelled":
        app.run_status.value = "SLURM job cancelled."
        _append_run_stdout(app, "\n⏹ SLURM job cancelled.\n")
    else:
        err = (record.error or {}).get("user_message") or "SLURM job failed."
        app.run_status.value = "SLURM job failed."
        _append_run_html(app, format_error_html(err))


def _ingest_success(app: Any, record: Any) -> None:
    # Reload: the record passed in may predate an ingest done elsewhere
    # (a Cluster Jobs refresh, or an earlier reconnect).
    record = app._job_registry.load(record.request_id) or record
    staging = record.staging_path
    result_path = staging / "result.json"
    if not result_path.exists():
        app.run_status.value = "SLURM job finished but result.json is missing."
        return

    payload = json.loads(result_path.read_text(encoding="utf-8"))

    try:
        from quantui.app_runflow import refresh_results_browser
        from quantui.backends.slurm_ingest import (
            already_ingested,
            completion_summary_html,
            ingest_attempt,
        )

        if already_ingested(record, staging) and record.result_dir:
            # Never save the same run to History twice (e.g. View progress
            # on a finished job, or a refresh that already picked it up).
            saved_dir = Path(record.result_dir)
        else:
            saved_dir = ingest_attempt(app._job_registry, record)
        app._last_result_dir = saved_dir
        refresh_results_browser(app)
        calc_type = payload.get("calc_type", record.calc_type)
        app.run_status.value = (
            f"SLURM {calc_type.replace('_', ' ')} complete — saved to {saved_dir.name}."
        )
        _append_run_stdout(app, f"\nResult saved to {saved_dir}\n")
        app.result_output.append_display_data(
            HTML(completion_summary_html(saved_dir, payload))
        )
    except Exception as exc:  # noqa: BLE001 — surface save failures
        logger.exception("Failed to ingest SLURM result")
        app.run_status.value = f"SLURM finished but save failed: {exc}"


def _finish_slurm_monitor(app: Any, request_id: str | None = None) -> None:
    """Stop following a SLURM job and release the Run/Cancel UI.

    With *request_id*, only if that job is still the one followed: a late
    call from an older monitor (or after a cancel already finished it) must
    not release the UI of a job submitted since. Each monitor has its own
    stop event, set here, so its thread ends at its next check.
    """
    active = getattr(app, "_slurm_active_request_id", None)
    if request_id is not None and active != request_id:
        return
    stop = getattr(app, "_slurm_monitor_stop", None)
    if stop is not None:
        stop.set()
    app._calc_running = False
    app._slurm_active_request_id = None
    app.run_btn.disabled = False
    app.cancel_btn.disabled = True
    app.cancel_btn.description = "Cancel"
    app.log_clear_btn.disabled = False
    _hide_slurm_banner(app)
    refresh_slurm_jobs_tab_in_background(app)
    _update_slurm_jobs_tab_title(app)


def _show_slurm_banner(app: Any, message: str, *, request_id: str) -> None:
    banner = getattr(app, "_slurm_job_banner", None)
    if banner is None:
        return
    banner.value = (
        f'<div style="background:#eff6ff;border:1px solid #93c5fd;border-radius:8px;'
        f'padding:10px 12px;margin:6px 0;font-size:13px;color:{_theme.css.TEXT_STRONG}">'
        f'<i class="fa fa-info-circle" aria-hidden="true"></i> {message}</div>'
    )
    banner.layout.display = ""
    btn = getattr(app, "_slurm_reconnect_btn", None)
    if btn is not None:
        btn.layout.display = ""
        btn._slurm_request_id = request_id  # type: ignore[attr-defined]


def _hide_slurm_banner(app: Any) -> None:
    banner = getattr(app, "_slurm_job_banner", None)
    if banner is not None:
        banner.layout.display = "none"
    btn = getattr(app, "_slurm_reconnect_btn", None)
    if btn is not None:
        btn.layout.display = "none"


def _set_run_status(app: Any, message: str) -> None:
    try:
        app.run_status.value = message
    except Exception:
        pass


def _append_run_stdout(app: Any, text: str) -> None:
    try:
        app.run_output.append_stdout(text)
    except Exception:
        pass


def _append_run_html(app: Any, html: str) -> None:
    try:
        app.run_output.append_display_data(HTML(html))
    except Exception:
        pass


def on_slurm_reconnect_clicked(app: Any, _btn: Any = None) -> None:
    btn = getattr(app, "_slurm_reconnect_btn", None)
    request_id = getattr(btn, "_slurm_request_id", None) if btn else None
    if request_id:
        attach_slurm_job(app, request_id)


def on_slurm_job_root_changed(app: Any, value: str) -> None:
    """Validate and persist the SLURM job folder root.

    Blank restores the default. A new root applies to new submissions;
    existing jobs keep their absolute folder paths in the registry.
    """
    note = getattr(app, "slurm_job_root_note", None)

    def _say(message: str, *, error: bool = False) -> None:
        if note is None:
            return
        color = _theme.css.ACCENT_ERROR if error else _theme.css.TEXT_SUBTLE
        note.value = (
            f'<div style="font-size:12px;color:{color};margin:2px 0 0 0">'
            f"{html.escape(message)}</div>"
        )

    if _cluster_cfg.staging_root_env_configured():
        return
    raw = (value or "").strip()
    if raw:
        root = Path(raw).expanduser()
        if not root.is_absolute():
            _say("Use a full path (for example /work/<you>/quantui-jobs).", error=True)
            return
        try:
            root.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            _say(f"Cannot use that folder: {exc}", error=True)
            return
    if raw == app._user_settings.compute.slurm_job_root:
        return
    app._user_settings.compute.slurm_job_root = raw
    app._user_settings.save()
    # Rebuild the registry on next use so new jobs land under the new root.
    app._job_registry = None
    where = raw or str(_cluster_cfg.DEFAULT_STAGING_ROOT)
    _say(f"New cluster jobs will be created in {where}.")


def use_slurm_execution(app: Any) -> bool:
    pref = getattr(app._user_settings.compute, "execution_backend", "local")
    return pref == "slurm" and is_slurm_available()
