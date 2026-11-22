"""SLURM cancel runs off the kernel's main thread (audit HPC-21).

``SlurmBackend.cancel`` runs ``scancel`` and then waits up to 30 s for SLURM
to confirm. Called from a button callback it froze every widget for that
long; it now runs on a daemon thread and reports back through
``app._queue_main_thread_callback``.
"""

from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest

from quantui import app_slurm


class _Recorder:
    def __init__(self):
        self.value = ""


def _app(**extra):
    queued = []
    app = SimpleNamespace(
        _slurm_active_request_id="req1",
        _slurm_monitor_stop=threading.Event(),
        run_status=_Recorder(),
        cancel_btn=SimpleNamespace(disabled=False, description="Cancel"),
        _queue_main_thread_callback=lambda cb, *a, **k: queued.append((cb, a, k)),
        **extra,
    )
    return app, queued


@pytest.fixture
def slow_cancel(monkeypatch):
    """cancel_slurm_job that blocks until released; records the thread."""
    release = threading.Event()
    seen = {}

    def _cancel(app, request_id):
        seen["thread"] = threading.current_thread()
        assert release.wait(5)
        return seen.get("ok", True)

    monkeypatch.setattr(app_slurm, "cancel_slurm_job", _cancel)
    monkeypatch.setattr(
        app_slurm,
        "slurm_cancel_user_message",
        lambda app, rid: f"msg {rid} {'ok' if seen.get('ok', True) else 'fail'}",
    )
    return release, seen


def _drain(queued):
    while queued:
        cb, a, k = queued.pop(0)
        cb(*a, **k)


class TestStartSlurmCancel:
    def test_returns_before_scancel_finishes_and_off_main_thread(self, slow_cancel):
        release, seen = slow_cancel
        app, queued = _app()
        done = []
        thread = app_slurm.start_slurm_cancel(
            app, "req1", lambda ok, msg: done.append((ok, msg))
        )
        assert thread is not None and thread.is_alive()
        assert done == []  # nothing reported while SLURM has not answered
        assert app._slurm_monitor_stop.is_set()  # monitor stopped at once
        release.set()
        thread.join(5)
        assert seen["thread"] is not threading.main_thread()
        # The result goes back through the kernel-thread queue, not inline.
        assert done == []
        _drain(queued)
        assert done == [(True, "msg req1 ok")]

    def test_second_cancel_of_the_same_job_is_ignored(self, slow_cancel):
        release, _ = slow_cancel
        app, queued = _app()
        first = app_slurm.start_slurm_cancel(app, "req1", lambda *a: None)
        assert app_slurm.start_slurm_cancel(app, "req1", lambda *a: None) is None
        release.set()
        first.join(5)
        _drain(queued)
        again = app_slurm.start_slurm_cancel(app, "req1", lambda *a: None)
        assert again is not None
        again.join(5)

    def test_exception_is_reported_not_raised(self, monkeypatch):
        def _boom(app, rid):
            raise OSError("registry unreadable")

        monkeypatch.setattr(app_slurm, "cancel_slurm_job", _boom)
        app, queued = _app()
        done = []
        app_slurm.start_slurm_cancel(
            app, "req1", lambda ok, msg: done.append((ok, msg))
        ).join(5)
        _drain(queued)
        assert done and done[0][0] is False
        assert "registry unreadable" in done[0][1]
        # A failed cancel can be retried.
        assert "req1" not in app._slurm_cancels_in_flight


class TestCancelSlurmRun:
    def test_button_state_then_release_on_confirm(self, slow_cancel, monkeypatch):
        release, _ = slow_cancel
        finished = []
        monkeypatch.setattr(
            app_slurm, "_finish_slurm_monitor", lambda app: finished.append(app)
        )
        app, queued = _app()
        assert app_slurm.cancel_slurm_run(app) is True
        assert app.cancel_btn.disabled is True
        assert app.cancel_btn.description == "Cancelling…"
        assert "Cancelling SLURM job req1" in app.run_status.value
        release.set()
        for t in threading.enumerate():
            if t.name == "quantui-slurm-cancel-req1":
                t.join(5)
        _drain(queued)
        assert finished == [app]
        assert app.run_status.value == "msg req1 ok"
        assert app.cancel_btn.description == "Cancel"

    def test_unconfirmed_cancel_shows_the_error(self, slow_cancel, monkeypatch):
        release, seen = slow_cancel
        seen["ok"] = False
        shown = []
        monkeypatch.setattr(
            app_slurm, "_append_run_html", lambda app, h: shown.append(h)
        )
        monkeypatch.setattr(app_slurm, "_finish_slurm_monitor", lambda app: None)
        app, queued = _app()
        app_slurm.cancel_slurm_run(app)
        release.set()
        for t in threading.enumerate():
            if t.name == "quantui-slurm-cancel-req1":
                t.join(5)
        _drain(queued)
        assert app.run_status.value == "msg req1 fail"
        assert shown and "msg req1 fail" in shown[0]

    def test_nothing_active(self):
        app, _ = _app()
        app._slurm_active_request_id = None
        assert app_slurm.cancel_slurm_run(app) is False


class TestJobsTabCancel:
    def test_jobs_tab_cancel_does_not_block(self, slow_cancel, monkeypatch):
        release, _ = slow_cancel
        record = SimpleNamespace(status="RUNNING")
        monkeypatch.setattr(
            app_slurm,
            "ensure_job_registry",
            lambda app: SimpleNamespace(load=lambda rid: record),
        )
        monkeypatch.setattr(app_slurm, "_ACTIVE_SLURM_STATUSES", {"running"})
        app, queued = _app(
            _slurm_jobs_select=SimpleNamespace(value="req2"),
            _slurm_jobs_status_html=_Recorder(),
            _slurm_jobs_cancel_btn=SimpleNamespace(disabled=False),
        )
        app_slurm.on_slurm_jobs_cancel_clicked(app)
        assert app._slurm_jobs_cancel_btn.disabled is True
        assert "Cancelling job req2" in app._slurm_jobs_status_html.value
        release.set()
        for t in threading.enumerate():
            if t.name == "quantui-slurm-cancel-req2":
                t.join(5)
        _drain(queued)
        assert app._slurm_jobs_cancel_btn.disabled is False
        assert "msg req2 ok" in app._slurm_jobs_status_html.value


def test_app_on_cancel_does_not_wait_for_slurm(monkeypatch):
    """The real app's Cancel button returns at once for a SLURM job."""
    from quantui.app import QuantUIApp

    calls = []
    monkeypatch.setattr(
        app_slurm, "cancel_slurm_run", lambda app: calls.append(app) or True
    )
    app = QuantUIApp()
    app._slurm_active_request_id = "req9"
    app._on_cancel()
    assert calls == [app]
