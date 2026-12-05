"""SLURM cancel and Cluster Jobs refresh run off the kernel thread (audit HPC-21).

``SlurmBackend.cancel`` waits up to 30 s for SLURM to confirm, and a
Cluster Jobs refresh runs squeue/sacct; both used to run inside the widget
callback, freezing every widget for that long. They now run on a
background thread and hand their result back through
``app._queue_main_thread_callback``. The fake app below queues those
callbacks instead of running them, the way the kernel's IO loop does, and
the test pumps the queue on the test (kernel) thread.
"""

from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest

from quantui import app_slurm
from quantui.backends.base import CalculationRequest
from quantui.backends.registry import JobRegistry


class _Btn(SimpleNamespace):
    def __init__(self, **kw):
        super().__init__(**{"disabled": False, "description": "", **kw})


class _Output:
    def __init__(self):
        self.text = []

    def append_stdout(self, text):
        self.text.append(text)

    def append_display_data(self, obj):
        self.text.append(getattr(obj, "data", str(obj)))


class _FakeApp(SimpleNamespace):
    """Records main-thread callbacks; :meth:`pump` runs them in order."""

    def __init__(self, registry, **kw):
        super().__init__(
            _job_registry=registry,
            _queued=[],
            _queue_lock=threading.Lock(),
            run_status=SimpleNamespace(value=""),
            run_btn=_Btn(),
            cancel_btn=_Btn(description="Cancel"),
            log_clear_btn=_Btn(),
            run_output=_Output(),
            _calc_running=False,
            **kw,
        )

    def _queue_main_thread_callback(self, fn, *args, **kwargs):
        with self._queue_lock:
            self._queued.append((fn, args, kwargs))

    def pump(self, timeout=5.0):
        """Wait for at least one callback, then run everything queued."""
        deadline = threading.Event()
        for _ in range(int(timeout / 0.01)):
            with self._queue_lock:
                if self._queued:
                    break
            deadline.wait(0.01)
        ran = 0
        while True:
            with self._queue_lock:
                if not self._queued:
                    return ran
                fn, args, kwargs = self._queued.pop(0)
            fn(*args, **kwargs)
            ran += 1


class _BlockingBackend:
    """``cancel`` blocks until released, like the 30 s confirmation wait."""

    def __init__(self, registry, *, ok=True):
        self.registry = registry
        self.ok = ok
        self.release = threading.Event()
        self.started = threading.Event()
        self.calls = []

    def cancel(self, request_id):
        self.calls.append((request_id, threading.current_thread().name))
        self.started.set()
        assert self.release.wait(5)
        if self.ok:
            self.registry.update_status(request_id, "cancelled")
        else:
            self.registry.update_status(
                request_id,
                "running",
                error={"user_message": "Could not cancel SLURM job 42."},
            )
        return self.ok

    def refresh_registry_statuses(self):
        pass


@pytest.fixture
def registry(tmp_path):
    reg = JobRegistry(jobs_root=tmp_path / "jobs", staging_root=tmp_path / "stage")
    reg.create(
        CalculationRequest(
            request_id="job1",
            calc_type="single_point",
            method="RHF",
            basis="STO-3G",
            charge=0,
            multiplicity=1,
            molecule={"atoms": ["H", "H"], "coords": [[0, 0, 0], [0, 0, 0.74]]},
        ),
        "cluster_slurm",
        status="running",
    )
    return reg


@pytest.fixture
def no_slurm(monkeypatch):
    monkeypatch.setattr(app_slurm, "is_slurm_available", lambda: False)


def _monitored_app(registry, backend, monkeypatch):
    monkeypatch.setattr(app_slurm, "slurm_backend_for_app", lambda _a: backend)
    app = _FakeApp(registry)
    app._calc_running = True
    app._slurm_active_request_id = "job1"
    app._slurm_monitor_stop = threading.Event()
    app.run_btn.disabled = True
    return app


class TestRunPanelCancel:
    def test_returns_at_once_and_finishes_on_the_kernel_thread(
        self, registry, monkeypatch, no_slurm
    ):
        backend = _BlockingBackend(registry)
        app = _monitored_app(registry, backend, monkeypatch)
        stop = app._slurm_monitor_stop

        assert app_slurm.cancel_slurm_run(app) is True
        # Returned while scancel is still waiting for SLURM.
        assert backend.started.wait(5)
        assert not backend.release.is_set()
        assert app.cancel_btn.disabled and app.cancel_btn.description == "Cancelling…"
        assert "Cancelling SLURM job job1" in app.run_status.value
        assert not stop.is_set()  # the monitor keeps following meanwhile
        assert backend.calls[0][1] != threading.current_thread().name

        # A second click while it is in flight starts nothing new.
        assert app_slurm.cancel_slurm_run(app) is True
        backend.release.set()
        app.pump()
        assert len(backend.calls) == 1
        assert app.run_status.value == "SLURM job job1 cancelled."
        assert stop.is_set()
        assert app._slurm_active_request_id is None
        assert app.run_btn.disabled is False
        assert app.cancel_btn.disabled is True
        assert app.cancel_btn.description == "Cancel"
        assert app._slurm_cancel_in_flight is None

    def test_unconfirmed_cancel_keeps_following_the_job(
        self, registry, monkeypatch, no_slurm
    ):
        backend = _BlockingBackend(registry, ok=False)
        app = _monitored_app(registry, backend, monkeypatch)
        app_slurm.cancel_slurm_run(app)
        backend.release.set()
        app.pump()
        assert app.run_status.value == "Could not cancel SLURM job 42."
        assert any("Could not cancel" in str(t) for t in app.run_output.text)
        assert app._slurm_active_request_id == "job1"
        assert not app._slurm_monitor_stop.is_set()
        assert app.cancel_btn.disabled is False
        assert app.cancel_btn.description == "Cancel"
        assert app.run_btn.disabled is True

    def test_a_raising_cancel_is_reported_not_raised(
        self, registry, monkeypatch, no_slurm
    ):
        backend = SimpleNamespace(
            cancel=lambda _rid: (_ for _ in ()).throw(OSError("scancel gone"))
        )
        app = _monitored_app(registry, backend, monkeypatch)
        app_slurm.cancel_slurm_run(app)
        app.pump()
        assert app.cancel_btn.disabled is False
        assert app._slurm_active_request_id == "job1"

    def test_monitor_holds_its_status_lines_while_cancelling(
        self, registry, monkeypatch
    ):
        app = _FakeApp(registry)
        backend = SimpleNamespace(refresh_registry_statuses=lambda: None)
        app._slurm_cancel_in_flight = "job1"
        done, _ = app_slurm._monitor_slurm_poll(app, backend, "job1", 0)
        assert done is False
        assert not [fn for fn, _a, _k in app._queued if fn is app_slurm._set_run_status]
        app._slurm_cancel_in_flight = None
        app_slurm._monitor_slurm_poll(app, backend, "job1", 0)
        assert [fn for fn, _a, _k in app._queued if fn is app_slurm._set_run_status]


class TestFinishIsPerJob:
    def test_a_late_finish_for_an_older_job_is_ignored(self, registry, no_slurm):
        app = _FakeApp(registry)
        app._calc_running = True
        app._slurm_active_request_id = "job2"
        app._slurm_monitor_stop = threading.Event()
        app.run_btn.disabled = True
        app_slurm._finish_slurm_monitor(app, "job1")
        assert app._slurm_active_request_id == "job2"
        assert app.run_btn.disabled is True
        assert not app._slurm_monitor_stop.is_set()
        app_slurm._finish_slurm_monitor(app, "job2")
        assert app._slurm_active_request_id is None
        assert app._slurm_monitor_stop.is_set()


class TestClusterJobsTab:
    def _tab_app(self, registry, backend, monkeypatch):
        monkeypatch.setattr(app_slurm, "slurm_backend_for_app", lambda _a: backend)
        return _FakeApp(
            registry,
            _slurm_jobs_summary_html=SimpleNamespace(value=""),
            _slurm_jobs_table_html=SimpleNamespace(value=""),
            _slurm_jobs_select=SimpleNamespace(
                options=[], value="job1", disabled=False
            ),
            _slurm_jobs_status_html=SimpleNamespace(value=""),
            _slurm_jobs_cancel_btn=_Btn(),
            _slurm_jobs_refresh_btn=_Btn(),
            _slurm_active_request_id=None,
        )

    def test_cancel_button_does_not_block(self, registry, monkeypatch, no_slurm):
        backend = _BlockingBackend(registry)
        app = self._tab_app(registry, backend, monkeypatch)
        app_slurm.on_slurm_jobs_cancel_clicked(app)
        assert backend.started.wait(5)
        assert app._slurm_jobs_cancel_btn.disabled is True
        assert "Cancelling job job1" in app._slurm_jobs_status_html.value
        backend.release.set()
        app.pump()  # cancel outcome; queues a background refresh
        app.pump()  # the refresh's render
        assert app._slurm_jobs_cancel_btn.disabled is False
        assert "cancelled" in app._slurm_jobs_status_html.value
        assert "cancelled" in app._slurm_jobs_table_html.value

    def test_refresh_runs_in_the_background_once_at_a_time(
        self, registry, monkeypatch, no_slurm
    ):
        app = self._tab_app(registry, SimpleNamespace(), monkeypatch)
        gate = threading.Event()
        entered = threading.Event()
        threads = []
        real_gather = app_slurm._gather_slurm_jobs_view

        def _slow_gather(a):
            threads.append(threading.current_thread().name)
            entered.set()
            assert gate.wait(5)
            return real_gather(a)

        monkeypatch.setattr(app_slurm, "_gather_slurm_jobs_view", _slow_gather)
        app_slurm.on_slurm_jobs_refresh_clicked(app)
        assert entered.wait(5)
        assert app._slurm_jobs_refresh_btn.disabled is True
        assert app._slurm_jobs_table_html.value == ""  # not rendered yet
        app_slurm.on_slurm_jobs_refresh_clicked(app)  # queued as a re-run
        assert len(threads) == 1
        gate.set()
        app.pump()
        assert "job1" in app._slurm_jobs_table_html.value
        app.pump()  # the queued second refresh
        assert len(threads) == 2
        assert threading.current_thread().name not in threads
        assert app._slurm_jobs_refresh_btn.disabled is False

    def test_refresh_failure_is_shown(self, registry, monkeypatch, no_slurm):
        app = self._tab_app(registry, SimpleNamespace(), monkeypatch)

        def _boom(_a):
            raise OSError("registry unreadable")

        monkeypatch.setattr(app_slurm, "_gather_slurm_jobs_view", _boom)
        app_slurm.refresh_slurm_jobs_tab_in_background(app)
        app.pump()
        assert "registry unreadable" in app._slurm_jobs_status_html.value
        assert app._slurm_jobs_refresh_btn.disabled is False
