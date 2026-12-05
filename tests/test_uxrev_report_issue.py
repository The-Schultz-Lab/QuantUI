"""M-UXREV UXR.8: Report Issue reaches the instructor (DEC-035 item 8).

With ``QUANTUI_ISSUE_DIR`` set (a course deployment such as NCShare), each
report is also written to that folder and the dialog says "your instructor"
sees it; locally it says the report stays on this computer.
"""

from __future__ import annotations

import json

import pytest

from quantui import issue_tracker


@pytest.fixture
def logs(tmp_path, monkeypatch):
    monkeypatch.setenv("QUANTUI_LOG_DIR", str(tmp_path / "logs"))
    monkeypatch.delenv("QUANTUI_ISSUE_DIR", raising=False)
    for key in (
        "APPTAINER_CONTAINER",
        "APPTAINER_NAME",
        "SINGULARITY_CONTAINER",
        "SINGULARITY_NAME",
        "JUPYTER_SERVER_URL",
        "JUPYTERHUB_SERVICE_URL",
        "JUPYTERHUB_USER",
        "JPY_SESSION_NAME",
    ):
        monkeypatch.delenv(key, raising=False)
    return tmp_path


class TestAudience:
    def test_local_by_default(self, logs, monkeypatch):
        monkeypatch.setattr(
            "quantui.app_launcher.is_hpc_jupyterlab_session", lambda: False
        )
        assert issue_tracker.issue_audience() == issue_tracker.AUDIENCE_LOCAL

    def test_instructor_when_a_folder_is_set(self, logs, monkeypatch):
        monkeypatch.setenv("QUANTUI_ISSUE_DIR", str(logs / "inbox"))
        assert issue_tracker.issue_audience() == issue_tracker.AUDIENCE_INSTRUCTOR

    def test_cluster_session_without_a_folder(self, logs, monkeypatch):
        monkeypatch.setattr(
            "quantui.app_launcher.is_hpc_jupyterlab_session", lambda: True
        )
        assert issue_tracker.issue_audience() == issue_tracker.AUDIENCE_CLUSTER_LOCAL


class TestReportIssue:
    def test_local_only_without_a_folder(self, logs):
        receipt = issue_tracker.report_issue("broken", context={"a": 1})
        assert receipt.sent_to is None and receipt.send_error is None
        assert issue_tracker.get_issues()[0]["description"] == "broken"

    def test_writes_one_json_file_to_the_instructor_folder(self, logs, monkeypatch):
        inbox = logs / "inbox"
        monkeypatch.setenv("QUANTUI_ISSUE_DIR", str(inbox))
        receipt = issue_tracker.report_issue(
            "the IR plot is empty", context={"formula": "H2O"}, session_id="s1"
        )
        assert receipt.sent_to is not None and receipt.sent_to.parent == inbox
        data = json.loads(receipt.sent_to.read_text(encoding="utf-8"))
        assert data["description"] == "the IR plot is empty"
        assert data["issue_id"] == receipt.issue_id
        assert data["context"] == {"formula": "H2O"}
        assert data["session_id"] == "s1"
        assert data["user"]
        # The local copy is kept too.
        assert issue_tracker.get_issues()[0]["id"] == receipt.issue_id

    def test_unwritable_folder_is_reported_not_raised(self, logs, monkeypatch):
        blocker = logs / "file"
        blocker.write_text("x")
        monkeypatch.setenv("QUANTUI_ISSUE_DIR", str(blocker / "inbox"))
        receipt = issue_tracker.report_issue("x")
        assert receipt.sent_to is None
        assert receipt.send_error
        assert issue_tracker.get_issues()[0]["id"] == receipt.issue_id


class TestDialog:
    def _app(self):
        from quantui.app import QuantUIApp

        return QuantUIApp()

    def test_local_wording(self, logs, monkeypatch):
        monkeypatch.setattr(
            "quantui.app_launcher.is_hpc_jupyterlab_session", lambda: False
        )
        app = self._app()
        app._on_issue_btn()
        assert "on this computer" in app._issue_intro_html.value
        assert "instructor" not in app._issue_intro_html.value

    def test_instructor_wording_and_confirmation(self, logs, monkeypatch):
        monkeypatch.setenv("QUANTUI_ISSUE_DIR", str(logs / "inbox"))
        app = self._app()
        app._on_issue_btn()
        assert "your instructor" in app._issue_intro_html.value
        app._issue_textarea.value = "Run button does nothing"
        app._on_issue_submit()
        assert "sent to your instructor" in app._issue_status_html.value
        # The confirmation stays visible; Cancel became Close.
        assert app._issue_overlay.layout.display == ""
        assert app._issue_cancel_btn.description == "Close"
        assert len(list((logs / "inbox").glob("*.json"))) == 1

    def test_cluster_without_folder_says_nobody_is_sent_it(self, logs, monkeypatch):
        monkeypatch.setattr(
            "quantui.app_launcher.is_hpc_jupyterlab_session", lambda: True
        )
        app = self._app()
        app._on_issue_btn()
        assert "not sent to anyone" in app._issue_intro_html.value

    def test_local_confirmation(self, logs, monkeypatch):
        monkeypatch.setattr(
            "quantui.app_launcher.is_hpc_jupyterlab_session", lambda: False
        )
        app = self._app()
        app._on_issue_btn()
        app._issue_textarea.value = "x"
        app._on_issue_submit()
        assert "saved on this computer" in app._issue_status_html.value
