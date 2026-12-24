"""M-NCPULL: History → "Move results between computers" widgets and CLI."""

from __future__ import annotations

import json

import pytest

from quantui import app_transfer, cli
from quantui import ncshare_pull as nc
from quantui.app import QuantUIApp
from quantui.results_merge import MergeReport
from quantui.user_settings import NCShareSettings, UserSettings

NAME_A = "2026-12-01_10-00-00-000001_H2O_RHF_STO-3G"


def make_result(root, name=NAME_A):
    d = root / name
    d.mkdir(parents=True)
    (d / "result.json").write_text(json.dumps({"_schema_version": 2}))
    return d


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("QUANTUI_RESULTS_DIR", str(tmp_path / "results"))
    monkeypatch.setenv("QUANTUI_EXPORT_MARKER", str(tmp_path / "marker.json"))
    monkeypatch.setenv("QUANTUI_SETTINGS_PATH", str(tmp_path / "settings.json"))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))  # Path.home() on Windows
    monkeypatch.setenv("QUANTUI_HOME", str(tmp_path / ".quantui-home"))

    def inline(app, work, on_done, name):
        try:
            on_done(work(), None)
        except Exception as exc:  # noqa: BLE001
            on_done(None, exc)

    monkeypatch.setattr(app_transfer, "_in_background", inline)
    (tmp_path / "results").mkdir()
    return tmp_path


class TestWidgets:
    def test_present_in_app_not_in_viewer(self, env):
        app = QuantUIApp()
        assert app._xfer_accordion in app.history_panel.children
        assert hasattr(app, "_xfer_pull_btn")
        viewer = QuantUIApp(viewer=True)
        assert not hasattr(viewer, "_xfer_accordion")

    def test_export_then_import(self, env, tmp_path):
        make_result(env / "results")
        app = QuantUIApp()
        app._xfer_export_btn.click()
        html = app._xfer_export_html.value
        assert "Exported 1 result" in html and "download" in html
        zips = list((env / "home" / "quantui-exports").glob("*.zip"))
        assert len(zips) == 1
        # Again with "only new": nothing to do.
        app._xfer_export_btn.click()
        assert "No new results" in app._xfer_export_html.value

        # Import into a fresh History folder.
        other = env / "results2"
        other.mkdir()
        app2 = QuantUIApp()
        app2._get_results_dir = lambda: other
        refreshed = []
        app2._refresh_results_browser = lambda: refreshed.append(1)
        app_transfer.on_import_upload(
            app2, [{"name": zips[0].name, "content": zips[0].read_bytes()}]
        )
        assert "1 added" in app2._xfer_import_html.value
        assert (other / NAME_A / "result.json").is_file()
        assert refreshed

    def test_import_bad_zip(self, env):
        app = QuantUIApp()
        app_transfer.on_import_upload(app, [{"name": "x.zip", "content": b"nope"}])
        assert "not a zip file" in app._xfer_import_html.value

    def test_pull_validates_uid(self, env):
        app = QuantUIApp()
        app._xfer_uid_txt.value = ""
        app._xfer_pull_btn.click()
        assert "user ID" in app._xfer_pull_html.value

    def test_pull_success_saves_settings(self, env, monkeypatch):
        calls = {}

        def fake_pull(target, local_dir, *, skip_regenerable, progress):
            calls["target"] = target
            calls["skip"] = skip_regenerable
            rep = MergeReport(added=[NAME_A])
            return nc.PullResult(remote_count=3, fetched=[NAME_A], report=rep)

        monkeypatch.setattr(nc, "pull_from_ncshare", fake_pull)
        app = QuantUIApp()
        refreshed = []
        app._refresh_results_browser = lambda: refreshed.append(1)
        app._xfer_uid_txt.value = "ab123"
        app._xfer_pull_skip_cb.value = False
        app._xfer_pull_btn.click()
        assert calls["target"].uid == "ab123" and calls["skip"] is False
        assert "Fetched 1 of 3" in app._xfer_pull_html.value
        assert refreshed
        assert UserSettings.load().ncshare.uid == "ab123"

    def test_pull_error_shows_hint(self, env, monkeypatch):
        def fake_pull(*a, **k):
            raise nc.PullError("refused your SSH key", "run ssh-add")

        monkeypatch.setattr(nc, "pull_from_ncshare", fake_pull)
        app = QuantUIApp()
        app._xfer_uid_txt.value = "ab123"
        app._xfer_pull_btn.click()
        assert "refused your SSH key" in app._xfer_pull_html.value
        assert "run ssh-add" in app._xfer_pull_html.value
        assert not app._xfer_pull_btn.disabled


class TestSettings:
    def test_roundtrip(self, env):
        s = UserSettings()
        s.ncshare.uid = "ab123"
        s.ncshare.remote_path = "/work/ab123/results"
        s.save()
        loaded = UserSettings.load()
        assert loaded.ncshare.uid == "ab123"
        assert loaded.ncshare.remote_path == "/work/ab123/results"
        assert loaded.ncshare.host == "login.ncshare.org"

    def test_bad_values_fall_back(self):
        data = UserSettings().to_dict()
        data["ncshare"] = {"uid": 5, "host": "", "skip_regenerable": "yes"}
        s = UserSettings._from_dict(data)
        assert s.ncshare == NCShareSettings()

    def test_old_file_without_section(self):
        data = UserSettings().to_dict()
        del data["ncshare"]
        assert UserSettings._from_dict(data).ncshare == NCShareSettings()


class TestCli:
    def test_export_and_pull_zip(self, env, capsys):
        make_result(env / "results")
        out_dir = env / "out"
        assert cli.main(["export", "-o", str(out_dir)]) == 0
        z = next(out_dir.glob("*.zip"))
        assert cli.main(["export", "--new-only", "-o", str(out_dir)]) == 0
        assert "No new results" in capsys.readouterr().out
        other = env / "results2"
        assert cli.main(["pull", "zip", str(z), "--results-dir", str(other)]) == 0
        assert "1 added" in capsys.readouterr().out
        assert (other / NAME_A).is_dir()

    def test_pull_zip_missing(self, env):
        assert cli.main(["pull", "zip", str(env / "nope.zip")]) == 2

    def test_bad_since(self, env):
        assert cli.main(["export", "--since", "yesterday"]) == 2

    def test_pull_ncshare_uses_settings_and_reports_error(
        self, env, monkeypatch, capsys
    ):
        s = UserSettings()
        s.ncshare.uid = "saved1"
        s.save()
        seen = {}

        def fake_pull(target, local_dir, **kw):
            seen["uid"] = target.uid
            seen["skip"] = kw["skip_regenerable"]
            raise nc.PullError("boom", "do this")

        monkeypatch.setattr(nc, "pull_from_ncshare", fake_pull)
        assert cli.main(["pull", "ncshare", "--with-isosurfaces"]) == 1
        assert seen == {"uid": "saved1", "skip": False}
        err = capsys.readouterr().err
        assert "boom" in err and "do this" in err

    def test_pull_ncshare_saves_new_uid(self, env, monkeypatch, capsys):
        def fake_pull(target, local_dir, **kw):
            return nc.PullResult(remote_count=0)

        monkeypatch.setattr(nc, "pull_from_ncshare", fake_pull)
        assert cli.main(["pull", "ncshare", "--user", "new1"]) == 0
        assert UserSettings.load().ncshare.uid == "new1"
        assert "Nothing new" in capsys.readouterr().out


def test_target_ssh_hint():
    assert nc.NCShareTarget(uid="u").ssh_test_command() == "ssh u@login.ncshare.org"
