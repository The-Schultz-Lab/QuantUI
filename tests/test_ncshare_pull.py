"""M-NCPULL: "Pull from NCShare" over SSH.

The end-to-end tests put a fake ``ssh`` first on PATH that runs the remote
command in a local ``sh`` with ``HOME`` set to a temp "NCShare home", so the
real quoting, the remote ``tar`` and the streamed extract are all exercised
without a network. Error mapping and tar safety are tested with fakes.
"""

from __future__ import annotations

import io
import json
import os
import stat
import subprocess
import sys
import tarfile
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from quantui import ncshare_pull as nc
from quantui.ncshare_pull import NCShareTarget, PullError

NAME_A = "2026-12-01_10-00-00-000001_H2O_RHF_STO-3G"
NAME_B = "2026-12-02_11-30-00-123456_CH4_B3LYP_6-31Gx"
NAME_OLD = "2025-09-01_09-00-00-000000_NH3_RHF_STO-3G"

posix_only = pytest.mark.skipif(
    sys.platform == "win32", reason="fake ssh is a POSIX shell script"
)

FAKE_SSH = """#!/bin/sh
while [ "$1" != "--" ]; do shift; done
shift
printf '%s\\n' "$1" >> "$FAKE_SSH_LOG"
shift
if [ -n "$FAKE_SSH_STDERR" ]; then echo "$FAKE_SSH_STDERR" >&2; exit 255; fi
HOME="$FAKE_REMOTE_HOME" exec sh -c "$1"
"""


def make_result(root: Path, name: str, energy: float = -1.0) -> Path:
    d = root / name
    d.mkdir(parents=True)
    (d / "result.json").write_text(
        json.dumps({"_schema_version": 2, "energy_hartree": energy})
    )
    (d / "pyscf.log").write_text("log")
    (d / "isosurfaces").mkdir()
    (d / "isosurfaces" / "homo.cube").write_text("cube")
    (d / "vib_frames").mkdir()
    (d / "vib_frames" / "index.json").write_text("{}")
    return d


@pytest.fixture
def remote(tmp_path, monkeypatch):
    """A fake NCShare: ``ssh`` on PATH, a remote home with results."""
    bindir = tmp_path / "bin"
    bindir.mkdir()
    ssh = bindir / "ssh"
    ssh.write_text(FAKE_SSH)
    ssh.chmod(ssh.stat().st_mode | stat.S_IEXEC)
    home = tmp_path / "remote-home"
    results = home / ".quantui" / "results"
    results.mkdir(parents=True)
    log = tmp_path / "ssh.log"
    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_REMOTE_HOME", str(home))
    monkeypatch.setenv("FAKE_SSH_LOG", str(log))
    monkeypatch.delenv("FAKE_SSH_STDERR", raising=False)
    return SimpleNamespace(home=home, results=results, log=log)


TARGET = NCShareTarget(uid="ab123")


class TestTarget:
    @pytest.mark.parametrize("uid", ["", "-oProxyCommand=x", "a b", "a;b", "x" * 80])
    def test_bad_uid(self, uid):
        with pytest.raises(PullError):
            NCShareTarget(uid=uid).validate()

    def test_bad_host(self):
        with pytest.raises(PullError):
            NCShareTarget(uid="ab", host="-oFoo").validate()

    def test_ok(self):
        NCShareTarget(uid="ab.c_d-1").validate()

    def test_ssh_command_never_prompts(self):
        cmd = nc.ssh_command(TARGET, "true")
        assert "BatchMode=yes" in cmd
        assert any(c.startswith("ConnectTimeout=") for c in cmd)
        assert cmd[-3:] == ["--", "ab123@login.ncshare.org", "true"]


class TestQuoting:
    def test_tilde_stays_live(self):
        assert nc.remote_path_expr("~/.quantui/results") == '"$HOME"/.quantui/results'
        assert nc.remote_path_expr("~/my dir") == "\"$HOME\"/'my dir'"
        assert nc.remote_path_expr("/scratch/$x") == "'/scratch/$x'"

    def test_tar_refuses_odd_names(self):
        with pytest.raises(ValueError):
            nc.tar_command(TARGET, [NAME_A + "; rm -rf ~"], skip_regenerable=False)

    def test_tar_excludes(self):
        cmd = nc.tar_command(TARGET, [NAME_A], skip_regenerable=True)
        assert "--exclude='*/isosurfaces'" in cmd and "-- " + NAME_A in cmd


class TestPlan:
    def test_skips_present_and_old(self, tmp_path):
        (tmp_path / NAME_A).mkdir()
        todo = nc.plan_pull(
            [NAME_OLD, NAME_A, NAME_B], tmp_path, since=datetime(2026, 1, 1)
        )
        assert todo == [NAME_B]

    def test_missing_local_dir(self, tmp_path):
        assert nc.plan_pull([NAME_A], tmp_path / "nope") == [NAME_A]

    def test_batches(self, monkeypatch):
        monkeypatch.setattr(nc, "_MAX_ARGS_CHARS", 100)
        batches = nc._batches([NAME_A] * 7)
        assert sum(len(b) for b in batches) == 7 and len(batches) > 1


@posix_only
class TestEndToEnd:
    def test_pull_fetches_missing_and_merges(self, remote, tmp_path):
        make_result(remote.results, NAME_A)
        make_result(remote.results, NAME_B)
        (remote.results / "not-a-result").mkdir()
        local = tmp_path / "local"
        make_result(local, NAME_A)
        seen = []
        res = nc.pull_from_ncshare(
            TARGET, local, progress=lambda d, t, n: seen.append((d, t, n))
        )
        assert res.remote_count == 2
        assert res.fetched == [NAME_B]
        assert res.report.added == [NAME_B]
        assert (local / NAME_B / "isosurfaces" / "homo.cube").is_file()
        assert seen == [(1, 1, NAME_B)]
        assert "ab123@login.ncshare.org" in remote.log.read_text()
        again = nc.pull_from_ncshare(TARGET, local)
        assert again.fetched == [] and "Nothing new" in again.summary()

    def test_skip_regenerable(self, remote, tmp_path):
        make_result(remote.results, NAME_A)
        local = tmp_path / "local"
        nc.pull_from_ncshare(TARGET, local, skip_regenerable=True)
        assert (local / NAME_A / "pyscf.log").is_file()
        assert not (local / NAME_A / "isosurfaces").exists()
        assert not (local / NAME_A / "vib_frames").exists()

    def test_custom_path_with_space(self, remote, tmp_path):
        other = remote.home / "my results"
        make_result(other, NAME_A)
        t = NCShareTarget(uid="ab123", remote_path="~/my results")
        res = nc.pull_from_ncshare(t, tmp_path / "local")
        assert res.report.added == [NAME_A]

    def test_missing_remote_dir(self, remote, tmp_path):
        t = NCShareTarget(uid="ab123", remote_path="~/nowhere")
        with pytest.raises(PullError, match="No results folder"):
            nc.pull_from_ncshare(t, tmp_path / "local")

    def test_key_refused(self, remote, tmp_path, monkeypatch):
        monkeypatch.setenv(
            "FAKE_SSH_STDERR", "ab123@login.ncshare.org: Permission denied (publickey)."
        )
        with pytest.raises(PullError) as ei:
            nc.pull_from_ncshare(TARGET, tmp_path / "local")
        assert "refused your SSH key" in str(ei.value)
        assert "ssh-add" in ei.value.hint


class TestErrors:
    @pytest.mark.parametrize(
        "stderr,expect",
        [
            ("Host key verification failed.", "host key is not known"),
            ("ssh: Could not resolve hostname x: Name or service not known", "find"),
            ("ssh: connect to host x port 22: Connection timed out", "reach"),
            ("WARNING: REMOTE HOST IDENTIFICATION HAS CHANGED!", "changed"),
            ("something odd happened", "something odd happened"),
        ],
    )
    def test_mapping(self, stderr, expect):
        err = nc.explain_ssh_failure(TARGET, stderr, 255)
        assert expect in str(err)

    def test_ssh_missing(self):
        def run(*a, **k):
            raise FileNotFoundError

        with pytest.raises(PullError, match="OpenSSH"):
            nc.list_remote_results(TARGET, run=run)

    def test_timeout(self):
        def run(*a, **k):
            raise subprocess.TimeoutExpired("ssh", 1)

        with pytest.raises(PullError, match="did not answer"):
            nc.list_remote_results(TARGET, run=run)

    def test_list_filters_names(self):
        def run(*a, **k):
            out = f"{NAME_A}\nbad name\n{NAME_A}\n$(id)\n"
            return SimpleNamespace(returncode=0, stdout=out, stderr="")

        assert nc.list_remote_results(TARGET, run=run) == [NAME_A]


def _tar_bytes(members):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        for info, data in members:
            tf.addfile(info, io.BytesIO(data) if data is not None else None)
    buf.seek(0)
    return buf


def _file(name, data=b"x"):
    info = tarfile.TarInfo(name)
    info.size = len(data)
    return info, data


class TestTarSafety:
    def test_rejects_traversal(self, tmp_path):
        buf = _tar_bytes([_file(f"{NAME_A}/../../evil")])
        with pytest.raises(PullError, match="unsafe"):
            nc.extract_tar_stream(buf, tmp_path, {NAME_A})
        assert not (tmp_path.parent / "evil").exists()

    def test_rejects_absolute(self, tmp_path):
        with pytest.raises(PullError, match="unsafe"):
            nc.extract_tar_stream(_tar_bytes([_file("/etc/x")]), tmp_path, {NAME_A})

    @pytest.mark.parametrize("name", ["D:evil.txt", "sub/C:evil.txt", "a.txt:stream"])
    def test_rejects_drive_letters_and_streams(self, tmp_path, name):
        """On Windows "D:evil.txt" is drive-relative: joined to the
        destination it lands on another drive."""
        buf = _tar_bytes([_file(f"{NAME_A}/{name}")])
        with pytest.raises(PullError, match="unsafe"):
            nc.extract_tar_stream(buf, tmp_path, {NAME_A})
        assert not any(p.is_file() for p in tmp_path.rglob("*"))

    def test_rejects_unrequested_folder(self, tmp_path):
        with pytest.raises(PullError, match="not asked for"):
            nc.extract_tar_stream(
                _tar_bytes([_file(f"{NAME_B}/a")]), tmp_path, {NAME_A}
            )

    def test_skips_links(self, tmp_path):
        link = tarfile.TarInfo(f"{NAME_A}/link")
        link.type = tarfile.SYMTYPE
        link.linkname = "/etc/passwd"
        buf = _tar_bytes([(link, None), _file(f"{NAME_A}/result.json", b"{}")])
        nc.extract_tar_stream(buf, tmp_path, {NAME_A})
        assert (tmp_path / NAME_A / "result.json").read_bytes() == b"{}"
        assert not (tmp_path / NAME_A / "link").exists()

    def test_broken_stream_reports(self, tmp_path):
        class Proc:
            def __init__(self):
                self.stdout = io.BytesIO(b"garbage" * 200)
                self.returncode = 255

            def kill(self):
                pass

            def wait(self):
                return 255

        def popen(cmd, stdin, stdout, stderr):
            stderr.write(b"Permission denied (publickey).\n")
            return Proc()

        with pytest.raises(PullError, match="refused your SSH key"):
            nc.fetch_results(TARGET, [NAME_A], tmp_path, popen=popen)


@posix_only
def test_pull_crystal_runs(remote, tmp_path):
    crystal = "2026-12-03_08-00-00-000000_Si_bands"
    make_result(remote.results / "crystals", crystal)
    make_result(remote.results, NAME_A)
    local = tmp_path / "local"
    res = nc.pull_from_ncshare(TARGET, local, skip_regenerable=True)
    assert res.fetched == [NAME_A, f"crystals/{crystal}"]
    assert sorted(res.report.added) == sorted(res.fetched)
    assert (local / "crystals" / crystal / "result.json").is_file()
    assert not (local / "crystals" / crystal / "isosurfaces").exists()
    assert nc.pull_from_ncshare(TARGET, local).fetched == []


def test_tar_safety_nested(tmp_path):
    crystal = "2026-12-03_08-00-00-000000_Si_bands"
    allowed = {f"crystals/{crystal}"}
    nc.extract_tar_stream(
        _tar_bytes([_file(f"crystals/{crystal}/result.json", b"{}")]), tmp_path, allowed
    )
    assert (tmp_path / "crystals" / crystal / "result.json").is_file()
    with pytest.raises(PullError, match="not asked for"):
        nc.extract_tar_stream(
            _tar_bytes([_file(f"crystals/{NAME_B}/x")]), tmp_path / "b", allowed
        )
