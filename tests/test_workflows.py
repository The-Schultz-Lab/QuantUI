"""Guards on the GitHub Actions workflows (audit INFRA-7, INFRA-9).

CI cannot run these workflows from a test, so this pins the properties that
matter by reading the YAML: least-privilege token permissions, the release
tag/version check (executed here against the real pyproject), no PyPI
publish for pre-releases, and the comment that used to claim SHA pinning.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKFLOWS = REPO_ROOT / ".github" / "workflows"


def _load(name: str) -> dict:
    return yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))


def _step(job: dict, name_prefix: str) -> dict:
    steps = [s for s in job["steps"] if s.get("name", "").startswith(name_prefix)]
    assert len(steps) == 1, f"expected one step named {name_prefix!r}"
    return steps[0]


@pytest.mark.parametrize("workflow", ["ci.yml", "release.yml"])
def test_default_token_is_read_only(workflow):
    assert _load(workflow).get("permissions") == {"contents": "read"}


def test_release_runs_queue_per_commit_not_in_one_shared_group():
    """GitHub keeps one waiting run per concurrency group: with a single
    "release" group, a second merged version cancelled the run queued
    behind a release that was waiting for PyPI approval."""
    conc = _load("release.yml")["concurrency"]
    assert conc["cancel-in-progress"] is False
    group = conc["group"]
    assert "${{" in group and "github.sha" in group and "inputs.ref" in group


def test_publish_jobs_keep_only_the_oidc_permission():
    jobs = _load("release.yml")["jobs"]
    for name in ("publish-testpypi", "publish-pypi"):
        assert jobs[name]["permissions"] == {"id-token": "write"}, name
    assert "permissions" not in jobs["build"]  # inherits contents: read
    assert "permissions" not in jobs["plan"]
    # Only the job that creates the tag/Release may write, and it can also
    # start the installer build; it publishes nothing itself.
    assert jobs["create-release"]["permissions"] == {
        "contents": "write",
        "actions": "write",
    }


def test_pypi_publish_only_when_the_plan_says_so():
    jobs = _load("release.yml")["jobs"]
    cond = jobs["publish-pypi"]["if"]
    assert "needs.plan.outputs.publish_pypi == 'true'" in cond
    assert "!failure()" in cond and "!cancelled()" in cond
    # PyPI only after TestPyPI and after the Release exists (when one is made).
    assert {"publish-testpypi", "create-release"} <= set(jobs["publish-pypi"]["needs"])
    assert jobs["create-release"]["needs"] == ["plan", "publish-testpypi"]


def _run_tag_check(tag: str) -> subprocess.CompletedProcess:
    step = _step(_load("release.yml")["jobs"]["build"], "Check the release tag")
    assert step["if"] == "needs.plan.outputs.tag != ''"
    assert step["env"] == {"TAG": "${{ needs.plan.outputs.tag }}"}
    # The workflow probes the freshly built wheel; here this interpreter's
    # quantui stands in for it.
    script = step["run"].replace("/tmp/wheel-check/bin/python", "python")
    shim = Path(sys.executable).parent
    env = dict(os.environ, TAG=tag, PATH=f"{shim}{os.pathsep}{os.environ['PATH']}")
    return subprocess.run(
        ["bash", "-e", "-c", script],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
    )


@pytest.mark.skipif(
    shutil.which("bash") is None or sys.platform == "win32",
    reason="needs a POSIX bash (Windows' bash.exe is the WSL launcher)",
)
@pytest.mark.skipif(sys.version_info < (3, 11), reason="step uses tomllib (3.11)")
class TestReleaseTagCheck:
    def test_matching_tag_passes(self):
        import quantui

        result = _run_tag_check(f"v{quantui.__version__}")
        assert result.returncode == 0, result.stdout + result.stderr

    @pytest.mark.parametrize("tag", ["v999.0.0", "0.0.0-no-v-prefix"])
    def test_mismatched_tag_fails(self, tag):
        result = _run_tag_check(tag)
        assert result.returncode != 0
        assert "does not match" in result.stdout

    def test_bare_version_without_v_fails(self):
        import quantui

        assert _run_tag_check(quantui.__version__).returncode != 0


_POSIX = pytest.mark.skipif(
    shutil.which("bash") is None
    or shutil.which("git") is None
    or sys.platform == "win32",
    reason="needs a POSIX bash and git",
)


def _run_plan(tmp_path, version, *, event, tags=(), publish="", rel_tag="", rel_pre=""):
    """Run the plan step against a scratch git repo with *version*."""
    step = _step(_load("release.yml")["jobs"]["plan"], "Work out version")
    repo = tmp_path / "repo"
    repo.mkdir(parents=True)
    (repo / "pyproject.toml").write_text(f'[project]\nversion = "{version}"\n')
    git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(git + ["add", "."], check=True)
    subprocess.run(
        git + ["-c", "commit.gpgsign=false", "commit", "-qm", "x"], check=True
    )
    for t in tags:
        subprocess.run(git + ["tag", t], check=True)
    out = tmp_path / "out.txt"
    env = dict(
        os.environ,
        EVENT=event,
        PUBLISH_INPUT=publish,
        RELEASE_TAG=rel_tag,
        RELEASE_PRE=rel_pre,
        GITHUB_OUTPUT=str(out),
    )
    proc = subprocess.run(
        ["bash", "-c", step["run"]], cwd=repo, env=env, capture_output=True, text=True
    )
    values = {}
    if out.exists():
        for line in out.read_text().splitlines():
            k, _, v = line.partition("=")
            values[k] = v
    return proc, values


@_POSIX
@pytest.mark.skipif(sys.version_info < (3, 11), reason="step uses tomllib (3.11)")
class TestReleasePlan:
    def test_merged_version_bump_releases_and_publishes(self, tmp_path):
        proc, v = _run_plan(tmp_path, "0.13.0", event="push", tags=["v0.12.0"])
        assert proc.returncode == 0, proc.stderr
        assert v["run"] == "true" and v["create"] == "true"
        assert v["tag"] == "v0.13.0" and v["publish_pypi"] == "true"

    def test_push_with_an_already_tagged_version_does_nothing(self, tmp_path):
        proc, v = _run_plan(tmp_path, "0.13.0", event="push", tags=["v0.13.0"])
        assert proc.returncode == 0
        assert v["run"] == "false"

    def test_prerelease_never_reaches_pypi(self, tmp_path):
        _, v = _run_plan(tmp_path, "0.14.0rc1", event="push")
        assert v["create"] == "true" and v["prerelease"] == "true"
        assert v["publish_pypi"] == "false"

    def test_manual_rehearsal_has_no_tag_and_no_pypi(self, tmp_path):
        _, v = _run_plan(tmp_path, "0.13.0", event="workflow_dispatch", publish="false")
        assert v["tag"] == "" and v["create"] == "false"
        assert v["publish_pypi"] == "false"

    def test_manual_release_of_an_older_version(self, tmp_path):
        _, v = _run_plan(
            tmp_path,
            "0.12.0",
            event="workflow_dispatch",
            publish="true",
            tags=["v0.11.1"],
        )
        assert v["tag"] == "v0.12.0" and v["create"] == "true"
        assert v["publish_pypi"] == "true"

    def test_manual_release_refuses_an_existing_tag(self, tmp_path):
        proc, _ = _run_plan(
            tmp_path,
            "0.12.0",
            event="workflow_dispatch",
            publish="true",
            tags=["v0.12.0"],
        )
        assert proc.returncode != 0
        assert "already exists" in proc.stdout

    def test_hand_published_release_keeps_its_rules(self, tmp_path):
        _, v = _run_plan(
            tmp_path, "0.13.0", event="release", rel_tag="v0.13.0", rel_pre="false"
        )
        assert v["create"] == "false" and v["publish_pypi"] == "true"
        _, v = _run_plan(
            tmp_path / "b", "0.13.0", event="release", rel_tag="v0.13.0", rel_pre="true"
        )
        assert v["publish_pypi"] == "false"


def test_installer_build_attaches_to_a_release_created_by_the_workflow():
    wf = _load("viewer-builds.yml")
    on = wf.get("on") or wf.get(True)
    assert "release_tag" in on["workflow_dispatch"]["inputs"]
    attach = wf["jobs"]["attach"]
    assert "inputs.release_tag != ''" in attach["if"]
    step = _step(attach, "Upload to")
    assert "inputs.release_tag" in step["env"]["TAG"]


def test_dependabot_does_not_claim_sha_pinning():
    text = (REPO_ROOT / ".github" / "dependabot.yml").read_text(encoding="utf-8")
    assert "pinned to SHA" not in text


def test_viewer_tests_run_on_python_313_without_pyscf():
    """INFRA-9: the browser Viewer runs on Pyodide's Python 3.13 without
    PySCF; CI must run the viewer tests in that configuration."""
    job = _load("ci.yml")["jobs"]["test-viewer-py313"]
    setup = _step(job, "Set up Python")
    assert str(setup["with"]["python-version"]) == "3.13"
    install = _step(job, "Install QuantUI")["run"]
    assert "pip install -e ." in install
    assert "pyscf" not in install.lower()
    assert "find_spec('pyscf') is not None" in _step(job, "Confirm PySCF")["run"]
    run = _step(job, "Run viewer tests")["run"]
    for test_file in ("tests/test_app_viewer.py", "tests/test_viewer_audit.py"):
        assert test_file in run
        assert (REPO_ROOT / test_file).is_file()
