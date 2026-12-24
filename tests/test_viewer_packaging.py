"""Viewer packaging size cuts (M-VIEWER VW.8 follow-up).

The installer and the browser build leave out packages the viewer never
imports. These tests guard the two halves of that: the viewer must still start
without those packages, and the self-hosted Pyodide pruning must keep the
dependency closure the kernel needs.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
BROWSER = REPO / "packaging" / "viewer" / "browser"
INSTALLER = REPO / "packaging" / "viewer" / "installer"


def _load_prune():
    spec = importlib.util.spec_from_file_location(
        "prune_pyodide", BROWSER / "prune_pyodide.py"
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


prune_pyodide = _load_prune()


def _fake_pyodide(tmp_path: Path, packages: dict) -> Path:
    d = tmp_path / "pyodide"
    d.mkdir()
    lock = {"info": {}, "packages": {}}
    for name, depends in packages.items():
        fname = f"{name}-1.0-py3-none-any.whl"
        (d / fname).write_bytes(b"x" * 10)
        lock["packages"][name] = {"file_name": fname, "depends": depends}
    (d / "pyodide-lock.json").write_text(json.dumps(lock))
    for core in ("pyodide.js", "pyodide.asm.wasm", "python_stdlib.zip"):
        (d / core).write_bytes(b"core")
    (d / "numpy-tests.tar").write_bytes(b"t")
    return d


class TestPrunePyodide:
    def test_keeps_closure_and_runtime(self, tmp_path, monkeypatch):
        d = _fake_pyodide(
            tmp_path,
            {
                "ipython": ["prompt_toolkit", "traitlets"],
                # The real lock spells this entry with a hyphen while IPython
                # depends on it with an underscore.
                "prompt-toolkit": ["wcwidth"],
                "wcwidth": [],
                "traitlets": [],
                "numpy": [],
                "scipy": ["numpy"],
                "pandas": ["numpy"],
            },
        )
        monkeypatch.setattr(prune_pyodide, "ROOTS", ("ipython", "numpy"))
        removed, _ = prune_pyodide.prune(d, [])
        left = {p.name for p in d.iterdir()}
        for kept in ("ipython", "prompt-toolkit", "wcwidth", "traitlets", "numpy"):
            assert f"{kept}-1.0-py3-none-any.whl" in left
        assert "scipy-1.0-py3-none-any.whl" not in left
        assert "pandas-1.0-py3-none-any.whl" not in left
        assert "numpy-tests.tar" not in left
        assert {"pyodide.js", "pyodide.asm.wasm", "python_stdlib.zip"} <= left
        assert "pyodide-lock.json" in left
        assert removed == 3

    def test_extra_roots(self, tmp_path, monkeypatch):
        d = _fake_pyodide(tmp_path, {"numpy": [], "scipy": ["numpy"]})
        monkeypatch.setattr(prune_pyodide, "ROOTS", ("numpy",))
        prune_pyodide.prune(d, ["scipy"])
        assert (d / "scipy-1.0-py3-none-any.whl").exists()

    def test_unknown_root_fails_loudly(self, tmp_path, monkeypatch):
        d = _fake_pyodide(tmp_path, {"numpy": []})
        monkeypatch.setattr(prune_pyodide, "ROOTS", ("numpy", "not-a-package"))
        with pytest.raises(SystemExit, match="not-a-package"):
            prune_pyodide.prune(d, [])
        # Nothing deleted when the root list is wrong.
        assert (d / "numpy-1.0-py3-none-any.whl").exists()


def test_viewer_starts_without_excluded_packages(tmp_path):
    """The installer ships without matplotlib (and so Pillow), jedi, debugpy
    and tkinter. Block them all and build the viewer app on a saved result."""
    code = f"""
import sys
for name in ("matplotlib", "PIL", "jedi", "parso", "debugpy", "tkinter"):
    sys.modules[name] = None
import os
os.environ["QUANTUI_RESULTS_DIR"] = {str(tmp_path)!r}
os.environ["QUANTUI_HOME"] = {str(tmp_path / "home")!r}
from types import SimpleNamespace
from pathlib import Path
from quantui.results_storage import save_result
save_result(SimpleNamespace(formula="H2O", method="RHF", basis="STO-3G",
    energy_hartree=-74.96, converged=True, n_iterations=7,
    homo_lumo_gap_ev=None), results_dir=Path({str(tmp_path)!r}))
from quantui.app import QuantUIApp
QuantUIApp(viewer=True)
blocked = [n for n in ("matplotlib", "PIL") if sys.modules.get(n) is not None]
assert not blocked, blocked
print("viewer ok")
"""
    proc = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=300
    )
    assert proc.returncode == 0, proc.stderr[-3000:]
    assert "viewer ok" in proc.stdout


def _yaml_list(text: str, key: str) -> list[str]:
    """Items of a top-level ``key:`` list in construct.yaml, comments skipped."""
    items, inside = [], False
    for line in text.splitlines():
        if line.startswith(f"{key}:"):
            inside = True
        elif inside and line and not line.startswith((" ", "#")):
            break
        elif inside and line.strip().startswith("- "):
            items.append(line.strip()[2:].split("#")[0].strip())
    return items


def test_installer_spec_leaves_out_unused_packages():
    text = (INSTALLER / "construct.yaml").read_text()
    specs = _yaml_list(text, "specs")
    assert "voila >=0.5,<0.6" in specs
    assert not [s for s in specs if s.startswith(("matplotlib", "pillow"))]
    exclude = _yaml_list(text, "exclude")
    assert {"pandoc", "jedi", "parso", "debugpy", "tk"} <= set(exclude)
    # jupyterlab_server imports babel at startup; excluding it breaks Voila.
    assert "babel" not in exclude


def test_browser_build_takes_only_needed_extensions():
    text = (BROWSER / "build.sh").read_text()
    assert "--ignore-sys-prefix" in text
    assert "--no-sourcemaps" in text
    assert "@jupyter-widgets/jupyterlab-manager" in text
    assert "@jupyterlite/pyodide-kernel-extension" in text
    assert "prune_pyodide.py" in text
