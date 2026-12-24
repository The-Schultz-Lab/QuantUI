"""Prune a self-hosted Pyodide distribution to the packages the viewer loads.

    python prune_pyodide.py SITE/static/pyodide [EXTRA_PACKAGE ...]

The full Pyodide release carries ~350 packages (~490 MB unpacked); the browser
viewer loads about two dozen of them. This keeps the Pyodide runtime files and
the dependency closure (from ``pyodide-lock.json``) of ``ROOTS`` plus any extra
package names given, and deletes every other package file and every
``*-tests.tar``. The lock file is left as is: a package whose file is gone can
no longer be loaded, which is exactly the failure an offline build should show
if ``ROOTS`` misses something (the headless check in ``README.md`` catches it).

Run by ``build.sh`` when it is given a Pyodide tarball; the CDN build is not
affected.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

# What the page asks Pyodide for: the kernel itself (micropip, sqlite3, and
# IPython with jedi for completion) and the viewer notebook's piplite.install
# list, where a package is in the Pyodide distribution (numpy, requests,
# narwhals). plotly, py3Dmol, ipywidgets and QuantUI come from the site's own
# piplite wheels, not from here. Measured in headless Chrome against a full
# self-hosted build (2026-12-24, Pyodide 0.29.0).
ROOTS = (
    "micropip",
    "sqlite3",
    "ipython",
    "jedi",
    "numpy",
    "requests",
    "narwhals",
)


def _norm(name: str) -> str:
    # The lock mixes spellings: IPython depends on "prompt_toolkit", whose
    # entry is "prompt-toolkit". Compare names the PEP 503 way.
    return re.sub(r"[-_.]+", "-", name).lower()


def closure(packages: dict, roots: list[str]) -> set[str]:
    """Names of *roots* and everything they depend on, per the lock file."""
    by_norm = {_norm(name): name for name in packages}
    keep: set[str] = set()
    todo = list(roots)
    while todo:
        name = by_norm.get(_norm(todo.pop()))
        if name is None or name in keep:
            continue
        keep.add(name)
        todo.extend(packages[name].get("depends", []))
    return keep


def prune(pyodide_dir: Path, extra: list[str]) -> tuple[int, int]:
    """Delete unneeded package files; return (files removed, bytes removed)."""
    packages = json.loads((pyodide_dir / "pyodide-lock.json").read_text())["packages"]
    known = {_norm(p) for p in packages}
    missing = [r for r in (*ROOTS, *extra) if _norm(r) not in known]
    if missing:
        raise SystemExit(f"not in pyodide-lock.json: {', '.join(missing)}")
    keep = closure(packages, [*ROOTS, *extra])
    drop = {
        info["file_name"] for name, info in packages.items() if name not in keep
    }
    removed = size = 0
    for path in pyodide_dir.iterdir():
        if path.name in drop or path.name.endswith("-tests.tar"):
            size += path.stat().st_size
            path.unlink()
            removed += 1
    return removed, size


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__)
        return 2
    removed, size = prune(Path(argv[0]), argv[1:])
    print(f"Pruned Pyodide: removed {removed} files, {size / 2**20:.0f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
