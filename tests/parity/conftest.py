"""Engine-parity suite: opt-in, tiered, with a Markdown/JSON report.

The parity tests run real calculations with each engine, twice, so they are
off unless ``QUANTUI_RUN_PARITY=1``; the normal pull-request CI collects and
skips them. ``.github/workflows/engine-parity.yml`` runs them (weekly, on
demand, and on pull requests labelled ``engine-parity``).

* ``QUANTUI_PARITY_TIER`` — ``quick`` (default) or ``full``; ``full`` adds
  the slower cases (bigger bases, frequencies, metals, magnets).
* ``QUANTUI_PARITY_REPORT`` — a folder; when set, every compared quantity is
  appended to ``rows.jsonl`` there and ``parity.md`` / ``parity.json`` are
  built at the end (start from an empty folder).

Run locally, e.g.::

    QUANTUI_RUN_PARITY=1 pytest tests/parity -n0 -k psi4
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from .compare import REPORT_ENV, write_report

RUN_ENV = "QUANTUI_RUN_PARITY"
TIER_ENV = "QUANTUI_PARITY_TIER"

# Tests in this folder that are cheap static checks and always run.
_ALWAYS = {"test_parity_static.py"}


def parity_tier() -> str:
    tier = os.environ.get(TIER_ENV, "quick").strip().lower()
    if tier not in ("quick", "full"):
        raise pytest.UsageError(f"{TIER_ENV} must be 'quick' or 'full', not {tier!r}")
    return tier


def pytest_collection_modifyitems(config, items):
    here = Path(__file__).parent.resolve()
    enabled = os.environ.get(RUN_ENV) == "1"
    tier = parity_tier() if enabled else "quick"
    off = pytest.mark.skip(reason=f"engine parity runs only with {RUN_ENV}=1")
    for item in items:
        path = Path(str(item.fspath)).resolve()
        if path.parent != here or path.name in _ALWAYS:
            continue
        item.add_marker(pytest.mark.parity)
        if not enabled:
            item.add_marker(off)
        elif tier == "quick" and item.get_closest_marker("parity_full"):
            item.add_marker(
                pytest.mark.skip(reason=f"full-tier case ({TIER_ENV}=full to run it)")
            )


@pytest.fixture
def quantui_home(tmp_path, monkeypatch):
    """Every QuantUI state location under this test's temp folder."""
    root = tmp_path / "quantui-home"
    root.mkdir()
    monkeypatch.setenv("QUANTUI_SETTINGS_PATH", str(root / "settings.json"))
    monkeypatch.setenv("QUANTUI_RESULTS_DIR", str(root / "results"))
    monkeypatch.setenv("QUANTUI_JOBS_DIR", str(root / "jobs"))
    monkeypatch.setenv("QUANTUI_STAGING_DIR", str(root / "staging"))
    monkeypatch.setenv("QUANTUI_HOME", str(root))
    return root


def pytest_sessionfinish(session, exitstatus):
    # Serial runs (-n0) build the report here. Under xdist this conftest is
    # loaded only by the workers; run ``python -m tests.parity.compare DIR``
    # afterwards to build it from the rows the workers wrote.
    folder = os.environ.get(REPORT_ENV)
    if folder and not hasattr(session.config, "workerinput"):
        write_report(Path(folder))
