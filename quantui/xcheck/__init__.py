"""Backend cross-check (M-XCHECK): audit QuantUI's numbers against the backend.

QuantUI wraps PySCF (and optionally PyFock) and adds its own settings, SCF
rescue, post-processing, unit conversions and storage on top. This package
checks that what a student sees in a saved result matches what the backend
gives when it is run on its own:

* :mod:`quantui.xcheck.cases` — the reference cases (molecule, method,
  basis, calc type) and the tolerance table.
* :mod:`quantui.xcheck.reference` — independent recipes written against the
  backend's public API only. A static test forbids them from importing any
  other QuantUI module, so they cannot share a bug with the code under audit.
* :mod:`quantui.xcheck.runner` — runs QuantUI's own entry points (the batch
  worker, and the app's engine + ``save_result`` path), reads the values back
  from ``result.json``, compares, and builds the report.

Run it with ``quantui xcheck`` (see ``quantui xcheck --help``) or from Python::

    from quantui.xcheck import run_xcheck
    report = run_xcheck(tier="quick")
    print(report.to_markdown())
"""

from __future__ import annotations

from .cases import CASES, TOLERANCES, XCase, cases_for
from .runner import CheckRow, XcheckReport, run_xcheck

__all__ = [
    "CASES",
    "TOLERANCES",
    "CheckRow",
    "XCase",
    "XcheckReport",
    "cases_for",
    "run_xcheck",
]
