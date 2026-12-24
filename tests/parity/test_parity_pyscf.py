"""PySCF parity: the backend cross-check (``quantui xcheck``), case by case.

For PySCF the raw-engine recipes already exist: :mod:`quantui.xcheck.reference`
runs PySCF on its own through its public API only (a static test keeps it
from importing the rest of QuantUI), and the runner compares every value
QuantUI saves through the batch worker and the app's session path. This file
runs those cases inside the parity suite, so every engine is checked by one
workflow and lands in one report.
"""

from __future__ import annotations

import importlib.util

import pytest

from quantui.xcheck import cases_for

from .compare import ParityCheck, Row

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("pyscf") is None, reason="PySCF is not installed"
)

_CASES = cases_for("full", engine="pyscf")


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(
            c,
            id=c.case_id,
            marks=(pytest.mark.parity_full,) if c.tier == "full" else (),
        )
        for c in _CASES
    ],
)
def test_pyscf_xcheck_case(case, tmp_path, quantui_home):
    from quantui.xcheck import run_xcheck

    report = run_xcheck(ids=[case.case_id], engine="pyscf", workdir=tmp_path)
    chk = ParityCheck("pyscf", case.case_id)
    for r in report.rows:
        status = {"error": "fail"}.get(r.status, r.status)
        chk.rows.append(
            Row(
                "pyscf",
                f"{case.case_id} [{r.path}]",
                r.quantity,
                status,
                r.quantui,
                r.reference,
                r.max_abs_diff,
                r.tolerance or "",
                r.note,
            )
        )
    chk.finish()
