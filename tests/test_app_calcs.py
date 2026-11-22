"""Structure guards for the per-calc-type runners (audit LEAD-2).

``QuantUIApp._do_run`` dispatches to ``quantui.app_calcs``: one runner per
calc type, with the run's inputs read once into a ``RunContext``. These
guards keep that split honest:

- every Calculate-tab calc type has a runner (Single Point is the fallback),
  and no runner is keyed by a label the dropdown does not offer;
- the runners never re-read the setup widgets ``_do_run`` already read
  (audit APP-2: a mid-run widget change must not reach a later stage);
- ``_do_run`` keeps one input read and the lifecycle, not calc bodies.
"""

from __future__ import annotations

import inspect
import re

from quantui import app_calcs
from quantui.app import QuantUIApp
from quantui.app_runflow import _CALC_TYPE_KEYS


def test_every_calc_type_has_a_runner():
    labels = set(_CALC_TYPE_KEYS) - {"Single Point"}
    assert set(app_calcs.CALC_RUNNERS) == labels


def test_unknown_calc_type_runs_as_single_point():
    src = inspect.getsource(app_calcs.run_calculation)
    assert "CALC_RUNNERS.get(rc.ct, calc_single_point)(rc)" in src


# Widgets whose values ``_do_run`` reads once into the RunContext.
_READ_ONCE_WIDGETS = (
    "method_dd",
    "basis_dd",
    "solvent_dd",
    "solvent_cb",
    "fmax_fi",
    "max_steps_si",
    "_freq_preopt_cb",
)


def test_runners_do_not_reread_the_run_inputs():
    src = inspect.getsource(app_calcs)
    hits = [w for w in _READ_ONCE_WIDGETS if re.search(rf"\.{w}\b", src)]
    assert not hits, f"app_calcs re-reads run inputs (audit APP-2): {hits}"


def test_do_run_reads_each_input_once():
    src = inspect.getsource(QuantUIApp._do_run)
    for w in _READ_ONCE_WIDGETS:
        reads = re.findall(rf"self\.{w}\.value\b", src)
        assert len(reads) == 1, (w, len(reads))
    assert src.count("self.calc_type_dd.value") == 1


def test_do_run_delegates_the_calc_bodies():
    """The per-calc-type branches must not grow back into ``_do_run``."""
    src = inspect.getsource(QuantUIApp._do_run)
    assert "_calc_run_calculation(rc)" in src
    assert "if ct ==" not in src and "elif ct ==" not in src
