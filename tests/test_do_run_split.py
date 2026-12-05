"""``_do_run`` split into one helper per step and calc type (audit LEAD-2).

A pure refactor: the end-to-end ``*_analysis_history`` suites drive the real
runs. These tests pin the dispatch itself: every calc type the Calculate
tab offers reaches its own helper, an unknown one falls back to Single
Point as the old ``else`` branch did, and the helpers write their outputs
to the run context that ``_do_run`` reads back.
"""

from __future__ import annotations

import pytest

from quantui.app import QuantUIApp, _RunContext


def _ctx(ct: str) -> _RunContext:
    return _RunContext(
        ct=ct,
        mol=None,
        calc_mol=None,
        log=None,
        method="RHF",
        basis="STO-3G",
        solvent=None,
        fmax=0.05,
        max_steps=100,
        preopt=False,
        sigma=None,
        ckpt=None,
        resume=False,
        required_single_point=lambda *_a, **_k: None,
    )


HANDLERS = {
    "Single Point": "_run_calc_single_point",
    "Geometry Opt": "_run_calc_geometry_opt",
    "Transition State": "_run_calc_transition_state",
    "IRC": "_run_calc_irc",
    "Frequency": "_run_calc_frequency",
    "UV-Vis (TD-DFT)": "_run_calc_tddft",
    "NMR Shielding": "_run_calc_nmr",
    "PES Scan": "_run_calc_pes_scan",
    "Reorganization Energy": "_run_calc_reorganization_energy",
}


@pytest.fixture(scope="module")
def app():
    return QuantUIApp()


def test_every_offered_calc_type_has_a_helper(app):
    offered = {
        opt[1] if isinstance(opt, tuple) else opt for opt in app.calc_type_dd.options
    }
    assert offered <= set(HANDLERS), offered - set(HANDLERS)


@pytest.mark.parametrize("ct", [*HANDLERS, "something new"])
def test_dispatch_reaches_the_helper(app, monkeypatch, ct):
    seen = []
    for name in HANDLERS.values():
        monkeypatch.setattr(
            app, name, lambda rc, _n=name: (seen.append(_n), _fill(rc, _n))
        )
    rc = _ctx(ct)
    app._run_dispatch_calculation(rc)
    expected = HANDLERS.get(ct, "_run_calc_single_point")
    assert seen == [expected]
    assert rc.result == expected and rc.save_type == expected


def _fill(rc, name):
    rc.result = name
    rc.save_type = name


def test_context_defaults_match_the_old_locals():
    rc = _ctx("Single Point")
    assert rc.result is None and rc.result_html == ""
    assert rc.save_spectra == {} and rc.save_type == "single_point"
    assert rc.pre_opt is None and rc.preopt_warning is None
    assert _ctx("x").save_spectra is not rc.save_spectra  # no shared default
