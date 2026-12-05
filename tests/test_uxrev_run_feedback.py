"""M-UXREV UXR.1: run feedback and chemistry signals (UI/UX review 2026-12-05).

- UX-1: Frequency's "Geometry optimization before calculation" is on by
  default, remembered per calc type, and skipped when the geometry already is
  a QuantUI optimization at the same level (DEC-035 item 1).
- UX-2: a result with a serious warning reads "completed with warnings"
  (banner, log footer, status chip), and "Converged: Yes" is not green next to
  a non-stationary result.
- UX-3: known solver warnings are summarised in plain language.
- UX-4: header chip and footer share one status source; the chip is HTML.
- UX-6: the run status line wraps.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import ipywidgets as widgets
import pytest

from quantui.app import QuantUIApp
from quantui.log_utils import (
    SEVERITY_NOTE,
    SEVERITY_WARN,
    collect_run_warnings,
    format_log_footer,
    has_serious_warnings,
)
from quantui.molecule import Molecule

_WATER_ATOMS = ["O", "H", "H"]
_WATER_XYZ = [[0.0, 0.0, 0.1173], [0.0, 0.7572, -0.4692], [0.0, -0.7572, -0.4692]]


def _water() -> Molecule:
    return Molecule(atoms=list(_WATER_ATOMS), coordinates=[r[:] for r in _WATER_XYZ])


@pytest.fixture
def app():
    return QuantUIApp()


# ── UX-1: pre-optimization default ───────────────────────────────────────────


class TestPreoptDefault:
    def test_frequency_starts_ticked_single_point_does_not(self, app):
        app.calc_type_dd.value = "Frequency"
        assert app._freq_preopt_cb.value is True
        app.calc_type_dd.value = "Single Point"
        assert app._freq_preopt_cb.value is False

    def test_choice_is_remembered_per_calc_type(self, app):
        app.calc_type_dd.value = "Frequency"
        app._freq_preopt_cb.value = False
        app.calc_type_dd.value = "Single Point"
        app._freq_preopt_cb.value = True
        app.calc_type_dd.value = "Frequency"
        assert app._freq_preopt_cb.value is False
        app.calc_type_dd.value = "Single Point"
        assert app._freq_preopt_cb.value is True

    def test_hidden_types_do_not_overwrite_the_choice(self, app):
        app.calc_type_dd.value = "Frequency"
        app.calc_type_dd.value = "Geometry Opt"  # hides + unticks the box
        app.calc_type_dd.value = "Frequency"
        assert app._freq_preopt_cb.value is True


def _write_opt_result(
    base: Path,
    name: str,
    coords,
    *,
    method="RHF",
    basis="STO-3G",
    calc_type="geometry_opt",
    converged=True,
    solvent=None,
    charge=0,
    multiplicity=1,
):
    d = base / name
    d.mkdir(parents=True)
    data = {
        "calc_type": calc_type,
        "formula": "H2O",
        "method": method,
        "basis": basis,
        "converged": converged,
        "solvent": solvent,
        "timestamp": name,
        "geometry": {
            "atoms": list(_WATER_ATOMS),
            "coordinates": coords,
            "charge": charge,
            "multiplicity": multiplicity,
        },
    }
    (d / "result.json").write_text(json.dumps(data))
    traj = {
        "atoms": list(_WATER_ATOMS),
        "charge": charge,
        "multiplicity": multiplicity,
        "steps": [
            {"coords": [[0.0, 0.0, 0.2], [0.0, 0.8, -0.5], [0.0, -0.8, -0.5]]},
            {"coords": coords},
        ],
    }
    (d / "trajectory.json").write_text(json.dumps(traj))
    return d


class TestSameLevelOptimization:
    @pytest.fixture
    def results(self, tmp_path, monkeypatch):
        monkeypatch.setenv("QUANTUI_RESULTS_DIR", str(tmp_path))
        return tmp_path

    def _find(self, mol, **kw):
        from quantui.app_runflow import find_same_level_optimization

        kw.setdefault("method", "RHF")
        kw.setdefault("basis", "STO-3G")
        return find_same_level_optimization(mol, **kw)

    def test_final_geometry_at_same_level_matches(self, results):
        _write_opt_result(results, "2026-12-05_10-00-00-000001", _WATER_XYZ)
        match = self._find(_water())
        assert match is not None
        assert match["label"] == "Geometry Opt"

    def test_method_basis_case_does_not_matter(self, results):
        _write_opt_result(results, "2026-12-05_10-00-00-000001", _WATER_XYZ)
        assert self._find(_water(), method="rhf", basis="sto-3g") is not None

    @pytest.mark.parametrize(
        "kw",
        [
            {"basis": "6-31G"},
            {"method": "B3LYP"},
            {"solvent": "Water"},
        ],
    )
    def test_different_level_does_not_match(self, results, kw):
        _write_opt_result(results, "2026-12-05_10-00-00-000001", _WATER_XYZ)
        assert self._find(_water(), **kw) is None

    def test_different_charge_or_multiplicity_does_not_match(self, results):
        _write_opt_result(
            results, "2026-12-05_10-00-00-000001", _WATER_XYZ, multiplicity=3
        )
        assert self._find(_water()) is None

    def test_unconverged_optimization_does_not_count(self, results):
        _write_opt_result(
            results, "2026-12-05_10-00-00-000001", _WATER_XYZ, converged=False
        )
        assert self._find(_water()) is None

    def test_nearby_but_different_geometry_does_not_match(self, results):
        # 0.02 Å off: well inside the seed list's 0.1 Å, but not "the same".
        moved = [r[:] for r in _WATER_XYZ]
        moved[1][1] += 0.035
        _write_opt_result(results, "2026-12-05_10-00-00-000001", moved)
        assert self._find(_water()) is None

    def test_transition_state_result_counts(self, results):
        _write_opt_result(
            results,
            "2026-12-05_10-00-00-000001",
            _WATER_XYZ,
            calc_type="transition_state",
        )
        match = self._find(_water())
        assert match is not None and match["label"] == "Transition State"

    def test_single_point_result_does_not_count(self, results):
        _write_opt_result(
            results, "2026-12-05_10-00-00-000001", _WATER_XYZ, calc_type="single_point"
        )
        assert self._find(_water()) is None


class _Log:
    def __init__(self):
        self.text = ""

    def write(self, t):
        self.text += t


class TestSkipAtRunTime:
    def _rc(self, preopt=True):
        from quantui.app import _RunContext

        return _RunContext(
            ct="Frequency",
            mol=_water(),
            calc_mol=_water(),
            log=_Log(),
            method="RHF",
            basis="STO-3G",
            solvent=None,
            fmax=0.05,
            max_steps=100,
            preopt=preopt,
            sigma=None,
            ckpt=None,
            resume=False,
            required_single_point=lambda *a, **k: None,
        )

    def test_skips_and_says_so_in_the_log(self, app, tmp_path, monkeypatch):
        monkeypatch.setenv("QUANTUI_RESULTS_DIR", str(tmp_path))
        _write_opt_result(tmp_path, "2026-12-05_10-00-00-000001", _WATER_XYZ)
        rc = self._rc()
        app._run_skip_preopt_if_already_optimized(rc)
        assert rc.preopt is False
        assert rc.preopt_skipped and "RHF/STO-3G" in rc.preopt_skipped
        assert "skipped" in rc.log.text
        assert "already optimized at the same level" in rc.log.text

    def test_keeps_preopt_without_a_match(self, app, tmp_path, monkeypatch):
        monkeypatch.setenv("QUANTUI_RESULTS_DIR", str(tmp_path))
        rc = self._rc()
        app._run_skip_preopt_if_already_optimized(rc)
        assert rc.preopt is True
        assert rc.log.text == ""

    def test_does_nothing_when_unticked(self, app, tmp_path, monkeypatch):
        monkeypatch.setenv("QUANTUI_RESULTS_DIR", str(tmp_path))
        _write_opt_result(tmp_path, "2026-12-05_10-00-00-000001", _WATER_XYZ)
        rc = self._rc(preopt=False)
        app._run_skip_preopt_if_already_optimized(rc)
        assert rc.preopt_skipped is None


# ── UX-2 / UX-3: warnings ────────────────────────────────────────────────────


def _freq_result(max_force=None, n_imag=0, converged=True):
    freqs = [-300.0] * n_imag + [1600.0, 3600.0, 3800.0]
    return SimpleNamespace(
        converged=converged,
        n_iterations=6,
        energy_hartree=-74.96,
        homo_lumo_gap_ev=12.0,
        zpve_hartree=0.02,
        max_force_ev_per_ang=max_force,
        n_imaginary_modes=lambda: sum(1 for f in freqs if f < 0),
    )


class TestRunWarnings:
    def test_non_stationary_geometry_is_a_serious_warning(self):
        warns = collect_run_warnings(_freq_result(max_force=3.14))
        assert has_serious_warnings(warns)
        assert any("not a stationary point" in w.text for w in warns)

    def test_clean_result_has_no_warnings(self):
        assert collect_run_warnings(_freq_result(max_force=0.001)) == []

    def test_imaginary_modes_are_explained(self):
        warns = collect_run_warnings(_freq_result(max_force=0.001, n_imag=1))
        assert any("1 imaginary frequency" in w.text for w in warns)

    def test_krylov_lines_become_one_plain_sentence(self):
        log = (
            "WARN: Krylov solver reached subspace convergence but true residual "
            "|aop(x)-b| = 1e-3 > tol\n"
            "WARN: Krylov solver reached subspace convergence but true residual "
            "|aop(x)-b| = 2e-3 > tol\n"
        )
        warns = collect_run_warnings(_freq_result(max_force=0.001), log_text=log)
        assert len(warns) == 1
        assert "Raman activities" in warns[0].text
        assert "Krylov" not in warns[0].text
        assert warns[0].severity == SEVERITY_WARN

    def test_unknown_warning_lines_stay_verbatim_as_notes(self):
        warns = collect_run_warnings(
            _freq_result(max_force=0.001),
            log_text="UserWarning: Module polarizability is under testing\n",
        )
        assert [w.severity for w in warns] == [SEVERITY_NOTE]
        assert not has_serious_warnings(warns)

    def test_preopt_warning_is_carried(self):
        warns = collect_run_warnings(None, extra=["The optimization failed."])
        assert warns[0].text == "The optimization failed."

    def test_footer_says_completed_with_warnings(self):
        footer = format_log_footer(
            result=_freq_result(max_force=3.14),
            wall_time=2.0,
            cpu_time=2.0,
            success=True,
        )
        assert "completed with warnings" in footer
        assert "completed successfully" not in footer
        assert "not a stationary point" in footer

    def test_footer_still_says_success_for_a_clean_run(self):
        footer = format_log_footer(
            result=_freq_result(max_force=0.001),
            wall_time=2.0,
            cpu_time=2.0,
            success=True,
        )
        assert "completed successfully" in footer

    def test_footer_lines_stay_within_the_banner_width(self):
        footer = format_log_footer(
            result=_freq_result(max_force=3.14, n_imag=2),
            wall_time=2.0,
            cpu_time=2.0,
            success=True,
        )
        assert max(len(line) for line in footer.splitlines()) <= 80


class TestCompletionBanner:
    def test_green_without_warnings(self, app):
        from quantui.app_runflow import show_completion_banner

        show_completion_banner(app, "H2O  RHF/STO-3G", [])
        assert "Calculation complete" in app._completion_status_html.value
        assert "is-warning" not in app._completion_banner._dom_classes
        assert app._completion_note_html.layout.display == "none"
        assert app._go_results_btn.button_style == "success"

    def test_amber_with_a_serious_warning(self, app):
        from quantui.app_runflow import show_completion_banner

        warns = collect_run_warnings(_freq_result(max_force=3.14))
        show_completion_banner(app, "H2O  RHF/STO-3G", warns)
        assert "Completed with warnings" in app._completion_status_html.value
        assert "is-warning" in app._completion_banner._dom_classes
        assert "not a stationary point" in app._completion_note_html.value
        assert app._go_results_btn.button_style == "warning"
        # And back to green for the next clean run.
        show_completion_banner(app, "H2O  RHF/STO-3G", [])
        assert "is-warning" not in app._completion_banner._dom_classes

    def test_label_is_escaped(self, app):
        from quantui.app_runflow import show_completion_banner

        show_completion_banner(app, "<b>x</b>", [])
        assert "<b>x</b>" not in app._completion_mol_lbl.value


class TestConvergedColour:
    def test_converged_is_not_green_next_to_a_non_stationary_result(self):
        from quantui import theme as _theme
        from quantui.app_formatters import _converged_color

        assert _converged_color(True) == _theme.css.ACCENT_SUCCESS
        assert _converged_color(True, usable=False) == _theme.css.TEXT_HEADING
        assert _converged_color(False, usable=False) == _theme.css.ACCENT_ERROR_ALT


# ── UX-4: one status source ──────────────────────────────────────────────────


class TestStatusSource:
    def test_chip_is_html_not_a_button(self, app):
        assert isinstance(app._activity_btn, widgets.HTML)

    def test_chip_and_footer_agree_after_a_run_with_warnings(self, app):
        from quantui.app_workspace import footer_html, job_state, refresh_status

        app._last_run_warnings = collect_run_warnings(_freq_result(max_force=3.14))
        app.step_progress.complete(2)
        app.step_progress.complete(3)
        refresh_status(app)
        assert job_state(app) == ("warn", "Done — with warnings")
        assert "Done — with warnings" in app._activity_btn.value
        assert "Done — with warnings" in footer_html(app)

    def test_chip_says_done_not_idle_after_a_clean_run(self, app):
        from quantui.app_workspace import refresh_status

        app._last_run_warnings = []
        app.step_progress.complete(2)
        app.step_progress.complete(3)
        refresh_status(app)
        assert ">Done</span>" in app._activity_btn.value

    def test_chip_follows_the_run_flag(self, app):
        app.calc_type_dd.value = "Frequency"
        app._calc_running = True
        app._refresh_activity_indicator()
        assert "Running Frequency" in app._activity_btn.value


# ── UX-6 ─────────────────────────────────────────────────────────────────────


def test_run_status_line_can_wrap(app):
    from quantui.app import _APP_CSS

    assert "quantui-run-status" in app.run_status._dom_classes
    assert ".quantui-run-status" in _APP_CSS
