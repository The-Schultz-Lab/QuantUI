"""M-UXREV UXR.2: the run log after a run (UI/UX review 2026-12-05, UX-5).

Summary first, the full log one click away, the live log still streaming
during the run; internal lines hidden again; the placeholder never glued to
the first run's output (DEC-035 item 3).
"""

from __future__ import annotations

import pytest

from quantui.app import QuantUIApp, _friendly_log_text
from quantui.live_log import LiveLog, _bridge_js
from quantui.log_utils import RunWarning


class TestHiddenLines:
    def test_checkpoint_bookkeeping_is_hidden(self):
        text = (
            "[checkpoint] opened — /root/.quantui/checkpoints/abc\n"
            "[checkpoint] saved — status=complete\n"
            "[checkpoint] discarded\n"
            "E=1\n"
        )
        assert _friendly_log_text(text) == "E=1\n"

    def test_pyscf_machine_header_and_input_echo_are_hidden(self):
        text = (
            "System: uname_result(system='Linux', node='vm')  Threads 4\n"
            "Python 3.11.18 (main, Oct 26 2026, 15:28:55) [GCC 13.3.0]\n"
            "numpy 2.4.6  scipy 1.17.1  h5py 3.16.0\n"
            "Date: Sat Dec  5 21:47:54 2026\n"
            "PySCF version 2.15.1\n"
            "PySCF path  /opt/pyscf\n"
            "[CONFIG] conf_file None\n"
            "[INPUT] verbose = 4\n"
            "[INPUT]  1 H      0.000000000000   0.000000000000   0.0 AA\n"
            "nuclear repulsion = 0.715104339081081\n"
        )
        assert _friendly_log_text(text) == "nuclear repulsion = 0.715104339081081\n"

    def test_resumed_run_is_announced_without_the_path(self):
        text = (
            "[checkpoint] RESUMED from /root/.quantui/checkpoints/abc\n"
            "[checkpoint]   3 of 24 displacements banked\n"
        )
        shown = _friendly_log_text(text)
        assert "Resumed from a saved checkpoint" in shown
        assert "3 of 24 displacements banked" in shown
        assert "/root" not in shown and "[checkpoint]" not in shown

    def test_ordinary_lines_are_untouched(self):
        text = "converged SCF energy = -1.1\nPython is not mentioned here\n"
        assert _friendly_log_text(text) == text


class TestSummaryView:
    def test_live_log_by_default(self):
        lg = LiveLog(uid="t1")
        assert not lg.summary_showing
        assert lg.full_log_showing

    def test_show_summary_folds_the_full_log_away(self):
        lg = LiveLog(uid="t2")
        lg.set_text("HEADER\n")
        lg.append_stdout("scf output\n")
        lg.show_summary("<b>Calculation complete</b>")
        assert lg.summary_showing
        assert not lg.full_log_showing
        assert lg._full_toggle.layout.display == ""
        assert lg._full_toggle.description == "Show full log"
        assert "Calculation complete" in lg._summary.value
        # The full log is complete (pending text flushed) and repainted whole.
        assert lg.text == "HEADER\nscf output\n"
        assert 'data-qop="set"' in lg._mailbox.value
        assert "scf output" in lg._mailbox.value

    def test_toggle_opens_and_folds_the_full_log(self):
        lg = LiveLog(uid="t3")
        lg.set_text("x\n")
        lg.show_summary("s")
        lg.toggle_full_log()
        assert lg.full_log_showing
        assert lg._full_toggle.description == "Hide full log"
        lg.toggle_full_log()
        assert not lg.full_log_showing

    def test_toggle_button_click_works(self):
        lg = LiveLog(uid="t4")
        lg.set_text("x\n")
        lg.show_summary("s")
        lg._full_toggle.click()
        assert lg.full_log_showing

    def test_next_run_header_returns_to_the_live_view(self):
        lg = LiveLog(uid="t5")
        lg.set_text("run 1\n")
        lg.show_summary("s")
        lg.outputs = ({"output_type": "stream", "name": "stdout", "text": "run 2\n"},)
        assert not lg.summary_showing
        assert lg.full_log_showing
        assert lg._full_toggle.layout.display == "none"

    def test_clear_returns_to_the_placeholder(self):
        lg = LiveLog(uid="t6")
        lg.set_text("run\n")
        lg.show_summary("s")
        lg.clear_output()
        assert not lg.summary_showing
        assert lg.text == ""


class TestPlaceholderNotGlued:
    def test_placeholder_is_marked_in_the_initial_html(self):
        lg = LiveLog(uid="t7")
        assert 'data-qempty="1"' in lg._container.value

    def test_placeholder_set_carries_the_marker(self):
        lg = LiveLog(uid="t8")
        lg.set_text("x\n")
        assert "data-qempty" not in lg._mailbox.value
        lg.set_text("")
        assert 'data-qempty="1"' in lg._mailbox.value

    def test_bridge_clears_the_placeholder_before_the_first_append(self):
        js = _bridge_js("log", "mail")
        assert "data-qempty" in js
        # The append branch checks the marker before appending.
        append_at = js.index("box.appendChild(")
        check_at = js.rindex("getAttribute('data-qempty') === '1'", 0, append_at)
        assert check_at < append_at


class TestRunSummaryHtml:
    def test_done_with_warnings(self):
        from types import SimpleNamespace

        from quantui.app_runflow import run_summary_html

        result = SimpleNamespace(
            energy_hartree=-74.96, homo_lumo_gap_ev=12.0, converged=True
        )
        html = run_summary_html(
            status="done",
            label="H2O  RHF/STO-3G · Frequency",
            result=result,
            warnings=[RunWarning("Not a stationary point.")],
            elapsed_s=2.04,
        )
        assert "Completed with warnings" in html
        assert "-74.96000000 Ha" in html
        assert "Not a stationary point." in html
        assert "2.0 s" in html
        assert "Show full log" in html

    def test_failed_shows_the_error(self):
        from quantui.app_runflow import run_summary_html

        html = run_summary_html(status="failed", label="H2", detail="boom <x>")
        assert "Calculation failed" in html
        assert "boom &lt;x&gt;" in html

    def test_clean_run(self):
        from quantui.app_runflow import run_summary_html

        html = run_summary_html(status="done", label="H2", warnings=[])
        assert "Calculation complete" in html


def test_real_run_ends_on_the_summary(tmp_path, monkeypatch):
    pytest.importorskip("pyscf")
    from quantui.molecule import Molecule

    monkeypatch.setenv("QUANTUI_RESULTS_DIR", str(tmp_path))
    app = QuantUIApp()
    app._set_molecule(Molecule(atoms=["H", "H"], coordinates=[[0, 0, 0], [0, 0, 0.74]]))
    app.method_dd.value = "RHF"
    app.basis_dd.value = "STO-3G"
    app.calc_type_dd.value = "Single Point"
    app._do_run()
    assert app.run_output.summary_showing
    assert not app.run_output.full_log_showing
    summary = app.run_output._summary.value
    assert "Calculation complete" in summary
    assert "H2" in summary
    # The full log is still all there, minus the hidden internal lines.
    assert "converged SCF energy" in app.run_output.text
    assert "[checkpoint]" not in app.run_output.text
    assert "[INPUT]" not in app.run_output.text
