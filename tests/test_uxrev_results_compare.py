"""M-UXREV UXR.3: Results / Compare / plots (UI/UX review 2026-12-05).

- UX-15 Results tab empty state.
- UX-16 invalid XYZ: every bad line, error colour, wrapped; table in sync.
- UX-17 Compare empty state; Compare button only with two ticked.
- UX-18 Compare: any pair with mismatch warnings, ΔE in kJ/mol vs the first,
  short labels, themed Plotly chart (DEC-035 item 4).
- UX-19 energy-level diagram: responsive width, frontier window.
- UX-20 IR stick colour from the theme; axis padding; option wording.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from IPython.display import HTML

from quantui.app import QuantUIApp
from quantui.comparison import (
    CalcSummary,
    comparison_mismatches,
    comparison_table_html,
    relative_energies_kj,
    short_label,
    summary_from_saved_result,
    unique_short_labels,
)


@pytest.fixture
def app():
    return QuantUIApp()


# ── UX-15 ────────────────────────────────────────────────────────────────────


class TestResultsEmptyState:
    def test_shown_first_before_any_result(self, app):
        assert app.results_tab_panel.children[0] is app._results_empty_box
        assert app._results_empty_box.layout.display in (None, "")
        assert "No result yet" in app._results_empty_html.value

    def test_hidden_once_a_card_is_shown(self, app):
        app.result_output.append_display_data(HTML("<b>card</b>"))
        assert app._results_empty_box.layout.display == "none"

    def test_says_running_during_a_run(self, app):
        from quantui.app_builders import refresh_results_empty_state

        app._calc_running = True
        refresh_results_empty_state(app, has_card=False)
        assert app._results_empty_box.layout.display == ""
        assert "is running" in app._results_empty_html.value
        assert app._results_empty_calc_btn.layout.display == "none"

    def test_buttons_go_to_calculate_and_history(self, app):
        app.root_tab.selected_index = app._tab_index("results")
        app._results_empty_history_btn.click()
        assert app.root_tab.selected_index == app._tab_index("history")
        app._results_empty_calc_btn.click()
        assert app.root_tab.selected_index == app._tab_index("calculate")


# ── UX-16 ────────────────────────────────────────────────────────────────────

_BAD_XYZ = "3\nwater\nO 0 0 0\nH 0.0 0.76\nXx 0 0 1\n"


class TestXyzErrors:
    def test_every_bad_line_is_listed(self):
        from quantui.molecule import xyz_line_problems

        probs = xyz_line_problems(_BAD_XYZ)
        assert probs[0].startswith("Line 4: needs an element symbol and x, y, z")
        assert probs[1] == "Line 5: 'Xx' is not an element symbol"

    def test_capitalisation_hint(self):
        from quantui.molecule import xyz_line_problems

        assert "did you mean 'Cl'?" in xyz_line_problems("cl 0 0 0")[0]

    def test_count_mismatch_is_reported(self):
        from quantui.molecule import xyz_line_problems

        probs = xyz_line_problems("3\ntitle\nH 0 0 0\nH 0 0 0.74\n")
        assert probs == ["The count line says 3 atoms, but 2 atom lines were found"]

    def test_valid_text_has_no_problems(self):
        from quantui.molecule import xyz_line_problems

        assert xyz_line_problems("O 0 0 0\nH 0 0.76 0.59\nH 0 -0.76 0.59") == []

    def test_load_shows_a_wrapped_error_list_and_greys_the_table(self, app):
        app.xyz_area.value = _BAD_XYZ
        app._on_load_xyz(None)
        msg = app.xyz_msg.value
        assert "var(--q-accent-error)" in msg
        assert "2 problems" in msg
        assert "Line 4" in msg and "Line 5" in msg
        assert "&#x27;Xx&#x27; is not an element symbol" in msg
        assert "quantui-xyz-stale" in app.xyz_table_box._dom_classes
        assert "not updated" in app.xyz_table_note.value

    def test_many_problems_are_capped(self, app):
        app.xyz_area.value = "\n".join(f"Q{i} 0 0 0" for i in range(12))
        app._on_load_xyz(None)
        assert "and 4 more" in app.xyz_msg.value

    def test_successful_load_puts_the_molecule_in_the_table(self, app):
        app.xyz_area.value = _BAD_XYZ
        app._on_load_xyz(None)
        app.xyz_area.value = (
            "N 0 0 0\nH 0 0.94 0.38\nH 0.81 -0.47 0.38\nH -0.81 -0.47 0.38"
        )
        app._on_load_xyz(None)
        assert [r[0].value for r in app._xyz_table_rows] == ["N", "H", "H", "H"]
        assert "quantui-xyz-stale" not in app.xyz_table_box._dom_classes
        assert app.xyz_table_note.layout.display == "none"
        assert "Loaded H3N" in app.xyz_msg.value or "Loaded NH3" in app.xyz_msg.value


# ── UX-17 / UX-18 ────────────────────────────────────────────────────────────


def _saved(tmp: Path, name: str, **data) -> Path:
    d = tmp / name
    d.mkdir()
    base = {
        "calc_type": "single_point",
        "formula": "H2O",
        "method": "RHF",
        "basis": "STO-3G",
        "energy_hartree": -74.96,
        "homo_lumo_gap_ev": 12.0,
        "converged": True,
        "n_iterations": 6,
        "timestamp": name,
    }
    base.update(data)
    (d / "result.json").write_text(json.dumps(base))
    return d


class TestCompareControls:
    def test_empty_state_without_saved_results(self, app, tmp_path, monkeypatch):
        monkeypatch.setenv("QUANTUI_RESULTS_DIR", str(tmp_path))
        app._populate_compare_list()
        assert app._compare_empty_html.layout.display == ""
        assert "No saved calculations yet" in app._compare_empty_html.value
        assert app.compare_select.layout.display == "none"
        assert app.compare_btn.layout.display == "none"

    def test_compare_button_needs_two_ticks(self, app, tmp_path, monkeypatch):
        monkeypatch.setenv("QUANTUI_RESULTS_DIR", str(tmp_path))
        a = _saved(tmp_path, "2026-12-05_20-54-01-692705")
        b = _saved(tmp_path, "2026-12-05_20-55-01-692705", basis="3-21G")
        app._populate_compare_list()
        assert app._compare_empty_html.layout.display == "none"
        assert app.compare_btn.layout.display == "none"
        assert app._compare_hint_html.layout.display == ""
        app.compare_select.value = (str(a),)
        assert app.compare_btn.layout.display == "none"
        app.compare_select.value = (str(a), str(b))
        assert app.compare_btn.layout.display == ""
        assert app._compare_hint_html.layout.display == "none"


class TestCompareContent:
    def test_short_labels_not_folder_ids(self):
        s = summary_from_saved_result(
            {
                "formula": "H2O",
                "method": "RHF",
                "basis": "3-21G",
                "timestamp": "2026-12-05_20-54-01-692705",
            }
        )
        assert s.label == "H2O · RHF/3-21G · 20:54"
        assert "692705" not in s.label

    def test_repeats_get_the_date(self):
        s = [
            CalcSummary("x", "H2O", "RHF", "STO-3G", timestamp="2026-12-05_20-54-01-1"),
            CalcSummary("y", "H2O", "RHF", "STO-3G", timestamp="2026-12-06_20-54-01-1"),
        ]
        assert unique_short_labels(s) == [
            "H2O · RHF/STO-3G · 2026-12-05 20:54",
            "H2O · RHF/STO-3G · 2026-12-06 20:54",
        ]

    def test_same_day_repeats_get_seconds_then_a_counter(self):
        s = [
            CalcSummary("x", "H2O", "RHF", "STO-3G", timestamp="2026-12-05_20-54-01-1"),
            CalcSummary("y", "H2O", "RHF", "STO-3G", timestamp="2026-12-05_20-54-40-1"),
            CalcSummary("z", "H2O", "RHF", "STO-3G", timestamp="2026-12-05_20-54-40-2"),
            CalcSummary("w", "H2O", "RHF", "3-21G", timestamp="2026-12-05_20-54-40-3"),
        ]
        assert unique_short_labels(s) == [
            "H2O · RHF/STO-3G · 20:54:01",
            "H2O · RHF/STO-3G · 20:54:40 (1)",
            "H2O · RHF/STO-3G · 20:54:40 (2)",
            "H2O · RHF/3-21G · 20:54",
        ]

    def test_delta_e_in_kj_mol_vs_the_first(self):
        s = [
            CalcSummary("a", "H2O", "RHF", "STO-3G", energy_hartree=-75.0),
            CalcSummary("b", "H2O", "RHF", "STO-3G", energy_hartree=-75.001),
        ]
        rel = relative_energies_kj(s)
        assert rel[0] == 0.0
        assert rel[1] == pytest.approx(-2.6255, abs=1e-3)
        html = comparison_table_html(s, reference_index=0)
        assert "ΔE (kJ/mol)" in html
        assert "0 (reference)" in html
        assert "-2.63" in html

    def test_no_delta_column_without_a_reference(self):
        s = [CalcSummary("a", "H2O", "RHF", "STO-3G", energy_hartree=-75.0)]
        assert "ΔE" not in comparison_table_html(s)

    def test_mismatch_warnings(self):
        same = [
            CalcSummary("a", "H2O", "RHF", "STO-3G"),
            CalcSummary("b", "H2O", "RHF", "STO-3G"),
        ]
        assert comparison_mismatches(same) == []
        basis = [same[0], CalcSummary("b", "H2O", "RHF", "3-21G")]
        (msg,) = comparison_mismatches(basis)
        assert "Different levels of theory" in msg and "RHF/3-21G" in msg
        mol = [same[0], CalcSummary("b", "CH4", "RHF", "STO-3G")]
        (msg,) = comparison_mismatches(mol)
        assert "Different molecules" in msg

    def test_compare_view(self, app, tmp_path, monkeypatch):
        shown: list = []
        monkeypatch.setattr(
            "quantui.app_runflow.display", lambda *a, **k: shown.extend(a)
        )
        monkeypatch.setenv("QUANTUI_RESULTS_DIR", str(tmp_path))
        a = _saved(tmp_path, "2026-12-05_20-54-01-692705", energy_hartree=-74.96)
        b = _saved(
            tmp_path,
            "2026-12-05_20-55-01-692705",
            basis="3-21G",
            energy_hartree=-75.58,
        )
        app._populate_compare_list()
        app.compare_select.value = (str(a), str(b))
        app._on_compare(None)
        html = "\n".join(str(getattr(o, "data", "")) for o in shown)
        assert "not directly comparable" in html
        assert "Different levels of theory" in html
        assert "ΔE (kJ/mol)" in html
        assert "2026-12-05_20-54-01-692705" not in html  # no raw folder IDs
        assert "quantui-compare-chart" in html

    def test_chart_uses_theme_colours(self, app):
        from quantui import theme as _theme
        from quantui.app_runflow import _comparison_chart_html
        from quantui.comparison import plot_comparison_plotly

        s = [
            CalcSummary(
                "H2O · RHF/STO-3G", "H2O", "RHF", "STO-3G", energy_hartree=-75.0
            ),
            CalcSummary("H2O · RHF/3-21G", "H2O", "RHF", "3-21G", energy_hartree=-75.5),
        ]
        pal = _theme.get_palette(app.theme_btn.value)
        fig = plot_comparison_plotly(s, bar_color=pal.accent_info)
        assert fig.data[0].marker.color == pal.accent_info
        assert list(fig.data[0].x) == ["H2O · RHF/STO-3G", "H2O · RHF/3-21G"]
        assert fig.data[0].y[1] == pytest.approx(-0.5 * 2625.4996394799)
        html = _comparison_chart_html(s, app=app)
        assert pal.accent_info in html
        assert "<img" not in html  # not a matplotlib PNG any more


def test_short_label_without_timestamp():
    assert short_label("H2", "RHF", "STO-3G") == "H2 · RHF/STO-3G"


# ── UX-19 ────────────────────────────────────────────────────────────────────


def _water_321g():
    from quantui.orbital_visualization import orbital_info_from_arrays

    # Hartree: core, valence, HOMO, then virtuals up to +3.5 Ha (~95 eV).
    return orbital_info_from_arrays(
        np.array([-20.4, -1.35, -0.71, -0.56, -0.50, 0.21, 0.30, 1.0, 2.0, 3.5]),
        np.array([2, 2, 2, 2, 2, 0, 0, 0, 0, 0]),
        formula="H2O",
    )


class TestEnergyDiagram:
    def test_frontier_window_frames_homo_and_lumo(self):
        pytest.importorskip("plotly")
        from quantui.orbital_visualization import plot_orbital_diagram_plotly

        info = _water_321g()
        fig = plot_orbital_diagram_plotly(
            info, show_core=False, frontier_window_ev=15.0, width=None
        )
        lo, hi = fig.layout.yaxis.range
        assert lo >= info.homo_energy_ev - 15.0 - 1e-9
        assert hi <= info.lumo_energy_ev + 15.0 + 1e-9
        assert "beyond ±15 eV" in fig.layout.title.text
        assert fig.layout.width is None and fig.layout.autosize is True

    def test_levels_outside_a_hand_set_range_are_counted(self):
        pytest.importorskip("plotly")
        from quantui.orbital_visualization import plot_orbital_diagram_plotly

        fig = plot_orbital_diagram_plotly(
            _water_321g(), show_core=False, yrange=(-20.0, 20.0)
        )
        assert "outside the Y range" in fig.layout.title.text

    def test_library_default_is_unchanged(self):
        pytest.importorskip("plotly")
        from quantui.orbital_visualization import plot_orbital_diagram_plotly

        fig = plot_orbital_diagram_plotly(_water_321g(), show_core=False)
        assert fig.layout.width == 560
        assert fig.layout.yaxis.range[1] > 90  # every level shown

    def test_app_diagram_is_responsive_and_framed(self):
        from types import SimpleNamespace

        r = SimpleNamespace(
            mo_energy_hartree=np.array(
                [-20.4, -1.35, -0.71, -0.56, -0.50, 0.21, 0.30, 1.0, 2.0, 3.5]
            ),
            mo_occ=np.array([2.0] * 5 + [0.0] * 5),
            formula="H2O",
        )
        app = QuantUIApp()
        app._show_orbital_diagram(r)
        fig = app._last_orb_fig
        assert fig.layout.width is None
        assert app._orb_ymax_input.value < 40  # not +95 eV
        payload = "".join(
            o.get("data", {}).get("text/html", "")
            for o in app._orb_diagram_html.outputs
        )
        assert "max-width:900px" in payload


# ── UX-20 ────────────────────────────────────────────────────────────────────


class TestIrPlot:
    def test_colour_parameter_is_used(self):
        from quantui.ir_plot import plot_ir_spectrum

        fig = plot_ir_spectrum([1600.0, 3700.0], [10.0, 20.0], color="#60a5fa")
        assert all(
            (getattr(t, "line", None) is None or t.line.color in (None, "#60a5fa"))
            for t in fig.data
        )
        assert fig.data[0].line.color == "#60a5fa"

    def test_high_peak_is_padded_from_the_frame(self):
        from quantui.ir_plot import plot_ir_spectrum

        fig = plot_ir_spectrum([1785.6, 4486.7, 4788.3], [1.0, 1.0, 1.0])
        lo, hi = fig.layout.xaxis.range
        assert hi - 4788.3 >= 0.035 * (hi - lo)

    def test_app_uses_the_theme_accent_and_neutral_axis_wording(self, app):
        from types import SimpleNamespace

        from quantui import theme as _theme

        labels = [lbl for lbl, _ in app._ir_axis_dd.options]
        assert labels == ["High → low wavenumber", "Low → high wavenumber"]
        r = SimpleNamespace(
            frequencies_cm1=[1600.0, 3700.0, 3800.0],
            ir_intensities=[50.0, 5.0, 20.0],
            formula="H2O",
        )
        app._show_ir_spectrum(r)
        accent = _theme.get_palette(app.theme_btn.value).accent_info
        assert app._last_ir_fig.data[0].line.color == accent
