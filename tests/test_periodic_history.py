"""Crystal runs in History, Analysis and Compare (M-QE, QE.7b)."""

from __future__ import annotations

import json
import sys

import pytest

pytest.importorskip("ase")

from quantui.periodic.history import (  # noqa: E402
    CRYSTAL_CALC_TYPE,
    comparison_table_html,
    history_view,
    is_periodic_data,
    list_periodic_results,
    load_periodic,
    periodic_card_html,
    periodic_timestamp,
    plot_dos_overlay,
    save_periodic_result,
)
from tests.periodic_fakes import write_fake_pseudos, write_fake_pw  # noqa: E402


@pytest.fixture
def fake_qe(tmp_path, monkeypatch):
    if sys.platform == "win32":
        pytest.skip("the fake pw.x is a shebang script; QE runs on Linux/macOS/WSL")
    bin_dir = tmp_path / "bin"
    write_fake_pw(bin_dir)
    pp = write_fake_pseudos(tmp_path / "pp", ["Si", "Na", "Cl", "Fe", "Al"])
    monkeypatch.setenv("PATH", str(bin_dir))
    monkeypatch.delenv("QUANTUI_PW_COMMAND", raising=False)
    monkeypatch.delenv("QUANTUI_DISABLE_QE", raising=False)
    monkeypatch.setenv("QUANTUI_PSEUDO_DIR", str(pp))
    monkeypatch.setenv("QUANTUI_RESULTS_DIR", str(tmp_path / "results"))
    return tmp_path


def _run(fake_qe, key="Si", calc="bands_dos", name=None):
    from quantui.periodic import build_crystal, run_qe

    folder = (
        fake_qe
        / "results"
        / "crystals"
        / (name or f"2026-12-24_10-00-00-000000_{key}_{calc}")
    )
    return run_qe(
        build_crystal(key), calc, workdir=str(folder), kspacing=0.3, dos_kspacing=0.2
    )


class TestHistoryModule:
    def test_list_and_view(self, fake_qe):
        r = _run(fake_qe)
        dirs = list_periodic_results()
        assert [str(d) for d in dirs] == [r.workdir]
        data = json.loads((dirs[0] / "result.json").read_text())
        assert is_periodic_data(data)
        assert not is_periodic_data({"formula": "H2O", "calc_type": "single_point"})
        view = history_view(data, dirs[0])
        assert view["calc_type"] == CRYSTAL_CALC_TYPE
        assert view["periodic_calc_type"] == "bands_dos"
        assert view["basis"].startswith("SSSP")
        assert view["badge"] == "Crystal · Bands+DOS"
        assert view["timestamp"] == data["timestamp"] != ""

    def test_timestamp_fallbacks(self, tmp_path):
        d = tmp_path / "2026-01-02_03-04-05-123456_Si_dos"
        d.mkdir()
        assert periodic_timestamp({}, d) == "2026-01-02_03-04-05-123456"
        other = tmp_path / "odd"
        other.mkdir()
        (other / "result.json").write_text("{}")
        assert periodic_timestamp({}, other)[:4].isdigit()
        assert periodic_timestamp({"timestamp": "X"}, d) == "X"

    def test_card(self, fake_qe):
        r = _run(fake_qe)
        html = periodic_card_html(r.to_dict(), r.workdir)
        assert "Crystal: band structure + DOS" in html
        assert "Band gap" in html and "eV/atom" in html
        assert "a, b, c =" in html

    def test_card_via_format_past_result(self, fake_qe):
        from quantui.app_formatters import format_past_result

        r = _run(fake_qe, calc="single_point")
        html = format_past_result(r.to_dict())
        assert "Crystal: energy (SCF)" in html

    def test_comparison_and_overlay(self, fake_qe):
        a = _run(fake_qe, "Si", "dos", name="2026-12-24_10-00-00-000001_Si_dos")
        b = _run(fake_qe, "Al", "dos", name="2026-12-24_10-00-00-000002_Al_dos")
        table = comparison_table_html([a, b], ["Si", "Al"])
        assert "E / atom" in table and "Si" in table and "Al" in table
        fig = plot_dos_overlay([a, b], ["Si", "Al"])
        assert [t.name for t in fig.data] == ["Si", "Al"]

    def test_overlay_needs_a_dos(self, fake_qe):
        r = _run(fake_qe, calc="single_point")
        with pytest.raises(ValueError):
            plot_dos_overlay([r])

    def test_save_periodic_result(self, fake_qe, tmp_path):
        r = _run(fake_qe, calc="dos")
        saved = save_periodic_result(
            r.to_dict(),
            r.workdir,
            results_dir=tmp_path / "other",
            extras={"execution_backend": "slurm", "slurm": {"job_id": "42"}},
        )
        assert saved.parent == tmp_path / "other" / "crystals"
        assert (saved / "scf.out").is_file() and (saved / "nscf.xml").is_file()
        back = load_periodic(saved)
        assert back.workdir == str(saved)
        assert back.energy_hartree == r.energy_hartree
        assert "SLURM batch job 42" in periodic_card_html(
            json.loads((saved / "result.json").read_text()), saved
        )


class TestApp:
    def test_history_lists_crystal_runs(self, fake_qe):
        from quantui.app import QuantUIApp

        r = _run(fake_qe)
        app = QuantUIApp()
        entries = app._history_entries
        crystal = [e for e in entries if e["calc_type"] == "crystal"]
        assert crystal and crystal[0]["path"] == r.workdir
        assert "Crystal · Bands+DOS" in crystal[0]["label"]
        # the facet chip filters to crystals
        from quantui.app_history import HISTORY_CALC_TYPE_FACETS

        assert ("Crystal", "crystal") in HISTORY_CALC_TYPE_FACETS
        opts = [v for _l, v in app.compare_select.options]
        assert r.workdir in opts

    def test_view_results_and_analysis(self, fake_qe):
        from pathlib import Path

        from quantui.app import QuantUIApp
        from quantui.results_storage import load_result

        r = _run(fake_qe)
        app = QuantUIApp()
        d = Path(r.workdir)
        app._history_load_results(load_result(d), d)
        assert app.root_tab.selected_index == app._tab_index("results")
        assert "Bands & DOS" in app._ana_available
        assert "plotly" in app._bands_fig.value.lower()
        assert "Band gap" in app._bands_summary.value
        assert app._bands_cell.value
        app._history_load_analysis(d)
        assert app.root_tab.selected_index == app._tab_index("analysis")
        assert app._ana_active == "Bands & DOS" or "Bands & DOS" in app._ana_available

    def test_energy_only_panel(self, fake_qe):
        from pathlib import Path

        from quantui.app import QuantUIApp

        r = _run(fake_qe, calc="single_point")
        app = QuantUIApp()
        app._history_load_analysis(Path(r.workdir))
        assert "Bands & DOS" in app._ana_available
        assert "Energy-only run" in app._bands_fig.value

    def test_molecular_panel_registry_untouched(self):
        from quantui.app import QuantUIApp

        assert QuantUIApp._PANEL_REGISTRY["crystal"] == [
            ("Bands & DOS", "_pop_bands_dos", True)
        ]
        assert any(n == "Bands & DOS" for n, _a, _w in QuantUIApp._PANEL_META)

    def test_compare_crystals(self, fake_qe, monkeypatch):
        import quantui.app_runflow as rf
        from quantui.app import QuantUIApp

        a = _run(fake_qe, "Si", "dos", name="2026-12-24_10-00-00-000001_Si_dos")
        b = _run(fake_qe, "Al", "dos", name="2026-12-24_10-00-00-000002_Al_dos")
        app = QuantUIApp()
        app._populate_compare_list()
        html = rf._crystal_comparison_html(app, [a.workdir, b.workdir])
        assert "Crystal runs (2)" in html and "DOS overlay" in html
        seen = []
        real = rf._crystal_comparison_html
        monkeypatch.setattr(
            rf,
            "_crystal_comparison_html",
            lambda app_, dirs, mixed=False: seen.append((dirs, mixed))
            or real(app_, dirs, mixed=mixed),
        )
        app.compare_select.value = (a.workdir, b.workdir)
        app._on_compare(None)
        assert len(seen) == 1 and len(seen[0][0]) == 2 and seen[0][1] is False

    def test_live_run_reaches_history_and_analysis(self, fake_qe):
        from quantui.app import QuantUIApp

        app = QuantUIApp()
        tab = app._periodic
        tab.kpoint_dd.value = "Quick"
        tab.start_run(wait=True)
        assert any(e["calc_type"] == "crystal" for e in app._history_entries)
        assert "Bands & DOS" in app._ana_available
