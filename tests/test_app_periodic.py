"""Crystals tab (Quantum ESPRESSO): structure input, run, results, reload."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

pytest.importorskip("ase")

from quantui.app import QuantUIApp  # noqa: E402
from quantui.app_periodic import qe_status  # noqa: E402
from quantui.results_storage import list_results  # noqa: E402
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


@pytest.fixture
def no_qe(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.delenv("QUANTUI_PW_COMMAND", raising=False)
    monkeypatch.setenv("QUANTUI_RESULTS_DIR", str(tmp_path / "results"))
    return tmp_path


def _tab(app):
    assert app._periodic is not None
    return app._periodic


class TestTabPlacement:
    def test_crystals_tab_follows_calculate(self, no_qe):
        app = QuantUIApp()
        order = app._root_tab_order()
        assert order[:2] == ["calculate", "crystals"]
        assert app.root_tab.get_title(1) == "Crystals"
        assert app.root_tab.children[1] is app.periodic_tab_panel

    def test_not_in_viewer_mode(self, no_qe):
        app = QuantUIApp(viewer=True)
        assert "crystals" not in app._root_tab_order()


class TestWithoutQE:
    def test_status_explains_install(self, no_qe):
        ready, text = qe_status()
        assert not ready and "conda install -c conda-forge qe sssp" in text
        tab = _tab(QuantUIApp())
        assert not tab.ready
        assert tab.run_btn.disabled
        # The library still works: students can browse structures.
        assert tab.crystal is not None and "Silicon" in tab.structure_html.value

    def test_site_hint_replaces_conda_line(self, no_qe, monkeypatch):
        # The NCShare molecular image points to the QE image (DEC-040).
        monkeypatch.setenv(
            "QUANTUI_QE_HINT", "Start a new session and pick <quantui-qe.sif>."
        )
        ready, text = qe_status()
        assert not ready
        assert "conda install" not in text
        assert "pick &lt;quantui-qe.sif&gt;." in text  # escaped
        assert "crystal library" in text

    def test_mpi_defaults_to_one_without_qe(self, no_qe, monkeypatch):
        monkeypatch.setenv("SLURM_CPUS_PER_TASK", "4")
        assert _tab(QuantUIApp()).mpi_int.value == 1

    def test_disabled_by_env(self, no_qe, monkeypatch):
        monkeypatch.setenv("QUANTUI_DISABLE_QE", "1")
        assert qe_status()[0] is False

    def test_pseudos_missing(self, fake_qe, monkeypatch):
        monkeypatch.delenv("QUANTUI_PSEUDO_DIR")
        monkeypatch.setenv("HOME", str(fake_qe / "home"))
        monkeypatch.setenv("CONDA_PREFIX", str(fake_qe / "noconda"))
        ready, text = qe_status()
        if ready:  # pragma: no cover - a real SSSP install under sys.prefix
            pytest.skip("SSSP is installed in this environment")
        assert "no pseudopotentials" in text


class TestMpiDefault:
    def test_session_cores_with_mpirun(self, fake_qe, monkeypatch):
        mpirun = fake_qe / "bin" / "mpirun"
        mpirun.write_text("#!/bin/sh\nexit 0\n")
        mpirun.chmod(0o755)
        monkeypatch.setenv("SLURM_CPUS_PER_TASK", "3")
        tab = _tab(QuantUIApp())
        assert tab.mpi_int.value == 3 and tab.mpi_int.max == 3
        tab.mpi_int.value = 1  # the user can lower it
        assert tab.build_request().options["mpi_procs"] == 1

    def test_serial_without_mpirun(self, fake_qe, monkeypatch):
        monkeypatch.setenv("SLURM_CPUS_PER_TASK", "3")
        assert _tab(QuantUIApp()).mpi_int.value == 1


class TestStructureInput:
    def test_cell_view_waits_until_tab_is_opened(self, fake_qe):
        app = QuantUIApp()
        tab = _tab(app)
        assert tab.structure_view.value == ""
        app.root_tab.selected_index = app._tab_index("crystals")
        assert "plotly" in tab.structure_view.value.lower()

    def test_library_selection(self, fake_qe):
        tab = _tab(QuantUIApp())
        tab.on_shown()
        assert tab.ready and not tab.run_btn.disabled
        tab.library_dd.value = "NaCl"
        assert tab.crystal.get_reduced_formula() == "NaCl"
        assert "Sodium chloride" in tab.structure_html.value
        assert "SCF k-grid" in tab.setup_note.value
        assert "plotly" in tab.structure_view.value.lower()

    def test_magnetic_crystal_turns_on_spin(self, fake_qe):
        tab = _tab(QuantUIApp())
        tab.library_dd.value = "Fe"
        assert tab.spin_cb.value is True
        tab.library_dd.value = "Si"
        assert tab.spin_cb.value is False

    def test_upload_cif(self, fake_qe, tmp_path):
        import ase.io
        from ase.build import bulk

        path = tmp_path / "al.cif"
        ase.io.write(str(path), bulk("Al", "fcc", a=4.05, cubic=True), format="cif")
        tab = _tab(QuantUIApp())
        tab.source_tb.value = "upload"
        assert tab.library_dd.layout.display == "none"
        assert tab.load_file("al.cif", path.read_bytes())
        assert tab.crystal.n_atoms == 4 and tab.crystal.source == "al.cif"

    def test_upload_garbage_shows_error(self, fake_qe):
        tab = _tab(QuantUIApp())
        assert not tab.load_file("bad.cif", b"not a crystal")
        assert tab.crystal is None
        assert tab.run_btn.disabled
        assert "Could not read" in tab.structure_html.value

    def test_kpoint_preset_changes_grid(self, fake_qe):
        tab = _tab(QuantUIApp())
        tab.kpoint_dd.value = "Quick"
        quick = tab.setup_note.value
        tab.kpoint_dd.value = "Fine"
        assert quick != tab.setup_note.value

    def test_request(self, fake_qe):
        tab = _tab(QuantUIApp())
        tab.kpoint_dd.value = "Quick"
        tab.calc_dd.value = "dos"
        req = tab.build_request()
        assert req.calc_type == "dos" and req.basis == "SSSP-efficiency"
        assert req.options["kspacing"] == 0.30
        assert req.options["keep_scratch"] is False
        assert "cell" in req.molecule


class TestRun:
    def test_bands_dos_run(self, fake_qe):
        tab = _tab(QuantUIApp())
        tab.kpoint_dd.value = "Quick"
        tab.start_run(wait=True)
        assert "Done" in tab.run_status.value
        assert tab.result is not None and tab.result.bands is not None
        assert "Band gap" in tab.result_html.value
        assert "plotly" in tab.figure_html.value.lower()
        assert "JOB DONE" in tab.log.value
        assert not tab.run_btn.disabled and tab.stop_btn.disabled
        folder = fake_qe / "results" / "crystals"
        runs = list(folder.iterdir())
        assert len(runs) == 1 and (runs[0] / "result.json").is_file()
        assert not (runs[0] / "tmp").exists()  # scratch removed
        # Crystal runs stay out of the molecular History list.
        assert list_results(fake_qe / "results") == []
        assert tab.previous_dd.options[0][1] == str(runs[0])

    def test_energy_only_has_no_plot(self, fake_qe):
        tab = _tab(QuantUIApp())
        tab.calc_dd.value = "single_point"
        tab.start_run(wait=True)
        assert "energy-only run" in tab.figure_html.value

    def test_error_is_shown(self, fake_qe):
        write_fake_pw(fake_qe / "bin", mode="error")
        tab = _tab(QuantUIApp())
        tab.start_run(wait=True)
        assert "Error in routine readpp" in tab.run_status.value
        assert tab.result is None
        assert not tab.run_btn.disabled

    def test_reload_previous(self, fake_qe):
        tab = _tab(QuantUIApp())
        tab.kpoint_dd.value = "Quick"
        tab.start_run(wait=True)
        energy = tab.result.energy_hartree
        tab.result = None
        tab.figure_html.value = ""
        assert tab.load_selected()
        assert tab.result.energy_hartree == energy
        assert "plotly" in tab.figure_html.value.lower()

    def test_stop(self, fake_qe):
        import time

        write_fake_pw(fake_qe / "bin", mode="hang")
        tab = _tab(QuantUIApp())
        tab.start_run()
        time.sleep(0.5)
        tab.stop_run()
        for _ in range(100):
            if not tab._running:
                break
            time.sleep(0.1)
        assert not tab._running
        assert "Stopped" in tab.run_status.value
        # A stopped run has no result.json and is not in History: its folder
        # (inputs, logs, pw.x scratch) is not left behind.
        from quantui.config import PERIODIC_RESULTS_SUBDIR

        base = Path(tab.app._get_results_dir()) / PERIODIC_RESULTS_SUBDIR
        assert not base.exists() or not any(base.iterdir())

    def test_remove_unfinished_run_keeps_finished_ones(self, tmp_path):
        from quantui.app_periodic import _remove_unfinished_run

        done = tmp_path / "done"
        done.mkdir()
        (done / "result.json").write_text("{}")
        stopped = tmp_path / "stopped"
        (stopped / "tmp").mkdir(parents=True)
        (stopped / "scf.in").write_text("x")
        _remove_unfinished_run(str(done))
        _remove_unfinished_run(str(stopped))
        _remove_unfinished_run(None)
        _remove_unfinished_run(str(tmp_path / "missing"))
        assert (done / "result.json").exists()
        assert not stopped.exists()
