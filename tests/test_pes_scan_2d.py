"""2-D relaxed PES scan: core, plot, batch worker, CLI options and the app."""

from __future__ import annotations

import io
import json
import math
import sys

import pytest

from quantui.molecule import Molecule
from quantui.pes_scan_2d import (
    MAX_2D_GRID_POINTS,
    PESScan2DResult,
    ScanAxis,
    coordinate_deviation,
    pes_scan_2d_from_spectra,
    scan_2d_problems,
    scan_axes_from_options,
    snake_order,
)

try:
    import pyscf  # noqa: F401

    _HAVE_PYSCF = sys.platform != "win32"
except ImportError:
    _HAVE_PYSCF = False

needs_pyscf = pytest.mark.skipif(not _HAVE_PYSCF, reason="PySCF not available")


def _water() -> Molecule:
    return Molecule(
        ["O", "H", "H"],
        [[0.0, 0.0, 0.1173], [0.0, 0.7572, -0.4692], [0.0, -0.7572, -0.4692]],
    )


def _bond(steps=3):
    return ScanAxis("bond", [0, 1], 0.9, 1.1, steps)


def _angle(steps=3):
    return ScanAxis("angle", [1, 0, 2], 95.0, 115.0, steps)


def _fake_result(grid=None) -> PESScan2DResult:
    a1, a2 = _bond(2), _angle(3)
    grid = grid or [[-1.0, -1.2, -1.1], [-0.9, float("nan"), -1.05]]
    mol = _water()
    return PESScan2DResult(
        formula="H2O",
        method="RHF",
        basis="STO-3G",
        axis1=a1,
        axis2=a2,
        values1=a1.values,
        values2=a2.values,
        energies_grid=grid,
        coordinates_list=[mol] * 6,
        converged_all=False,
        measured=[[0.9, 95.0]] * 6,
    )


# ── Set-up rules ─────────────────────────────────────────────────────────────


class TestScanAxisAndProblems:
    def test_values_linear_and_round_trip(self):
        a = _angle(5)
        assert a.values == pytest.approx([95, 100, 105, 110, 115])
        assert ScanAxis.from_dict(a.to_dict()) == a
        assert a.label == "Angle 2–1–3 / °" and a.unit == "°"
        assert _bond().label == "Bond 1–2 / Å"

    def test_valid_setup_has_no_problems(self):
        assert scan_2d_problems(3, _bond(), _angle()) == []

    def test_grid_cap(self):
        problems = scan_2d_problems(3, _bond(21), _angle(20))
        assert any(str(MAX_2D_GRID_POINTS) in p and "420" in p for p in problems)
        assert scan_2d_problems(3, _bond(20), _angle(20)) == []

    def test_same_coordinate_twice_refused(self):
        b = ScanAxis("bond", [1, 0], 0.8, 1.2, 3)
        assert any("same" in p for p in scan_2d_problems(3, _bond(), b))

    def test_bad_atoms_and_ranges(self):
        assert scan_2d_problems(3, _bond(), ScanAxis("angle", [1, 0], 90, 100, 3))
        assert scan_2d_problems(3, _bond(), ScanAxis("angle", [1, 0, 5], 90, 100, 3))
        assert scan_2d_problems(3, _bond(), ScanAxis("angle", [1, 0, 2], 90, 185, 3))
        assert scan_2d_problems(3, ScanAxis("bond", [0, 1], -1, 1, 3), _angle())
        assert scan_2d_problems(3, _bond(), ScanAxis("angle", [1, 0, 2], 90, 90, 3))

    def test_angles_compared_on_the_circle(self):
        assert coordinate_deviation("dihedral", -170.0, 190.0) == pytest.approx(0.0)
        assert coordinate_deviation("bond", 1.0, 1.2) == pytest.approx(0.2)


class TestSnakeOrder:
    @pytest.mark.parametrize("n1,n2", [(2, 2), (3, 4), (5, 1), (1, 3)])
    def test_visits_every_point_once_through_neighbours(self, n1, n2):
        order = snake_order(n1, n2)
        assert sorted(order) == [(i, j) for i in range(n1) for j in range(n2)]
        for (i0, j0), (i1, j1) in zip(order, order[1:]):
            assert abs(i0 - i1) + abs(j0 - j1) == 1

    def test_every_other_row_reversed(self):
        assert snake_order(2, 3) == [(0, 0), (0, 1), (0, 2), (1, 2), (1, 1), (1, 0)]


# ── Result object ────────────────────────────────────────────────────────────


class TestResult:
    def test_flat_order_min_and_labels(self):
        r = _fake_result()
        assert r.energies_hartree[1] == -1.2  # point i * n2 + j
        assert r.energy_hartree == pytest.approx(-1.2)
        assert r.min_grid_index == (0, 1)
        assert r.point_label(1) == "Bond 1–2 = 0.9000 Å, Angle 2–1–3 = 105.0000 °"
        assert r.energies_relative_kcal_grid[0][1] == pytest.approx(0.0)
        assert math.isnan(r.energies_relative_kcal_grid[1][1])
        assert "2-D PES Scan Results" in r.summary()

    def test_spectra_json_safe_and_round_trip(self):
        r = _fake_result()
        block = r.to_spectra()
        assert block["dimensions"] == 2
        assert block["energies_hartree_grid"][1][1] is None
        assert block["energies_hartree"][4] is None
        text = json.dumps(block, allow_nan=False)  # no NaN in the file
        back = pes_scan_2d_from_spectra(json.loads(text), formula="H2O")
        assert back.values2 == pytest.approx(r.values2)
        assert back.min_grid_index == (0, 1)
        assert math.isnan(back.energies_grid[1][1])

    def test_csv_one_row_per_point(self):
        lines = _fake_result().to_csv().strip().splitlines()
        assert lines[1].startswith("Bond 1–2 (Å),Angle 2–1–3 (°),energy (Hartree)")
        assert len(lines) == 2 + 6
        assert lines[2 + 4] == "1.100000,105.000000,,"  # failed point: blank E

    def test_result_card(self):
        from quantui.app_formatters import format_pes_scan_result

        html = format_pes_scan_result(_fake_result())
        assert "2-D PES Scan" in html and "2 × 3" in html
        assert "1 failed point" in html


class TestPlot:
    def test_contour_markers_star_and_failed(self):
        from quantui.pes_scan_2d_plot import build_pes_2d_figure, click_link_js

        fig = build_pes_2d_figure(_fake_result())
        kinds = [t.type for t in fig.data]
        assert kinds[0] == "contour"
        names = [t.name for t in fig.data]
        assert {"Grid points", "Minimum", "Failed"} <= set(names)
        pts = fig.data[names.index("Grid points")]
        assert list(pts.customdata) == [0, 1, 2, 3, 5]
        star = fig.data[names.index("Minimum")]
        assert list(star.customdata) == [1]
        # z is [row = coordinate 2][column = coordinate 1]
        assert len(fig.data[0].z) == 3 and len(fig.data[0].z[0]) == 2
        assert fig.layout.xaxis.title.text == "Bond 1–2 / Å"
        js = click_link_js("quantui-pes-plot", 3)
        assert "quantui-pes-plot" in js and "var N2=3" in js


# ── Batch options and estimates ──────────────────────────────────────────────


def _request(options):
    from quantui.backends.base import CalculationRequest

    return CalculationRequest(
        request_id="t2d",
        calc_type="pes_scan",
        method="RHF",
        basis="STO-3G",
        charge=0,
        multiplicity=1,
        molecule={
            "atoms": ["O", "H", "H"],
            "coordinates": _water().coordinates,
            "charge": 0,
            "multiplicity": 1,
        },
        options=options,
    )


_OPTS = {
    "scan_type": "bond",
    "atom_indices": [0, 1],
    "start": 0.9,
    "stop": 1.1,
    "steps": 2,
    "scan2_type": "angle",
    "scan2_atom_indices": [1, 0, 2],
    "scan2_start": 95.0,
    "scan2_stop": 115.0,
    "scan2_steps": 2,
}


class TestBatchOptions:
    def test_axes_from_options(self):
        a1, a2 = scan_axes_from_options(_OPTS)
        assert a1 == ScanAxis("bond", [0, 1], 0.9, 1.1, 2)
        assert a2 == ScanAxis("angle", [1, 0, 2], 95.0, 115.0, 2)

    def test_scan2_keys_are_known(self):
        from quantui.backends.batch_input import check_options, check_scan_2d

        req = _request(dict(_OPTS))
        assert check_options(req) == []
        check_scan_2d(req)  # no error

    def test_grid_over_cap_refused_before_queueing(self):
        from quantui.backends.batch_input import BatchInputError, check_scan_2d

        with pytest.raises(BatchInputError, match="limit is 400"):
            check_scan_2d(_request({**_OPTS, "steps": 30, "scan2_steps": 30}))
        with pytest.raises(BatchInputError, match="linear"):
            check_scan_2d(_request({**_OPTS, "grid": "log"}))

    def test_one_d_request_untouched(self):
        from quantui.backends.batch_input import check_scan_2d

        opts = {k: v for k, v in _OPTS.items() if not k.startswith("scan2_")}
        check_scan_2d(_request(opts))  # 1-D: nothing to check here

    def test_walltime_grows_with_grid(self):
        from quantui.backends.slurm_utils import estimate_slurm_resources

        one_d = estimate_slurm_resources(
            _request({**_OPTS, "steps": 10, "scan2_type": ""})
        )
        two_d = estimate_slurm_resources(
            _request({**_OPTS, "steps": 10, "scan2_steps": 10})
        )
        assert two_d["walltime"] != one_d["walltime"]


# ── Real runs (RHF/STO-3G water, seconds) ─────────────────────────────────────


@needs_pyscf
class TestRun:
    def test_grid_constrained_and_checkpoint_resume(self):
        from quantui.checkpoint import CalcIdentity, Checkpoint
        from quantui.pes_scan_2d import run_pes_scan_2d

        identity = CalcIdentity.from_molecule(
            _water(),
            calc_type="pes_scan",
            method="RHF",
            basis="STO-3G",
            extra=("2d-test",),
        )
        ckpt = Checkpoint(identity)
        ckpt.begin()
        r = run_pes_scan_2d(
            _water(),
            "RHF",
            "STO-3G",
            _bond(2),
            _angle(2),
            progress_stream=io.StringIO(),
            checkpoint=ckpt,
        )
        assert r.converged_all
        assert len(r.coordinates_list) == 4
        for k, (m1, m2) in enumerate(r.measured):
            i, j = divmod(k, 2)
            assert m1 == pytest.approx(r.values1[i], abs=1e-6)
            assert m2 == pytest.approx(r.values2[j], abs=1e-4)
        assert len(ckpt.completed_points()) == 4

        log = io.StringIO()
        again = run_pes_scan_2d(
            _water(),
            "RHF",
            "STO-3G",
            _bond(2),
            _angle(2),
            progress_stream=log,
            checkpoint=ckpt,
            resume=True,
        )
        assert log.getvalue().count("reused from checkpoint") == 4
        assert again.energies_hartree == pytest.approx(r.energies_hartree)

    def test_worker_writes_grid_and_trajectory(self, tmp_path, monkeypatch):
        from quantui.backends.worker import run_worker_request

        for key in ("RESULTS", "JOBS", "STAGING"):
            monkeypatch.setenv(f"QUANTUI_{key}_DIR", str(tmp_path / key.lower()))
        monkeypatch.setenv("QUANTUI_SETTINGS_PATH", str(tmp_path / "s.json"))
        job = tmp_path / "job"
        job.mkdir()
        req = _request(dict(_OPTS)).to_dict()
        req["options"]["preopt_before_run"] = False
        (job / "request.json").write_text(json.dumps(req))
        res = run_worker_request(job / "request.json")
        assert res.status == "success", res.error
        data = json.loads((job / "result.json").read_text())
        block = data["spectra"]["pes_scan"]
        assert block["dimensions"] == 2
        assert len(block["energies_hartree_grid"]) == 2
        traj = json.loads((job / data["trajectory_file"]).read_text())
        assert len(traj["steps"]) == 4


# ── App: Calculate-tab controls, run, History reload ─────────────────────────


@pytest.fixture
def app():
    from quantui.app import QuantUIApp

    a = QuantUIApp()
    a._set_molecule(_water())
    a.calc_type_dd.value = "PES Scan"
    return a


class TestApp:
    def test_second_coordinate_hidden_until_ticked(self, app):
        assert app._scan2_box.layout.display == "none"
        assert app._scan_2d_cb in app.calc_extra_opts.children
        app._scan_2d_cb.value = True
        assert app._scan2_box.layout.display == ""
        assert app._scan2_atoms_txt.value.strip()  # a default coordinate
        assert "Grid:" in app._scan2_info_html.value

    def test_validation_and_cap_message(self, app):
        from quantui.app_runflow import validate_pes_scan_before_run

        app._scan_2d_cb.value = True
        app._scan_type_dd.value = "Bond"
        app._scan_atom1.value, app._scan_atom2.value = 1, 2
        app._scan2_type_dd.value = "Angle"
        app._scan2_atoms_txt.value = "2 1 3"
        app._scan2_start.value, app._scan2_stop.value = 95.0, 115.0
        assert validate_pes_scan_before_run(app) == []
        app._scan_steps.value = 30
        app._scan2_steps.value = 20
        assert "over the limit" in app._scan2_info_html.value
        assert any("limit is 400" in p for p in validate_pes_scan_before_run(app))
        app._scan2_atoms_txt.value = "2 x 3"
        assert any("whole numbers" in p for p in validate_pes_scan_before_run(app))

    def test_batch_request_carries_coordinate_2(self, app):
        from quantui.backends.dispatch import build_calculation_request

        app._scan_2d_cb.value = True
        app._scan2_type_dd.value = "Angle"
        app._scan2_atoms_txt.value = "2, 1, 3"
        req = build_calculation_request(app)
        assert req.options["scan2_type"] == "angle"
        assert req.options["scan2_atom_indices"] == [1, 0, 2]
        assert req.options["grid"] == "linear"

    def test_checkpoint_identity_differs_from_1d(self, app):
        from quantui.app_runflow import checkpoint_identity

        one_d = checkpoint_identity(app).resume_key
        app._scan_2d_cb.value = True
        assert checkpoint_identity(app).resume_key != one_d

    def test_history_reload_shows_map(self, app, tmp_path):
        from quantui.results_storage import save_result, save_trajectory

        r = _fake_result()
        saved = save_result(
            r,
            results_dir=tmp_path,
            calc_type="pes_scan",
            spectra={"pes_scan": r.to_spectra()},
        )
        save_trajectory(saved, r.coordinates_list, r.energies_hartree)
        ctx = app._build_history_context(saved)
        app._apply_analysis_context(ctx)
        assert "PES Scan" in app._ana_available
        assert "Trajectory" in app._ana_available
        assert app._last_pes_result.dimensions == 2
        assert app._last_pes_fig.data[0].type == "contour"
        assert len(app._last_pes_result.coordinates_list) == 6

    @needs_pyscf
    def test_run_saves_and_reloads(self, app, tmp_path, monkeypatch):
        from quantui.results_storage import list_results, load_result

        monkeypatch.setenv("QUANTUI_RESULTS_DIR", str(tmp_path))
        app._scan_2d_cb.value = True
        app._freq_preopt_cb.value = False
        app._scan_type_dd.value = "Bond"
        app._scan_atom1.value, app._scan_atom2.value = 1, 2
        app._scan_start.value, app._scan_stop.value = 0.9, 1.1
        app._scan_steps.value = 2
        app._scan2_type_dd.value = "Angle"
        app._scan2_atoms_txt.value = "2 1 3"
        app._scan2_start.value, app._scan2_stop.value = 95.0, 115.0
        app._scan2_steps.value = 2
        app.method_dd.value = "RHF"
        app.basis_dd.value = "STO-3G"
        app._do_run()
        saved = list_results(tmp_path)
        assert saved
        data = load_result(saved[0])
        assert data["calc_type"] == "pes_scan"
        assert data["spectra"]["pes_scan"]["dimensions"] == 2
        assert app._last_pes_result.dimensions == 2
        app._deactivate_all_ana_panels()
        app._history_load_analysis(saved[0])
        assert "PES Scan" in app._ana_available
        assert app._last_pes_fig.data[0].type == "contour"
