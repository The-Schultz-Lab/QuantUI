"""Crystal (Quantum ESPRESSO) batch jobs: quantui submit, worker, ingest (QE.9)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("ase")

from quantui.backends.base import CalculationRequest, is_periodic_request  # noqa: E402
from quantui.backends.batch_input import BatchInputError, load_request  # noqa: E402
from quantui.backends.periodic_batch import (  # noqa: E402
    is_crystal_input,
    request_from_crystal,
)
from tests.periodic_fakes import write_fake_pseudos, write_fake_pw  # noqa: E402


@pytest.fixture
def fake_qe(tmp_path, monkeypatch):
    if sys.platform == "win32":
        pytest.skip("the fake pw.x is a shebang script; QE runs on Linux/macOS/WSL")
    bin_dir = tmp_path / "bin"
    write_fake_pw(bin_dir)
    pp = write_fake_pseudos(tmp_path / "pp", ["Si", "Na", "Cl", "Fe", "Al"])
    monkeypatch.setenv("PATH", f"{bin_dir}:/usr/bin:/bin")
    monkeypatch.delenv("QUANTUI_PW_COMMAND", raising=False)
    monkeypatch.delenv("QUANTUI_DISABLE_QE", raising=False)
    monkeypatch.setenv("QUANTUI_PSEUDO_DIR", str(pp))
    monkeypatch.setenv("QUANTUI_RESULTS_DIR", str(tmp_path / "results"))
    return tmp_path


class TestInputs:
    @pytest.mark.parametrize(
        "name,expected",
        [
            ("library:Si", True),
            ("si.cif", True),
            ("POSCAR", True),
            ("x.extxyz", True),
            ("scf.pwi", True),
            ("water.xyz", False),
            ("req.json", False),
        ],
    )
    def test_is_crystal_input(self, name, expected):
        assert is_crystal_input(Path(name)) is expected

    def test_library_request(self):
        req, warnings = request_from_crystal(
            Path("library:Si"), calc_type="bands_dos", options={"kpoints": "quick"}
        )
        assert warnings == []
        assert is_periodic_request(req)
        assert req.method == "PBE" and req.basis == "SSSP-efficiency"
        assert req.molecule["label"] == "Si"
        assert req.options == {"kspacing": 0.30, "dos_kspacing": 0.15}

    def test_magnetic_library_crystal_is_spin_polarized(self):
        req, _ = request_from_crystal(Path("library:Fe"), calc_type="single_point")
        assert req.options["spin_polarized"] is True

    def test_cif_file(self, tmp_path):
        from quantui.periodic import build_crystal

        cif = tmp_path / "nacl.cif"
        build_crystal("NaCl").to_ase().write(str(cif))
        req, _ = load_request(cif, calc_type="dos")
        assert req.calc_type == "dos" and req.molecule["label"] == "nacl"
        assert len(req.molecule["cell"]) == 3

    @pytest.mark.parametrize(
        "kwargs,match",
        [
            ({"calc_type": None}, "needs --calc"),
            ({"calc_type": "frequency"}, "not available for crystals"),
            ({"calc_type": "dos", "method": "B3LYP"}, "PBE only"),
            ({"calc_type": "dos", "basis": "def2-SVP"}, "plane waves"),
            ({"calc_type": "dos", "charge": 1}, "charged"),
            ({"calc_type": "dos", "solvent": "Water"}, "solvent"),
            ({"calc_type": "dos", "options": {"nstates": 3}}, "not read"),
            ({"calc_type": "dos", "options": {"kpoints": "Huge"}}, "k-point preset"),
            ({"calc_type": "dos", "options": {"kgrid": [4, 4]}}, "three positive"),
        ],
    )
    def test_refusals(self, kwargs, match):
        with pytest.raises(BatchInputError, match=match):
            request_from_crystal(Path("library:Si"), **kwargs)

    def test_unknown_option_forced_is_a_warning(self):
        _, warnings = request_from_crystal(
            Path("library:Si"), calc_type="dos", options={"nstates": 3}, force=True
        )
        assert warnings and "not read" in warnings[0]

    def test_unknown_library_key(self):
        with pytest.raises(BatchInputError, match="unknown library crystal"):
            request_from_crystal(Path("library:Unobtainium"), calc_type="dos")

    def test_preopt_refused(self):
        with pytest.raises(BatchInputError, match="preopt"):
            load_request(Path("library:Si"), calc_type="dos", preopt=True)

    def test_json_request_with_cell(self, tmp_path):
        from quantui.periodic import build_crystal

        req = CalculationRequest(
            request_id="si-json",
            calc_type="band_structure",
            method="pbe",
            basis="SSSP-efficiency",
            charge=0,
            multiplicity=1,
            molecule=build_crystal("Si").to_dict(),
            options={"kpoints": "Fine"},
        )
        path = tmp_path / "si.json"
        path.write_text(json.dumps(req.to_dict()))
        loaded, warnings = load_request(path, calc_type="dos")
        assert loaded.calc_type == "dos" and loaded.method == "PBE"
        assert loaded.options == {"kspacing": 0.15, "dos_kspacing": 0.07}

    def test_kpoints_flag_on_a_molecule_is_refused(self, tmp_path):
        xyz = tmp_path / "h2.xyz"
        xyz.write_text("2\n\nH 0 0 0\nH 0 0 0.74\n")
        with pytest.raises(BatchInputError):
            load_request(xyz, calc_type="single_point", options={"kpoints": "Quick"})


class TestSlurm:
    def test_resources_and_name(self):
        from quantui.backends.slurm_utils import (
            default_job_name,
            estimate_slurm_resources,
        )

        req, _ = request_from_crystal(Path("library:Si"), calc_type="bands_dos")
        est = estimate_slurm_resources(req)
        assert est == {"cores": 4, "memory_gb": 4, "walltime": "01:00:00"}
        assert default_job_name(req).startswith("Si_bandsdos_PBE")
        fe, _ = request_from_crystal(Path("library:Fe"), calc_type="single_point")
        assert estimate_slurm_resources(fe)["walltime"] == "01:00:00"

    def test_prepare_uses_the_qe_image(self, tmp_path, monkeypatch):
        from quantui.backends.registry import JobRegistry
        from quantui.backends.slurm import SlurmBackend

        for var in ("QUANTUI_SLURM_ACCOUNT", "QUANTUI_SLURM_NV"):
            monkeypatch.delenv(var, raising=False)
        backend = SlurmBackend(
            registry=JobRegistry(
                jobs_root=tmp_path / "jobs", staging_root=tmp_path / "staging"
            ),
            partition="test",
            apptainer_image="/images/q.sif",
            qe_apptainer_image="/images/quantui-qe.sif",
        )
        req, _ = request_from_crystal(Path("library:Si"), calc_type="dos")
        record = backend.prepare(req)
        text = (record.job_path / "submit.slurm").read_text()
        assert "/images/quantui-qe.sif" in text and "/images/q.sif" not in text
        saved = json.loads((record.job_path / "request.json").read_text())
        assert "cell" in saved["molecule"]
        # a molecule still goes to the normal image
        mol = CalculationRequest(
            request_id="h2",
            calc_type="single_point",
            method="RHF",
            basis="STO-3G",
            charge=0,
            multiplicity=1,
            molecule={"atoms": ["H", "H"], "coords": [[0, 0, 0], [0, 0, 0.74]]},
        )
        rec2 = backend.prepare(mol)
        assert "/images/q.sif" in (rec2.job_path / "submit.slurm").read_text()


class TestWorkerAndIngest:
    def _job(self, tmp_path, calc="bands_dos"):
        req, _ = request_from_crystal(
            Path("library:Si"), calc_type=calc, options={"kpoints": "Quick"}
        )
        req.request_id = "si-batch"
        job = tmp_path / "job"
        attempt = job / "attempt-01_job77"
        attempt.mkdir(parents=True)
        (job / "request.json").write_text(json.dumps(req.to_dict()))
        return req, job, attempt

    def test_worker_runs_qe(self, fake_qe, monkeypatch):
        from quantui.backends.worker import run_worker_request

        monkeypatch.setenv("SLURM_CPUS_PER_TASK", "1")
        req, job, attempt = self._job(fake_qe)
        out = run_worker_request(job / "request.json", attempt)
        assert out.status == "success", out.error
        data = json.loads((attempt / "result.json").read_text())
        assert data["schema"].startswith("quantui.periodic/")
        assert data["basis"] == data["pseudo_family"]
        assert data["calc_type"] == "bands_dos" and data["bands"] is not None
        assert (attempt / "qe" / "scf.out").is_file()
        assert not (attempt / "qe" / "tmp").exists()
        assert "JOB DONE" in (attempt / "live.log").read_text()

    def test_worker_reports_missing_pw(self, tmp_path, monkeypatch):
        from quantui.backends.worker import run_worker_request

        monkeypatch.setenv("PATH", str(tmp_path))
        monkeypatch.delenv("QUANTUI_PW_COMMAND", raising=False)
        req, job, attempt = self._job(tmp_path)
        out = run_worker_request(job / "request.json", attempt)
        assert out.status == "error"
        assert out.error["code"] == "ENGINE_UNAVAILABLE"
        assert out.error["retryable"] is False
        assert not (attempt / "result.json").exists()

    def test_ingest_to_crystal_history(self, fake_qe, monkeypatch):
        from quantui.backends.registry import JobRegistry
        from quantui.backends.slurm_ingest import (
            completion_summary_html,
            ingest_staging_success,
        )
        from quantui.backends.worker import run_worker_request
        from quantui.periodic.history import list_periodic_results

        monkeypatch.setenv("SLURM_CPUS_PER_TASK", "1")
        req, job, attempt = self._job(fake_qe, calc="dos")
        assert run_worker_request(job / "request.json", attempt).status == "success"
        registry = JobRegistry(
            jobs_root=fake_qe / "jobs", staging_root=fake_qe / "staging"
        )
        record = registry.create(req, "cluster_slurm", status="submitted")
        record.staging_dir = str(attempt)
        saved = ingest_staging_success(record)
        assert [str(p) for p in list_periodic_results()] == [str(saved)]
        data = json.loads((saved / "result.json").read_text())
        assert data["execution_backend"] == "slurm"
        assert data["workdir"] == str(saved)
        assert (saved / "nscf.out").is_file()
        html = completion_summary_html(saved, data)
        assert "Crystal: density of states" in html and "Band gap" in html

    def test_quantui_results_summary(self, fake_qe, monkeypatch):
        from quantui.backends.result_summary import summarize
        from quantui.backends.worker import run_worker_request

        monkeypatch.setenv("SLURM_CPUS_PER_TASK", "1")
        req, job, attempt = self._job(fake_qe, calc="single_point")
        run_worker_request(job / "request.json", attempt)
        data = json.loads((attempt / "result.json").read_text())
        lines = summarize(data, job, attempt)
        assert "PBE/SSSP-efficiency" in lines[1]
        assert any("energy:" in ln for ln in lines)


class TestCli:
    def test_dry_run(self, capsys):
        from quantui.cli import main

        code = main(
            [
                "submit",
                "library:Si",
                "--calc",
                "bands_dos",
                "--kpoints",
                "Quick",
                "--dry-run",
            ]
        )
        out = capsys.readouterr()
        assert code == 0, out.err
        assert "bands_dos PBE/SSSP-efficiency" in out.out
        assert "cores=4" in out.out

    def test_spin_flag(self, capsys):
        from quantui.cli import main

        assert (
            main(["submit", "library:Al", "--calc", "dos", "--spin", "--dry-run"]) == 0
        )

    def test_bad_crystal_calc(self, capsys):
        from quantui.cli import main

        assert main(["submit", "library:Si", "--calc", "nmr", "--dry-run"]) == 1
        assert "not available for crystals" in capsys.readouterr().err


class TestCrystalsTab:
    def test_batch_request_and_submit(self, fake_qe, monkeypatch):
        from quantui.app import QuantUIApp

        tab = QuantUIApp()._periodic
        tab.kpoint_dd.value = "Quick"
        req = tab.batch_request()
        assert req.calc_type == "bands_dos" and "mpi_procs" not in req.options
        assert req.options["kspacing"] == 0.30

        class _Backend:
            def dispatch(self, request):
                self.request = request
                return "rid-1"

        backend = _Backend()
        monkeypatch.setattr(
            "quantui.backends.dispatch.slurm_backend_for_app", lambda app: backend
        )
        assert tab.submit_batch() == "rid-1"
        assert "rid-1" in tab.run_status.value
        assert backend.request.molecule["label"]
