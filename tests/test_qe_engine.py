"""Quantum ESPRESSO engine: workflow with a fake pw.x, adapter, registry, plots.

The ``qe``-marked tests at the bottom run the real pw.x and are skipped when
Quantum ESPRESSO and the SSSP pseudopotentials are not installed
(``conda install -c conda-forge qe sssp``).
"""

from __future__ import annotations

import io
import json
import sys
import threading

import pytest

pytest.importorskip("ase")

from quantui.cancellation import CalcCancelled  # noqa: E402
from quantui.engines import (  # noqa: E402
    EngineRequest,
    EngineUnavailableError,
    QEEngine,
    UnsupportedCapabilityError,
    resolve_engine,
    resolve_periodic_engine,
    run_calc,
)
from quantui.engines.qe_engine import QEExecutionError, QEValidationError  # noqa: E402
from quantui.periodic import (  # noqa: E402
    PeriodicResult,
    PwRunError,
    build_crystal,
    default_mpi_procs,
    mpi_launcher,
    pw_command,
    run_qe,
)
from tests.periodic_fakes import (  # noqa: E402
    real_qe_available,
    write_fake_pseudos,
    write_fake_pw,
)


@pytest.fixture
def fake_qe(tmp_path, monkeypatch):
    """A fake pw.x on PATH and fake SSSP files for Si, Na, Cl, Fe."""
    if sys.platform == "win32":
        pytest.skip("the fake pw.x is a shebang script; QE runs on Linux/macOS/WSL")
    bin_dir = tmp_path / "bin"
    write_fake_pw(bin_dir)
    pp = write_fake_pseudos(tmp_path / "pp", ["Si", "Na", "Cl", "Fe"])
    monkeypatch.setenv("PATH", str(bin_dir))
    monkeypatch.delenv("QUANTUI_PW_COMMAND", raising=False)
    monkeypatch.delenv("QUANTUI_DISABLE_QE", raising=False)
    monkeypatch.setenv("QUANTUI_PSEUDO_DIR", str(pp))
    return tmp_path


def _request(calc_type="single_point", **overrides):
    data = dict(
        request_id="r1",
        calc_type=calc_type,
        method="PBE",
        basis="SSSP-efficiency",
        charge=0,
        multiplicity=1,
        molecule=build_crystal("Si").to_dict(),
        options={"kgrid": [2, 2, 2]},
    )
    data.update(overrides)
    return EngineRequest(**data)


class TestPwCommand:
    def test_not_found(self, tmp_path, monkeypatch):
        monkeypatch.setenv("PATH", str(tmp_path))
        monkeypatch.delenv("QUANTUI_PW_COMMAND", raising=False)
        assert pw_command() is None

    def test_path_and_mpi(self, fake_qe):
        cmd = pw_command()
        assert cmd is not None and cmd[-1].endswith("pw.x")
        cmd4 = pw_command(mpi_procs=4)
        assert cmd4[1:3] == ["-np", "4"] and cmd4[-1].endswith("pw.x")

    def test_env_command_with_launcher(self, fake_qe, monkeypatch):
        monkeypatch.setenv("QUANTUI_PW_COMMAND", "mpirun -np 2 pw.x")
        cmd = pw_command(mpi_procs=8)  # launcher already given: not doubled
        assert cmd[:3] == ["mpirun", "-np", "2"]
        assert cmd[3].endswith("pw.x")


class TestMpiLauncher:
    @staticmethod
    def _exe(path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("#!/bin/sh\nexit 0\n")
        path.chmod(0o755)
        return path

    def test_sibling_mpirun_beats_path(self, fake_qe, tmp_path, monkeypatch):
        # QE image: pw.x and its own Open MPI sit off PATH in /opt/qe/bin,
        # while another mpirun may be on PATH (DEC-040, QE.8b).
        if sys.platform == "win32":  # pragma: no cover
            pytest.skip("shebang scripts")
        other = self._exe(tmp_path / "other" / "mpirun")
        qe_bin = tmp_path / "qe" / "bin"
        write_fake_pw(qe_bin)
        mine = self._exe(qe_bin / "mpirun")
        monkeypatch.setenv("PATH", str(other.parent))
        monkeypatch.setenv("QUANTUI_PW_COMMAND", str(qe_bin / "pw.x"))
        assert mpi_launcher(str(qe_bin / "pw.x")) == str(mine)
        cmd = pw_command(mpi_procs=2)
        assert cmd[0] == str(mine) and cmd[1:3] == ["-np", "2"]

    def test_falls_back_to_path(self, fake_qe):
        if sys.platform == "win32":  # pragma: no cover
            pytest.skip("shebang scripts")
        on_path = self._exe(fake_qe / "bin" / "mpirun")
        assert mpi_launcher("/nowhere/pw.x") == str(on_path)
        assert mpi_launcher(None) == str(on_path)

    def test_default_procs(self, fake_qe, monkeypatch):
        monkeypatch.setenv("SLURM_CPUS_PER_TASK", "6")
        assert default_mpi_procs() == 1  # no mpirun: serial
        self._exe(fake_qe / "bin" / "mpirun")
        assert default_mpi_procs() == 6
        assert default_mpi_procs(["srun", "pw.x"]) == 6

    def test_default_procs_without_pw(self, tmp_path, monkeypatch):
        monkeypatch.setenv("PATH", str(tmp_path))
        monkeypatch.delenv("QUANTUI_PW_COMMAND", raising=False)
        assert default_mpi_procs() == 1


class TestWorkflowWithFakePw:
    def test_single_point(self, fake_qe):
        log = io.StringIO()
        r = run_qe(
            build_crystal("Si"),
            workdir=str(fake_qe / "run"),
            kgrid=(2, 2, 2),
            stream=log,
        )
        assert r.converged and r.energy_hartree == pytest.approx(-15.8)
        assert r.kgrid == (2, 2, 2)
        assert r.bands is None and r.dos is None
        assert r.gap_source == "SCF grid"
        assert not r.is_metal and r.gap_ev > 0
        assert r.pw_version == "7.5"
        assert "Quantum ESPRESSO" in log.getvalue() and "JOB DONE" in log.getvalue()
        wd = fake_qe / "run"
        for name in ("scf.in", "scf.out", "scf.xml", "result.json"):
            assert (wd / name).is_file()
        assert PeriodicResult.load_json(wd / "result.json").to_dict() == r.to_dict()

    def test_bands_and_dos(self, fake_qe):
        r = run_qe(
            build_crystal("Si"),
            "bands_dos",
            workdir=str(fake_qe / "run"),
            kgrid=(2, 2, 2),
            dos_kgrid=(3, 3, 3),
            band_npoints=40,
        )
        assert r.bands is not None and r.dos is not None
        assert len(r.bands.path.kpts) == 40
        assert len(r.bands.eigenvalues[0]) == 40
        # The model's conduction minimum sits off the high-symmetry points
        # (80 % along the list): the band path finds it, so the gap is indirect.
        assert r.gap_source == "band path"
        assert not r.band_gap.is_direct
        assert r.dos_kgrid == (3, 3, 3)
        bands_in = (fake_qe / "run" / "bands.in").read_text()
        assert "nbnd = 8" in bands_in  # 4 occupied + max(4, 30 %) empty
        assert (
            PeriodicResult.from_dict(json.loads(json.dumps(r.to_dict()))).bands
            == r.bands
        )

    def test_spin_polarized_from_moments(self, fake_qe):
        r = run_qe(build_crystal("Fe"), workdir=str(fake_qe / "fe"), kgrid=(2, 2, 2))
        assert r.spin_polarized
        assert "nspin = 2" in (fake_qe / "fe" / "scf.in").read_text()

    def test_unconverged_scf_skips_post_steps(self, fake_qe):
        write_fake_pw(fake_qe / "bin", mode="unconverged")
        r = run_qe(
            build_crystal("Si"),
            "bands_dos",
            workdir=str(fake_qe / "u"),
            kgrid=(2, 2, 2),
        )
        assert not r.converged
        assert r.bands is None and r.dos is None
        assert any("did not converge" in w for w in r.warnings)

    @pytest.mark.parametrize("mode", ["diagfail", "notconv"])
    def test_davidson_failure_retries_with_cg(self, fake_qe, mode):
        write_fake_pw(fake_qe / "bin", mode=mode)
        r = run_qe(
            build_crystal("Si"),
            "bands_dos",
            workdir=str(fake_qe / "cg"),
            kgrid=(2, 2, 2),
            dos_kgrid=(2, 2, 2),
            band_npoints=10,
        )
        assert r.bands is not None and r.dos is not None
        assert "diagonalization = 'cg'" in (fake_qe / "cg" / "bands.in").read_text()
        assert "diagonalization" not in (fake_qe / "cg" / "scf.in").read_text()
        assert sum("conjugate-gradient" in w for w in r.warnings) == 2

    def test_pw_error_is_reported(self, fake_qe):
        write_fake_pw(fake_qe / "bin", mode="error")
        with pytest.raises(PwRunError) as info:
            run_qe(build_crystal("Si"), workdir=str(fake_qe / "e"), kgrid=(2, 2, 2))
        assert "Error in routine readpp" in info.value.user_message
        assert "scf step" in info.value.user_message

    def test_cancel(self, fake_qe):
        write_fake_pw(fake_qe / "bin", mode="hang")
        flag = threading.Event()
        threading.Timer(0.5, flag.set).start()
        with pytest.raises(CalcCancelled):
            run_qe(
                build_crystal("Si"),
                workdir=str(fake_qe / "c"),
                kgrid=(2, 2, 2),
                cancel_check=flag.is_set,
            )

    def test_timeout(self, fake_qe):
        write_fake_pw(fake_qe / "bin", mode="hang")
        with pytest.raises(PwRunError, match="exceeded"):
            run_qe(
                build_crystal("Si"),
                workdir=str(fake_qe / "t"),
                kgrid=(2, 2, 2),
                timeout_s=0.5,
            )

    def test_missing_pw(self, tmp_path, monkeypatch):
        monkeypatch.setenv("PATH", str(tmp_path))
        monkeypatch.delenv("QUANTUI_PW_COMMAND", raising=False)
        with pytest.raises(PwRunError) as info:
            run_qe(build_crystal("Si"))
        assert "not installed" in info.value.user_message

    def test_unknown_calc_type(self, fake_qe):
        with pytest.raises(ValueError, match="Unknown periodic calculation"):
            run_qe(build_crystal("Si"), "frequency")


class TestEngineAdapter:
    def test_capabilities(self):
        caps = QEEngine().capabilities()
        assert caps.engine_id == "qe"
        assert caps.supported_calc_types == (
            "single_point",
            "band_structure",
            "dos",
            "bands_dos",
        )
        assert caps.supported_methods == ("PBE",)
        assert caps.supported_basis_sets == ("SSSP-efficiency",)
        assert not caps.supports_solvent and not caps.supports_gpu

    def test_run(self, fake_qe):
        result = QEEngine().run(
            _request(
                "band_structure",
                options={
                    "kgrid": [2, 2, 2],
                    "band_npoints": 20,
                    "workdir": str(fake_qe / "w"),
                },
            )
        )
        assert result.status == "success" and result.engine_id == "qe"
        assert result.energy_hartree == pytest.approx(-15.8)
        assert result.basis == "SSSP-efficiency"
        assert result.formula == "Si2"
        assert result.homo_lumo_gap_ev and result.homo_lumo_gap_ev > 0
        native = result.to_session_result()
        assert isinstance(native, PeriodicResult) and native.bands is not None

    @pytest.mark.parametrize("keep", [False, True, None])
    def test_scratch_of_a_stopped_run_is_dropped(self, tmp_path, monkeypatch, keep):
        """A cancelled run never reaches run_qe's cleanup; with
        keep_scratch=False its tmp/ (wavefunctions) must still go."""
        import quantui.periodic as workflow
        from quantui.cancellation import CalcCancelled

        work = tmp_path / "w"

        def stopped(*args, **kwargs):
            (work / "tmp").mkdir(parents=True)
            (work / "tmp" / "wfc1.dat").write_text("x")
            (work / "scf.out").write_text("log")
            raise CalcCancelled()

        monkeypatch.setattr(workflow, "run_qe", stopped)
        options = {"kgrid": [2, 2, 2], "workdir": str(work)}
        if keep is not None:
            options["keep_scratch"] = keep
        with pytest.raises(CalcCancelled):
            QEEngine().run(_request(options=options))
        assert (work / "tmp").exists() is (keep is not False)
        assert (work / "scf.out").exists()  # logs stay

    def test_failed_run_drops_scratch_and_keeps_its_error(self, tmp_path, monkeypatch):
        import quantui.periodic as workflow
        from quantui.engines.qe_engine import QEExecutionError
        from quantui.periodic.workflow import PwRunError

        work = tmp_path / "w"

        def failed(*args, **kwargs):
            (work / "tmp").mkdir(parents=True)
            raise PwRunError("boom", user_message="pw.x stopped.")

        monkeypatch.setattr(workflow, "run_qe", failed)
        options = {"kgrid": [2, 2, 2], "workdir": str(work), "keep_scratch": False}
        with pytest.raises(QEExecutionError, match="boom"):
            QEEngine().run(_request(options=options))
        assert not (work / "tmp").exists()

    def test_multiplicity_turns_on_spin(self, fake_qe):
        QEEngine().run(
            _request(
                multiplicity=3,
                options={"kgrid": [2, 2, 2], "workdir": str(fake_qe / "s")},
            )
        )
        assert "nspin = 2" in (fake_qe / "s" / "scf.in").read_text()

    @pytest.mark.parametrize(
        "overrides, exc",
        [
            (dict(calc_type="frequency"), UnsupportedCapabilityError),
            (dict(method="B3LYP"), UnsupportedCapabilityError),
            (dict(charge=1), UnsupportedCapabilityError),
            (dict(solvent="water"), UnsupportedCapabilityError),
            (dict(molecule={"atoms": ["H"], "coords": [[0, 0, 0]]}), QEValidationError),
        ],
    )
    def test_validation(self, overrides, exc):
        with pytest.raises(exc):
            QEEngine().run(_request(**overrides))

    def test_execution_error(self, fake_qe):
        write_fake_pw(fake_qe / "bin", mode="error")
        with pytest.raises(QEExecutionError) as info:
            QEEngine().run(
                _request(options={"kgrid": [2, 2, 2], "workdir": str(fake_qe / "x")})
            )
        assert info.value.to_error_dict()["code"] == "EXECUTION_FAILED"

    def test_missing_pseudos_is_unavailable(self, fake_qe, monkeypatch):
        monkeypatch.setenv("QUANTUI_PSEUDO_DIR", str(fake_qe / "nowhere"))
        with pytest.raises(EngineUnavailableError):
            QEEngine().run(_request(options={"kgrid": [2, 2, 2]}))


class TestRegistry:
    def test_periodic_request_routes_to_qe(self, fake_qe):
        result = run_calc(
            _request(options={"kgrid": [2, 2, 2], "workdir": str(fake_qe / "rc")})
        )
        assert result.engine_id == "qe"

    def test_qe_never_chosen_for_molecules(self, fake_qe, monkeypatch):
        monkeypatch.setattr("quantui.engines.build_pyscf_engine", lambda: None)
        monkeypatch.setattr("quantui.engines.build_pyfock_engine", lambda: None)
        with pytest.raises(EngineUnavailableError):
            resolve_engine("auto")

    def test_resolve_periodic_engine_missing(self, tmp_path, monkeypatch):
        monkeypatch.setenv("PATH", str(tmp_path))
        monkeypatch.delenv("QUANTUI_PW_COMMAND", raising=False)
        with pytest.raises(EngineUnavailableError, match="not installed"):
            resolve_periodic_engine()

    def test_disable_env(self, fake_qe, monkeypatch):
        monkeypatch.setenv("QUANTUI_DISABLE_QE", "1")
        with pytest.raises(EngineUnavailableError):
            resolve_periodic_engine()

    def test_run_calc_checks_basis(self, fake_qe):
        with pytest.raises(UnsupportedCapabilityError):
            run_calc(_request(basis="def2-SVP"))


class TestPlots:
    def test_bands_dos_figure(self, fake_qe):
        from quantui.periodic.plots import energy_reference, plot_bands_dos

        r = run_qe(
            build_crystal("Si"),
            "bands_dos",
            workdir=str(fake_qe / "p"),
            kgrid=(2, 2, 2),
            dos_kgrid=(2, 2, 2),
            band_npoints=30,
        )
        fig = plot_bands_dos(r)
        n_band_traces = len(r.bands.eigenvalues[0][0])
        assert len(fig.data) == n_band_traces + 1  # + one DOS curve
        ticks = fig.layout.xaxis.ticktext
        assert ticks[0] == "Γ" and "K|U" in ticks
        e_ref, label = energy_reference(r)
        assert e_ref == pytest.approx(r.band_gap.vbm_ev) and "VBM" in label
        # A path jump breaks the band line instead of drawing across it.
        assert None in list(fig.data[0].x)

    def test_scf_only_cannot_plot(self, fake_qe):
        from quantui.periodic.plots import plot_bands_dos

        r = run_qe(build_crystal("Si"), workdir=str(fake_qe / "q"), kgrid=(2, 2, 2))
        with pytest.raises(ValueError):
            plot_bands_dos(r)


# ── Real Quantum ESPRESSO ────────────────────────────────────────────────

qe_real = pytest.mark.skipif(
    not real_qe_available(),
    reason="pw.x and the SSSP pseudopotentials are not installed",
)


@pytest.mark.qe
@qe_real
class TestRealQE:
    def test_silicon_bands_dos(self, tmp_path):
        r = run_qe(
            build_crystal("Si"),
            "bands_dos",
            workdir=str(tmp_path),
            kgrid=(6, 6, 6),
            dos_kgrid=(8, 8, 8),
            band_npoints=60,
        )
        assert r.converged
        # PBE/SSSP total energy of primitive Si (2 atoms), ≈ −11.419 Ha.
        assert r.energy_hartree == pytest.approx(-11.419, abs=5e-3)
        # PBE underestimates silicon's 1.17 eV gap; the PBE value is ≈ 0.6 eV,
        # indirect (VBM at Γ, CBM ≈ 85 % along Γ–X).
        assert not r.is_metal and not r.band_gap.is_direct
        assert 0.45 < r.gap_ev < 0.7
        assert r.band_gap.direct_gap_ev == pytest.approx(2.55, abs=0.1)

    def test_aluminium_is_a_metal(self, tmp_path):
        r = run_qe(
            build_crystal("Al"),
            "dos",
            workdir=str(tmp_path),
            kgrid=(8, 8, 8),
            dos_kgrid=(10, 10, 10),
        )
        assert r.converged and r.is_metal
        assert r.dos is not None
