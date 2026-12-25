"""Psi4 engine adapter (M-PSI4 phase 1).

Unit tests run everywhere; the ``TestRealPsi4`` cases run only where Psi4
is importable (conda-forge), and compare against PySCF where both exist.
"""

from __future__ import annotations

import importlib.util
import io
import os
import time
from unittest.mock import MagicMock

import numpy as np
import pytest

from quantui.cancellation import CalcCancelled
from quantui.engines import (
    VALID_ENGINE_PREFERENCES,
    EngineRequest,
    EngineUnavailableError,
    UnsupportedCapabilityError,
    resolve_engine,
)
from quantui.engines import psi4_engine as pe

HAS_PSI4 = importlib.util.find_spec("psi4") is not None
HAS_PYSCF = importlib.util.find_spec("pyscf") is not None

WATER = {
    "atoms": ["O", "H", "H"],
    "coordinates": [
        [0.0, 0.0, 0.1173],
        [0.0, 0.7572, -0.4692],
        [0.0, -0.7572, -0.4692],
    ],
}


def _request(**kw) -> EngineRequest:
    base = dict(
        request_id="r1",
        calc_type="single_point",
        method="RHF",
        basis="STO-3G",
        charge=0,
        multiplicity=1,
        molecule=WATER,
    )
    base.update(kw)
    return EngineRequest(**base)


class TestRegistry:
    def test_psi4_is_a_valid_preference(self):
        assert "psi4" in VALID_ENGINE_PREFERENCES

    def test_settings_accept_psi4(self, tmp_path):
        from quantui.user_settings import UserSettings

        path = tmp_path / "settings.json"
        settings = UserSettings()
        settings.compute.quantum_engine = "psi4"
        settings.save(path)
        assert UserSettings.load(path).compute.quantum_engine == "psi4"

    def test_auto_never_picks_psi4(self, monkeypatch):
        import quantui.engines as engines

        monkeypatch.setattr(engines, "build_pyscf_engine", lambda: None)
        monkeypatch.setattr(engines, "build_pyfock_engine", lambda: None)
        monkeypatch.setattr(engines, "build_psi4_engine", lambda: pe.Psi4Engine())
        with pytest.raises(EngineUnavailableError):
            resolve_engine("auto")
        assert resolve_engine("psi4").engine_id == "psi4"

    def test_explicit_psi4_missing_is_unavailable(self, monkeypatch):
        import quantui.engines as engines

        monkeypatch.setattr(engines, "build_psi4_engine", lambda: None)
        with pytest.raises(EngineUnavailableError):
            resolve_engine("psi4")


class TestCapabilities:
    def test_handshake(self):
        caps = pe.Psi4Engine().capabilities()
        assert caps.engine_id == "psi4"
        assert caps.supported_calc_types == (
            "single_point",
            "geometry_opt",
            "frequency",
        )
        assert {"RHF", "UHF", "B3LYP", "MP2", "CCSD(T)"} <= set(caps.supported_methods)
        assert caps.supports_post_hf
        assert not caps.supports_solvent
        assert not caps.supports_gpu
        assert not caps.supports_checkpoint_warm_start
        assert "LANL2DZ" not in (caps.supported_basis_sets or ())

    def test_d3_methods_follow_backend(self, monkeypatch):
        monkeypatch.setattr(pe, "_d3_available", lambda: False)
        assert "PBE-D3" not in pe.supported_methods()
        monkeypatch.setattr(pe, "_d3_available", lambda: True)
        assert "PBE-D3" in pe.supported_methods()

    def test_every_basis_is_a_quantui_basis(self):
        from quantui.config import SUPPORTED_BASIS_SETS

        assert set(pe._PSI4_BASES) <= set(SUPPORTED_BASIS_SETS)

    def test_every_method_is_a_quantui_method(self):
        from quantui.config import SUPPORTED_METHODS

        assert set(pe._METHOD_MAP) <= set(SUPPORTED_METHODS)


class TestValidation:
    @pytest.mark.parametrize(
        "kw",
        [
            {"calc_type": "tddft"},
            {"basis": "LANL2DZ"},
            {"method": "NOT-A-METHOD"},
            {"solvent": "water"},
            {"molecule": {"atoms": ["H"], "coordinates": []}},
        ],
    )
    def test_rejects(self, kw):
        with pytest.raises(UnsupportedCapabilityError):
            pe.Psi4Engine()._validate_request(_request(**kw))

    def test_d3_without_backend_rejected(self, monkeypatch):
        monkeypatch.setattr(pe, "_d3_available", lambda: False)
        with pytest.raises(UnsupportedCapabilityError):
            pe.Psi4Engine()._validate_request(_request(method="PBE-D3"))


class TestReference:
    @pytest.mark.parametrize(
        "method,mult,expected",
        [
            ("RHF", 1, "rhf"),
            ("RHF", 2, "rohf"),
            ("UHF", 1, "uhf"),
            ("UHF", 3, "uhf"),
            ("B3LYP", 1, "rks"),
            ("B3LYP", 2, "uks"),
            ("MP2", 1, "rhf"),
            ("CCSD(T)", 2, "rohf"),
        ],
    )
    def test_reference(self, method, mult, expected):
        assert pe._reference(method, mult) == expected


class TestHelpers:
    def test_gap_closed_shell(self):
        eps = np.array([-1.0, -0.5, 0.25, 0.5])
        gap = pe._gap_ev(eps, np.array([2.0, 2.0, 0.0, 0.0]))
        assert gap == pytest.approx(0.75 * pe._HARTREE_TO_EV)

    def test_gap_open_shell_uses_both_channels(self):
        eps_a = np.array([-1.0, -0.4, 0.3])
        eps_b = np.array([-1.0, 0.1, 0.3])
        occ = np.array([[1.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
        # HOMO = alpha -0.4, LUMO = beta 0.1
        gap = pe._gap_ev(np.vstack([eps_a, eps_b]), occ)
        assert gap == pytest.approx(0.5 * pe._HARTREE_TO_EV)

    @pytest.mark.parametrize(
        "occ", [[2.0, 1.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0]], ids=["doublet", "triplet"]
    )
    def test_gap_rohf_is_above_the_singly_occupied_orbitals(self, occ):
        """One ROHF orbital set: the LUMO is the first empty orbital, not the
        singly occupied one (which gave a zero gap)."""
        eps = np.array([-1.0, -0.5, 0.25, 0.5])
        gap = pe._gap_ev(eps, np.array(occ))
        assert gap == pytest.approx(0.75 * pe._HARTREE_TO_EV)

    def test_density_fit_is_never_used_for_post_hf(self):
        """PySCF skips fitting for MP2/CC; Psi4 must too, or the energy
        changes while the result still says "not fitted"."""
        for method in ("MP2", "CCSD", "CCSD(T)"):
            req = _request(method=method, options={"density_fit": True})
            assert pe._density_fit(req) is False
        assert pe._density_fit(_request(options={"density_fit": True})) is True
        assert pe._density_fit(_request(options={"density_fit": False})) is False

    def test_default_threads_follow_the_session(self, monkeypatch):
        import quantui.calc_log as calc_log
        import quantui.freq_ir_workers as workers

        monkeypatch.setattr(workers, "available_cpu_count", lambda: 8)
        monkeypatch.setattr(calc_log, "current_thread_count", lambda: 4)
        assert pe._default_threads() == 4  # OMP_NUM_THREADS / PySCF's count
        monkeypatch.setattr(calc_log, "current_thread_count", lambda: 64)
        assert pe._default_threads() == 8  # capped at this session's cores
        monkeypatch.setattr(calc_log, "current_thread_count", lambda: None)
        assert pe._default_threads() == 8  # no PySCF: the session's cores

    def test_vibrations_drop_tr_and_sign_imaginary(self):
        class _V:
            def __init__(self, data):
                self.data = data

        n_atoms = 2
        x = np.zeros((6, 3))
        x[2, 0], x[5, 1] = 1.0, 2.0
        vib = {
            "omega": _V(np.array([0.0, 1j * 500.0, 1600.0])),
            "TRV": _V(np.array(["TR", "V", "V"])),
            "IR_intensity": _V(np.array([0.0, 12.0, 30.0])),
            "x": _V(x),
        }
        freqs, ir, modes = pe._vibrations(vib, n_atoms)
        assert freqs == [-500.0, 1600.0]
        assert ir == [12.0, 30.0]
        assert modes is not None and len(modes) == 2
        assert np.linalg.norm(modes[0]) == pytest.approx(1.0)

    def test_vibrations_empty(self):
        assert pe._vibrations({}, 3) == ([], [], None)


class _CancellableStream(io.StringIO):
    """Like the app's log capture: ``write`` raises once cancel is set."""

    def __init__(self):
        super().__init__()
        self.cancel = False

    def cancel_check(self):
        return self.cancel

    def write(self, text):
        if self.cancel:
            raise CalcCancelled()
        return super().write(text)


class TestCancel:
    """Psi4 cannot be interrupted part-way; the cancel request is recorded
    and raised in the run thread when the Psi4 call returns."""

    def test_tail_records_cancel_instead_of_dying(self, tmp_path):
        out = tmp_path / "psi4.out"
        out.write_text("first line\n")
        stream = _CancellableStream()
        tail = pe._LogTail(str(out), stream)
        tail.start()
        try:
            deadline = time.monotonic() + 5
            while "first line" not in stream.getvalue():
                assert time.monotonic() < deadline
                time.sleep(0.05)
            stream.cancel = True
            with open(out, "a") as fh:
                fh.write("second line\n")
            while not tail.cancelled:
                assert time.monotonic() < deadline
                time.sleep(0.05)
            assert tail.is_alive()  # the thread did not die on CalcCancelled
        finally:
            tail.stop()  # must not raise in the caller either
        assert "second line" not in stream.getvalue()

    def test_tail_sees_cancel_without_new_output(self, tmp_path):
        stream = _CancellableStream()
        tail = pe._LogTail(str(tmp_path / "missing.out"), stream)
        stream.cancel = True
        tail.start()
        tail.stop()
        assert tail.cancelled is True

    def test_session_raises_cancel_when_the_psi4_call_returns(self):
        stream = _CancellableStream()
        session = pe._Psi4Session(MagicMock(), _request(), stream)
        with pytest.raises(CalcCancelled):
            with session:
                stream.cancel = True  # clicked while "Psi4" was working
        # The cleanup ran before the cancel was raised.
        assert session._tmpdir is not None
        assert not os.path.isdir(session._tmpdir.name)

    def test_session_does_not_start_once_cancelled(self):
        stream = _CancellableStream()
        stream.cancel = True
        fake = MagicMock()
        with pytest.raises(CalcCancelled):
            with pe._Psi4Session(fake, _request(), stream):
                pass
        fake.set_output_file.assert_not_called()

    def test_an_error_inside_the_session_is_not_replaced_by_cancel(self):
        stream = _CancellableStream()
        with pytest.raises(ValueError):
            with pe._Psi4Session(MagicMock(), _request(), stream):
                stream.cancel = True
                raise ValueError("psi4 failed")


@pytest.mark.skipif(not HAS_PSI4, reason="Psi4 not installed")
class TestRealPsi4:
    def _run(self, **kw):
        req = _request(progress_stream=io.StringIO(), **kw)
        return pe.Psi4Engine().run(req), req.progress_stream

    def test_rhf_single_point(self):
        res, log = self._run()
        assert res.status == "success", res.error
        assert res.energy_hartree == pytest.approx(-74.96, abs=0.01)
        native = res.to_session_result()
        assert native.engine_id == "psi4"
        assert native.mulliken_charges[0] < 0
        assert native.dipole_moment_debye == pytest.approx(1.7, abs=0.2)
        assert "Psi4" in log.getvalue()
        assert "SCF iterations" in log.getvalue() or "@RHF" in log.getvalue()

    def test_threads_and_memory_reach_psi4(self, monkeypatch):
        import psi4

        monkeypatch.setattr(pe, "_default_threads", lambda: 2)
        _res, log = self._run()
        assert "2 threads, 2000 MB" in log.getvalue()
        assert psi4.core.get_num_threads() == 2
        _res, log = self._run(options={"ncores": 1, "memory_mb": 1000})
        assert "1 thread, 1000 MB" in log.getvalue()
        assert psi4.core.get_num_threads() == 1

    @pytest.mark.skipif(not HAS_PYSCF, reason="PySCF not installed")
    def test_post_hf_ignores_density_fitting(self):
        """Same MP2 energy with the box ticked, and labelled as not fitted."""
        req = dict(method="MP2", basis="6-31G*")
        plain = self._run(options={"density_fit": False}, **req)[0]
        ticked = self._run(options={"density_fit": True}, **req)[0]
        assert ticked.energy_hartree == pytest.approx(plain.energy_hartree, abs=1e-8)
        assert ticked.to_session_result().density_fit is False

    @pytest.mark.skipif(not HAS_PYSCF, reason="PySCF not installed")
    @pytest.mark.parametrize(
        "method,basis,mult,charge",
        [
            ("RHF", "6-31G*", 1, 0),
            ("B3LYP", "6-31G*", 1, 0),
            ("MP2", "cc-pVDZ", 1, 0),
            ("UHF", "6-31G", 2, 1),
        ],
    )
    def test_matches_pyscf(self, method, basis, mult, charge):
        from quantui.engines import run_calc

        req = dict(method=method, basis=basis, multiplicity=mult, charge=charge)
        psi = self._run(**req)[0]
        ref = run_calc(_request(progress_stream=io.StringIO(), **req), "pyscf")
        assert psi.status == "success", psi.error
        # DFT grids differ between the codes; exact-integral HF/MP2 agree tightly.
        tol = 2e-4 if method == "B3LYP" else 1e-6
        assert psi.energy_hartree == pytest.approx(ref.energy_hartree, abs=tol)

    @pytest.mark.skipif(not HAS_PYSCF, reason="PySCF not installed")
    def test_mo_coeff_in_pyscf_order(self):
        from pyscf import gto

        native = self._run(basis="6-31G*")[0].to_session_result()
        mol = gto.M(atom=native.pyscf_mol_atom, basis=native.pyscf_mol_basis)
        c = np.asarray(native.mo_coeff)
        assert c.shape == (mol.nao, mol.nao)
        s = mol.intor("int1e_ovlp")
        np.testing.assert_allclose(c.T @ s @ c, np.eye(mol.nao), atol=1e-6)
        # Same orbitals as PySCF's own RHF (up to sign): compare densities.
        from pyscf import scf

        mf = scf.RHF(mol).run(verbose=0)
        nocc = mol.nelectron // 2
        d_psi4 = c[:, :nocc] @ c[:, :nocc].T
        d_pyscf = mf.mo_coeff[:, :nocc] @ mf.mo_coeff[:, :nocc].T
        np.testing.assert_allclose(d_psi4, d_pyscf, atol=1e-5)

    @pytest.mark.skipif(not HAS_PYSCF, reason="PySCF not installed")
    def test_uhf_mo_coeff_has_both_spins(self):
        res = self._run(method="UHF", basis="6-31G", charge=1, multiplicity=2)[0]
        native = res.to_session_result()
        c = np.asarray(native.mo_coeff)
        assert c.ndim == 3 and c.shape[0] == 2
        assert np.asarray(native.mo_energy_hartree).shape[0] == 2
        assert native.spin_square == pytest.approx(0.755, abs=0.01)

    def test_no_files_left_in_working_dir(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        self._run(method="CCSD(T)", basis="STO-3G")
        assert sorted(p.name for p in tmp_path.iterdir()) == []

    def test_geometry_opt(self):
        res, _ = self._run(calc_type="geometry_opt")
        assert res.status == "success", res.error
        opt = res.to_session_result()
        assert opt.converged
        assert opt.engine_id == "psi4"
        assert len(opt.trajectory) == len(opt.energies_hartree) == opt.n_steps + 1
        assert opt.energies_hartree[-1] <= opt.energies_hartree[0] + 1e-8

    def test_frequency(self):
        res, _ = self._run(calc_type="frequency")
        assert res.status == "success", res.error
        freq = res.to_session_result()
        assert len(freq.frequencies_cm1) == 3
        assert all(f > 1000 for f in freq.frequencies_cm1)
        assert freq.displacements is not None
        assert np.asarray(freq.displacements).shape == (3, 3, 3)
