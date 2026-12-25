"""SCF stability analysis and broken-symmetry starts (quantui.scf_stability)."""

from __future__ import annotations

import io
from types import SimpleNamespace

import numpy as np
import pytest

from quantui.scf_stability import (
    StabilityResult,
    _verdict,
    parse_flip_atoms,
)

H2_STRETCHED = [[0.0, 0.0, 0.0], [0.0, 0.0, 2.5]]
WATER = [[0.0, 0.0, 0.1173], [0.0, 0.7572, -0.4692], [0.0, -0.7572, -0.4692]]


class TestParseFlipAtoms:
    def test_one_based_to_sorted_zero_based(self):
        assert parse_flip_atoms("3, 1  2,3", 4) == [0, 1, 2]

    @pytest.mark.parametrize("text", ["", "0", "5", "a"])
    def test_rejects_bad_input(self, text):
        with pytest.raises(ValueError):
            parse_flip_atoms(text, 4)


class TestVerdict:
    def test_stable(self):
        res = StabilityResult(
            checked=True, variant="RHF", internal_stable=True, external_stable=True
        )
        msg = _verdict(res)
        assert "Stable" in msg and "No lower UHF" in msg

    def test_followed_internal_reports_lowering(self):
        res = StabilityResult(
            checked=True,
            variant="UHF",
            internal_stable=True,
            followed_steps=1,
            energy_before_hartree=-1.0,
            energy_after_hartree=-1.01,
        )
        assert "6.28 kcal/mol lower" in _verdict(res)

    def test_external_reports_unrestricted(self):
        res = StabilityResult(
            checked=True,
            variant="RKS",
            internal_stable=True,
            external_stable=False,
            energy_after_hartree=-1.0,
            unrestricted_energy_hartree=-1.1,
            unrestricted_spin_square=0.9,
        )
        msg = _verdict(res)
        assert "spin-polarized UKS" in msg and "rerun with UKS" in msg


@pytest.fixture
def pyscf():
    return pytest.importorskip("pyscf")


def _h2(basis="6-31G"):
    from pyscf import gto

    return gto.M(atom="H 0 0 0; H 0 0 2.5", basis=basis, verbose=0)


class TestCheckStability:
    def test_stretched_h2_rhf_external_instability(self, pyscf):
        from pyscf import scf

        from quantui.scf_stability import check_stability

        mf = scf.RHF(_h2())
        mf.kernel()
        e_rhf = mf.e_tot
        mf2, res = check_stability(mf, stream=io.StringIO())
        assert mf2 is mf
        assert res.checked and res.internal_stable is True
        assert res.external_stable is False
        # Restricted result is kept; the UHF one is reported.
        assert mf.e_tot == pytest.approx(e_rhf)
        assert res.unrestricted_energy_hartree < e_rhf - 0.1
        assert 0.9 < res.unrestricted_spin_square < 1.0
        assert "spin-polarized UHF" in res.message

    def test_stretched_h2_rks_reports_the_uks_solution(self, pyscf):
        """The lower solution of an RKS run must be Kohn-Sham too: its energy
        is the broken-symmetry UKS energy, not the Hartree-Fock UHF one."""
        from pyscf import dft

        from quantui.scf_stability import check_stability

        mol = _h2()
        mf = dft.RKS(mol, xc="b3lyp")
        mf.kernel()
        e_rks = mf.e_tot
        _, res = check_stability(mf, stream=io.StringIO())
        assert res.variant == "RKS"
        assert res.external_stable is False
        assert mf.e_tot == pytest.approx(e_rks)

        ref = dft.UKS(mol, xc="b3lyp")
        dm = ref.get_init_guess()
        dm[0][0, 0] += 0.5
        dm[1][0, 0] -= 0.5
        ref.kernel(dm0=dm)
        assert ref.e_tot < e_rks - 0.01  # the guess did break the symmetry
        assert res.unrestricted_energy_hartree == pytest.approx(ref.e_tot, abs=1e-6)
        assert "spin-polarized UKS" in res.message

    def test_singlet_o2_rks_is_not_called_stable(self, pyscf):
        """Closed-shell B3LYP O2 has a lower spin-polarized UKS solution; a
        Hartree-Fock energy (higher than the DFT one) must not hide it."""
        from pyscf import dft, gto

        from quantui.scf_stability import check_stability

        mol = gto.M(atom="O 0 0 0; O 0 0 1.21", basis="6-31g", verbose=0)
        mf = dft.RKS(mol, xc="b3lyp")
        mf.kernel()
        _, res = check_stability(mf, stream=io.StringIO())
        assert res.external_stable is False
        assert res.unrestricted_energy_hartree < mf.e_tot - 0.01
        assert 0.9 < res.unrestricted_spin_square < 1.1
        assert "No lower UKS" not in res.message

    def test_internal_instability_is_followed(self, pyscf):
        """UHF from the default guess lands on the RHF-like saddle point at
        2.5 Å; following the internal instability reaches the real UHF
        minimum."""
        from pyscf import scf

        from quantui.scf_stability import check_stability

        mf = scf.UHF(_h2())
        mf.kernel()
        e0 = mf.e_tot
        _, res = check_stability(mf, stream=io.StringIO())
        assert res.followed_steps >= 1
        assert res.internal_stable is True
        assert res.external_stable is None  # not applicable to UHF
        assert mf.e_tot < e0 - 0.1
        assert "lower" in res.message

    def test_water_is_stable(self, pyscf):
        from pyscf import gto, scf

        from quantui.scf_stability import check_stability

        mol = gto.M(
            atom=[("O", WATER[0]), ("H", WATER[1]), ("H", WATER[2])],
            basis="sto-3g",
            verbose=0,
        )
        mf = scf.RHF(mol)
        mf.kernel()
        _, res = check_stability(mf)
        assert res.internal_stable and res.external_stable
        assert res.followed_steps == 0
        assert res.unrestricted_energy_hartree is None

    def test_unconverged_is_not_checked(self):
        mf = SimpleNamespace(converged=False)
        _, res = check_stability_import()(mf)
        assert res.checked is False and "did not converge" in res.message


def check_stability_import():
    from quantui.scf_stability import check_stability

    return check_stability


class TestBrokenSymmetryDensity:
    def test_swaps_only_flipped_atom_blocks(self, pyscf):
        from pyscf import gto, scf

        from quantui.scf_stability import broken_symmetry_density

        mol = gto.M(atom="H 0 0 0; H 0 0 2.5", basis="6-31G", spin=2, verbose=0)
        mf = scf.UHF(mol)
        mf.kernel()
        dm = np.asarray(mf.make_rdm1())
        bs = broken_symmetry_density(mf, [1])
        p0, p1 = mol.aoslice_by_atom()[1][2:]
        q0, q1 = mol.aoslice_by_atom()[0][2:]
        assert np.allclose(bs[0, p0:p1, p0:p1], dm[1, p0:p1, p0:p1])
        assert np.allclose(bs[1, p0:p1, p0:p1], dm[0, p0:p1, p0:p1])
        assert np.allclose(bs[:, q0:q1, q0:q1], dm[:, q0:q1, q0:q1])

    def test_restricted_density_refused(self, pyscf):
        from pyscf import gto, scf

        from quantui.scf_stability import broken_symmetry_density

        mf = scf.RHF(gto.M(atom="H 0 0 0; H 0 0 0.74", basis="sto-3g", verbose=0))
        mf.kernel()
        with pytest.raises(ValueError):
            broken_symmetry_density(mf, [0])


class TestRunInSession:
    def _mol(self, coords=H2_STRETCHED):
        from quantui import Molecule

        return Molecule(["H", "H"], coords)

    def test_stability_fields_on_result(self, pyscf):
        from quantui.session_calc import run_in_session

        r = run_in_session(
            self._mol(),
            "RHF",
            "6-31G",
            verbose=0,
            stability_check=True,
            progress_stream=io.StringIO(),
        )
        assert r.scf_variant == "RHF"
        assert r.scf_stability["external_stable"] is False
        assert r.scf_stability["unrestricted_energy_hartree"] < r.energy_hartree
        assert r.broken_symmetry is None

    def test_default_is_unchanged(self, pyscf):
        from quantui.session_calc import run_in_session

        r = run_in_session(self._mol(), "RHF", "6-31G", verbose=0)
        assert r.scf_stability is None and r.broken_symmetry is None

    def test_broken_symmetry_singlet_below_triplet(self, pyscf):
        from quantui.session_calc import run_in_session

        r = run_in_session(
            self._mol(),
            "B3LYP",
            "6-31G",
            verbose=0,
            broken_symmetry={"flip_atoms": [1], "high_spin_multiplicity": 3},
            progress_stream=io.StringIO(),
        )
        assert r.scf_variant == "UKS"  # forced unrestricted for a singlet
        bs = r.broken_symmetry
        assert bs["flip_atoms"] == [1] and bs["high_spin_multiplicity"] == 3
        assert r.energy_hartree < bs["high_spin_energy_hartree"]
        assert 0.5 < r.spin_square < 1.1

    @pytest.mark.parametrize("mult", [1, 2])
    def test_bad_high_spin_multiplicity(self, pyscf, mult):
        from quantui.session_calc import run_in_session

        with pytest.raises((ValueError, RuntimeError)):
            run_in_session(
                self._mol(),
                "UHF",
                "6-31G",
                verbose=0,
                broken_symmetry={"flip_atoms": [1], "high_spin_multiplicity": mult},
            )

    def test_post_hf_refused(self, pyscf):
        from quantui.session_calc import run_in_session

        with pytest.raises((ValueError, RuntimeError)):
            run_in_session(
                self._mol(),
                "MP2",
                "6-31G",
                verbose=0,
                broken_symmetry={"flip_atoms": [1], "high_spin_multiplicity": 3},
            )


class TestPersistenceAndDisplay:
    STAB = {
        "checked": True,
        "variant": "RHF",
        "message": "Stable: no lower RHF solution nearby.",
    }
    BS = {
        "flip_atoms": [1],
        "high_spin_multiplicity": 3,
        "high_spin_energy_hartree": -1.0,
    }

    def test_card_rows(self):
        from quantui.app_formatters import _result_extra_rows

        data = {"scf_stability": self.STAB, "broken_symmetry": self.BS}
        html = _result_extra_rows(data.get)
        assert "SCF stability" in html and "no lower RHF" in html
        assert "Broken-symmetry start" in html and "atom(s) 2" in html

    def test_no_rows_when_absent(self):
        from quantui.app_formatters import _result_extra_rows

        html = _result_extra_rows({}.get)
        assert "SCF stability" not in html and "Broken-symmetry" not in html

    def test_saved_and_worker_payload(self, tmp_path):
        from quantui.backends.worker_payload import session_result_payload
        from quantui.results_storage import load_result, save_result

        r = SimpleNamespace(
            formula="H2",
            method="RHF",
            basis="6-31G",
            energy_hartree=-1.0,
            converged=True,
            scf_stability=self.STAB,
            broken_symmetry=self.BS,
        )
        data = load_result(save_result(r, results_dir=tmp_path))
        assert data["scf_stability"] == self.STAB
        assert data["broken_symmetry"] == self.BS
        payload = session_result_payload(
            SimpleNamespace(
                **vars(r),
                homo_lumo_gap_ev=None,
                n_iterations=1,
            )
        )
        assert payload["scf_stability"] == self.STAB
        assert payload["broken_symmetry"] == self.BS

    def test_batch_accepts_the_options(self):
        from quantui.backends.batch_input import CALC_OPTION_KEYS

        assert {"stability_check", "broken_symmetry"} <= CALC_OPTION_KEYS[
            "single_point"
        ]


class TestAppOptions:
    def _app(self, stab=False, bs=False, atoms="2", mult=3):
        return SimpleNamespace(
            _stab_cb=SimpleNamespace(value=stab),
            _bs_cb=SimpleNamespace(value=bs),
            _bs_atoms_txt=SimpleNamespace(value=atoms),
            _bs_mult_si=SimpleNamespace(value=mult),
        )

    def test_nothing_ticked(self):
        from quantui.app_scf_options import scf_run_options

        assert scf_run_options(self._app(), 2) == {}

    def test_both(self):
        from quantui.app_scf_options import scf_run_options

        opts = scf_run_options(self._app(stab=True, bs=True, atoms="2"), 2)
        assert opts == {
            "stability_check": True,
            "broken_symmetry": {"flip_atoms": [1], "high_spin_multiplicity": 3},
        }

    def test_bad_atoms_raise(self):
        from quantui.app_scf_options import scf_run_options

        with pytest.raises(ValueError):
            scf_run_options(self._app(bs=True, atoms="9"), 2)

    def test_app_shows_box_for_single_point_only(self):
        pytest.importorskip("pyscf")
        from quantui.app import QuantUIApp

        app = QuantUIApp()
        app.calc_type_dd.value = "Single Point"
        assert app._scf_options_box in app.calc_extra_opts.children
        app.calc_type_dd.value = "Frequency"
        assert app._scf_options_box not in app.calc_extra_opts.children
        assert app._bs_detail.layout.display == "none"
        app._bs_cb.value = True
        assert app._bs_detail.layout.display == ""
