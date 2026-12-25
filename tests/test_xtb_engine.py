"""Tests for the xTB (tblite) engine adapter (M-XTB phase 1).

Unit tests run everywhere; the real-tblite tests skip without tblite.
"""

from __future__ import annotations

import importlib.util
import io
from unittest.mock import patch

import numpy as np
import pytest

from quantui.engines import (
    EngineRequest,
    EngineUnavailableError,
    UnsupportedCapabilityError,
    XtbEngine,
    resolve_engine,
    run_calc,
)
from quantui.engines import xtb_engine as xe

HAS_TBLITE = importlib.util.find_spec("tblite") is not None
HAS_ASE = importlib.util.find_spec("ase") is not None
HAS_PYSCF = importlib.util.find_spec("pyscf") is not None

WATER = {
    "atoms": ["O", "H", "H"],
    "coordinates": [[0.0, 0.0, 0.117], [0.0, 0.757, -0.467], [0.0, -0.757, -0.467]],
}


def _request(**kw) -> EngineRequest:
    data = dict(
        request_id="t",
        calc_type="single_point",
        method="GFN2-xTB",
        basis=xe.XTB_BASIS,
        charge=0,
        multiplicity=1,
        molecule=WATER,
        progress_stream=io.StringIO(),
    )
    data.update(kw)
    return EngineRequest(**data)


class TestRegistry:
    def test_auto_never_picks_xtb(self):
        with (
            patch("quantui.engines.build_pyscf_engine", return_value=None),
            patch("quantui.engines.build_pyfock_engine", return_value=None),
            patch("quantui.engines.build_psi4_engine", return_value=None),
            patch("quantui.engines.build_xtb_engine", return_value=XtbEngine()),
        ):
            with pytest.raises(EngineUnavailableError):
                resolve_engine("auto")

    def test_explicit_choice_resolves(self):
        with patch("quantui.engines.build_xtb_engine", return_value=XtbEngine()):
            assert resolve_engine("xtb").engine_id == "xtb"

    def test_build_none_without_tblite(self):
        with patch.object(xe, "_AVAILABLE", False):
            assert xe.build_xtb_engine() is None
            assert xe.is_xtb_available() is False


class TestCapabilities:
    def test_handshake(self):
        caps = XtbEngine().capabilities()
        assert caps.engine_id == "xtb"
        assert caps.supported_methods == ("GFN2-xTB", "GFN1-xTB")
        assert caps.supported_basis_sets == ("built-in",)
        assert caps.supports_solvent is False
        assert caps.supports_gpu is False
        assert caps.supports_checkpoint_warm_start is False
        assert caps.supports_orbital_export is False

    def test_no_ase_drops_geometry_opt(self):
        with patch.object(xe, "_ASE_AVAILABLE", False):
            caps = XtbEngine().capabilities()
        assert "geometry_opt" not in caps.supported_calc_types
        assert "frequency" in caps.supported_calc_types


class TestValidation:
    @pytest.mark.parametrize(
        "kw",
        [
            {"calc_type": "tddft"},
            {"method": "B3LYP"},
            {"basis": "STO-3G"},
            {"solvent": "water"},
        ],
    )
    def test_rejects(self, kw):
        with pytest.raises(UnsupportedCapabilityError):
            XtbEngine().run(_request(**kw))

    def test_rejects_bad_multiplicity(self):
        with pytest.raises(UnsupportedCapabilityError, match="multiplicity"):
            XtbEngine().run(_request(multiplicity=2))

    def test_rejects_beyond_radon(self):
        mol = {"atoms": ["U", "O", "O"], "coordinates": WATER["coordinates"]}
        with pytest.raises(UnsupportedCapabilityError, match="radon|Z="):
            XtbEngine().run(_request(molecule=mol))


class TestHelpers:
    def test_gap_closed_shell(self):
        eps = np.array([-1.0, -0.5, 0.1, 0.4])
        gap = xe._gap_ev(eps, 2, 2)
        assert gap == pytest.approx(0.6 * xe._HARTREE_TO_EV)

    def test_gap_doublet_is_above_somo(self):
        eps = np.array([-1.0, -0.5, 0.1, 0.4])
        gap = xe._gap_ev(eps, 2, 1)
        assert gap == pytest.approx(0.6 * xe._HARTREE_TO_EV)

    def test_gap_triplet_is_above_both_somos(self):
        """Two unpaired electrons: HOMO is the upper singly occupied orbital,
        LUMO the first empty one (this gave a zero or negative gap)."""
        eps = np.array([-1.0, -0.5, -0.4, 0.1, 0.4])
        gap = xe._gap_ev(eps, 3, 1)
        assert gap == pytest.approx(0.5 * xe._HARTREE_TO_EV)

    def test_gap_none_without_an_empty_orbital(self):
        assert xe._gap_ev(np.array([-1.0, -0.5]), 2, 2) is None

    def test_harmonic_analysis_diatomic(self):
        # One bond stretch, k = 0.5 Eh/Bohr², two unit masses.
        k = 0.5
        h = np.zeros((6, 6))
        h[2, 2] = h[5, 5] = k
        h[2, 5] = h[5, 2] = -k
        freqs, modes, ints = xe.harmonic_analysis(
            h, [1.0, 1.0], [[0, 0, 0], [0, 0, 1.0]], np.zeros((6, 3))
        )
        assert len(freqs) == 1  # linear: 3N - 5
        mu = 0.5
        assert freqs[0] == pytest.approx(np.sqrt(k / mu) * xe._AU_TO_CM1, rel=1e-8)
        assert ints == [pytest.approx(0.0)]
        assert np.linalg.norm(modes[0]) == pytest.approx(1.0)

    @pytest.mark.skipif(not HAS_PYSCF, reason="PySCF not installed")
    def test_harmonic_analysis_matches_pyscf(self):
        from pyscf import gto, scf
        from pyscf.hessian import thermo

        mol = gto.M(
            atom=[(a, c) for a, c in zip(WATER["atoms"], WATER["coordinates"])],
            basis="sto-3g",
            verbose=0,
        )
        mf = scf.RHF(mol).run()
        hess = mf.Hessian().kernel()  # (N, N, 3, 3)
        n = mol.natm
        h = hess.transpose(0, 2, 1, 3).reshape(3 * n, 3 * n)
        ref = thermo.harmonic_analysis(mol, hess)["freq_wavenumber"]
        masses = mol.atom_mass_list(isotope_avg=True)
        freqs, _, _ = xe.harmonic_analysis(h, masses, WATER["coordinates"])
        np.testing.assert_allclose(sorted(freqs), sorted(np.real(ref)), atol=1e-3)


@pytest.mark.skipif(not HAS_TBLITE, reason="tblite not installed")
class TestRealTblite:
    def test_single_point_water(self):
        result = run_calc(_request(), preferred="xtb")
        assert result.status == "success"
        # GFN2-xTB water at this geometry (xtb-python 22.1 gives -5.0703758973).
        assert result.energy_hartree == pytest.approx(-5.07037590, abs=1e-6)
        native = result.native_result
        assert native.engine_id == "xtb"
        assert native.mulliken_charges[0] < 0
        assert sum(native.mulliken_charges) == pytest.approx(0.0, abs=1e-6)
        assert native.dipole_moment_debye == pytest.approx(2.266, abs=0.01)
        assert native.mo_coeff is None
        assert native.bond_orders and {
            (b["i"], b["j"]) for b in native.bond_orders
        } >= {
            (0, 1),
            (0, 2),
        }
        assert 10 < result.homo_lumo_gap_ev < 20

    def test_open_shell_bond_orders_are_the_total(self):
        # H2O+ (doublet): both O-H bonds the same, the value the xtb program
        # prints in its wbo file (0.7656), not twice it on one bond only.
        result = run_calc(
            _request(charge=1, multiplicity=2, molecule=WATER), preferred="xtb"
        )
        bo = {(b["i"], b["j"]): b["mayer"] for b in result.native_result.bond_orders}
        assert bo[(0, 1)] == pytest.approx(bo[(0, 2)], abs=1e-4)
        assert bo[(0, 1)] == pytest.approx(0.766, abs=0.01)

    def test_gfn1_differs(self):
        e1 = run_calc(_request(method="GFN1-xTB"), preferred="xtb").energy_hartree
        assert e1 == pytest.approx(-5.76864887, abs=1e-6)

    def test_open_shell(self):
        mol = {"atoms": ["O", "H"], "coordinates": [[0, 0, 0], [0, 0, 0.97]]}
        result = run_calc(_request(molecule=mol, multiplicity=2), preferred="xtb")
        assert result.status == "success"
        assert result.native_result.multiplicity == 2

    @pytest.mark.skipif(not HAS_ASE, reason="ASE not installed")
    def test_geometry_opt_and_frequency(self):
        opt = run_calc(
            _request(calc_type="geometry_opt", options={"fmax": 0.01}),
            preferred="xtb",
        ).native_result
        assert opt.converged
        assert opt.energies_hartree[-1] <= opt.energies_hartree[0]
        assert len(opt.trajectory) == opt.n_steps + 1
        freq = run_calc(
            _request(
                calc_type="frequency",
                molecule={
                    "atoms": list(opt.molecule.atoms),
                    "coordinates": [list(c) for c in opt.molecule.coordinates],
                },
            ),
            preferred="xtb",
        ).native_result
        assert len(freq.frequencies_cm1) == 3
        # GFN2-xTB water: bend ~1540, stretches ~3640 cm⁻¹.
        assert freq.frequencies_cm1[0] == pytest.approx(1541, abs=5)
        assert freq.frequencies_cm1[2] == pytest.approx(3643, abs=10)
        assert len(freq.ir_intensities) == 3 and freq.ir_intensities[0] > 50
        assert np.asarray(freq.displacements).shape == (3, 3, 3)
        assert freq.zpve_hartree == pytest.approx(0.0201, abs=5e-4)

    @pytest.mark.skipif(not HAS_ASE, reason="ASE not installed")
    def test_frozen_atom_stays_put(self):
        opt = run_calc(
            _request(calc_type="geometry_opt", options={"frozen_atoms": [0]}),
            preferred="xtb",
        ).native_result
        np.testing.assert_allclose(
            opt.molecule.coordinates[0], WATER["coordinates"][0], atol=1e-10
        )
        assert opt.frozen_atoms == [0]
