"""NMR spin-spin coupling constants J: computation, storage, panel, batch."""

from __future__ import annotations

import io
import sys
from types import SimpleNamespace

import pytest

from quantui.molecule import Molecule
from quantui.nmr_plot import (
    first_order_lines,
    h_couplings_from_block,
    plot_nmr_spectrum,
)
from quantui.nmr_ssc import bond_count_matrix, coupled_pairs, coupling_label

try:
    import pyscf  # noqa: F401
    from pyscf.prop import ssc  # noqa: F401

    _HAVE_SSC = sys.platform != "win32"
except ImportError:
    _HAVE_SSC = False

needs_ssc = pytest.mark.skipif(not _HAVE_SSC, reason="pyscf-properties not available")

_CH4 = Molecule(
    ["C", "H", "H", "H", "H"],
    [
        [0.0, 0.0, 0.0],
        [0.6291, 0.6291, 0.6291],
        [-0.6291, -0.6291, 0.6291],
        [-0.6291, 0.6291, -0.6291],
        [0.6291, -0.6291, -0.6291],
    ],
)
# Ethanol-like fragment for bond counts: C1-C2, C1-H, C2-O, O-H.
_ETHANOL = Molecule(
    ["C", "C", "O", "H", "H", "H", "H", "H", "H"],
    [
        [-1.2124, -0.2353, 0.0000],
        [0.0000, 0.6789, 0.0000],
        [1.1806, -0.1190, 0.0000],
        [-2.1325, 0.3620, 0.0000],
        [-1.2006, -0.8801, 0.8848],
        [-1.2006, -0.8801, -0.8848],
        [0.0025, 1.3242, 0.8879],
        [0.0025, 1.3242, -0.8879],
        [1.9643, 0.4376, 0.0000],
    ],
)


def _block(pairs):
    return {
        "pairs": [
            {"atoms": list(a), "label": lab, "n_bonds": n, "j_hz": j}
            for a, lab, n, j in pairs
        ],
        "terms": ["FC", "SD", "PSO", "DSO"],
        "terms_note": "All four terms included.",
        "isotopes": {"H": "1H", "C": "13C"},
        "unit": "Hz",
    }


class TestHelpers:
    def test_pairs_only_h_and_c(self):
        pairs = coupled_pairs(_ETHANOL.atoms)
        assert all(
            _ETHANOL.atoms[i] != "O" and _ETHANOL.atoms[j] != "O" for i, j in pairs
        )
        assert len(pairs) == 8 * 7 // 2  # 2 C + 6 H

    def test_bond_counts(self):
        nb = bond_count_matrix(_ETHANOL.atoms, _ETHANOL.coordinates)
        assert nb[0][3] == 1  # C1-H
        assert nb[3][4] == 2  # geminal H-H
        assert nb[3][6] == 3  # vicinal H-C-C-H
        assert nb[3][8] == 4  # H-C-C-O-H

    def test_labels(self):
        assert coupling_label(1) == "¹J"
        assert coupling_label(3) == "³J"
        assert coupling_label(None) == "J"

    def test_h_couplings_skip_carbon_pairs(self):
        block = _block([((0, 1), "C1–H2", 1, 125.0), ((1, 2), "H2–H3", 2, -12.0)])
        assert h_couplings_from_block(block) == {(1, 2): -12.0}
        assert h_couplings_from_block(None) == {}


class TestFirstOrder:
    def test_ethyl_triplet_and_quartet(self):
        groups = [[0, 1, 2], [3, 4]]  # CH3, CH2
        j = {(a, b): 7.0 for a in (0, 1, 2) for b in (3, 4)}
        j[(0, 1)] = -12.0  # inside a group: not seen
        ch3 = first_order_lines(groups, j, 0, spectrometer_mhz=400.0)
        ch2 = first_order_lines(groups, j, 1, spectrometer_mhz=400.0)
        assert [w for _, w in ch3] == pytest.approx([0.25, 0.5, 0.25])
        assert [w for _, w in ch2] == pytest.approx([1 / 8, 3 / 8, 3 / 8, 1 / 8])
        assert ch3[1][0] - ch3[0][0] == pytest.approx(7.0 / 400.0)
        assert ch3[1][0] == pytest.approx(0.0)

    def test_small_coupling_does_not_split(self):
        lines = first_order_lines([[0], [1]], {(0, 1): 0.2}, 0)
        assert lines == [(0.0, 1.0)]

    def test_plot_splits_only_with_couplings(self):
        shifts = [(0, 1.2), (1, 1.2), (2, 1.21), (3, 3.6), (4, 3.6)]
        symbols = ["H"] * 5
        j = {(a, b): 7.0 for a in (0, 1, 2) for b in (3, 4)}
        plain = plot_nmr_spectrum(shifts, symbols)
        split = plot_nmr_spectrum(shifts, symbols, h_couplings=j)
        n_plain = sum(1 for x in plain.data[0].x if x is None)
        n_split = sum(1 for x in split.data[0].x if x is None)
        assert (n_plain, n_split) == (2, 3 + 4)
        assert split.layout.annotations  # says it is first order at 400 MHz


@needs_ssc
class TestCompute:
    def test_ch4_terms_and_flag(self):
        from quantui.nmr_calc import run_nmr_calc

        r = run_nmr_calc(
            _CH4, "RHF", "6-31G", progress_stream=io.StringIO(), j_couplings=True
        )
        block = r.j_couplings
        assert block["terms"] == ["FC", "SD", "PSO", "DSO"]
        assert len(block["pairs"]) == 10
        ch = [p for p in block["pairs"] if p["label"].startswith("C1")]
        hh = [p for p in block["pairs"] if not p["label"].startswith("C1")]
        assert all(p["n_bonds"] == 1 for p in ch)
        assert all(p["n_bonds"] == 2 for p in hh)
        # pyscf.prop.ssc RHF/6-31G at this geometry: 169.56 Hz and -37.21 Hz
        assert ch[0]["j_hz"] == pytest.approx(169.564, abs=0.01)
        assert hh[0]["j_hz"] == pytest.approx(-37.209, abs=0.01)
        for p in block["pairs"]:
            terms = p["fc_hz"] + p["sd_hz"] + p["pso_hz"] + p["dso_hz"]
            assert terms == pytest.approx(p["j_hz"])
            assert abs(p["fc_hz"]) > abs(p["sd_hz"])

        plain = run_nmr_calc(_CH4, "RHF", "STO-3G", progress_stream=io.StringIO())
        assert plain.j_couplings is None

    def test_open_shell_reference_refused(self):
        from pyscf import gto, scf

        from quantui.nmr_ssc import ssc_unsupported_reason

        mf = scf.UHF(gto.M(atom="H 0 0 0; H 0 0 0.74", basis="sto-3g", verbose=0))
        assert "closed-shell" in ssc_unsupported_reason(mf)


class TestStorageAndBatch:
    def test_payload_carries_block(self):
        from quantui.backends.worker_payload import nmr_result_payload

        block = _block([((0, 1), "C1–H2", 1, 125.0)])
        res = SimpleNamespace(
            converged=True,
            method="RHF",
            basis="STO-3G",
            formula="CH4",
            atom_symbols=list(_CH4.atoms),
            shielding_iso_ppm=[190.0, 31.0, 31.0, 31.0, 31.0],
            chemical_shifts_ppm={0: 0.0},
            reference_compound="TMS",
            reference_key="RHF/STO-3G",
            is_fallback_reference=False,
            j_couplings=block,
        )
        assert nmr_result_payload(res)["spectra"]["nmr"]["j_couplings"] == block

    def test_batch_option_is_known_and_boolean(self):
        from quantui.backends.base import CalculationRequest
        from quantui.backends.batch_input import check_options

        req = CalculationRequest(
            request_id="j",
            calc_type="nmr",
            method="RHF",
            basis="STO-3G",
            charge=0,
            multiplicity=1,
            molecule={"atoms": ["H", "H"], "coordinates": [[0, 0, 0], [0, 0, 0.74]]},
            options={"j_couplings": "yes"},
        )
        assert check_options(req) == []
        assert req.options["j_couplings"] is True


@pytest.fixture
def app():
    from quantui.app import QuantUIApp

    a = QuantUIApp()
    a._set_molecule(_CH4)
    a.calc_type_dd.value = "NMR Shielding"
    return a


class TestApp:
    def test_checkbox_in_nmr_options_and_request(self, app):
        from quantui.backends.dispatch import build_calculation_request

        assert app._nmr_j_cb in app.calc_extra_opts.children
        assert "j_couplings" not in build_calculation_request(app).options
        app._nmr_j_cb.value = True
        assert build_calculation_request(app).options["j_couplings"] is True

    def test_history_reload_shows_table_and_split_toggle(self, app, tmp_path):
        from quantui.results_storage import save_result

        block = _block(
            [
                ((0, 1), "C1–H2", 1, 125.0),
                ((1, 2), "H2–H3", 2, -12.4),
            ]
        )
        res = SimpleNamespace(
            formula="CH4",
            method="B3LYP",
            basis="6-31G*",
            energy_hartree=-40.5,
            converged=True,
        )
        spectra = {
            "nmr": {
                "atom_symbols": list(_CH4.atoms),
                "shielding_iso_ppm": [190.0, 31.0, 31.0, 31.0, 31.0],
                "chemical_shifts_ppm": {
                    "0": 0.2,
                    "1": 0.9,
                    "2": 1.4,
                    "3": 0.9,
                    "4": 0.9,
                },
                "reference_compound": "TMS",
                "j_couplings": block,
            }
        }
        saved = save_result(res, results_dir=tmp_path, calc_type="nmr", spectra=spectra)
        ctx = app._build_history_context(saved)
        app._apply_analysis_context(ctx)
        assert "NMR" in app._ana_available
        assert "Spin-spin couplings J" in app._nmr_summary.value
        assert "¹J" in app._nmr_summary.value and "-12.40" in app._nmr_summary.value
        assert app._nmr_split_cb.layout.display == ""
        before = sum(1 for x in app._last_nmr_fig.data[0].x if x is None)
        app._nmr_split_cb.value = True
        after = sum(1 for x in app._last_nmr_fig.data[0].x if x is None)
        assert after > before

    def test_result_without_j_hides_toggle(self, app, tmp_path):
        from quantui.results_storage import save_result

        res = SimpleNamespace(
            formula="CH4", method="RHF", basis="STO-3G", converged=True
        )
        spectra = {
            "nmr": {
                "atom_symbols": list(_CH4.atoms),
                "shielding_iso_ppm": [190.0, 31.0, 31.0, 31.0, 31.0],
                "chemical_shifts_ppm": {"1": 0.9},
                "reference_compound": "TMS",
            }
        }
        saved = save_result(res, results_dir=tmp_path, calc_type="nmr", spectra=spectra)
        app._apply_analysis_context(app._build_history_context(saved))
        assert app._nmr_split_cb.layout.display == "none"
        assert "Spin-spin" not in app._nmr_summary.value

    @needs_ssc
    def test_run_saves_couplings(self, app, tmp_path, monkeypatch):
        from quantui.results_storage import list_results, load_result

        monkeypatch.setenv("QUANTUI_RESULTS_DIR", str(tmp_path))
        app.method_dd.value = "RHF"
        app.basis_dd.value = "STO-3G"
        app._freq_preopt_cb.value = False
        app._nmr_j_cb.value = True
        app._do_run()
        saved = list_results(tmp_path)
        assert saved
        nmr = load_result(saved[0])["spectra"]["nmr"]
        assert len(nmr["j_couplings"]["pairs"]) == 10
        assert "Spin-spin couplings J" in app._nmr_summary.value
