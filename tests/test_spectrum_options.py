"""IR display options (scale factor, line shape, transmittance) and the
UV-Vis energy axis: the numbers in the pure helpers plus light app wiring."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from quantui.ir_plot import (
    broadened_spectrum,
    line_profile,
    plot_ir_spectrum,
    scale_frequencies,
    transmittance_percent,
)

FREQS = [-120.0, 1000.0, 1600.0, 3000.0]  # one imaginary mode
INTS = [5.0, 40.0, 10.0, 80.0]


# ── Pure helpers ─────────────────────────────────────────────────────────────


class TestScaleFrequencies:
    def test_multiplies_every_mode(self):
        assert scale_frequencies(FREQS, 0.96) == pytest.approx(
            [-115.2, 960.0, 1536.0, 2880.0]
        )

    def test_one_is_identity(self):
        assert scale_frequencies(FREQS, 1.0) == FREQS

    @pytest.mark.parametrize("bad", [0.0, -0.9, float("nan")])
    def test_rejects_non_positive(self, bad):
        with pytest.raises(ValueError):
            scale_frequencies(FREQS, bad)


class TestLineProfile:
    x = np.linspace(-2000.0, 2000.0, 400001)  # 0.01 cm⁻¹ step

    @pytest.mark.parametrize("shape", ["lorentzian", "gaussian"])
    def test_unit_height_and_fwhm(self, shape):
        fwhm = 20.0
        pts = np.array([0.0, fwhm / 2, -fwhm / 2])
        assert line_profile(pts, 0.0, fwhm, shape) == pytest.approx([1.0, 0.5, 0.5])

    def test_areas(self):
        fwhm = 20.0
        dx = self.x[1] - self.x[0]
        area_g = float(np.sum(line_profile(self.x, 0.0, fwhm, "gaussian")) * dx)
        area_l = float(np.sum(line_profile(self.x, 0.0, fwhm, "lorentzian")) * dx)
        assert area_g == pytest.approx(fwhm * math.sqrt(math.pi / (4 * math.log(2))))
        # Finite window cuts a little of the Lorentzian's 1/x² tail.
        assert area_l == pytest.approx(math.pi * fwhm / 2, rel=5e-3)
        assert area_l > area_g

    def test_bad_inputs(self):
        with pytest.raises(ValueError):
            line_profile(self.x, 0.0, 0.0)
        with pytest.raises(ValueError):
            line_profile(self.x, 0.0, 10.0, "voigt")

    def test_broadened_sum_keeps_isolated_peak_heights(self):
        x = np.array([1000.0, 3000.0])
        for shape in ("lorentzian", "gaussian"):
            y = broadened_spectrum(x, [1000.0, 3000.0], [40.0, 80.0], 10.0, shape)
            assert y == pytest.approx([40.0, 80.0], rel=1e-3)


class TestTransmittance:
    def test_strongest_band_is_ten_percent(self):
        t = transmittance_percent([0.0, 20.0, 80.0])
        assert t == pytest.approx([100.0, 100 * 10 ** (-0.25), 10.0])

    def test_all_zero_is_fully_transmitting(self):
        assert transmittance_percent([0.0, 0.0]) == pytest.approx([100.0, 100.0])

    def test_bigger_absorbance_means_lower_transmittance(self):
        t = transmittance_percent([1.0, 2.0, 3.0])
        assert t[0] > t[1] > t[2]


# ── plot_ir_spectrum ─────────────────────────────────────────────────────────


class TestIRFigure:
    def test_scaled_sticks_and_provenance(self):
        fig = plot_ir_spectrum(FREQS, INTS, scale_factor=0.96)
        peaks = fig.data[-1]
        assert list(peaks.x) == pytest.approx([960.0, 1536.0, 2880.0])
        assert "scaled × 0.96" in fig.layout.xaxis.title.text
        assert fig.layout.meta["frequency_scale_factor"] == 0.96
        assert "Unscaled: 1000.0" in peaks.customdata[0]

    def test_unscaled_title_unchanged(self):
        fig = plot_ir_spectrum(FREQS, INTS)
        assert fig.layout.xaxis.title.text == "Wavenumber (cm⁻¹)"
        assert fig.layout.meta["frequency_scale_factor"] == 1.0
        assert fig.data[-1].customdata is None

    def test_broadened_scaled_peak_moves(self):
        fig = plot_ir_spectrum([3000.0], [80.0], mode="broadened", scale_factor=0.9)
        x, y = np.asarray(fig.data[0].x), np.asarray(fig.data[0].y)
        assert x[int(np.argmax(y))] == pytest.approx(2700.0, abs=1.0)

    def test_gaussian_same_height_narrower_wings(self):
        lor = plot_ir_spectrum([2000.0], [50.0], mode="broadened", fwhm=20.0)
        gau = plot_ir_spectrum(
            [2000.0], [50.0], mode="broadened", fwhm=20.0, lineshape="gaussian"
        )
        y_l, y_g = np.asarray(lor.data[0].y), np.asarray(gau.data[0].y)
        assert y_l.max() == pytest.approx(50.0) and y_g.max() == pytest.approx(50.0)
        x = np.asarray(lor.data[0].x)
        wing = int(np.argmin(abs(x - 2060.0)))
        assert y_g[wing] < y_l[wing]
        assert gau.layout.meta["lineshape"] == "gaussian"

    def test_transmittance_sticks_hang_from_100(self):
        fig = plot_ir_spectrum(FREQS, INTS, yaxis_mode="transmittance")
        sticks, peaks = fig.data
        assert list(sticks.y[:2]) == [100.0, pytest.approx(100 * 10 ** (-0.5))]
        assert min(peaks.y) == pytest.approx(10.0)
        assert fig.layout.yaxis.title.text == "Transmittance (%)"

    def test_transmittance_broadened(self):
        fig = plot_ir_spectrum(
            FREQS, INTS, mode="broadened", yaxis_mode="transmittance"
        )
        y = np.asarray(fig.data[0].y)
        assert y.min() == pytest.approx(10.0)
        assert y.max() <= 100.0 and y.max() > 99.0


# ── UV-Vis energy axis (pure) ────────────────────────────────────────────────


class TestUVEnergyAxis:
    def test_window_inverts_the_nm_window(self):
        from quantui.app_visualization import uv_energy_window

        lo, hi = uv_energy_window(200.0, 400.0)
        assert lo == pytest.approx(1239.84198 / 400.0)
        assert hi == pytest.approx(1239.84198 / 200.0)

    def test_gaussian_in_energy(self):
        from quantui.app_visualization import uv_broadened_ev

        e = np.array([4.0, 4.15, 6.0])
        y = uv_broadened_ev([4.0], [0.5], e, 0.3)
        assert y == pytest.approx([0.5, 0.25, 0.0], abs=1e-9)


# ── App wiring ───────────────────────────────────────────────────────────────


@pytest.fixture
def app():
    from quantui.app import QuantUIApp

    return QuantUIApp()


def _freq_result():
    return SimpleNamespace(
        frequencies_cm1=[1000.0, 3000.0], ir_intensities=[40.0, 80.0]
    )


class TestIRPanelWiring:
    def test_scale_factor_redraws_and_names_the_csv(self, app):
        from quantui.app_visualization import ir_copy_title

        assert app._show_ir_spectrum(_freq_result())
        app._ir_scale_fi.value = 0.95
        assert list(app._last_ir_fig.data[-1].x) == pytest.approx([950.0, 2850.0])
        assert "scaled x 0.95" in ir_copy_title(app)
        csv = app._fig_to_csv(app._last_ir_fig, title=ir_copy_title(app))
        assert "2850.0" in csv

    def test_new_result_resets_the_scale_factor(self, app):
        assert app._show_ir_spectrum(_freq_result())
        app._ir_scale_fi.value = 0.9
        assert app._show_ir_spectrum(_freq_result())
        assert app._ir_scale_fi.value == 1.0
        assert list(app._last_ir_fig.data[-1].x) == [1000.0, 3000.0]

    def test_cccbdb_hint_names_the_factor_but_box_stays_1(self, app):
        # DEC-038: suggest the CCCBDB factor with its source; do not apply it.
        r = _freq_result()
        r.method, r.basis = "B3LYP", "6-31G(d)"
        assert app._show_ir_spectrum(r)
        assert "0.960" in app._ir_scale_hint.value
        assert "CCCBDB" in app._ir_scale_hint.value
        assert app._ir_scale_fi.value == 1.0
        r.method, r.basis = "CAM-B3LYP", "def2-SVP"
        assert app._show_ir_spectrum(r)
        assert "lists no factor" in app._ir_scale_hint.value

    def test_shape_control_only_in_broadened_mode(self, app):
        assert app._show_ir_spectrum(_freq_result())
        assert app._ir_shape_dd.layout.display == "none"
        app._ir_mode_toggle.value = "Broadened"
        assert app._ir_shape_dd.layout.display == ""
        app._ir_shape_dd.value = "gaussian"
        assert app._last_ir_fig.layout.meta["lineshape"] == "gaussian"

    def test_transmittance_option(self, app):
        assert app._show_ir_spectrum(_freq_result())
        app._ir_yaxis_dd.value = "transmittance"
        assert app._last_ir_fig.layout.yaxis.title.text == "Transmittance (%)"


class TestUVPanelWiring:
    def test_energy_axis(self, app):
        assert app._show_uv_vis_spectrum([4.0, 5.0], [0.2, 0.6], [])
        assert app._last_uv_fig.layout.xaxis.title.text == "Wavelength (nm)"
        app._uv_xunit_dd.value = "ev"
        fig = app._last_uv_fig
        assert fig.layout.xaxis.title.text == "Energy (eV)"
        assert sorted(fig.data[-1].x) == pytest.approx([4.0, 5.0])

    def test_width_slider_follows_the_axis(self, app):
        assert app._show_uv_vis_spectrum([4.0, 5.0], [0.2, 0.6], [])
        app._uv_mode_toggle.value = "Broadened"
        assert app._uv_fwhm_slider.layout.display == ""
        assert app._uv_fwhm_ev_slider.layout.display == "none"
        app._uv_xunit_dd.value = "ev"
        assert app._uv_fwhm_slider.layout.display == "none"
        assert app._uv_fwhm_ev_slider.layout.display == ""
        y = np.asarray(app._last_uv_fig.data[0].y)
        assert y.max() == pytest.approx(0.6, rel=1e-2)


class TestCccbdbScaleFactors:
    @pytest.mark.parametrize(
        "method, basis, factor",
        [
            ("RHF", "6-31G*", 0.899),
            ("UHF", "6-31G(d)", 0.899),
            ("B3LYP", "6-31G*", 0.960),
            ("b3lyp", "cc-pvtz", 0.967),
            ("PBE0", "6-31G(d,p)", 0.953),
            ("MP2", "6-31G*", 0.943),
        ],
    )
    def test_lookup(self, method, basis, factor):
        from quantui.ir_scale_factors import cccbdb_scale_factor

        assert cccbdb_scale_factor(method, basis) == factor

    @pytest.mark.parametrize(
        "method, basis",
        [
            ("wB97X-D3(BJ)", "6-31G*"),  # CCCBDB's wB97X-D is another functional
            ("B3LYP", "def2-SVP"),
            ("PBE-D3", "6-31G*"),
            (None, "6-31G*"),
        ],
    )
    def test_no_suggestion(self, method, basis):
        from quantui.ir_scale_factors import cccbdb_scale_factor

        assert cccbdb_scale_factor(method, basis) is None

    def test_every_entry_is_a_supported_method_and_basis(self):
        from quantui import config
        from quantui.ir_scale_factors import CCCBDB_SCALE_FACTORS

        methods = {m.upper() for m in config.SUPPORTED_METHODS} | {"HF"}
        for method, row in CCCBDB_SCALE_FACTORS.items():
            assert method.upper() in methods
            for basis, factor in row.items():
                assert basis in config.SUPPORTED_BASIS_SETS
                assert 0.8 < factor < 1.01
