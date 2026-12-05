"""Spectrum overlay of several saved results (quantui.spectrum_overlay)."""

from __future__ import annotations

import numpy as np
import pytest

from quantui.spectrum_overlay import (
    KINDS,
    available_kinds,
    build_overlay_figure,
    overlay_csv,
    series_from_saved,
    unique_labels,
)


def _freq(formula, freqs, ints, raman=None, ts="t1"):
    return {
        "formula": formula,
        "method": "RHF",
        "basis": "STO-3G",
        "timestamp": ts,
        "spectra": {
            "ir": {
                "frequencies_cm1": freqs,
                "ir_intensities": ints,
                "raman_activities": raman or [],
            }
        },
    }


H2O = _freq(
    "H2O", [-50.0, 1700.0, 3800.0, 3900.0], [0.0, 60.0, 10.0, 40.0], [1, 2, 3, 4]
)
D2O = _freq("D2O", [1250.0, 2750.0, 2850.0], [30.0, 5.0, 20.0])
TD = {
    "formula": "C2H4",
    "method": "B3LYP",
    "basis": "6-31G*",
    "spectra": {
        "uv_vis": {
            "excitation_energies_ev": [7.0, 8.0],
            "oscillator_strengths": [0.3, 0.0],
            "wavelengths_nm": [177.1, 155.0],
        }
    },
}
NMR = {
    "formula": "C2H6",
    "method": "B3LYP",
    "basis": "6-31G*",
    "spectra": {
        "nmr": {
            "atom_symbols": ["C", "C", "H", "H", "H", "H", "H", "H"],
            "chemical_shifts_ppm": {
                "0": 9.0,
                "1": 9.0,
                "2": 0.90,
                "3": 0.90,
                "4": 0.91,
                "5": 0.90,
                "6": 0.91,
                "7": 0.90,
            },
        }
    },
}


def test_available_kinds():
    assert available_kinds(H2O) == ["ir", "raman"]
    assert available_kinds(D2O) == ["ir"]
    assert available_kinds(TD) == ["uv_vis"]
    assert available_kinds(NMR) == ["nmr_1h", "nmr_13c"]


def test_series_skip_imaginary_and_report_missing():
    series, missing = series_from_saved([H2O, D2O, TD], "ir")
    assert [s.label for s in series] == ["H2O RHF/STO-3G", "D2O RHF/STO-3G"]
    assert series[0].positions == [1700.0, 3800.0, 3900.0]
    assert missing == ["C2H4 B3LYP/6-31G*"]


def test_nmr_equivalent_nuclei_merge():
    (s,), _ = series_from_saved([NMR], "nmr_1h")
    assert s.heights == [6.0]  # six equivalent protons, one stick
    (c,), _ = series_from_saved([NMR], "nmr_13c")
    assert c.heights == [2.0] and c.positions == [9.0]


def test_duplicate_labels_get_timestamps():
    b = dict(H2O, timestamp="t2")
    assert unique_labels([H2O, b]) == ["H2O RHF/STO-3G (t1)", "H2O RHF/STO-3G (t2)"]


def test_stick_figure_one_legend_entry_per_result():
    series, _ = series_from_saved([H2O, D2O], "ir")
    fig = build_overlay_figure(series, "ir", colors=["#111111", "#222222"])
    shown = [t for t in fig.data if t.showlegend is not False]
    assert [t.name for t in shown] == ["H2O RHF/STO-3G", "D2O RHF/STO-3G"]
    assert shown[0].line.color == "#111111" and shown[1].line.color == "#222222"
    # IR axis drawn high -> low.
    assert fig.layout.xaxis.range[0] > fig.layout.xaxis.range[1]


def test_broadened_uses_the_shared_line_shape():
    from quantui.ir_plot import broadened_spectrum

    series, _ = series_from_saved([H2O, D2O], "ir")
    fig = build_overlay_figure(series, "ir", mode="broadened", fwhm=30.0)
    assert len(fig.data) == 2
    x = np.asarray(fig.data[0].x)
    expected = broadened_spectrum(x, series[0].positions, series[0].heights, 30.0)
    assert np.allclose(fig.data[0].y, expected)
    # Height-normalized: peak value close to the stick height.
    assert max(fig.data[0].y) == pytest.approx(60.0, rel=0.02)


@pytest.mark.parametrize("mode", ["stick", "broadened"])
def test_normalize_each_to_its_maximum(mode):
    series, _ = series_from_saved([H2O, D2O], "ir")
    fig = build_overlay_figure(series, "ir", mode=mode, normalize=True)
    for tr in fig.data:
        ys = [y for y in tr.y if y is not None]
        assert max(ys) == pytest.approx(1.0)
    assert "Normalized" in fig.layout.yaxis.title.text


def test_uv_vis_and_nmr_figures():
    fig = build_overlay_figure(
        series_from_saved([TD, TD], "uv_vis")[0], "uv_vis", mode="broadened"
    )
    assert fig.layout.meta["fwhm_unit"] == "nm"
    fig = build_overlay_figure(series_from_saved([NMR, NMR], "nmr_1h")[0], "nmr_1h")
    assert fig.layout.xaxis.range[0] > fig.layout.xaxis.range[1]  # δ high -> low
    assert KINDS["nmr_13c"].fwhm_default == 1.0


def test_bad_fwhm():
    series, _ = series_from_saved([H2O, D2O], "ir")
    with pytest.raises(ValueError):
        build_overlay_figure(series, "ir", mode="broadened", fwhm=0.0)


def test_overlay_csv_sections():
    series, _ = series_from_saved([H2O, D2O], "ir")
    csv = overlay_csv(build_overlay_figure(series, "ir"), title="IR overlay")
    assert csv.startswith("# IR overlay")
    assert "# H2O RHF/STO-3G\nx,y\n1700.0,60.0" in csv
    assert "# D2O RHF/STO-3G" in csv and "None" not in csv
    csvb = overlay_csv(build_overlay_figure(series, "ir", mode="broadened"))
    assert "mode=broadened" in csvb
