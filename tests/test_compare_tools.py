"""Compare tab tools wired into the app: overlays and reaction energies."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from quantui.app import QuantUIApp

pytest.importorskip("plotly")


@pytest.fixture(scope="module")
def app():
    return QuantUIApp()


def _write(dirpath: Path, data: dict) -> str:
    dirpath.mkdir(parents=True, exist_ok=True)
    (dirpath / "result.json").write_text(json.dumps(data))
    return str(dirpath)


def _freq(formula, atoms, energy, h, g, freqs, ints, *, t=298.15):
    return {
        "calc_type": "frequency",
        "formula": formula,
        "method": "RHF",
        "basis": "STO-3G",
        "timestamp": formula,
        "energy_hartree": energy,
        "geometry": {
            "atoms": atoms,
            "coordinates": [[0.0, 0.0, 0.8 * i] for i in range(len(atoms))],
            "charge": 0,
            "multiplicity": 1,
        },
        "spectra": {
            "ir": {
                "frequencies_cm1": freqs,
                "ir_intensities": ints,
                "thermo": {
                    "H_hartree": h,
                    "G_hartree": g,
                    "temperature_k": t,
                    "pressure_atm": 1.0,
                },
            }
        },
    }


@pytest.fixture
def results(tmp_path):
    return {
        "h2": _write(
            tmp_path / "h2",
            _freq("H2", ["H", "H"], -1.117, -1.105, -1.120, [4400.0], [0.0]),
        ),
        "o2": _write(
            tmp_path / "o2",
            _freq("O2", ["O", "O"], -147.55, -147.54, -147.56, [2300.0], [0.0]),
        ),
        "h2o": _write(
            tmp_path / "h2o",
            _freq(
                "H2O",
                ["O", "H", "H"],
                -74.96,
                -74.94,
                -74.96,
                [2170.0, 4140.0, 4390.0],
                [70.0, 4.0, 30.0],
            ),
        ),
        "h2o_b": _write(
            tmp_path / "h2o_b",
            dict(
                _freq(
                    "H2O",
                    ["O", "H", "H"],
                    -75.98,
                    -75.96,
                    -75.98,
                    [1750.0, 3800.0, 3900.0],
                    [90.0, 2.0, 50.0],
                ),
                method="B3LYP",
                basis="6-31G*",
                timestamp="b",
            ),
        ),
    }


def _tick(app, *paths):
    app.compare_select.options = [(p, p) for p in paths]
    app.compare_select.value = tuple(paths)


def _out_html(out) -> str:
    return "".join(str(o.get("data", {}).get("text/html", "")) for o in out.outputs)


def test_sections_always_present(app):
    acc = app.compare_tools_accordion
    assert [acc.get_title(i) for i in range(3)] == [
        "Spectrum overlay",
        "Structure overlay",
        "Reaction energy",
    ]
    assert app._cmpx_spec_kind_dd.options  # all kinds listed


def test_spectrum_overlay_draws_and_exports(app, results):
    _tick(app, results["h2o"], results["h2o_b"], results["h2"])
    app._cmpx_spec_kind_dd.value = "ir"
    app._cmpx_spec_btn.click()
    fig = app._cmpx_last_spec_fig
    assert fig is not None
    names = [t.name for t in fig.data if t.showlegend is not False]
    assert names == ["H2O RHF/STO-3G", "H2O B3LYP/6-31G*", "H2 RHF/STO-3G"]
    assert "plotly" in _out_html(app._cmpx_spec_fig).lower()
    # Controls redraw from the loaded series.
    app._cmpx_spec_mode_tb.value = "Broadened"
    assert app._cmpx_last_spec_fig.layout.meta["mode"] == "broadened"
    app._cmpx_spec_norm_cb.value = True
    assert app._cmpx_last_spec_fig.layout.meta["normalized"] is True
    app._cmpx_spec_fmt_dd.value = "html"
    app._cmpx_spec_export_btn.click()
    assert "download=" in app._cmpx_spec_export_status.value
    app._cmpx_spec_copy_btn.click()
    assert "_data.csv" in app._cmpx_spec_export_status.value
    app._cmpx_spec_mode_tb.value = "Stick"
    app._cmpx_spec_norm_cb.value = False


def test_spectrum_overlay_needs_two(app, results):
    _tick(app, results["h2o"])
    app._cmpx_spec_btn.click()
    assert "Tick 2–6" in app._cmpx_spec_status.value
    assert app._cmpx_last_spec_fig is None


def test_kind_change_sets_fwhm_default(app):
    app._cmpx_spec_kind_dd.value = "nmr_13c"
    assert app._cmpx_spec_fwhm.value == 1.0
    assert "ppm" in app._cmpx_spec_fwhm_unit.value
    app._cmpx_spec_kind_dd.value = "ir"


def test_structure_overlay(app, results, monkeypatch):
    _tick(app, results["h2o"], results["h2o_b"])
    app._cmpx_struct_btn.click()
    html = _out_html(app._cmpx_struct_out)
    assert "All-atom RMSD" in html and "Heavy-atom RMSD" in html
    assert app._cmpx_struct_status.value == ""

    _tick(app, results["h2o"], results["h2"])
    app._cmpx_struct_btn.click()
    assert "different numbers of atoms" in app._cmpx_struct_status.value

    _tick(app, results["h2o"])
    app._cmpx_struct_btn.click()
    assert "exactly two" in app._cmpx_struct_status.value


def test_reaction_energy(app, results):
    _tick(app, results["h2"], results["o2"], results["h2o"])
    app._cmpx_rxn_load_btn.click()
    entries = app._cmpx_rxn_entries
    assert [e[1].value for e in entries] == ["reactant", "reactant", "product"]
    entries[0][2].value = 2  # 2 H2
    entries[2][2].value = 2  # 2 H2O
    app._cmpx_rxn_btn.click()
    res = app._cmpx_rxn_result
    assert res.ok
    assert res.delta_e_hartree == pytest.approx(2 * -74.96 - 2 * -1.117 + 147.55)
    out = app._cmpx_rxn_out.value
    assert "kcal/mol" in out and "ΔG" in out
    app._cmpx_rxn_unit_dd.value = "kJ/mol"
    assert "kJ/mol" in app._cmpx_rxn_out.value
    # Unbalanced: no number, counts shown.
    entries[2][2].value = 1
    app._cmpx_rxn_btn.click()
    assert not app._cmpx_rxn_result.ok
    assert "do not balance" in app._cmpx_rxn_out.value
    app._cmpx_rxn_unit_dd.value = "kcal/mol"


def test_tools_write_nothing(app, results, tmp_path):
    before = sorted(p.relative_to(tmp_path) for p in tmp_path.rglob("*"))
    _tick(app, results["h2o"], results["h2o_b"])
    app._cmpx_spec_btn.click()
    app._cmpx_spec_export_btn.click()
    app._cmpx_spec_copy_btn.click()
    app._cmpx_struct_btn.click()
    after = sorted(p.relative_to(tmp_path) for p in tmp_path.rglob("*"))
    assert before == after


def test_help_topic_exists():
    from quantui.help_content import HELP_TOPICS

    body = HELP_TOPICS["comparing_results"]["body"]
    assert "Kabsch" in body and "ΔG" in body
