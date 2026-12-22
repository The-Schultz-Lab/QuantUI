"""Editable rotational symmetry number for thermochemistry (audit SCF-4).

Point-group detection (0.01 Å teaching tolerance, ladder over looser
rungs) still misses symmetry a real geometry only nearly has, e.g. a
benzene ring distorted by 0.03 Å comes back D3h (sigma 6, not 12). A student
can now set sigma themselves: on the Frequency setup (saved with the
result), in the Analysis thermochemistry box (recomputed live), and in a
batch request's ``symmetry_number`` option. Only S_rot depends on sigma, so
S changes by -R ln(sigma / sigma_detected) and G = H - TS follows.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from quantui.freq_calc import (
    _HARTREE_TO_JMOL,
    ThermoData,
    apply_symmetry_number,
)
from quantui.symmetry import normalize_symmetry_number

R = 8.314462618


def _thermo(sigma=6, group="D3h", temperature_k=298.15):
    return ThermoData(
        zpve_hartree=0.1,
        H_hartree=-230.0,
        S_jmol=270.0,
        G_hartree=-230.0 - temperature_k * 270.0 / _HARTREE_TO_JMOL,
        temperature_k=temperature_k,
        E_thermal_hartree=-230.001,
        Cv_jmolk=80.0,
        Cp_jmolk=88.3,
        symmetry_number=sigma,
        symmetry_group=group,
    )


class TestNormalize:
    @pytest.mark.parametrize("value", [None, 0, "0", "", "  ", "auto", 0.0])
    def test_auto(self, value):
        assert normalize_symmetry_number(value) is None

    @pytest.mark.parametrize("value, sigma", [(12, 12), ("12", 12), (2.0, 2)])
    def test_whole_numbers(self, value, sigma):
        assert normalize_symmetry_number(value) == sigma

    @pytest.mark.parametrize("value", [1.5, -2, "x", True, [12], float("nan")])
    def test_rejects(self, value):
        with pytest.raises(ValueError, match="whole number"):
            normalize_symmetry_number(value)


class TestApplySymmetryNumber:
    def test_only_entropy_and_g_change(self):
        base = _thermo(sigma=6)
        new = apply_symmetry_number(base, 12)
        assert new.symmetry_number == 12
        assert new.symmetry_overridden is True
        assert new.symmetry_number_detected == 6
        assert new.symmetry_group == "D3h"
        assert base.S_jmol - new.S_jmol == pytest.approx(R * math.log(2), rel=1e-9)
        assert new.G_hartree == pytest.approx(
            new.H_hartree - new.temperature_k * new.S_jmol / _HARTREE_TO_JMOL,
            abs=1e-12,
        )
        for name in ("H_hartree", "zpve_hartree", "E_thermal_hartree", "Cv_jmolk"):
            assert getattr(new, name) == getattr(base, name)

    def test_auto_and_same_value(self):
        base = _thermo(sigma=6)
        assert apply_symmetry_number(base, None) is base
        assert apply_symmetry_number(base, 0) is base
        same = apply_symmetry_number(base, 6)
        assert same.S_jmol == pytest.approx(base.S_jmol)
        assert same.symmetry_overridden  # the user did set it

    def test_reapplying_keeps_the_detected_value(self):
        once = apply_symmetry_number(_thermo(sigma=6), 12)
        twice = apply_symmetry_number(once, 2)
        assert twice.symmetry_number_detected == 6
        direct = apply_symmetry_number(_thermo(sigma=6), 2)
        assert twice.S_jmol == pytest.approx(direct.S_jmol, abs=1e-9)

    def test_no_recorded_sigma_is_left_alone(self):
        base = _thermo(sigma=None, group=None)
        assert apply_symmetry_number(base, 12) is base

    def test_bad_value_raises(self):
        with pytest.raises(ValueError):
            apply_symmetry_number(_thermo(), -1)


BENZENE = (
    ["C"] * 6 + ["H"] * 6,
    [
        [0.0, 1.395248, 0.0],
        [1.20832, 0.697624, 0.0],
        [1.20832, -0.697624, 0.0],
        [0.0, -1.395248, 0.0],
        [-1.20832, -0.697624, 0.0],
        [-1.20832, 0.697624, 0.0],
        [0.0, 2.48236, 0.0],
        [2.149787, 1.24118, 0.0],
        [2.149787, -1.24118, 0.0],
        [0.0, -2.48236, 0.0],
        [-2.149787, -1.24118, 0.0],
        [-2.149787, 1.24118, 0.0],
    ],
)


def _distorted_benzene():
    """C atoms alternately in/out by 0.03 Å: detected D3h (sigma 6)."""
    atoms, coords = BENZENE
    c = np.asarray(coords)
    for i in range(6):
        c[i] *= 1.0 + (0.03 if i % 2 else -0.03) / np.linalg.norm(c[i])
    return atoms, c.tolist()


class TestComputeThermochemistry:
    @pytest.fixture(autouse=True)
    def _pyscf(self):
        pytest.importorskip("pyscf")

    def test_override_beats_detection_on_a_distorted_ring(self):
        from quantui.freq_calc import compute_thermochemistry

        atoms, coords = _distorted_benzene()
        freqs = [400.0 + 100.0 * i for i in range(30)]
        auto = compute_thermochemistry(
            atoms, coords, energy_hartree=-230.0, frequencies_cm1=freqs
        )
        assert auto.symmetry_number == 6 and not auto.symmetry_overridden
        set12 = compute_thermochemistry(
            atoms,
            coords,
            energy_hartree=-230.0,
            frequencies_cm1=freqs,
            symmetry_number=12,
        )
        assert set12.symmetry_number == 12
        assert set12.symmetry_overridden and set12.symmetry_number_detected == 6
        assert set12.symmetry_group == "D3h"
        assert auto.S_jmol - set12.S_jmol == pytest.approx(R * math.log(2), rel=1e-6)
        assert set12.H_hartree == pytest.approx(auto.H_hartree, abs=1e-12)
        # 0 means auto.
        zero = compute_thermochemistry(
            atoms,
            coords,
            energy_hartree=-230.0,
            frequencies_cm1=freqs,
            symmetry_number=0,
        )
        assert zero.symmetry_number == 6 and not zero.symmetry_overridden


class TestPersistedAndShown:
    def test_payload_records_override(self):
        from quantui.backends.worker_payload import freq_result_payload
        from quantui.molecule import Molecule

        mol = Molecule(atoms=["H", "H"], coordinates=[[0, 0, 0], [0, 0, 0.74]])
        result = SimpleNamespace(
            displacements=None,
            thermo=apply_symmetry_number(_thermo(sigma=6), 12),
            energy_hartree=-1.1,
            homo_lumo_gap_ev=None,
            converged=True,
            n_iterations=5,
            method="RHF",
            basis="STO-3G",
            formula="H2",
            frequencies_cm1=[4000.0],
            ir_intensities=[],
            raman_activities=[],
            zpve_hartree=0.01,
        )
        thermo = freq_result_payload(result, mol)["spectra"]["ir"]["thermo"]
        assert thermo["symmetry_number"] == 12
        assert thermo["symmetry_overridden"] is True
        assert thermo["symmetry_number_detected"] == 6
        auto = freq_result_payload(
            SimpleNamespace(**{**vars(result), "thermo": _thermo(sigma=6)}), mol
        )["spectra"]["ir"]["thermo"]
        assert auto["symmetry_overridden"] is False

    def test_result_card_rows(self):
        from quantui.app_formatters import _thermo_card_rows

        kw = dict(
            temperature_k=298.15,
            pressure_atm=1.0,
            zpve_hartree=0.1,
            h_hartree=-230.0,
            s_jmol=260.0,
            g_hartree=-230.03,
            energy_hartree=-230.1,
        )
        auto = _thermo_card_rows(**kw, symmetry_number=12, symmetry_group="D6h")
        assert "&sigma; (rotational)" in auto and "D<sub>6h</sub>" in auto
        assert "set by you" not in auto
        manual = _thermo_card_rows(
            **kw,
            symmetry_number=12,
            symmetry_group="D3h",
            symmetry_overridden=True,
            symmetry_number_detected=6,
        )
        assert "set by you; detected 6 (point group D<sub>3h</sub>)" in manual
        # Older results with no sigma: no row.
        assert "&sigma;" not in _thermo_card_rows(**kw)

    def test_history_card_shows_override(self):
        from quantui.app_formatters import format_past_result

        data = {
            "calc_type": "frequency",
            "formula": "C6H6",
            "method": "RHF",
            "basis": "STO-3G",
            "energy_hartree": -230.1,
            "converged": True,
            "spectra": {
                "ir": {
                    "frequencies_cm1": [500.0],
                    "thermo": {
                        "zpve_hartree": 0.1,
                        "H_hartree": -230.0,
                        "S_jmol": 260.0,
                        "G_hartree": -230.03,
                        "temperature_k": 298.15,
                        "symmetry_number": 12,
                        "symmetry_group": "D3h",
                        "symmetry_overridden": True,
                        "symmetry_number_detected": 6,
                    },
                }
            },
        }
        assert "set by you; detected 6" in format_past_result(data)

    def test_thermo_table_flags_override(self):
        from quantui.app_visualization import thermo_table_html

        html = thermo_table_html(apply_symmetry_number(_thermo(sigma=6), 12), -230.1)
        assert "set by you; detected 6" in html


class TestAppWiring:
    @pytest.fixture
    def app(self):
        from quantui.app import QuantUIApp

        return QuantUIApp()

    def test_frequency_setup_shows_sigma_input(self, app):
        app.calc_type_dd.value = "Frequency"

        def _walk(w):
            yield w
            for c in getattr(w, "children", ()):
                yield from _walk(c)

        assert app._freq_sigma_si in list(_walk(app.calc_extra_opts))
        app.calc_type_dd.value = "Single Point"
        assert app._freq_sigma_si not in list(_walk(app.calc_extra_opts))

    def test_batch_request_carries_sigma(self, app):
        from quantui.backends.dispatch import build_calculation_request
        from quantui.molecule import Molecule

        app._molecule = Molecule(
            atoms=["O", "H", "H"],
            coordinates=[[0, 0, 0.117], [0, 0.757, -0.469], [0, -0.757, -0.469]],
        )
        app.calc_type_dd.value = "Frequency"
        assert "symmetry_number" not in build_calculation_request(app).options
        app._freq_sigma_si.value = 2
        assert build_calculation_request(app).options["symmetry_number"] == 2

    def test_thermo_box_starts_from_saved_override_and_recomputes(self, app):
        pytest.importorskip("pyscf")
        from quantui.app_visualization import show_thermo_box
        from quantui.molecule import Molecule

        atoms, coords = _distorted_benzene()
        mol = Molecule(atoms=atoms, coordinates=coords)
        freqs = [400.0 + 100.0 * i for i in range(30)]
        saved = {
            "G_hartree": -230.0,
            "H_hartree": -229.9,
            "S_jmol": 260.0,
            "symmetry_number": 12,
            "symmetry_overridden": True,
            "symmetry_number_detected": 6,
        }
        show_thermo_box(app, mol, -230.0, freqs, saved_thermo=saved)
        assert app._thermo_sigma.value == 12
        assert "set by you; detected 6" in app._thermo_html.value
        app._thermo_sigma.value = 0  # back to auto: recomputed live
        assert "set by you" not in app._thermo_html.value
        assert "D<sub>3h</sub>" in app._thermo_html.value
        # A result without an override starts at auto.
        show_thermo_box(
            app,
            mol,
            -230.0,
            freqs,
            saved_thermo={**saved, "symmetry_overridden": False},
        )
        assert app._thermo_sigma.value == 0


class TestBatch:
    def test_check_options_normalises_and_validates(self):
        from quantui.backends.base import CalculationRequest
        from quantui.backends.batch_input import BatchInputError, check_options

        def req(**opts):
            return CalculationRequest(
                request_id="r",
                calc_type="frequency",
                method="RHF",
                basis="STO-3G",
                charge=0,
                multiplicity=1,
                molecule={"atoms": ["H"], "coords": [[0, 0, 0]]},
                options=opts,
            )

        r = req(symmetry_number="12")
        assert check_options(r) == [] and r.options["symmetry_number"] == 12
        r = req(symmetry_number=0)
        assert check_options(r) == [] and "symmetry_number" not in r.options
        with pytest.raises(BatchInputError, match="whole number"):
            check_options(req(symmetry_number=1.5))

    def test_worker_applies_the_override(self, tmp_path, monkeypatch):
        from quantui.backends import worker
        from quantui.backends.base import CalculationRequest

        result = SimpleNamespace(thermo=_thermo(sigma=6))
        monkeypatch.setattr(
            worker, "_run_frequency_body", lambda *a, **k: (result, "mol")
        )
        request = CalculationRequest(
            request_id="r",
            calc_type="frequency",
            method="RHF",
            basis="STO-3G",
            charge=0,
            multiplicity=1,
            molecule={"atoms": ["H"], "coords": [[0, 0, 0]]},
            options={"symmetry_number": 12},
        )
        out, mol = worker._run_frequency(request, tmp_path, None)
        assert mol == "mol"
        assert out.thermo.symmetry_number == 12
        assert out.thermo.symmetry_overridden
        assert "σ = 12" in (tmp_path / "live.log").read_text(encoding="utf-8")

    def test_worker_rejects_a_bad_value_before_running(self, tmp_path, monkeypatch):
        from quantui.backends import worker
        from quantui.backends.base import CalculationRequest

        def _never(*a, **k):
            raise AssertionError("ran the calculation")

        monkeypatch.setattr(worker, "_run_frequency_body", _never)
        request = CalculationRequest(
            request_id="r",
            calc_type="frequency",
            method="RHF",
            basis="STO-3G",
            charge=0,
            multiplicity=1,
            molecule={"atoms": ["H"], "coords": [[0, 0, 0]]},
            options={"symmetry_number": "x"},
        )
        with pytest.raises(ValueError, match="whole number"):
            worker._run_frequency(request, tmp_path, None)


class TestNearlyHigherGroupHint:
    """DEC-038: a geometry that is nearly a higher group says so on the card."""

    @staticmethod
    def _distorted_benzene():
        from tests.test_thermo_symmetry_number import BENZENE

        atoms, coords = BENZENE
        c = np.asarray(coords, dtype=float)
        for i in range(6):  # alternate C atoms in/out by 0.03 Å: D3h, nearly D6h
            c[i] *= 1.0 + (0.03 if i % 2 else -0.03) / np.linalg.norm(c[i])
        return atoms, c.tolist()

    def test_thermo_records_the_nearly_group(self):
        from quantui.freq_calc import compute_thermochemistry

        atoms, coords = self._distorted_benzene()
        td = compute_thermochemistry(
            atoms,
            coords,
            energy_hartree=-230.0,
            frequencies_cm1=[400.0 + 100.0 * i for i in range(30)],
        )
        assert td.symmetry_group == "D3h"
        assert td.symmetry_number == 6
        assert td.symmetry_group_nearly == "D6h"

    def test_exact_geometry_has_no_hint(self):
        from quantui.freq_calc import compute_thermochemistry
        from tests.test_thermo_symmetry_number import _library_benzene

        atoms, coords = _library_benzene()
        td = compute_thermochemistry(
            atoms,
            coords,
            energy_hartree=-230.0,
            frequencies_cm1=[400.0 + 100.0 * i for i in range(30)],
        )
        assert td.symmetry_group_nearly is None

    def test_note_points_at_the_override(self):
        from quantui.app_formatters import symmetry_number_note

        note = symmetry_number_note("D3h", nearly="D6h")
        assert "nearly" in note and "&sigma; = 12" in note
        assert "Symmetry number" in note
        # Once the user has set sigma, the hint is not repeated.
        set_note = symmetry_number_note("D3h", True, 6, nearly="D6h")
        assert "nearly" not in set_note and "set by you" in set_note

    def test_override_keeps_the_field(self):
        td = dataclasses_replace(_thermo(), symmetry_group_nearly="D6h")
        assert apply_symmetry_number(td, 12).symmetry_group_nearly == "D6h"


def dataclasses_replace(obj, **kw):
    import dataclasses

    return dataclasses.replace(obj, **kw)
