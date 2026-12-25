"""Reaction energies from saved results (quantui.reaction_energy)."""

from __future__ import annotations

import math

import pytest

from quantui import config
from quantui.reaction_energy import (
    ENERGY_UNITS,
    Species,
    Term,
    compute_reaction,
    convert_energy,
    element_counts,
    elements_from_formula,
    species_from_saved,
)


def _sp(
    formula,
    atoms,
    e,
    *,
    h=None,
    g=None,
    t=298.15,
    p=1.0,
    method="B3LYP",
    basis="6-31G*",
    charge=0,
    solvent=None,
    calc_type="frequency",
):
    return Species(
        label=formula,
        formula=formula,
        method=method,
        basis=basis,
        elements=tuple(atoms),
        energy_hartree=e,
        charge=charge,
        multiplicity=1,
        H_hartree=h,
        G_hartree=g,
        temperature_k=t if h is not None else None,
        pressure_atm=p if h is not None else None,
        solvent=solvent,
        calc_type=calc_type,
    )


H2 = _sp("H2", ["H", "H"], -1.17, h=-1.16, g=-1.17)
O2 = _sp("O2", ["O", "O"], -150.30, h=-150.29, g=-150.31)
H2O = _sp("H2O", ["O", "H", "H"], -76.40, h=-76.38, g=-76.40)


def _water_terms():
    return [Term(H2, 2, "reactant"), Term(O2, 1, "reactant"), Term(H2O, 2, "product")]


class TestUnits:
    def test_constants_come_from_config(self):
        assert ENERGY_UNITS["kcal/mol"] == config.HARTREE_TO_KCAL_MOL
        assert ENERGY_UNITS["kJ/mol"] == config.HARTREE_TO_KJ_MOL
        assert ENERGY_UNITS["eV"] == config.HARTREE_TO_EV

    def test_codata_values(self):
        assert convert_energy(1.0, "eV") == pytest.approx(27.211386245988)
        assert convert_energy(1.0, "kJ/mol") == pytest.approx(2625.4996394799)
        assert convert_energy(1.0, "kcal/mol") == pytest.approx(627.5094740631)
        # kJ -> kcal is the thermochemical calorie.
        assert config.HARTREE_TO_KJ_MOL / config.HARTREE_TO_KCAL_MOL == pytest.approx(
            4.184, rel=1e-12
        )

    def test_unknown_unit(self):
        with pytest.raises(ValueError):
            convert_energy(1.0, "Ry")

    def test_comparison_table_uses_the_same_constant(self):
        from quantui import comparison

        assert comparison.HARTREE_TO_EV is config.HARTREE_TO_EV


class TestArithmetic:
    def test_water_formation(self):
        r = compute_reaction(_water_terms())
        assert r.ok and r.balanced
        assert r.delta_e_hartree == pytest.approx(2 * -76.40 - 2 * -1.17 - -150.30)
        assert r.delta_h_hartree == pytest.approx(2 * -76.38 - 2 * -1.16 - -150.29)
        assert r.delta_g_hartree == pytest.approx(2 * -76.40 - 2 * -1.17 - -150.31)
        assert r.temperature_k == 298.15 and r.pressure_atm == 1.0
        assert r.thermo_note == ""
        assert r.equation() == "2 H2 + O2 → 2 H2O"

    def test_reverse_reaction_changes_sign(self):
        fwd = compute_reaction(_water_terms())
        rev = compute_reaction(
            [
                Term(
                    t.species,
                    t.coefficient,
                    "product" if t.side == "reactant" else "reactant",
                )
                for t in _water_terms()
            ]
        )
        assert rev.delta_e_hartree == pytest.approx(-fwd.delta_e_hartree)
        assert rev.delta_g_hartree == pytest.approx(-fwd.delta_g_hartree)

    def test_counts(self):
        assert element_counts(_water_terms(), "reactant") == {"H": 4, "O": 2}
        assert element_counts(_water_terms(), "product") == {"H": 4, "O": 2}


class TestRefusals:
    def test_unbalanced_reports_counts_and_no_number(self):
        r = compute_reaction(
            [Term(H2, 1, "reactant"), Term(O2, 1, "reactant"), Term(H2O, 1, "product")]
        )
        assert not r.ok and not r.balanced
        assert r.delta_e_hartree is None and r.delta_h_hartree is None
        assert "do not balance" in r.errors[0]
        assert "H 2, O 2" in r.errors[0] and "H 2, O 1" in r.errors[0]

    def test_missing_side(self):
        r = compute_reaction([Term(H2O, 1, "product")])
        assert any("reactant" in e for e in r.errors)
        assert r.delta_e_hartree is None

    @pytest.mark.parametrize("coef", [0, -1, 1.5, True])
    def test_bad_coefficient(self, coef):
        r = compute_reaction([Term(H2O, coef, "reactant"), Term(H2O, 1, "product")])
        assert r.errors and r.delta_e_hartree is None

    def test_missing_energy(self):
        nmr = _sp("H2O", ["O", "H", "H"], None, calc_type="nmr")
        r = compute_reaction([Term(nmr, 1, "reactant"), Term(H2O, 1, "product")])
        assert r.delta_e_hartree is None
        assert "No total energy" in r.errors[0]


class TestThermoAndWarnings:
    def test_missing_thermo_named(self):
        sp = _sp("H2", ["H", "H"], -1.17, calc_type="single_point")
        r = compute_reaction(
            [Term(sp, 2, "reactant"), Term(O2, 1, "reactant"), Term(H2O, 2, "product")]
        )
        assert r.ok and r.delta_h_hartree is None and r.delta_g_hartree is None
        assert "missing for: H2" in r.thermo_note

    def test_temperature_mismatch(self):
        hot = _sp("O2", ["O", "O"], -150.30, h=-150.29, g=-150.32, t=350.0)
        r = compute_reaction(
            [Term(H2, 2, "reactant"), Term(hot, 1, "reactant"), Term(H2O, 2, "product")]
        )
        assert r.ok and r.delta_g_hartree is None
        assert "same temperature and pressure" in r.thermo_note
        assert "350 K" in r.thermo_note

    def test_pressure_mismatch(self):
        hp = _sp("O2", ["O", "O"], -150.30, h=-150.29, g=-150.31, p=2.0)
        r = compute_reaction(
            [Term(H2, 2, "reactant"), Term(hp, 1, "reactant"), Term(H2O, 2, "product")]
        )
        assert r.delta_h_hartree is None and "2 atm" in r.thermo_note

    def test_level_of_theory_warning_is_not_a_refusal(self):
        o2 = _sp("O2", ["O", "O"], -150.0, h=-149.99, g=-150.01, basis="STO-3G")
        r = compute_reaction(
            [Term(H2, 2, "reactant"), Term(o2, 1, "reactant"), Term(H2O, 2, "product")]
        )
        assert r.ok
        assert any("different methods or basis sets" in w for w in r.warnings)

    def test_charge_and_solvent_warnings(self):
        ion = _sp("H3O", ["O", "H", "H", "H"], -76.7, charge=1, solvent="Water")
        h = _sp("H", ["H"], -0.5)
        r = compute_reaction(
            [Term(H2O, 1, "reactant"), Term(h, 1, "reactant"), Term(ion, 1, "product")]
        )
        assert r.ok
        assert any("charge does not balance" in w for w in r.warnings)
        assert any("same environment" in w for w in r.warnings)

    def test_unconverged_species_is_named(self):
        from dataclasses import replace

        bad = replace(O2, converged=False)
        r = compute_reaction(
            [Term(H2, 2, "reactant"), Term(bad, 1, "reactant"), Term(H2O, 2, "product")]
        )
        assert r.ok  # still a number, but flagged
        hits = [w for w in r.warnings if "Did not converge" in w]
        assert len(hits) == 1 and "O2" in hits[0] and "H2O" not in hits[0]

    def test_imaginary_frequencies_are_named(self):
        from dataclasses import replace

        saddle = replace(H2O, n_imaginary=1)
        r = compute_reaction(
            [
                Term(H2, 2, "reactant"),
                Term(O2, 1, "reactant"),
                Term(saddle, 2, "product"),
            ]
        )
        hits = [w for w in r.warnings if "Imaginary frequencies" in w]
        assert len(hits) == 1 and "H2O (1)" in hits[0]

    def test_clean_results_get_neither_warning(self):
        from dataclasses import replace

        ok = [replace(s, converged=True, n_imaginary=0) for s in (H2, O2, H2O)]
        r = compute_reaction(
            [
                Term(ok[0], 2, "reactant"),
                Term(ok[1], 1, "reactant"),
                Term(ok[2], 2, "product"),
            ]
        )
        assert r.warnings == []


class TestFromSaved:
    def test_convergence_and_imaginary_modes_are_read(self):
        base = {"formula": "H2O", "energy_hartree": -76.0, "calc_type": "frequency"}
        ir = {"frequencies_cm1": [-412.3, 1650.0, 3700.0, float("nan")]}
        s = species_from_saved({**base, "converged": True, "spectra": {"ir": ir}})
        assert s.converged is True and s.n_imaginary == 1
        s = species_from_saved({**base, "converged": False})
        assert s.converged is False and s.n_imaginary is None
        # A converged SCF with an unconverged coupled-cluster step.
        s = species_from_saved({**base, "converged": True, "cc_converged": False})
        assert s.converged is False
        # Older results that say nothing; and frequencies of a non-Frequency
        # result (a transition state) are not counted here.
        s = species_from_saved({"formula": "H2", "energy_hartree": -1.1})
        assert s.converged is None and s.n_imaginary is None
        ts = {**base, "calc_type": "transition_state", "spectra": {"ir": ir}}
        assert species_from_saved(ts).n_imaginary is None

    def test_species_from_frequency_result(self):
        data = {
            "calc_type": "frequency",
            "formula": "H2O",
            "method": "RHF",
            "basis": "STO-3G",
            "energy_hartree": -74.96,
            "geometry": {
                "atoms": ["O", "H", "H"],
                "coordinates": [[0, 0, 0]] * 3,
                "charge": 0,
                "multiplicity": 1,
            },
            "spectra": {
                "ir": {
                    "thermo": {
                        "H_hartree": -74.93,
                        "G_hartree": -74.95,
                        "temperature_k": 298.15,
                        "pressure_atm": 1.0,
                    }
                }
            },
        }
        s = species_from_saved(data)
        assert s.elements == ("O", "H", "H")
        assert s.has_thermo and s.H_hartree == -74.93
        assert s.charge == 0 and s.label == "H2O RHF/STO-3G"

    def test_nan_energy_and_formula_fallback(self):
        s = species_from_saved({"formula": "C2H6O", "energy_hartree": float("nan")})
        assert s.energy_hartree is None
        assert sorted(s.elements) == sorted(["C"] * 2 + ["H"] * 6 + ["O"])
        assert not s.has_thermo

    def test_old_thermo_without_pressure_is_1_atm(self):
        s = species_from_saved(
            {
                "formula": "H2",
                "energy_hartree": -1.1,
                "spectra": {
                    "ir": {
                        "thermo": {
                            "H_hartree": -1.0,
                            "G_hartree": -1.02,
                            "temperature_k": 298.15,
                        }
                    }
                },
            }
        )
        assert s.pressure_atm == 1.0

    def test_elements_from_formula(self):
        assert elements_from_formula("CH4") == ["C", "H", "H", "H", "H"]
        assert elements_from_formula("") == []
        assert not math.isnan(len(elements_from_formula("NaCl")))
