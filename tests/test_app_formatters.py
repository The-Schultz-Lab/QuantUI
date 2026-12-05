"""Unit tests for extracted app formatter helpers."""

from __future__ import annotations

from types import SimpleNamespace

from quantui.app_formatters import (
    _method_basis_label,
    format_freq_result,
    format_nmr_result,
    format_opt_result,
    format_past_result,
    format_pes_scan_result,
    format_result,
    format_tddft_result,
)


class _FreqStub(SimpleNamespace):
    def n_real_modes(self) -> int:
        return sum(1 for f in self.frequencies_cm1 if f > 0)

    def n_imaginary_modes(self) -> int:
        return sum(1 for f in self.frequencies_cm1 if f < 0)


class _NMRStub(SimpleNamespace):
    def h_shifts(self) -> list[tuple[int, float]]:
        return [
            (i, d)
            for i, d in self.chemical_shifts_ppm.items()
            if self.atom_symbols[i] == "H"
        ]

    def c_shifts(self) -> list[tuple[int, float]]:
        return [
            (i, d)
            for i, d in self.chemical_shifts_ppm.items()
            if self.atom_symbols[i] == "C"
        ]


class _TDDFTStub(SimpleNamespace):
    def wavelengths_nm(self) -> list[float]:
        return [1239.841984 / e for e in self.excitation_energies_ev]


def test_format_result_includes_mp2_rows():
    result = SimpleNamespace(
        converged=True,
        homo_lumo_gap_ev=None,
        energy_hartree=-76.3,
        energy_ev=-2076.2,
        n_iterations=12,
        mp2_correlation_hartree=-0.3,
        solvent="Water",
        dipole_moment_debye=1.2,
        mulliken_charges=[-0.5, 0.25, 0.25],
        atom_symbols=["O", "H", "H"],
        formula="H2O",
        method="MP2",
        basis="def2-SVP",
    )
    html = format_result(result)
    assert "HF reference" in html
    assert "MP2 correlation" in html
    assert "Solvent (PCM)" in html


def test_format_opt_result_contains_geometry_fields():
    result = SimpleNamespace(
        converged=True,
        energy_hartree=-40.0,
        energy_change_hartree=-0.1,
        n_steps=7,
        rmsd_angstrom=0.03,
        formula="NH3",
        method="RHF",
        basis="6-31G",
    )
    html = format_opt_result(result)
    assert "Geometry Optimisation" in html
    assert "Steps taken" in html


def test_format_freq_result_highlights_imaginary_modes():
    result = _FreqStub(
        converged=True,
        frequencies_cm1=[-50.0, 1200.0, 1600.0],
        energy_hartree=-75.0,
        zpve_hartree=0.021,
        formula="H2O",
        method="B3LYP",
        basis="def2-SVP",
        thermo=None,
    )
    html = format_freq_result(result)
    assert "Frequency Analysis" in html
    assert "Imaginary modes" in html


def test_format_tddft_result_lists_excitations():
    result = _TDDFTStub(
        converged=True,
        energy_hartree=-100.0,
        excitation_energies_ev=[2.0, 3.0],
        oscillator_strengths=[0.1, 0.02],
        formula="C2H4",
        method="CAM-B3LYP",
        basis="def2-SVP",
    )
    html = format_tddft_result(result)
    assert "Vertical excitations" in html
    assert "S1" in html


# ---------------------------------------------------------------------------
# M-CLEAN — live vs history result-card parity (no formatter drift)
# ---------------------------------------------------------------------------


def _full_sp_fields() -> dict:
    """Every field the SP result card can render, as a plain dict."""
    return dict(
        converged=True,
        homo_lumo_gap_ev=0.4,
        energy_hartree=-76.3,
        energy_ev=-2076.2,
        n_iterations=12,
        mp2_correlation_hartree=-0.3,
        solvent="Water",
        gpu_used=True,
        gpu_name="NVIDIA A100",
        dipole_moment_debye=1.85,
        dipole_vector_debye=[0.1, -0.2, 1.8],
        mulliken_charges=[-0.5, 0.25, 0.25],
        atom_symbols=["O", "H", "H"],
        formula="H2O",
        method="MP2",
        basis="def2-SVP",
    )


def test_live_and_history_cards_share_the_same_extra_rows():
    """The live and history cards must render identical 'extra' rows (M-CLEAN).

    Previously the compute-device / dipole / Mulliken rows existed only on the
    live card; both now flow through the shared ``_result_extra_rows`` builder.
    """
    fields = _full_sp_fields()
    live = format_result(SimpleNamespace(**fields))
    history = format_past_result({**fields, "calc_type": "single_point"})
    for marker in (
        "HF reference",
        "MP2 correlation",
        "Solvent (PCM)",
        "Compute device",
        "fa-bolt",
        "GPU</span>",
        "NVIDIA A100",
        "Dipole moment",
        "1.8500 D",
        "+0.100",
        "Mulliken charges",
        "O:-0.500",
    ):
        assert marker in live, f"live card missing {marker!r}"
        assert marker in history, f"history card missing {marker!r}"


def test_history_card_graceful_on_pre_parity_result():
    """An old result.json lacking the new fields still renders — device reads
    CPU, no dipole/Mulliken rows, no crash."""
    html = format_past_result(
        {
            "calc_type": "single_point",
            "converged": True,
            "homo_lumo_gap_ev": None,
            "energy_hartree": -76.0,
            "energy_ev": -2068.0,
            "n_iterations": 9,
            "formula": "H2O",
            "method": "RHF",
            "basis": "STO-3G",
        }
    )
    assert "Compute device" in html
    assert "CPU" in html
    assert "fa-bolt" not in html
    assert "Dipole moment" not in html
    assert "Mulliken charges" not in html


def test_history_card_magnitude_only_dipole_notes_missing_components():
    """Older saves with ‖μ‖ but no vector still show magnitude + a soft note."""
    html = format_past_result(
        {
            "calc_type": "single_point",
            "converged": True,
            "homo_lumo_gap_ev": 10.0,
            "energy_hartree": -76.0,
            "energy_ev": -2068.0,
            "n_iterations": 9,
            "formula": "H2O",
            "method": "RHF",
            "basis": "STO-3G",
            "dipole_moment_debye": 1.85,
            "mulliken_charges": [-0.66, 0.33, 0.33],
            "atom_symbols": ["O", "H", "H"],
        }
    )
    assert "1.8500 D" in html
    assert "magnitude only" in html
    assert "Mulliken charges" in html
    assert "+0.100" not in html  # no μ components


def test_format_nmr_result_warns_on_small_basis():
    result = _NMRStub(
        converged=True,
        reference_compound="TMS",
        atom_symbols=["C", "H", "H", "H", "H"],
        chemical_shifts_ppm={1: 0.2, 2: 0.2, 3: 0.2, 4: 0.2},
        formula="CH4",
        method="B3LYP",
        basis="STO-3G",
    )
    html = format_nmr_result(result)
    assert "qualitative NMR only" in html


def test_format_nmr_result_warns_on_fallback_reference():
    """M4 audit fix (2026-07-14): fallback reference constants are surfaced.

    Regression: an untabulated method/basis silently substituted the
    B3LYP/6-31G* reference constants with no indication anywhere in the
    result card — the student had no way to know their chemical shifts
    might be off by a few ppm.
    """
    result = _NMRStub(
        converged=True,
        reference_compound="TMS",
        atom_symbols=["O", "H", "H"],
        chemical_shifts_ppm={1: 4.5, 2: 4.5},
        formula="H2O",
        method="CAM-B3LYP",
        basis="6-31G*",
        reference_key="B3LYP/6-31G*",
        is_fallback_reference=True,
    )
    html = format_nmr_result(result)
    assert "No calibrated TMS reference" in html
    assert "CAM-B3LYP/6-31G*" in html


def test_format_nmr_result_no_warning_for_exact_reference_match():
    result = _NMRStub(
        converged=True,
        reference_compound="TMS",
        atom_symbols=["O", "H", "H"],
        chemical_shifts_ppm={1: 4.5, 2: 4.5},
        formula="H2O",
        method="B3LYP",
        basis="6-31G*",
        reference_key="B3LYP/6-31G*",
        is_fallback_reference=False,
    )
    html = format_nmr_result(result)
    assert "No calibrated TMS reference" not in html


def test_format_pes_scan_result_reports_range_and_convergence():
    result = SimpleNamespace(
        converged_all=True,
        energies_hartree=[-40.0, -39.95, -39.98],
        atom_indices=[0, 1],
        scan_type="bond",
        scan_parameter_values=[1.0, 1.1, 1.2],
        scan_unit="A",
        n_steps=3,
        formula="H2",
        method="RHF",
        basis="STO-3G",
    )
    html = format_pes_scan_result(result)
    assert "PES Scan" in html
    assert "All converged" in html


def test_format_past_result_contains_calc_type_badge():
    data = {
        "calc_type": "single_point",
        "converged": True,
        "homo_lumo_gap_ev": 10.0,
        "energy_hartree": -75.0,
        "energy_ev": -2040.0,
        "n_iterations": 10,
        "timestamp": "2026-05-02_12-00-00-000001",
        "formula": "H2O",
        "method": "RHF",
        "basis": "STO-3G",
    }
    html = format_past_result(data)
    assert "Single Point" in html
    assert "H<sub>2</sub>O" in html


def test_format_past_result_renders_ccsd_breakdown():
    # The saved-result card (Results tab) must show the HF reference + CCSD
    # correlation + (T) triples rows when those fields were persisted.
    data = {
        "calc_type": "single_point",
        "converged": True,
        "homo_lumo_gap_ev": 27.0,
        "energy_hartree": -75.0139,
        "energy_ev": -2041.23,
        "n_iterations": 5,
        "timestamp": "2026-06-10_15-48-02-285574",
        "formula": "H2O",
        "method": "CCSD(T)",
        "basis": "STO-3G",
        "ccsd_correlation_hartree": -0.0497,
        "ccsd_t_correction_hartree": -0.0008,
    }
    html = format_past_result(data)
    assert "HF reference" in html
    assert "CCSD correlation" in html
    assert "(T) triples correction" in html


def test_format_past_result_renders_mp2_breakdown():
    data = {
        "calc_type": "single_point",
        "converged": True,
        "homo_lumo_gap_ev": 20.0,
        "energy_hartree": -75.01,
        "energy_ev": -2041.0,
        "n_iterations": 8,
        "timestamp": "2026-06-10_15-48-02-285574",
        "formula": "H2O",
        "method": "MP2",
        "basis": "STO-3G",
        "mp2_correlation_hartree": -0.035,
    }
    html = format_past_result(data)
    assert "HF reference" in html
    assert "MP2 correlation" in html


def test_format_past_result_restores_frequency_thermo():
    """AUDIT F18 — persisted thermochemistry must be restored into the
    History card, not just silently saved and never shown again."""
    data = {
        "calc_type": "frequency",
        "converged": True,
        "homo_lumo_gap_ev": 27.0,
        "energy_hartree": -74.933498241,
        "energy_ev": -2039.29,
        "n_iterations": 12,
        "timestamp": "2026-06-10_15-48-02-285574",
        "formula": "H2O",
        "method": "RHF",
        "basis": "STO-3G",
        "spectra": {
            "ir": {
                "frequencies_cm1": [1600.0, 3700.0, 3800.0],
                "ir_intensities": [10.0, 5.0, 5.0],
                "raman_activities": [],
                "zpve_hartree": 0.021,
                "thermo": {
                    "zpve_hartree": 0.021,
                    "H_hartree": -74.933498241,
                    "S_jmol": 188.538424,
                    "G_hartree": -74.954908540,
                    "temperature_k": 298.15,
                    "pressure_atm": 1.0,
                    "approximation": "ideal_gas_rigid_rotor_harmonic_oscillator",
                },
            },
            "molecule": {
                "atoms": ["O", "H", "H"],
                "coords": [[0, 0, 0], [0.96, 0, 0], [0, 0.96, 0]],
                "charge": 0,
                "multiplicity": 1,
            },
        },
    }
    html = format_past_result(data)
    assert "Thermochemistry at 298 K" in html
    assert "-74.933498 Ha" in html  # H
    assert "188.54 J" in html  # S
    assert "-74.954909 Ha" in html  # G


def test_format_past_result_frequency_without_thermo_omits_section():
    """A saved result predating this fix (or a thermo-less run) has no
    'thermo' key at all — that must be a silent no-op, not an error."""
    data = {
        "calc_type": "frequency",
        "converged": True,
        "homo_lumo_gap_ev": 27.0,
        "energy_hartree": -74.9,
        "energy_ev": -2039.0,
        "n_iterations": 12,
        "timestamp": "2026-06-10_15-48-02-285574",
        "formula": "H2O",
        "method": "RHF",
        "basis": "STO-3G",
        "spectra": {
            "ir": {
                "frequencies_cm1": [],
                "ir_intensities": [],
                "raman_activities": [],
                "zpve_hartree": 0.0,
            },
        },
    }
    html = format_past_result(data)
    assert "Thermochemistry" not in html


def test_format_past_result_hf_dft_has_no_breakdown():
    data = {
        "calc_type": "single_point",
        "converged": True,
        "homo_lumo_gap_ev": 10.0,
        "energy_hartree": -75.0,
        "energy_ev": -2040.0,
        "n_iterations": 10,
        "timestamp": "2026-05-02_12-00-00-000001",
        "formula": "H2O",
        "method": "RHF",
        "basis": "STO-3G",
    }
    html = format_past_result(data)
    assert "correlation" not in html
    assert "HF reference" not in html


# ---------------------------------------------------------------------------
# Code review (audit follow-up) — format_past_result's convergence-row
# label must not blame the SCF for a CC-only/TD-only/Hessian-only failure,
# mirroring format_result/format_freq_result/format_tddft_result (AUDIT
# F07/F08/F15).
# ---------------------------------------------------------------------------


def test_format_past_result_hf_dft_labels_scf_converged():
    """A plain HF/DFT single point has nothing else folded into
    ``converged`` — "SCF converged" is still accurate."""
    data = {
        "calc_type": "single_point",
        "converged": True,
        "homo_lumo_gap_ev": 10.0,
        "energy_hartree": -75.0,
        "energy_ev": -2040.0,
        "n_iterations": 10,
        "timestamp": "2026-05-02_12-00-00-000001",
        "formula": "H2O",
        "method": "RHF",
        "basis": "STO-3G",
    }
    html = format_past_result(data)
    assert "SCF converged" in html


def test_format_past_result_ccsd_failure_does_not_blame_scf():
    """A saved CCSD result whose reference SCF converged but whose CC
    amplitudes did not must not render "SCF converged: No" — that
    misleadingly implies the SCF itself failed."""
    data = {
        "calc_type": "single_point",
        "converged": False,
        "homo_lumo_gap_ev": 27.0,
        "energy_hartree": -75.0139,
        "energy_ev": -2041.23,
        "n_iterations": 5,
        "timestamp": "2026-06-10_15-48-02-285574",
        "formula": "H2O",
        "method": "CCSD",
        "basis": "STO-3G",
        "ccsd_correlation_hartree": -0.0497,
        "cc_converged": False,
    }
    html = format_past_result(data)
    assert "SCF converged" not in html
    assert "Converged" in html
    assert "No (treat results with caution)" in html


def test_format_past_result_frequency_labels_converged_not_scf():
    """AUDIT F15's folded Hessian status must not render "SCF converged"
    even when a CC/TD sub-flag isn't present."""
    data = {
        "calc_type": "frequency",
        "converged": False,
        "homo_lumo_gap_ev": 27.0,
        "energy_hartree": -74.9,
        "energy_ev": -2039.0,
        "n_iterations": 12,
        "timestamp": "2026-06-10_15-48-02-285574",
        "formula": "H2O",
        "method": "RHF",
        "basis": "STO-3G",
        "spectra": {"ir": {"frequencies_cm1": [], "ir_intensities": []}},
    }
    html = format_past_result(data)
    assert "SCF converged" not in html
    assert "Converged" in html


def test_format_past_result_tddft_labels_converged_not_scf():
    """AUDIT F08's folded per-root TD status must not render "SCF
    converged"."""
    data = {
        "calc_type": "tddft",
        "converged": False,
        "homo_lumo_gap_ev": 12.0,
        "energy_hartree": -75.0,
        "energy_ev": -2040.0,
        "n_iterations": 8,
        "timestamp": "2026-06-10_15-48-02-285574",
        "formula": "H2O",
        "method": "RHF",
        "basis": "STO-3G",
    }
    html = format_past_result(data)
    assert "SCF converged" not in html
    assert "Converged" in html


# ---------------------------------------------------------------------------
# M-UX2 UXP2.10 — results panel labels RKS vs UKS
# ---------------------------------------------------------------------------


class TestMethodBasisLabelHelper:
    def test_suffix_shown_when_variant_differs_from_method(self):
        assert _method_basis_label("B3LYP", "def2-SVP", "UKS") == (
            "B3LYP/def2-SVP (UKS)"
        )
        assert _method_basis_label("B3LYP", "def2-SVP", "RKS") == (
            "B3LYP/def2-SVP (RKS)"
        )

    def test_no_suffix_when_variant_matches_method_case_insensitively(self):
        assert _method_basis_label("RHF", "STO-3G", "RHF") == "RHF/STO-3G"
        assert _method_basis_label("rhf", "STO-3G", "RHF") == "rhf/STO-3G"

    def test_no_suffix_when_variant_missing(self):
        assert _method_basis_label("B3LYP", "def2-SVP", None) == "B3LYP/def2-SVP"
        assert _method_basis_label("B3LYP", "def2-SVP", "") == "B3LYP/def2-SVP"


def test_format_result_labels_uks_for_open_shell_dft():
    result = SimpleNamespace(
        converged=True,
        homo_lumo_gap_ev=None,
        energy_hartree=-1600.0,
        energy_ev=-43530.0,
        n_iterations=30,
        formula="Mn(H2O)6",
        method="B3LYP",
        basis="def2-SVP",
        scf_variant="UKS",
    )
    html = format_result(result)
    assert "B3LYP/def2-SVP (UKS)" in html


def test_format_result_no_uks_rks_label_for_closed_shell():
    result = SimpleNamespace(
        converged=True,
        homo_lumo_gap_ev=None,
        energy_hartree=-1600.0,
        energy_ev=-43530.0,
        n_iterations=10,
        formula="Zn(H2O)6",
        method="B3LYP",
        basis="def2-SVP",
        scf_variant="RKS",
    )
    html = format_result(result)
    assert "(RKS)" in html


def test_format_result_no_label_when_scf_variant_absent():
    """Older SessionResult objects (pre-UXP2.10) simply omit the suffix."""
    result = SimpleNamespace(
        converged=True,
        homo_lumo_gap_ev=None,
        energy_hartree=-76.0,
        energy_ev=-2068.0,
        n_iterations=10,
        formula="H2O",
        method="B3LYP",
        basis="STO-3G",
    )
    html = format_result(result)
    assert "(RKS)" not in html and "(UKS)" not in html


def test_format_freq_result_labels_uks():
    result = _FreqStub(
        converged=True,
        energy_hartree=-1600.0,
        frequencies_cm1=[100.0, 200.0],
        zpve_hartree=0.01,
        thermo=None,
        formula="Fe(H2O)6",
        method="B3LYP",
        basis="def2-SVP",
        scf_variant="UKS",
    )
    html = format_freq_result(result)
    assert "(UKS)" in html


def test_format_tddft_result_labels_uks():
    result = _TDDFTStub(
        converged=True,
        energy_hartree=-1600.0,
        excitation_energies_ev=[3.0],
        oscillator_strengths=[0.1],
        formula="Co(H2O)6",
        method="B3LYP",
        basis="def2-SVP",
        scf_variant="UKS",
    )
    html = format_tddft_result(result)
    assert "(UKS)" in html


def test_format_tddft_states_are_not_called_singlets_for_open_shell():
    # Audit UI-13: states from a UKS/UHF reference were labelled S1, S2, ...
    from quantui.app_formatters import tddft_state_prefix

    kw = dict(
        converged=True,
        energy_hartree=-1600.0,
        excitation_energies_ev=[3.0, 3.5],
        oscillator_strengths=[0.1, 0.0],
        formula="Co(H2O)6",
        method="B3LYP",
        basis="def2-SVP",
    )
    html = format_tddft_result(_TDDFTStub(scf_variant="UKS", **kw))
    assert "S1" not in html and "S2" not in html
    assert ">1</td>" in html
    assert "S1" in format_tddft_result(_TDDFTStub(scf_variant="RKS", **kw))
    assert tddft_state_prefix(_TDDFTStub(scf_variant="ROHF", **kw)) == ""
    # Older saved results: no scf_variant; <S^2> is saved only when open shell.
    assert tddft_state_prefix(_TDDFTStub(spin_square=0.76, **kw)) == ""
    assert tddft_state_prefix(_TDDFTStub(**kw)) == "S"


def test_format_nmr_result_labels_uks():
    result = _NMRStub(
        converged=True,
        atom_symbols=["C", "H", "H", "H", "H"],
        chemical_shifts_ppm={},
        shielding_iso_ppm=[100.0, 30.0, 30.0, 30.0, 30.0],
        reference_compound="TMS",
        reference_key="B3LYP/6-31G*",
        is_fallback_reference=False,
        formula="CH4",
        method="B3LYP",
        basis="6-31G*",
        scf_variant="UKS",
    )
    html = format_nmr_result(result)
    assert "(UKS)" in html


def test_format_past_result_labels_uks():
    data = {
        "calc_type": "single_point",
        "converged": True,
        "homo_lumo_gap_ev": 5.0,
        "energy_hartree": -1600.0,
        "energy_ev": -43530.0,
        "n_iterations": 40,
        "timestamp": "2026-09-02_10-00-00-000001",
        "formula": "Mn(H2O)6",
        "method": "B3LYP",
        "basis": "def2-SVP",
        "scf_variant": "UKS",
    }
    html = format_past_result(data)
    assert "(UKS)" in html


def test_format_past_result_no_label_for_older_saved_result():
    data = {
        "calc_type": "single_point",
        "converged": True,
        "homo_lumo_gap_ev": 5.0,
        "energy_hartree": -76.0,
        "energy_ev": -2068.0,
        "n_iterations": 10,
        "timestamp": "2026-01-01_00-00-00-000001",
        "formula": "H2O",
        "method": "B3LYP",
        "basis": "STO-3G",
        # no "scf_variant" key at all — pre-UXP2.10 saved result
    }
    html = format_past_result(data)
    assert "(RKS)" not in html and "(UKS)" not in html
