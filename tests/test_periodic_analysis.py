"""pw.x input writer, pseudopotential choice, XML parser, gaps and DOS."""

from __future__ import annotations

import pytest

from quantui.periodic import Crystal, PseudoError, choose_pseudopotentials
from quantui.periodic.analysis import (
    band_gap,
    gaussian_dos,
    occupied_band_counts,
)
from quantui.periodic.pseudo import sssp_source, sssp_table
from quantui.periodic.pw_input import PwSettings, starting_magnetization, write_pw_input
from quantui.periodic.qe_xml import HARTREE_TO_EV, QEOutputError, parse_qe_xml
from tests.periodic_fakes import make_qe_xml, model_eigenvalues, write_fake_pseudos


def _trapz(y, x):
    import numpy as np

    fn = getattr(np, "trapezoid", None) or np.trapz
    return float(fn(y, x))


NACL = Crystal(
    symbols=["Na", "Cl"],
    positions=[(0, 0, 0), (2.82, 2.82, 2.82)],
    cell=[(0, 2.82, 2.82), (2.82, 0, 2.82), (2.82, 2.82, 0)],
    label="NaCl",
)


class TestPseudo:
    def test_table_is_complete(self):
        table = sssp_table()
        assert len(table) == 85
        assert table["Si"]["filename"] == "Si.pbe-n-rrkjus_psl.1.0.0.UPF"
        assert table["O"]["ecutwfc"] == 50.0
        assert "Prandini" in sssp_source()

    def test_choice_uses_largest_cutoff(self, tmp_path):
        d = write_fake_pseudos(tmp_path / "pp", ["Na", "Cl"])
        choice = choose_pseudopotentials(["Na", "Cl"], pseudo_dir=str(d))
        t = sssp_table()
        assert choice.ecutwfc == max(t["Na"]["ecutwfc"], t["Cl"]["ecutwfc"])
        assert choice.ecutrho == max(t["Na"]["ecutrho"], t["Cl"]["ecutrho"])
        assert choice.files == {"Na": t["Na"]["filename"], "Cl": t["Cl"]["filename"]}
        assert choice.family == "SSSP-efficiency"
        assert choice.warnings == ()

    def test_overrides(self, tmp_path):
        d = write_fake_pseudos(tmp_path / "pp", ["Si"])
        choice = choose_pseudopotentials(["Si"], pseudo_dir=str(d), ecutwfc=40)
        assert choice.ecutwfc == 40
        assert choice.ecutrho >= 160
        with pytest.raises(PseudoError, match="4 × ecutwfc"):
            choose_pseudopotentials(["Si"], pseudo_dir=str(d), ecutwfc=40, ecutrho=100)

    def test_non_sssp_file_is_used_with_warning(self, tmp_path):
        d = tmp_path / "pp"
        d.mkdir()
        (d / "Si.custom-pseudo.upf").write_text("<UPF/>")
        choice = choose_pseudopotentials(["Si"], pseudo_dir=str(d))
        assert choice.files["Si"] == "Si.custom-pseudo.upf"
        assert choice.warnings and "not the SSSP" in choice.warnings[0]
        assert choice.family.endswith("custom")

    def test_missing_element(self, tmp_path):
        d = write_fake_pseudos(tmp_path / "pp", ["Na"])
        with pytest.raises(PseudoError, match="No pseudopotential for Cl"):
            choose_pseudopotentials(["Na", "Cl"], pseudo_dir=str(d))

    def test_missing_folder(self, tmp_path):
        with pytest.raises(PseudoError, match="not found"):
            choose_pseudopotentials(["Si"], pseudo_dir=str(tmp_path / "none"))

    def test_env_var_folder(self, tmp_path, monkeypatch):
        d = write_fake_pseudos(tmp_path / "pp", ["Si"])
        monkeypatch.setenv("QUANTUI_PSEUDO_DIR", str(d))
        assert choose_pseudopotentials(["Si"]).pseudo_dir == str(d)


class TestPwInput:
    def _choice(self, tmp_path, els=("Na", "Cl")):
        return choose_pseudopotentials(
            list(els), pseudo_dir=str(write_fake_pseudos(tmp_path / "pp", els))
        )

    def test_scf_input(self, tmp_path):
        text = write_pw_input(NACL, self._choice(tmp_path), PwSettings(kgrid=(4, 4, 4)))
        assert "calculation = 'scf'" in text
        assert "nat = 2" in text and "ntyp = 2" in text
        assert "occupations = 'smearing'" in text and "smearing = 'mv'" in text
        assert "tstress = .true." in text
        assert "K_POINTS automatic\n  4 4 4 0 0 0" in text
        assert "ATOMIC_POSITIONS crystal" in text
        assert "Na.pbe" in text or "na_pbe" in text.lower()
        assert "nbnd" not in text  # pw.x picks the SCF band count
        assert "nspin" not in text

    def test_bands_input_lists_kpoints(self, tmp_path):
        kpts = [(0.0, 0.0, 0.0), (0.5, 0.0, 0.5)]
        text = write_pw_input(
            NACL,
            self._choice(tmp_path),
            PwSettings(nbnd=12),
            calculation="bands",
            kpoints=kpts,
        )
        assert "calculation = 'bands'" in text
        assert "K_POINTS crystal\n  2\n" in text
        assert "nbnd = 12" in text
        assert "diago_full_acc = .true." in text

    def test_bands_needs_kpoints(self, tmp_path):
        with pytest.raises(ValueError, match="k-point list"):
            write_pw_input(
                NACL, self._choice(tmp_path), PwSettings(), calculation="bands"
            )

    def test_unknown_calculation(self, tmp_path):
        with pytest.raises(ValueError):
            write_pw_input(
                NACL, self._choice(tmp_path), PwSettings(), calculation="relax"
            )

    def test_spin_polarized(self, tmp_path):
        fe = Crystal(
            symbols=["Fe"],
            positions=[(0, 0, 0)],
            cell=[(-1.43, 1.43, 1.43), (1.43, -1.43, 1.43), (1.43, 1.43, -1.43)],
            magnetic_moments=[2.5],
        )
        choice = self._choice(tmp_path, ("Fe",))
        text = write_pw_input(fe, choice, PwSettings(spin_polarized=True))
        assert "nspin = 2" in text
        assert "starting_magnetization(1) = 0.5" in text

    def test_starting_magnetization_defaults(self):
        assert starting_magnetization(NACL, ["Na", "Cl"]) == {"Na": 0.4, "Cl": 0.4}

    def test_fixed_occupations_omit_smearing(self, tmp_path):
        text = write_pw_input(
            NACL, self._choice(tmp_path), PwSettings(occupations="fixed")
        )
        assert "occupations = 'fixed'" in text
        assert "degauss" not in text


class TestXml:
    def test_parse_insulator(self, tmp_path):
        eig = model_eigenvalues(5, 6)
        p = tmp_path / "data.xml"
        p.write_text(make_qe_xml([eig], fermi_ha=-0.02, etot=-15.8))
        data = parse_qe_xml(p)
        assert data.pw_version == "7.5"
        assert data.calculation == "scf"
        assert data.total_energy_ha == pytest.approx(-15.8)
        assert data.converged is True and data.n_scf_steps == 7
        assert data.fermi_energy_ev == pytest.approx(-0.02 * HARTREE_TO_EV)
        assert data.nbnd == 6 and data.nelec == 8.0 and not data.lsda
        assert len(data.eigenvalues) == 1 and len(data.eigenvalues[0]) == 5
        assert data.eigenvalues[0][0][0] == pytest.approx(-0.5 * HARTREE_TO_EV)
        assert sum(data.weights) == pytest.approx(2.0)

    def test_parse_lsda(self, tmp_path):
        eig = model_eigenvalues(3, 6)
        p = tmp_path / "data.xml"
        p.write_text(make_qe_xml([eig, eig], total_mag=2.0))
        data = parse_qe_xml(p)
        assert data.lsda
        assert len(data.eigenvalues) == 2
        assert len(data.eigenvalues[1][0]) == 6
        assert data.total_magnetization == pytest.approx(2.0)

    def test_missing_and_bad_files(self, tmp_path):
        with pytest.raises(QEOutputError, match="not found"):
            parse_qe_xml(tmp_path / "missing.xml")
        bad = tmp_path / "bad.xml"
        bad.write_text("<not closed")
        with pytest.raises(QEOutputError, match="not valid XML"):
            parse_qe_xml(bad)


class TestBandGap:
    def test_occupied_counts(self):
        assert occupied_band_counts(8.0) == [4]
        assert occupied_band_counts(9.0) is None  # odd → metal
        assert occupied_band_counts(8.0, lsda=True, total_magnetization=2.0) == [5, 3]
        assert occupied_band_counts(8.0, lsda=True, total_magnetization=2.2) is None
        assert occupied_band_counts(8.4) is None

    def test_indirect_gap_by_counting(self):
        eig = [[[-1.0, 0.0, 2.0], [-1.2, -0.3, 1.0], [-1.1, -0.5, 1.5]]]
        gap = band_gap(eig, n_occupied=[2])
        assert not gap.is_metal
        assert gap.vbm_ev == 0.0 and gap.vbm_k_index == 0
        assert gap.cbm_ev == 1.0 and gap.cbm_k_index == 1
        assert gap.gap_ev == pytest.approx(1.0)
        assert gap.direct_gap_ev == pytest.approx(1.3)
        assert not gap.is_direct

    def test_direct_gap(self):
        eig = [[[-1.0, 0.0, 2.0], [-1.2, -0.3, 2.5]]]
        gap = band_gap(eig, n_occupied=[2])
        assert gap.is_direct and gap.gap_ev == pytest.approx(2.0)

    def test_near_degenerate_edges_count_as_direct(self):
        # LiF-like: the VBM sits 1 meV above the direct-gap k-point.
        eig = [[[-1.0, 0.000, 9.000], [-1.2, 0.001, 9.050]]]
        gap = band_gap(eig, n_occupied=[2])
        assert gap.gap_ev == pytest.approx(8.999)
        assert gap.direct_gap_ev == pytest.approx(9.0)
        assert gap.is_direct
        strict = band_gap(eig, n_occupied=[2], direct_tol_ev=0.0)
        assert not strict.is_direct

    def test_band_overlap_is_metal(self):
        eig = [[[-1.0, 0.5, 2.0], [-1.2, -0.3, 0.2]]]
        assert band_gap(eig, n_occupied=[2]).is_metal

    def test_fermi_crossing_is_metal(self):
        eig = [[[-1.0, -0.2, 2.0], [-1.2, 0.3, 2.5]]]
        assert band_gap(eig, 0.0).is_metal

    def test_fermi_based_insulator(self):
        eig = [[[-1.0, 0.0, 2.0], [-1.2, -0.3, 1.0]]]
        gap = band_gap(eig, 0.4)
        assert not gap.is_metal and gap.gap_ev == pytest.approx(1.0)

    def test_lsda_counting(self):
        up = [[-1.0, 0.0, 3.0], [-1.0, 0.1, 3.0]]
        dw = [[-0.5, 2.0, 3.5], [-0.4, 1.8, 3.5]]
        gap = band_gap([up, dw], n_occupied=[2, 1])
        # VBM = max(top up valence 0.1, top dw valence -0.4); CBM = min(3.0, 1.8)
        assert gap.vbm_ev == pytest.approx(0.1)
        assert gap.cbm_ev == pytest.approx(1.8)

    def test_no_empty_bands(self):
        gap = band_gap([[[-1.0, 0.0]]], n_occupied=[2])
        assert gap.cbm_ev is None and not gap.is_metal and gap.gap_ev == 0.0

    def test_needs_reference(self):
        with pytest.raises(ValueError):
            band_gap([[[0.0]]])


class TestDos:
    def test_integrates_to_band_count(self):
        eig = [[[-1.0, 0.0, 2.0], [-1.2, -0.3, 1.0]]]
        dos = gaussian_dos(eig, [0.5, 1.5], sigma_ev=0.1, step_ev=0.005)
        integral = _trapz(dos.dos[0], dos.energies_ev)
        assert integral == pytest.approx(2 * 3, rel=1e-3)  # 3 bands × 2 spins
        assert not dos.spin_polarized

    def test_lsda_channels(self):
        eig = [[[0.0, 1.0]], [[0.5, 1.5]]]
        dos = gaussian_dos(eig, [1.0])
        assert dos.spin_polarized
        assert _trapz(dos.dos[1], dos.energies_ev) == pytest.approx(2.0, rel=1e-3)

    def test_round_trip(self):
        from quantui.periodic.analysis import DensityOfStates

        dos = gaussian_dos([[[0.0, 1.0]]], [1.0], fermi_ev=0.5)
        assert DensityOfStates.from_dict(dos.to_dict()) == dos

    def test_bad_arguments(self):
        with pytest.raises(ValueError):
            gaussian_dos([[[0.0]]], [1.0], sigma_ev=0)
        with pytest.raises(ValueError):
            gaussian_dos([[[0.0]]], [0.0])
