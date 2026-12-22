""".gjf input export: the pure writer and its app wiring."""

from __future__ import annotations

import base64
import re

import pytest

from quantui import config
from quantui.gaussian_input import (
    GAUSSIAN_BASIS,
    GAUSSIAN_METHODS,
    GaussianExportError,
    gaussian_basis_keyword,
    gaussian_input_for_molecule,
    gaussian_input_for_saved_result,
    gaussian_method_keyword,
    gaussian_route,
    write_gaussian_input,
)
from quantui.molecule import Molecule

WATER_ATOMS = ["O", "H", "H"]
WATER_XYZ = [[0.0, 0.0, 0.117], [0.0, 0.757, -0.467], [0.0, -0.757, -0.467]]


def _water(charge: int = 0, mult: int = 1) -> Molecule:
    return Molecule(
        WATER_ATOMS,
        WATER_XYZ,
        charge=charge,
        multiplicity=mult,
        validate_spin=False,
    )


# ── Keyword tables ───────────────────────────────────────────────────────────


class TestTables:
    def test_every_quantui_method_is_mapped_or_refused(self):
        assert set(GAUSSIAN_METHODS) | {"wB97X-D3(BJ)"} == set(config.SUPPORTED_METHODS)

    def test_wb97x_d3bj_is_refused_with_a_reason(self):
        with pytest.raises(GaussianExportError, match="different functional"):
            gaussian_method_keyword("wB97X-D3(BJ)")

    def test_every_basis_is_mapped_or_refused(self):
        for basis in config.SUPPORTED_BASIS_SETS:
            if basis == "def2-SVPD":
                with pytest.raises(GaussianExportError, match="Gen basis"):
                    gaussian_basis_keyword(basis)
            else:
                assert gaussian_basis_keyword(basis) == GAUSSIAN_BASIS[basis]

    @pytest.mark.parametrize(
        "method, keyword",
        [
            ("B3LYP", "B3LYP"),
            ("PBE", "PBEPBE"),
            ("PBE0", "PBE1PBE"),
            ("M06-2X", "M062X"),
            ("CAM-B3LYP", "CAM-B3LYP"),
            ("M06-L", "M06L"),
            ("HSE06", "HSEH1PBE"),
            ("PBE-D3", "PBEPBE"),
            ("RHF", "RHF"),
            ("UHF", "UHF"),
            ("MP2", "MP2(Full)"),
            ("CCSD", "CCSD(Full)"),
            ("CCSD(T)", "CCSD(T,Full)"),
        ],
    )
    def test_closed_shell_keywords(self, method, keyword):
        assert gaussian_method_keyword(method, 1)[0] == keyword

    def test_open_shell_prefixes(self):
        assert gaussian_method_keyword("B3LYP", 2)[0] == "UB3LYP"
        assert gaussian_method_keyword("UHF", 3)[0] == "UHF"
        kw, notes = gaussian_method_keyword("RHF", 2)
        assert kw == "ROHF" and notes
        kw, notes = gaussian_method_keyword("MP2", 2)
        assert kw == "UMP2(Full)" and "ROHF" in notes[0]

    @pytest.mark.parametrize(
        "basis, keyword",
        [
            ("6-31G(d)", "6-31G(d)"),
            ("6-311g(d,p)", "6-311G(d,p)"),
            ("def2-svp", "Def2SVP"),
        ],
    )
    def test_basis_spellings(self, basis, keyword):
        assert gaussian_basis_keyword(basis) == keyword

    def test_unknown_basis_refused(self):
        with pytest.raises(GaussianExportError):
            gaussian_basis_keyword("6-311++G(3df,3pd)")


# ── Route line ───────────────────────────────────────────────────────────────


class TestRoute:
    @pytest.mark.parametrize(
        "calc_type, expected",
        [
            ("single_point", "SP"),
            ("geometry_opt", "Opt"),
            ("frequency", "Freq"),
            ("tddft", "TD(NStates=6)"),
            ("nmr", "NMR"),
            ("transition_state", "Opt=(TS,CalcFC,NoEigenTest) Freq"),
            ("irc", "IRC=(CalcFC)"),
        ],
    )
    def test_job_keywords(self, calc_type, expected):
        route, _ = gaussian_route("B3LYP", "def2-SVP", calc_type, nstates=6)
        assert route == f"# B3LYP/Def2SVP {expected}"

    def test_opt_first(self):
        assert gaussian_route("B3LYP", "cc-pVDZ", "frequency", opt_first=True)[
            0
        ].endswith("Opt Freq")
        assert gaussian_route("B3LYP", "cc-pVDZ", "single_point", opt_first=True)[
            0
        ].endswith(" Opt")
        # Opt + TD in one route would optimize the excited state: not done.
        route, notes = gaussian_route("B3LYP", "cc-pVDZ", "tddft", opt_first=True)
        assert "Opt" not in route and "separate" in notes[0]

    def test_pople_631_gets_spherical_d(self):
        assert "5D 7F" in gaussian_route("RHF", "6-31G*")[0]
        assert "5D 7F" in gaussian_route("RHF", "6-31++G**")[0]
        assert "5D 7F" not in gaussian_route("RHF", "6-311G**")[0]
        assert "5D 7F" not in gaussian_route("RHF", "cc-pVDZ")[0]

    def test_pbe_d3_dispersion(self):
        route, _ = gaussian_route("PBE-D3", "def2-SVP", "geometry_opt")
        assert route == "# PBEPBE/Def2SVP EmpiricalDispersion=GD3 Opt"

    @pytest.mark.parametrize(
        "solvent, name",
        [
            ("Water", "Water"),
            ("THF", "TetraHydroFuran"),
            ("DMSO", "DiMethylSulfoxide"),
            ("acetonitrile", "Acetonitrile"),
            ("Ethanol", "Ethanol"),
        ],
    )
    def test_solvent(self, solvent, name):
        route, _ = gaussian_route("B3LYP", "def2-SVP", solvent=solvent)
        assert route.endswith(f"SCRF=(CPCM,Solvent={name})")

    def test_every_quantui_solvent_is_mapped(self):
        for solvent in config.SOLVENT_OPTIONS:
            gaussian_route("B3LYP", "def2-SVP", solvent=solvent)

    @pytest.mark.parametrize("calc_type", ["pes_scan", "reorganization_energy"])
    def test_multi_job_types_refused(self, calc_type):
        with pytest.raises(GaussianExportError, match="Single Point|Geometry Opt"):
            gaussian_route("B3LYP", "def2-SVP", calc_type)

    def test_post_hf_single_point_only(self):
        with pytest.raises(GaussianExportError, match="single point only"):
            gaussian_route("CCSD(T)", "cc-pVDZ", "geometry_opt")
        assert gaussian_route("CCSD(T)", "cc-pVDZ")[0] == "# CCSD(T,Full)/cc-pVDZ SP"


# ── Whole file ───────────────────────────────────────────────────────────────


class TestWriter:
    def test_layout(self):
        gi = write_gaussian_input(
            WATER_ATOMS,
            WATER_XYZ,
            charge=-1,
            multiplicity=2,
            method="B3LYP",
            basis="6-31+G*",
            calc_type="geometry_opt",
            title="water anion_test #1 - draft!",
        )
        lines = gi.text.split("\n")
        assert lines[0] == gi.route == "# UB3LYP/6-31+G(d) 5D 7F Opt"
        assert lines[1] == ""
        # Characters Gaussian forbids in the title are blanked out.
        assert not re.search(r"[@#!\-_\\]", lines[2])
        assert lines[3] == ""
        assert lines[4] == "-1 2"
        assert lines[5].split() == ["O", "0.00000000", "0.00000000", "0.11700000"]
        assert len(lines) == 5 + 3 + 2
        # Molecule spec ends in a blank line, then the file's final newline.
        assert gi.text.endswith("\n\n")
        assert "%" not in gi.text  # %chk-free

    def test_mismatched_coordinates_refused(self):
        with pytest.raises(GaussianExportError):
            write_gaussian_input(
                ["H"], [], charge=0, multiplicity=1, method="RHF", basis="STO-3G"
            )

    def test_default_title_names_formula_and_job(self):
        gi = gaussian_input_for_molecule(
            _water(), method="RHF", basis="STO-3G", calc_type="frequency"
        )
        assert gi.text.split("\n")[2] == "H2O frequencies exported from QuantUI"

    @pytest.mark.parametrize(
        "charge, mult, method, basis, calc_type, solvent",
        [
            (0, 1, "B3LYP", "6-31G*", "frequency", "Water"),
            (-1, 2, "CAM-B3LYP", "aug-cc-pVDZ", "tddft", "THF"),
            (1, 2, "PBE-D3", "def2-TZVP", "transition_state", None),
            (0, 3, "UHF", "6-311G**", "irc", None),
            (0, 1, "CCSD(T)", "cc-pVTZ", "single_point", None),
        ],
    )
    def test_round_trip_through_gjf_importer(
        self, charge, mult, method, basis, calc_type, solvent
    ):
        pytest.importorskip("ase")
        from quantui.structure_upload import read_uploaded_structure

        gi = gaussian_input_for_molecule(
            _water(charge, mult),
            method=method,
            basis=basis,
            calc_type=calc_type,
            solvent=solvent,
        )
        up = read_uploaded_structure(
            "export.gjf", gi.text.encode(), charge=7, multiplicity=5
        )
        assert up.charge_mult_from_file
        assert (up.molecule.charge, up.molecule.multiplicity) == (charge, mult)
        assert up.molecule.atoms == WATER_ATOMS
        for got, want in zip(up.molecule.coordinates, WATER_XYZ):
            assert list(got) == pytest.approx(want, abs=1e-6)


class TestSavedResult:
    def _data(self, **extra):
        data = {
            "calc_type": "tddft",
            "method": "CAM-B3LYP",
            "basis": "def2-SVP",
            "solvent": "Water",
            "spectra": {"uv_vis": {"excitation_energies_ev": [4.1, 5.2, 6.3]}},
            "geometry": {"atoms": WATER_ATOMS, "coordinates": WATER_XYZ},
        }
        data["geometry"].update(charge=0, multiplicity=1)
        data.update(extra)
        return data

    def test_repeats_the_saved_calculation(self):
        gi = gaussian_input_for_saved_result(self._data(), _water())
        assert gi.route == (
            "# CAM-B3LYP/Def2SVP TD(NStates=3) SCRF=(CPCM,Solvent=Water)"
        )
        assert gi.notes == []

    def test_missing_charge_is_flagged(self):
        gi = gaussian_input_for_saved_result(self._data(geometry=None), _water())
        assert "charge and multiplicity" in gi.notes[-1]


# ── App wiring ───────────────────────────────────────────────────────────────


class TestAppWiring:
    def _app(self, tmp_path, monkeypatch):
        from quantui.app import QuantUIApp

        monkeypatch.chdir(tmp_path)
        app = QuantUIApp()
        return app

    def test_button_disabled_until_a_molecule_loads(self, tmp_path, monkeypatch):
        app = self._app(tmp_path, monkeypatch)
        assert app.export_gjf_btn.disabled is True
        app._set_molecule(_water(), "test")
        assert app.export_gjf_btn.disabled is False

    def test_export_current_setup(self, tmp_path, monkeypatch):
        app = self._app(tmp_path, monkeypatch)
        app._set_molecule(_water(), "test")
        app.method_dd.value = "B3LYP"
        app.basis_dd.value = "6-31G*"
        app.calc_type_dd.value = "Frequency"
        app.solvent_cb.value = True
        app.solvent_dd.value = "Water"
        app._freq_preopt_cb.value = True
        app.export_gjf_btn.click()
        files = list(tmp_path.glob("*.gjf"))
        assert [f.name for f in files] == ["H2O_B3LYP_6-31Gx.gjf"]
        text = files[0].read_text()
        assert text.startswith(
            "# B3LYP/6-31G(d) 5D 7F Opt Freq SCRF=(CPCM,Solvent=Water)\n"
        )
        assert app.export_status.value.startswith("Saved:")
        assert "data:chemical/x-gaussian-input;base64," in app._download_html.value

    def test_refusal_is_shown_not_raised(self, tmp_path, monkeypatch):
        app = self._app(tmp_path, monkeypatch)
        app._set_molecule(_water(), "test")
        app.calc_type_dd.value = "PES Scan"
        app.export_gjf_btn.click()
        assert app.export_status.value.startswith("Not exported:")
        assert not list(tmp_path.glob("*.gjf"))

    def test_history_result_download(self, tmp_path, monkeypatch):
        import ipywidgets as widgets

        from quantui.app_exports import history_export_gaussian

        app = self._app(tmp_path, monkeypatch)
        data = TestSavedResult()._data()
        status = widgets.HTML()
        history_export_gaussian(app, data, tmp_path, status)
        m = re.search(
            r'download="([^"]+)" href="data:[^;]+;base64,([^"]+)"', status.value
        )
        assert m and m.group(1) == "H2O_CAM-B3LYP_def2-SVP.gjf"
        text = base64.b64decode(m.group(2)).decode()
        assert text.startswith("# CAM-B3LYP/Def2SVP TD(NStates=3)")
        # Built in memory: nothing written into the result folder.
        assert not list(tmp_path.glob("*.gjf"))

    def test_history_refusal_message(self, tmp_path, monkeypatch):
        import ipywidgets as widgets

        from quantui.app_exports import history_export_gaussian

        app = self._app(tmp_path, monkeypatch)
        data = TestSavedResult()._data(basis="def2-SVPD")
        status = widgets.HTML()
        history_export_gaussian(app, data, tmp_path, status)
        assert "Not exported" in status.value and "def2-SVPD" in status.value
