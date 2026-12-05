"""6-311G** (triple-split valence Pople) in the basis menu.

Pins that every consumer of ``config.SUPPORTED_BASIS_SETS`` accepts the new
name: Pople alias, engine gating, batch input, SLURM resource factor, the
basis-function table, the descriptor card / educational note / help topic, and
the existing B3LYP/6-311G** TMS row in the NMR reference table.
"""

from __future__ import annotations

import pytest

from quantui import config

BASIS = "6-311G**"
ALIAS = "6-311G(d,p)"


class TestBasisList:
    def test_in_menu_once(self):
        assert config.SUPPORTED_BASIS_SETS.count(BASIS) == 1

    def test_sits_after_the_6_31g_family(self):
        menu = config.SUPPORTED_BASIS_SETS
        assert menu.index(BASIS) == menu.index("6-31++G**") + 1
        assert menu.index(BASIS) + 1 == menu.index("cc-pVDZ")

    def test_alias_and_not_diffuse(self):
        assert config.pople_notation_alias(BASIS) == ALIAS
        assert not config.is_diffuse_basis(BASIS)
        assert not config.is_diffuse_basis(ALIAS)


class TestConsumers:
    def test_pyscf_engine_advertises_it(self):
        from quantui.engines import PyscfEngine

        assert BASIS in PyscfEngine().capabilities().supported_basis_sets

    def test_pyfock_does_not(self):
        from quantui.engines import PyfockEngine

        assert BASIS not in PyfockEngine().capabilities().supported_basis_sets

    @pytest.mark.parametrize("given", [BASIS, "6-311g**", ALIAS, "6-311g(d,p)"])
    def test_batch_input_knows_both_spellings(self, given):
        from quantui.backends.base import CalculationRequest
        from quantui.backends.batch_input import check_basis

        req = CalculationRequest(
            request_id="b",
            calc_type="single_point",
            method="RHF",
            basis=given,
            charge=0,
            multiplicity=1,
            molecule={"atoms": ["H", "H"], "coordinates": [[0, 0, 0], [0, 0, 0.74]]},
        )
        assert check_basis(req) == []
        assert req.basis in (BASIS, ALIAS)

    def test_resource_factor(self):
        from quantui.backends.slurm_utils import BASIS_FACTORS, basis_factor
        from quantui.batch_launcher import site_constants

        # Same size as 6-31++G** (C 18, H 6 functions), bigger than 6-31G**.
        assert basis_factor(BASIS) == basis_factor(ALIAS) == 3.0
        assert BASIS_FACTORS[BASIS] > BASIS_FACTORS["6-31G**"]
        assert BASIS in site_constants()["basis_factors"]

    def test_job_name_basis(self):
        from quantui.backends.slurm_utils import job_name_basis

        assert job_name_basis(BASIS) == "6-311Gdp"

    def test_basis_function_counts(self):
        from quantui.calc_log import count_basis_functions

        # PySCF (spherical d): O 4s3p1d = 18, H 3s1p = 6.
        assert count_basis_functions(["O", "H", "H"], BASIS) == 18 + 2 * 6
        assert count_basis_functions(["Cl"], BASIS) == 26

    def test_nmr_reference_row_is_used(self):
        from quantui.nmr_calc import resolve_nmr_reference

        ref, key, fallback = resolve_nmr_reference("B3LYP", BASIS)
        assert key == "B3LYP/6-311G**"
        assert fallback is False
        assert ref["C"] == pytest.approx(184.49)


class TestExplanations:
    def test_card_is_pople_with_alias_and_triple_split(self):
        from quantui import descriptor_cards

        assert descriptor_cards.basis_family(BASIS) == "pople"
        html = descriptor_cards.basis_card_html(BASIS)
        assert ALIAS in html
        assert "Triple-split" in html
        assert "Triple-split" not in descriptor_cards.basis_card_html("6-31G**")

    def test_educational_note(self):
        from quantui.calculator import PySCFCalculation
        from quantui.molecule import Molecule

        mol = Molecule(atoms=["H", "H"], coordinates=[[0, 0, 0], [0, 0, 0.74]])
        notes = PySCFCalculation(mol, method="RHF", basis=BASIS).get_educational_notes()
        assert "triple-split valence" in notes
        assert ALIAS in notes

    def test_help_topic(self):
        from quantui.help_content import HELP_TOPICS

        body = HELP_TOPICS["basis_set"]["body"]
        assert BASIS in body
        assert ALIAS in body


@pytest.mark.parametrize("basis", [BASIS, ALIAS])
def test_pyscf_resolves_name(basis):
    gto = pytest.importorskip("pyscf.gto")

    mol = gto.M(atom="H 0 0 0; H 0 0 0.74", basis=basis, verbose=0)
    assert mol.nao == 12


def test_basis_table_matches_pyscf():
    gto = pytest.importorskip("pyscf.gto")
    from quantui.calc_log import _BASIS_FUNCTIONS

    for element, n in _BASIS_FUNCTIONS[BASIS].items():
        spin = gto.charge(element) % 2
        mol = gto.M(atom=f"{element} 0 0 0", basis=BASIS, spin=spin, verbose=0)
        assert mol.nao == n, element


@pytest.mark.integration
def test_rhf_single_point_runs():
    pytest.importorskip("pyscf")
    from quantui.engines import run_calc
    from quantui.engines.base import EngineRequest

    req = EngineRequest(
        request_id="6311",
        calc_type="single_point",
        method="RHF",
        basis=BASIS,
        charge=0,
        multiplicity=1,
        molecule={"atoms": ["H", "H"], "coordinates": [[0, 0, 0], [0, 0, 0.74]]},
        options={"verbose": 0},
    )
    result = run_calc(req)
    assert result.converged
    # RHF/6-311G** H2 at 0.74 A is about -1.1313 Eh (near the HF limit -1.1336).
    assert -1.14 < result.energy_hartree < -1.12
