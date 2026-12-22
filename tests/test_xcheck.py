"""Backend cross-check (M-XCHECK, DEC-032).

* The reference recipes stay independent of QuantUI (import guard).
* The comparison / report machinery behaves.
* Every quick-tier case agrees with the backend (one test per case, so
  xdist spreads them). The full tier runs as ``slow``.
* Regression tests for what the first run found: the open-shell gap label and
  the exported script's gap.
"""

from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from quantui.xcheck import CASES, TOLERANCES, cases_for
from quantui.xcheck.runner import CheckRow, XcheckReport, compare

XCHECK_DIR = Path(__file__).resolve().parents[1] / "quantui" / "xcheck"


def _imports(path: Path) -> set:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            names.add(("." * node.level) + mod)
    return names


class TestIndependence:
    """The reference may not share code with what it audits."""

    ALLOWED_ROOTS = {
        "__future__",
        "math",
        "typing",
        "numpy",
        "pyscf",
        "dataclasses",
    }

    @pytest.mark.parametrize("module", ["reference.py", "cases.py"])
    def test_reference_imports_only_backend_and_case_data(self, module):
        for name in _imports(XCHECK_DIR / module):
            root = name.lstrip(".").split(".")[0]
            if name in (".cases", "quantui.xcheck.cases"):
                continue
            assert root in self.ALLOWED_ROOTS, (
                f"{module} imports {name!r}; the reference must use only the "
                "backend, NumPy, the standard library and the case data"
            )

    def test_cases_module_has_no_quantui_import(self):
        assert not any("quantui" in n for n in _imports(XCHECK_DIR / "cases.py"))


class TestCases:
    def test_ids_unique(self):
        ids = [c.case_id for c in CASES]
        assert len(ids) == len(set(ids))

    def test_quick_is_subset_of_full(self):
        quick = {c.case_id for c in cases_for("quick")}
        full = {c.case_id for c in cases_for("full")}
        assert quick and quick < full

    def test_unknown_id_and_tier_refused(self):
        with pytest.raises(ValueError):
            cases_for(ids=["nope"])
        with pytest.raises(ValueError):
            cases_for("medium")

    def test_every_quantity_compared_has_a_tolerance(self):
        for q in (
            "energy_hartree",
            "frequencies_cm1",
            "excitation_energies_ev",
            "shielding_iso_ppm",
            "npa_charges",
        ):
            assert q in TOLERANCES

    def test_allowances_say_why(self):
        for c in CASES:
            for q, why in c.allowances.items():
                assert q in TOLERANCES and len(why) > 40


class TestPointGroupNumpy:
    """The reference's own point group (symmetry-element search, NumPy only)."""

    @pytest.mark.parametrize(
        "atoms, coords, group",
        [
            (
                ["O", "H", "H"],
                [[0, 0, 0.117], [0, 0.757, -0.469], [0, -0.757, -0.469]],
                "C2v",
            ),
            (
                ["N", "H", "H", "H"],
                [
                    [0, 0, 0.1162],
                    [0, 0.9377, -0.2712],
                    [0.8121, -0.4689, -0.2712],
                    [-0.8121, -0.4689, -0.2712],
                ],
                "C3v",
            ),
            (
                ["C", "H", "H", "H", "H"],
                [
                    [0, 0, 0],
                    [0.63, 0.63, 0.63],
                    [-0.63, -0.63, 0.63],
                    [-0.63, 0.63, -0.63],
                    [0.63, -0.63, -0.63],
                ],
                "Td",
            ),
            (["C", "O", "O"], [[0, 0, 0], [0, 0, 1.16], [0, 0, -1.16]], "Dooh"),
            (["H", "F"], [[0, 0, 0], [0, 0, 0.92]], "Coov"),
            (
                ["N", "N", "H", "H"],
                [[0, 0.62, 0], [0, -0.62, 0], [0.95, 0.95, 0], [-0.95, -0.95, 0]],
                "C2h",
            ),
            (
                ["C", "H", "F", "Cl", "Br"],
                [
                    [0, 0, 0],
                    [0.63, 0.63, 0.63],
                    [-0.8, -0.8, 0.7],
                    [-0.9, 0.9, -0.9],
                    [1.0, -1.0, -1.0],
                ],
                "C1",
            ),
        ],
    )
    def test_known_groups_in_any_orientation(self, atoms, coords, group):
        import numpy as np

        from quantui.xcheck.reference import point_group_numpy

        rot = np.linalg.qr(np.random.default_rng(0).normal(size=(3, 3)))[0]
        moved = np.asarray(coords, float) @ rot.T + [1.0, -2.0, 0.5]
        assert point_group_numpy(atoms, moved) == group

    def test_degenerate_inertia_axes_do_not_hide_a_mirror(self, monkeypatch):
        """A symmetric top's two degenerate inertia eigenvectors are arbitrary
        (LAPACK-dependent). One landing 0.3 degrees from a sigma_v normal used
        to shadow the exact normal, so C3v NH3 read as C3 (macOS CI,
        Accelerate)."""
        import math

        import numpy as np

        from quantui.xcheck import reference

        atoms = ["N", "H", "H", "H"]
        coords = [[0.0, 0.0, 0.0]] + [
            [0.94 * math.cos(a), 0.94 * math.sin(a), -0.38]
            for a in (0.0, 2 * math.pi / 3, 4 * math.pi / 3)
        ]
        real_eigh = np.linalg.eigh
        t = math.radians(0.3)

        def skewed_eigh(m):
            w, _ = real_eigh(m)
            # In-plane vectors 0.3 degrees off the sigma_v normal (y) of H1.
            a = [math.sin(t), math.cos(t), 0.0]
            b = [math.cos(t), -math.sin(t), 0.0]
            return w, np.column_stack([a, b, [0.0, 0.0, 1.0]])

        monkeypatch.setattr(reference.np.linalg, "eigh", skewed_eigh)
        assert reference.point_group_numpy(atoms, coords) == "C3v"


class TestCompare:
    def test_scalar_pass_and_fail(self):
        assert compare("c", "p", "energy_hartree", -1.0, -1.0 + 5e-7).status == "pass"
        row = compare("c", "p", "energy_hartree", -1.0, -1.0 + 5e-6)
        assert row.status == "fail" and row.max_abs_diff == pytest.approx(5e-6)

    def test_relative_tolerance(self):
        # 2 % of 100 km/mol = 2 > 0.5 absolute
        assert compare("c", "p", "ir_intensities", [101.5], [100.0]).status == "pass"
        assert compare("c", "p", "ir_intensities", [103.0], [100.0]).status == "fail"

    def test_length_mismatch_fails(self):
        row = compare("c", "p", "frequencies_cm1", [1.0, 2.0], [1.0])
        assert row.status == "fail" and "length" in row.note

    def test_missing_core_fails_but_optional_is_missing(self):
        assert compare("c", "p", "energy_hartree", None, -1.0).status == "fail"
        assert compare("c", "p", "npa_charges", None, [0.1]).status == "missing"

    def test_no_reference_is_skip(self):
        assert compare("c", "p", "spin_square", 0.75, None).status == "skip"

    def test_allowance_is_never_pass(self):
        row = compare("c", "p", "energy_hartree", -1.0, -1.0, allowance="intended")
        assert row.status == "allowance" and row.note == "intended"

    def test_strings_exact(self):
        assert compare("c", "p", "scf_variant", "RKS", "RKS").status == "pass"
        assert compare("c", "p", "scf_variant", "UKS", "RKS").status == "fail"


class TestReport:
    def _report(self, *statuses):
        rep = XcheckReport(tier="quick", engine="pyscf")
        rep.rows = [CheckRow("c", "worker", f"q{i}", s) for i, s in enumerate(statuses)]
        return rep

    def test_ok_only_without_fail_or_error(self):
        assert self._report("pass", "allowance", "missing", "skip").ok
        assert not self._report("pass", "fail").ok
        assert not self._report("error").ok

    def test_markdown_lists_failures_first(self):
        md = self._report("pass", "fail").to_markdown()
        assert "**Status:** FAIL" in md
        assert md.index("| fail |") < md.index("| pass |")

    def test_json_round_trip(self):
        data = json.loads(self._report("pass").to_json())
        assert data["ok"] is True and data["counts"]["pass"] == 1


def _assert_case_agrees(case_id: str, engine: str = "pyscf") -> None:
    pytest.importorskip("pyscf")
    if engine in ("pyfock", "psi4"):
        pytest.importorskip(engine)
    from quantui.xcheck import run_xcheck

    report = run_xcheck(ids=[case_id], engine=engine)
    bad = [r for r in report.rows if r.status in ("fail", "error")]
    assert report.rows, "no rows produced"
    assert not bad, report.to_markdown()


@pytest.mark.xcheck
@pytest.mark.parametrize(
    "case_id,engine", [(c.case_id, c.engines[0]) for c in cases_for("quick")]
)
def test_quick_case_agrees_with_backend(case_id, engine):
    _assert_case_agrees(case_id, engine)


@pytest.mark.xcheck
@pytest.mark.slow
@pytest.mark.weekly
@pytest.mark.parametrize(
    "case_id,engine",
    [(c.case_id, c.engines[0]) for c in CASES if c.tier == "full"],
)
def test_full_case_agrees_with_backend(case_id, engine):
    _assert_case_agrees(case_id, engine)


class TestOpenShellGapRegression:
    """Found by the first cross-check run (2026-12-05)."""

    def test_unrestricted_label_says_both_spin_channels(self):
        from quantui.app_formatters import _homo_lumo_gap_label

        assert _homo_lumo_gap_label("UHF") == "HOMO-LUMO gap (both spin channels)"
        assert _homo_lumo_gap_label("uks") == "HOMO-LUMO gap (both spin channels)"
        assert _homo_lumo_gap_label("ROHF") == "HOMO-LUMO gap"
        assert _homo_lumo_gap_label("RHF") == "HOMO-LUMO gap"
        assert "(α)" not in _homo_lumo_gap_label("UHF")

    def test_exported_script_prints_the_app_gap(self, tmp_path):
        """The reproducible script reported the alpha-only gap (28.6 eV for
        OH/UHF/STO-3G) while the app shows the both-spin gap (20.1 eV)."""
        pytest.importorskip("pyscf")
        from quantui.calculator import PySCFCalculation
        from quantui.molecule import Molecule

        oh = Molecule(["O", "H"], [[0.0, 0.0, 0.0], [0.0, 0.0, 0.9697]], 0, 2)
        script = tmp_path / "oh.py"
        PySCFCalculation(oh, method="UHF", basis="STO-3G").generate_calculation_script(
            script
        )
        out = subprocess.run(
            [sys.executable, str(script)],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            timeout=300,
        )
        assert out.returncode == 0, out.stderr[-2000:]
        m = re.search(r"HOMO-LUMO gap \(both spin channels\): ([0-9.]+) eV", out.stdout)
        assert m, out.stdout[-2000:]
        assert float(m.group(1)) == pytest.approx(20.08, abs=0.02)


class TestCli:
    def test_list(self, capsys):
        from quantui.cli import main

        assert main(["xcheck", "--list"]) == 0
        out = capsys.readouterr().out
        assert "sp-h2o-rhf-sto3g" in out and "full" in out

    def test_exit_codes_and_report_files(self, monkeypatch, tmp_path, capsys):
        import quantui.xcheck as xc
        from quantui.cli import main

        def fake(tier, **kw):
            rep = XcheckReport(tier=tier, engine=kw.get("engine", "pyscf"))
            rep.rows = [CheckRow("c1", "worker", "energy_hartree", status)]
            return rep

        status = "pass"
        monkeypatch.setattr(xc, "run_xcheck", fake)
        md, js = tmp_path / "r.md", tmp_path / "r.json"
        assert (
            main(["xcheck", "--quiet", "--markdown", str(md), "--json", str(js)]) == 0
        )
        assert "**Status:** PASS" in md.read_text()
        assert json.loads(js.read_text())["ok"] is True
        status = "fail"
        assert main(["xcheck", "--quiet"]) == 1
        assert "FAIL" in capsys.readouterr().out

    def test_bad_case_is_exit_2(self, capsys):
        from quantui.cli import main

        assert main(["xcheck", "--case", "no-such-case", "--quiet"]) == 2


class TestEngineSelection:
    def test_pyfock_cases_are_pyfock_only(self):
        pf = cases_for("full", engine="pyfock")
        assert pf and all("pyfock" in c.engines for c in pf)
        assert all(c.method == "PBE" and c.basis.startswith("def2") for c in pf)
        assert not any("pyfock" in c.engines for c in cases_for("full", engine="pyscf"))

    def test_quick_tier_has_no_pyfock_case(self):
        assert not any("pyfock" in c.engines for c in cases_for("quick"))

    def test_psi4_cases_are_psi4_only_and_quick(self):
        ps = cases_for("quick", engine="psi4")
        assert ps and all(c.engines == ("psi4",) for c in ps)
        assert all(c.paths == ("session",) for c in ps)
        assert not any("psi4" in c.engines for c in cases_for("quick", engine="pyscf"))
        with pytest.raises(ValueError, match="--engine psi4"):
            cases_for(ids=["ps-sp-h2o-rhf-631gs"], engine="pyscf")

    def test_case_for_another_engine_refused(self):
        with pytest.raises(ValueError, match="--engine pyfock"):
            cases_for(ids=["pf-sp-h2o-pbe-def2svp"], engine="pyscf")

    def test_weekly_marker_excluded_from_pr_ci(self):
        ci = (
            Path(__file__).resolve().parents[1] / ".github/workflows/ci.yml"
        ).read_text()
        assert '-m "not network and not weekly"' in ci
        weekly = (
            Path(__file__).resolve().parents[1] / ".github/workflows/xcheck-weekly.yml"
        )
        text = weekly.read_text()
        assert "schedule:" in text and "workflow_dispatch:" in text
        assert "--engine pyfock" in text and "--tier full" in text
