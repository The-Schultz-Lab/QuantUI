"""Static checks on the parity suite; these run in every CI job (no engines).

The raw-engine recipes must not share code with QuantUI, or a QuantUI bug
could be copied into the reference and the comparison would pass anyway.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from .compare import ParityCheck, Row, render_markdown

RAW = Path(__file__).parent / "raw"


def _imports(path: Path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name, 0
        elif isinstance(node, ast.ImportFrom):
            yield node.module or "", node.level


@pytest.mark.parametrize("path", sorted(RAW.glob("*.py")), ids=lambda p: p.name)
def test_raw_recipes_do_not_import_quantui(path):
    for module, level in _imports(path):
        assert not module.split(".")[0] == "quantui", f"{path.name} imports {module}"
        # Relative imports stay inside raw/ (common.py), never ../ helpers.
        assert level <= 1, f"{path.name} imports from outside tests/parity/raw"
        assert not module.startswith("tests"), f"{path.name} imports {module}"


def test_raw_scripts_do_not_mention_quantui_imports():
    # The PyFock and Psi4 recipes ship script text to a separate process.
    for path in RAW.glob("*.py"):
        text = path.read_text(encoding="utf-8")
        assert "import quantui" not in text and "from quantui" not in text, path.name


def test_molecules_module_is_pure_data():
    path = Path(__file__).parent / "molecules.py"
    assert [m for m, _ in _imports(path)] == ["__future__"]


def test_check_records_pass_fail_and_allowance():
    chk = ParityCheck("demo", "case")
    chk.check("energy_hartree", -1.0, -1.0 + 5e-7)
    chk.check("energy_hartree", -1.0, -1.1)
    chk.check("frequencies_cm1", [1.0, 2.0], [1.0, 2.0, 3.0])
    chk.check("homo_lumo_gap_ev", None, 1.0)
    chk.check("S_jmol", 1.0, 2.0, allowance="known, intended difference")
    chk.bound("max_gradient_hartree_bohr", 1e-4, 1e-3)
    chk.equal("kgrid", [1, 2], [1, 2])
    assert [r.status for r in chk.rows] == [
        "pass",
        "fail",
        "fail",
        "fail",
        "allowance",
        "pass",
        "pass",
    ]
    with pytest.raises(AssertionError, match="3 quantity"):
        chk.finish()


def test_report_renders_every_engine():
    rows = [
        Row(
            "psi4", "sp", "energy_hartree", "pass", -1.0, -1.0, 0.0, "1e-06 Eh"
        ).__dict__,
        Row("qe", "si", "fermi_ev", "fail", 6.5, 6.6, 0.1, "0.002 eV", "a|b").__dict__,
    ]
    md = render_markdown(rows)
    assert "## psi4" in md and "## qe" in md
    assert "❌ FAIL" in md and "a\\|b" in md


def test_require_fails_when_no_case_ran(tmp_path, capsys):
    """A job whose engine is missing skips every case; that must not pass."""
    from .compare import main

    assert main([str(tmp_path), "--require", "psi4"]) == 1
    assert "No psi4 parity case ran" in capsys.readouterr().out


def test_require_ignores_skips_and_other_engines(tmp_path, monkeypatch, capsys):
    from .compare import REPORT_ENV, main, record_skip

    monkeypatch.setenv(REPORT_ENV, str(tmp_path))
    record_skip("psi4", "sp-h2o", "Psi4 is not installed")
    chk = ParityCheck("xtb", "sp-h2o-gfn2")
    chk.check("energy_hartree", -5.07, -5.07)
    chk.finish()
    assert main([str(tmp_path), "--require", "psi4"]) == 1
    assert main([str(tmp_path), "--require", "xtb"]) == 0
    assert "xtb: 1 quantities compared" in capsys.readouterr().out
    assert main([str(tmp_path)]) == 0


def test_every_parity_job_requires_its_engine():
    """The workflow must run the --require check, or a broken install is green."""
    text = (
        Path(__file__).parents[2] / ".github/workflows/engine-parity.yml"
    ).read_text(encoding="utf-8")
    assert 'tests.parity.compare parity-report --require "$ENGINE"' in text
