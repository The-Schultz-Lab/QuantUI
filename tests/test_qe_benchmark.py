"""PBE benchmark of the crystal library (QE.11) and the crystals tutorial (QE.10).

The unit tests run everywhere. The real runs need pw.x + SSSP and take
minutes, so they are ``weekly`` and opt-in (``QUANTUI_RUN_QE_BENCHMARK=1``);
``.github/workflows/qe-benchmark.yml`` runs them.
"""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path

import pytest

from quantui.periodic.benchmark import (
    BENCHMARK_CRYSTALS,
    EXPECTED_KIND,
    GAP_BASELINE_EV,
    LATTICE_REFERENCE,
    BenchmarkReport,
    CrystalBenchmark,
    birch_murnaghan_fit,
    check_crystal,
    report_markdown,
)

NOTEBOOK = (
    Path(__file__).resolve().parents[1]
    / "notebooks"
    / "tutorials"
    / "06_crystals_band_structures.ipynb"
)


def _bm(v, v0=40.0, e0=-10.0, b0=0.6, bp=4.5):
    eta = (v0 / v) ** (2.0 / 3.0)
    return e0 + 9 * v0 * b0 / 16 * (
        (eta - 1) ** 3 * bp + (eta - 1) ** 2 * (6 - 4 * eta)
    )


class TestFit:
    def test_recovers_parameters(self):
        vols = [36 + i for i in range(9)]
        v0, e0, b0, bp = birch_murnaghan_fit(vols, [_bm(v) for v in vols])
        assert v0 == pytest.approx(40.0, rel=1e-8)
        assert e0 == pytest.approx(-10.0, abs=1e-10)
        assert b0 == pytest.approx(0.6, rel=1e-6)
        assert bp == pytest.approx(4.5, rel=1e-3)

    def test_needs_a_minimum(self):
        vols = [30, 31, 32, 33, 34]
        with pytest.raises(ValueError):
            birch_murnaghan_fit(vols, [-v for v in vols])

    def test_needs_points(self):
        with pytest.raises(ValueError):
            birch_murnaghan_fit([1, 2, 3], [0, -1, 0])


class TestChecks:
    def _row(self, **kw):
        base = dict(
            key="Si",
            a_exp_library=5.431,
            a0=5.47,
            a_ref=5.475,
            gap_ev=0.57,
            gap_kind="indirect",
            gap_baseline_ev=0.575,
            gap_experiment_ev=1.17,
        )
        base.update(kw)
        return check_crystal(CrystalBenchmark(**base))

    def test_pass(self):
        row = self._row()
        assert row.passed and row.a_error_pct == pytest.approx(-0.0913, abs=1e-3)

    @pytest.mark.parametrize(
        "kw,text",
        [
            ({"a0": 5.60}, "lattice constant"),
            ({"gap_kind": "direct"}, "expected indirect"),
            ({"gap_kind": "metal", "gap_ev": 0.0}, "came out metallic"),
            ({"gap_ev": 0.9}, "moved from QuantUI's baseline"),
            ({"gap_ev": 1.3, "gap_baseline_ev": None}, "not below the measured"),
        ],
    )
    def test_failures(self, kw, text):
        row = self._row(**kw)
        assert not row.passed and any(text in f for f in row.failures)

    def test_metal_with_gap(self):
        row = check_crystal(
            CrystalBenchmark(
                key="Al", a_exp_library=4.05, gap_kind="direct", gap_ev=0.2
            )
        )
        assert any("metal came out" in f for f in row.failures)

    def test_gap_kind_tolerance(self):
        from quantui.periodic.analysis import BandGap
        from quantui.periodic.benchmark import gap_kind

        def g(gap, direct, is_direct=False, metal=False):
            return BandGap(metal, gap, direct, is_direct, 0.0, gap, 0, 1)

        assert gap_kind(g(0, None, metal=True)) == "metal"
        assert gap_kind(g(1.0, 1.0, True)) == "direct"
        assert gap_kind(g(9.078, 9.079)) == "direct"  # LiF: 1 meV off Γ
        assert gap_kind(g(0.57, 2.5)) == "indirect"

    def test_report(self):
        good = self._row()
        bad = self._row(key="C", a0=3.70, a_ref=3.575, gap_kind="indirect")
        rep = BenchmarkReport(crystals=[good, bad], pw_version="7.5")
        md = report_markdown(rep)
        assert "Some checks failed" in md and "**FAIL**" in md and "## Failures" in md
        data = rep.to_dict()
        assert data["passed"] is False and len(data["crystals"]) == 2
        json.dumps(data)

    def test_tables_cover_the_set(self):
        from quantui.periodic.library import CRYSTAL_LIBRARY

        assert set(BENCHMARK_CRYSTALS) <= set(CRYSTAL_LIBRARY)
        assert set(EXPECTED_KIND) <= set(LATTICE_REFERENCE)
        assert set(GAP_BASELINE_EV) <= set(BENCHMARK_CRYSTALS)


class TestTutorialNotebook:
    def test_is_clean_and_parses(self):
        nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
        code = [c for c in nb["cells"] if c["cell_type"] == "code"]
        assert len(code) >= 8
        for cell in code:
            assert not cell.get("outputs"), "outputs must be stripped"
            ast.parse("".join(cell["source"]))

    def test_listed_in_readme(self):
        readme = (NOTEBOOK.parent / "README.md").read_text(encoding="utf-8")
        assert NOTEBOOK.name in readme


def _real_runs_enabled() -> bool:
    if os.environ.get("QUANTUI_RUN_QE_BENCHMARK") != "1":
        return False
    pytest.importorskip("ase")
    from tests.periodic_fakes import real_qe_available

    return real_qe_available()


@pytest.mark.weekly
@pytest.mark.slow
class TestRealQE:
    def test_benchmark(self, tmp_path):
        if not _real_runs_enabled():
            pytest.skip("set QUANTUI_RUN_QE_BENCHMARK=1 with pw.x + SSSP installed")
        from quantui.periodic.benchmark import run_benchmark

        report = run_benchmark(("Si", "Al"), workdir=tmp_path)
        assert report.passed, report_markdown(report)

    def test_tutorial_notebook_runs(self, tmp_path):
        if not _real_runs_enabled():
            pytest.skip("set QUANTUI_RUN_QE_BENCHMARK=1 with pw.x + SSSP installed")
        nbformat = pytest.importorskip("nbformat")
        nbclient = pytest.importorskip("nbclient")
        nb = nbformat.read(str(NOTEBOOK), as_version=4)
        nbclient.NotebookClient(
            nb,
            timeout=3600,
            kernel_name="python3",
            resources={"metadata": {"path": str(tmp_path)}},
        ).execute()
