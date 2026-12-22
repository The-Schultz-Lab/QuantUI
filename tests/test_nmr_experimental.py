"""B3LYP/6-31G* NMR shifts against experiment for a few small molecules.

The TMS table test (test_nmr_tms_reference.py) shows the reference is
self-consistent; this one checks that the shifts students see land near
measured values (instructor decision DEC-038, 2026-12-22). Geometries were
optimized with QuantUI at B3LYP/6-31G* (fmax 0.01 eV/A).

Experimental shifts: CDCl3 solution, H. E. Gottlieb, V. Kotlyar and
A. Nudelman, J. Org. Chem. 1997, 62, 7512-7515.

What B3LYP/6-31G* gives (measured when this test was written):
  1H within 0.6 ppm; sp3 13C within 3 ppm; sp2/sp 13C 7-14 ppm too low
  (benzene -7, nitrile -13, carbonyl -14), a known small-basis error. The
  tolerances below follow that, so they catch a broken reference table (the
  audit's SCF-1 offset was 7.7 ppm on every carbon) without demanding more
  than this level of theory can do.
"""

from __future__ import annotations

import io
from statistics import mean

import pytest

pytest.importorskip("pyscf")
pytest.importorskip("pyscf.prop.nmr")

from quantui.molecule import Molecule  # noqa: E402

MOLECULES = {
    "benzene": {
        "atoms": ["C", "C", "C", "C", "C", "C", "H", "H", "H", "H", "H", "H"],
        "coords": [
            [-0.000000, 1.396813, -0.000000],
            [1.209636, 0.698387, 0.000000],
            [1.209636, -0.698387, 0.000000],
            [-0.000000, -1.396813, -0.000000],
            [-1.209636, -0.698387, 0.000000],
            [-1.209636, 0.698387, 0.000000],
            [0.000000, 2.483786, 0.000000],
            [2.151004, 1.241873, -0.000000],
            [2.151004, -1.241873, 0.000000],
            [0.000000, -2.483786, -0.000000],
            [-2.151004, -1.241873, 0.000000],
            [-2.151004, 1.241873, 0.000000],
        ],
        # (label, atom indices averaged, experimental ppm, kind)
        "checks": [
            ("C", [0, 1, 2, 3, 4, 5], 128.37, "C_sp2"),
            ("H", [6, 7, 8, 9, 10, 11], 7.36, "H"),
        ],
    },
    "methanol": {
        "atoms": ["C", "O", "H", "H", "H", "H"],
        "coords": [
            [-0.046997, 0.658507, -0.000000],
            [-0.044779, -0.759294, -0.000000],
            [-1.094420, 0.972904, 0.000000],
            [0.878323, -1.053085, 0.000000],
            [0.436756, 1.084414, 0.893071],
            [0.436756, 1.084414, -0.893071],
        ],
        "checks": [
            ("CH3", [0], 50.41, "C_sp3"),
            ("CH3 H", [2, 4, 5], 3.49, "H"),
        ],
    },
    "acetone": {
        "atoms": ["O", "C", "C", "C", "H", "H", "H", "H", "H", "H"],
        "coords": [
            [-0.000000, -0.000000, 1.404820],
            [0.000000, -0.000000, 0.189212],
            [0.000000, 1.291957, -0.612740],
            [-0.000000, -1.291957, -0.612740],
            [0.000000, 2.149819, 0.062583],
            [0.000000, -2.149819, 0.062583],
            [-0.880441, 1.337734, -1.266095],
            [0.880441, 1.337734, -1.266095],
            [0.880441, -1.337734, -1.266095],
            [-0.880441, -1.337734, -1.266095],
        ],
        "checks": [
            ("C=O", [1], 207.07, "C_sp2"),
            ("CH3", [2, 3], 30.92, "C_sp3"),
            ("CH3 H", [4, 5, 6, 7, 8, 9], 2.17, "H"),
        ],
    },
    "acetonitrile": {
        "atoms": ["C", "C", "N", "H", "H", "H"],
        "coords": [
            [0.000000, 0.000001, -1.181673],
            [0.000000, 0.000007, 0.279835],
            [0.000000, 0.000001, 1.439996],
            [0.000000, 1.026286, -1.562046],
            [0.888790, -0.513146, -1.562038],
            [-0.888790, -0.513146, -1.562038],
        ],
        "checks": [
            ("CN", [1], 116.43, "C_sp2"),
            ("CH3", [0], 1.89, "C_sp3"),
            ("CH3 H", [3, 4, 5], 2.10, "H"),
        ],
    },
}

# Largest |calc - exp| allowed, ppm. "C_sp2" covers sp2 and sp carbons.
TOLERANCE = {"H": 0.6, "C_sp3": 4.0, "C_sp2": 18.0}


@pytest.fixture(scope="module")
def shifts():
    from quantui.nmr_calc import run_nmr_calc

    out = {}
    for name, spec in MOLECULES.items():
        mol = Molecule(spec["atoms"], spec["coords"])
        res = run_nmr_calc(
            mol, method="B3LYP", basis="6-31G*", progress_stream=io.StringIO()
        )
        out[name] = res.chemical_shifts_ppm
    return out


@pytest.mark.slow
@pytest.mark.parametrize("name", list(MOLECULES))
def test_shifts_near_experiment(shifts, name):
    for label, idx, exp, kind in MOLECULES[name]["checks"]:
        calc = mean(shifts[name][i] for i in idx)
        assert (
            abs(calc - exp) <= TOLERANCE[kind]
        ), f"{name} {label}: calc {calc:.2f} vs exp {exp:.2f} ppm"


@pytest.mark.slow
def test_carbon_shift_order_matches_experiment(shifts):
    co = shifts["acetone"][1]
    aromatic = mean(shifts["benzene"][i] for i in range(6))
    nitrile = shifts["acetonitrile"][1]
    methanol = shifts["methanol"][0]
    acetone_ch3 = mean(shifts["acetone"][i] for i in (2, 3))
    nitrile_ch3 = shifts["acetonitrile"][0]
    assert co > aromatic > nitrile > methanol > acetone_ch3 > nitrile_ch3
