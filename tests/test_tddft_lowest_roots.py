"""TD-DFT reports the lowest requested excited states.

PySCF's Davidson solver converges to the roots its start vectors reach, so
asking it for exactly n states can skip low ones (UHF OH/6-31G with 2 states
returned 8.87 and 10.36 eV and missed the 4.48 eV state). QuantUI solves for
a few extra states and keeps the lowest n.
"""

from __future__ import annotations

import io
from types import SimpleNamespace

import numpy as np
import pytest

from quantui.tddft_calc import _keep_lowest, solver_nstates


class TestSolverNstates:
    def test_adds_at_least_three(self):
        occ = np.array([2.0] * 5 + [0.0] * 20)  # 5 x 20 = 100 excitations
        assert solver_nstates(2, occ) == 5
        assert solver_nstates(10, occ) == 13
        assert solver_nstates(20, occ) == 26

    def test_capped_by_the_excitation_space(self):
        occ = np.array([2.0, 0.0, 0.0])  # 1 x 2 = 2 excitations
        assert solver_nstates(1, occ) == 2
        assert solver_nstates(2, occ) == 2

    def test_unrestricted_counts_both_spins(self):
        occ = np.array([[1, 1, 0, 0], [1, 0, 0, 0]], dtype=float)  # 2*2 + 1*3
        assert solver_nstates(5, occ) == 7

    def test_never_below_the_request(self):
        occ = np.array([2.0, 0.0])
        assert solver_nstates(4, occ) == 4


def test_keep_lowest_reorders_and_trims():
    td = SimpleNamespace(
        e=np.array([0.3, 0.1, 0.2, 0.4]),
        xy=["c", "a", "b", "d"],
        converged=np.array([True, False, True, True]),
    )
    _keep_lowest(td, 2)
    assert list(td.e) == [0.1, 0.2]
    assert td.xy == ["a", "b"]
    assert list(td.converged) == [False, True]


@pytest.mark.parametrize(
    "atoms,coords,lowest_ev",
    [
        (["O", "H"], [[0.0, 0.0, 0.0], [0.0, 0.0, 0.97]], 4.48),
        (
            ["N", "H", "H"],
            [[0.0, 0.0, 0.1478], [0.0, 0.7958, -0.5174], [0.0, -0.7958, -0.5174]],
            2.24,
        ),
    ],
)
def test_open_shell_lowest_roots_match_a_generous_solve(atoms, coords, lowest_ev):
    pytest.importorskip("pyscf")
    from pyscf import gto, scf

    from quantui import Molecule
    from quantui.tddft_calc import run_tddft_calc

    r = run_tddft_calc(
        Molecule(atoms, coords, multiplicity=2),
        "UHF",
        "6-31G",
        nstates=2,
        progress_stream=io.StringIO(),
    )
    assert r.converged and len(r.excitation_energies_ev) == 2
    mol = gto.M(atom=list(zip(atoms, coords)), basis="6-31G", spin=1, verbose=0)
    mf = scf.UHF(mol)
    mf.kernel()
    td = mf.TDHF()
    td.nstates = 12
    td.kernel()
    ref = np.sort(td.e)[:2] * 27.211386245988
    assert r.excitation_energies_ev == pytest.approx(list(ref), abs=1e-3)
    assert r.excitation_energies_ev[0] == pytest.approx(lowest_ev, abs=0.01)
