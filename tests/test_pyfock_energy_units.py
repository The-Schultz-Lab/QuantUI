"""PyFock step energies are converted back with PyFock's own eV/Hartree.

PyFock's ASE calculator reports energies in eV using pyfock.Data.au2eVFactor
(27.211324570273), not the CODATA 2018 value QuantUI uses; dividing by
QuantUI's factor shifted every optimization step energy by 2.3e-6 of the
total (found by the backend cross-check).
"""

from __future__ import annotations

import sys
import types

import pytest

from quantui.optimizer import ev_per_hartree_for
from quantui.session_calc import HARTREE_TO_EV


def test_pyscf_uses_quantui_factor():
    assert ev_per_hartree_for("pyscf") == pytest.approx(HARTREE_TO_EV, abs=0)


def test_pyfock_uses_its_own_factor(monkeypatch):
    fake = types.ModuleType("pyfock")
    fake.Data = types.SimpleNamespace(au2eVFactor=27.211324570273)
    monkeypatch.setitem(sys.modules, "pyfock", fake)
    f = ev_per_hartree_for("pyfock")
    assert f == 27.211324570273
    # Round trip of a water-sized energy is exact with the engine's factor,
    # and off by ~1.7e-4 Eh with QuantUI's.
    e_ha = -76.2720937503
    assert (e_ha * f) / f == pytest.approx(e_ha, abs=1e-12)
    assert abs((e_ha * f) / HARTREE_TO_EV - e_ha) > 1e-4


def test_pyfock_missing_falls_back(monkeypatch):
    monkeypatch.setitem(sys.modules, "pyfock", None)  # import raises ImportError
    assert ev_per_hartree_for("pyfock") == pytest.approx(HARTREE_TO_EV, abs=0)
