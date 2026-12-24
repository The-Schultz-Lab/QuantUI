"""PyFock parity: QuantUI's PyFock engine vs a PyFock script on its own.

PyFock JIT-compiles its integral code on first use, so even water takes
minutes on a CI runner; these cases are in the full tier only.
"""

from __future__ import annotations

import pytest

from .compare import ParityCheck
from .helpers import dipole_debye, final_coords, fmax_limit, max_atom_gradient, norm
from .molecules import WATER, split
from .quantui_side import run_molecular
from .raw import pyfock_raw
from .raw.common import HARTREE_TO_EV

pytestmark = [
    pytest.mark.parity_full,
    pytest.mark.skipif(not pyfock_raw.available(), reason="PyFock is not installed"),
]


def _gap_ev(eps, occ):
    occupied = [i for i, o in enumerate(occ) if o > 1e-8]
    homo = occupied[-1]
    return (eps[homo + 1] - eps[homo]) * HARTREE_TO_EV


def test_pyfock_single_point(tmp_path, quantui_home):
    atoms, coords = split(WATER)
    data, _ = run_molecular(
        "pyfock", "single_point", "PBE", "def2-SVP", atoms, coords, tmp_path / "quantui"
    )
    raw = pyfock_raw.run(atoms, coords, tmp_path / "raw")
    chk = ParityCheck("pyfock", "sp-h2o-pbe-def2svp")
    chk.check("energy_hartree", data.get("energy_hartree"), raw["energy_hartree"])
    chk.check(
        "homo_lumo_gap_ev",
        data.get("homo_lumo_gap_ev"),
        _gap_ev(raw["mo_energies"], raw["mo_occupations"]),
    )
    dip = dipole_debye(raw["dipole_au"])
    chk.check("dipole_vector_debye", data.get("dipole_vector_debye"), dip)
    chk.check("dipole_moment_debye", data.get("dipole_moment_debye"), norm(dip))
    chk.check("mulliken_charges", data.get("mulliken_charges"), raw["mulliken_charges"])
    chk.finish()


def test_pyfock_geometry_opt(tmp_path, quantui_home):
    atoms, coords = split(WATER)
    fmax = 0.05
    data, _ = run_molecular(
        "pyfock",
        "geometry_opt",
        "PBE",
        "def2-SVP",
        atoms,
        coords,
        tmp_path / "quantui",
        options={"fmax": fmax},
    )
    final = final_coords(data)
    assert final, "QuantUI saved no final geometry"
    raw = pyfock_raw.run(atoms, final, tmp_path / "raw", gradient=True)
    chk = ParityCheck("pyfock", "opt-h2o-pbe-def2svp")
    chk.check(
        "energy_hartree",
        data.get("energy_hartree"),
        raw["energy_hartree"],
        note="PyFock on its own at QuantUI's final geometry",
    )
    chk.bound(
        "max_gradient_hartree_bohr",
        max_atom_gradient(raw["gradient"]),
        fmax_limit(fmax),
        note=f"PyFock analytic gradient at QuantUI's final geometry (fmax {fmax} eV/Å)",
    )
    chk.finish()
