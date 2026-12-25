"""xTB parity: QuantUI's xTB engine (tblite) vs the ``xtb`` program."""

from __future__ import annotations

import importlib.util

import pytest

from .compare import ParityCheck
from .helpers import (
    dipole_debye,
    final_coords,
    fmax_limit,
    max_atom_gradient,
    norm,
    sorted_vibrations,
    thermo_of,
)
from .molecules import ACETIC_ACID, AMMONIA, FORMALDEHYDE, SIGMA, WATER, split
from .quantui_side import run_molecular
from .raw import xtb_raw

pytestmark = [
    pytest.mark.skipif(
        importlib.util.find_spec("quantui.engines.xtb_engine") is None,
        reason="this QuantUI has no xTB engine",
    ),
    pytest.mark.skipif(
        importlib.util.find_spec("tblite") is None, reason="tblite is not installed"
    ),
    pytest.mark.skipif(
        not xtb_raw.available(), reason="the xtb program is not installed"
    ),
]

full = pytest.mark.parity_full
BASIS = "built-in"
HARTREE_J_PER_MOL = 4.3597447222071e-18 * 6.02214076e23

_MOLS = {
    "WATER": WATER,
    "AMMONIA": AMMONIA,
    "FORMALDEHYDE": FORMALDEHYDE,
    "ACETIC_ACID": ACETIC_ACID,
}


@pytest.mark.parametrize(
    "case_id,method,mol,charge,mult",
    [
        pytest.param("sp-h2o-gfn2", "GFN2-xTB", "WATER", 0, 1, id="sp-h2o-gfn2"),
        pytest.param(
            "sp-acoh-gfn2", "GFN2-xTB", "ACETIC_ACID", 0, 1, id="sp-acoh-gfn2"
        ),
        pytest.param(
            "sp-acoh-gfn1", "GFN1-xTB", "ACETIC_ACID", 0, 1, id="sp-acoh-gfn1"
        ),
        pytest.param("sp-h2op-gfn2", "GFN2-xTB", "WATER", 1, 2, id="sp-h2op-gfn2"),
        # Two unpaired electrons: the gap is above the upper SOMO.
        pytest.param("sp-h2o-t-gfn2", "GFN2-xTB", "WATER", 0, 3, id="sp-h2o-t-gfn2"),
        pytest.param(
            "sp-ch2o-gfn1",
            "GFN1-xTB",
            "FORMALDEHYDE",
            0,
            1,
            id="sp-ch2o-gfn1",
            marks=full,
        ),
    ],
)
def test_xtb_single_point(case_id, method, mol, charge, mult, tmp_path, quantui_home):
    atoms, coords = split(_MOLS[mol])
    data, _ = run_molecular(
        "xtb",
        "single_point",
        method,
        BASIS,
        atoms,
        coords,
        tmp_path / "quantui",
        charge=charge,
        multiplicity=mult,
    )
    raw = xtb_raw.run(
        "single_point",
        method,
        atoms,
        coords,
        tmp_path / "raw",
        charge=charge,
        multiplicity=mult,
    )
    chk = ParityCheck("xtb", case_id)
    chk.check("energy_hartree", data.get("energy_hartree"), raw["energy_hartree"])
    chk.check(
        "homo_lumo_gap_ev",
        data.get("homo_lumo_gap_ev"),
        raw["homo_lumo_gap_ev"],
        tol="gap_two_programs_ev",
    )
    dip = dipole_debye(raw["dipole_au"])
    chk.check("dipole_vector_debye", data.get("dipole_vector_debye"), dip)
    chk.check("dipole_moment_debye", data.get("dipole_moment_debye"), norm(dip))
    chk.check("mulliken_charges", data.get("mulliken_charges"), raw["charges"])
    q_bo = {(b["i"], b["j"]): b["mayer"] for b in data.get("bond_orders") or []}
    pairs = sorted(raw["bond_orders"])
    chk.check(
        "bond_orders",
        [q_bo.get(p) if q_bo.get(p) is not None else float("nan") for p in pairs],
        [raw["bond_orders"][p] for p in pairs],
        note=f"{len(pairs)} pairs xtb lists (Wiberg, > 0.1); QuantUI stores 4 decimals",
    )
    chk.finish()


@pytest.mark.parametrize(
    "case_id,method,mol",
    [
        pytest.param("opt-h2o-gfn2", "GFN2-xTB", "WATER", id="opt-h2o-gfn2"),
        pytest.param("opt-acoh-gfn2", "GFN2-xTB", "ACETIC_ACID", id="opt-acoh-gfn2"),
        pytest.param(
            "opt-acoh-gfn1", "GFN1-xTB", "ACETIC_ACID", id="opt-acoh-gfn1", marks=full
        ),
    ],
)
def test_xtb_geometry_opt(case_id, method, mol, tmp_path, quantui_home):
    atoms, coords = split(_MOLS[mol])
    fmax = 0.05
    data, _ = run_molecular(
        "xtb",
        "geometry_opt",
        method,
        BASIS,
        atoms,
        coords,
        tmp_path / "quantui",
        options={"fmax": fmax},
    )
    final = final_coords(data)
    assert final, "QuantUI saved no final geometry"
    chk = ParityCheck("xtb", case_id)
    at_final = xtb_raw.run("single_point", method, atoms, final, tmp_path / "raw-final")
    chk.check(
        "energy_hartree",
        data.get("energy_hartree"),
        at_final["energy_hartree"],
        note="xtb program at QuantUI's final geometry",
    )
    chk.bound(
        "max_gradient_hartree_bohr",
        max_atom_gradient(at_final["gradient"]),
        fmax_limit(fmax),
        note=f"xtb gradient at QuantUI's final geometry (fmax {fmax} eV/Å)",
    )
    own = xtb_raw.run("opt", method, atoms, coords, tmp_path / "raw-opt")
    chk.check(
        "optimized_energy_hartree",
        data.get("energy_hartree"),
        own["energy_hartree"],
        tol="opt_energy_hartree",
        note="xtb's own optimizer (--opt tight) from the same start",
    )
    chk.finish()


@pytest.mark.parametrize(
    "case_id,method,mol",
    [
        pytest.param("freq-h2o-gfn2", "GFN2-xTB", "WATER", id="freq-h2o-gfn2"),
        pytest.param(
            "freq-nh3-gfn2", "GFN2-xTB", "AMMONIA", id="freq-nh3-gfn2", marks=full
        ),
        pytest.param(
            "freq-acoh-gfn1", "GFN1-xTB", "ACETIC_ACID", id="freq-acoh-gfn1", marks=full
        ),
    ],
)
def test_xtb_frequency(case_id, method, mol, tmp_path, quantui_home):
    atoms, start = split(_MOLS[mol])
    # Both sides at xtb's own tightly optimized geometry: frequencies off a
    # stationary point depend on how rotations are projected.
    coords = xtb_raw.run("opt", method, atoms, start, tmp_path / "raw-opt")["coords"]
    data, native = run_molecular(
        "xtb", "frequency", method, BASIS, atoms, coords, tmp_path / "quantui"
    )
    raw = xtb_raw.run("hess", method, atoms, coords, tmp_path / "raw")
    chk = ParityCheck("xtb", case_id)
    chk.check("energy_hartree", data.get("energy_hartree"), raw["energy_hartree"])
    qf, qi = sorted_vibrations(native.frequencies_cm1, native.ir_intensities)
    rf, ri = sorted_vibrations(raw["frequencies_cm1"], raw["ir_intensities"])
    chk.check(
        "frequencies_cm1",
        qf,
        rf,
        note="both: central differences of analytic gradients",
    )
    chk.check("ir_intensities", qi, ri)
    thermo = thermo_of(native)
    t_k = float(thermo.get("temperature_k") or 298.15)
    chk.equal(
        "symmetry_number",
        thermo.get("symmetry_number"),
        raw.get("symmetry_number"),
        note=f"textbook value {SIGMA[mol]}",
    )
    chk.check("zpve_hartree", thermo.get("zpve_hartree"), raw["zpve_hartree"])
    chk.check("H_hartree", thermo.get("H_hartree"), raw["H_hartree"])
    chk.check("G_hartree", thermo.get("G_hartree"), raw["G_hartree"])
    raw_s = None
    if raw["H_hartree"] is not None and raw["G_hartree"] is not None:
        raw_s = (raw["H_hartree"] - raw["G_hartree"]) / t_k * HARTREE_J_PER_MOL
    chk.check(
        "S_jmol", thermo.get("S_jmol"), raw_s, note=f"raw S = (H - G)/T at {t_k} K"
    )
    chk.finish()
