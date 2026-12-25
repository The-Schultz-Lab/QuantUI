"""Psi4 parity: QuantUI's Psi4 engine vs the ``psi4`` program on its own."""

from __future__ import annotations

import math

import pytest

from .compare import ParityCheck
from .helpers import (
    dipole_debye,
    final_coords,
    max_atom_gradient,
    norm,
    sorted_vibrations,
    thermo_of,
)
from .molecules import AMMONIA, SIGMA, WATER, split
from .quantui_side import run_molecular
from .raw import psi4_raw
from .raw.common import homo_lumo_gap_ev

pytestmark = [
    pytest.mark.skipif(
        __import__("importlib").util.find_spec("psi4") is None
        or not psi4_raw.available(),
        reason="Psi4 (python module and psi4 program) is not installed",
    ),
]

full = pytest.mark.parity_full

HARTREE_J_PER_MOL = 4.3597447222071e-18 * 6.02214076e23
R_GAS = 8.314462618  # J/(mol K)

# (case id, method, basis, molecule, charge, multiplicity, marks)
SP_CASES = [
    ("sp-h2o-rhf-631gs", "RHF", "6-31G*", "WATER", 0, 1, ()),
    ("sp-h2o-b3lyp-631gs", "B3LYP", "6-31G*", "WATER", 0, 1, ()),
    ("sp-h2op-uhf-631g", "UHF", "6-31G", "WATER", 1, 2, ()),
    ("sp-h2op-b3lyp-631g", "B3LYP", "6-31G", "WATER", 1, 2, ()),
    # "RHF" on an open shell is ROHF: one orbital set, gap above the SOMO.
    ("sp-h2op-rohf-631g", "RHF", "6-31G", "WATER", 1, 2, ()),
    ("sp-h2o-mp2-631gs", "MP2", "6-31G*", "WATER", 0, 1, ()),
    ("sp-h2o-ccsdt-ccpvdz", "CCSD(T)", "cc-pVDZ", "WATER", 0, 1, (full,)),
    ("sp-nh3-pbe0-def2svp", "PBE0", "def2-SVP", "AMMONIA", 0, 1, (full,)),
    ("sp-nh3-m062x-631gs", "M06-2X", "6-31G*", "AMMONIA", 0, 1, (full,)),
    ("sp-h2o-pbed3-631gs", "PBE-D3", "6-31G*", "WATER", 0, 1, (full,)),
]

_MOLS = {"WATER": WATER, "AMMONIA": AMMONIA}


def _compare_single_point(
    chk: ParityCheck, data, raw, method: str, multiplicity: int = 1
) -> None:
    chk.check("energy_hartree", data.get("energy_hartree"), raw["energy_hartree"])
    n_alpha, n_beta = raw["n_alpha"], raw["n_beta"]
    if psi4_raw.reference(method, multiplicity) == "rohf":
        # One orbital set: the first orbital with no electron is n_alpha for
        # either spin (the singly occupied ones are not a LUMO).
        n_beta = n_alpha
    chk.check(
        "homo_lumo_gap_ev",
        data.get("homo_lumo_gap_ev"),
        homo_lumo_gap_ev(raw["eps_alpha"], raw["eps_beta"], n_alpha, n_beta),
    )
    dip = dipole_debye(raw["dipole_au"])
    chk.check("dipole_vector_debye", data.get("dipole_vector_debye"), dip)
    chk.check("dipole_moment_debye", data.get("dipole_moment_debye"), norm(dip))
    chk.check("mulliken_charges", data.get("mulliken_charges"), raw["mulliken_charges"])
    if raw.get("spin_square") is not None:
        chk.check("spin_square", data.get("spin_square"), raw["spin_square"])
    var = raw.get("variables") or {}
    if method == "MP2":
        chk.check(
            "mp2_correlation_hartree",
            data.get("mp2_correlation_hartree"),
            var.get("MP2 CORRELATION ENERGY"),
            tol="correlation_hartree",
        )
    if method.startswith("CCSD"):
        chk.check(
            "ccsd_correlation_hartree",
            data.get("ccsd_correlation_hartree"),
            var.get("CCSD CORRELATION ENERGY"),
            tol="correlation_hartree",
        )
    if method == "CCSD(T)":
        chk.check(
            "ccsd_t_correction_hartree",
            data.get("ccsd_t_correction_hartree"),
            var.get("(T) CORRECTION ENERGY"),
            tol="correlation_hartree",
        )


@pytest.mark.parametrize(
    "case_id,method,basis,mol,charge,mult",
    [pytest.param(*c[:6], id=c[0], marks=c[6]) for c in SP_CASES],
)
def test_psi4_single_point(
    case_id, method, basis, mol, charge, mult, tmp_path, quantui_home
):
    if method.endswith("-D3"):
        pytest.importorskip("dftd3", reason="D3 needs dftd3-python")
    atoms, coords = split(_MOLS[mol])
    data, _ = run_molecular(
        "psi4",
        "single_point",
        method,
        basis,
        atoms,
        coords,
        tmp_path / "quantui",
        charge=charge,
        multiplicity=mult,
    )
    raw = psi4_raw.run(
        "single_point",
        method,
        basis,
        atoms,
        coords,
        tmp_path / "raw",
        charge=charge,
        multiplicity=mult,
    )
    chk = ParityCheck("psi4", case_id)
    _compare_single_point(chk, data, raw, method, mult)
    chk.finish()


@pytest.mark.parametrize(
    "case_id,method,basis",
    [
        pytest.param("opt-h2o-rhf-631gs", "RHF", "6-31G*", id="opt-h2o-rhf-631gs"),
        pytest.param(
            "opt-h2o-b3lyp-631gs",
            "B3LYP",
            "6-31G*",
            id="opt-h2o-b3lyp-631gs",
            marks=full,
        ),
    ],
)
def test_psi4_geometry_opt(case_id, method, basis, tmp_path, quantui_home):
    atoms, coords = split(WATER)
    data, _ = run_molecular(
        "psi4", "geometry_opt", method, basis, atoms, coords, tmp_path / "quantui"
    )
    chk = ParityCheck("psi4", case_id)
    final = final_coords(data)
    assert final, "QuantUI saved no final geometry"
    # 1. Psi4 on its own, at QuantUI's final geometry: same energy, and a
    #    stationary point by optking's default criterion (max force 3e-4).
    at_final = psi4_raw.run(
        "gradient", method, basis, atoms, final, tmp_path / "raw-final"
    )
    chk.check(
        "energy_hartree",
        data.get("energy_hartree"),
        at_final["energy_hartree"],
        note="raw Psi4 single point at QuantUI's final geometry",
    )
    chk.bound(
        "max_gradient_hartree_bohr",
        max_atom_gradient(at_final["gradient"]),
        4.5e-4,
        note="raw Psi4 gradient at QuantUI's final geometry (optking max force 3e-4, x1.5)",
    )
    # 2. Psi4's own optimization from the same start ends at the same energy.
    own = psi4_raw.run(
        "geometry_opt", method, basis, atoms, coords, tmp_path / "raw-opt"
    )
    chk.check(
        "optimized_energy_hartree",
        data.get("energy_hartree"),
        own["energy_hartree"],
        tol="opt_energy_hartree",
        note="raw Psi4 optking run from the same starting geometry",
    )
    chk.finish()


@pytest.mark.parametrize(
    "case_id,method,basis,mol",
    [
        pytest.param(
            "freq-h2o-rhf-631gs", "RHF", "6-31G*", "WATER", id="freq-h2o-rhf-631gs"
        ),
        pytest.param(
            "freq-nh3-b3lyp-631gs",
            "B3LYP",
            "6-31G*",
            "AMMONIA",
            id="freq-nh3-b3lyp-631gs",
            marks=full,
        ),
    ],
)
def test_psi4_frequency(case_id, method, basis, mol, tmp_path, quantui_home):
    atoms, coords = split(_MOLS[mol])
    sigma = SIGMA[mol]
    data, native = run_molecular(
        "psi4", "frequency", method, basis, atoms, coords, tmp_path / "quantui"
    )
    raw = psi4_raw.run("frequency", method, basis, atoms, coords, tmp_path / "raw")
    chk = ParityCheck("psi4", case_id)
    chk.check("energy_hartree", data.get("energy_hartree"), raw["energy_hartree"])

    raw_freqs, raw_ints = [], []
    for (re_w, im_w), trv, inten in zip(raw["omega"], raw["trv"], raw["ir_intensity"]):
        if not trv.startswith("V"):
            continue
        raw_freqs.append(-abs(im_w) if abs(im_w) > abs(re_w) else re_w)
        raw_ints.append(inten)
    rf, ri = sorted_vibrations(raw_freqs, raw_ints)
    qf, qi = sorted_vibrations(native.frequencies_cm1, native.ir_intensities)
    chk.check("frequencies_cm1", qf, rf)
    chk.check("ir_intensities", qi, ri)

    thermo = thermo_of(native)
    var = raw["variables"]
    t_k = float(thermo.get("temperature_k") or 298.15)
    sigma_q, sigma_r = thermo.get("symmetry_number"), raw.get("symmetry_number")
    raw_g = var.get("GIBBS FREE ENERGY")
    raw_s = None
    if var.get("ENTHALPY") is not None and raw_g is not None:
        raw_s = (var["ENTHALPY"] - raw_g) / t_k * HARTREE_J_PER_MOL
    note = f"raw S = (H - G)/T at {t_k} K"
    if sigma_q and sigma_r and int(sigma_q) != int(sigma_r) and raw_s is not None:
        # S_rot = R[... - ln sigma]: put the raw S and G on QuantUI's sigma.
        shift = R_GAS * math.log(int(sigma_q) / int(sigma_r))
        raw_s -= shift
        raw_g += t_k * shift / HARTREE_J_PER_MOL
        note += (
            f"; raw S, G re-based from Psi4's sigma {sigma_r} to QuantUI's {sigma_q}"
        )
        chk.check(
            "symmetry_number",
            sigma_q,
            sigma_r,
            allowance=(
                "QuantUI takes sigma from its point group at a 0.01 Å tolerance "
                f"(textbook value {sigma}); Psi4's strict detection differs"
            ),
        )
    else:
        chk.equal("symmetry_number", sigma_q, sigma_r, note=f"textbook value {sigma}")
    chk.check("zpve_hartree", thermo.get("zpve_hartree"), var.get("ZPVE"))
    chk.check("H_hartree", thermo.get("H_hartree"), var.get("ENTHALPY"))
    chk.check("G_hartree", thermo.get("G_hartree"), raw_g, note=note)
    chk.check("S_jmol", thermo.get("S_jmol"), raw_s, note=note)
    chk.finish()
