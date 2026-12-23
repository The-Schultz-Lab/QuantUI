"""Reference cases and tolerances for the backend cross-check.

Pure data: no QuantUI imports, so :mod:`quantui.xcheck.reference` may use it.

Geometries are in Ångström. They are reasonable starting structures, not
optimized ones: the cross-check compares QuantUI and the backend *at the same
geometry*, so the geometry only has to be sensible.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

Coords = Tuple[Tuple[float, float, float], ...]

# ---------------------------------------------------------------------------
# Tolerances: quantity -> (absolute tolerance, relative tolerance, unit).
# A value passes when |quantui - reference| <= max(abs, rel * |reference|).
# Change a tolerance only with a reason in the commit message; a known,
# intended difference is an *allowance* on the case, never a wider tolerance
# here (DEC-032).
# ---------------------------------------------------------------------------
TOLERANCES: Dict[str, Tuple[float, float, str]] = {
    "energy_hartree": (1e-6, 0.0, "Eh"),
    "homo_lumo_gap_ev": (3e-4, 0.0, "eV"),
    "spin_square": (1e-4, 0.0, ""),
    "dipole_moment_debye": (1e-3, 0.0, "D"),
    "dipole_vector_debye": (1e-3, 0.0, "D"),
    "mulliken_charges": (1e-3, 0.0, "e"),
    "npa_charges": (1e-3, 0.0, "e"),
    "scf_variant": (0.0, 0.0, ""),
    "frequencies_cm1": (0.5, 0.0, "cm⁻¹"),
    "ir_intensities": (0.5, 0.02, "km/mol"),
    "zpve_hartree": (1e-6, 0.0, "Eh"),
    "H_hartree": (1e-6, 0.0, "Eh"),
    "G_hartree": (1e-6, 0.0, "Eh"),
    "S_jmol": (0.01, 0.0, "J/(mol·K)"),
    "excitation_energies_ev": (5e-4, 0.0, "eV"),
    "oscillator_strengths": (1e-3, 0.0, ""),
    "rotatory_strengths_velocity": (0.05, 0.02, "10⁻⁴⁰ esu²cm²"),
    "shielding_iso_ppm": (0.05, 0.0, "ppm"),
    "chemical_shifts_ppm": (1e-6, 0.0, "ppm"),
    "max_gradient_hartree_bohr": (0.0, 0.0, "Eh/bohr"),
    # Relaxed scans: the backend energy at QuantUI's saved constrained
    # geometry, and the constrained coordinates measured on it.
    "scan_energies_hartree": (1e-6, 0.0, "Eh"),
    "scan_bond_angstrom": (1e-4, 0.0, "Å"),
    "scan_angle_degree": (1e-2, 0.0, "°"),
    "j_coupling_hz": (0.05, 0.0, "Hz"),
    "point_group": (0.0, 0.0, ""),
}


@dataclass(frozen=True)
class XCase:
    """One reference case.

    ``allowances`` maps a quantity to the documented reason QuantUI's value is
    *meant* to differ from the bare backend (for example a correction QuantUI
    adds on purpose). Such a row is reported as ``allowance`` with the
    difference shown, never as a pass.
    """

    case_id: str
    calc_type: str
    atoms: Tuple[str, ...]
    coords: Coords
    method: str
    basis: str
    charge: int = 0
    multiplicity: int = 1
    tier: str = "quick"
    solvent: Optional[str] = None
    # Literature static dielectric constant the *reference* uses for
    # ``solvent``; QuantUI's own table is audited against it.
    solvent_eps: Optional[float] = None
    options: Mapping[str, Any] = field(default_factory=dict)
    allowances: Mapping[str, str] = field(default_factory=dict)
    paths: Tuple[str, ...] = ("worker",)
    # Quantum engine(s) the case runs QuantUI with. PyFock cases use the app
    # path (the batch worker is PySCF-only) and PyFock's own method/basis set.
    engines: Tuple[str, ...] = ("pyscf",)
    description: str = ""


_H2O: Coords = (
    (0.0, 0.0, 0.1173),
    (0.0, 0.7572, -0.4692),
    (0.0, -0.7572, -0.4692),
)
_NH3: Coords = (
    (0.0, 0.0, 0.1162),
    (0.0, 0.9377, -0.2712),
    (0.8121, -0.4689, -0.2712),
    (-0.8121, -0.4689, -0.2712),
)
_CH2O: Coords = (
    (0.0, 0.0, -0.5296),
    (0.0, 0.0, 0.6762),
    (0.0, 0.9377, -1.1157),
    (0.0, -0.9377, -1.1157),
)
_CH4: Coords = (
    (0.0, 0.0, 0.0),
    (0.6291, 0.6291, 0.6291),
    (-0.6291, -0.6291, 0.6291),
    (-0.6291, 0.6291, -0.6291),
    (0.6291, -0.6291, -0.6291),
)
# Hydrogen peroxide, C2 (chiral): a small molecule with a non-zero ECD.
_H2O2: Coords = (
    (0.0, 0.734058, -0.052750),
    (0.0, -0.734058, -0.052750),
    (0.839547, 0.880752, 0.422001),
    (-0.839547, -0.880752, 0.422001),
)
_OH: Coords = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.9697))
# NH3 nudged off C3v by up to 0.0005 A: still C3v at the 0.01 A detection
# tolerance, but not exactly symmetric, so Keep symmetry has work to do.
_NH3_NUDGED: Coords = (
    (0.0004, -0.0003, 0.1165),
    (0.0, 0.9381, -0.2709),
    (0.8118, -0.4692, -0.2715),
    (-0.8124, -0.4686, -0.2712),
)

CASES: Tuple[XCase, ...] = (
    # ---- quick tier: seconds, runs in normal CI --------------------------
    XCase(
        "sp-h2o-rhf-sto3g",
        "single_point",
        ("O", "H", "H"),
        _H2O,
        "RHF",
        "STO-3G",
        paths=("worker", "session"),
        description="Closed-shell HF single point.",
    ),
    XCase(
        "sp-h2o-b3lyp-631g",
        "single_point",
        ("O", "H", "H"),
        _H2O,
        "B3LYP",
        "6-31G",
        paths=("worker", "session"),
        description="Closed-shell DFT single point (functional definition, grid).",
    ),
    XCase(
        "sp-oh-uhf-sto3g",
        "single_point",
        ("O", "H"),
        _OH,
        "UHF",
        "STO-3G",
        multiplicity=2,
        description="Open-shell doublet: UHF dispatch, <S^2>, frontier gap over both spins.",
    ),
    XCase(
        "sp-h2-rhf-stretched-stability",
        "single_point",
        ("H", "H"),
        ((0.0, 0.0, 0.0), (0.0, 0.0, 2.5)),
        "RHF",
        "6-31G",
        options={"stability_check": True},
        paths=("worker", "session"),
        description="Stretched H2: RHF is unstable toward UHF; reported UHF energy.",
    ),
    XCase(
        "sp-h2o-mp2-sto3g",
        "single_point",
        ("O", "H", "H"),
        _H2O,
        "MP2",
        "STO-3G",
        description="Post-HF correlation added to the reported total.",
    ),
    XCase(
        "freq-h2o-rhf-sto3g",
        "frequency",
        ("O", "H", "H"),
        _H2O,
        "RHF",
        "STO-3G",
        description="Harmonic frequencies, IR intensities, thermochemistry.",
    ),
    XCase(
        "td-h2o-b3lyp-sto3g",
        "tddft",
        ("O", "H", "H"),
        _H2O,
        "B3LYP",
        "STO-3G",
        options={"nstates": 4},
        description="TD-DFT excitation energies and oscillator strengths.",
    ),
    XCase(
        "td-nh2-uhf-631g",
        "tddft",
        ("N", "H", "H"),
        (
            (0.0, 0.0, 0.1478),
            (0.0, 0.7958, -0.5174),
            (0.0, -0.7958, -0.5174),
        ),
        "UHF",
        "6-31G",
        multiplicity=2,
        options={"nstates": 3},
        description="Open-shell excitations: the lowest roots, not just the "
        "ones the solver reaches when asked for exactly nstates.",
    ),
    XCase(
        "opt-h2o-rhf-sto3g",
        "geometry_opt",
        ("O", "H", "H"),
        _H2O,
        "RHF",
        "STO-3G",
        options={"fmax": 0.05},
        description="The final geometry is a stationary point of the backend.",
    ),
    XCase(
        "pes2d-h2o-rhf-sto3g",
        "pes_scan",
        ("O", "H", "H"),
        _H2O,
        "RHF",
        "STO-3G",
        options={
            "scan_type": "bond",
            "atom_indices": [0, 1],
            "start": 0.9,
            "stop": 1.1,
            "steps": 3,
            "scan2_type": "angle",
            "scan2_atom_indices": [1, 0, 2],
            "scan2_start": 95.0,
            "scan2_stop": 115.0,
            "scan2_steps": 3,
            "fmax": 0.05,
        },
        description="2-D relaxed scan (O-H bond x H-O-H angle, 3 x 3): at each "
        "grid point the backend energy at QuantUI's constrained geometry, and "
        "both constrained coordinates.",
    ),
    XCase(
        "opt-nh3-rhf-sto3g-keepsym",
        "geometry_opt",
        ("N", "H", "H", "H"),
        _NH3_NUDGED,
        "RHF",
        "STO-3G",
        options={"fmax": 0.05, "keep_symmetry": True},
        description="Keep symmetry: a stationary point that is exactly C3v.",
    ),
    # ---- full tier: minutes ---------------------------------------------
    XCase(
        "sp-ch2o-pbe0-631gs",
        "single_point",
        ("C", "O", "H", "H"),
        _CH2O,
        "PBE0",
        "6-31G*",
        tier="full",
    ),
    XCase(
        "sp-ch2o-m062x-631gs",
        "single_point",
        ("C", "O", "H", "H"),
        _CH2O,
        "M06-2X",
        "6-31G*",
        tier="full",
    ),
    XCase(
        "sp-ch2o-camb3lyp-631gs",
        "single_point",
        ("C", "O", "H", "H"),
        _CH2O,
        "CAM-B3LYP",
        "6-31G*",
        tier="full",
    ),
    XCase(
        "sp-ch2o-wb97xd3bj-631gs",
        "single_point",
        ("C", "O", "H", "H"),
        _CH2O,
        "wB97X-D3(BJ)",
        "6-31G*",
        tier="full",
        description=(
            "QuantUI builds wB97X-D3(BJ) from wB97X-V without VV10 plus D3(BJ); "
            "the reference uses PySCF's own 'wb97x-d3bj', so the totals, "
            "dispersion included, must agree."
        ),
    ),
    XCase(
        "sp-h2o-pbe-ccpvdz",
        "single_point",
        ("O", "H", "H"),
        _H2O,
        "PBE",
        "cc-pVDZ",
        tier="full",
    ),
    XCase(
        "sp-h2o-ccsdt-631g",
        "single_point",
        ("O", "H", "H"),
        _H2O,
        "CCSD(T)",
        "6-31G",
        tier="full",
    ),
    XCase(
        "sp-h2o-b3lyp-631gs-water",
        "single_point",
        ("O", "H", "H"),
        _H2O,
        "B3LYP",
        "6-31G*",
        tier="full",
        solvent="Water",
        # Water, 25 C: 78.3553 (Minnesota Solvent Descriptor Database; also
        # the value in PySCF's SMD solvent table).
        solvent_eps=78.3553,
        description="C-PCM energy; also audits QuantUI's dielectric table.",
    ),
    XCase(
        "freq-nh3-b3lyp-631gs",
        "frequency",
        ("N", "H", "H", "H"),
        _NH3,
        "B3LYP",
        "6-31G*",
        tier="full",
        description="C3v: rotational symmetry number 3 in S and G.",
    ),
    XCase(
        "td-ch2o-camb3lyp-631gs",
        "tddft",
        ("C", "O", "H", "H"),
        _CH2O,
        "CAM-B3LYP",
        "6-31G*",
        tier="full",
        options={"nstates": 5},
    ),
    XCase(
        "td-h2o2-b3lyp-631gs-ecd",
        "tddft",
        ("O", "O", "H", "H"),
        _H2O2,
        "B3LYP",
        "6-31G*",
        tier="full",
        options={"nstates": 4},
        description="Chiral C2 molecule: ECD rotatory strengths.",
    ),
    XCase(
        "nmr-ch4-b3lyp-631gs",
        "nmr",
        ("C", "H", "H", "H", "H"),
        _CH4,
        "B3LYP",
        "6-31G*",
        tier="full",
        description="GIAO isotropic shieldings; shift = reference - sigma.",
    ),
    # ---- PyFock engine (PBE with def2 sets only): QuantUI's PyFock path vs
    # PySCF with density fitting, which is what PyFock computes. -----------
    XCase(
        "pf-sp-h2o-pbe-def2svp",
        "single_point",
        ("O", "H", "H"),
        _H2O,
        "PBE",
        "def2-SVP",
        tier="full",
        paths=("session",),
        engines=("pyfock",),
        description="PyFock single point vs PySCF (density-fitted) PBE.",
    ),
    XCase(
        "pf-opt-h2o-pbe-def2svp",
        "geometry_opt",
        ("O", "H", "H"),
        _H2O,
        "PBE",
        "def2-SVP",
        tier="full",
        options={"fmax": 0.05},
        paths=("session",),
        engines=("pyfock",),
        description="PyFock optimization ends at a PySCF (density-fitted) stationary point.",
    ),
    # ---- Psi4 engine: QuantUI's Psi4 path vs PySCF (exact integrals, the
    # same conventions; quick tier so the Psi4 CI job runs them). -----------
    XCase(
        "ps-sp-h2o-rhf-631gs",
        "single_point",
        ("O", "H", "H"),
        _H2O,
        "RHF",
        "6-31G*",
        paths=("session",),
        engines=("psi4",),
        description="Psi4 RHF single point vs PySCF.",
    ),
    XCase(
        "ps-sp-h2o-b3lyp-631gs",
        "single_point",
        ("O", "H", "H"),
        _H2O,
        "B3LYP",
        "6-31G*",
        paths=("session",),
        engines=("psi4",),
        description="Psi4 B3LYP (VWN1RPA, as PySCF and Gaussian) vs PySCF.",
    ),
    XCase(
        "ps-sp-h2op-uhf-631g",
        "single_point",
        ("O", "H", "H"),
        _H2O,
        "UHF",
        "6-31G",
        charge=1,
        multiplicity=2,
        paths=("session",),
        engines=("psi4",),
        description="Psi4 UHF doublet (H2O+) vs PySCF, incl. <S^2>.",
    ),
    XCase(
        "ps-sp-h2o-ccsdt-ccpvdz",
        "single_point",
        ("O", "H", "H"),
        _H2O,
        "CCSD(T)",
        "cc-pVDZ",
        paths=("session",),
        engines=("psi4",),
        description="Psi4 conventional CCSD(T) vs PySCF.",
    ),
    XCase(
        "ps-opt-h2o-rhf-631gs",
        "geometry_opt",
        ("O", "H", "H"),
        _H2O,
        "RHF",
        "6-31G*",
        paths=("session",),
        engines=("psi4",),
        description="Psi4 optking optimization ends at a PySCF stationary point.",
    ),
    XCase(
        "nmrj-ch4-b3lyp-631g",
        "nmr",
        ("C", "H", "H", "H", "H"),
        _CH4,
        "B3LYP",
        "6-31G",
        tier="full",
        options={"j_couplings": True},
        description="Spin-spin coupling constants J (Hz, 13C/1H): FC + SD + "
        "PSO + DSO for every C-H and H-H pair.",
    ),
)


def cases_for(
    tier: str = "quick",
    ids: Optional[Sequence[str]] = None,
    engine: Optional[str] = None,
) -> Tuple[XCase, ...]:
    """Cases for *tier* (``quick`` or ``full``; ``full`` includes quick).

    *ids* restricts the selection to those case ids (any tier). *engine*
    (``pyscf`` / ``pyfock`` / ``psi4``) keeps only cases that run on that engine; an
    explicitly requested id for another engine is an error.
    """
    if ids:
        wanted = set(ids)
        unknown = wanted - {c.case_id for c in CASES}
        if unknown:
            raise ValueError(f"Unknown xcheck case id(s): {', '.join(sorted(unknown))}")
        picked = tuple(c for c in CASES if c.case_id in wanted)
        if engine:
            other = [c.case_id for c in picked if engine not in c.engines]
            if other:
                raise ValueError(
                    f"case(s) {', '.join(other)} do not run on {engine}; "
                    f"use --engine {picked[0].engines[0]}"
                )
        return picked
    if tier not in ("quick", "full"):
        raise ValueError(f"tier must be 'quick' or 'full', not {tier!r}")
    return tuple(
        c
        for c in CASES
        if (tier == "full" or c.tier == "quick")
        and (engine is None or engine in c.engines)
    )
