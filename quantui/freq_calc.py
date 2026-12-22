"""
Vibrational frequency analysis using PySCF's analytical Hessian.

Runs an SCF calculation and then computes the analytical Hessian to
obtain vibrational frequencies, zero-point vibrational energy (ZPVE),
and (where available) IR intensities.

Platform notes
--------------
Requires PySCF — Linux / macOS / WSL only.

Educational value
-----------------
* Students see which vibrational modes are IR-active and which are not.
* ZPVE correction shows how quantum mechanical zero-point motion contributes
  to molecular stability.
* Imaginary frequencies flag a transition state or saddle point — the
  geometry should be optimised first.

Typical usage
-------------
>>> from quantui.freq_calc import run_freq_calc
>>> result = run_freq_calc(molecule, method="RHF", basis="STO-3G")
>>> print(result.frequencies_cm1[:6])  # first 6 vibrational modes
"""

from __future__ import annotations

import logging
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import IO, Any, Dict, List, Optional, cast

from .config import DEFAULT_FMAX as _DEFAULT_FMAX
from .molecule import Molecule
from .session_calc import HARTREE_TO_EV
from .symmetry import normalize_symmetry_number

logger = logging.getLogger(__name__)

# 1 cm^-1 = h·c·100 / E_h  (NIST 2018 CODATA)
_CM1_TO_HARTREE: float = 4.556335252912e-6

# Exact: 1 Hartree = HARTREE_TO_EV * e * N_A joules/mol
_HARTREE_TO_JMOL: float = 2625499.6  # J/mol per Hartree (NIST 2018 CODATA)

# Stationary-point check. Harmonic frequencies and thermochemistry assume
# the gradient is zero. Above this largest per-atom force (eV/Å, the
# optimizer's fmax convention) the result card warns that the geometry is not
# a stationary point. Same value as the Geometry Opt default, so a structure
# optimized here with default settings passes.
STATIONARY_FMAX_EV_PER_ANG: float = _DEFAULT_FMAX


def is_stationary(max_force_ev_per_ang: Optional[float]) -> Optional[bool]:
    """``True``/``False`` against the threshold, ``None`` when not measured."""
    if max_force_ev_per_ang is None:
        return None
    return float(max_force_ev_per_ang) <= STATIONARY_FMAX_EV_PER_ANG


# ============================================================================
# Result dataclass
# ============================================================================


@dataclass
class ThermoData:
    """Thermochemistry: ideal gas, rigid rotor, harmonic oscillator.

    All energies are in Hartrees; entropy and heat capacities in J/(mol·K).
    U (``E_thermal_hartree``), H and G include the SCF electronic energy.
    Defaults to 298.15 K / 1 atm; :func:`compute_thermochemistry` recomputes
    at any temperature and pressure from stored frequencies.
    """

    zpve_hartree: float
    H_hartree: float
    S_jmol: float
    G_hartree: float
    temperature_k: float = 298.15
    pressure_atm: float = 1.0
    E_thermal_hartree: Optional[float] = None
    Cv_jmolk: Optional[float] = None
    Cp_jmolk: Optional[float] = None
    # Rotational symmetry number used for S_rot (2 for water, 3 for NH3).
    symmetry_number: Optional[int] = None
    # Point group sigma was taken from (PySCF name, e.g. "D6h"); None when
    # PySCF's own detection was used. With an override this is still the
    # detected group, shown next to the sigma the user set.
    symmetry_group: Optional[str] = None
    # True when symmetry_number was set by the user (audit SCF-4), not
    # detected; symmetry_number_detected then keeps the detected value.
    symmetry_overridden: bool = False
    symmetry_number_detected: Optional[int] = None
    # Higher point group the geometry nearly has (within the loose 0.05 Å
    # tolerance) when that would change sigma; shown as a hint pointing at
    # the sigma override (DEC-038). None when there is no such group.
    symmetry_group_nearly: Optional[str] = None


# Molar gas constant in J/(mol·K) (CODATA 2018), for the sigma override.
_GAS_CONSTANT_JMOLK: float = 8.314462618


def apply_symmetry_number(thermo: ThermoData, sigma: Optional[int]) -> ThermoData:
    """*thermo* with the rotational symmetry number set to *sigma* (SCF-4).

    Point-group detection can miss symmetry at a slightly distorted geometry
    (benzene at D2h gets sigma 4, not 12), so a student can set sigma
    themselves. Only the rotational entropy depends on it
    (S_rot = R[... - ln sigma]), so S changes by -R ln(sigma / sigma_old) and
    G = H - TS follows; ZPE, U, H, Cv and Cp do not change. ``None`` (auto)
    returns *thermo* unchanged. If *thermo* has no recorded sigma there is
    nothing to correct from, and it is returned unchanged.
    """
    import dataclasses
    import math

    sigma = normalize_symmetry_number(sigma)
    if sigma is None:
        return thermo
    old = thermo.symmetry_number
    if old is None or old < 1:
        logger.warning(
            "Symmetry number override %s ignored: no detected symmetry number "
            "to correct from.",
            sigma,
        )
        return thermo
    detected = thermo.symmetry_number_detected if thermo.symmetry_overridden else old
    ds_jmolk = -_GAS_CONSTANT_JMOLK * math.log(sigma / old)
    s_jmol = thermo.S_jmol + ds_jmolk
    g_hartree = thermo.G_hartree - thermo.temperature_k * ds_jmolk / _HARTREE_TO_JMOL
    return dataclasses.replace(
        thermo,
        S_jmol=s_jmol,
        G_hartree=g_hartree,
        symmetry_number=sigma,
        symmetry_overridden=True,
        symmetry_number_detected=detected,
    )


def _cm1_to_thermo_au(frequencies_cm1: Any) -> Any:
    """Wavenumbers → the frequency unit ``pyscf.hessian.thermo`` expects.

    PySCF's ``harmonic_analysis`` ``freq_au`` is an angular frequency in
    sqrt(Eh / (amu bohr^2)), which ``thermo`` turns into Hz with
    ``au2hz``. It is NOT an energy in Hartree: multiplying cm^-1 by the
    cm^-1→Hartree factor is off by orders of magnitude.
    """
    import numpy as np
    from pyscf.data import nist

    au2hz = (nist.HARTREE2J / (nist.ATOMIC_MASS * nist.BOHR_SI**2)) ** 0.5 / (2 * np.pi)
    c_cm_per_s = nist.LIGHT_SPEED_SI * 100.0
    return np.asarray(frequencies_cm1, dtype=float) * c_cm_per_s / au2hz


def _thermo_value(v: Any) -> float:
    """PySCF 2.x returns (value, unit) tuples; older versions plain floats."""
    if isinstance(v, (tuple, list)):
        return float(v[0])
    if hasattr(v, "item"):
        return float(v.item())
    return float(v)


def _run_thermo(
    pyscf_thermo: Any,
    model: Any,
    freq_au: Any,
    temperature_k: float,
    pressure_atm: float,
    *,
    fallback_zpve: float = 0.0,
) -> ThermoData:
    """PySCF ``hessian.thermo.thermo`` → :class:`ThermoData`.

    The rotational symmetry number comes from QuantUI's own point group
    (:func:`~quantui.symmetry.detect_point_group`, the group the UI shows):
    at PySCF's strict default an optimized water or NH3 gets sigma = 1
    instead of 2 or 3, and even at 0.01 Å PySCF's single-tolerance detection
    gives the bundled benzene D2h (sigma 4, not 12; audit SCF-4/GEOM-7). The
    entropy and G are corrected by -R ln(sigma / sigma_PySCF).
    """
    from .symmetry import (
        detect_point_group,
        detection_tolerance,
        rotational_symmetry_number,
    )

    pressure_pa = float(pressure_atm) * 101325.0
    with detection_tolerance():
        try:
            tout = pyscf_thermo.thermo(model, freq_au, temperature_k, pressure_pa)
        except TypeError:  # very old PySCF: no pressure argument
            tout = pyscf_thermo.thermo(model, freq_au, temperature_k)

    def _first(*keys: str) -> Any:
        for k in keys:
            if tout.get(k) is not None:
                return tout[k]
        return None

    # PySCF 2.x (>=2.6) uses "H_tot"/"S_tot"; earlier versions used "H"/"S".
    h_raw = _first("H_tot", "H", "Htot", "H_0K")
    s_raw = _first("S_tot", "S", "Stot")
    z_raw = _first("ZPE", "zpve", "ZPE_vib")
    if h_raw is None or s_raw is None:
        raise KeyError(f"Missing H or S in thermo dict (keys: {sorted(tout.keys())})")
    h = _thermo_value(h_raw)
    # PySCF's thermo() returns S_tot (and Cv/Cp) in Eh/K, not J/(mol·K).
    # Convert for storage/display; G = H - T*S uses the Eh/K value.
    s_eh = _thermo_value(s_raw)

    def _jmolk(*keys: str) -> Optional[float]:
        raw = _first(*keys)
        return None if raw is None else _thermo_value(raw) * _HARTREE_TO_JMOL

    u_raw = _first("E_tot")
    sigma_raw = _first("sym_number")
    sigma = int(round(_thermo_value(sigma_raw))) if sigma_raw is not None else None
    sigma_group: Optional[str] = None
    sigma_nearly: Optional[str] = None
    if sigma is not None:
        pg = None
        try:
            mol = getattr(model, "mol", model)
            pg = detect_point_group(
                [mol.atom_pure_symbol(i) for i in range(mol.natm)],
                mol.atom_coords(unit="Angstrom").tolist(),
            )
        except Exception as exc:  # noqa: BLE001 — keep PySCF's sigma
            logger.debug("Point group for sigma failed: %s", exc)
        if pg is not None:
            new_sigma = rotational_symmetry_number(pg.group)
            if new_sigma != sigma:
                # S_rot = R[... - ln sigma]; nothing else depends on sigma.
                import math

                from pyscf.data import nist

                kb_eh = nist.BOLTZMANN / nist.HARTREE2J
                s_eh -= kb_eh * math.log(new_sigma / sigma)
                sigma = new_sigma
            sigma_group = pg.group
            if pg.loose_group and rotational_symmetry_number(pg.loose_group) != sigma:
                sigma_nearly = pg.loose_group
    return ThermoData(
        zpve_hartree=_thermo_value(z_raw) if z_raw is not None else fallback_zpve,
        H_hartree=h,
        S_jmol=s_eh * _HARTREE_TO_JMOL,
        G_hartree=h - float(temperature_k) * s_eh,
        temperature_k=float(temperature_k),
        pressure_atm=float(pressure_atm),
        E_thermal_hartree=_thermo_value(u_raw) if u_raw is not None else None,
        Cv_jmolk=_jmolk("Cv_tot"),
        Cp_jmolk=_jmolk("Cp_tot"),
        symmetry_number=sigma,
        symmetry_group=sigma_group,
        symmetry_group_nearly=sigma_nearly,
    )


def compute_thermochemistry(
    atoms: List[str],
    coordinates: List[List[float]],
    *,
    energy_hartree: float,
    frequencies_cm1: List[float],
    charge: int = 0,
    multiplicity: int = 1,
    temperature_k: float = 298.15,
    pressure_atm: float = 1.0,
    symmetry_number: Optional[int] = None,
) -> ThermoData:
    """Thermochemistry at any temperature and pressure from stored results.

    Needs only the geometry (Å), the SCF energy and the harmonic
    frequencies — no new SCF or Hessian — so the UI can recompute it as the
    user changes T or P. Imaginary modes (negative entries) are left out of
    the vibrational partition function, as in the original calculation.
    *symmetry_number* overrides the detected rotational symmetry number
    (``None`` or 0 = detect it; see :func:`apply_symmetry_number`).
    """
    sigma = normalize_symmetry_number(symmetry_number)
    from pyscf import gto
    from pyscf.hessian import thermo as pyscf_thermo

    if temperature_k <= 0 or pressure_atm <= 0:
        raise ValueError("temperature and pressure must be positive")
    atom_spec = [(a, list(map(float, c))) for a, c in zip(atoms, coordinates)]
    spin = int(multiplicity) - 1
    try:
        mol = gto.M(atom=atom_spec, basis="sto-3g", charge=charge, spin=spin, verbose=0)
    except Exception:  # noqa: BLE001 — elements beyond STO-3G: no basis needed
        mol = gto.M(atom=atom_spec, basis={}, charge=charge, spin=spin, verbose=0)
    freq_au = _cm1_to_thermo_au(frequencies_cm1)
    model = SimpleNamespace(mol=mol, e_tot=float(energy_hartree))
    thermo = _run_thermo(pyscf_thermo, model, freq_au, temperature_k, pressure_atm)
    return apply_symmetry_number(thermo, sigma)


@dataclass
class FreqResult:
    """Structured output from a vibrational frequency analysis.

    Attributes:
        energy_hartree: SCF energy at the input geometry in Hartrees.
        homo_lumo_gap_ev: HOMO-LUMO gap in eV, or ``None``.
        converged: ``True`` only when BOTH the SCF converged AND the
            Hessian/harmonic-analysis step actually completed
            — e.g. a ROHF reference whose analytic Hessian PySCF doesn't
            support on this path used to report ``converged=True`` with
            ``frequencies_cm1=[]``, since this flag came solely from the
            SCF. A frequency calculation with no computed Hessian is not a
            successful frequency analysis, whatever the reference SCF did.
        n_iterations: Number of SCF macro-iterations.
        method: Calculation method (e.g. ``'RHF'``, ``'B3LYP'``).
        basis: Basis set (e.g. ``'STO-3G'``).
        formula: Hill-notation molecular formula.
        frequencies_cm1: Vibrational frequencies in cm⁻¹.  Negative values
            indicate imaginary frequencies (transition-state modes).
        ir_intensities: IR intensities in km/mol per mode.  Empty list if
            the IR calculation is not available.
        raman_activities: Static Raman activities in Å⁴/amu per mode.
            Empty list if Raman is disabled or unavailable.
        zpve_hartree: Zero-point vibrational energy in Hartrees, computed as
            ½·Σ(ν_i) for all positive-frequency modes.
    """

    energy_hartree: float
    homo_lumo_gap_ev: Optional[float]
    converged: bool
    n_iterations: int
    method: str
    basis: str
    formula: str
    frequencies_cm1: List[float] = field(default_factory=list)
    ir_intensities: List[float] = field(default_factory=list)
    raman_activities: List[float] = field(default_factory=list)
    zpve_hartree: float = 0.0
    thermo: Optional[ThermoData] = None
    displacements: Optional[List] = None
    """Normalized displacement vectors from PySCF harmonic analysis.

    Shape: ``(n_modes, n_atoms, 3)`` stored as a nested Python list.
    ``None`` if the Hessian calculation failed or PySCF version does not
    provide ``norm_mode``.
    """
    mo_energy_hartree: Optional[Any] = None
    """Orbital energies (Hartree) of the reference SCF; ``(2, n_mo)`` for
    UHF/UKS, as on :class:`~quantui.session_calc.SessionResult` (older
    results kept alpha only)."""
    mo_occ: Optional[Any] = None
    """Occupations matching ``mo_energy_hartree``."""
    mo_coeff: Optional[Any] = None
    """MO coefficients, for the Isosurface panel."""
    pyscf_mol_atom: Optional[List] = None
    pyscf_mol_basis: Optional[str] = None
    # Ground-state populations of the reference SCF, for the Populations
    # panel — same meaning as on SessionResult.
    atom_symbols: Optional[List[str]] = None
    mulliken_charges: Optional[List[float]] = None
    npa_charges: Optional[List[float]] = None
    bond_orders: Optional[List[Dict[str, Any]]] = None
    dipole_moment_debye: Optional[float] = None
    dipole_vector_debye: Optional[List[float]] = None
    spin_square: Optional[float] = None
    density_fit: bool = False
    # The actual PySCF class dispatched for the reference
    # SCF (e.g. "RHF", "UHF", "RKS", "UKS"); "" for an older saved result.
    scf_variant: str = ""
    # PCM solvent the reference SCF, Hessian and IR displacements ran in, or
    # None for gas phase. Raman is not computed for a solvated run.
    solvent: Optional[str] = None
    # Set when this result came from a saddle-point retry: the modes
    # followed, the re-optimization, and what is left. See
    # :func:`run_saddle_retry`.
    imaginary_mode_retry: Optional[dict] = None
    # GPU provenance of the reference SCF + analytical Hessian.
    gpu_used: bool = False
    gpu_name: Optional[str] = None
    # Largest per-atom force (eV/Å) at the geometry the Hessian was computed
    # at, from the reference SCF's analytic gradient; None when the gradient
    # was unavailable. See is_stationary().
    max_force_ev_per_ang: Optional[float] = None
    # Same meaning as SessionResult's fields (audit SCF-7): None = method
    # has no D3 term, False = it needs D3 but no backend was installed (the
    # result has NO dispersion although the label says e.g. "PBE-D3").
    dispersion_applied: Optional[bool] = None
    # quantui.scf_robust.SCF_RESCUE_* stage of the reference SCF.
    scf_rescue_stage: str = "none"

    @property
    def energy_ev(self) -> float:
        """SCF energy in electronvolts."""
        return self.energy_hartree * HARTREE_TO_EV

    def n_real_modes(self) -> int:
        """Number of real (positive-frequency) vibrational modes."""
        return sum(1 for f in self.frequencies_cm1 if f > 0)

    def n_imaginary_modes(self) -> int:
        """Number of imaginary (negative-frequency) modes."""
        return sum(1 for f in self.frequencies_cm1 if f < 0)


# ============================================================================
# Mode-following geometry perturbation (imaginary / TS modes)
# ============================================================================

# Matches the default vibrational animation amplitude in ``app_visualization``.
VIB_MODE_DISPLAY_AMPLITUDE_ANGSTROM: float = 0.4

# Typical scale when following an imaginary mode off a saddle point.
DEFAULT_MODE_PERTURBATION_FRACTION: float = 0.75

# Seed-dropdown prefix for a saved Frequency result (mode chosen separately).
FREQ_SEED_PREFIX: str = "freq:"


def perturb_along_mode(
    molecule: Molecule,
    displacements: List,
    mode_index: int,
    *,
    fraction: float = DEFAULT_MODE_PERTURBATION_FRACTION,
    amplitude: float = VIB_MODE_DISPLAY_AMPLITUDE_ANGSTROM,
    sign: float = 1.0,
) -> Molecule:
    """Return a copy of *molecule* displaced along one normal mode.

    The mode vector is first normalised to unit length over all atoms
    (PySCF's ``norm_mode`` is *not*: its length is 1/sqrt(reduced mass in
    amu), about 0.97 for a water mode and 0.38 for N2), so the whole
    displacement has length ``fraction * amplitude`` Å whatever the mode's
    reduced mass: ``sign * fraction * amplitude * v / |v|``. *amplitude* is
    the Vibrational panel's animation scale; *fraction* is the user-facing
    scale (default 75%, i.e. 0.3 Å).

    Args:
        molecule: Starting geometry (Å).
        displacements: Nested list shaped ``(n_modes, n_atoms, 3)``.
        mode_index: **0-based** index into *displacements* / ``frequencies_cm1``.
        fraction: Scalar multiplier on *amplitude* (0–1 typical).
        amplitude: Base displacement scale in Å (animation default 0.4).
        sign: ``+1`` or ``-1`` to flip mode direction.

    Raises:
        ValueError: On shape mismatch or out-of-range *mode_index*.
    """
    import numpy as np

    if mode_index < 0 or mode_index >= len(displacements):
        raise ValueError(
            f"mode_index {mode_index} out of range for {len(displacements)} modes"
        )

    disp = np.asarray(displacements[mode_index], dtype=float)
    coords = np.asarray(molecule.coordinates, dtype=float)
    if disp.shape != coords.shape:
        raise ValueError(
            f"displacement shape {disp.shape} != coordinates shape {coords.shape}"
        )
    norm = float(np.linalg.norm(disp))
    if not np.isfinite(norm) or norm <= 0.0:
        raise ValueError(f"mode {mode_index} has a zero displacement vector")

    # Normalised so the applied step is the recorded fraction * amplitude
    # (audit SCF-10).
    scale = float(sign) * float(fraction) * float(amplitude) / norm
    new_coords = (coords + scale * disp).tolist()
    return Molecule(
        atoms=list(molecule.atoms),
        coordinates=new_coords,
        charge=int(molecule.charge),
        multiplicity=int(molecule.multiplicity),
        validate_spin=molecule._validate_spin,
    )


def load_frequency_mode_seed_data(
    result_dir: Path,
) -> tuple[Molecule, List, List[float]]:
    """Load geometry and mode data from a saved Frequency ``result.json``."""
    from quantui.results_storage import load_result

    data = load_result(result_dir)
    if data.get("calc_type") != "frequency":
        raise ValueError(f"Not a frequency result: {result_dir}")

    spectra = data.get("spectra") or {}
    ir = spectra.get("ir") or {}
    mol_data = spectra.get("molecule") or {}
    displacements = ir.get("displacements")
    frequencies = ir.get("frequencies_cm1") or []

    if not mol_data.get("atoms"):
        raise ValueError(f"No molecule geometry in frequency result: {result_dir}")
    if not displacements:
        raise ValueError(
            f"No normal-mode displacements in frequency result: {result_dir}"
        )

    molecule = Molecule(
        atoms=list(mol_data["atoms"]),
        coordinates=[list(c) for c in mol_data["coords"]],
        charge=int(mol_data.get("charge", 0)),
        multiplicity=int(mol_data.get("multiplicity", 1)),
    )
    return molecule, displacements, [float(f) for f in frequencies]


def molecule_from_freq_mode_seed(
    result_dir: Path,
    mode_number: int,
    *,
    fraction: float = DEFAULT_MODE_PERTURBATION_FRACTION,
    amplitude: float = VIB_MODE_DISPLAY_AMPLITUDE_ANGSTROM,
    sign: float = 1.0,
) -> tuple[Molecule, dict[str, object]]:
    """Build a perturbed molecule from a saved freq result and 1-based mode index."""
    molecule, displacements, frequencies = load_frequency_mode_seed_data(result_dir)
    if mode_number < 1 or mode_number > len(displacements):
        raise ValueError(
            f"mode_number {mode_number} out of range for {len(displacements)} modes"
        )
    mode_index = mode_number - 1
    perturbed = perturb_along_mode(
        molecule,
        displacements,
        mode_index,
        fraction=fraction,
        amplitude=amplitude,
        sign=sign,
    )
    freq_cm1 = frequencies[mode_index] if mode_index < len(frequencies) else None
    meta = {
        "result_dir": str(result_dir),
        "mode_number": mode_number,
        "frequency_cm1": freq_cm1,
        "fraction": fraction,
        "amplitude_angstrom": amplitude,
        "sign": sign,
    }
    return perturbed, meta


def is_freq_mode_seed(path_str: str) -> bool:
    return bool(path_str) and path_str.startswith(FREQ_SEED_PREFIX)


def freq_mode_seed_result_dir(path_str: str) -> Path:
    if not is_freq_mode_seed(path_str):
        raise ValueError(f"Not a frequency mode seed: {path_str!r}")
    return Path(path_str[len(FREQ_SEED_PREFIX) :])


# ============================================================================
# Main function
# ============================================================================


def run_freq_calc(
    molecule: Molecule,
    method: str = "RHF",
    basis: str = "STO-3G",
    progress_stream: Optional[IO[str]] = None,
    scf_rescue: bool = True,
    checkpoint: Optional[Any] = None,
    resume: bool = False,
    solvent: Optional[str] = None,
) -> FreqResult:
    """Run SCF + analytical Hessian to obtain vibrational frequencies.

    The function first converges the SCF energy, then computes the analytical
    Hessian and performs a normal-mode analysis to extract frequencies and
    (optionally) IR intensities.

    For physically meaningful frequencies, the input geometry should be at
    (or near) a local energy minimum.  Frequencies from an unoptimised
    geometry will be large and potentially imaginary.

    Args:
        molecule: Validated :class:`~quantui.molecule.Molecule`.  Should be
            an optimised geometry for best results.
        method: SCF method — ``'RHF'``, ``'UHF'``, or a DFT functional
            name (e.g. ``'B3LYP'``).  Default: ``'RHF'``.
        basis: Basis set name.  Default: ``'STO-3G'``.
        progress_stream: Optional writable text stream for live PySCF output.
        scf_rescue: Whether every SCF here (the reference geometry, plus
            each finite-difference displacement for numerical IR
            intensities) automatically retries through the shared rescue
            helper on non-convergence (see
            :mod:`quantui.scf_robust`). Default ``True``.
        checkpoint: Optional :class:`~quantui.checkpoint.Checkpoint`.
            When given, each completed
            finite-difference displacement SCF (the ``6N``-solve numerical
            IR-intensity step) is durably recorded — see
            :mod:`quantui.freq_displacement_ids` — so a resumed run can skip
            displacements already banked from an earlier attempt, whether
            the calc ran serially or through
            :mod:`quantui.freq_ir_workers`'s parallel worker pool.
        resume: Skip displacements already completed in *checkpoint* rather
            than recomputing every one from scratch. Has no effect if
            *checkpoint* is ``None`` or has no banked displacements — the
            calc still runs, it just starts from nothing, same as if resume
            were never requested.
        solvent: PCM solvent name (``config.SOLVENT_OPTIONS``) or ``None``.
            The reference SCF, the analytical (PCM) Hessian and every IR
            finite-difference displacement SCF run in the same solvent, so
            frequencies, IR intensities and thermochemistry are all
            solvated. The geometry should be optimized in the same solvent.
            Raman activities are skipped for a solvated run.

    Returns:
        :class:`FreqResult` with frequencies, ZPVE, and SCF properties.

    Raises:
        ImportError: If PySCF is not installed.
        RuntimeError: If the SCF calculation fails.  If the Hessian
            computation fails, frequencies are omitted and a warning is
            written to progress_stream — no exception is raised.
    """
    # Post-HF methods (MP2/CCSD/CCSD(T)) have no special-casing below —
    # without this guard, method='CCSD' silently falls into the DFT
    # branch (sets mf.xc = "CCSD") and fails deep inside PySCF with a
    # cryptic "LibXCFunctional: name 'CCSD' not found" instead of a clear
    # message. No post-HF Hessian is wired up here, so these methods are
    # single-point only (see session_calc.py).
    from . import config as _config

    if method.strip().upper() in _config.POST_HF_METHODS:
        raise ValueError(
            f"'{method}' is a post-HF method and cannot be used for "
            "frequency analysis — QuantUI only has an analytical Hessian "
            "wired up for HF/DFT methods here. Use RHF, UHF, or a DFT "
            "functional instead."
        )

    try:
        from pyscf import dft, gto, scf
        from pyscf.hessian import thermo as pyscf_thermo
    except ImportError as exc:
        raise ImportError(
            "PySCF is not installed — cannot run frequency analysis.\n"
            "PySCF requires Linux, macOS, or WSL."
        ) from exc

    stream: IO[str] = progress_stream if progress_stream is not None else sys.stdout

    # See quantui/c_stderr.py — captures fd-2 stderr
    # from libcint / BLAS / LAPACK / Hessian C code and relays to ``stream``
    # on exit. POSIX-only; no-op on Windows.
    from quantui.c_stderr import capture_c_stderr

    with capture_c_stderr(stream):
        return _run_freq_calc_body(
            molecule=molecule,
            method=method,
            basis=basis,
            progress_stream=progress_stream,
            scf_rescue=scf_rescue,
            checkpoint=checkpoint,
            resume=resume,
            solvent=solvent,
            _dft=dft,
            _gto=gto,
            _scf=scf,
            _pyscf_thermo=pyscf_thermo,
            stream=stream,
        )


def _run_freq_calc_body(
    *,
    molecule: Molecule,
    method: str,
    basis: str,
    progress_stream: Optional[IO[str]],
    scf_rescue: bool = True,
    checkpoint: Optional[Any] = None,
    resume: bool = False,
    solvent: Optional[str] = None,
    _dft: Any,
    _gto: Any,
    _scf: Any,
    _pyscf_thermo: Any,
    stream: IO[str],
) -> FreqResult:
    """Inner body of :func:`run_freq_calc` (split out for stderr-capture wrap)."""
    dft, gto, scf, pyscf_thermo = _dft, _gto, _scf, _pyscf_thermo

    def _status(msg: str) -> None:
        """Emit a status marker line consumable by QuantUI's log capture."""
        try:
            stream.write(f"\n[QuantUI_STATUS] {msg}\n")
        except Exception:  # noqa: BLE001 — cleanup (stream may be closed)
            pass

    # ── Build Mole object ────────────────────────────────────────────────────
    from .inorganic_guards import ecp_for_basis

    mol = gto.Mole()
    mol.atom = molecule.to_pyscf_format()
    mol.basis = basis
    # Heavy-element ECP (LANL2DZ / def2); empty dict for all-electron bases.
    mol.ecp = ecp_for_basis(basis, molecule.atoms)
    mol.charge = molecule.charge
    mol.spin = molecule.multiplicity - 1
    mol.verbose = 4
    mol.stdout = stream
    from .session_calc import build_mole

    build_mole(mol)

    # ── SCF ──────────────────────────────────────────────────────────────────
    method_upper = method.upper()
    dispersion_applied: Optional[bool] = None
    if method_upper == "RHF":
        mf = scf.RHF(mol)
        scf_variant = type(mf).__name__
    elif method_upper == "UHF":
        mf = scf.UHF(mol)
        scf_variant = type(mf).__name__
    else:
        # Route through resolve_xc + maybe_apply_d3: display names map to
        # LibXC, and PBE-D3 / wB97X-D3(BJ) get their D3 term in the Hessian.
        from .session_calc import maybe_apply_d3, resolve_xc

        mf = dft.RKS(mol) if mol.spin == 0 else dft.UKS(mol)
        # Capture before maybe_apply_d3 can wrap/rename it.
        scf_variant = type(mf).__name__
        mf.xc = resolve_xc(method)
        mf, dispersion_applied = maybe_apply_d3(mf, method, progress_stream=stream)

    # Density fitting (RI), opt-in. Off by default. Applied to the main
    # SCF; the per-displacement inner SCFs below get the same treatment so the
    # numerical IR-intensity step stays consistent with the reference.
    from .density_fitting import try_density_fit as _try_density_fit

    mf, _density_fit_used = _try_density_fit(mf)

    # Implicit solvent (PCM). mf.Hessian() on a PCM-wrapped mf is PySCF's
    # PCM Hessian, and the IR displacement SCFs below get the same solvent.
    from .session_calc import apply_pcm as _apply_pcm

    mf, _pcm_solvent = _apply_pcm(mf, solvent, progress_stream=stream)
    _pcm_applied = _pcm_solvent is not None
    if _pcm_applied:
        _status(f"Implicit solvent (PCM, {_pcm_solvent}) applied to SCF and Hessian.")

    # GPU offload: the reference SCF and the analytical
    # Hessian, usually the most expensive part of a frequency job, ran on CPU
    # even on the GPU image. Same rule as the single point and the optimizer
    # (PR #125): after density fitting and PCM, before the kernel; any
    # failure leaves the CPU object.
    from .gpu_offload import try_to_gpu as _try_to_gpu

    mf, gpu_used, gpu_name = _try_to_gpu(mf, method_upper)
    if gpu_used:
        try:
            stream.write(f"\nGPU offload active — running on {gpu_name}\n")
        except Exception:  # noqa: BLE001 — cleanup (stream may be closed)
            pass

    # Cooperative cancel between SCF cycles (the Hessian block that
    # follows is a single long native call the callback can't interrupt).
    from .cancellation import attach_scf_cancel_callback, cancel_check_from_stream

    attach_scf_cancel_callback(mf, cancel_check_from_stream(stream))

    _status("Running SCF…")
    from .scf_robust import run_scf_with_rescue

    try:
        energy_hartree = float(
            run_scf_with_rescue(mf, rescue=scf_rescue, stream=stream)
        )
    except Exception as exc:
        raise RuntimeError(
            f"SCF failed for {molecule.get_formula()} ({method}/{basis}): {exc}"
        ) from exc

    converged = bool(getattr(mf, "converged", False))
    _status(
        "SCF converged. Computing analytical Hessian..."
        if converged
        else "SCF did not converge. Computing analytical Hessian anyway..."
    )
    scf_rescue_stage = str(getattr(mf, "scf_rescue_stage", "none") or "none")
    n_iterations = int(getattr(mf, "cycles", -1))

    # ── HOMO-LUMO gap (non-fatal) ────────────────────────────────────────────
    homo_lumo_gap_ev: Optional[float] = None
    try:
        import numpy as _np

        from .session_calc import _host_array, homo_lumo_gap_hartree

        # UHF/UKS: the gap spans both spin channels (audit VIZ-4).
        _gap_ha = homo_lumo_gap_hartree(
            _np.asarray(_host_array(mf.mo_energy), dtype=float),
            _np.asarray(_host_array(mf.mo_occ), dtype=float),
        )
        if _gap_ha is not None:
            homo_lumo_gap_ev = float(_gap_ha * HARTREE_TO_EV)
    except Exception as exc:
        logger.debug("HOMO-LUMO gap extraction failed in freq calc: %s", exc)

    # ── Ground-state analysis: populations, dipole, MO arrays ────────────────
    # Same helper as Single Point, so Frequency results fill the Energies,
    # Isosurface and Populations panels.
    from .session_calc import ground_state_analysis

    _gs = ground_state_analysis(
        mf, molecule, basis, label=f"{method}/{basis} freq", gpu_used=gpu_used
    )

    # ── Residual forces at the input geometry ────────────────────────────────
    max_force_ev_per_ang = _max_residual_force(mf, stream, _status)

    # ── Hessian + frequency analysis ─────────────────────────────────────────
    frequencies_cm1: List[float] = []
    ir_intensities: List[float] = []
    raman_activities: List[float] = []
    zpve_hartree: float = 0.0
    displacements: Optional[List] = None
    thermo_data: Optional[ThermoData] = None
    # SCF convergence and Hessian/harmonic-analysis completion
    # are separate facts; a caught exception in the try block below (e.g.
    # ROHF's Hessian being unavailable on this path) must not leave the
    # overall FreqResult reading "converged" with an empty
    # frequencies_cm1.
    _hessian_completed = False

    try:
        h = _analytical_hessian(mf, gpu_used, stream, _status)
        if gpu_used:
            # Everything below (IR/Raman displacement SCFs and their dm0,
            # thermochemistry) works on the CPU object, as before the GPU
            # Hessian; the displaced SCFs offload themselves.
            mf = mf.to_cpu()

        _status("Analytical Hessian complete. Running harmonic analysis...")

        freq_info = pyscf_thermo.harmonic_analysis(mol, h)

        # freq_wavenumber entries may be complex numbers when PySCF uses a
        # complex square-root convention for imaginary modes.  Map them to
        # signed real values: negative = imaginary frequency.
        raw_freqs = freq_info["freq_wavenumber"]
        frequencies_cm1 = []
        for f in raw_freqs:
            if hasattr(f, "imag") and abs(f.imag) > abs(f.real):
                frequencies_cm1.append(float(-abs(f.imag)))
            else:
                frequencies_cm1.append(float(f.real if hasattr(f, "real") else f))

        # The Hessian was built and harmonic_analysis() ran; a
        # real frequency result exists regardless of whether the optional
        # IR/Raman/thermo enrichment below succeeds.
        _hessian_completed = True

        # ZPVE = ½ · Σ ν_i (positive modes only), converted cm⁻¹ → Hartree
        zpve_hartree = sum(0.5 * f * _CM1_TO_HARTREE for f in frequencies_cm1 if f > 0)

        # Normalized displacement vectors: shape (n_modes, n_atoms, 3).
        # Stored as a nested Python list for JSON-friendliness and to avoid
        # a hard numpy dependency in the dataclass.
        try:
            import numpy as _np

            norm_mode = freq_info.get("norm_mode")
            if norm_mode is not None:
                # norm_mode has shape (n_modes, n_atoms*3) or (n_modes, n_atoms, 3);
                # reshape to (n_modes, n_atoms, 3) if needed.
                nm = _np.array(norm_mode, dtype=float)
                n_modes_out = nm.shape[0]
                n_atoms = len(molecule.atoms)
                if nm.ndim == 2:
                    nm = nm.reshape(n_modes_out, n_atoms, 3)
                displacements = nm.tolist()
        except Exception as exc:
            logger.debug("Normal-mode displacement extraction failed: %s", exc)
            displacements = None

        # Numerical IR intensities via finite-difference dipole derivatives.
        # pyscf.prop.infrared is absent from released pyscf/pyscf-properties;
        # we compute ∂μ/∂R by displacing each atom ±DELTA, then project onto
        # the harmonic normal modes.
        # Reference: Porezag & Pederson, Phys. Rev. B 54, 7830 (1996).
        if displacements is not None and frequencies_cm1:
            import numpy as _np_ir

            _dm0 = mf.make_rdm1()
            _dm0_is_unrestricted = _np_ir.asarray(_dm0).ndim == 3

            try:
                from .config import BOHR_TO_ANGSTROM as _BOHR_TO_ANG
                from .freq_displacement_ids import (
                    displacement_id,
                    displacement_set_name,
                    parse_displacement_id,
                )

                _DELTA = 0.01  # Bohr
                _KM_MOL_FAC = 42.255  # (D/Å)²/amu → km/mol

                _n_ir = mol.natm
                _ir_total_solves = _n_ir * 3 * 2
                _coords0 = mol.atom_coords().copy()
                _dpdx = _np_ir.zeros((_n_ir * 3, 3))
                _xc = getattr(mf, "xc", None)
                # Fix (2026-07-14): whether the inner displaced-SCF
                # loop needs an unrestricted (UHF/UKS) object is determined
                # by _dm0's actual shape — (2, nao, nao) for UHF/UKS/ROHF,
                # (nao, nao) for RHF/RKS — NOT by mol.spin == 0. Those two
                # signals only agree when the user's method choice matches
                # the molecule's natural spin state. They diverge when a
                # user explicitly selects UHF for a closed-shell molecule
                # (mol.spin == 0 but the parent mf, and therefore _dm0, is
                # still UHF-shaped): the inner loop used to build RHF from
                # mol.spin == 0, then feed it the UHF-shaped _dm0, which
                # raised a shape-mismatch ValueError inside PySCF and
                # silently dropped IR intensities for the whole calc (caught
                # by the broad except below).

                # --- Resume already-banked displacements ---
                # ``_dipoles`` is the single source of truth for every
                # displacement's result, whichever path produced it (resumed
                # from an earlier attempt, computed in this run's parallel
                # pool, or computed in this run's serial fallback) — the
                # final dpdx assembly below reads only from this dict, never
                # from a path-specific variable, which is what makes the
                # assembly step itself a proper gate: it only runs
                # once every required id is present here, regardless of how
                # it got there.
                # Named for this reference geometry and SCF setup, so a
                # resume never reuses dipoles displaced from anything else.
                _ITEM_SET_NAME = displacement_set_name(
                    "freq_displacements",
                    mol,
                    xc=_xc,
                    density_fit=_density_fit_used,
                    solvent=_pcm_solvent,
                    delta_bohr=_DELTA,
                    unrestricted=_dm0_is_unrestricted,
                )
                _dipoles: dict = {}
                if checkpoint is not None and resume:
                    for _item_id, _payload in checkpoint.completed_items(
                        _ITEM_SET_NAME
                    ).items():
                        try:
                            _key = parse_displacement_id(_item_id)
                            _dipoles[_key] = _np_ir.asarray(
                                _payload["dipole"], dtype=float
                            )
                        except (ValueError, KeyError, TypeError):
                            # Malformed/foreign record — never trust it, just
                            # recompute this one displacement (checkpoint.py's
                            # "never break a calculation" rule applies here
                            # too: a bad record costs one displacement, not
                            # the whole resume).
                            continue
                _ir_done_solves = len(_dipoles)
                if _ir_done_solves and checkpoint is not None:
                    try:
                        checkpoint.log_resumed(
                            f"{_ir_done_solves}/{_ir_total_solves} finite-difference "
                            "displacement SCFs already banked from an earlier attempt"
                        )
                    except (
                        Exception
                    ):  # noqa: BLE001 — provenance is never worth a crash
                        pass
                _status(
                    "Numerical IR intensities: "
                    f"{_ir_done_solves}/{_ir_total_solves} finite-difference displacement SCFs done (6 per atom) "
                    f"({_ir_total_solves - _ir_done_solves} remaining)"
                )

                # Inner-SCF helper: builds the right RHF/UHF/RKS/UKS object
                # for the current ``mol`` geometry, attempts gpu4pyscf
                # offload (GPU extension to the IR-intensity loop —
                # without this wrap, the per-displacement SCFs run on CPU
                # even when the outer SCF was GPU-offloaded), and returns
                # the dipole moment as a numpy array. Used for both +Δ and
                # -Δ steps so the +/-/half-loop logic stays compact.
                from quantui.gpu_offload import try_to_gpu as _try_to_gpu_inner

                from .scf_robust import DisplacedSCFNotConverged, converge_displaced

                def _displaced_scf_dipole(label: str = "") -> _np_ir.ndarray:
                    if _xc is not None:
                        _mf_d = dft.UKS(mol) if _dm0_is_unrestricted else dft.RKS(mol)
                        _mf_d.xc = _xc
                    else:
                        _mf_d = scf.UHF(mol) if _dm0_is_unrestricted else scf.RHF(mol)
                    _mf_d.verbose = 0
                    _mf_d.stdout = stream
                    # Match the main SCF's density-fitting choice before
                    # any GPU offload, so displaced dipoles stay consistent with
                    # the reference energy.
                    _mf_d, _ = _try_density_fit(_mf_d, enabled=_density_fit_used)
                    # Same PCM solvent as the reference, so the dipole
                    # derivatives (IR intensities) are solvated too.
                    _mf_d, _ = _apply_pcm(_mf_d, _pcm_solvent)
                    # ``method_upper="RHF"`` is a label — try_to_gpu only
                    # uses it to skip CCSD(T). For RHF/UHF/DFT the wrapper
                    # attempts ``mf.to_gpu()`` and falls back to CPU on any
                    # failure, so this is safe to call unconditionally.
                    _mf_d, _used_gpu, _gpu_name = _try_to_gpu_inner(_mf_d, "RHF")
                    run_scf_with_rescue(_mf_d, dm0=_dm0, rescue=scf_rescue)
                    # An unconverged displaced SCF must never feed (or be
                    # banked for) the dipole derivative (audit SCF-8); it gets
                    # one stronger retry first (DEC-038).
                    converge_displaced(_mf_d, label, dm0=_dm0, stream=stream)
                    # pyscf has no type stubs (ignore_missing_imports), so
                    # dip_moment()'s Any return defeats asarray's overload
                    # resolution too; dip_moment() genuinely returns an
                    # array-like of floats.
                    return cast(
                        _np_ir.ndarray,
                        _np_ir.asarray(_mf_d.dip_moment(verbose=0), dtype=float),
                    )

                # Opt-in parallel path (Pass B). When (a) the user has
                # set ``QUANTUI_FREQ_PARALLEL=1``, (b) the host has >= 4
                # cores, and (c) the molecule has >= 2 atoms, we fan the
                # per-displacement SCFs out across a ProcessPoolExecutor
                # (CPU workers — see freq_ir_workers). Without the env var,
                # displaced SCFs stay serial and may use gpu4pyscf when
                # available. The decision is centralised in
                # ``freq_ir_workers.parallel_enabled_for_run`` so tests
                # can pin the contract.
                from quantui import freq_ir_workers as _ir_par

                # available_cpu_count() honors
                # SLURM_CPUS_PER_TASK / cgroup affinity instead of the raw
                # os.cpu_count() (whole-machine core count), so this run
                # doesn't oversubscribe a SLURM allocation smaller than the
                # host it landed on.
                _cpu_count = _ir_par.available_cpu_count()
                _use_parallel = _ir_par.parallel_enabled_for_run(
                    cpu_count=_cpu_count,
                    displacement_count=_ir_total_solves,
                )

                # Checkpoint items directory as a plain string, for workers:
                # a ``Checkpoint`` with a live log stream attached
                # is not something safe to pickle across the
                # ``ProcessPoolExecutor`` process boundary, so workers get
                # only the directory path and write via
                # ``checkpoint.mark_item_done_at`` (see freq_ir_workers.py).
                _ckpt_items_dir = (
                    str(checkpoint.items_dir(_ITEM_SET_NAME))
                    if checkpoint is not None
                    else None
                )

                _mol_v = mol.verbose
                mol.verbose = 0
                _parallel_failed = False
                try:
                    # Build the task list once, up front, skipping anything
                    # already in ``_dipoles`` (resumed from an earlier
                    # attempt) — shared between the parallel and (if it
                    # falls back) serial paths below, so neither ever
                    # recomputes a displacement the other already has.
                    _remaining: list[tuple[int, int, int]] = [
                        (_I, _ax, _sign)
                        for _I in range(_n_ir)
                        for _ax in range(3)
                        for _sign in (1, -1)
                        if (_I, _ax, _sign) not in _dipoles
                    ]
                    if _use_parallel and _remaining:
                        try:
                            # Stash dm0 once on disk so workers can map-load it
                            # via initargs (avoids per-task pickling).
                            import concurrent.futures as _cf
                            import multiprocessing as _mp
                            import pickle as _pickle
                            import tempfile as _tempfile

                            _n_workers = _ir_par.pick_worker_count(
                                _cpu_count, len(_remaining)
                            )
                            _threads_each = _ir_par.threads_per_worker(
                                _cpu_count, _n_workers
                            )

                            # Pickling-safe flat lists per-displacement, one
                            # task per still-required id.
                            _tasks: list[tuple[int, int, int, list[float]]] = []
                            for _I, _ax, _sign in _remaining:
                                _c = _coords0.copy()
                                _c[_I, _ax] += _DELTA * _sign
                                _tasks.append((_I, _ax, _sign, _c.flatten().tolist()))

                            _dm0_handle = _tempfile.NamedTemporaryFile(
                                delete=False, suffix=".dm0.pkl"
                            )
                            try:
                                _pickle.dump(_dm0, _dm0_handle)
                                _dm0_handle.close()

                                # Pyscf-format atom string for worker rebuild.
                                _atom_str = molecule.to_pyscf_format()
                                _spin = molecule.multiplicity - 1
                                _charge = molecule.charge
                                _ctx = _mp.get_context("spawn")
                                with _cf.ProcessPoolExecutor(
                                    max_workers=_n_workers,
                                    mp_context=_ctx,
                                    initializer=_ir_par.init_worker,
                                    initargs=(
                                        _atom_str,
                                        basis,
                                        _charge,
                                        _spin,
                                        _xc,
                                        _dm0_handle.name,
                                        _threads_each,
                                        _ckpt_items_dir,
                                        mol.ecp,
                                        _density_fit_used,
                                        scf_rescue,
                                        _pcm_solvent,
                                    ),
                                ) as _pool:
                                    # Submit all and store futures keyed by task
                                    # index so we can assemble +/- per (I, ax).
                                    # Each task also carries its own
                                    # displacement id so the worker
                                    # can durably record it the
                                    # moment it finishes — before this parent
                                    # process ever calls ``.result()``, so a
                                    # parent crash mid-wave never loses a
                                    # sibling that already completed.
                                    _futs = {
                                        _pool.submit(
                                            _ir_par.run_displaced_scf,
                                            displacement_id(
                                                _task[0], _task[1], _task[2]
                                            ),
                                            _task[3],
                                        ): _task
                                        for _task in _tasks
                                    }
                                    for _fut in _cf.as_completed(_futs):
                                        _I, _ax, _sign, _coords_done = _futs[_fut]
                                        _dipoles[(_I, _ax, _sign)] = _fut.result()
                                        _ir_done_solves += 1
                                        _status(
                                            "Numerical IR intensities (parallel ×"
                                            f"{_n_workers}): "
                                            f"{_ir_done_solves}/{_ir_total_solves} "
                                            "finite-difference displacement SCFs done (6 per atom) "
                                            f"({_ir_total_solves - _ir_done_solves} "
                                            "remaining)"
                                        )
                            finally:
                                try:
                                    os.unlink(_dm0_handle.name)
                                except OSError:
                                    pass
                        except DisplacedSCFNotConverged:
                            # Not a pool failure: serially it would not
                            # converge either.
                            raise
                        except Exception as _par_exc:
                            logger.warning(
                                "Parallel IR-intensity computation failed (%s); falling back to serial.",
                                _par_exc,
                            )
                            _status(
                                "Parallel IR intensities failed; falling back to serial computation."
                            )
                            _parallel_failed = True
                            # Reflect whatever is actually in ``_dipoles`` —
                            # resumed items, plus anything the parallel pool
                            # completed (and durably banked, worker-side)
                            # before it hit the exception — rather than
                            # discarding that progress. The serial fallback
                            # below skips anything already in ``_dipoles``,
                            # so this is never recomputed.
                            _ir_done_solves = len(_dipoles)
                    if not _use_parallel or _parallel_failed:
                        for _I, _ax, _sign in _remaining:
                            _key = (_I, _ax, _sign)
                            if _key in _dipoles:
                                # Already resumed, or already completed by a
                                # parallel pool that failed only partway
                                # through — never recompute either.
                                continue
                            _c = _coords0.copy()
                            _c[_I, _ax] += _DELTA * _sign
                            mol.set_geom_(_c, unit="Bohr")
                            _mu = _displaced_scf_dipole(displacement_id(_I, _ax, _sign))
                            _dipoles[_key] = _mu
                            if checkpoint is not None:
                                checkpoint.mark_item_done(
                                    _ITEM_SET_NAME,
                                    displacement_id(_I, _ax, _sign),
                                    {"dipole": _mu.tolist()},
                                )
                            _ir_done_solves += 1
                            _status(
                                "Numerical IR intensities: "
                                f"{_ir_done_solves}/{_ir_total_solves} "
                                "finite-difference displacement SCFs done (6 per atom) "
                                f"({_ir_total_solves - _ir_done_solves} "
                                "remaining)"
                            )

                    # --- Assembly gate ---
                    # Runs once, here, only after every required id is in
                    # ``_dipoles`` — whichever path (resume, parallel,
                    # serial fallback) put it there. Reading from one shared
                    # dict rather than a path-specific variable is what
                    # makes this a proper gate rather than three separate,
                    # possibly-inconsistent assembly steps.
                    for _I in range(_n_ir):
                        for _ax in range(3):
                            _mu_p = _dipoles[(_I, _ax, 1)]
                            _mu_m = _dipoles[(_I, _ax, -1)]
                            _dpdx[3 * _I + _ax] = (_mu_p - _mu_m) / (2 * _DELTA)
                finally:
                    mol.set_geom_(_coords0, unit="Bohr")
                    mol.verbose = _mol_v

                _dpdx_AA = _dpdx / _BOHR_TO_ANG
                _nm_flat = _np_ir.array(displacements).reshape(len(frequencies_cm1), -1)
                _dpdQ = _nm_flat @ _dpdx_AA
                _ir = (_KM_MOL_FAC * (_dpdQ**2).sum(axis=1)).tolist()
                if len(_ir) == len(frequencies_cm1):
                    ir_intensities = _ir
                _status(
                    "Numerical IR intensities complete. Computing thermochemistry..."
                )
            except DisplacedSCFNotConverged as _nc_exc:
                logger.warning("Numerical IR intensities abandoned: %s", _nc_exc)
                _status(
                    f"IR intensities unavailable: {_nc_exc}, so the "
                    "finite-difference dipole derivative would be unreliable; "
                    "continuing without IR intensities."
                )
            except Exception as _ir_exc:
                logger.warning("Numerical IR intensities failed: %s", _ir_exc)
                _status(
                    "Numerical IR intensities failed; continuing without IR intensities."
                )

            # Static Raman activities: analytical polarizability (pyscf-properties)
            # + the same ±Δ geometry FD loop as IR (see quantui.raman_calc).
            # Not for a solvated run: the polarizability path is gas-phase
            # only, and mixing a gas-phase Raman with PCM frequencies would
            # be wrong without saying so.
            if _pcm_applied and displacements is not None and frequencies_cm1:
                _status(
                    "Raman activities are not computed with implicit solvent "
                    "(gas-phase only); skipping Raman."
                )
            elif displacements is not None and frequencies_cm1:
                try:
                    from quantui.raman_calc import compute_raman_activities

                    _raman = compute_raman_activities(
                        mf=mf,
                        mol=mol,
                        scf=scf,
                        dft=dft,
                        displacements=displacements,
                        frequencies_cm1=frequencies_cm1,
                        dm0=_dm0,
                        dm0_is_unrestricted=_dm0_is_unrestricted,
                        density_fit_used=_density_fit_used,
                        stream=stream,
                        status=_status,
                        hessian=h,
                        atom_str=molecule.to_pyscf_format(),
                        scf_rescue=scf_rescue,
                        checkpoint=checkpoint,
                        resume=resume,
                    )
                    if len(_raman) == len(frequencies_cm1):
                        raman_activities = _raman
                except Exception as _ram_exc:
                    logger.warning("Numerical Raman activities failed: %s", _ram_exc)
                    _status(
                        "Numerical Raman activities failed; continuing without Raman."
                    )

        # Thermochemistry at 298.15 K / 1 atm — best-effort
        try:
            import numpy as _np

            _status("Computing thermochemistry...")

            _freq_au = freq_info.get("freq_au")
            if _freq_au is None:
                _freq_au = _cm1_to_thermo_au(frequencies_cm1)
            else:
                # PySCF may return complex freq_au for imaginary modes; take real parts.
                _freq_au = _np.array(
                    [f.real if hasattr(f, "real") else f for f in _freq_au],
                    dtype=float,
                )

            thermo_data = _run_thermo(
                pyscf_thermo, mf, _freq_au, 298.15, 1.0, fallback_zpve=zpve_hartree
            )
            _status("Frequency backend complete.")
        except Exception as _exc:
            logger.warning("Thermochemistry failed: %s", _exc)
            _status("Thermochemistry failed; frequency backend complete.")

        # The Hessian/frequency step (this whole outer
        # try) succeeded, so nothing here is worth resuming from anymore.
        # A thermochemistry failure just above does not change that: thermo
        # is best-effort enrichment, not the core deliverable this
        # checkpoint tracks. Left uncalled on the outer except below —
        # a genuinely failed Hessian keeps the checkpoint resumable.
        if checkpoint is not None:
            try:
                checkpoint.mark_complete()
            except Exception:  # noqa: BLE001 — provenance is never worth a crash
                pass

    except Exception as exc:
        logger.warning("Hessian/frequency computation failed: %s", exc)
        _status("Hessian/frequency step failed.")
        if progress_stream is not None:
            try:
                progress_stream.write(f"\n⚠ Hessian failed: {exc}\n")
            except Exception:  # noqa: BLE001 — cleanup (stream may be closed)
                pass

    return FreqResult(
        energy_hartree=energy_hartree,
        homo_lumo_gap_ev=homo_lumo_gap_ev,
        # Overall success requires the Hessian/harmonic-analysis
        # step to have actually completed, not just the reference SCF.
        converged=converged and _hessian_completed,
        n_iterations=n_iterations,
        method=method,
        basis=basis,
        formula=molecule.get_formula(),
        frequencies_cm1=frequencies_cm1,
        ir_intensities=ir_intensities,
        raman_activities=raman_activities,
        zpve_hartree=zpve_hartree,
        thermo=thermo_data,
        displacements=displacements,
        mo_energy_hartree=_gs["mo_energy_hartree"],
        mo_occ=_gs["mo_occ"],
        mo_coeff=_gs["mo_coeff"],
        pyscf_mol_atom=_gs["pyscf_mol_atom"],
        pyscf_mol_basis=basis,
        atom_symbols=_gs["atom_symbols"],
        mulliken_charges=_gs["mulliken_charges"],
        npa_charges=_gs["npa_charges"],
        bond_orders=_gs["bond_orders"],
        dipole_moment_debye=_gs["dipole_moment_debye"],
        dipole_vector_debye=_gs["dipole_vector_debye"],
        spin_square=_gs["spin_square"],
        density_fit=_density_fit_used,
        scf_variant=scf_variant,
        solvent=_pcm_solvent,
        gpu_used=gpu_used,
        gpu_name=gpu_name,
        max_force_ev_per_ang=max_force_ev_per_ang,
        dispersion_applied=dispersion_applied,
        scf_rescue_stage=scf_rescue_stage,
    )


def _max_residual_force(mf: Any, stream: IO[str], status: Any) -> Optional[float]:
    """Largest per-atom force (eV/Å) at the SCF geometry, or ``None``.

    One analytic gradient on the converged reference SCF, cheap next to the
    Hessian that follows. Non-fatal: a method/solvent combination without
    gradients just skips the check.
    """
    try:
        import numpy as _np

        from .config import BOHR_TO_ANGSTROM
        from .session_calc import _host_array

        status("Checking forces at the input geometry…")
        driver = mf.nuc_grad_method()
        driver.verbose = 0
        g = _np.asarray(_host_array(driver.kernel()), dtype=float).reshape(-1, 3)
        fmax = float(_np.linalg.norm(g, axis=1).max()) * HARTREE_TO_EV
        fmax /= BOHR_TO_ANGSTROM
    except Exception as exc:  # noqa: BLE001 — the check must never sink the run
        logger.debug("residual-force check failed: %s", exc)
        try:
            stream.write(f"\nForce check skipped (gradient unavailable: {exc}).\n")
        except Exception:  # noqa: BLE001 — cleanup (stream may be closed)
            pass
        return None
    try:
        verdict = (
            "stationary point"
            if is_stationary(fmax)
            else (
                f"NOT a stationary point (threshold "
                f"{STATIONARY_FMAX_EV_PER_ANG} eV/Å) — frequencies and "
                "thermochemistry are not meaningful at this geometry"
            )
        )
        stream.write(f"\nMax force at input geometry: {fmax:.4f} eV/Å — {verdict}.\n")
    except Exception:  # noqa: BLE001 — cleanup (stream may be closed)
        pass
    return fmax


def _analytical_hessian(mf: Any, gpu_used: bool, stream: IO[str], status: Any) -> Any:
    """The analytical Hessian of converged *mf* as a NumPy array.

    On a GPU (gpu4pyscf) object the Hessian runs on the GPU. If that raises
    (an ECP, dispersion or solvent term gpu4pyscf's Hessian does not cover,
    GPU memory), it is recomputed on CPU from ``mf.to_cpu()``, so the job
    still finishes. ``verbose=6`` surfaces the per-atom contraction lines,
    the only in-kernel progress signal (``_LogCapture.write`` greps them).
    """
    from .session_calc import _host_array

    def _kernel(obj: Any) -> Any:
        hess_obj = obj.Hessian()
        hess_obj.verbose = 6
        hess_obj.stdout = stream
        return hess_obj.kernel()

    if not gpu_used:
        return _host_array(_kernel(mf))
    status("Computing the analytical Hessian on the GPU...")
    try:
        return _host_array(_kernel(mf))
    except Exception as exc:  # noqa: BLE001 — the CPU Hessian is the fallback
        logger.warning("GPU Hessian failed, recomputing on CPU: %s", exc)
        try:
            stream.write(
                f"\n⚠ GPU Hessian failed ({exc}); recomputing the Hessian on CPU.\n"
            )
        except Exception:  # noqa: BLE001 — cleanup (stream may be closed)
            pass
        return _host_array(_kernel(mf.to_cpu()))


# ============================================================================
# One retry off a saddle point
# ============================================================================

# Imaginary modes below this (negative = imaginary, cm-1) trigger the retry.
# Smaller ones are usually numerical noise (DFT grid, finite convergence).
IMAGINARY_RETRY_THRESHOLD_CM1: float = -20.0


def imaginary_modes_to_follow(result: Any) -> List[int]:
    """0-based indices of the modes a saddle-point retry follows."""
    freqs = list(getattr(result, "frequencies_cm1", None) or [])
    disps = getattr(result, "displacements", None)
    if not freqs or disps is None or len(disps) != len(freqs):
        return []
    return [i for i, f in enumerate(freqs) if f < IMAGINARY_RETRY_THRESHOLD_CM1]


def displace_off_saddle(
    molecule: Molecule, result: Any
) -> Optional[tuple[Molecule, List[float]]]:
    """``(displaced molecule, followed frequencies)``, or None if nothing to follow.

    Displaces along every imaginary mode below
    :data:`IMAGINARY_RETRY_THRESHOLD_CM1` (:func:`perturb_along_mode`,
    a 0.3 Å step per mode). At a saddle both directions lead downhill.
    """
    modes = imaginary_modes_to_follow(result)
    if not modes:
        return None
    displaced = molecule
    for i in modes:
        displaced = perturb_along_mode(displaced, result.displacements, i)
    return displaced, [float(result.frequencies_cm1[i]) for i in modes]


def saddle_retry_usable(result: Any) -> bool:
    """A retried result worth keeping over the first one: it has frequencies."""
    return bool(getattr(result, "converged", False)) and bool(
        getattr(result, "frequencies_cm1", None)
    )


def run_saddle_retry(
    displaced: Molecule,
    followed_cm1: List[float],
    *,
    method: str,
    basis: str,
    first_energy_hartree: Optional[float] = None,
    solvent: Optional[str] = None,
    scf_rescue: bool = True,
    progress_stream: Optional[IO[str]] = None,
    opt_checkpoint: Optional[Any] = None,
    opt_resume: bool = False,
    optimized: Optional[Any] = None,
    on_optimized: Optional[Any] = None,
    freq_checkpoint_factory: Optional[Any] = None,
) -> tuple[Any, FreqResult]:
    """Re-optimize from *displaced* and redo the frequencies; return ``(opt, freq)``.

    Raises whatever the optimizer or frequency run raises. The batch worker
    uses the hooks to resume a retry that was killed: *opt_checkpoint*
    resumes the optimization, *optimized* (anything with ``molecule``,
    ``n_steps``, ``converged``) skips it when an earlier attempt finished
    it, *on_optimized(opt)* records it, and *freq_checkpoint_factory*
    (``molecule -> (checkpoint, resume)``) resumes the frequency run.
    """
    from .optimizer import FREQ_PREOPT_FMAX, optimize_geometry

    out = progress_stream if progress_stream is not None else sys.stdout
    if optimized is not None:
        opt = optimized
    else:
        opt = optimize_geometry(
            molecule=displaced,
            method=method,
            basis=basis,
            fmax=FREQ_PREOPT_FMAX,
            progress_stream=out,
            status_label="Re-optimizing off the saddle point",
            scf_rescue=scf_rescue,
            solvent=solvent,
            checkpoint=opt_checkpoint,
            resume=opt_resume,
        )
        if on_optimized is not None:
            on_optimized(opt)
    freq_ckpt, freq_resume = (
        freq_checkpoint_factory(opt.molecule)
        if freq_checkpoint_factory is not None
        else (None, False)
    )
    new_result = run_freq_calc(
        molecule=opt.molecule,
        method=method,
        basis=basis,
        progress_stream=out,
        scf_rescue=scf_rescue,
        checkpoint=freq_ckpt,
        resume=freq_resume,
        solvent=solvent,
    )
    remaining = [
        float(f)
        for f in new_result.frequencies_cm1
        if f < IMAGINARY_RETRY_THRESHOLD_CM1
    ]
    new_result.imaginary_mode_retry = {
        "followed_cm1": list(followed_cm1),
        "displacement_angstrom": DEFAULT_MODE_PERTURBATION_FRACTION
        * VIB_MODE_DISPLAY_AMPLITUDE_ANGSTROM,
        "reopt_steps": int(opt.n_steps),
        "reopt_converged": bool(opt.converged),
        "reopt_fmax_ev_per_angstrom": FREQ_PREOPT_FMAX,
        "energy_change_hartree": (
            float(new_result.energy_hartree) - float(first_energy_hartree)
            if first_energy_hartree is not None
            else None
        ),
        "remaining_imaginary_cm1": remaining,
    }
    if not saddle_retry_usable(new_result):
        out.write("⚠ The frequency run after the retry did not complete.\n")
    elif remaining:
        out.write(
            "⚠ Still imaginary after one retry: "
            + ", ".join(f"{abs(f):.1f}i" for f in remaining)
            + " cm⁻¹. The structure may be a genuine transition state, or "
            "the rotor needs a different starting conformation.\n"
        )
    else:
        out.write("No imaginary modes after the retry.\n")
    return opt, new_result


def announce_saddle_retry(followed_cm1: List[float], out: IO[str]) -> None:
    listed = ", ".join(f"{abs(f):.1f}i" for f in followed_cm1)
    out.write(
        f"\n── Imaginary mode(s) {listed} cm⁻¹ after the optimization ──\n"
        "The optimizer stopped on a saddle point (often a methyl or other "
        "rotor). Displacing along the mode(s), re-optimizing and repeating "
        "the frequencies once.\n"
    )


def retry_frequency_off_saddle(
    molecule: Molecule,
    result: FreqResult,
    *,
    method: str,
    basis: str,
    solvent: Optional[str] = None,
    scf_rescue: bool = True,
    progress_stream: Optional[IO[str]] = None,
) -> Optional[tuple[Any, FreqResult]]:
    """Step off a saddle point once and redo the frequencies.

    A geometry optimization can stop on a saddle point where the forces
    vanish by symmetry, most often a methyl or other near-free rotor at its
    eclipsed conformation (toluene RHF/STO-3G: 39i cm-1). This displaces
    along the imaginary mode(s), re-optimizes at
    ``optimizer.FREQ_PREOPT_FMAX`` and runs the frequencies again, once.

    Returns ``(optimization, new_result)`` (``new_result.imaginary_mode_retry``
    says what was done), or ``None`` when there is nothing to follow or the
    retry failed — the caller then keeps *result*, which is a complete
    frequency run. Callers use this only after a pre-optimization that
    succeeded: a user-supplied geometry may be a saddle on purpose.
    """
    start = displace_off_saddle(molecule, result)
    if start is None:
        return None
    displaced, followed = start
    out = progress_stream if progress_stream is not None else sys.stdout
    announce_saddle_retry(followed, out)
    try:
        opt, new_result = run_saddle_retry(
            displaced,
            followed,
            method=method,
            basis=basis,
            first_energy_hartree=result.energy_hartree,
            solvent=solvent,
            scf_rescue=scf_rescue,
            progress_stream=out,
        )
    except Exception as exc:  # noqa: BLE001 — the first result is complete
        out.write(
            f"⚠ The saddle-point retry failed ({exc}); keeping the first "
            "frequency result, imaginary mode(s) included.\n"
        )
        return None
    if not saddle_retry_usable(new_result):
        out.write("Keeping the first frequency result.\n")
        return None
    return opt, new_result
