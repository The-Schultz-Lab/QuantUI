"""
Serialize batch-worker results to staging JSON for SLURM ingest.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, Optional

from .base import CalculationRequest


def molecule_to_dict(molecule) -> dict[str, Any]:
    return {
        "atoms": list(molecule.atoms),
        "coords": [list(map(float, row)) for row in molecule.coordinates],
        "charge": int(molecule.charge),
        "multiplicity": int(molecule.multiplicity),
    }


def final_molecule_field(result, molecule=None) -> Optional[dict[str, Any]]:
    """``final_molecule`` for a payload: the geometry the calculation ran at.

    *molecule* if given, else ``result.molecule`` (optimizations, IRC,
    reorganization energy), else ``result.calc_molecule`` (set by the
    worker on results that do not carry their geometry: single point,
    TD-DFT, NMR, PES scan). SLURM ingest passes it to ``save_result`` so
    every History entry has a structure, as a local run does.
    """
    for mol in (
        molecule,
        getattr(result, "molecule", None),
        getattr(result, "calc_molecule", None),
    ):
        if mol is not None:
            try:
                return molecule_to_dict(mol)
            except (AttributeError, TypeError, ValueError):
                continue
    return None


def molecule_from_dict(data: dict[str, Any]):
    from quantui.molecule import Molecule

    coords = data.get("coords") or data.get("coordinates")
    if not coords:
        raise ValueError("molecule dict must include 'coords' or 'coordinates'")
    return Molecule(
        atoms=data["atoms"],
        coordinates=coords,
        charge=int(data.get("charge", 0)),
        multiplicity=int(data.get("multiplicity", 1)),
    )


def molecule_from_request(request: CalculationRequest):
    mol_data = dict(request.molecule)
    mol_data.setdefault("charge", request.charge)
    mol_data.setdefault("multiplicity", request.multiplicity)
    return molecule_from_dict(mol_data)


def write_trajectory_json(
    staging_dir: Path,
    trajectory: list,
    energies: list,
    *,
    filename: str = "trajectory.json",
) -> str:
    from quantui.results_storage import save_trajectory

    save_trajectory(staging_dir, trajectory, energies, filename=filename)
    return filename


def session_result_payload(result) -> Dict[str, Any]:
    return {
        "calc_type": "single_point",
        "final_molecule": final_molecule_field(result),
        "energy_hartree": result.energy_hartree,
        "homo_lumo_gap_ev": result.homo_lumo_gap_ev,
        "converged": result.converged,
        "n_iterations": result.n_iterations,
        "method": result.method,
        "basis": result.basis,
        "formula": result.formula,
        # session_calc.run_in_session() computes these on
        # every SessionResult, but this function used to drop them before
        # they ever reached result.json: CHEM-3200's Lab 2 In-Lab Part A and
        # Postwork Q2 need the metal's Mulliken charge and the total dipole
        # moment from each single-point batch result, and neither was
        # recoverable as-written. getattr-guarded so an older SessionResult
        # (e.g. the GPU-offload path, where mf.mulliken_pop is
        # NotImplemented and these are already None on the object itself)
        # still serializes cleanly.
        "mulliken_charges": getattr(result, "mulliken_charges", None),
        "npa_charges": getattr(result, "npa_charges", None),
        "bond_orders": getattr(result, "bond_orders", None),
        "dipole_moment_debye": getattr(result, "dipole_moment_debye", None),
        "dipole_vector_debye": getattr(result, "dipole_vector_debye", None),
        "atom_symbols": getattr(result, "atom_symbols", None),
        # SCF-rescue provenance — "none"/"bootstrap"/"level_shift"/
        # "failed" (quantui.scf_robust.SCF_RESCUE_*). getattr-guarded so an
        # older SessionResult (pre-rescue) still serializes cleanly.
        "scf_rescue_stage": getattr(result, "scf_rescue_stage", "none"),
        # The PySCF class actually dispatched for the SCF (e.g. "RHF", "UKS");
        # the other *_result_payload functions carry the matching field.
        "scf_variant": getattr(result, "scf_variant", "") or None,
        # These are computed onto SessionResult and must reach the staging
        # JSON too (a serialization-layer concern distinct from
        # _basic_result's ingest-layer one): post-HF correlation breakdown,
        # solvent/GPU/density-fit provenance, and the dispersion /
        # CC-convergence flags.
        "mp2_correlation_hartree": getattr(result, "mp2_correlation_hartree", None),
        "ccsd_correlation_hartree": getattr(result, "ccsd_correlation_hartree", None),
        "ccsd_t_correction_hartree": getattr(result, "ccsd_t_correction_hartree", None),
        "cc_converged": getattr(result, "cc_converged", None),
        "dispersion_applied": getattr(result, "dispersion_applied", None),
        "solvent": getattr(result, "solvent", None),
        "spin_square": getattr(result, "spin_square", None),
        "gpu_used": bool(getattr(result, "gpu_used", False)),
        "gpu_name": getattr(result, "gpu_name", None),
        "density_fit": bool(getattr(result, "density_fit", False)),
        "scf_stability": getattr(result, "scf_stability", None),
        "broken_symmetry": getattr(result, "broken_symmetry", None),
    }


def optimization_result_payload(result, *, trajectory_file: str) -> Dict[str, Any]:
    energy = getattr(result, "energy_hartree", None)
    if energy is None:
        energies = getattr(result, "energies_hartree", None) or []
        energy = energies[-1] if energies else float("nan")
    return {
        "calc_type": "geometry_opt",
        "energy_hartree": energy,
        "homo_lumo_gap_ev": getattr(result, "homo_lumo_gap_ev", None),
        "converged": result.converged,
        "n_iterations": getattr(result, "n_iterations", result.n_steps),
        "n_steps": result.n_steps,
        "method": result.method,
        "basis": result.basis,
        "formula": result.formula,
        "gpu_used": bool(getattr(result, "gpu_used", False)),
        "gpu_name": getattr(result, "gpu_name", None),
        "solvent": getattr(result, "solvent", None),
        "trajectory_file": trajectory_file,
        # Keep-symmetry outcome (point group kept); None when not requested.
        "symmetry_constraint": getattr(result, "symmetry_constraint", None),
        # The optimized geometry and its final-SCF dipole / Mulliken
        # charges, so a course step that needs them (CHEM-3200 Lab 3 dipoles)
        # or a chained job (batch_chain) reads them here.
        "final_molecule": (
            molecule_to_dict(result.molecule)
            if getattr(result, "molecule", None) is not None
            else None
        ),
        **_ground_state_fields(result),
    }


def _ground_state_fields(result) -> Dict[str, Any]:
    """Populations / dipole / ⟨S²⟩ of the reference SCF.

    For Frequency and TD-DFT payloads; ``_basic_result`` on ingest reads the
    same keys as for a single point.
    """
    return {
        "atom_symbols": getattr(result, "atom_symbols", None),
        "mulliken_charges": getattr(result, "mulliken_charges", None),
        "npa_charges": getattr(result, "npa_charges", None),
        "bond_orders": getattr(result, "bond_orders", None),
        "dipole_moment_debye": getattr(result, "dipole_moment_debye", None),
        "dipole_vector_debye": getattr(result, "dipole_vector_debye", None),
        "spin_square": getattr(result, "spin_square", None),
    }


def mode_irreps_payload(result, molecule) -> Any:
    """Mode symmetry labels (SPC2.4) to save with a Frequency result.

    Computed once while PySCF is at hand, so History and the Viewer (no
    PySCF) can show them. ``None`` when there is nothing to label.
    """
    freqs = getattr(result, "frequencies_cm1", None)
    disps = getattr(result, "displacements", None)
    if freqs is None or disps is None or len(freqs) == 0 or len(disps) == 0:
        return None
    mol_atom = getattr(result, "pyscf_mol_atom", None)
    if not mol_atom and molecule is not None:
        mol_atom = list(zip(molecule.atoms, molecule.coordinates))
    if not mol_atom:
        return None
    try:
        from quantui.symmetry import label_mode_irreps

        irreps = label_mode_irreps(mol_atom, list(freqs), disps)
    except Exception:  # noqa: BLE001 — labels are informational
        return None
    if irreps is None:
        return None
    return {
        "labels": list(irreps.labels),
        "group": irreps.group,
        "top_group": irreps.top_group,
        "gamma": irreps.gamma,
    }


def freq_result_payload(result, molecule) -> Dict[str, Any]:
    displacements = None
    if result.displacements is not None:
        try:
            import numpy as np

            displacements = np.asarray(result.displacements).tolist()
        except Exception:
            displacements = None
    _thermo = getattr(result, "thermo", None)
    _thermo_payload = (
        {
            "zpve_hartree": _thermo.zpve_hartree,
            "H_hartree": _thermo.H_hartree,
            "S_jmol": _thermo.S_jmol,
            "G_hartree": _thermo.G_hartree,
            "temperature_k": _thermo.temperature_k,
            "E_thermal_hartree": getattr(_thermo, "E_thermal_hartree", None),
            "Cv_jmolk": getattr(_thermo, "Cv_jmolk", None),
            "Cp_jmolk": getattr(_thermo, "Cp_jmolk", None),
            "symmetry_number": getattr(_thermo, "symmetry_number", None),
            "symmetry_group": getattr(_thermo, "symmetry_group", None),
            "symmetry_group_nearly": getattr(_thermo, "symmetry_group_nearly", None),
            # Whether sigma was set by the user (audit SCF-4) and, if so,
            # the sigma detection gave.
            "symmetry_overridden": bool(getattr(_thermo, "symmetry_overridden", False)),
            "symmetry_number_detected": getattr(
                _thermo, "symmetry_number_detected", None
            ),
            # Pressure and the thermo model itself are recorded explicitly;
            # both are fixed by the harmonic-oscillator/
            # rigid-rotor/ideal-gas model at 1 atm used in freq_calc.py.
            "pressure_atm": getattr(_thermo, "pressure_atm", 1.0),
            "approximation": "ideal_gas_rigid_rotor_harmonic_oscillator",
        }
        if _thermo is not None
        else None
    )
    return {
        "calc_type": "frequency",
        "final_molecule": final_molecule_field(result, molecule),
        "energy_hartree": result.energy_hartree,
        "homo_lumo_gap_ev": result.homo_lumo_gap_ev,
        "converged": result.converged,
        "n_iterations": result.n_iterations,
        "method": result.method,
        "basis": result.basis,
        "formula": result.formula,
        # See session_result_payload's matching field.
        "scf_variant": getattr(result, "scf_variant", "") or None,
        # FreqResult carries it, so serialize it.
        "dispersion_applied": getattr(result, "dispersion_applied", None),
        "scf_rescue_stage": getattr(result, "scf_rescue_stage", "none"),
        "density_fit": bool(getattr(result, "density_fit", False)),
        "solvent": getattr(result, "solvent", None),
        "gpu_used": bool(getattr(result, "gpu_used", False)),
        "gpu_name": getattr(result, "gpu_name", None),
        **_ground_state_fields(result),
        "spectra": {
            "ir": {
                "frequencies_cm1": list(result.frequencies_cm1),
                "ir_intensities": list(result.ir_intensities),
                "raman_activities": list(getattr(result, "raman_activities", []) or []),
                "zpve_hartree": result.zpve_hartree,
                "displacements": displacements,
                # Thermo (H, S, G) computed by freq_calc.py; without it the
                # saved JSON would hold only frequencies, intensities,
                # activities, displacements, and ZPVE.
                "thermo": _thermo_payload,
                # Set when the job stepped off a saddle point.
                "imaginary_mode_retry": getattr(result, "imaginary_mode_retry", None),
                # Force check at the Hessian geometry.
                "max_force_ev_per_ang": getattr(result, "max_force_ev_per_ang", None),
                # SPC2.4 — saved so a reader without PySCF can label modes.
                "mode_irreps": mode_irreps_payload(result, molecule),
            },
            "molecule": {
                "atoms": list(molecule.atoms),
                "coords": [list(map(float, row)) for row in molecule.coordinates],
                "charge": molecule.charge,
                "multiplicity": molecule.multiplicity,
            },
        },
    }


def ts_result_payload(result, *, trajectory_file: str) -> Dict[str, Any]:
    """A Transition State result: the frequency check's payload,
    plus the search path and the ``transition_state`` verdict block the app
    saves (``TSResult.to_spectra``)."""
    payload = freq_result_payload(result.freq, result.molecule)
    payload.update(
        calc_type="transition_state",
        energy_hartree=result.energy_hartree,
        converged=bool(result.converged),
        n_steps=result.n_steps,
        solvent=result.solvent or payload.get("solvent"),
        trajectory_file=trajectory_file,
        # The stationary point found, for --from chaining and History.
        final_molecule=molecule_to_dict(result.molecule),
    )
    payload["spectra"]["transition_state"] = result.to_spectra()
    guess = getattr(result, "guess", None)
    if guess is not None:
        # Reactant + product search (TS.4): the interpolated-path profile.
        payload["spectra"]["ts_guess"] = (
            guess.to_spectra() if hasattr(guess, "to_spectra") else dict(guess)
        )
    return payload


def irc_result_payload(result, *, trajectory_file: str) -> Dict[str, Any]:
    """An IRC: the joined path and the ``irc`` block the app saves."""
    return {
        "calc_type": "irc",
        "final_molecule": final_molecule_field(result),  # the transition state
        "energy_hartree": result.energy_hartree,  # the transition state
        "homo_lumo_gap_ev": None,
        "converged": bool(result.converged),
        "n_iterations": result.n_steps,
        "n_steps": result.n_steps,
        "method": result.method,
        "basis": result.basis,
        "formula": result.formula,
        "solvent": result.solvent,
        "trajectory_file": trajectory_file,
        "spectra": {"irc": result.to_spectra()},
    }


def tddft_result_payload(result) -> Dict[str, Any]:
    wavelengths = result.wavelengths_nm()
    return {
        "calc_type": "tddft",
        "final_molecule": final_molecule_field(result),
        "energy_hartree": result.energy_hartree,
        "homo_lumo_gap_ev": result.homo_lumo_gap_ev,
        "converged": result.converged,
        "n_iterations": result.n_iterations,
        "method": result.method,
        "basis": result.basis,
        "formula": result.formula,
        # See session_result_payload's matching field.
        "scf_variant": getattr(result, "scf_variant", "") or None,
        # TDDFTResult carries it, so serialize it.
        "density_fit": bool(getattr(result, "density_fit", False)),
        "solvent": getattr(result, "solvent", None),
        # Per-root convergence detail has to leave the worker process, or a
        # SLURM-submitted TDDFT run's History card could show only the
        # folded "converged" bool, never the per-root tally
        # format_tddft_result shows for an interactive run.
        "td_converged": (
            [bool(c) for c in result.td_converged]
            if getattr(result, "td_converged", None) is not None
            else None
        ),
        "n_converged_states": getattr(result, "n_converged_states", None),
        **_ground_state_fields(result),
        "spectra": {
            "uv_vis": {
                "excitation_energies_ev": list(result.excitation_energies_ev),
                "oscillator_strengths": list(result.oscillator_strengths),
                "wavelengths_nm": list(wavelengths),
                # ECD rotatory strengths (10⁻⁴⁰ esu²·cm²), additive keys —
                # same as the interactive _do_run save.
                "rotatory_strengths_velocity": [
                    float(r)
                    for r in (getattr(result, "rotatory_strengths_velocity", []) or [])
                ],
                "rotatory_strengths_length": [
                    float(r)
                    for r in (getattr(result, "rotatory_strengths_length", []) or [])
                ],
            }
        },
    }


def nmr_result_payload(result) -> Dict[str, Any]:
    return {
        "calc_type": "nmr",
        "final_molecule": final_molecule_field(result),
        "energy_hartree": float("nan"),
        "homo_lumo_gap_ev": None,
        "converged": result.converged,
        "n_iterations": -1,
        "method": result.method,
        "basis": result.basis,
        "formula": result.formula,
        # See session_result_payload's matching field.
        "scf_variant": getattr(result, "scf_variant", "") or None,
        # NMRResult carries it, so serialize it.
        "dispersion_applied": getattr(result, "dispersion_applied", None),
        "scf_rescue_stage": getattr(result, "scf_rescue_stage", "none"),
        "density_fit": bool(getattr(result, "density_fit", False)),
        "spectra": {
            "nmr": {
                "atom_symbols": list(result.atom_symbols),
                "shielding_iso_ppm": list(result.shielding_iso_ppm),
                "chemical_shifts_ppm": {
                    str(k): v for k, v in result.chemical_shifts_ppm.items()
                },
                "reference_compound": result.reference_compound,
                "reference_key": result.reference_key,
                "is_fallback_reference": result.is_fallback_reference,
                # Spin-spin couplings (opt-in); None when not computed.
                "j_couplings": getattr(result, "j_couplings", None),
            }
        },
    }


def pes_scan_result_payload(result, *, trajectory_file: str) -> Dict[str, Any]:
    if int(getattr(result, "dimensions", 1) or 1) == 2:
        # 2-D scan: its own spectra block (grid, both coordinates); failed
        # points are null rather than NaN.
        return {
            "calc_type": "pes_scan",
            "final_molecule": final_molecule_field(result),
            "energy_hartree": result.energy_hartree,
            "homo_lumo_gap_ev": None,
            "converged": result.converged_all,
            "n_iterations": -1,
            "method": result.method,
            "basis": result.basis,
            "formula": result.formula,
            "trajectory_file": trajectory_file,
            "spectra": {"pes_scan": result.to_spectra()},
        }
    return {
        "calc_type": "pes_scan",
        "final_molecule": final_molecule_field(result),
        "energy_hartree": result.energy_hartree,
        "homo_lumo_gap_ev": None,
        "converged": result.converged_all,
        "n_iterations": -1,
        "method": result.method,
        "basis": result.basis,
        "formula": result.formula,
        "trajectory_file": trajectory_file,
        "spectra": {
            "pes_scan": {
                "scan_type": result.scan_type,
                "atom_indices": list(result.atom_indices),
                "scan_parameter_values": list(result.scan_parameter_values),
                "energies_hartree": list(result.energies_hartree),
            }
        },
    }


def reorg_result_payload(result) -> Dict[str, Any]:
    from quantui.reorganization_energy import s2_fields

    neutral = molecule_to_dict(result.molecule)
    channels = []
    for ch in result.channels:
        entry = {
            "kind": ch.kind,
            "ion_charge": ch.ion_charge,
            "ion_multiplicity": ch.ion_multiplicity,
            "e_neutral_at_neutral": ch.e_neutral_at_neutral,
            "e_ion_at_ion": ch.e_ion_at_ion,
            "e_ion_at_neutral": ch.e_ion_at_neutral,
            "e_neutral_at_ion": ch.e_neutral_at_ion,
            "lambda1_hartree": ch.lambda1_hartree,
            "lambda2_hartree": ch.lambda2_hartree,
            "lambda_hartree": ch.lambda_hartree,
            "converged": ch.converged,
            **s2_fields(ch),
        }
        if ch.ion_molecule is not None:
            entry["ion_geometry"] = molecule_to_dict(ch.ion_molecule)
        channels.append(entry)
    return {
        "calc_type": "reorganization_energy",
        "final_molecule": final_molecule_field(result),
        "energy_hartree": result.energy_hartree,
        "homo_lumo_gap_ev": None,
        "converged": result.converged,
        "n_iterations": result.n_total_opt_steps,
        "method": result.method,
        "basis": result.basis,
        "formula": result.formula,
        "neutral_geometry": neutral,
        "channels": channels,
        "spectra": result.to_spectra(),
    }


def write_worker_result(staging_dir: Path, payload: Dict[str, Any]) -> Path:
    # Atomic: a finished result.json marks a successful attempt, and the app
    # may scan for it while the worker is writing.
    result_path = staging_dir / "result.json"
    tmp_path = staging_dir / "result.json.tmp"
    tmp_path.write_text(json.dumps(payload, indent=2))
    os.replace(tmp_path, result_path)
    return result_path


def write_analysis_artifacts(
    staging_dir: Path,
    calc_type: str,
    result,
    *,
    charge: int = 0,
    multiplicity: int = 1,
    trajectory: list | None = None,
    energies: list | None = None,
) -> None:
    """Write Analysis-replay sidecars into *staging_dir* (mirrors ``app._do_run``).

    Persists MO data, Molden, and external trajectory formats so SLURM ingest
    can promote them into History the same way local runs do.
    """
    from quantui.results_storage import (
        save_molden,
        save_orbitals,
        save_trajectory_ase,
        save_trajectory_xyz,
    )

    if calc_type == "tddft":
        # Ground-state orbitals only: Energies / Isosurface.
        save_orbitals(staging_dir, result)
    if calc_type in ("single_point", "geometry_opt", "transition_state", "frequency"):
        save_orbitals(staging_dir, result)
        try:
            save_molden(
                staging_dir,
                mo_energy_hartree=getattr(result, "mo_energy_hartree", None),
                mo_occ=getattr(result, "mo_occ", None),
                mo_coeff=getattr(result, "mo_coeff", None),
                pyscf_mol_atom=getattr(result, "pyscf_mol_atom", None),
                pyscf_mol_basis=getattr(result, "pyscf_mol_basis", None),
                charge=int(charge),
                multiplicity=int(multiplicity),
                frequencies_cm1=getattr(result, "frequencies_cm1", None),
                normal_modes=getattr(result, "displacements", None),
            )
        except Exception:
            pass

    if (
        calc_type in ("geometry_opt", "transition_state", "irc", "pes_scan")
        and trajectory
    ):
        e_list = list(energies or [])
        try:
            save_trajectory_xyz(staging_dir, frames=trajectory, energies=e_list)
            save_trajectory_ase(staging_dir, frames=trajectory, energies=e_list)
        except Exception:
            pass


def unsupported_calc_payload(calc_type: str) -> Dict[str, Any]:
    return {
        "calc_type": calc_type,
        "supported": False,
    }
