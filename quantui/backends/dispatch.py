"""
Helpers for building backend requests from QuantUI app state.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Any, cast
from uuid import uuid4

from .base import CalculationRequest
from .slurm import SlurmBackend

# Calc types that can consume a History seed geometry.
_SEED_CALC_TYPES = frozenset(
    {"geometry_opt", "irc", "frequency", "tddft", "nmr", "pes_scan"}
)
# Calc types that may run a DFT geometry optimization before the main step.
# "Geometry optimization before the calculation" — mirrors the local run:
# Frequency / TD-DFT / PES skip it when an (already optimized) seed is
# selected; Single Point and NMR honour the checkbox regardless (the
# SLURM path used to drop it for those two).
_PREOPT_CALC_TYPES = frozenset({"frequency", "tddft", "pes_scan"})
_PREOPT_ANY_SEED_CALC_TYPES = frozenset({"single_point", "nmr"})

_TRUTHY_ENV = frozenset({"1", "true", "yes", "on"})


def _env_truthy(name: str) -> bool:
    """Return True when ``name`` is set to a truthy value in the environment."""
    return os.environ.get(name, "").strip().lower() in _TRUTHY_ENV


def is_slurm_cli_present() -> bool:
    """Return True when the SLURM CLI (``sbatch``) is on PATH."""
    return shutil.which("sbatch") is not None


def is_slurm_site_enabled() -> bool:
    """Return True when the operator has opted in via ``QUANTUI_ENABLE_SLURM``."""
    return _env_truthy("QUANTUI_ENABLE_SLURM")


def is_slurm_available() -> bool:
    """Return True when SLURM batch mode is available for the UI and dispatch."""
    return is_slurm_cli_present() and is_slurm_site_enabled()


def slurm_unavailable_note() -> str:
    """Return a short Settings-tab note when SLURM batch mode is not offered."""
    if is_slurm_available():
        return ""
    if not is_slurm_cli_present():
        return "SLURM unavailable here (sbatch not found)."
    return (
        "SLURM batch mode is off for this deployment "
        "(operator: set QUANTUI_ENABLE_SLURM=1 to enable)."
    )


def slurm_unavailable_user_message() -> str:
    """Return a user-facing run-status message when SLURM dispatch is blocked."""
    if is_slurm_available():
        return ""
    if not is_slurm_cli_present():
        return "SLURM is not available on this system (sbatch not found)."
    return (
        "SLURM batch mode is disabled on this deployment. "
        "Ask your instructor to set QUANTUI_ENABLE_SLURM=1."
    )


def calc_type_key_from_app(app: Any) -> str:
    from quantui.app_runflow import calc_type_key

    return calc_type_key(app)


def seed_path_from_app(app: Any) -> str | None:
    """Return the selected History seed result dir, if any."""
    calc_type = calc_type_key_from_app(app)
    if calc_type == "pes_scan":
        seed_dd = getattr(app, "_scan_seed_dd", None)
    else:
        seed_dd = getattr(app, "_seed_dd", None)
    if seed_dd is None:
        return None
    path = getattr(seed_dd, "value", "") or ""
    return path or None


def load_seed_molecule(seed_path: str | Path):
    """Load the final frame from a saved geometry-opt ``trajectory.json``."""
    from quantui.results_storage import load_trajectory

    trajectory, _energies = load_trajectory(Path(seed_path))
    if not trajectory:
        raise ValueError(f"Seed trajectory is empty: {seed_path}")
    return trajectory[-1]


def molecule_dict_from_molecule(mol, *, multiplicity: int) -> dict[str, Any]:
    return {
        "atoms": list(mol.atoms),
        "coordinates": [list(c) for c in mol.coordinates],
        "label": mol.get_formula(),
        "charge": int(mol.charge),
        "multiplicity": int(multiplicity),
    }


def build_calculation_request(
    app: Any, *, request_id: str | None = None
) -> CalculationRequest:
    """Serialize the current Calculate-tab configuration into a backend request."""
    mol = app._molecule
    if mol is None:
        raise ValueError("No molecule loaded")

    calc_type = calc_type_key_from_app(app)
    multiplicity = int(app.mult_si.value)
    solvent = app.solvent_dd.value if app.solvent_cb.value else None

    options: dict[str, object] = {}
    if calc_type in ("geometry_opt", "reorganization_energy"):
        options["fmax"] = float(app.fmax_fi.value)
        options["max_steps"] = int(app.max_steps_si.value)
    if calc_type == "transition_state":
        # Its own threshold, tighter than an optimization's (ts_search).
        options["fmax"] = float(app._ts_fmax_fi.value)
        options["max_steps"] = int(app.max_steps_si.value)
    if calc_type == "irc":
        options["max_steps"] = int(app.max_steps_si.value)
    if calc_type == "geometry_opt":
        from quantui.app_runflow import frozen_atom_indices

        frozen = frozen_atom_indices(app)
        if frozen:
            options["frozen_atoms"] = frozen
    if calc_type == "tddft":
        options["nstates"] = int(app.nstates_si.value)
    if calc_type == "reorganization_energy":
        options["mode"] = str(app._reorg_mode_dd.value)
    if calc_type == "pes_scan":
        scan_type = str(app._scan_type_dd.value).lower()
        atom_indices = [
            int(app._scan_atom1.value) - 1,
            int(app._scan_atom2.value) - 1,
        ]
        if scan_type in ("angle", "dihedral"):
            atom_indices.append(int(app._scan_atom3.value) - 1)
        if scan_type == "dihedral":
            atom_indices.append(int(app._scan_atom4.value) - 1)
        options.update(
            {
                "scan_type": scan_type,
                "atom_indices": atom_indices,
                "start": float(app._scan_start.value),
                "stop": float(app._scan_stop.value),
                "steps": int(app._scan_steps.value),
                "grid": str(getattr(app._scan_grid_dd, "value", "linear")),
                "fmax": float(app.fmax_fi.value),
                "max_opt_steps": int(app.max_steps_si.value),
            }
        )

    run_context: dict[str, object] = {}
    seed_path = seed_path_from_app(app)
    calc_mol = mol
    if seed_path and calc_type in _SEED_CALC_TYPES:
        from quantui.app_runflow import resolve_seed_geometry

        calc_mol = resolve_seed_geometry(app, mol)
        run_context["seed_result_dir"] = str(
            seed_path[5:] if seed_path.startswith("freq:") else seed_path
        )
        run_context["seed_label"] = Path(
            seed_path[5:] if seed_path.startswith("freq:") else seed_path
        ).name
        if seed_path.startswith("freq:"):
            run_context["seed_mode_number"] = int(app._freq_perturb_mode_dd.value)
            run_context["seed_mode_fraction"] = float(app._freq_perturb_fraction.value)

    preopt_cb = getattr(app, "_freq_preopt_cb", None)
    if preopt_cb is not None and bool(preopt_cb.value):
        from quantui.freq_calc import is_freq_mode_seed

        # A mode-displaced Frequency seed is off the minimum and must be
        # re-optimized; any other seed is already optimized.
        seed_is_optimized = bool(seed_path) and not is_freq_mode_seed(seed_path or "")
        if calc_type in _PREOPT_ANY_SEED_CALC_TYPES or (
            calc_type in _PREOPT_CALC_TYPES and not seed_is_optimized
        ):
            options["preopt_before_run"] = True

    request = CalculationRequest(
        request_id=request_id or uuid4().hex[:12],
        calc_type=calc_type,
        method=app.method_dd.value,
        basis=app.basis_dd.value,
        charge=int(calc_mol.charge),
        multiplicity=multiplicity,
        molecule=molecule_dict_from_molecule(calc_mol, multiplicity=multiplicity),
        options=options,
        solvent=solvent,
        run_context=run_context,
    )
    if calc_type == "transition_state":
        add_ts_product_from_app(app, request, calc_mol)
    return request


def add_ts_product_from_app(app: Any, request: CalculationRequest, reactant) -> None:
    """Transition State: carry the app's selected product into the job (TS.4).

    The product geometry itself goes into ``options["product"]`` (the job
    folder never refers back to History or the pasted text) and the image
    count into ``options["n_images"]``; the batch worker then builds the same
    guess as a local run. Checked as ``quantui submit`` checks it, so a bad
    product raises ``ValueError`` here, before anything is queued.
    """
    from quantui.app_runflow import resolve_ts_product

    product = resolve_ts_product(app, reactant)
    if product is None:
        return
    from quantui.app_runflow import TS_PRODUCT_XYZ

    from .batch_input import check_ts_product

    block: dict[str, Any] = {
        "atoms": list(product.atoms),
        "coords": [[float(c) for c in row] for row in product.coordinates],
    }
    value = str(app._ts_product_dd.value)
    if value == TS_PRODUCT_XYZ:
        # Pasted coordinates take the job's charge and multiplicity.
        block["label"] = "pasted XYZ"
    else:
        # A saved result keeps its own; the check refuses a mismatch.
        block["charge"] = int(product.charge)
        block["multiplicity"] = int(product.multiplicity)
        block["label"] = Path(value).name
    request.options["product"] = block
    n_widget = getattr(app, "_ts_n_images_si", None)
    if n_widget is not None:
        request.options["n_images"] = int(n_widget.value)
    check_ts_product(request)


def slurm_backend_for_app(app: Any) -> SlurmBackend:
    """The app's :class:`SlurmBackend`, sharing the app's job registry.

    One backend per app (kept on ``app._slurm_backend`` while the registry
    is the same), so its short-lived squeue/sacct status cache is reused
    across refreshes instead of starting empty on every call.
    """
    registry = getattr(app, "_job_registry", None)
    cached = getattr(app, "_slurm_backend", None)
    if registry is not None and getattr(cached, "registry", None) is registry:
        return cast(SlurmBackend, cached)
    backend = SlurmBackend(registry=registry)
    if registry is not None:
        try:
            app._slurm_backend = backend
        except AttributeError:  # an object that takes no new attributes
            pass
    return backend
