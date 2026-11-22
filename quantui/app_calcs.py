"""Per-calc-type run bodies used by ``QuantUIApp._do_run`` (audit LEAD-2).

``_do_run`` used to be one ~1400-line function (McCabe complexity 84) with an
``elif ct == "...":`` branch per calculation type. Those branches are where the
local/batch parity gaps and the option-plumbing risk live, so each now has its
own function here, and the run's shared state travels in one
:class:`RunContext` instead of a dozen locals.

Flow (``_do_run`` in ``app.py`` owns the lifecycle and the run lock)::

    _do_run
      ├─ RunContext(...)              inputs read ONCE, at the start (APP-2)
      ├─ capture_run_prediction(rc)   pre-run time estimate (EST.6)
      ├─ _LogCapture / checkpoint / resume
      └─ try:
           run_calculation(rc)        seed → optional pre-opt → CALC_RUNNERS[ct]
           finish_success(rc)         show, save, log
         except ImportError  → report_import_error(rc, …)
         except _CalcCancelled → report_cancelled(rc)
         except Exception    → report_failure(rc, …)
         finally: release the run (stays in _do_run)

Every runner reads the run's settings from ``rc`` (never from the widgets),
writes its outputs to ``rc.result`` / ``rc.result_html`` / ``rc.save_spectra``
/ ``rc.save_type`` (and ``rc.calc_mol`` when the geometry changes), and keeps
its optional-dependency imports lazy so a missing module still lands in the
run's ``ImportError`` handler.
"""

from __future__ import annotations

import html as _html
import time
import uuid as _uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Optional, cast

from IPython.display import HTML

import quantui.calc_log as _calc_log
from quantui import theme as _theme
from quantui.app_runflow import (
    calc_type_key,
    frozen_atom_indices,
    resolve_seed_geometry,
    resolve_ts_product,
    seed_with_run_charge,
)

# ══ Run context ═══════════════════════════════════════════════════════════════


@dataclass
class RunContext:
    """Everything one ``_do_run`` invocation threads through its stages.

    The first block is the run's inputs, read once when the run starts: the
    run lasts minutes and the setup widgets (and the active molecule, whose
    charge/multiplicity the Charge/Multiplicity fields write into) stay live,
    so a later read would mix two levels of theory in one saved result
    (audit APP-2). Nothing downstream of ``_do_run`` re-reads those widgets.
    """

    app: Any
    # The loaded molecule this run was started from: structure exports use
    # the run's result only while this is still the active molecule
    # (audit APP-8 / UI-5).
    source_mol: Any
    # Deep copy of ``source_mol``; seeds take its charge/multiplicity.
    mol: Any
    method: str
    basis: str
    # PCM solvent for this run (None = gas phase).
    solvent: Optional[str]
    fmax: Any
    max_steps: Any
    preopt: bool

    # Timing / telemetry.
    wall_t: float = 0.0
    cpu_t: float = 0.0
    predicted_run_s: Optional[float] = None
    predicted_run_confidence: str = "unknown"
    scf_converged_t: Optional[float] = None
    tail_marks: Dict[str, float] = field(default_factory=dict)

    # Live log, checkpoint, and how the run ended.
    log: Any = None
    ckpt: Any = None
    resume: bool = False
    run_saved: bool = False
    run_was_cancelled: bool = False

    # Calculation state, filled in by the per-calc-type runners.
    ct: str = ""
    calc_mol: Any = None
    result: Any = None
    result_html: str = ""
    save_spectra: dict = field(default_factory=dict)
    save_type: str = "single_point"
    pre_opt: Any = None  # OptimizationResult from a pre-opt step
    # A failed or unconverged "geometry optimization before the calculation"
    # is shown on the result card, not only in the log: the run otherwise
    # ends "Done" at a geometry the student did not ask for (audit APP-11).
    preopt_warning: Optional[str] = None

    def mark(self, stage: str) -> None:
        self.tail_marks[stage] = time.perf_counter()

    def span(self, stage_a: str, stage_b: str) -> Optional[float]:
        if stage_a not in self.tail_marks or stage_b not in self.tail_marks:
            return None
        return round(self.tail_marks[stage_b] - self.tail_marks[stage_a], 3)

    def on_scf_converged(self) -> None:
        if self.scf_converged_t is None:
            self.scf_converged_t = time.perf_counter()


# ══ Run start ═════════════════════════════════════════════════════════════════


def capture_run_prediction(rc: RunContext) -> None:
    """Capture the estimator's pre-run prediction (2026-05-25).

    Lets ``finish_success`` write a (predicted, actual) record to
    ``prediction_log.jsonl`` after the calc completes. The estimator may
    return None (insufficient history); that is recorded as "no estimate" so
    the dashboard counts it separately from "estimate was wrong by N%".
    """
    app, mol = rc.app, rc.mol
    try:
        _ct_for_est = calc_type_key(app)
        _nb_for_est = _calc_log.count_basis_functions(mol.atoms, rc.basis)
        # Match _update_estimate's GPU-prediction logic so the
        # recorded predicted_s is what the user SAW in the UI
        # before they hit Run.
        _predicted_gpu_used: Optional[bool] = None
        try:
            from quantui.gpu_offload import (
                _GPU_UNSUPPORTED_METHODS as _GPU_NO,
            )
            from quantui.gpu_offload import (
                is_gpu_available,
            )

            _gpu_avail, _ = is_gpu_available()
            if _gpu_avail and rc.method.upper() not in _GPU_NO:
                _predicted_gpu_used = True
            else:
                _predicted_gpu_used = False
        except Exception:  # noqa: BLE001 — fall back to device-agnostic
            _predicted_gpu_used = None

        # Match session_calc's density-fitting decision so the
        # estimate is drawn from the pool the run will land in. Post-HF
        # references are never fitted, so predict False for them.
        _predicted_density_fit: Optional[bool] = None
        try:
            if rc.method.upper() in ("MP2", "CCSD", "CCSD(T)"):
                _predicted_density_fit = False
            else:
                _predicted_density_fit = bool(app._user_settings.compute.density_fit)
        except Exception:  # noqa: BLE001 — fall back to fit-agnostic
            _predicted_density_fit = None

        _est = _calc_log.estimate_time(
            n_atoms=len(mol.atoms),
            n_electrons=mol.get_electron_count(),
            method=rc.method,
            basis=rc.basis,
            n_basis=_nb_for_est,
            calc_type=_ct_for_est,
            gpu_used=_predicted_gpu_used,
            source="app",
            density_fit=_predicted_density_fit,
        )
        if _est is not None:
            rc.predicted_run_s = float(_est["seconds"])
            rc.predicted_run_confidence = str(_est.get("confidence", "unknown"))
            # Hand the estimate to the live ticker so it can show a
            # "time remaining" readout alongside elapsed.
            app._run_estimate_s = rc.predicted_run_s
            app._run_estimate_conf = rc.predicted_run_confidence
    except Exception as _est_exc:
        # Estimator failure here is non-fatal — we just won't have a
        # predicted_s to compare against. Log to event_log so the
        # cause is at least surfaced for diagnosis.
        try:
            _calc_log.log_event(
                "predict_capture_failed",
                f"{type(_est_exc).__name__}: {_est_exc}"[:300],
            )
        except Exception:  # noqa: BLE001 — telemetry self-guard
            pass


# ══ Shared calculation steps ══════════════════════════════════════════════════


def _engine_preference(app: Any) -> Any:
    from quantui.engines import EnginePreference

    return cast(EnginePreference, app._user_settings.compute.quantum_engine)


def required_final_single_point(rc: RunContext, target_mol: Any, reason: str) -> Any:
    """Run a required post-optimization single point on target geometry."""
    from quantui.engines import EngineRequest, run_calc

    app, log = rc.app, rc.log
    _solvent = rc.solvent
    app.run_status.value = "Running required single-point on optimized geometry..."
    log.write(
        f"\n-- Required single-point ({reason}) "
        "on optimized geometry --------------------------------\n"
    )
    sp_result = run_calc(
        EngineRequest(
            request_id=_uuid.uuid4().hex,
            calc_type="single_point",
            method=rc.method,
            basis=rc.basis,
            charge=int(target_mol.charge),
            multiplicity=int(target_mol.multiplicity),
            molecule={
                "atoms": list(target_mol.atoms),
                "coordinates": [list(c) for c in target_mol.coordinates],
            },
            options={
                "verbose": 4,
                "scf_rescue": True,
                "use_gpu": bool(app._user_settings.compute.gpu_enabled),
            },
            progress_stream=log,  # type: ignore[arg-type]
            solvent=_solvent,
        ),
        preferred=_engine_preference(app),
    )
    sp_result = sp_result.to_session_result()
    if not bool(getattr(sp_result, "converged", False)):
        raise RuntimeError("Required post-optimization single-point did not converge.")
    log.write("Required single-point converged on optimized geometry.\n")
    return sp_result


def _load_seed_trajectory(app: Any, path_str: str) -> Any:
    """Load a previous result's trajectory to seed this run's geometry."""
    from quantui.results_storage import load_trajectory

    app.run_status.value = "Loading seed geometry from history…"
    traj, _ = load_trajectory(Path(path_str))
    return traj


def apply_seed_before_preopt(rc: RunContext) -> None:
    """NMR / PES Scan: apply the seed geometry before any pre-optimization.

    The seed (a previous result's final frame) is applied BEFORE the optional
    geometry optimization, so that optimization starts from the seed instead
    of being overwritten by it afterwards (audit APP-11).
    """
    app, log = rc.app, rc.log
    if rc.ct == "NMR Shielding":
        _nmr_seed_path = app._freq_seed_dd.value
        if _nmr_seed_path:
            _nmr_seed_traj = _load_seed_trajectory(app, _nmr_seed_path)
            rc.calc_mol = seed_with_run_charge(_nmr_seed_traj[-1], rc.mol)
            log.write(
                f"\nSeed geometry loaded from: {Path(_nmr_seed_path).name}\n"
                f"  Formula: {rc.calc_mol.get_formula()}  "
                f"Atoms: {len(rc.calc_mol.atoms)}\n\n"
            )
    elif rc.ct == "PES Scan":
        _scan_seed = getattr(app, "_scan_seed_dd", None)
        if _scan_seed is not None and _scan_seed.value:
            _seed_traj = _load_seed_trajectory(app, _scan_seed.value)
            if _seed_traj:
                rc.calc_mol = seed_with_run_charge(_seed_traj[-1], rc.mol)
                log.write(
                    f"\nSeed geometry loaded from: "
                    f"{Path(_scan_seed.value).name}\n"
                    f"  Formula: {rc.calc_mol.get_formula()}  "
                    f"Atoms: {len(rc.calc_mol.atoms)}\n"
                )


# Calc types whose own runner handles the optional pre-optimization (they
# layer a seed geometry under it, or are an optimization already).
_OWN_PREOPT_CALC_TYPES = ("Geometry Opt", "Frequency", "UV-Vis (TD-DFT)")


def preoptimize_before(rc: RunContext) -> None:
    """Optional QM geometry optimization before a non-frequency workflow.

    Frequency and UV-Vis (TD-DFT) both have dedicated seed/pre-opt handling
    in their own runners so they can layer a seed geometry under the pre-opt
    step.
    """
    from quantui import optimize_geometry

    app, log, ct = rc.app, rc.log, rc.ct
    # Rename user-facing
    # "Pre-optimisation" → "Geometry optimization". The
    # wrapped operation is the full DFT geom-opt at the
    # user's selected method/basis — same code path as the
    # standalone Geometry Opt calc-type. The LJ classical
    # pre-opt (an explicit Preview → Keep tool) keeps its name.
    app.run_status.value = f"Optimizing geometry before {ct}…"
    log.write(
        f"\n── Geometry optimization (before {ct}) ────────────────────────────\n"
    )
    # Catch numerical failures (e.g. singular matrix in
    # cho_solve on tight rings) and fall back to the user's
    # input geometry rather than killing the whole calc.
    _preopt_start = rc.calc_mol
    try:
        rc.pre_opt = optimize_geometry(
            molecule=rc.calc_mol,
            method=rc.method,
            basis=rc.basis,
            progress_stream=log,  # type: ignore[arg-type]
            solvent=rc.solvent,
        )
        _pre_opt = rc.pre_opt
        rc.calc_mol = _pre_opt.molecule
        _conv_str = "converged" if _pre_opt.converged else "did NOT fully converge"
        log.write(
            f"\nGeometry optimization {_conv_str} in {_pre_opt.n_steps} steps."
            f"  E = {_pre_opt.energies_hartree[-1]:.8f} Ha\n\n"
        )
        if not _pre_opt.converged:
            log.write(
                "⚠ Geometry optimization did not fully converge — "
                "proceeding with best available geometry.\n\n"
            )
            rc.preopt_warning = (
                f"The geometry optimization before {ct} did not "
                f"fully converge ({_pre_opt.n_steps} steps); the "
                f"{ct} ran at the best geometry it reached."
            )
        if ct != "Single Point":
            required_final_single_point(
                rc,
                rc.calc_mol,
                f"after geometry optimization before {ct}",
            )
    except Exception as _pre_exc:  # noqa: BLE001 — reported: run log + result card
        # Back to the starting geometry: the optimization may have
        # finished before its required single point failed, and
        # the log line below promises the input geometry.
        rc.calc_mol = _preopt_start
        rc.pre_opt = None
        log.write(
            f"\n⚠ Geometry optimization failed: {_pre_exc}\n"
            "  Proceeding with the user-provided geometry "
            "as-is.\n\n"
        )
        rc.preopt_warning = (
            f"The geometry optimization before {ct} failed "
            f"({_pre_exc}); the {ct} ran at the starting geometry, "
            "not an optimized one."
        )


# ══ Per-calc-type runners ═════════════════════════════════════════════════════


def _adopt_final_single_point(result: Any, _sp_result: Any) -> None:
    """Fold the required final single point into a geometry-opt result."""
    _sp_energy = getattr(_sp_result, "energy_hartree", None)
    if (
        isinstance(getattr(result, "energies_hartree", None), list)
        and result.energies_hartree
        and isinstance(_sp_energy, (int, float))
    ):
        result.energies_hartree[-1] = float(_sp_energy)
    result.converged = bool(result.converged) and bool(
        getattr(_sp_result, "converged", False)
    )
    result.mo_energy_hartree = getattr(
        _sp_result,
        "mo_energy_hartree",
        result.mo_energy_hartree,
    )
    result.mo_occ = getattr(_sp_result, "mo_occ", result.mo_occ)
    result.mo_coeff = getattr(_sp_result, "mo_coeff", result.mo_coeff)
    result.pyscf_mol_atom = getattr(
        _sp_result,
        "pyscf_mol_atom",
        result.pyscf_mol_atom,
    )
    result.pyscf_mol_basis = getattr(
        _sp_result,
        "pyscf_mol_basis",
        result.pyscf_mol_basis,
    )
    result.atom_symbols = getattr(_sp_result, "atom_symbols", result.atom_symbols)
    result.mulliken_charges = getattr(
        _sp_result, "mulliken_charges", result.mulliken_charges
    )
    result.npa_charges = getattr(
        _sp_result, "npa_charges", getattr(result, "npa_charges", None)
    )
    result.bond_orders = getattr(
        _sp_result, "bond_orders", getattr(result, "bond_orders", None)
    )
    result.dipole_moment_debye = getattr(
        _sp_result, "dipole_moment_debye", result.dipole_moment_debye
    )
    result.dipole_vector_debye = getattr(
        _sp_result, "dipole_vector_debye", result.dipole_vector_debye
    )
    result.engine_id = getattr(_sp_result, "engine_id", result.engine_id)


def calc_geometry_opt(rc: RunContext) -> None:
    """Geometry Opt: optional seed, engine optimization, required final SP."""
    app, log = rc.app, rc.log
    # Optional seed: start from a previously optimised geometry
    # rather than the current molecule — the "optimise cheaply,
    # then refine at a higher level of theory" workflow. Mirrors
    # the Frequency / UV-Vis seed handling.
    _geo_seed_path = app._geo_seed_dd.value
    if _geo_seed_path:
        _geo_seed_traj = _load_seed_trajectory(app, _geo_seed_path)
        rc.calc_mol = seed_with_run_charge(_geo_seed_traj[-1], rc.mol)
        log.write(
            f"\nSeed geometry loaded from: "
            f"{Path(_geo_seed_path).name}\n"
            f"  Formula: {rc.calc_mol.get_formula()}  "
            f"Atoms: {len(rc.calc_mol.atoms)}\n"
            "  Optimization starts from this geometry.\n\n"
        )

    app.run_status.value = "Optimizing geometry..."
    from quantui.engines import EngineRequest, run_calc

    calc_mol = rc.calc_mol
    # History-based expected step count → "step k/~N" + a floor
    # for the live progress fraction. None on cold history.
    _expected_steps = _calc_log.estimate_opt_steps(rc.method, rc.basis)
    log.opt_expected_steps = int(round(_expected_steps)) if _expected_steps else None
    log.opt_fmax_target = float(rc.fmax)
    log.opt_fmax0 = None
    result = run_calc(
        EngineRequest(
            request_id=_uuid.uuid4().hex,
            calc_type="geometry_opt",
            method=rc.method,
            basis=rc.basis,
            charge=int(calc_mol.charge),
            multiplicity=int(calc_mol.multiplicity),
            molecule={
                "atoms": list(calc_mol.atoms),
                "coordinates": [list(c) for c in calc_mol.coordinates],
            },
            options={
                "fmax": rc.fmax,
                "steps": rc.max_steps,
                "expected_steps": (
                    int(round(_expected_steps)) if _expected_steps else None
                ),
                "resume": rc.resume,
                "scf_rescue": True,
                "use_gpu": bool(app._user_settings.compute.gpu_enabled),
                "frozen_atoms": frozen_atom_indices(app),
            },
            progress_stream=log,  # type: ignore[arg-type]
            checkpoint=rc.ckpt,
            solvent=rc.solvent,
        ),
        preferred=_engine_preference(app),
    ).to_session_result()
    rc.result = result
    _sp_result = required_final_single_point(
        rc,
        result.molecule,
        "after geometry optimisation",
    )
    _adopt_final_single_point(result, _sp_result)
    rc.result_html = app._format_opt_result(result)
    rc.save_spectra, rc.save_type = {}, "geometry_opt"


def calc_transition_state(rc: RunContext) -> None:
    """Transition State: optional reactant + product guess, then the search."""
    from quantui.ts_search import run_ts_search

    app, log = rc.app, rc.log
    # Optional product (TS.4): the current molecule is the
    # reactant; start from the highest interpolated image.
    _ts_guess = None
    _ts_product = resolve_ts_product(app, rc.calc_mol, log=log)
    if _ts_product is not None:
        from quantui.ts_guess import (
            build_ts_guess,
            check_search_possible,
        )

        check_search_possible(rc.method)
        app.run_status.value = (
            "Building a transition-state guess from reactant + product…"
        )
        _ts_guess = build_ts_guess(
            rc.calc_mol,
            _ts_product,
            rc.method,
            rc.basis,
            n_images=int(app._ts_n_images_si.value),
            solvent=rc.solvent,
            progress_stream=log,  # type: ignore[arg-type]
            cancel_check=app._cancel_event.is_set,
        )
        rc.calc_mol = _ts_guess.guess

    app.run_status.value = "Searching for a transition state…"
    result = run_ts_search(
        rc.calc_mol,
        rc.method,
        rc.basis,
        fmax=float(app._ts_fmax_fi.value),
        steps=int(rc.max_steps),
        progress_stream=log,  # type: ignore[arg-type]
        solvent=rc.solvent,
        cancel_check=app._cancel_event.is_set,
    )
    rc.result = result
    result.guess = _ts_guess
    # Everything downstream (viewer, saved geometry, Vibrational
    # panel) describes the stationary point that was found.
    calc_mol = rc.calc_mol = result.molecule
    rc.result_html = app._format_ts_result(result)
    _ts_disp = None
    if result.displacements is not None:
        try:
            import numpy as _np_ts

            _ts_disp = _np_ts.asarray(result.displacements).tolist()
        except Exception:  # noqa: BLE001 — modes are optional
            _ts_disp = None
    rc.save_spectra = {
        "ir": {
            "frequencies_cm1": list(result.frequencies_cm1 or []),
            "ir_intensities": list(result.ir_intensities or []),
            "raman_activities": list(result.raman_activities or []),
            "zpve_hartree": result.zpve_hartree,
            "displacements": _ts_disp,
        },
        "molecule": {
            "atoms": list(calc_mol.atoms),
            "coords": [list(map(float, row)) for row in calc_mol.coordinates],
            "charge": calc_mol.charge,
            "multiplicity": calc_mol.multiplicity,
        },
        "transition_state": result.to_spectra(),
    }
    if _ts_guess is not None:
        rc.save_spectra["ts_guess"] = _ts_guess.to_spectra()
    rc.save_type = "transition_state"


def calc_irc(rc: RunContext) -> None:
    """IRC: follow the reaction path from a transition state."""
    from quantui.irc import run_irc

    app, log = rc.app, rc.log
    # Start from the Transition State result picked under
    # "Start from" (or the current molecule).
    rc.calc_mol = resolve_seed_geometry(app, rc.calc_mol, log=log)
    app.run_status.value = "Following the reaction path…"
    result = rc.result = run_irc(
        rc.calc_mol,
        rc.method,
        rc.basis,
        steps=int(rc.max_steps),
        progress_stream=log,  # type: ignore[arg-type]
        solvent=rc.solvent,
        cancel_check=app._cancel_event.is_set,
    )
    rc.result_html = app._format_irc_result(result)
    rc.save_spectra = {"irc": result.to_spectra()}
    rc.save_type = "irc"


def _freq_preoptimize(rc: RunContext) -> None:
    """Frequency step 2: optional geometry optimization at a tight fmax.

    Renamed from "pre-optimisation" — the wrapped operation is a full DFT
    geometry optimization at the user's selected method/basis. The
    LJ-classical pre-opt is in quantui/preopt.py and keeps its "pre-opt"
    name.

    Geom-opt can hit a singular matrix in PySCF's ``cho_solve`` on tight
    rings (e.g. aromatic benzene with B3LYP/6-31G). That raises out of the
    optimizer and used to kill the whole calc. Wrap it: on any failure log
    to the user log, keep ``calc_mol`` as the input geometry, and proceed to
    the freq analysis — the user can iterate if their input was actually
    wrong.
    """
    from quantui import optimize_geometry
    from quantui.optimizer import FREQ_PREOPT_FMAX

    app, log = rc.app, rc.log
    app.run_status.value = "Optimizing geometry before frequency…"
    log.write(
        "\n── Geometry optimization (before frequency analysis) ──────────────────\n"
        f"Force threshold {FREQ_PREOPT_FMAX} eV/Å (tighter than a plain "
        "Geometry Opt: soft modes need a true stationary point).\n"
    )
    _preopt_start = rc.calc_mol
    try:
        rc.pre_opt = optimize_geometry(
            molecule=rc.calc_mol,
            method=rc.method,
            basis=rc.basis,
            fmax=FREQ_PREOPT_FMAX,
            progress_stream=log,  # type: ignore[arg-type]
            solvent=rc.solvent,
        )
        _pre_opt = rc.pre_opt
        rc.calc_mol = _pre_opt.molecule
        _conv_str = "converged" if _pre_opt.converged else "did NOT fully converge"
        log.write(
            f"\nGeometry optimization {_conv_str} in {_pre_opt.n_steps} steps."
            f"  E = {_pre_opt.energies_hartree[-1]:.8f} Ha\n\n"
        )
        if not _pre_opt.converged:
            log.write(
                "⚠ Geometry optimization did not fully converge — "
                "proceeding with best available geometry.\n\n"
            )
            rc.preopt_warning = (
                "The geometry optimization before the "
                "frequency calculation did "
                f"not fully converge ({_pre_opt.n_steps} steps); "
                "it ran at the best geometry reached."
            )
        required_final_single_point(
            rc,
            rc.calc_mol,
            "after geometry optimization before frequency",
        )
    except Exception as _pre_exc:  # noqa: BLE001 — reported: run log + result card
        rc.calc_mol = _preopt_start
        rc.pre_opt = None
        rc.preopt_warning = (
            "The geometry optimization before the "
            "frequency calculation "
            f"failed ({_pre_exc}); it ran at the starting "
            "geometry, not an optimized one."
        )
        log.write(
            f"\n⚠ Geometry optimization failed: {_pre_exc}\n"
            "  Proceeding with the user-provided geometry "
            "as-is; if the molecule was already near a "
            "stationary point this is usually fine.\n\n"
        )


def _freq_retry_off_saddle(rc: RunContext) -> None:
    """Frequency: step off a rotor saddle point once and redo the frequencies.

    Our pre-opt can stop on a rotor saddle point. Only after a pre-opt that
    succeeded (``rc.pre_opt`` is None when it failed and the user's
    geometry, maybe a saddle on purpose, was used).
    """
    from quantui.freq_calc import (
        imaginary_modes_to_follow,
        retry_frequency_off_saddle,
    )
    from quantui.optimizer import join_optimizations

    if not imaginary_modes_to_follow(rc.result):
        return
    rc.app.run_status.value = (
        "Imaginary mode found — re-optimizing off the saddle point…"
    )
    _retried = retry_frequency_off_saddle(
        rc.calc_mol,
        rc.result,
        method=rc.method,
        basis=rc.basis,
        solvent=rc.solvent,
        progress_stream=rc.log,  # type: ignore[arg-type]
    )
    if _retried is not None:
        _retry_opt, rc.result = _retried
        rc.calc_mol = _retry_opt.molecule
        # The saved pre-opt trajectory must end where
        # the frequencies were computed.
        rc.pre_opt = join_optimizations(rc.pre_opt, _retry_opt)


def calc_frequency(rc: RunContext) -> None:
    """Frequency: seed, optional tight pre-opt, Hessian, saddle retry."""
    from quantui.freq_calc import run_freq_calc

    app, log = rc.app, rc.log
    # ── Step 1: resolve seed geometry (geo-opt or mode perturbation)
    rc.calc_mol = resolve_seed_geometry(app, rc.calc_mol, log=log)

    # ── Step 2: optional geometry optimization ────────────────────
    if rc.preopt:
        _freq_preoptimize(rc)

    # ── Step 3: frequency analysis ────────────────────────────────
    if rc.solvent and not rc.preopt:
        log.write(
            f"\nNote: PCM ({rc.solvent}) frequencies are only "
            "meaningful at a geometry optimized in the same "
            "solvent. If this geometry came from a gas-phase "
            "optimization, expect shifted or small imaginary "
            "modes; tick 'Geometry optimization before "
            "calculation' to optimize in solvent first.\n"
        )
    app.run_status.value = "Computing frequencies (SCF + Hessian)…"
    rc.result = run_freq_calc(
        molecule=rc.calc_mol,
        method=rc.method,
        basis=rc.basis,
        progress_stream=log,  # type: ignore[arg-type]
        # The app opens the checkpoint and resolves resume in _do_run,
        # and passes both into interactive Frequency runs, so expensive
        # IR/Raman displacement checkpointing (which freq_calc.py
        # supports and the batch route already uses) can be banked and
        # resumed here too.
        checkpoint=rc.ckpt,
        resume=rc.resume,
        solvent=rc.solvent,
    )
    if rc.pre_opt is not None:
        _freq_retry_off_saddle(rc)
    rc.result_html = app._format_freq_result(rc.result)
    # One payload for the app, batch jobs and calibration runs, so
    # the three saves cannot drift apart (viewer audit VA.12).
    from quantui.backends.worker_payload import freq_result_payload

    rc.save_spectra = freq_result_payload(rc.result, rc.calc_mol)["spectra"]
    rc.save_type = "frequency"


def _tddft_preoptimize(rc: RunContext) -> None:
    """UV-Vis (TD-DFT) step 2: optional geometry optimization.

    Renamed from "pre-optimisation" — DFT geom-opt is just geom-opt.
    """
    from quantui import optimize_geometry

    app, log = rc.app, rc.log
    app.run_status.value = "Optimizing geometry before UV-Vis (TD-DFT)…"
    log.write("\n── Geometry optimization (before UV-Vis (TD-DFT)) ─────────────\n")
    # Catch numerical failures and fall back to the
    # user's seed geometry rather than killing the whole
    # TD-DFT calc.
    _preopt_start = rc.calc_mol
    try:
        rc.pre_opt = optimize_geometry(
            molecule=rc.calc_mol,
            method=rc.method,
            basis=rc.basis,
            progress_stream=log,  # type: ignore[arg-type]
            solvent=rc.solvent,
        )
        _pre_opt = rc.pre_opt
        rc.calc_mol = _pre_opt.molecule
        _conv_str = "converged" if _pre_opt.converged else "did NOT fully converge"
        log.write(
            f"\nGeometry optimization {_conv_str} in {_pre_opt.n_steps} steps."
            f"  E = {_pre_opt.energies_hartree[-1]:.8f} Ha\n\n"
        )
        if not _pre_opt.converged:
            log.write(
                "⚠ Geometry optimization did not fully converge — "
                "proceeding with best available geometry.\n\n"
            )
            rc.preopt_warning = (
                "The geometry optimization before the "
                "TD-DFT calculation did "
                f"not fully converge ({_pre_opt.n_steps} steps); "
                "it ran at the best geometry reached."
            )
        required_final_single_point(
            rc,
            rc.calc_mol,
            "after geometry optimization before UV-Vis",
        )
    except Exception as _pre_exc:  # noqa: BLE001 — reported: run log + result card
        rc.calc_mol = _preopt_start
        rc.pre_opt = None
        rc.preopt_warning = (
            "The geometry optimization before the "
            "TD-DFT calculation "
            f"failed ({_pre_exc}); it ran at the starting "
            "geometry, not an optimized one."
        )
        log.write(
            f"\n⚠ Geometry optimization failed: {_pre_exc}\n"
            "  Proceeding with the seed geometry as-is.\n\n"
        )


def calc_tddft(rc: RunContext) -> None:
    """UV-Vis (TD-DFT): seed, optional pre-opt, excited states."""
    from quantui.tddft_calc import run_tddft_calc

    app, log = rc.app, rc.log
    # ── Step 1: resolve seed geometry ─────────────────────────────
    _tddft_seed_path = app._tddft_seed_dd.value
    if _tddft_seed_path:
        _seed_traj = _load_seed_trajectory(app, _tddft_seed_path)
        rc.calc_mol = seed_with_run_charge(_seed_traj[-1], rc.mol)
        log.write(
            f"\nSeed geometry loaded from: {Path(_tddft_seed_path).name}\n"
            f"  Formula: {rc.calc_mol.get_formula()}  "
            f"Atoms: {len(rc.calc_mol.atoms)}\n\n"
        )

    # ── Step 2: optional geometry optimization ────────────────────
    if rc.preopt:
        _tddft_preoptimize(rc)

    # ── Step 3: TD-DFT excited-state calculation ─────────────────
    app.run_status.value = "Running TD-DFT excited states..."
    result = rc.result = run_tddft_calc(
        molecule=rc.calc_mol,
        method=rc.method,
        basis=rc.basis,
        nstates=app.nstates_si.value,
        progress_stream=log,  # type: ignore[arg-type]
        solvent=rc.solvent,
    )
    rc.result_html = app._format_tddft_result(result)
    rc.save_spectra = {
        "uv_vis": {
            "excitation_energies_ev": result.excitation_energies_ev,
            "oscillator_strengths": result.oscillator_strengths,
            "wavelengths_nm": result.wavelengths_nm(),
            # ECD (additive keys): R_n in 10⁻⁴⁰ esu²·cm²; empty
            # lists when not computed (e.g. ECP basis).
            "rotatory_strengths_velocity": list(
                getattr(result, "rotatory_strengths_velocity", []) or []
            ),
            "rotatory_strengths_length": list(
                getattr(result, "rotatory_strengths_length", []) or []
            ),
        }
    }
    rc.save_type = "tddft"


def calc_nmr(rc: RunContext) -> None:
    """NMR Shielding (seed geometry already applied, before any pre-opt)."""
    app = rc.app
    app.run_status.value = "Running NMR shielding (SCF + GIAO)..."
    from quantui.nmr_calc import run_nmr_calc

    result = rc.result = run_nmr_calc(
        molecule=rc.calc_mol,
        method=rc.method,
        basis=rc.basis,
        progress_stream=rc.log,  # type: ignore[arg-type]
    )
    rc.result_html = app._format_nmr_result(result)
    rc.save_spectra = {
        "nmr": {
            "atom_symbols": list(result.atom_symbols),
            "shielding_iso_ppm": list(result.shielding_iso_ppm),
            "chemical_shifts_ppm": {
                str(k): v for k, v in result.chemical_shifts_ppm.items()
            },
            "reference_compound": result.reference_compound,
            # The backend records which reference
            # shielding constants were actually used and
            # whether that was a fallback substitution (e.g.
            # a method/basis combo with no matching reference,
            # falling back to a different level of theory's
            # constants); the local save used to drop both,
            # losing that calibration provenance on replay.
            # The batch NMR serializer (nmr_result_payload)
            # already includes them.
            "reference_key": getattr(result, "reference_key", ""),
            "is_fallback_reference": getattr(result, "is_fallback_reference", False),
        }
    }
    rc.save_type = "nmr"


def calc_pes_scan(rc: RunContext) -> None:
    """PES Scan (seed geometry already applied, before any pre-opt)."""
    app = rc.app
    app.run_status.value = "Running PES scan…"
    from quantui.pes_scan import run_pes_scan

    _st = app._scan_type_dd.value.lower()
    _atom_idx: list = [
        app._scan_atom1.value - 1,
        app._scan_atom2.value - 1,
    ]
    if _st in ("angle", "dihedral"):
        _atom_idx.append(app._scan_atom3.value - 1)
    if _st == "dihedral":
        _atom_idx.append(app._scan_atom4.value - 1)

    result = rc.result = run_pes_scan(
        molecule=rc.calc_mol,
        method=rc.method,
        basis=rc.basis,
        scan_type=_st,
        atom_indices=_atom_idx,
        start=app._scan_start.value,
        stop=app._scan_stop.value,
        steps=app._scan_steps.value,
        grid=str(getattr(app._scan_grid_dd, "value", "linear")),
        fmax=rc.fmax,
        max_opt_steps=rc.max_steps,
        progress_stream=rc.log,  # type: ignore[arg-type]
        checkpoint=rc.ckpt,
        resume=rc.resume,
    )
    rc.result_html = app._format_pes_scan_result(result)
    rc.save_spectra = {
        "pes_scan": {
            "scan_type": result.scan_type,
            "atom_indices": result.atom_indices,
            "scan_parameter_values": result.scan_parameter_values,
            "energies_hartree": result.energies_hartree,
        }
    }
    rc.save_type = "pes_scan"


def calc_reorganization_energy(rc: RunContext) -> None:
    """Reorganization Energy: four-point neutral/ion optimizations."""
    app = rc.app
    app.run_status.value = "Computing reorganization energy..."
    from quantui.reorganization_energy import (
        run_reorganization_energy,
    )

    _solvent = rc.solvent
    result = rc.result = run_reorganization_energy(
        molecule=rc.calc_mol,
        mode=app._reorg_mode_dd.value,
        method=rc.method,
        basis=rc.basis,
        fmax=rc.fmax,
        steps=rc.max_steps,
        progress_stream=rc.log,  # type: ignore[arg-type]
        solvent=_solvent,
        checkpoint=rc.ckpt,
        resume=rc.resume,
    )
    rc.result_html = app._format_reorg_result(result)
    rc.save_spectra = result.to_spectra()
    rc.save_type = "reorganization_energy"


def calc_single_point(rc: RunContext) -> None:
    """Single Point (also the fallback for an unrecognised calc type)."""
    app = rc.app
    calc_mol = rc.calc_mol
    app.run_status.value = "Calculating..."
    from quantui.engines import EngineRequest, run_calc

    # MP2 heavy-atom warning
    if rc.method.upper() == "MP2":
        _n_heavy = sum(1 for a in calc_mol.atoms if a != "H")
        if _n_heavy > 20:
            app.result_output.append_display_data(
                HTML(
                    f'<div style="background:#fffbe6;border-left:4px solid {_theme.css.ACCENT_WARNING_LIGHT};'
                    'padding:8px 12px;border-radius:4px;margin:4px 0;font-size:13px">'
                    f"⚠️ MP2 scales as O(N⁵) — this molecule has {_n_heavy} heavy atoms "
                    "and may be slow. Consider using DFT instead.</div>"
                )
            )

    _solvent = rc.solvent
    engine_result = run_calc(
        EngineRequest(
            request_id=_uuid.uuid4().hex,
            calc_type="single_point",
            method=rc.method,
            basis=rc.basis,
            charge=int(calc_mol.charge),
            multiplicity=int(calc_mol.multiplicity),
            molecule={
                "atoms": list(calc_mol.atoms),
                "coordinates": [list(c) for c in calc_mol.coordinates],
            },
            options={
                "verbose": 4,
                "scf_rescue": True,
                "use_gpu": bool(app._user_settings.compute.gpu_enabled),
            },
            progress_stream=rc.log,  # type: ignore[arg-type]
            solvent=_solvent,
            checkpoint=rc.ckpt,
        ),
        preferred=_engine_preference(app),
    )
    result = rc.result = engine_result.to_session_result()
    rc.result_html = app._format_result(result)
    rc.save_spectra, rc.save_type = {}, "single_point"


# Calc-type dropdown label → runner. Anything not listed runs as a Single
# Point (the old ``else:`` branch of the dispatch chain).
CALC_RUNNERS: Dict[str, Callable[[RunContext], None]] = {
    "Geometry Opt": calc_geometry_opt,
    "Transition State": calc_transition_state,
    "IRC": calc_irc,
    "Frequency": calc_frequency,
    "UV-Vis (TD-DFT)": calc_tddft,
    "NMR Shielding": calc_nmr,
    "PES Scan": calc_pes_scan,
    "Reorganization Energy": calc_reorganization_energy,
}


def run_calculation(rc: RunContext) -> None:
    """Seed → optional pre-optimization → the calc type's own runner."""
    apply_seed_before_preopt(rc)
    if rc.preopt and rc.ct not in _OWN_PREOPT_CALC_TYPES:
        preoptimize_before(rc)
    CALC_RUNNERS.get(rc.ct, calc_single_point)(rc)


# ══ Success path ══════════════════════════════════════════════════════════════


def _disarm_cancel(rc: RunContext) -> None:
    """The calculation has finished: from here on a Cancel could only throw a
    finished result away, half-way through showing and saving it (audit
    APP-10). Disarm it, and stop the log from raising for a Cancel that
    arrived a moment too late."""
    app, log = rc.app, rc.log
    app._run_result_ready = True
    log._cancel_check = None
    app.cancel_btn.disabled = True
    app.cancel_btn.description = "Cancel"
    if app._cancel_event.is_set():
        app._cancel_event.clear()
        log.write(
            "\nCancel arrived after the calculation had finished — "
            "the result is kept.\n"
        )


# Caption above the result-panel 3D view, for the calc types that show a
# geometry other than the one the user loaded.
_VIZ_LABELS = {
    "Geometry Opt": "Optimized geometry",
    "Reorganization Energy": "Optimized neutral geometry",
    "Transition State": "Stationary point found (see verdict)",
    "IRC": "Transition state the path starts from (play the path in Trajectory)",
}


def _show_result(rc: RunContext) -> None:
    """Result card + 3D structure in the result panel and the Analysis tab."""
    app, result, ct = rc.app, rc.result, rc.ct
    if rc.preopt_warning:
        rc.result_html = (
            '<div style="background:#fffbeb;border:1px solid #fcd34d;'
            "border-radius:8px;padding:10px 14px;margin:8px 0;"
            'color:#92400e;font-size:13px">'
            f"&#9888; {_html.escape(rc.preopt_warning)}</div>" + rc.result_html
        )
    app.result_output.append_display_data(HTML(rc.result_html))
    app.run_status.value = "Finalizing results..."

    # Show 3D structure in the result panel and mirrored in Analysis tab
    _viz_mol = (
        result.molecule
        if ct in ("Geometry Opt", "Reorganization Energy")
        else rc.calc_mol
    )
    _label = _VIZ_LABELS.get(ct)
    if _label is not None:
        app._viz_label.value = (
            f'<p style="color:{_theme.css.TEXT_SECONDARY};font-size:12px;font-weight:600;'
            f'margin:6px 0 2px">{_label}</p>'
        )
        app._viz_label.layout.display = ""
    app._queue_main_thread_callback(
        app._show_result_3d,
        _viz_mol,
        app._analysis_mol_output,
    )


def _write_success_footer(rc: RunContext, elapsed: float, elapsed_cpu: float) -> None:
    """Write the structured log footer for a finished run."""
    log = rc.log
    try:
        from quantui.log_utils import format_log_footer as _fmt_log_ftr

        log.write(
            _fmt_log_ftr(
                result=rc.result,
                wall_time=elapsed,
                cpu_time=elapsed_cpu,
                log_text=log.getvalue(),
                success=True,
            )
        )
    except Exception:  # noqa: BLE001 — the footer is a best-effort summary
        pass


def _report_save_failure(rc: RunContext, _save_error: str) -> None:
    """Tell the student the finished result did not reach disk (APP-5)."""
    app, log = rc.app, rc.log
    # Nothing of this run is on disk: exports must not land in
    # the previous run's folder.
    app._last_result_dir = None
    try:
        app._export_bundle_btn.disabled = True
    except Exception:  # noqa: BLE001 — cleanup: the button may not exist
        pass
    try:
        from quantui import calc_log as _clog

        _clog.log_event("save_error", _save_error[:300])
    except Exception:  # noqa: BLE001 — telemetry self-guard
        pass
    try:
        log.write(f"\n⚠ The result could not be saved: {_save_error}\n")
    except Exception:  # noqa: BLE001 — the card below still reports it
        pass
    app.result_output.append_display_data(
        HTML(
            '<div style="background:#fef2f2;border:1px solid #fca5a5;'
            'border-radius:8px;padding:14px;margin:8px 0">'
            f'<b style="color:{_theme.css.ACCENT_ERROR}">'
            "&#9888; Result NOT saved</b><br>"
            '<small style="color:#7f1d1d">The calculation finished, '
            "but writing it to the results folder failed: "
            f"<code>{_html.escape(_save_error)}</code>. It is not in "
            "History, and the export buttons have no results folder "
            "to write to. Free some disk space (or fix the folder's "
            "permissions) and run again.</small></div>"
        )
    )


def _persist(rc: RunContext, ana_ctx: Any) -> Optional[str]:
    """Save the result and schedule the History/log refreshes.

    The save itself and the extras written next to it are guarded
    separately: a failed save_result means nothing reached History, and the
    student must be told so (audit APP-5); a failed thumbnail/trajectory/
    Molden extra does not unsave the result. Returns the save error, or None.
    """
    app, log, result = rc.app, rc.log, rc.result
    _save_error: Optional[str] = None
    _saved_dir: Optional[Path] = None
    try:
        from quantui import save_result

        _saved_dir = save_result(
            result,
            pyscf_log=log.getvalue(),
            calc_type=rc.save_type,
            spectra=rc.save_spectra,
            molecule=rc.calc_mol,
        )
    except Exception as _save_exc:  # noqa: BLE001 — reported by _report_save_failure
        _saved_dir = None
        _save_error = f"{type(_save_exc).__name__}: {_save_exc}"
        _report_save_failure(rc, _save_error)
    if _saved_dir is not None:
        rc.run_saved = True
        app._last_result_dir = _saved_dir
        app._last_result_run_dir = _saved_dir
        ana_ctx.result_dir = _saved_dir
        # Result folder is now on disk —
        # the "Export bundle (.zip)" button has something to zip.
        try:
            app._export_bundle_btn.disabled = False
        except Exception:  # noqa: BLE001 — cleanup: the button may not exist
            pass
        app._persist_result_extras(
            _saved_dir, result, rc.ct, rc.calc_mol, rc.pre_opt, ana_ctx
        )
        app._queue_main_thread_callback(app._refresh_results_browser)
        app._queue_main_thread_callback(app._populate_compare_list)
        app._queue_main_thread_callback(
            app._update_log_panel,
            log.getvalue(),
            f"{result.formula}  {rc.method}/{rc.basis}",
        )
        app._queue_main_thread_callback(
            app._show_result_log,
            _saved_dir,
            log.getvalue(),
        )
    return _save_error


def _log_performance(rc: RunContext) -> None:
    """Record the run in the perf log, event log and prediction log."""
    app, result, calc_mol, save_type = rc.app, rc.result, rc.calc_mol, rc.save_type
    try:
        _elapsed_for_est = time.perf_counter() - rc.wall_t
        _was_warm = save_type in app._warm_calc_types
        app._warm_calc_types.add(save_type)
        _calc_log.log_calculation(
            formula=result.formula,
            n_atoms=len(calc_mol.atoms),
            n_electrons=calc_mol.get_electron_count(),
            method=result.method,
            basis=result.basis,
            n_iterations=getattr(result, "n_iterations", None),
            elapsed_s=_elapsed_for_est,
            converged=result.converged,
            n_basis=_calc_log.count_basis_functions(calc_mol.atoms, result.basis),
            n_threads=_calc_log.current_thread_count(),
            calc_type=save_type,
            gpu_used=getattr(result, "gpu_used", None),
            gpu_name=getattr(result, "gpu_name", None),
            n_steps=getattr(result, "n_steps", None),
            source="app",
            warm=_was_warm,
            stages=rc.log.stage_timings(),
            density_fit=getattr(result, "density_fit", None),
        )
        _calc_log.log_event(
            "calc_done",
            f"{result.method}/{result.basis} on {result.formula}",
            elapsed_s=round(_elapsed_for_est, 2),
            converged=result.converged,
            gpu_used=bool(getattr(result, "gpu_used", False)),
            gpu_name=getattr(result, "gpu_name", None),
        )
        # Persist the (predicted, actual) pair to
        # ``prediction_log.jsonl``. ``rc.predicted_run_s`` was
        # captured at the start of _do_run (capture_run_prediction) via
        # the same estimate_time(...) call that drives the UI estimate;
        # ``_elapsed_for_est`` is the actual wall-time the calc
        # took. The analytics dashboard reads both to surface
        # accuracy metrics + the "consider re-calibrating"
        # banner when the median error exceeds threshold.
        try:
            _calc_log.log_prediction(
                predicted_s=rc.predicted_run_s,
                actual_s=_elapsed_for_est,
                method=result.method,
                basis=result.basis,
                calc_type=save_type,
                formula=result.formula,
                confidence=rc.predicted_run_confidence,
                gpu_used=getattr(result, "gpu_used", None),
            )
        except Exception:  # noqa: BLE001 — telemetry self-guard
            pass
        app._update_estimate()
    except Exception:  # noqa: BLE001 — telemetry self-guard
        pass


def _log_tail_timing(rc: RunContext) -> None:
    """Post-SCF completion timing checkpoint (event log)."""
    result = rc.result
    try:
        _tail_end = rc.tail_marks.get("success_done")
        _post_scf_to_done: Optional[float] = None
        if _tail_end is not None and rc.scf_converged_t is not None:
            _post_scf_to_done = round(_tail_end - rc.scf_converged_t, 3)
        _post_result_to_done = rc.span("result_ready", "success_done")
        _calc_log.log_event(
            "calc_tail_timing",
            "Post-SCF completion timing checkpoint",
            session_id=rc.app._session_id,
            formula=result.formula,
            method=result.method,
            basis=result.basis,
            calc_type=rc.save_type,
            scf_converged_seen=rc.scf_converged_t is not None,
            post_scf_to_done_s=_post_scf_to_done,
            post_result_to_done_s=_post_result_to_done,
            result_to_viz_s=rc.span("result_ready", "viz_done"),
            result_to_banner_s=rc.span("result_ready", "banner_ready"),
            persist_block_s=rc.span("persist_begin", "persist_done"),
            analysis_apply_s=rc.span("analysis_begin", "analysis_done"),
            perf_block_s=rc.span("perf_begin", "perf_done"),
            banner_to_done_s=rc.span("banner_ready", "success_done"),
        )
    except Exception:  # noqa: BLE001 — telemetry self-guard
        pass


def finish_success(rc: RunContext, *, analysis_ctx_cls: Any) -> None:
    """Show, save and log a finished calculation.

    ``analysis_ctx_cls`` is ``quantui.app._AnalysisContext`` (passed in, as
    the other companion modules take app-module objects, to avoid a circular
    import).
    """
    app, result, save_type = rc.app, rc.result, rc.save_type
    rc.mark("result_ready")
    _disarm_cancel(rc)
    _elapsed = time.perf_counter() - rc.wall_t
    _elapsed_cpu = time.process_time() - rc.cpu_t
    app._last_result = result
    app._last_result_molecule = rc.source_mol
    app._last_result_run_dir = None
    app._last_calc_type = save_type
    app.accumulate_btn.disabled = False

    _show_result(rc)
    rc.mark("viz_done")

    # Populate Analysis panels via the unified registry
    _ana_ctx = analysis_ctx_cls(
        calc_type=save_type,
        formula=result.formula,
        method=rc.method,
        basis=rc.basis,
        live_result=result,
        molecule=rc.calc_mol,
        spectra_data=rc.save_spectra,
        preopt_result=rc.pre_opt,
        source="live",
    )

    app.step_progress.complete(2)
    app.step_progress.complete(3)

    # Update completion banner
    _mol_label = _ana_ctx.label
    app._completion_mol_lbl.value = (
        f'<span style="color:{_theme.css.TEXT_STRONG};font-size:13px;font-weight:500">'
        f"{_mol_label}</span>"
    )
    app._completion_banner.layout.display = ""
    rc.mark("banner_ready")

    _write_success_footer(rc, _elapsed, _elapsed_cpu)

    rc.mark("persist_begin")
    _save_error = _persist(rc, _ana_ctx)
    rc.mark("persist_done")

    # Activate analysis panels after scheduling refresh/update callbacks.
    # Refreshing the history browser may fire past_dd observers that clear
    # analysis state; queueing this callback after refresh keeps ordering
    # deterministic on the kernel UI loop.
    rc.mark("analysis_begin")
    app._queue_main_thread_callback(app._apply_analysis_context, _ana_ctx)
    rc.mark("analysis_done")

    rc.mark("perf_begin")
    _log_performance(rc)
    rc.mark("perf_done")

    rc.mark("success_done")
    _elapsed_total = rc.tail_marks["success_done"] - rc.wall_t
    if _save_error is None:
        app.run_status.value = f"Done in {_elapsed_total:.1f} s."
    else:
        app.run_status.value = (
            f"Finished in {_elapsed_total:.1f} s — NOT saved: {_save_error}"
        )

    _log_tail_timing(rc)


# ══ Failure paths ═════════════════════════════════════════════════════════════


def report_import_error(
    rc: RunContext, _import_err: ImportError, *, dependency_hint: Callable[[], str]
) -> None:
    """A calculation dependency could not be imported."""
    app, log = rc.app, rc.log
    # The run is already over: a Cancel clicked now has nothing to
    # stop, and a still-set flag would make the log.write below raise
    # _CalcCancelled out of this handler (no error card, status stuck
    # on "Cancelling…").
    app._cancel_event.clear()
    _err_detail = str(_import_err)
    _msg = (
        f"Import error: {_err_detail}\n\n"
        "A required calculation dependency could not be loaded.\n"
        f"{dependency_hint()}\n"
    )
    log.write(_msg)
    _err_html = (
        '<div style="background:#fef2f2;border:1px solid #fca5a5;'
        'border-radius:8px;padding:16px;margin:8px 0">'
        f'<b style="color:{_theme.css.ACCENT_ERROR}">&#9888; Dependency Not Available</b><br>'
        f'<span style="color:#7f1d1d">{_html.escape(_err_detail)}</span><br><br>'
        '<small style="color:#991b1b">'
        f"{_html.escape(dependency_hint())} "
        "Full details are in the <b>Output</b> tab.</small>"
        "</div>"
    )
    app.result_output.append_display_data(HTML(_err_html))
    app.run_status.value = "Dependency unavailable."
    app.step_progress.fail(2, _err_detail[:60])
    _calc_log.log_event("calc_error", _err_detail[:200])


def report_cancelled(rc: RunContext) -> None:
    """The user cancelled the run before it finished."""
    app, log = rc.app, rc.log
    _elapsed = time.perf_counter() - rc.wall_t
    rc.run_was_cancelled = True
    # Clear the cancel flag FIRST: the next line writes through
    # ``log`` (``_LogCapture.write``), which re-raises _CalcCancelled
    # while the flag is still set — that would propagate out of this
    # handler and skip the cancelled card + "Cancelled." status below
    # (only ``finally`` would run, leaving the status stuck on
    # "Cancelling…"). ``finally`` clears it again (idempotent).
    app._cancel_event.clear()
    log.write("\n── Calculation cancelled by user ──\n")
    app.result_output.append_display_data(
        HTML(
            '<div style="background:#fffbeb;border:1px solid #fcd34d;'
            'border-radius:8px;padding:14px;margin:8px 0">'
            '<b style="color:#92400e">&#9632; Calculation cancelled</b><br>'
            '<small style="color:#92400e">Stopped at your request — no '
            "results were saved. Adjust the settings and run again.</small>"
            "</div>"
        )
    )
    app.run_status.value = "Cancelled."
    try:
        app.step_progress.reset()
    except Exception:  # noqa: BLE001 — cleanup: progress strip is best-effort
        pass
    try:
        _calc_log.log_event(
            "calc_cancelled",
            f"{rc.mol.get_formula()} {rc.method}/{rc.basis}",
            elapsed_s=round(_elapsed, 2),
        )
    except OSError:
        pass


def _write_failure_footer(rc: RunContext, elapsed: float, elapsed_cpu: float) -> None:
    """Structured failure footer in the run log."""
    log = rc.log
    try:
        from quantui.log_utils import format_log_footer as _fmt_log_ftr

        log.write(
            _fmt_log_ftr(
                result=None,
                wall_time=elapsed,
                cpu_time=elapsed_cpu,
                log_text=log.getvalue(),
                success=False,
            )
        )
    except Exception:  # noqa: BLE001 — the footer is a best-effort summary
        pass


def _append_error_log(rc: RunContext, tb_str: str) -> None:
    """Append the traceback to the persistent ``error_log.txt``."""
    try:
        import datetime as _dt
        import os as _os

        _log_dir = Path(
            _os.environ.get(
                "QUANTUI_LOG_DIR",
                Path.home() / ".quantui" / "logs",
            )
        )
        _log_dir.mkdir(parents=True, exist_ok=True)
        _ts = _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        mol = rc.mol
        _formula = mol.get_formula() if mol is not None else "unknown"
        _method = rc.method
        _basis = rc.basis
        with open(_log_dir / "error_log.txt", "a") as _ef:
            _ef.write(
                f"\n{'='*60}\n" f"{_ts}  {_formula}  {_method}/{_basis}\n" f"{tb_str}"
            )
    except Exception:  # noqa: BLE001 — telemetry self-guard
        pass


def report_failure(rc: RunContext, exc: Exception) -> None:
    """The calculation raised. Call from inside the ``except`` block: the
    traceback is read from the exception being handled."""
    import traceback as _tb

    app, log = rc.app, rc.log
    _elapsed = time.perf_counter() - rc.wall_t
    _elapsed_cpu = time.process_time() - rc.cpu_t
    _tb_str = _tb.format_exc()
    # As for ImportError: report the failure even if Cancel was
    # clicked meanwhile — log.write would otherwise re-raise
    # _CalcCancelled out of this handler.
    app._cancel_event.clear()
    # Full details → the log panel (for debugging/instructors)
    log.write(f"\n--- Calculation Error ---\n{exc}\n\n{_tb_str}")
    _write_failure_footer(rc, _elapsed, _elapsed_cpu)
    _append_error_log(rc, _tb_str)
    # Clean summary → result panel (student-facing)
    _err_html = (
        '<div style="background:#fef2f2;border:1px solid #fca5a5;'
        'border-radius:8px;padding:16px;margin:8px 0">'
        f'<b style="color:{_theme.css.ACCENT_ERROR}">&#9888; Calculation Failed</b><br>'
        f'<code style="color:#7f1d1d">{_html.escape(str(exc))}</code><br><br>'
        '<small style="color:#991b1b">'
        "Tips: try a smaller basis set (STO-3G), use a geometry-optimized "
        "structure first, or check for unusually long/short bonds in your "
        "XYZ input. Full error details are in the <b>Output</b> tab.</small>"
        f"{app._resume_hint_html(rc.ckpt)}"
        "</div>"
    )
    app.result_output.append_display_data(HTML(_err_html))
    app.run_status.value = "Calculation failed."
    app.step_progress.fail(2, str(exc)[:60])
    _calc_log.log_event("calc_error", str(exc)[:200], elapsed_s=round(_elapsed, 2))
