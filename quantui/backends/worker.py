"""
Headless batch worker entrypoint for SLURM jobs.

Invoked from a batch script::

    python -m quantui.backends.worker --request /path/to/staging/request.json

Supports all QuantUI Calculate-tab calc types (see ``CALC_TYPES``).

Checkpoint/resume: ``geometry_opt``, ``frequency`` (banked
finite-difference displacements), ``pes_scan``, ``reorganization_energy``
(one nested checkpoint per optimization leg), plus any ``preopt_before_run``
step ahead of another calc type, open a
:class:`~quantui.checkpoint.Checkpoint` scoped to the job's own folder
(``<job folder>/.checkpoint/``, distinct from the interactive app's
``~/.quantui/checkpoints``) — see :func:`_begin_worker_checkpoint`. A job
killed by OOM or TIMEOUT resumes close to where it died on the next
resubmission instead of restarting from nothing. ``transition_state`` saves
its search after every step and keeps a finished search (see
:func:`_run_transition_state`). ``single_point``/``tddft``/``nmr`` have no
resume (each is one atomic library call, not a chunked loop) beyond the
preopt step ahead of them; ``irc`` restarts by design (see :func:`_run_irc`).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Callable

from .base import (
    CALC_TYPES,
    CalculationRequest,
    CalculationResult,
    is_periodic_request,
)
from .batch_input import SOLVENT_CALC_TYPES
from .registry import JobRegistry, parse_attempt_dir_name
from .worker_payload import (
    freq_result_payload,
    irc_result_payload,
    molecule_from_dict,
    molecule_from_request,
    molecule_to_dict,
    nmr_result_payload,
    optimization_result_payload,
    pes_scan_result_payload,
    reorg_result_payload,
    session_result_payload,
    tddft_result_payload,
    ts_result_payload,
    write_analysis_artifacts,
    write_trajectory_json,
    write_worker_result,
)

logger = logging.getLogger(__name__)

_SUPPORTED_CALC_TYPES = frozenset(CALC_TYPES)

# A solvent on a calc type
# whose runner ignores it must fail the request, never silently run
# gas-phase. These runners thread request.solvent through to PCM
# (session_calc.apply_pcm), matching the app's solvent checkbox
# (app_runflow._SOLVENT_SUPPORTED_CALC_TYPES):
# - single_point: run_in_session.
# - geometry_opt: every optimization step solvated, then the same required
#   solvated single point the app runs on the final geometry.
# - frequency: solvated pre-opt (if requested), reference SCF, PCM Hessian
#   and IR displacements (Raman is skipped in solvent).
# - tddft: solvated pre-opt, ground state, non-equilibrium excitations.
# - reorganization_energy: gas-phase optimizations + solvated single
#   points (documented in reorganization_energy.py).
# - transition_state: solvated search steps and frequency check (as the app).
# - irc: every step of the path solvated.
# nmr and pes_scan stay gas-phase only.
# Defined in batch_input so `quantui submit` and the quantui-batch launcher
# can refuse a solvated request before it is queued.
_SOLVENT_SUPPORTED_CALC_TYPES = SOLVENT_CALC_TYPES


def _write_progress(
    staging_dir: Path, stage: str, message: str, percent: float
) -> None:
    payload = {
        "stage": stage,
        "message": message,
        "percent": percent,
        "timestamp": time.time(),
    }
    (staging_dir / "progress.json").write_text(json.dumps(payload, indent=2))


def _append_log(staging_dir: Path, line: str) -> None:
    log_path = staging_dir / "live.log"
    with open(log_path, "a", encoding="utf-8") as fh:
        fh.write(line.rstrip() + "\n")


def _log_seed_context(request: CalculationRequest, staging_dir: Path) -> None:
    ctx = request.run_context or {}
    seed_label = ctx.get("seed_label")
    if seed_label:
        _append_log(
            staging_dir,
            f"Seed geometry loaded from: {seed_label}",
        )


def _tag_from_stage_label(stage_label: str) -> str:
    """First word of *stage_label*, lowercased — e.g. "PES scan" -> "pes"."""
    return (stage_label.split() or ["run"])[0].lower()


# Job-folder files for a saddle-point retry that a killed job resumes.
_SADDLE_RETRY_START = "saddle_retry_start.json"
# Transition State: the search's path so far, rewritten after
# every step, and the finished search, so a killed job resumes the search
# where it stopped or, once it finished, runs only the frequency check.
_TS_PROGRESS = "ts_search_progress.json"
_TS_SEARCH_DONE = "ts_search_result.json"
_TS_GUESS = "ts_guess.json"
_SADDLE_RETRY_GEOMETRY = "saddle_retry_geometry.json"


def _chain_source_dir(geometry_from: str, staging_dir: Path) -> Path:
    """The --from source folder named by ``run_context["geometry_from"]``.

    Earlier quantui-batch versions stored a bare job name ("water-opt") when it
    was run inside the staging root; from this job's attempt folder that
    name does not exist. For such a relative path, try it beside this job's
    folder (the staging root) when it is not found from here.
    """
    path = Path(geometry_from)
    if path.is_absolute() or (path / "request.json").is_file():
        return path
    beside = _job_state_dir(staging_dir).parent / path
    if (beside / "request.json").is_file():
        return beside
    return path


def _job_state_dir(staging_dir: Path) -> Path:
    """Where state that must outlive one attempt lives: the job folder.

    Each run of ``submit.slurm`` writes into its own
    ``attempt-NN_job<id>/`` folder. A checkpoint or cached pre-opt geometry
    kept there was invisible to the resubmission, which starts in a new
    attempt folder, so checkpoint resume never happened. For an attempt
    folder this returns its job folder; for a legacy staging dir (no
    attempts) the dir itself.
    """
    if (
        parse_attempt_dir_name(staging_dir.name) is not None
        and (staging_dir.parent / "request.json").is_file()
    ):
        return staging_dir.parent
    return staging_dir


def _begin_worker_checkpoint(
    molecule,
    *,
    calc_type: str,
    method: str,
    basis: str,
    staging_dir: Path,
    log_stream,
    extra: tuple = (),
):
    """Open a checkpoint for this job, scoped to its own staging directory.

    Checkpoints live at ``<job folder>/.checkpoint/`` (``_job_state_dir``)
    — inside the job's own folder, not ``~/.quantui/checkpoints`` (the
    interactive app's location) — so a batch job's checkpoint stays
    self-contained, never collides with another job's, and is shared by
    all of the job's attempts.

    Resumability is read from ``resumable_state()`` *before* calling
    ``begin()`` — ``begin()`` rewrites the metadata with a fresh "running"
    status, so reading afterwards would describe the run about to start
    rather than the one that stopped.

    Returns ``(checkpoint, resumable)``. A checkpoint is an optimisation
    for the failure case; nothing here can prevent the calculation from
    starting.
    """
    from quantui.checkpoint import CalcIdentity, Checkpoint

    identity = CalcIdentity.from_molecule(
        molecule, calc_type=calc_type, method=method, basis=basis, extra=extra
    )
    ckpt = Checkpoint(identity, root=_job_state_dir(staging_dir) / ".checkpoint")
    ckpt.attach_log(log_stream)
    resumable = ckpt.resumable_state() is not None
    ckpt.begin()
    return ckpt, resumable


def _maybe_run_preopt(
    request: CalculationRequest,
    molecule,
    staging_dir: Path,
    log_stream,
    *,
    stage_label: str,
    write_preopt_trajectory: bool,
):
    """Optional DFT geometry optimization before the calculation (mirrors ``app._do_run``).

    Used by single point, NMR, frequency, TD-DFT and PES scan.
    """
    options = request.options or {}
    if not options.get("preopt_before_run"):
        return molecule, None

    from quantui.optimizer import DEFAULT_FMAX, FREQ_PREOPT_FMAX, optimize_geometry

    scf_rescue = bool(options.get("scf_rescue", True))
    # Frequencies need a tighter stationary point (same as the app).
    preopt_fmax = FREQ_PREOPT_FMAX if request.calc_type == "frequency" else DEFAULT_FMAX

    # A preopt's *own* starting geometry is fixed (the
    # request's input XYZ, same every attempt), but pes_scan/frequency/
    # tddft's checkpoint identity downstream of it requires exact-geometry
    # match — and two independent optimizer runs of the same molecule land
    # extremely close but are not guaranteed bit-identical (BLAS/OpenMP
    # reduction order can differ run to run, especially across
    # resubmissions that may land on a different node/core count). So the
    # preopt result itself is cached once, next to the request, keyed by
    # calc type (deliberately not shared across frequency/tddft/pes_scan
    # even though their preopts are mathematically the same calculation —
    # that would be the chained-pipeline design this stays scoped short
    # of): any later attempt on the same job loads the fixed geometry
    # instead of re-optimizing, guaranteeing the downstream calc type's own
    # checkpoint identity is byte-identical across attempts (and skips the
    # preopt's own cost on every resubmission besides).
    tag = _tag_from_stage_label(stage_label)
    saved_path = _job_state_dir(staging_dir) / f"preopt_geometry_{tag}.json"
    if saved_path.is_file():
        try:
            from quantui.molecule import Molecule

            data = json.loads(saved_path.read_text(encoding="utf-8"))
            reused = Molecule(
                atoms=list(data["atoms"]),
                coordinates=[list(c) for c in data["coordinates"]],
                charge=int(data.get("charge", molecule.charge)),
                multiplicity=int(data.get("multiplicity", molecule.multiplicity)),
            )
            _append_log(
                staging_dir,
                f"Reusing saved preopt geometry before {stage_label} "
                f"({saved_path.name}) — skipping re-optimization on this attempt.",
            )
            return reused, None
        except (
            Exception
        ) as exc:  # noqa: BLE001 — a bad save is not fatal, just re-preopt
            _append_log(
                staging_dir,
                f"Could not reuse saved preopt geometry ({exc}); re-running preopt.",
            )

    ckpt, resumable = _begin_worker_checkpoint(
        molecule,
        calc_type=f"preopt_for_{tag}",
        method=request.method,
        basis=request.basis,
        staging_dir=staging_dir,
        log_stream=log_stream,
    )
    if resumable:
        _append_log(
            staging_dir,
            f"[checkpoint] Resuming preopt before {stage_label} from a "
            "previous attempt's checkpoint.",
        )

    _append_log(
        staging_dir,
        f"\n── Geometry optimization (before {stage_label}) ──\n"
        f"Force threshold {preopt_fmax} eV/Å",
    )
    _write_progress(
        staging_dir,
        "running",
        f"Optimizing geometry before {stage_label}",
        12.0,
    )
    try:
        pre_opt = optimize_geometry(
            molecule=molecule,
            method=request.method,
            basis=request.basis,
            fmax=preopt_fmax,
            progress_stream=log_stream,
            status_label=f"SLURM pre-opt before {stage_label}",
            scf_rescue=scf_rescue,
            checkpoint=ckpt,
            resume=resumable,
            solvent=request.solvent,
        )
        conv = "converged" if pre_opt.converged else "did NOT fully converge"
        energy = (
            pre_opt.energies_hartree[-1]
            if getattr(pre_opt, "energies_hartree", None)
            else float("nan")
        )
        _append_log(
            staging_dir,
            f"Geometry optimization {conv} in {pre_opt.n_steps} steps.  E = {energy:.8f} Ha",
        )
        # The app runs a required single point on the pre-optimized geometry
        # before every calc type except Single Point (which is itself that
        # single point); if it does not converge, the whole pre-opt is
        # abandoned and the calculation runs at the input geometry. Same
        # here, before the geometry is cached, so a reused cache has passed
        # it (audit HPC-14).
        if request.calc_type != "single_point":
            _run_required_single_point(
                request,
                pre_opt.molecule,
                staging_dir,
                log_stream,
                reason=f"after geometry optimization before {stage_label}",
            )
        if write_preopt_trajectory and getattr(pre_opt, "trajectory", None):
            write_trajectory_json(
                staging_dir,
                pre_opt.trajectory,
                pre_opt.energies_hartree,
                filename="preopt_trajectory.json",
            )
        try:
            saved_path.write_text(
                json.dumps(
                    {
                        "atoms": list(pre_opt.molecule.atoms),
                        "coordinates": [
                            [float(c) for c in row]
                            for row in pre_opt.molecule.coordinates
                        ],
                        "charge": int(pre_opt.molecule.charge),
                        "multiplicity": int(pre_opt.molecule.multiplicity),
                    }
                ),
                encoding="utf-8",
            )
        except (
            Exception
        ) as exc:  # noqa: BLE001 — a missed save just costs a re-preopt later
            _append_log(staging_dir, f"Could not save preopt geometry: {exc}")
        return pre_opt.molecule, pre_opt
    except Exception as exc:  # noqa: BLE001 — match local _do_run best-effort pre-opt
        _append_log(
            staging_dir,
            f"⚠ Geometry optimization failed: {exc}\n"
            "  Proceeding with the input geometry as-is.",
        )
        return molecule, None


# Files people copy out of a job folder get the job name as their stem:
# fixed name -> suffix appended to the job name. Files the
# app reads back (result.json, orbitals.npz, progress.json, live.log) keep
# fixed names. Ingest maps these back via result.json["artifact_names"].
_DESCRIPTIVE_ARTIFACTS = {
    "result.molden": ".molden",
    "trajectory.xyz": "_trajectory.xyz",
}


def _apply_descriptive_names(staging_dir: Path, stem: str) -> dict[str, str]:
    """Rename shareable artifacts to ``<job name><suffix>``; return the map."""
    renamed: dict[str, str] = {}
    for fixed, suffix in _DESCRIPTIVE_ARTIFACTS.items():
        src = staging_dir / fixed
        if not src.exists():
            continue
        dest = staging_dir / f"{stem}{suffix}"
        if dest.exists():
            continue
        src.rename(dest)
        renamed[fixed] = dest.name
    return renamed


def _update_tracked_record(request: CalculationRequest, status: str, **kwargs) -> None:
    """Update the registry record, but only for the SLURM job it tracks.

    A hand-run ``sbatch submit.slurm`` runs under a SLURM job id
    the record has never seen; letting it flip the record's status would
    make the app ingest or report the wrong attempt. Those attempts are
    picked up from disk instead. Outside SLURM (no ``SLURM_JOB_ID``) or
    before the record has a job id, the update goes through as before.
    """
    registry = JobRegistry()
    current_job = os.environ.get("SLURM_JOB_ID")
    if current_job:
        record = registry.load(request.request_id)
        if record is not None and record.slurm_job_id not in (None, current_job):
            logger.info(
                "SLURM job %s is not the tracked attempt (%s); "
                "leaving the registry record unchanged.",
                current_job,
                record.slurm_job_id,
            )
            return
    registry.update_status(request.request_id, status, **kwargs)


def _error_result(
    request: CalculationRequest,
    staging_dir: Path,
    *,
    code: str,
    message: str,
    retryable: bool,
    save_type: str,
    elapsed: float = 0.0,
) -> CalculationResult:
    err = {
        "code": code,
        "user_message": message,
        "technical_message": message,
        "retryable": retryable,
    }
    _update_tracked_record(request, "error", error=err)
    _write_progress(staging_dir, "error", message, 100.0)
    return CalculationResult(
        request_id=request.request_id,
        backend_id="cluster_slurm",
        status="error",
        save_type=save_type,
        result_payload={},
        artifacts={"live_log": str(staging_dir / "live.log")},
        metrics={"elapsed_s": round(elapsed, 3)},
        error=err,
    )


def _ran_at(result: Any, molecule: Any) -> Any:
    """Record on *result* the geometry it was computed at (after any preopt).

    Single point, TD-DFT, NMR and PES scan results do not carry their
    molecule; worker_payload.final_molecule_field reads this so the
    ingested History entry has a structure.
    """
    if getattr(result, "molecule", None) is None:
        try:
            result.calc_molecule = molecule
        except (AttributeError, TypeError):
            pass
    return result


# Fields app.py's "Geometry Opt" branch copies from the required final single
# point onto the optimization result.
_FINAL_SP_FIELDS = (
    "mo_energy_hartree",
    "mo_occ",
    "mo_coeff",
    "pyscf_mol_atom",
    "pyscf_mol_basis",
    "atom_symbols",
    "mulliken_charges",
    "npa_charges",
    "bond_orders",
    "dipole_moment_debye",
    "dipole_vector_debye",
)


def _run_required_single_point(
    request: CalculationRequest,
    molecule,
    staging_dir: Path,
    log_stream,
    *,
    reason: str,
) -> Any:
    """Required single point on an optimized geometry (app.py's
    ``_run_required_final_single_point``): raises if it does not converge."""
    from quantui.session_calc import run_in_session

    _append_log(
        staging_dir,
        f"\n-- Required single-point ({reason}) "
        "on optimized geometry --------------------------------",
    )
    sp_result = run_in_session(
        molecule=molecule,
        method=request.method,
        basis=request.basis,
        progress_stream=log_stream,
        solvent=request.solvent,
        scf_rescue=bool((request.options or {}).get("scf_rescue", True)),
    )
    if not bool(getattr(sp_result, "converged", False)):
        raise RuntimeError("Required post-optimization single-point did not converge.")
    _append_log(staging_dir, "Required single-point converged on optimized geometry.")
    return sp_result


def _run_single_point(
    request: CalculationRequest, staging_dir: Path, log_stream
) -> Any:
    from quantui.session_calc import run_in_session

    molecule = molecule_from_request(request)
    # Honour "geometry optimization before the calculation",
    # as the local run does.
    molecule, _pre_opt = _maybe_run_preopt(
        request,
        molecule,
        staging_dir,
        log_stream,
        stage_label="single point",
        write_preopt_trajectory=False,
    )
    options = request.options or {}
    scf_rescue = bool(options.get("scf_rescue", True))
    _write_progress(staging_dir, "running", "Running single-point SCF", 20.0)
    result = run_in_session(
        molecule=molecule,
        method=request.method,
        basis=request.basis,
        progress_stream=log_stream,
        solvent=request.solvent,
        scf_rescue=scf_rescue,
        stability_check=bool(options.get("stability_check", False)),
        broken_symmetry=options.get("broken_symmetry") or None,
    )
    return _ran_at(result, molecule)


def _run_geometry_opt(
    request: CalculationRequest, staging_dir: Path, log_stream
) -> Any:
    from quantui.optimizer import optimize_geometry

    _log_seed_context(request, staging_dir)
    molecule = molecule_from_request(request)
    options = request.options or {}
    fmax = float(options.get("fmax", 0.05))
    max_steps = int(options.get("max_steps", 200))
    scf_rescue = bool(options.get("scf_rescue", True))
    # 0-based indices held fixed; same option name as the app sends.
    frozen = [int(i) for i in (options.get("frozen_atoms") or [])]
    # Same option name as the app sends (Keep symmetry).
    keep_symmetry = bool(options.get("keep_symmetry", False))
    _write_progress(staging_dir, "running", "Optimizing geometry", 15.0)

    # A job killed by OOM/TIMEOUT can resume close to
    # where it died on the next resubmission instead of restarting from
    # nothing. The request's starting geometry is fixed every attempt (the
    # input XYZ never changes), so unlike pes_scan's own preopt this needs
    # no idempotency wrinkle.
    ckpt, resumable = _begin_worker_checkpoint(
        molecule,
        calc_type="geometry_opt",
        method=request.method,
        basis=request.basis,
        staging_dir=staging_dir,
        log_stream=log_stream,
    )
    if resumable:
        _append_log(
            staging_dir,
            "[checkpoint] Resuming geometry optimization from a previous "
            "attempt's checkpoint.",
        )

    result = optimize_geometry(
        molecule=molecule,
        method=request.method,
        basis=request.basis,
        fmax=fmax,
        steps=max_steps,
        progress_stream=log_stream,
        status_label="SLURM geometry optimization",
        scf_rescue=scf_rescue,
        checkpoint=ckpt,
        resume=resumable,
        solvent=request.solvent,
        frozen_atoms=frozen,
        keep_symmetry=keep_symmetry,
    )

    # Mirror app.py's interactive "Geometry Opt": a required single point
    # (solvated when the optimization was) on the final geometry always
    # follows, and supplies the final energy, orbitals, populations and
    # dipole — exactly as the app's _run_required_final_single_point, with
    # or without a solvent (audit HPC-14).
    _write_progress(staging_dir, "running", "Running required single point", 90.0)
    sp_result = _run_required_single_point(
        request,
        result.molecule,
        staging_dir,
        log_stream,
        reason="after geometry optimisation",
    )
    # ``energy_hartree`` is a read-only property derived from
    # ``energies_hartree[-1]`` (there is no ``homo_lumo_gap_ev`` field on
    # ``OptimizationResult`` either) — updating the last trajectory
    # energy is how app.py's interactive path folds the result in too, so
    # both surfaces agree on what "the" final energy is.
    sp_energy = getattr(sp_result, "energy_hartree", None)
    if (
        isinstance(getattr(result, "energies_hartree", None), list)
        and result.energies_hartree
        and isinstance(sp_energy, (int, float))
    ):
        result.energies_hartree[-1] = float(sp_energy)
    result.converged = bool(result.converged) and bool(sp_result.converged)
    # Same fields, same fallbacks as app.py's Geometry Opt branch.
    for field in _FINAL_SP_FIELDS:
        try:
            setattr(
                result, field, getattr(sp_result, field, getattr(result, field, None))
            )
        except (AttributeError, TypeError):
            pass

    return result


def _run_frequency(
    request: CalculationRequest, staging_dir: Path, log_stream
) -> tuple[Any, Any]:
    """Frequency job; ``options["symmetry_number"]`` overrides thermo sigma.

    The override (audit SCF-4) is checked before any compute, so a bad value
    fails the job at once, and applied to whichever result is kept (the
    first run or the saddle-point retry).
    """
    from quantui.freq_calc import apply_symmetry_number, normalize_symmetry_number

    sigma = normalize_symmetry_number((request.options or {}).get("symmetry_number"))
    result, molecule = _run_frequency_body(request, staging_dir, log_stream)
    if sigma is not None and getattr(result, "thermo", None) is not None:
        result.thermo = apply_symmetry_number(result.thermo, sigma)
        _append_log(
            staging_dir,
            f"Thermochemistry uses the rotational symmetry number σ = {sigma} "
            "given in the request (symmetry_number option), not the detected "
            f"σ = {result.thermo.symmetry_number_detected}.",
        )
    return result, molecule


def _run_frequency_body(
    request: CalculationRequest, staging_dir: Path, log_stream
) -> tuple[Any, Any]:
    from quantui.freq_calc import (
        announce_saddle_retry,
        displace_off_saddle,
        run_freq_calc,
        saddle_retry_usable,
    )

    _log_seed_context(request, staging_dir)
    molecule = molecule_from_request(request)
    molecule, _pre_opt = _maybe_run_preopt(
        request,
        molecule,
        staging_dir,
        log_stream,
        stage_label="frequency analysis",
        write_preopt_trajectory=True,
    )
    options = request.options or {}
    scf_rescue = bool(options.get("scf_rescue", True))

    # A pre-opt can stop on a rotor saddle point; the frequencies are
    # then retried once from a displaced geometry. Only after a pre-opt that
    # succeeded (it saves its geometry in the job folder; a failed one falls
    # back to the user's geometry, which may be a saddle on purpose).
    state_dir = _job_state_dir(staging_dir)
    preopt_ok = (
        bool(options.get("preopt_before_run"))
        and (
            state_dir
            / f"preopt_geometry_{_tag_from_stage_label('frequency analysis')}.json"
        ).is_file()
    )
    retry_start_path = state_dir / _SADDLE_RETRY_START
    if preopt_ok and retry_start_path.is_file():
        start = json.loads(retry_start_path.read_text(encoding="utf-8"))
        _append_log(
            staging_dir,
            "Resuming the saddle-point retry an earlier attempt started (its "
            "first frequency run found imaginary modes "
            + ", ".join(f"{abs(f):.1f}i" for f in start["followed_cm1"])
            + " cm⁻¹).",
        )
        opt, result = _run_saddle_retry_resumable(
            request,
            molecule_from_dict(start["displaced"]),
            list(start["followed_cm1"]),
            start.get("first_energy_hartree"),
            staging_dir,
            log_stream,
            scf_rescue,
        )
        _write_retry_trajectory(staging_dir, _pre_opt, opt)
        return result, opt.molecule

    _write_progress(staging_dir, "running", "Running frequency analysis", 15.0)

    # This is the calc type where a kill costs the most: a killed
    # frequency job used to discard the entire 6N-displacement Hessian
    # computation on every resubmission, unlike geometry_opt/pes_scan
    # on the same batch path. Resume diffs a *set* of already-banked
    # displacement ids, not a prefix — see freq_calc.py and
    # freq_ir_workers.py/freq_raman_workers.py for why that matters under
    # the QUANTUI_FREQ_PARALLEL opt-in.
    ckpt, resumable = _begin_worker_checkpoint(
        molecule,
        calc_type="frequency",
        method=request.method,
        basis=request.basis,
        staging_dir=staging_dir,
        log_stream=log_stream,
    )
    if resumable:
        _append_log(
            staging_dir,
            "[checkpoint] Resuming frequency analysis — some "
            "finite-difference displacement SCFs are already banked from a "
            "previous attempt.",
        )

    result = run_freq_calc(
        molecule=molecule,
        method=request.method,
        basis=request.basis,
        progress_stream=log_stream,
        scf_rescue=scf_rescue,
        checkpoint=ckpt,
        resume=resumable,
        solvent=request.solvent,
    )
    if preopt_ok:
        start = displace_off_saddle(molecule, result)
        if start is not None:
            displaced, followed = start
            announce_saddle_retry(followed, log_stream)
            # Recorded before the retry starts: a killed job resumes the
            # retry instead of redoing the first frequency run.
            _write_json(
                retry_start_path,
                {
                    "displaced": molecule_to_dict(displaced),
                    "followed_cm1": followed,
                    "first_energy_hartree": float(result.energy_hartree),
                },
            )
            try:
                opt, new = _run_saddle_retry_resumable(
                    request,
                    displaced,
                    followed,
                    float(result.energy_hartree),
                    staging_dir,
                    log_stream,
                    scf_rescue,
                )
            except Exception as exc:  # noqa: BLE001 — the first result is complete
                retry_start_path.unlink(missing_ok=True)
                _append_log(
                    staging_dir,
                    f"⚠ The saddle-point retry failed ({exc}); keeping the "
                    "first frequency result, imaginary mode(s) included.",
                )
                return result, molecule
            if saddle_retry_usable(new):
                _write_retry_trajectory(staging_dir, _pre_opt, opt)
                return new, opt.molecule
            _append_log(staging_dir, "Keeping the first frequency result.")
    return result, molecule


def _write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data), encoding="utf-8")


def _run_saddle_retry_resumable(
    request: CalculationRequest,
    displaced,
    followed: list,
    first_energy: float | None,
    staging_dir: Path,
    log_stream,
    scf_rescue: bool,
):
    """``freq_calc.run_saddle_retry`` with the batch job's resume points.

    The re-optimization is checkpointed, and its final geometry is saved in
    the job folder once it finishes, so a later attempt goes straight to
    the frequency run, whose checkpoint is keyed by that exact geometry.
    """
    from quantui.freq_calc import run_saddle_retry

    state_dir = _job_state_dir(staging_dir)
    done_path = state_dir / _SADDLE_RETRY_GEOMETRY
    optimized = None
    if done_path.is_file():
        data = json.loads(done_path.read_text(encoding="utf-8"))
        from types import SimpleNamespace

        optimized = SimpleNamespace(
            molecule=molecule_from_dict(data["molecule"]),
            n_steps=int(data.get("n_steps", 0)),
            converged=bool(data.get("converged", True)),
        )
        _append_log(
            staging_dir,
            "Reusing the saddle-point re-optimization a previous attempt finished.",
        )
    opt_ckpt, opt_resume = _begin_worker_checkpoint(
        displaced,
        calc_type="saddle_retry_opt",
        method=request.method,
        basis=request.basis,
        staging_dir=staging_dir,
        log_stream=log_stream,
    )

    def _record(opt) -> None:
        _write_json(
            done_path,
            {
                "molecule": molecule_to_dict(opt.molecule),
                "n_steps": int(opt.n_steps),
                "converged": bool(opt.converged),
            },
        )

    def _freq_checkpoint(mol):
        return _begin_worker_checkpoint(
            mol,
            calc_type="frequency",
            method=request.method,
            basis=request.basis,
            staging_dir=staging_dir,
            log_stream=log_stream,
        )

    _write_progress(staging_dir, "running", "Re-optimizing off a saddle point", 80.0)
    return run_saddle_retry(
        displaced,
        followed,
        method=request.method,
        basis=request.basis,
        first_energy_hartree=first_energy,
        solvent=request.solvent,
        scf_rescue=scf_rescue,
        progress_stream=log_stream,
        opt_checkpoint=opt_ckpt,
        opt_resume=opt_resume,
        optimized=optimized,
        on_optimized=_record,
        freq_checkpoint_factory=_freq_checkpoint,
    )


def _write_retry_trajectory(staging_dir: Path, pre_opt, retry_opt) -> None:
    """preopt_trajectory.json ending at the geometry the frequencies used."""
    from quantui.optimizer import OptimizationResult, join_optimizations

    traj = join_optimizations(pre_opt, retry_opt) if pre_opt is not None else retry_opt
    if isinstance(traj, OptimizationResult) and traj.trajectory:
        write_trajectory_json(
            staging_dir,
            traj.trajectory,
            traj.energies_hartree,
            filename="preopt_trajectory.json",
        )


def _run_tddft(request: CalculationRequest, staging_dir: Path, log_stream) -> Any:
    from quantui.tddft_calc import run_tddft_calc

    _log_seed_context(request, staging_dir)
    molecule = molecule_from_request(request)
    molecule, _pre_opt = _maybe_run_preopt(
        request,
        molecule,
        staging_dir,
        log_stream,
        stage_label="UV-Vis (TD-DFT)",
        write_preopt_trajectory=False,
    )
    options = request.options or {}
    nstates = int(options.get("nstates", 10))
    scf_rescue = bool(options.get("scf_rescue", True))
    _write_progress(staging_dir, "running", "Running TD-DFT excited states", 15.0)
    result = run_tddft_calc(
        molecule=molecule,
        method=request.method,
        basis=request.basis,
        nstates=nstates,
        progress_stream=log_stream,
        scf_rescue=scf_rescue,
        solvent=request.solvent,
    )
    return _ran_at(result, molecule)


def _run_nmr(request: CalculationRequest, staging_dir: Path, log_stream) -> Any:
    from quantui.nmr_calc import run_nmr_calc

    _log_seed_context(request, staging_dir)
    molecule = molecule_from_request(request)
    molecule, _pre_opt = _maybe_run_preopt(
        request,
        molecule,
        staging_dir,
        log_stream,
        stage_label="NMR shielding",
        write_preopt_trajectory=False,
    )
    options = request.options or {}
    scf_rescue = bool(options.get("scf_rescue", True))
    _write_progress(staging_dir, "running", "Running NMR shielding (GIAO)", 15.0)
    result = run_nmr_calc(
        molecule=molecule,
        method=request.method,
        basis=request.basis,
        progress_stream=log_stream,
        scf_rescue=scf_rescue,
        j_couplings=bool(options.get("j_couplings", False)),
    )
    return _ran_at(result, molecule)


def _run_pes_scan(request: CalculationRequest, staging_dir: Path, log_stream) -> Any:
    from quantui.pes_scan import run_pes_scan

    _log_seed_context(request, staging_dir)
    molecule = molecule_from_request(request)
    options = request.options or {}
    if options.get("scan2_type"):
        return _run_pes_scan_2d(request, staging_dir, log_stream, molecule)
    scan_type = str(options.get("scan_type", "bond"))
    atom_indices = list(options.get("atom_indices") or [0, 1])
    _write_progress(staging_dir, "running", "Running PES scan", 10.0)
    molecule, _pre_opt = _maybe_run_preopt(
        request,
        molecule,
        staging_dir,
        log_stream,
        stage_label="PES scan",
        write_preopt_trajectory=False,
    )

    # Most of a pes_scan's cost is its N independent scan
    # points; a killed run at, say, point 20 of 25 now only has 5 left to
    # redo on resubmission, instead of all 25.
    ckpt, resumable = _begin_worker_checkpoint(
        molecule,
        calc_type="pes_scan",
        method=request.method,
        basis=request.basis,
        staging_dir=staging_dir,
        log_stream=log_stream,
        # calc_type="pes_scan" alone can't tell a bond scan
        # apart from an angle scan of atoms 2,3,4, so two different scan
        # configurations of the same molecule/method/basis used to collide
        # on the same resume_key.
        extra=(scan_type, *(str(i) for i in atom_indices)),
    )
    if resumable:
        n_points = len(ckpt.completed_points())
        _append_log(
            staging_dir,
            "[checkpoint] Resuming PES scan from a previous attempt's "
            f"checkpoint ({n_points} point(s) already computed).",
        )

    result = run_pes_scan(
        molecule=molecule,
        method=request.method,
        basis=request.basis,
        scan_type=scan_type,
        atom_indices=atom_indices,
        start=float(options.get("start", 0.5)),
        stop=float(options.get("stop", 2.0)),
        steps=int(options.get("steps", 10)),
        grid=str(options.get("grid", "linear")),
        fmax=float(options.get("fmax", 0.05)),
        max_opt_steps=int(options.get("max_opt_steps", 100)),
        progress_stream=log_stream,
        scf_rescue=bool(options.get("scf_rescue", True)),
        checkpoint=ckpt,
        resume=resumable,
    )
    return _ran_at(result, molecule)


def _run_pes_scan_2d(
    request: CalculationRequest, staging_dir: Path, log_stream, molecule
) -> Any:
    """2-D relaxed scan (a ``pes_scan`` request with ``scan2_*`` options)."""
    from quantui.pes_scan_2d import run_pes_scan_2d, scan_axes_from_options

    options = request.options or {}
    axis1, axis2 = scan_axes_from_options(options)
    _write_progress(staging_dir, "running", "Running 2-D PES scan", 10.0)
    molecule, _pre_opt = _maybe_run_preopt(
        request,
        molecule,
        staging_dir,
        log_stream,
        stage_label="PES scan",
        write_preopt_trajectory=False,
    )
    # Both coordinates (and their ranges) identify the scan: a different grid
    # must never pick up these points.
    ckpt, resumable = _begin_worker_checkpoint(
        molecule,
        calc_type="pes_scan",
        method=request.method,
        basis=request.basis,
        staging_dir=staging_dir,
        log_stream=log_stream,
        extra=(
            "2d",
            json.dumps([axis1.to_dict(), axis2.to_dict()], sort_keys=True),
        ),
    )
    if resumable:
        n_points = len(ckpt.completed_points())
        _append_log(
            staging_dir,
            "[checkpoint] Resuming 2-D PES scan from a previous attempt's "
            f"checkpoint ({n_points} point(s) already computed).",
        )
    result = run_pes_scan_2d(
        molecule=molecule,
        method=request.method,
        basis=request.basis,
        axis1=axis1,
        axis2=axis2,
        fmax=float(options.get("fmax", 0.05)),
        max_opt_steps=int(options.get("max_opt_steps", 100)),
        progress_stream=log_stream,
        scf_rescue=bool(options.get("scf_rescue", True)),
        checkpoint=ckpt,
        resume=resumable,
    )
    return _ran_at(result, molecule)


def _run_reorganization_energy(
    request: CalculationRequest, staging_dir: Path, log_stream
) -> Any:
    from quantui.reorganization_energy import run_reorganization_energy

    molecule = molecule_from_request(request)
    options = request.options or {}
    mode = str(options.get("mode", "both"))
    _write_progress(staging_dir, "running", "Computing reorganization energy", 10.0)

    # 2-3 independent geometry optimizations (neutral + one per ion channel)
    # — a TIMEOUT used to throw all of them away. The whole-run checkpoint
    # holds nothing itself; run_reorganization_energy() nests one checkpoint
    # per leg under it (Checkpoint.sub), and resumable_state() sees progress
    # in any leg. Mode and solvent go into the identity so a rerun with a
    # different channel set or solvation never picks up the wrong legs.
    ckpt, resumable = _begin_worker_checkpoint(
        molecule,
        calc_type="reorganization_energy",
        method=request.method,
        basis=request.basis,
        staging_dir=staging_dir,
        log_stream=log_stream,
        extra=(f"mode={mode}", f"solvent={request.solvent or ''}"),
    )
    if resumable:
        _append_log(
            staging_dir,
            "[checkpoint] Resuming reorganization energy — continuing each "
            "geometry optimization (neutral / ion legs) from a previous "
            "attempt's checkpoint.",
        )

    return run_reorganization_energy(
        molecule=molecule,
        mode=mode,
        method=request.method,
        basis=request.basis,
        fmax=float(options.get("fmax", 0.05)),
        steps=int(options.get("max_steps", 200)),
        progress_stream=log_stream,
        solvent=request.solvent,
        checkpoint=ckpt,
        resume=resumable,
        scf_rescue=bool(options.get("scf_rescue", True)),
    )


def _ts_state_key(request: CalculationRequest) -> dict[str, Any]:
    """What a saved search must match to be resumed (the same calculation).

    A search started from reactant + product (TS.4) also records the
    product and the image count, which decide where it starts.
    """
    key: dict[str, Any] = {
        "atoms": [str(a) for a in (request.molecule.get("atoms") or [])],
        "method": request.method,
        "basis": request.basis,
        "charge": int(request.charge),
        "multiplicity": int(request.multiplicity),
        "solvent": request.solvent,
    }
    product = (request.options or {}).get("product")
    if product:
        key["product"] = [
            [float(v) for v in row]
            for row in (product.get("coords") or product.get("coordinates") or [])
        ]
        key["n_images"] = _ts_n_images(request)
    return key


def _ts_n_images(request: CalculationRequest) -> int:
    from quantui.ts_guess import DEFAULT_N_IMAGES

    return int((request.options or {}).get("n_images", DEFAULT_N_IMAGES))


def _ts_product_from_request(request: CalculationRequest, reactant: Any) -> Any:
    """``options["product"]`` as a Molecule, or None for a plain search.

    Charge and multiplicity default to the reactant's, as for a product
    pasted in the app; the guess builder refuses a mismatch.
    """
    data = (request.options or {}).get("product")
    if not data:
        return None
    if not isinstance(data, dict):
        raise ValueError(
            "options.product must be a molecule: {'atoms': [...], 'coords': [...]}"
        )
    data = dict(data)
    data.setdefault("charge", reactant.charge)
    data.setdefault("multiplicity", reactant.multiplicity)
    return molecule_from_dict(data)


def _ts_guess_start(
    request: CalculationRequest,
    reactant: Any,
    product: Any,
    staging_dir: Path,
    log_stream,
    key: dict[str, Any],
    scf_rescue: bool,
) -> tuple[list, dict[str, Any]]:
    """Starting geometry and ``ts_guess`` block for a reactant + product job.

    The guess (an IDPP path and one single point per image) is saved in the
    job folder, so an attempt killed before the search's first step does
    not rebuild it.
    """
    from quantui.ts_guess import build_ts_guess, check_search_possible

    path = _job_state_dir(staging_dir) / _TS_GUESS
    saved = _read_ts_state(path, key)
    if saved is not None:
        _append_log(
            staging_dir,
            "[checkpoint] Using the transition-state guess built from reactant "
            "+ product in an earlier attempt.",
        )
        return saved["guess"], saved["spectra"]
    check_search_possible(request.method)
    _write_progress(
        staging_dir,
        "running",
        "Building a transition-state guess from reactant + product",
        5.0,
    )
    guess = build_ts_guess(
        reactant,
        product,
        request.method,
        request.basis,
        n_images=_ts_n_images(request),
        solvent=request.solvent,
        scf_rescue=scf_rescue,
        progress_stream=log_stream,
    )
    coords = [[float(v) for v in row] for row in guess.guess.coordinates]
    spectra = guess.to_spectra()
    _write_json_atomic(path, {"key": key, "guess": coords, "spectra": spectra})
    return coords, spectra


def _read_ts_state(path: Path, key: dict[str, Any]) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or data.get("key") != key:
        return None
    return data


def _write_json_atomic(path: Path, data: dict) -> None:
    """Write *path* whole or not at all (a job can be killed mid-write)."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data), encoding="utf-8")
    os.replace(tmp, path)


def _run_transition_state(
    request: CalculationRequest, staging_dir: Path, log_stream
) -> Any:
    """Sella saddle-point search, then the frequency check.

    Same calculation as the app's Transition State (``run_ts_search``). A
    killed job resumes: the search restarts from its last saved step (Sella
    rebuilds its starting Hessian there, so the path is not bit-identical to
    an uninterrupted one), a finished search is never redone, and the
    frequency check keeps its finished displacements.
    """
    from quantui.molecule import Molecule
    from quantui.ts_search import (
        DEFAULT_TS_FMAX,
        DEFAULT_TS_STEPS,
        TSResult,
        apply_frequency_check,
        run_ts_search,
    )

    _log_seed_context(request, staging_dir)
    molecule = molecule_from_request(request)
    options = request.options or {}
    fmax = float(options.get("fmax", DEFAULT_TS_FMAX))
    max_steps = int(options.get("max_steps", DEFAULT_TS_STEPS))
    scf_rescue = bool(options.get("scf_rescue", True))
    state_dir = _job_state_dir(staging_dir)
    progress_path = state_dir / _TS_PROGRESS
    done_path = state_dir / _TS_SEARCH_DONE
    key = _ts_state_key(request)
    # Reactant + product (TS.4): the search starts from the highest image
    # of an interpolated path instead of the request's geometry.
    product = _ts_product_from_request(request, molecule)
    guess_spectra: dict[str, Any] | None = None
    if product is not None:
        saved_guess = _read_ts_state(state_dir / _TS_GUESS, key)
        if saved_guess is not None:
            guess_spectra = saved_guess["spectra"]

    def _mol(coords: list) -> Molecule:
        return Molecule(
            list(molecule.atoms),
            coords,
            charge=molecule.charge,
            multiplicity=molecule.multiplicity,
            validate_spin=False,
        )

    done = _read_ts_state(done_path, key)
    if done is not None:
        _append_log(
            staging_dir,
            "[checkpoint] The transition-state search finished in an earlier "
            "attempt; running only the frequency check.",
        )
        frames = [_mol(c) for c in done["trajectory"]]
        result = TSResult(
            formula=molecule.get_formula(),
            method=request.method,
            basis=request.basis,
            molecule=frames[-1],
            energy_hartree=float(done["energies"][-1]),
            converged=bool(done["search_converged"]),
            search_converged=bool(done["search_converged"]),
            n_steps=len(frames) - 1,
            trajectory=frames,
            energies_hartree=[float(e) for e in done["energies"]],
            verdict=str(done.get("verdict", "")),
            solvent=done.get("solvent"),
        )
    else:
        prior = _read_ts_state(progress_path, key)
        coords: list = []
        energies: list = []
        if prior is not None and prior.get("trajectory"):
            coords = [list(map(list, c)) for c in prior["trajectory"]]
            energies = [float(e) for e in prior["energies"]]
            molecule = _mol(coords[-1])
            _append_log(
                staging_dir,
                f"[checkpoint] Resuming the transition-state search at step "
                f"{len(energies) - 1} from an earlier attempt.",
            )
        resumed = bool(coords)
        if product is not None and not resumed:
            guess_coords, guess_spectra = _ts_guess_start(
                request, molecule, product, staging_dir, log_stream, key, scf_rescue
            )
            molecule = _mol(guess_coords)
        remaining = max(max_steps - max(len(energies) - 1, 0), 0)
        skip_start = [resumed]  # a resumed search re-records the saved last step

        def _on_step(mol: Any, energy: float) -> None:
            if skip_start[0]:
                skip_start[0] = False
                return
            coords.append([[float(v) for v in row] for row in mol.coordinates])
            energies.append(float(energy))
            _write_json_atomic(
                progress_path,
                {"key": key, "trajectory": coords, "energies": energies},
            )
            pct = 15.0 + 45.0 * min(len(energies) / max(max_steps, 1), 1.0)
            _write_progress(
                staging_dir,
                "running",
                f"Transition-state search, step {len(energies) - 1}",
                pct,
            )

        _write_progress(
            staging_dir, "running", "Searching for a transition state", 15.0
        )
        result = run_ts_search(
            molecule,
            request.method,
            request.basis,
            fmax=fmax,
            steps=remaining,
            progress_stream=log_stream,
            solvent=request.solvent,
            scf_rescue=scf_rescue,
            check_frequencies=False,
            on_step=_on_step,
        )
        if resumed:
            result.trajectory = [_mol(c) for c in coords]
            result.energies_hartree = list(energies)
            result.n_steps = len(energies) - 1
        _write_json_atomic(
            done_path,
            {
                "key": key,
                "trajectory": [
                    [[float(v) for v in row] for row in m.coordinates]
                    for m in result.trajectory
                ],
                "energies": [float(e) for e in result.energies_hartree],
                "search_converged": bool(result.search_converged),
                "verdict": result.verdict,
                "solvent": result.solvent,
            },
        )
        progress_path.unlink(missing_ok=True)

    _write_progress(
        staging_dir, "running", "Frequency check at the final geometry", 60.0
    )
    ckpt, resumable = _begin_worker_checkpoint(
        result.molecule,
        calc_type="transition_state",
        method=request.method,
        basis=request.basis,
        staging_dir=staging_dir,
        log_stream=log_stream,
        extra=("frequency_check",),
    )
    if resumable:
        _append_log(
            staging_dir,
            "[checkpoint] Resuming the frequency check: some displacement SCFs "
            "are already banked from an earlier attempt.",
        )
    apply_frequency_check(
        result,
        progress_stream=log_stream,
        scf_rescue=scf_rescue,
        solvent=request.solvent,
        checkpoint=ckpt,
        resume=resumable,
    )
    if guess_spectra is not None:
        # The payload saves it as spectra["ts_guess"], the block the app
        # saves for the same run (result card row, PES-panel profile).
        result.guess = guess_spectra
    return result


def _run_irc(request: CalculationRequest, staging_dir: Path, log_stream) -> Any:
    """IRC both ways from the request's geometry, a transition state.

    Usually chained with ``--from`` a Transition State job. There is no
    resume: each direction starts from a Hessian at the transition state,
    and the whole path is a few dozen gradients each way.
    """
    from quantui.irc import DEFAULT_IRC_DX, DEFAULT_IRC_FMAX, DEFAULT_IRC_STEPS, run_irc

    _log_seed_context(request, staging_dir)
    molecule = molecule_from_request(request)
    options = request.options or {}
    max_steps = int(options.get("max_steps", DEFAULT_IRC_STEPS))
    n_done = {"forward": 0, "reverse": 0}

    def _on_step(direction: str, _mol: Any, _energy: float) -> None:
        n_done[direction] += 1
        share = min(sum(n_done.values()) / max(2 * max_steps, 1), 1.0)
        _write_progress(
            staging_dir,
            "running",
            f"IRC, {direction} direction, step {n_done[direction] - 1}",
            10.0 + 85.0 * share,
        )

    _write_progress(staging_dir, "running", "Following the reaction path", 10.0)
    return run_irc(
        molecule,
        request.method,
        request.basis,
        dx=float(options.get("dx", DEFAULT_IRC_DX)),
        steps=max_steps,
        fmax=float(options.get("fmax", DEFAULT_IRC_FMAX)),
        progress_stream=log_stream,
        solvent=request.solvent,
        scf_rescue=bool(options.get("scf_rescue", True)),
        on_step=_on_step,
    )


def _build_payload(
    calc_type: str, outcome: Any, staging_dir: Path, request: CalculationRequest
) -> dict[str, Any]:
    if calc_type == "single_point":
        payload = session_result_payload(outcome)
        write_analysis_artifacts(
            staging_dir,
            calc_type,
            outcome,
            charge=request.charge,
            multiplicity=request.multiplicity,
        )
        return payload
    if calc_type == "geometry_opt":
        traj_file = write_trajectory_json(
            staging_dir,
            outcome.trajectory,
            outcome.energies_hartree,
        )
        write_analysis_artifacts(
            staging_dir,
            calc_type,
            outcome,
            charge=request.charge,
            multiplicity=request.multiplicity,
            trajectory=outcome.trajectory,
            energies=outcome.energies_hartree,
        )
        return optimization_result_payload(outcome, trajectory_file=traj_file)
    if calc_type == "transition_state":
        traj_file = write_trajectory_json(
            staging_dir,
            outcome.trajectory,
            outcome.energies_hartree,
        )
        write_analysis_artifacts(
            staging_dir,
            calc_type,
            outcome,
            charge=request.charge,
            multiplicity=request.multiplicity,
            trajectory=outcome.trajectory,
            energies=outcome.energies_hartree,
        )
        return ts_result_payload(outcome, trajectory_file=traj_file)
    if calc_type == "irc":
        traj_file = write_trajectory_json(
            staging_dir,
            outcome.trajectory,
            outcome.energies_hartree,
        )
        write_analysis_artifacts(
            staging_dir,
            calc_type,
            outcome,
            charge=request.charge,
            multiplicity=request.multiplicity,
            trajectory=outcome.trajectory,
            energies=outcome.energies_hartree,
        )
        return irc_result_payload(outcome, trajectory_file=traj_file)
    if calc_type == "frequency":
        result, molecule = outcome
        write_analysis_artifacts(
            staging_dir,
            calc_type,
            result,
            charge=molecule.charge,
            multiplicity=molecule.multiplicity,
        )
        return freq_result_payload(result, molecule)
    if calc_type == "tddft":
        write_analysis_artifacts(
            staging_dir,
            calc_type,
            outcome,
            charge=request.charge,
            multiplicity=request.multiplicity,
        )
        return tddft_result_payload(outcome)
    if calc_type == "nmr":
        return nmr_result_payload(outcome)
    if calc_type == "pes_scan":
        traj_file = write_trajectory_json(
            staging_dir,
            outcome.coordinates_list,
            outcome.energies_hartree,
        )
        write_analysis_artifacts(
            staging_dir,
            calc_type,
            outcome,
            charge=request.charge,
            multiplicity=request.multiplicity,
            trajectory=outcome.coordinates_list,
            energies=outcome.energies_hartree,
        )
        return pes_scan_result_payload(outcome, trajectory_file=traj_file)
    if calc_type == "reorganization_energy":
        return reorg_result_payload(outcome)
    raise ValueError(f"unsupported calc_type {calc_type!r}")


def _run_periodic_request(
    request: CalculationRequest, staging_dir: Path
) -> CalculationResult:
    """Run a crystal request with Quantum ESPRESSO (QE.9).

    pw.x runs in ``<attempt>/qe`` with one MPI process per allocated core
    (``SLURM_CPUS_PER_TASK``) unless the request sets ``mpi_procs``; its
    scratch (wavefunctions, charge density) is deleted at the end. The
    attempt's ``result.json`` is the ``quantui.periodic/1`` payload, plus
    ``basis`` (the pseudopotential family) and the worker's own fields, so
    ``quantui results`` and the app's ingest read it like any job.
    """
    from quantui.backends.periodic_batch import PERIODIC_OPTION_KEYS
    from quantui.engines import EngineRequest
    from quantui.engines.qe_engine import QEEngine
    from quantui.periodic.workflow import default_mpi_procs

    calc_type = request.calc_type
    options = {k: v for k, v in request.options.items() if k in PERIODIC_OPTION_KEYS}
    options["workdir"] = str(staging_dir / "qe")
    options["keep_scratch"] = False
    options.setdefault("mpi_procs", default_mpi_procs())
    _append_log(
        staging_dir,
        f"Quantum ESPRESSO: {calc_type}, {options['mpi_procs']} MPI process(es)",
    )
    t0 = time.perf_counter()
    try:
        with open(staging_dir / "live.log", "a", encoding="utf-8") as log_stream:
            engine_request = EngineRequest(
                request_id=request.request_id,
                calc_type=calc_type,
                method=request.method,
                basis=request.basis,
                charge=request.charge,
                multiplicity=request.multiplicity,
                molecule=request.molecule,
                options=options,
                progress_stream=log_stream,
            )
            result: Any = QEEngine().run(engine_request).native_result
            if result is None:  # pragma: no cover - the engine always sets it
                raise RuntimeError("Quantum ESPRESSO returned no result")
    except Exception as exc:  # noqa: BLE001 — worker boundary
        elapsed = time.perf_counter() - t0
        msg = getattr(exc, "user_message", "") or str(exc) or type(exc).__name__
        _append_log(staging_dir, traceback.format_exc().rstrip())
        _append_log(staging_dir, msg)
        unavailable = getattr(exc, "code", "") == "ENGINE_UNAVAILABLE"
        return _error_result(
            request,
            staging_dir,
            code="ENGINE_UNAVAILABLE" if unavailable else "EXECUTION_FAILED",
            message=msg,
            retryable=not unavailable,
            save_type=calc_type,
            elapsed=elapsed,
        )
    elapsed = time.perf_counter() - t0
    payload = result.to_dict()
    payload["basis"] = result.pseudo_family
    payload["homo_lumo_gap_ev"] = result.gap_ev
    payload["elapsed_s"] = round(elapsed, 3)
    warnings = list(result.warnings)
    if not result.converged:
        warnings.append("Calculation did not fully converge")
    payload["warnings"] = warnings
    write_worker_result(staging_dir, payload)
    _update_tracked_record(request, "success", result_dir=str(staging_dir))
    _write_progress(staging_dir, "finalizing", "Calculation complete", 100.0)
    return CalculationResult(
        request_id=request.request_id,
        backend_id="cluster_slurm",
        status="success",
        save_type=calc_type,
        result_payload=payload,
        artifacts={
            "live_log": str(staging_dir / "live.log"),
            "result_json": str(staging_dir / "result.json"),
            "qe_dir": str(staging_dir / "qe"),
        },
        metrics={"elapsed_s": round(elapsed, 3)},
        warnings=warnings,
        error=None,
    )


def run_worker_request(
    request_path: Path, attempt_dir: Path | None = None
) -> CalculationResult:
    """Run one batch request.

    Outputs go to *attempt_dir* (one dir per run of
    ``submit.slurm``), or, for legacy staging dirs, next to ``request.json``.
    """
    data = json.loads(request_path.read_text(encoding="utf-8"))
    request = CalculationRequest.from_dict(data)
    staging_dir = attempt_dir if attempt_dir is not None else request_path.parent
    calc_type = request.calc_type

    _append_log(staging_dir, f"Worker starting for {request.request_id} ({calc_type})")
    _write_progress(staging_dir, "running", "Starting calculation", 5.0)

    if is_periodic_request(request):
        # A crystal: Quantum ESPRESSO, not PySCF (QE.9).
        return _run_periodic_request(request, staging_dir)

    # quantui-batch --from: take the starting geometry from another job's
    # result now, at run time; that job may still have been queued when this
    # one was submitted (see batch_chain).
    geometry_from = (request.run_context or {}).get("geometry_from")
    if geometry_from:
        from .batch_chain import final_geometry

        try:
            geo = final_geometry(_chain_source_dir(geometry_from, staging_dir))
            if list(geo["atoms"]) != list(request.molecule.get("atoms") or []):
                raise ValueError(
                    "its atoms differ from this job's; the job folder was changed"
                )
        except ValueError as exc:
            msg = f"Could not take the starting geometry from {geometry_from}: {exc}"
            _append_log(staging_dir, msg)
            return _error_result(
                request,
                staging_dir,
                code="EXECUTION_FAILED",
                message=msg,
                retryable=False,
                save_type=calc_type,
            )
        request.molecule = {
            **request.molecule,
            "coords": [[float(c) for c in row] for row in geo["coords"]],
        }
        _append_log(
            staging_dir, f"Starting geometry: final geometry of {geo['source']}"
        )

    if calc_type not in _SUPPORTED_CALC_TYPES:
        msg = (
            f"Batch worker does not yet support calc_type={calc_type!r}. "
            f"Supported: {', '.join(sorted(_SUPPORTED_CALC_TYPES))}."
        )
        _append_log(staging_dir, msg)
        return _error_result(
            request,
            staging_dir,
            code="UNSUPPORTED_CAPABILITY",
            message=msg,
            retryable=False,
            save_type=calc_type,
        )

    # A solvent set for a calc_type whose science API doesn't
    # accept one used to be silently dropped (gas-phase result, solvent
    # label nowhere). Fail the request instead of running a calculation
    # the user asked for solvated and got gas-phase.
    if request.solvent and calc_type not in _SOLVENT_SUPPORTED_CALC_TYPES:
        msg = (
            f"solvent={request.solvent!r} was requested for "
            f"calc_type={calc_type!r}, which does not support PCM solvation "
            f"(only {', '.join(sorted(_SOLVENT_SUPPORTED_CALC_TYPES))} do). "
            "Resubmit without a solvent, or use a supported calc_type."
        )
        _append_log(staging_dir, msg)
        return _error_result(
            request,
            staging_dir,
            code="UNSUPPORTED_CAPABILITY",
            message=msg,
            retryable=False,
            save_type=calc_type,
        )

    # An unknown solvent name fails up front (before any pre-opt runs),
    # instead of reaching apply_pcm mid-calculation.
    if request.solvent:
        from quantui.session_calc import resolve_solvent

        try:
            resolve_solvent(request.solvent)
        except ValueError as exc:
            _append_log(staging_dir, str(exc))
            return _error_result(
                request,
                staging_dir,
                code="VALIDATION_ERROR",
                message=str(exc),
                retryable=False,
                save_type=calc_type,
            )

    runners: dict[str, Callable[..., Any]] = {
        "single_point": _run_single_point,
        "geometry_opt": _run_geometry_opt,
        "transition_state": _run_transition_state,
        "irc": _run_irc,
        "frequency": _run_frequency,
        "tddft": _run_tddft,
        "nmr": _run_nmr,
        "pes_scan": _run_pes_scan,
        "reorganization_energy": _run_reorganization_energy,
    }

    t0 = time.perf_counter()
    log_path = staging_dir / "live.log"
    try:
        with open(log_path, "a", encoding="utf-8") as log_stream:
            outcome = runners[calc_type](request, staging_dir, log_stream)
    except Exception as exc:  # noqa: BLE001 — worker boundary
        elapsed = time.perf_counter() - t0
        msg = str(exc)
        # The full traceback goes to live.log (the only record a batch job
        # leaves); the job record keeps the one-line message (audit HPC-14).
        _append_log(staging_dir, traceback.format_exc().rstrip())
        _append_log(staging_dir, msg)
        return _error_result(
            request,
            staging_dir,
            code="EXECUTION_FAILED",
            message=msg,
            retryable=True,
            save_type=calc_type,
            elapsed=elapsed,
        )

    elapsed = time.perf_counter() - t0
    payload = _build_payload(calc_type, outcome, staging_dir, request)
    warnings: list[str] = []
    if not bool(payload.get("converged", False)):
        warnings.append("Calculation did not fully converge")
    # Kept in result.json too, not only on the in-memory CalculationResult
    # that nothing reads after the job ends (audit HPC-14).
    payload["elapsed_s"] = round(elapsed, 3)
    payload["warnings"] = list(warnings)
    if attempt_dir is not None:
        # Before result.json: its presence is what marks the attempt done.
        names = _apply_descriptive_names(staging_dir, request_path.parent.name)
        if names:
            payload["artifact_names"] = names
    write_worker_result(staging_dir, payload)

    _update_tracked_record(request, "success", result_dir=str(staging_dir))
    _write_progress(staging_dir, "finalizing", "Calculation complete", 100.0)

    return CalculationResult(
        request_id=request.request_id,
        backend_id="cluster_slurm",
        status="success",
        save_type=calc_type,
        result_payload=payload,
        artifacts={
            "live_log": str(staging_dir / "live.log"),
            "result_json": str(staging_dir / "result.json"),
        },
        metrics={"elapsed_s": round(elapsed, 3)},
        warnings=warnings,
        error=None,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="QuantUI SLURM batch worker")
    parser.add_argument(
        "--request",
        required=True,
        type=Path,
        help="Path to request.json inside the job staging directory",
    )
    parser.add_argument(
        "--attempt-dir",
        type=Path,
        default=None,
        help=(
            "Directory for this attempt's outputs (created by submit.slurm). "
            "Defaults to the directory holding request.json."
        ),
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    attempt_dir = args.attempt_dir.expanduser().resolve() if args.attempt_dir else None
    outcome = run_worker_request(args.request.expanduser().resolve(), attempt_dir)
    return 0 if outcome.status == "success" else 1


if __name__ == "__main__":
    sys.exit(main())
