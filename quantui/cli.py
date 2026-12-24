"""QuantUI command-line interface.

Small toolkit for inspecting QuantUI state from the terminal — useful for
debugging the Voilà app from outside (e.g., when something is misbehaving
and you'd rather not open a notebook to see what happened).

Currently shipped subcommands:

* ``quantui log tail [-n N]`` — print the last N event-log entries
  (default 20). Reads ``~/.quantui/logs/event_log.jsonl`` honoring the
  ``QUANTUI_LOG_DIR`` env override.
* ``quantui gpu check [--engine pyscf|pyfock]`` — run one engine's GPU
  detection and print ``(available, device-name)``. Exit code 0 when GPU is
  usable, 1 when not — handy for one-line CI / shell-script gating.
* ``quantui analytics build [-o PATH] [--open]`` — build a self-contained
  HTML analytics dashboard from ``perf_log.jsonl``. Default output:
  ``~/.quantui/dashboard.html``. Pass ``--open`` to automatically open
  the file in the default browser after writing.
* ``quantui run app [--port PORT] [--open]`` — start the Voilà student
  app. Writes ``~/.quantui/app.ipynb`` on first use (requires the
  ``[app]`` extra: ``pip install 'quantui[app]'``).
* ``quantui view [FOLDER] [--port PORT] [--no-browser]`` — open the
  lightweight History + Analysis viewer on a results folder (no quantum
  engine needed; requires the ``[app]`` extra).
* ``quantui setup [--force]`` — write ``~/.quantui/app.ipynb`` and a
  ``quantui-app`` shell shortcut under ``~/.local/bin``.
* ``quantui submit REQUEST_JSON [REQUEST_JSON ...] [--dry-run] [--cores N]
  [--memory-gb N] [--walltime HH:MM:SS] [--email ADDR]
  [--mail-events EVENT,...] [--job-name NAME]
  [--depends-on REQUEST_ID|SLURM_JOB_ID] [--partition NAME] [--no-apptainer]
  [--apptainer-image PATH]`` — submit
  one or more ``CalculationRequest`` JSON files to the SLURM batch backend
  headlessly, with no interactive app/student session involved. Resource
  sizing defaults to ``estimate_slurm_resources()`` —
  the same estimator the interactive app uses — unless overridden. Pass
  ``--dry-run`` to print the resolved cores/memory/walltime for each
  request without actually submitting. Respects the same
  ``QUANTUI_ENABLE_SLURM`` site gate as the interactive app. Inputs may be
  ``.xyz`` files (with ``--calc`` and optional ``--method``/``--basis``/
  ``--charge``/``--mult``/``--solvent``/``--preopt``/``--option K=V``).
  ``--prepare-only`` writes the job folder without calling ``sbatch`` and
  prints its ``submit.slurm`` path (no site gate needed).
* ``quantui export [--new-only] [--since DATE] [--no-regenerable] [-o DIR]``
  — zip saved results with a ``manifest.json`` (default ``~/quantui-exports``).
* ``quantui pull ncshare [--user UID] [--since DATE] [--no-isosurfaces]`` —
  fetch the NCShare results missing here over the user's own ``ssh`` and merge
  them; ``quantui pull zip FILE`` merges an export zip. Never overwrites.
* ``quantui install-launcher [DIR] [--image PATH] [--force]`` — write the
  host-side ``quantui-batch`` launcher (default ``~/bin``; one shared install
  serves every user), which writes job folders and submits them from the
  login node without starting the image there.

Adding a new subcommand:

1. Write ``def _cmd_<verb>(args: argparse.Namespace) -> int:`` returning
   a POSIX-style exit code (``0`` on success).
2. Register it in ``_build_parser`` next to the existing subcommands.
3. Cover happy + empty + missing-file paths in ``tests/test_cli.py``.

The CLI deliberately avoids importing from the GUI side of the package
(``app``, ``app_builders``, ``app_visualization``) so it stays fast on
import — `quantui log tail` should not pull in ipywidgets / py3Dmol.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Optional, Sequence, cast

from quantui.calc_log import _event_path, get_recent_events


def _fmt_event(rec: dict) -> str:
    """Format one event-log record for terminal output.

    Layout: ``<timestamp>  <event:18>  <message>  [k=v k=v ...]``

    Extras (anything beyond ``timestamp`` / ``event`` / ``message``) are
    appended as ``key=value`` pairs so the line stays grep-friendly. Any
    values whose ``json.dumps`` form is uglier than ``str(value)`` (the
    common case for short strings / numbers) get the plain str rendering.
    """
    ts = str(rec.get("timestamp", ""))
    event = str(rec.get("event", "?"))
    msg = str(rec.get("message", ""))
    extras = {
        k: v for k, v in rec.items() if k not in ("timestamp", "event", "message")
    }
    extras_str = ""
    if extras:
        parts = []
        for k, v in extras.items():
            if isinstance(v, (str, int, float, bool)) or v is None:
                parts.append(f"{k}={v}")
            else:
                parts.append(f"{k}={json.dumps(v, ensure_ascii=False)}")
        extras_str = "  " + " ".join(parts)
    return f"{ts}  {event:<18}  {msg}{extras_str}"


def _cmd_log_tail(args: argparse.Namespace) -> int:
    """Print the last ``args.n`` event-log entries."""
    path = _event_path()
    if not path.exists():
        print(f"(no event log at {path})", file=sys.stderr)
        return 0
    events = get_recent_events(args.n)
    if not events:
        print("(event log is empty)", file=sys.stderr)
        return 0
    for rec in events:
        print(_fmt_event(rec))
    return 0


def _cmd_gpu_check(args: argparse.Namespace) -> int:
    """Run QuantUI's GPU detection probe and print the result.

    Returns exit code 0 when GPU offload is available, 1 when it's not —
    so ``if quantui gpu check; then ...; fi`` works in shell scripts.
    """
    engine = getattr(args, "engine", "pyscf")
    if engine == "pyfock":
        from quantui.pyfock_gpu import (
            clear_pyfock_gpu_probe_cache,
            probe_pyfock_gpu,
        )

        clear_pyfock_gpu_probe_cache()
        available, name, reason = probe_pyfock_gpu()
        label = "PyFock GPU"
        low_fp64 = False
    else:
        from quantui.gpu_offload import (
            is_gpu_available,
            is_low_fp64_device,
            probe_gpu,
        )

        # The detection probe is cached; clear so each CLI invocation is
        # fresh (the user may have just installed gpu4pyscf and wants to
        # confirm without restarting their shell).
        # cache_clear is forwarded from _probe_gpu's lru_cache onto this
        # function at definition time; mypy can't see that attribute.
        is_gpu_available.cache_clear()  # type: ignore[attr-defined]
        available, name, reason = probe_gpu()
        label = "GPU offload"
        low_fp64 = is_low_fp64_device(name)
    if available:
        print(f"{label} available: {name}")
        if low_fp64:
            # Available is not the same as worth using: PySCF is FP64
            # throughout, and consumer cards gate double precision to a small
            # fraction of single. Say so here rather than let the user discover
            # it as an unexplained slowdown.
            print(
                f"  note: {name} looks like a consumer/workstation GPU, whose "
                "double-precision throughput is typically 1/32–1/64 of its "
                "single-precision. Quantum-chemistry SCF is double-precision "
                "throughout, so offload here may be SLOWER than your CPU. "
                "Benchmark before relying on it; switch it off on the System Settings "
                "tab or with QUANTUI_DISABLE_GPU=1.",
                file=sys.stderr,
            )
        return 0
    # The reason comes straight from the probe, so this can never contradict
    # what the dispatcher actually decided.
    print("GPU offload not available", file=sys.stderr)
    if reason:
        print(f"  reason: {reason}", file=sys.stderr)
    return 1


def _is_wsl() -> bool:
    """Return True when running inside Windows Subsystem for Linux.

    Checks the cheap signal first (``WSL_DISTRO_NAME`` env var, set on
    every WSL2 distro) before falling back to a ``/proc/version`` read
    (covers WSL1 + edge cases where the env var is unset). Returns
    ``False`` on any IO error rather than raising.
    """
    import os as _os

    if _os.environ.get("WSL_DISTRO_NAME"):
        return True
    try:
        with open("/proc/version", encoding="utf-8", errors="ignore") as fh:
            return "microsoft" in fh.read().lower()
    except OSError:
        return False


def _open_in_browser(path: Path) -> tuple[bool, Optional[str]]:
    """Cross-platform "open this file in the user's browser".

    On WSL, ``webbrowser.open`` ultimately calls ``xdg-open`` which fails
    on minimal Ubuntu installs ("no method available for opening...") —
    there's no native Linux browser and xdg-open doesn't know to bridge
    to the Windows host. So on WSL we prefer the WSL-aware openers in
    order: ``wslview`` (canonical xdg-open replacement, from the ``wslu``
    package), then ``explorer.exe`` (always available via WSL interop).

    Off WSL, defer to Python's stdlib ``webbrowser`` module which has the
    right per-platform handling for macOS / native Linux / Windows.

    Returns ``(success, tool_name)``. ``tool_name`` is ``None`` when no
    opener succeeded.
    """
    import subprocess

    if _is_wsl():
        # ``wslview`` accepts a Linux path directly. ``explorer.exe``
        # accepts either a Windows path OR a Linux file:// URL — but in
        # practice, passing the Linux path works through WSL interop
        # too, so we pass the path as-is to both.
        for tool in ("wslview", "explorer.exe"):
            try:
                rc = subprocess.run(
                    [tool, str(path)],
                    check=False,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                ).returncode
                if rc == 0:
                    return (True, tool)
            except FileNotFoundError:
                continue
            except Exception:
                continue
        return (False, None)

    import webbrowser

    try:
        if webbrowser.open(path.as_uri()):
            return (True, "webbrowser")
    except Exception:
        pass
    return (False, None)


def _cmd_analytics_build(args: argparse.Namespace) -> int:
    """Build the HTML analytics dashboard from the perf log."""
    from quantui.analytics import build_dashboard

    out = Path(args.output) if args.output else None
    result = build_dashboard(out)
    if result is None:
        print(
            "(perf log is empty — run a calculation first)",
            file=sys.stderr,
        )
        return 0
    print(f"Wrote {result}")
    if getattr(args, "open_after", False):
        # Cross-platform open: WSL → wslview / explorer.exe; otherwise
        # stdlib webbrowser. Failure is non-fatal (the path was already
        # printed) so users can always copy-paste manually.
        opened, _tool = _open_in_browser(result)
        if not opened:
            print(
                f"(could not auto-open browser — open {result} manually)",
                file=sys.stderr,
            )
    return 0


def _cmd_run_app(args: argparse.Namespace) -> int:
    """Start the Voilà student app (lazy-provisions ~/.quantui/app.ipynb)."""
    from quantui.app_launcher import run_voila_app

    return run_voila_app(
        port=args.port,
        open_browser=args.open,
        force_notebook_refresh=args.force,
    )


def _cmd_view(args: argparse.Namespace) -> int:
    """Start the History + Analysis viewer on a results folder."""
    from quantui.app_launcher import run_viewer_app

    return run_viewer_app(
        Path(args.folder) if args.folder else None,
        port=args.port,
        open_browser=not args.no_browser,
    )


def _cmd_setup(args: argparse.Namespace) -> int:
    """Write ~/.quantui/app.ipynb and a quantui-app shell shortcut."""
    from quantui.app_launcher import run_setup

    return run_setup(force=args.force)


def _cmd_submit(args: argparse.Namespace) -> int:
    """Submit one or more requests (JSON or ``.xyz``) to SLURM.

    Headless equivalent of the interactive app's Slurm batch path — no
    student session or Voilà app involved. Before this existed, the only
    way to run a batch of jobs centrally (e.g. an instructor running a
    whole class's Lab 2 series) was to hand-author sbatch scripts and
    guess at resource sizing; this wraps the exact same
    ``SlurmBackend.dispatch()`` + ``estimate_slurm_resources()`` path the
    app itself uses, so a batch caller gets the same resource-sizing
    accuracy without reinventing it.

    ``--prepare-only`` writes each job dir (``request.json`` +
    ``submit.slurm``) without calling ``sbatch``, and prints one
    ``submit.slurm`` path per line on stdout (everything else goes to
    stderr), for callers that run ``sbatch`` themselves. (The login-node
    ``quantui-batch`` launcher does the same job without QuantUI; see
    ``quantui/batch_launcher.py``.)
    """
    from quantui.backends.batch_input import (
        BatchInputError,
        load_request,
        parse_option_pairs,
    )
    from quantui.backends.cluster_config import submit_cooldown_seconds
    from quantui.backends.dispatch import is_slurm_available, slurm_unavailable_note
    from quantui.backends.slurm_utils import estimate_slurm_resources
    from quantui.security import SecurityError

    if args.dry_run and args.prepare_only:
        print("quantui submit: --dry-run and --prepare-only conflict", file=sys.stderr)
        return 2
    submitting = not args.dry_run and not args.prepare_only
    if submitting and not is_slurm_available():
        print(f"quantui submit: {slurm_unavailable_note()}", file=sys.stderr)
        return 1

    try:
        extra_options = parse_option_pairs(args.option)
    except BatchInputError as exc:
        print(f"quantui submit: {exc}", file=sys.stderr)
        return 2
    # Crystal flags (QE.9) travel as options; the periodic checks turn the
    # preset into k-point spacings and refuse them on a molecule.
    if getattr(args, "kpoints", None):
        extra_options["kpoints"] = args.kpoints
    if getattr(args, "spin", False):
        extra_options["spin_polarized"] = True

    backend = None
    if not args.dry_run:
        from quantui.backends.slurm import SlurmBackend

        backend = SlurmBackend(
            partition=args.partition,
            use_apptainer=not args.no_apptainer,
            apptainer_image=args.apptainer_image,
        )

    mail_events = args.mail_events.split(",") if args.mail_events else None
    exit_code = 0
    submitted_count = 0

    for request_path_str in args.request:
        request_path = Path(request_path_str)
        try:
            request, warnings = load_request(
                request_path,
                calc_type=args.calc,
                method=args.method,
                basis=args.basis,
                charge=args.charge,
                multiplicity=args.mult,
                solvent=args.solvent,
                options=extra_options,
                preopt=args.preopt,
                product=Path(args.product) if args.product else None,
                force=args.force,
            )
        except BatchInputError as exc:
            print(f"{request_path}: {exc}", file=sys.stderr)
            exit_code = 1
            continue
        except Exception as exc:  # noqa: BLE001 — surfaced to the user below
            print(
                f"{request_path}: could not read/parse request — {exc}",
                file=sys.stderr,
            )
            exit_code = 1
            continue
        for warning in warnings:
            print(f"{request_path}: warning — {warning}", file=sys.stderr)

        if args.dry_run:
            estimate = estimate_slurm_resources(request)
            note = ""
            if estimate.get("freq_parallel_memory_multiplier", 1) > 1:
                note = (
                    f"  [QUANTUI_FREQ_PARALLEL active: memory_gb includes a "
                    f"{estimate['freq_parallel_memory_multiplier']}x multiplier "
                    "for concurrent worker processes]"
                )
            print(
                f"{request_path}: {request.calc_type} "
                f"{request.method}/{request.basis} -> "
                f"cores={estimate['cores']} memory_gb={estimate['memory_gb']} "
                f"walltime={estimate['walltime']}  (dry run — not submitted)"
                f"{note}"
            )
            continue

        assert backend is not None  # not args.dry_run, guarded above
        if args.prepare_only:
            try:
                record = backend.prepare(
                    request,
                    cores=args.cores,
                    memory_gb=args.memory_gb,
                    walltime=args.walltime,
                    email=args.email,
                    mail_events=mail_events,
                    job_name=args.job_name,
                )
            except SecurityError as exc:
                print(f"{request_path}: rejected — {exc}", file=sys.stderr)
                exit_code = 1
                continue
            res = record.resources
            print(
                f"{request_path}: prepared {Path(record.job_dir or '').name} "
                f"({request.calc_type} {request.method}/{request.basis}, "
                f"cores={res.get('cores')} memory_gb={res.get('memory_gb')} "
                f"walltime={res.get('walltime')})",
                file=sys.stderr,
            )
            print(Path(record.job_dir or "") / "submit.slurm")
            continue

        # SlurmBackend enforces a post-submit cooldown (protects the
        # interactive app from accidental rapid-fire submits). A batch of
        # N requests submitted in one invocation would otherwise trip that
        # cooldown between every pair and fail partway through a
        # legitimate scripted run — sleep it out proactively instead.
        # The concurrent-job limit still applies: a batch larger than
        # QUANTUI_MAX_CONCURRENT_JOBS needs that raised (documented in
        # --help and docs/CLI.md) or --prepare-only.
        if submitted_count > 0:
            cooldown = submit_cooldown_seconds()
            if cooldown > 0:
                time.sleep(cooldown)

        try:
            request_id = backend.dispatch(
                request,
                cores=args.cores,
                memory_gb=args.memory_gb,
                walltime=args.walltime,
                depends_on=args.depends_on,
                email=args.email,
                mail_events=mail_events,
                job_name=args.job_name,
            )
        except SecurityError as exc:
            print(f"{request_path}: rejected — {exc}", file=sys.stderr)
            exit_code = 1
            continue
        except RuntimeError as exc:
            print(f"{request_path}: submission failed — {exc}", file=sys.stderr)
            exit_code = 1
            continue

        submitted_count += 1
        loaded = backend.registry.load(request_id)
        slurm_job_id = loaded.slurm_job_id if loaded else None
        staging = (loaded.job_dir or loaded.staging_dir) if loaded else "?"
        print(
            f"{request_path}: submitted request_id={request_id} "
            f"slurm_job_id={slurm_job_id or '?'} staging={staging}"
        )

    return exit_code


def _cmd_results(args: argparse.Namespace) -> int:
    """Summarize the newest finished attempt of a batch job folder."""
    from quantui.backends.batch_chain import finished_attempts
    from quantui.backends.result_summary import summarize

    job_dir = Path(args.job_dir).expanduser()
    if not job_dir.is_dir():
        print(f"quantui results: {job_dir} is not a folder", file=sys.stderr)
        return 2
    if job_dir.name.startswith("attempt-") and (job_dir / "result.json").is_file():
        attempt, job_dir = job_dir, job_dir.parent
    else:
        done = finished_attempts(job_dir)
        if not done:
            print(f"{job_dir.name} has no finished result yet.")
            return 1
        attempt = done[0]
    try:
        result = json.loads((attempt / "result.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        print(
            f"quantui results: could not read {attempt / 'result.json'}: {exc}",
            file=sys.stderr,
        )
        return 1
    print("\n".join(summarize(result, job_dir, attempt)))
    return 0


def _cmd_jobs(args: argparse.Namespace) -> int:
    """List batch jobs and where each one is.

    With ``squeue`` on PATH the registry is refreshed from the queue first
    (so finished jobs stop counting against the concurrent-job limit) and
    queued jobs show their Slurm state; without it (an OnDemand session)
    the state is read from each job folder.
    """
    import shutil

    from quantui.backends.batch_status import job_views
    from quantui.backends.registry import JobRegistry

    registry = JobRegistry()
    queue: dict = {}
    if shutil.which("squeue"):
        from quantui.backends.slurm import SlurmBackend

        backend = SlurmBackend(registry=registry)
        try:
            backend.refresh_registry_statuses()
            ids = [
                r.slurm_job_id
                for r in registry.list_all()
                if r.backend_id == "cluster_slurm" and r.slurm_job_id
            ]
            from quantui.backends.batch_status import logged_job_ids

            for r in registry.list_all():
                if r.job_path is not None:
                    ids.extend(logged_job_ids(r.job_path))
            queue = {
                jid: state
                for jid, state in backend.batch_poll_slurm_statuses(
                    sorted(set(ids))
                ).items()
                if state and state != "UNKNOWN"
            }
        except Exception as exc:  # noqa: BLE001 — a queue error must not hide the list
            print(f"quantui jobs: could not read the queue ({exc})", file=sys.stderr)
    views = job_views(registry, queue=queue, unfinished_only=args.running)
    if not args.all:
        views = views[: args.n]
    if not views:
        print("No batch jobs." if not args.running else "No batch jobs running.")
        return 0
    rows = [("JOB", "TYPE", "METHOD/BASIS", "STATE", "SLURM ID", "DETAIL")]
    for v in views:
        state = v.state + (
            f" {v.percent:.0f}%"
            if v.state == "running" and isinstance(v.percent, (int, float))
            else ""
        )
        rows.append(
            (
                v.name,
                v.calc_type,
                f"{v.method}/{v.basis}",
                state,
                v.job_id or "-",
                v.detail,
            )
        )
    widths = [max(len(row[i]) for row in rows) for i in range(5)]
    for row in rows:
        print("  ".join(c.ljust(w) for c, w in zip(row[:5], widths)) + "  " + row[5])
    return 0


def _cmd_install_launcher(args: argparse.Namespace) -> int:
    """Write the host-side ``quantui-batch`` launcher (see quantui/batch_launcher.py)."""
    from quantui.batch_launcher import install_launcher

    return install_launcher(
        Path(args.dest).expanduser(), image=args.image, force=args.force
    )


def _parse_since(text: Optional[str]):
    """``YYYY-MM-DD`` → datetime, or None. Raises ValueError on a bad date."""
    if not text:
        return None
    from datetime import datetime

    return datetime.strptime(text, "%Y-%m-%d")


def _print_merge_report(report) -> None:  # noqa: ANN001 — MergeReport
    print(report.summary())
    for line in report.details():
        print(f"  {line}")


def _cmd_export(args: argparse.Namespace) -> int:
    """Zip saved results (with a manifest) to move them to another computer."""
    from quantui.results_merge import export_results_zip

    try:
        since = _parse_since(args.since)
    except ValueError:
        print("quantui export: --since takes a date as YYYY-MM-DD", file=sys.stderr)
        return 2
    summary = export_results_zip(
        Path(args.results_dir).expanduser() if args.results_dir else None,
        output_dir=Path(args.output).expanduser() if args.output else None,
        new_only=args.new_only,
        skip_regenerable=args.no_regenerable,
        since=since,
    )
    if summary.path is None:
        print(summary.message, file=sys.stderr if summary.names else sys.stdout)
        return 1 if summary.names else 0
    mb = summary.n_bytes / (1024 * 1024)
    print(f"Exported {len(summary.names)} result(s) ({mb:.1f} MB) to {summary.path}")
    return 0


def _cmd_pull_zip(args: argparse.Namespace) -> int:
    """Merge a results zip into the local History folder."""
    import zipfile

    from quantui.results_merge import import_results_zip

    src = Path(args.zip).expanduser()
    if not src.is_file():
        print(f"quantui pull zip: {src} not found", file=sys.stderr)
        return 2
    try:
        report = import_results_zip(
            src, Path(args.results_dir).expanduser() if args.results_dir else None
        )
    except (zipfile.BadZipFile, ValueError, OSError) as exc:
        print(f"quantui pull zip: could not read {src.name}: {exc}", file=sys.stderr)
        return 1
    _print_merge_report(report)
    return 0


def _cmd_pull_ncshare(args: argparse.Namespace) -> int:
    """Fetch the NCShare results missing here over SSH and merge them."""
    from quantui.ncshare_pull import NCShareTarget, PullError, pull_from_ncshare
    from quantui.user_settings import UserSettings

    try:
        since = _parse_since(args.since)
    except ValueError:
        print("quantui pull: --since takes a date as YYYY-MM-DD", file=sys.stderr)
        return 2
    settings = UserSettings.load()
    nc = settings.ncshare
    target = NCShareTarget(
        uid=args.user or nc.uid,
        host=args.host or nc.host,
        remote_path=args.remote_path or nc.remote_path,
    )
    skip = nc.skip_regenerable if args.no_regenerable is None else args.no_regenerable

    def _progress(done: int, total: int, name: str) -> None:
        print(f"  [{done}/{total}] {name}", flush=True)

    try:
        result = pull_from_ncshare(
            target,
            Path(args.results_dir).expanduser() if args.results_dir else None,
            since=since,
            skip_regenerable=skip,
            progress=_progress,
        )
    except PullError as exc:
        print(f"quantui pull: {exc}", file=sys.stderr)
        if exc.hint:
            print(f"  {exc.hint}", file=sys.stderr)
        return 1
    if args.user and args.user != nc.uid:
        nc.uid = args.user
        settings.save()
    print(result.summary())
    for line in result.report.details():
        print(f"  {line}")
    return 0


def _cmd_xcheck(args: argparse.Namespace) -> int:
    """Cross-check QuantUI's results against the backend run on its own.

    Exit code 0 when every compared quantity agrees (or is a documented
    allowance), 1 when any disagrees or a case errors, 2 for bad arguments.
    """
    from quantui.xcheck import cases_for, run_xcheck

    if args.list:
        for case in cases_for("full"):
            print(
                f"{case.case_id:32s} {case.tier:5s} {'/'.join(case.engines):7s} "
                f"{case.calc_type:13s} "
                f"{case.method}/{case.basis}"
            )
        return 0
    try:
        report = run_xcheck(
            args.tier,
            ids=args.case or None,
            engine=args.engine,
            paths=args.path or None,
            progress=(
                None
                if args.quiet
                else lambda m: print(f"  running {m}", file=sys.stderr)
            ),
        )
    except ValueError as exc:
        print(f"quantui xcheck: {exc}", file=sys.stderr)
        return 2
    if args.json:
        Path(args.json).expanduser().write_text(report.to_json(), encoding="utf-8")
    if args.markdown:
        Path(args.markdown).expanduser().write_text(
            report.to_markdown(), encoding="utf-8"
        )
    counts = ", ".join(f"{k} {v}" for k, v in report.counts.items() if v)
    print(
        f"xcheck {report.tier}/{report.engine}: {'PASS' if report.ok else 'FAIL'} ({counts})"
    )
    for row in report.rows:
        if row.status in ("fail", "error", "missing"):
            diff = "" if row.max_abs_diff is None else f" diff {row.max_abs_diff:.3g}"
            print(
                f"  {row.status.upper():7s} {row.case_id} [{row.path}] {row.quantity}{diff} {row.note}"
            )
    return 0 if report.ok else 1


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="quantui",
        description="QuantUI command-line toolkit.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    log_parser = sub.add_parser("log", help="Inspect QuantUI's event log.")
    log_sub = log_parser.add_subparsers(dest="log_command", required=True)
    tail = log_sub.add_parser(
        "tail",
        help="Print the last N events from event_log.jsonl.",
    )
    tail.add_argument(
        "-n",
        type=int,
        default=20,
        metavar="N",
        help="Number of most-recent events to print (default: 20).",
    )
    tail.set_defaults(func=_cmd_log_tail)

    gpu_parser = sub.add_parser("gpu", help="GPU offload utilities.")
    gpu_sub = gpu_parser.add_subparsers(dest="gpu_command", required=True)
    gpu_check = gpu_sub.add_parser(
        "check",
        help="Run a GPU detection probe.",
    )
    gpu_check.add_argument(
        "--engine",
        choices=("pyscf", "pyfock"),
        default="pyscf",
        help="Engine-specific GPU path to probe (default: pyscf).",
    )
    gpu_check.set_defaults(func=_cmd_gpu_check)

    analytics_parser = sub.add_parser(
        "analytics", help="Build usage analytics reports."
    )
    analytics_sub = analytics_parser.add_subparsers(
        dest="analytics_command", required=True
    )
    analytics_build = analytics_sub.add_parser(
        "build",
        help="Build the HTML analytics dashboard from perf_log.jsonl.",
    )
    analytics_build.add_argument(
        "-o",
        "--output",
        type=str,
        default=None,
        metavar="PATH",
        help="Output HTML path (default: ~/.quantui/dashboard.html).",
    )
    analytics_build.add_argument(
        "--open",
        dest="open_after",
        action="store_true",
        help=(
            "After writing, open the dashboard in the default browser "
            "(via webbrowser.open). Best-effort — falls back to printing "
            "the path on headless systems."
        ),
    )
    analytics_build.set_defaults(func=_cmd_analytics_build)

    setup_parser = sub.add_parser(
        "setup",
        help="Write ~/.quantui/app.ipynb and a quantui-app shell shortcut.",
    )
    setup_parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite an existing launcher notebook or shell script.",
    )
    setup_parser.set_defaults(func=_cmd_setup)

    run_parser = sub.add_parser("run", help="Run QuantUI services.")
    run_sub = run_parser.add_subparsers(dest="run_command", required=True)
    run_app = run_sub.add_parser(
        "app",
        help="Start the Voilà student app (pip install 'quantui[app]').",
    )
    run_app.add_argument(
        "--port",
        type=int,
        default=8867,
        metavar="PORT",
        help="TCP port for Voilà (default: 8867, matches native launchers).",
    )
    run_app.add_argument(
        "--open",
        action="store_true",
        help="Open http://localhost:PORT in the default browser after startup.",
    )
    run_app.add_argument(
        "--force",
        action="store_true",
        help="Regenerate ~/.quantui/app.ipynb before starting.",
    )
    run_app.set_defaults(func=_cmd_run_app)

    view_parser = sub.add_parser(
        "view",
        help="Open the History + Analysis viewer on a results folder.",
    )
    view_parser.add_argument(
        "folder",
        nargs="?",
        default=None,
        metavar="FOLDER",
        help="QuantUI results folder (default: pick it in the app).",
    )
    view_parser.add_argument(
        "--port",
        type=int,
        default=None,
        metavar="PORT",
        help="TCP port for Voilà (default: a free port).",
    )
    view_parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not open the browser automatically.",
    )
    view_parser.set_defaults(func=_cmd_view)

    submit_parser = sub.add_parser(
        "submit",
        help=(
            "Submit CalculationRequest JSON file(s) to the SLURM batch "
            "backend headlessly — no interactive app."
        ),
        description=(
            "Submit calculations to SLURM without the app. Submissions count "
            "toward the same limits as the app: QUANTUI_MAX_CONCURRENT_JOBS "
            "(default 2) jobs queued or running at once, and "
            "QUANTUI_SLURM_SUBMIT_COOLDOWN_S (default 30) seconds between "
            "submits. The cooldown is waited out between input files; inputs "
            "past the job limit are rejected, so raise "
            "QUANTUI_MAX_CONCURRENT_JOBS for a larger batch or use "
            "--prepare-only and run sbatch yourself."
        ),
    )
    submit_parser.add_argument(
        "request",
        nargs="+",
        metavar="REQUEST_JSON",
        help=(
            "Path(s) to a CalculationRequest JSON file, an .xyz molecule, or a "
            "crystal: a CIF/POSCAR/XSF/.extxyz/pw.x input file or "
            "library:<name> (e.g. library:Si), run with Quantum ESPRESSO."
        ),
    )
    submit_parser.add_argument(
        "--dry-run",
        dest="dry_run",
        action="store_true",
        help=(
            "Print the resolved cores/memory/walltime estimate for each "
            "request without submitting to SLURM."
        ),
    )
    submit_parser.add_argument(
        "--cores",
        type=int,
        default=None,
        metavar="N",
        help="Override the estimated core count (default: estimate_slurm_resources()).",
    )
    submit_parser.add_argument(
        "--memory-gb",
        dest="memory_gb",
        type=int,
        default=None,
        metavar="N",
        help="Override the estimated memory in GB.",
    )
    submit_parser.add_argument(
        "--walltime",
        type=str,
        default=None,
        metavar="HH:MM:SS",
        help="Override the estimated walltime.",
    )
    submit_parser.add_argument(
        "--email",
        type=str,
        default=None,
        metavar="ADDR",
        help="Email address for SLURM job notifications.",
    )
    submit_parser.add_argument(
        "--mail-events",
        dest="mail_events",
        type=str,
        default=None,
        metavar="EVENT,EVENT,...",
        help=(
            "Comma-separated SLURM mail events (e.g. END,FAIL). "
            "Defaults to QuantUI's standard set when --email is given."
        ),
    )
    submit_parser.add_argument(
        "--job-name",
        dest="job_name",
        type=str,
        default=None,
        metavar="NAME",
        help=(
            "Name for the job folder and SLURM job (default: "
            "<formula>_<calc>_<method>_<basis>)."
        ),
    )
    submit_parser.add_argument(
        "--prepare-only",
        dest="prepare_only",
        action="store_true",
        help=(
            "Write each job folder (request.json + submit.slurm) but do not "
            "call sbatch; print one submit.slurm path per line, for callers "
            "that submit themselves."
        ),
    )
    input_group = submit_parser.add_argument_group(
        "building a request from an .xyz file",
        "Required for .xyz inputs: --calc. For JSON inputs, any flag given "
        "here overrides the file's value.",
    )
    input_group.add_argument(
        "--calc",
        default=None,
        metavar="TYPE",
        help=(
            "Calculation type: single_point, geometry_opt, transition_state, irc, "
            "frequency, tddft, nmr, pes_scan, reorganization_energy. Crystals: "
            "single_point (SCF), band_structure, dos, bands_dos."
        ),
    )
    input_group.add_argument(
        "--kpoints",
        default=None,
        metavar="PRESET",
        help=(
            "Crystals only: k-point quality, Quick, Standard (default) or Fine "
            "(the Crystals tab's presets)."
        ),
    )
    input_group.add_argument(
        "--spin",
        action="store_true",
        help="Crystals only: spin-polarized (magnetic) run.",
    )
    input_group.add_argument(
        "--method",
        default=None,
        help="Method / functional (.xyz default: the app's default method).",
    )
    input_group.add_argument(
        "--basis",
        default=None,
        help="Basis set (.xyz default: the app's default basis).",
    )
    input_group.add_argument(
        "--force",
        action="store_true",
        help=(
            "Submit anyway when the basis is not one of QuantUI's (PySCF may "
            "still know it) or an --option is one the job does not read. "
            "Without it, either is refused with a suggestion."
        ),
    )
    input_group.add_argument(
        "--charge", type=int, default=None, help="Total charge (.xyz default 0)."
    )
    input_group.add_argument(
        "--mult",
        type=int,
        default=None,
        help="Spin multiplicity 2S+1 (.xyz default 1).",
    )
    input_group.add_argument(
        "--solvent",
        default=None,
        help="Implicit (PCM) solvent name, e.g. Water.",
    )
    input_group.add_argument(
        "--preopt",
        action="store_true",
        help=(
            "Optimize the geometry first (single_point, nmr, frequency, "
            "tddft, pes_scan)."
        ),
    )
    input_group.add_argument(
        "--product",
        default=None,
        metavar="FILE.xyz",
        help=(
            "transition_state only: the product structure (same atoms in the "
            "same order). The search starts from the highest-energy image of "
            "an IDPP path from the input (reactant) to this product; "
            "--option n_images=N sets the number of images (default 7)."
        ),
    )
    input_group.add_argument(
        "--option",
        action="append",
        metavar="KEY=VALUE",
        help=(
            "Extra request option, repeatable; VALUE is read as JSON when it "
            "parses (e.g. --option nstates=10 --option atom_indices=[0,1])."
        ),
    )
    submit_parser.add_argument(
        "--depends-on",
        dest="depends_on",
        type=str,
        default=None,
        metavar="ID",
        help=(
            "Start this job only after another job succeeds. Give the other "
            "job's QuantUI request id (printed by `quantui submit`) or its "
            "SLURM job id."
        ),
    )
    submit_parser.add_argument(
        "--partition",
        type=str,
        default=None,
        metavar="NAME",
        help="SLURM partition (default: site-configured DEFAULT_PARTITION).",
    )
    submit_parser.add_argument(
        "--no-apptainer",
        dest="no_apptainer",
        action="store_true",
        help="Run the worker with the current Python instead of inside Apptainer.",
    )
    submit_parser.add_argument(
        "--apptainer-image",
        dest="apptainer_image",
        type=str,
        default=None,
        metavar="PATH",
        help="Override the Apptainer image path (default: site-configured).",
    )
    submit_parser.set_defaults(func=_cmd_submit)

    results_parser = sub.add_parser(
        "results",
        help=(
            "Summarize a batch job folder's newest finished result: energy, "
            "convergence, imaginary modes, strongest IR bands, excited states."
        ),
    )
    results_parser.add_argument(
        "job_dir", help="A job folder (or one of its attempt folders)."
    )
    results_parser.set_defaults(func=_cmd_results)

    jobs_parser = sub.add_parser(
        "jobs",
        help=(
            "List your batch jobs and where each one is: waiting, running "
            "(with progress), done or failed."
        ),
    )
    jobs_parser.add_argument(
        "-n", type=int, default=10, help="Show the newest N jobs (default 10)."
    )
    jobs_parser.add_argument("--all", action="store_true", help="Show every job.")
    jobs_parser.add_argument(
        "--running", action="store_true", help="Only jobs not finished yet."
    )
    jobs_parser.set_defaults(func=_cmd_jobs)

    export_parser = sub.add_parser(
        "export",
        help=(
            "Zip saved results (with a manifest) to move them to another "
            "computer, e.g. from NCShare to your laptop."
        ),
    )
    export_parser.add_argument(
        "--new-only",
        action="store_true",
        help="Leave out results included in an earlier export.",
    )
    export_parser.add_argument(
        "--since",
        metavar="YYYY-MM-DD",
        help="Only results saved on or after this date.",
    )
    export_parser.add_argument(
        "--no-regenerable",
        action="store_true",
        help="Leave out isosurfaces/ and vib_frames/ (rebuilt on demand).",
    )
    export_parser.add_argument(
        "-o",
        "--output",
        metavar="DIR",
        help="Where to write (default ~/quantui-exports).",
    )
    export_parser.add_argument(
        "--results-dir",
        metavar="DIR",
        help="Results folder to export (default: $QUANTUI_RESULTS_DIR or ./results).",
    )
    export_parser.set_defaults(func=_cmd_export)

    pull_parser = sub.add_parser(
        "pull",
        help="Bring results from NCShare (or a results zip) into your History.",
    )
    pull_sub = pull_parser.add_subparsers(dest="pull_command", required=True)
    pull_nc = pull_sub.add_parser(
        "ncshare",
        help=(
            "Fetch the NCShare results missing here over SSH (your own key; "
            "nothing stored) and merge them. Never overwrites."
        ),
    )
    pull_nc.add_argument("--user", metavar="UID", help="NCShare user ID (saved).")
    pull_nc.add_argument("--host", help="Login host (default login.ncshare.org).")
    pull_nc.add_argument(
        "--remote-path",
        metavar="PATH",
        help="Results folder on NCShare (default ~/.quantui/results).",
    )
    pull_nc.add_argument(
        "--since",
        metavar="YYYY-MM-DD",
        help="Only results saved on or after this date.",
    )
    regen = pull_nc.add_mutually_exclusive_group()
    regen.add_argument(
        "--no-isosurfaces",
        "--no-regenerable",
        dest="no_regenerable",
        action="store_true",
        default=None,
        help="Leave out isosurfaces/ and vib_frames/ (faster).",
    )
    regen.add_argument(
        "--with-isosurfaces",
        dest="no_regenerable",
        action="store_false",
        help="Fetch isosurfaces/ and vib_frames/ too.",
    )
    pull_nc.add_argument(
        "--results-dir",
        metavar="DIR",
        help="Local results folder (default: $QUANTUI_RESULTS_DIR or ./results).",
    )
    pull_nc.set_defaults(func=_cmd_pull_ncshare)
    pull_zip = pull_sub.add_parser(
        "zip", help="Merge a results zip (from `quantui export`) into your History."
    )
    pull_zip.add_argument("zip", help="Path to the .zip file.")
    pull_zip.add_argument(
        "--results-dir",
        metavar="DIR",
        help="Local results folder (default: $QUANTUI_RESULTS_DIR or ./results).",
    )
    pull_zip.set_defaults(func=_cmd_pull_zip)

    xcheck_parser = sub.add_parser(
        "xcheck",
        help="Check QuantUI's results against PySCF (or PyFock) run on its own.",
        description=(
            "Runs reference cases through QuantUI (batch worker and the app's "
            "single-point path), reads the saved result.json, and compares "
            "each quantity with the backend computed directly. Exit code 1 "
            "on any disagreement."
        ),
    )
    xcheck_parser.add_argument(
        "--tier",
        choices=("quick", "full"),
        default="quick",
        help="quick: seconds; full: minutes (includes quick). Default: quick.",
    )
    xcheck_parser.add_argument(
        "--case", action="append", metavar="ID", help="Run only this case (repeatable)."
    )
    xcheck_parser.add_argument(
        "--engine",
        choices=("pyscf", "pyfock", "psi4"),
        default="pyscf",
        help=("Engine under audit. pyfock / psi4: that engine's app path vs PySCF."),
    )
    xcheck_parser.add_argument(
        "--path",
        action="append",
        choices=("worker", "session"),
        help="QuantUI path(s) to audit (repeatable). Default: all.",
    )
    xcheck_parser.add_argument(
        "--json", metavar="FILE", help="Write the full report as JSON."
    )
    xcheck_parser.add_argument(
        "--markdown", metavar="FILE", help="Write the report as Markdown."
    )
    xcheck_parser.add_argument(
        "--list", action="store_true", help="List the cases and exit."
    )
    xcheck_parser.add_argument(
        "--quiet", action="store_true", help="No per-case progress."
    )
    xcheck_parser.set_defaults(func=_cmd_xcheck)

    launcher_parser = sub.add_parser(
        "install-launcher",
        help=(
            "Write the quantui-batch launcher, which submits QuantUI jobs from "
            "a cluster login node without starting the image there. Run it "
            "inside the image it should submit to (from an allocation): "
            "apptainer exec IMAGE quantui install-launcher DIR"
        ),
    )
    launcher_parser.add_argument(
        "dest",
        nargs="?",
        default="~/bin",
        help="Directory to write quantui-batch into (default: ~/bin).",
    )
    launcher_parser.add_argument(
        "--image",
        default=None,
        metavar="PATH",
        help=(
            "Apptainer image the launcher should use (default: the image this "
            "command is running in)."
        ),
    )
    launcher_parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite an existing quantui-batch.",
    )
    launcher_parser.set_defaults(func=_cmd_install_launcher)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    # args.func is set per-subcommand via set_defaults(func=_cmd_xxx)
    # (argparse.Namespace is untyped, so mypy sees Any here); every _cmd_*
    # handler returns an int exit code by convention.
    return cast(int, args.func(args))


if __name__ == "__main__":
    sys.exit(main())
