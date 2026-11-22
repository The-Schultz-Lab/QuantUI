"""
Structured log header/footer for QuantUI calculation output.

Collects machine metadata (CPU, RAM, GPU, OMP threads), formats a banner
header written before each calculation, and a summary footer written after
with wall/CPU timing, convergence status, key energies, and a warnings digest.
"""

from __future__ import annotations

import os
import platform
import re
import socket
import subprocess
import uuid
from datetime import datetime, timezone
from functools import lru_cache
from typing import Any, Dict, Optional

_WIDTH = 80  # total width of === border lines
_SEP = "=" * _WIDTH
_SUB = "-" * _WIDTH  # lighter divider between header sections

# Static list of formats the app can export a result to.
_EXPORT_FORMATS = "XYZ, MOL/SDF, PDB, Molden, .traj, cube, HTML spectra, .zip"

# SCF/correlation methods that are NOT DFT functionals — shown verbatim in the
# "Method" field with no separate functional. Everything else is treated as a
# DFT functional and reported as RKS/UKS + the functional name.
_NON_DFT_METHODS = frozenset({"RHF", "UHF", "MP2", "CCSD", "CCSD(T)"})

# ASCII-art wordmark shown at the top of every run banner. Rendered in the
# monospace stdout stream of the live log, so the alignment holds. Raw string:
# the art contains backslashes. Trailing whitespace is stripped per line so it
# doesn't trip the linter (the art is the left edge; right padding is cosmetic).
_ASCII_LOGO_LINES = [
    r"   ___                    _   _   _ ___",
    r"  / _ \ _   _  __ _ _ __ | |_| | | |_ _|",
    r" | | | | | | |/ _` | '_ \| __| | | || |",
    r" | |_| | |_| | (_| | | | | |_| |_| || |",
    r"  \__\_\\__,_|\__,_|_| |_|\__|\___/|___|",
]


# ============================================================================
# System-info helpers
# ============================================================================


def _read_proc_cpu() -> str:
    """Return CPU model name from /proc/cpuinfo (Linux/WSL)."""
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return ""


def _read_proc_ram_gb() -> Optional[float]:
    """Return total RAM in GiB from /proc/meminfo (Linux/WSL)."""
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    return kb / (1024**2)
    except (OSError, ValueError):
        pass
    return None


def _psutil_ram_gb() -> Optional[float]:
    try:
        import psutil

        return float(psutil.virtual_memory().total) / (1024**3)
    except Exception:  # noqa: BLE001 — optional probe; psutil may be absent
        return None


def _detect_gpu() -> Optional[Dict[str, str]]:
    """Try nvidia-smi first, then cupy.  Returns dict or None."""
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,driver_version",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if out.returncode == 0:
            line = out.stdout.strip().splitlines()[0]
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 3:
                return {"name": parts[0], "mem_mb": parts[1], "driver": parts[2]}
            elif len(parts) == 2:
                return {"name": parts[0], "mem_mb": parts[1], "driver": ""}
            elif len(parts) == 1:
                return {"name": parts[0], "mem_mb": "", "driver": ""}
    except (OSError, subprocess.SubprocessError, IndexError):
        pass  # no nvidia-smi, it timed out, or it printed nothing

    # cupy fallback
    try:
        import cupy

        n = cupy.cuda.runtime.getDeviceCount()
        if n > 0:
            props = cupy.cuda.runtime.getDeviceProperties(0)
            name = props.get("name", b"Unknown GPU")
            if isinstance(name, bytes):
                name = name.decode()
            total_mem_mb = props.get("totalGlobalMem", 0) // (1024 * 1024)
            return {"name": name, "mem_mb": str(total_mem_mb), "driver": ""}
    except Exception:  # noqa: BLE001 — optional probe; cupy's own CUDA errors
        pass

    return None


def _pyscf_version() -> str:
    """Return the installed PySCF version, or a clear 'not installed' marker.

    PySCF is Linux/macOS/WSL only, so this is expected to be absent on the
    Windows UI-dev path (see constraint #1).
    """
    try:
        import pyscf

        return str(getattr(pyscf, "__version__", "unknown"))
    except (ImportError, OSError):  # absent, or its native libs fail to load
        return "not installed"


def collect_system_info() -> Dict[str, Any]:
    """Gather CPU, RAM, GPU, thread count, host, and versions.  Safe anywhere."""
    cpu_model = (
        _read_proc_cpu() or platform.processor() or platform.machine() or "Unknown CPU"
    )
    cpu_count = os.cpu_count() or 1

    ram_gb = _read_proc_ram_gb() or _psutil_ram_gb()
    ram_str = f"{ram_gb:.0f} GB" if ram_gb else "Unknown"

    gpu = _detect_gpu()

    omp = os.environ.get("OMP_NUM_THREADS", None)

    try:
        hostname = socket.gethostname() or "unknown"
    except OSError:
        hostname = "unknown"

    return {
        "cpu_model": cpu_model,
        "cpu_count": cpu_count,
        "ram_str": ram_str,
        "gpu": gpu,
        "omp_threads": omp,
        "hostname": hostname,
        "python": platform.python_version(),
        "pyscf": _pyscf_version(),
    }


@lru_cache(maxsize=1)
def get_system_info() -> Dict[str, Any]:
    """Lazy-cached version of collect_system_info().  Populated on first call."""
    return collect_system_info()


# ============================================================================
# Live run-status helpers
# ============================================================================


def emit_status(stream: Any, message: str) -> None:
    """Set the live run-status label via a progress stream, if it supports it.

    The run's ``_LogCapture`` exposes a ``set_status`` method; calc modules
    call this to update the status line during otherwise-silent phases (e.g. an
    optimizer step's SCF running at ``verbose=0``) WITHOUT appending a line to
    the log. No-op for plain streams (``sys.stdout``) — duck-typed, so calc
    modules stay decoupled from the widget layer.
    """
    setter = getattr(stream, "set_status", None)
    if setter is None:
        return
    try:
        setter(message)
    except Exception:  # noqa: BLE001 — status update is best-effort
        pass


def emit_progress(stream: Any, fraction: float) -> None:
    """Report a completion fraction (0..1) via a progress stream, if supported.

    Calc modules that know a real completion fraction (PES scan
    points, optimizer fmax-convergence trend) call this so the live ticker can
    show a *self-correcting* ``elapsed·(1−f)/f`` remaining-time estimate instead
    of the static total. Duck-typed on ``stream.set_progress_fraction`` — a
    no-op for plain streams, keeping calc modules decoupled from the widget layer.
    """
    setter = getattr(stream, "set_progress_fraction", None)
    if setter is None:
        return
    try:
        setter(fraction)
    except Exception:  # noqa: BLE001 — progress is best-effort
        pass


def format_elapsed(seconds: float) -> str:
    """Compact elapsed-time label for the live ticker: ``0:42`` / ``1:03:22``."""
    if seconds < 0:
        seconds = 0.0
    s = int(seconds)
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    if h:
        return f"{h}:{m:02d}:{sec:02d}"
    return f"{m}:{sec:02d}"


# ============================================================================
# Duration formatter
# ============================================================================


def _fmt_duration(seconds: float) -> str:
    """Format a duration in seconds as HH:MM:SS.t"""
    if seconds < 0:
        seconds = 0.0
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = seconds % 60
    return f"{h:02d}:{m:02d}:{s:04.1f}"


# ============================================================================
# Header
# ============================================================================

_CALC_TYPE_LABELS: Dict[str, str] = {
    "single_point": "Single Point Energy",
    "geometry_opt": "Geometry Optimization",
    "frequency": "Frequency Analysis",
    "tddft": "TD-DFT (UV-Vis)",
    "nmr": "NMR Shielding",
    "pes_scan": "PES Scan",
    "reorganization_energy": "Reorganization Energy (4-point)",
}


def _split_method_functional(
    method: str, multiplicity: int
) -> tuple[str, Optional[str]]:
    """Split the user's method selection into (wf-method, functional).

    HF / post-HF selections are shown verbatim with no functional. A DFT
    functional is reported as its Kohn-Sham class (RKS closed-shell / UKS
    open-shell) plus the functional name, matching PySCF's auto-dispatch.
    """
    if method.upper() in _NON_DFT_METHODS:
        return method, None
    return ("RKS" if multiplicity <= 1 else "UKS"), method


def _row(label: str, value: Any) -> str:
    """One aligned ``  Label           : value`` header row."""
    return f"  {label:<16}: {value}"


def format_log_header(
    *,
    formula: str,
    method: str,
    basis: str,
    calc_type: str,
    timestamp: Optional[str] = None,
    n_atoms: Optional[int] = None,
    multiplicity: int = 1,
    solvent: Optional[str] = None,
    output_dir: Optional[str] = None,
    calc_id: Optional[str] = None,
    starting_energy: Optional[float] = None,
    density_fit: bool = False,
    engine: str = "PySCF",
) -> str:
    """Return a formatted header string to prepend to calculation log output.

    Core args (formula/method/basis/calc_type) are required; the rest add
    run-provenance rows (host, versions, device, solvation, output dir, …) and
    default to sensible placeholders so callers can pass only what they know at
    header-write time.
    """
    sysinfo = get_system_info()

    if timestamp is None:
        timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    if calc_id is None:
        calc_id = uuid.uuid4().hex[:8]

    ct_label = _CALC_TYPE_LABELS.get(calc_type, calc_type.replace("_", " ").title())
    wf_method, functional = _split_method_functional(method, multiplicity)

    gpu = sysinfo["gpu"]
    if gpu:
        mem = f"  |  {gpu['mem_mb']} MB" if gpu.get("mem_mb") else ""
        drv = f"  |  Driver {gpu['driver']}" if gpu.get("driver") else ""
        device = f"GPU — {gpu['name']}{mem}{drv}"
    else:
        device = "CPU"

    omp = sysinfo["omp_threads"]
    omp_str = (
        f"OMP_NUM_THREADS={omp}" if omp else f"not set  (cores: {sysinfo['cpu_count']})"
    )

    structure = formula if n_atoms is None else f"{formula}  ({n_atoms} atoms)"
    start_e = (
        f"{starting_energy:.8f} Ha"
        if starting_energy is not None
        else "— (available after the first SCF)"
    )

    lines = [
        "",
        _SEP,
        "",
        *_ASCII_LOGO_LINES,
        "",
        "  Quantum Chemistry Interface",
        _SEP,
        _row("Calculation ID", calc_id),
        _row("Timestamp", timestamp),
        _row("Host", sysinfo.get("hostname", "unknown")),
        _row(
            "Python",
            f"{sysinfo.get('python', '?')}   |   Engine: {engine}",
        ),
        _row("Device", device),
        _row(
            "Machine",
            f"{sysinfo['cpu_model']}  |  {sysinfo['cpu_count']} cores  "
            f"|  RAM: {sysinfo['ram_str']}",
        ),
        _row("Threads", omp_str),
        _SUB,
        _row("Method", wf_method),
        _row("Functional", functional or "—"),
        _row("Basis Set", basis),
        _row(
            "Density fitting",
            "RI — approximate 2-electron integrals" if density_fit else "None (exact)",
        ),
        _row("Solvation", f"PCM ({solvent})" if solvent else "None"),
        _row("Job Type", ct_label),
        _SUB,
        _row("Input Structure", structure),
        _row("Starting Energy", start_e),
        _SUB,
        _row("Output directory", output_dir or "—"),
        _row("Export formats", _EXPORT_FORMATS),
        _SEP,
        "",
    ]
    return "\n".join(lines)


# ============================================================================
# Footer
# ============================================================================


# A converged HOMO-LUMO gap wider than this (eV) means any earlier
# "HOMO == LUMO" degeneracy warning described a pre-convergence density, not the
# result — see _extract_warnings. Small enough that a genuinely (near-)degenerate
# converged state stays below it and keeps its warning.
_DEGENERACY_GAP_THRESHOLD_EV: float = 0.1


def _is_homo_lumo_degeneracy_warning(lower: str) -> bool:
    """True for PySCF's ``get_occ`` 'HOMO x == LUMO y' degeneracy warning."""
    return "homo" in lower and "== lumo" in lower


def _extract_warnings(
    log_text: str, *, converged_gap_ev: float | None = None
) -> list[str]:
    """Return list of unique warning/error lines found in log_text.

    PySCF's ``get_occ`` emits ``HOMO <x> == LUMO <y>`` on *every* density it
    sees — including the ``minao`` initial guess, before SCF iteration 1. For a
    transition-metal complex the bare initial guess has a near-degenerate d
    manifold with no ligand field yet, so this warning fires even when the SCF
    then converges to a perfectly healthy gap (observed on ferrocene: the digest
    showed ``HOMO == LUMO`` right beneath a converged 2.98 eV gap — a false
    alarm). When *converged_gap_ev* is provided and comfortably non-degenerate
    (> ``_DEGENERACY_GAP_THRESHOLD_EV``), such lines are dropped as transient:
    they describe a pre-convergence density, not the result. A genuinely
    (near-)degenerate converged state has a small gap and keeps its warning.
    """
    drop_degeneracy = (
        converged_gap_ev is not None and converged_gap_ev > _DEGENERACY_GAP_THRESHOLD_EV
    )
    seen: set[str] = set()
    found = []
    for line in log_text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        lower = stripped.lower()
        if _DIGEST_KEYWORDS.search(lower):
            if drop_degeneracy and _is_homo_lumo_degeneracy_warning(lower):
                continue
            if stripped not in seen:
                seen.add(stripped)
                found.append(stripped)
    return found


# Whole-word keywords for the warnings digest. A bare substring test also
# flagged identifiers that merely contain the letters ("error_tol",
# "terror", "unfailed") — audit DATA-17. "warn" stays a prefix so "warning",
# "warnings.warn" and "UserWarning" still match.
_DIGEST_KEYWORDS = re.compile(
    r"warn|\berrors?\b|\bfailed\b|\bnot converge|\bimaginary\b"
)


def format_log_footer(
    *,
    result: Any,
    wall_time: float,
    cpu_time: float,
    log_text: str = "",
    success: bool = True,
) -> str:
    """Return a formatted footer string to append to calculation log output.

    Args:
        result: Any result dataclass (SessionResult, OptResult, FreqResult, etc.)
            or None if the calculation failed.
        wall_time: Elapsed wall-clock seconds.
        cpu_time: Elapsed process CPU seconds.
        log_text: The log body text to scan for warnings.
        success: Whether the calculation completed without an exception.
    """
    from .session_calc import HARTREE_TO_EV  # local import — avoids circular deps

    lines: list[str] = ["", _SEP, "  ── Result " + "─" * (_WIDTH - 12)]

    # Hoisted: used by the warnings digest below, which runs whether or not
    # ``result`` is present.
    gap_ev: float | None = None

    if result is not None:
        converged = getattr(result, "converged", None)
        n_iter = getattr(result, "n_iterations", None)
        energy = getattr(result, "energy_hartree", None)
        gap_ev = getattr(result, "homo_lumo_gap_ev", None)
        zpve = getattr(result, "zpve_hartree", None)
        n_steps = getattr(result, "n_steps", None)  # OptResult

        # Convergence line. .converged on several result
        # types now folds in more than the reference SCF (CCSD's own
        # amplitude convergence, TD-DFT's per-root convergence, the
        # Hessian/harmonic-analysis step actually completing), so this must
        # not claim "SCF" specifically — that would misleadingly blame the
        # reference SCF for e.g. a Hessian failure with a converged SCF.
        if converged is not None:
            tick = "✓" if converged else "✗"
            conv_word = "converged" if converged else "did NOT converge"
            iter_str = f"  |  Iterations: {n_iter}" if n_iter is not None else ""
            lines.append(f"  {tick} Result {conv_word}{iter_str}")
        if n_steps is not None:
            lines.append(f"    Geometry optimization: {n_steps} steps")

        # Energy
        if energy is not None:
            ev = energy * HARTREE_TO_EV
            lines.append(f"    Energy:        {energy:.8f} Ha  ({ev:.4f} eV)")

        # HOMO-LUMO gap
        if gap_ev is not None:
            lines.append(f"    HOMO-LUMO gap: {gap_ev:.4f} eV")

        # ZPVE (frequency only)
        if zpve is not None and zpve != 0.0:
            lines.append(
                f"    ZPVE:          {zpve:.6f} Ha  ({zpve * HARTREE_TO_EV:.4f} eV)"
            )

        # Imaginary frequencies (FreqResult)
        n_imag = None
        try:
            n_imag = result.n_imaginary_modes()  # type: ignore[attr-defined]
        except AttributeError:
            pass
        if n_imag is not None and n_imag > 0:
            lines.append(
                f"    ⚠ {n_imag} imaginary frequency mode(s) — geometry may not be a true minimum"
            )

    # Timing section
    lines.append("  ── Timing " + "─" * (_WIDTH - 12))
    wall_str = _fmt_duration(wall_time)
    cpu_str = _fmt_duration(cpu_time)
    ratio = cpu_time / wall_time if wall_time > 0 else 0.0
    lines.append(
        f"    Wall time: {wall_str}    CPU time: {cpu_str}    CPU/Wall: {ratio:.1f}×"
    )

    # Warnings digest
    lines.append("  ── Warnings Digest " + "─" * (_WIDTH - 22))
    warnings = _extract_warnings(log_text, converged_gap_ev=gap_ev)
    if warnings:
        for w in warnings[:10]:  # cap at 10
            # Truncate very long lines
            w_disp = w if len(w) <= 74 else w[:71] + "..."
            lines.append(f"    ⚠ {w_disp}")
        if len(warnings) > 10:
            lines.append(f"    ... and {len(warnings) - 10} more (see full log)")
    else:
        lines.append("    (none)")

    # Final status line
    lines.append(_SEP)
    if success:
        lines.append("  ✓ Calculation completed successfully.")
    else:
        lines.append("  ✗ Calculation ended with errors — see log above.")
    lines.append(_SEP)
    lines.append("")

    return "\n".join(lines)
