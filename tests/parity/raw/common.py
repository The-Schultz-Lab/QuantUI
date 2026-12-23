"""Shared helpers for the raw-engine recipes (no QuantUI imports)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

HARTREE_TO_EV = 27.211386245988  # CODATA 2018
BOHR_TO_ANGSTROM = 0.529177210903  # CODATA 2018
RY_TO_EV = HARTREE_TO_EV / 2.0


class RawEngineError(RuntimeError):
    """The engine program failed; the message carries the tail of its output."""


def which(program: str) -> Optional[str]:
    return shutil.which(program)


def run_program(
    args: Sequence[str],
    cwd: Path,
    *,
    stdin_text: Optional[str] = None,
    stdout_file: Optional[str] = None,
    timeout_s: float = 3600.0,
    env: Optional[Dict[str, str]] = None,
) -> str:
    """Run *args* in *cwd*; return stdout (also saved to *stdout_file*)."""
    run_env = dict(os.environ)
    run_env.setdefault("OMP_NUM_THREADS", "1")
    # A raw run must not pick up QuantUI from the test process.
    run_env.pop("PYTHONPATH", None)
    if env:
        run_env.update(env)
    proc = subprocess.run(
        list(args),
        cwd=str(cwd),
        input=stdin_text,
        capture_output=True,
        text=True,
        timeout=timeout_s,
        env=run_env,
    )
    text = proc.stdout
    if stdout_file:
        (cwd / stdout_file).write_text(text + proc.stderr, encoding="utf-8")
    if proc.returncode != 0:
        tail = "\n".join((text + "\n" + proc.stderr).splitlines()[-30:])
        raise RawEngineError(
            f"{Path(args[0]).name} exited with {proc.returncode}:\n{tail}"
        )
    return text


def run_python_script(
    script: str, cwd: Path, *, timeout_s: float = 3600.0
) -> Dict[str, Any]:
    """Run *script* with this interpreter in isolated mode (``-I``).

    ``-I`` keeps the current folder and ``PYTHONPATH`` off ``sys.path``, so
    the script sees the installed engine packages only. The script must write
    its results to ``result.json`` in *cwd*.
    """
    path = cwd / "raw_job.py"
    path.write_text(script, encoding="utf-8")
    run_program(
        [sys.executable, "-I", path.name],
        cwd,
        stdout_file="raw_job.log",
        timeout_s=timeout_s,
    )
    return dict(json.loads((cwd / "result.json").read_text(encoding="utf-8")))


def homo_lumo_gap_ev(
    eps_alpha: Sequence[float],
    eps_beta: Sequence[float],
    n_alpha: int,
    n_beta: int,
) -> Optional[float]:
    """Lowest unoccupied minus highest occupied orbital energy over both spins."""
    homos: List[float] = []
    lumos: List[float] = []
    for eps, n in ((eps_alpha, n_alpha), (eps_beta, n_beta)):
        if n > 0:
            homos.append(float(eps[n - 1]))
        if n < len(eps):
            lumos.append(float(eps[n]))
    if not homos or not lumos:
        return None
    return (min(lumos) - max(homos)) * HARTREE_TO_EV
