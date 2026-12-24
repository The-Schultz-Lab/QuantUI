"""Run pw.x: SCF, then optionally a band path and a dense-grid DOS.

``run_qe`` is the headless entry point (notebooks, scripts, the QE engine
adapter). Each step writes ``<step>.in`` / ``<step>.out`` in the work folder
and keeps a copy of pw.x's XML as ``<step>.xml`` so a student can open every
file the run used.
"""

from __future__ import annotations

import datetime as _dt
import math
import os
import shlex
import shutil
import subprocess
import tempfile
import threading
import time
from dataclasses import replace
from pathlib import Path
from typing import IO, Any, Callable, Dict, List, Optional, Sequence, Tuple

from ..cancellation import CalcCancelled, cancel_check_from_stream
from .analysis import (
    DEFAULT_DOS_SIGMA_EV,
    BandGap,
    band_gap,
    gaussian_dos,
    occupied_band_counts,
)
from .kpoints import (
    DEFAULT_BAND_NPOINTS,
    DEFAULT_DOS_KSPACING,
    DEFAULT_SCF_KSPACING,
    band_path,
    kgrid_from_spacing,
)
from .pseudo import choose_pseudopotentials
from .pw_input import DEFAULT_DEGAUSS_RY, PwSettings, write_pw_input
from .qe_xml import QEXMLData, parse_qe_xml, xml_path
from .results import BandStructure, PeriodicResult
from .structure import Crystal

#: calc_type → which steps run after the SCF.
PERIODIC_CALC_STEPS: Dict[str, Tuple[bool, bool]] = {
    "single_point": (False, False),
    "band_structure": (True, False),
    "dos": (False, True),
    "bands_dos": (True, True),
}

PW_COMMAND_ENV = "QUANTUI_PW_COMMAND"
_MPI_LAUNCHERS = ("mpirun", "mpiexec", "srun")


class PwRunError(RuntimeError):
    """pw.x exited with an error."""

    def __init__(self, message: str, *, user_message: str, output_tail: str = ""):
        super().__init__(message)
        self.user_message = user_message
        self.output_tail = output_tail


def pw_command(
    explicit: Optional[str] = None, *, mpi_procs: Optional[int] = None
) -> Optional[List[str]]:
    """The pw.x command line, or ``None`` when pw.x cannot be found.

    Order: *explicit*, ``$QUANTUI_PW_COMMAND`` (may include a launcher, e.g.
    ``"mpirun -np 4 pw.x"``), then ``pw.x`` on PATH. *mpi_procs* > 1 adds
    ``mpirun -np N`` unless the command already starts with a launcher.
    """
    raw = explicit or os.environ.get(PW_COMMAND_ENV) or ""
    parts = shlex.split(raw) if raw else ["pw.x"]
    exe_index = 0
    while exe_index < len(parts) and (
        Path(parts[exe_index]).name in _MPI_LAUNCHERS
        or parts[exe_index].startswith("-")
        or (exe_index > 0 and parts[exe_index - 1] in ("-np", "-n", "--ntasks"))
    ):
        exe_index += 1
    if exe_index >= len(parts):
        return None
    exe = shutil.which(parts[exe_index])
    if exe is None:
        return None
    parts[exe_index] = exe
    has_launcher = Path(parts[0]).name in _MPI_LAUNCHERS
    if mpi_procs and int(mpi_procs) > 1 and not has_launcher:
        launcher = mpi_launcher(exe) or "mpirun"
        parts = [launcher, "-np", str(int(mpi_procs))] + parts
    return parts


def mpi_launcher(pw_exe: Optional[str] = None) -> Optional[str]:
    """The ``mpirun`` to start pw.x with, or ``None`` when there is none.

    Prefers the ``mpirun`` in the same folder as *pw_exe*: pw.x must be
    started by the MPI it was built against, and in the QuantUI + QE image
    that one lives beside pw.x, off ``PATH`` (DEC-040). Falls back to
    ``mpirun`` on ``PATH``.
    """
    if pw_exe:
        sibling = Path(pw_exe).parent / "mpirun"
        if sibling.is_file() and os.access(sibling, os.X_OK):
            return str(sibling)
    return shutil.which("mpirun")


def default_mpi_procs(cmd: Optional[Sequence[str]] = None) -> int:
    """MPI process count to offer by default: the session's cores.

    Uses the CPUs this session may use (Slurm allocation, then CPU affinity,
    then the machine's count; see ``available_cpu_count``). Returns 1 when
    pw.x is missing or no ``mpirun`` can be found, since pw.x then runs serially.
    """
    from ..freq_ir_workers import available_cpu_count

    if cmd is None:
        cmd = pw_command()
    if not cmd:
        return 1
    if Path(cmd[0]).name not in _MPI_LAUNCHERS and mpi_launcher(cmd[-1]) is None:
        return 1
    return max(1, int(available_cpu_count()))


def _pw_error_message(text: str) -> str:
    """Pull pw.x's own error box ("Error in routine …") out of its output."""
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if "Error in routine" in line:
            msg = [line.strip()]
            for nxt in lines[i + 1 : i + 4]:
                if set(nxt.strip()) <= {"%"}:
                    break
                msg.append(nxt.strip())
            return " ".join(m for m in msg if m)
    return ""


def run_pw(
    command: Sequence[str],
    workdir: Path,
    name: str,
    input_text: str,
    *,
    stream: Optional[IO[str]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
    timeout_s: Optional[float] = None,
    env: Optional[Dict[str, str]] = None,
) -> str:
    """Run one pw.x step; return its full text output.

    Output lines are copied to *stream* as they arrive. *cancel_check*
    returning True stops pw.x and raises :class:`CalcCancelled`.
    """
    in_file = workdir / f"{name}.in"
    out_file = workdir / f"{name}.out"
    in_file.write_text(input_text, encoding="utf-8")
    run_env = dict(os.environ)
    run_env.setdefault("OMP_NUM_THREADS", "1")
    if env:
        run_env.update(env)
    collected: List[str] = []
    with open(out_file, "w", encoding="utf-8") as out_fh:
        proc = subprocess.Popen(
            list(command) + ["-in", in_file.name],
            cwd=str(workdir),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            text=True,
            bufsize=1,
            env=run_env,
        )

        def pump() -> None:
            assert proc.stdout is not None
            for line in proc.stdout:
                collected.append(line)
                out_fh.write(line)
                if stream is not None:
                    try:
                        stream.write(line)
                    except (
                        Exception
                    ):  # noqa: BLE001 — a closed log must not kill the run
                        pass

        reader = threading.Thread(target=pump, daemon=True)
        reader.start()
        start = time.monotonic()
        try:
            while True:
                try:
                    proc.wait(timeout=0.25)
                    break
                except subprocess.TimeoutExpired:
                    pass
                if cancel_check is not None and cancel_check():
                    raise CalcCancelled()
                if timeout_s is not None and time.monotonic() - start > timeout_s:
                    raise PwRunError(
                        f"pw.x ({name}) exceeded {timeout_s:.0f} s",
                        user_message=(
                            f"The {name} step ran longer than the "
                            f"{timeout_s:.0f} s limit and was stopped."
                        ),
                    )
        except BaseException:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            raise
        finally:
            reader.join(timeout=5)
    text = "".join(collected)
    if proc.returncode != 0 or "JOB DONE" not in text:
        detail = _pw_error_message(text)
        crash = workdir / "CRASH"
        if not detail and crash.is_file():
            detail = _pw_error_message(crash.read_text(errors="replace"))
        tail = "".join(collected[-25:])
        raise PwRunError(
            f"pw.x ({name}) failed with exit code {proc.returncode}: {detail}",
            user_message=(
                f"Quantum ESPRESSO stopped during the {name} step"
                + (f": {detail}" if detail else ". See the run log for details.")
            ),
            output_tail=tail,
        )
    return text


#: pw.x errors from the Davidson solver — its dense subspace step (overlap
#: matrix not positive definite) or unconverged bands in a non-self-consistent
#: step — which conjugate-gradient diagonalization usually avoids.
_DIAG_FAILURES = (
    "cdiaghg",
    "rdiaghg",
    "S matrix not positive definite",
    "too many bands are not converged",
)


def _run_step(
    command: Sequence[str],
    workdir: Path,
    name: str,
    make_input: Callable[[PwSettings], str],
    settings: PwSettings,
    warnings: List[str],
    **kwargs: Any,
) -> None:
    """Run one step; retry once with CG diagonalization if Davidson fails."""
    try:
        run_pw(command, workdir, name, make_input(settings), **kwargs)
    except PwRunError as exc:
        if settings.diagonalization == "cg" or not any(
            key in str(exc) for key in _DIAG_FAILURES
        ):
            raise
        _note(
            kwargs.get("stream"),
            f"\n{name}: Davidson diagonalization failed; retrying with CG.",
        )
        warnings.append(
            f"The {name} step was rerun with conjugate-gradient diagonalization "
            "after the default (Davidson) solver failed."
        )
        run_pw(
            command,
            workdir,
            name,
            make_input(replace(settings, diagonalization="cg")),
            **kwargs,
        )


def _bands_needed(scf: QEXMLData) -> int:
    """Bands for the band/DOS steps: occupied + ~30 % (≥ 4) empty."""
    nocc = math.ceil(scf.nelec / 2.0)
    return max(scf.nbnd, nocc + max(4, math.ceil(0.3 * nocc)))


def _note(stream: Optional[IO[str]], text: str) -> None:
    if stream is None:
        return
    try:
        stream.write(text + "\n")
    except Exception:  # noqa: BLE001 — logging is best effort
        pass


def run_qe(
    crystal: Crystal,
    calc_type: str = "single_point",
    *,
    method: str = "PBE",
    workdir: Optional[str] = None,
    pw_command_line: Optional[str] = None,
    mpi_procs: Optional[int] = None,
    pseudo_dir: Optional[str] = None,
    ecutwfc: Optional[float] = None,
    ecutrho: Optional[float] = None,
    kgrid: Optional[Sequence[int]] = None,
    kspacing: float = DEFAULT_SCF_KSPACING,
    dos_kgrid: Optional[Sequence[int]] = None,
    dos_kspacing: float = DEFAULT_DOS_KSPACING,
    band_npoints: int = DEFAULT_BAND_NPOINTS,
    band_path_string: Optional[str] = None,
    occupations: str = "smearing",
    degauss_ry: float = DEFAULT_DEGAUSS_RY,
    spin_polarized: Optional[bool] = None,
    conv_thr: Optional[float] = None,
    dos_sigma_ev: float = DEFAULT_DOS_SIGMA_EV,
    stream: Optional[IO[str]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
    timeout_s: Optional[float] = None,
    keep_scratch: bool = True,
) -> PeriodicResult:
    """Run a periodic PBE calculation with pw.x and collect the results.

    *calc_type* is ``single_point`` (SCF), ``band_structure`` (SCF + band
    path), ``dos`` (SCF + dense-grid DOS) or ``bands_dos`` (all three).
    ``keep_scratch=False`` deletes pw.x's ``tmp/`` folder (wavefunctions and
    charge density, the bulk of the disk use) once the run has finished; the
    inputs, logs, XML copies and ``result.json`` stay.
    """
    if calc_type not in PERIODIC_CALC_STEPS:
        raise ValueError(
            f"Unknown periodic calculation {calc_type!r}; "
            f"choose one of {', '.join(PERIODIC_CALC_STEPS)}."
        )
    do_bands, do_dos = PERIODIC_CALC_STEPS[calc_type]
    if cancel_check is None and stream is not None:
        cancel_check = cancel_check_from_stream(stream)
    command = pw_command(pw_command_line, mpi_procs=mpi_procs)
    if command is None:
        raise PwRunError(
            "pw.x not found",
            user_message=(
                "Quantum ESPRESSO (pw.x) is not installed or not on PATH. "
                "Install it with 'conda install -c conda-forge qe sssp', or set "
                "QUANTUI_PW_COMMAND."
            ),
        )
    if spin_polarized is None:
        spin_polarized = crystal.magnetic_moments is not None

    pseudos = choose_pseudopotentials(
        crystal.elements,
        pseudo_dir=pseudo_dir,
        pw_command=command[-1],
        ecutwfc=ecutwfc,
        ecutrho=ecutrho,
    )
    grid = (
        tuple(int(n) for n in kgrid)
        if kgrid is not None
        else kgrid_from_spacing(crystal, kspacing)
    )
    if len(grid) != 3 or min(grid) < 1:
        raise ValueError("kgrid needs three positive integers.")
    if workdir is None:
        workdir = tempfile.mkdtemp(prefix="quantui-qe-")
    wd = Path(workdir)
    wd.mkdir(parents=True, exist_ok=True)

    nat = crystal.n_atoms
    settings = PwSettings(
        prefix="quantui",
        outdir="./tmp",
        functional=method,
        kgrid=grid,  # type: ignore[arg-type]
        occupations=occupations,
        degauss_ry=degauss_ry,
        spin_polarized=bool(spin_polarized),
        conv_thr=float(conv_thr) if conv_thr else max(1e-10, 1e-9 * nat),
    )
    warnings: List[str] = list(pseudos.warnings)
    started = _dt.datetime.now().strftime("%Y-%m-%d_%H-%M-%S-%f")
    t0 = time.monotonic()
    common: Dict[str, Any] = dict(
        stream=stream, cancel_check=cancel_check, timeout_s=timeout_s
    )

    _note(
        stream,
        f"── Quantum ESPRESSO: {crystal.label or crystal.get_formula()} "
        f"({crystal.get_formula()}, {nat} atoms) ──\n"
        f"{method} / {pseudos.family}; ecutwfc {pseudos.ecutwfc:g} Ry, "
        f"ecutrho {pseudos.ecutrho:g} Ry; k-grid {'×'.join(map(str, grid))}"
        + ("; spin-polarized" if spin_polarized else "")
        + f"\nWork folder: {wd}\n\n[1] SCF",
    )
    _run_step(
        command,
        wd,
        "scf",
        lambda st: write_pw_input(crystal, pseudos, st),
        settings,
        warnings,
        **common,
    )
    shutil.copyfile(xml_path(wd / "tmp", "quantui"), wd / "scf.xml")
    scf = parse_qe_xml(wd / "scf.xml")
    if scf.total_energy_ha is None:
        raise PwRunError(
            "no total energy in pw.x output",
            user_message="Quantum ESPRESSO finished without a total energy.",
        )
    if scf.converged is False:
        warnings.append("SCF did not converge; bands and DOS were skipped.")
        do_bands = do_dos = False

    n_occ = occupied_band_counts(
        scf.nelec, lsda=scf.lsda, total_magnetization=scf.total_magnetization
    )
    post = replace(settings, nbnd=_bands_needed(scf))

    bands: Optional[BandStructure] = None
    gap: Optional[BandGap] = None
    gap_source = ""
    step = 2
    fermi = scf.fermi_energy_ev
    if fermi is None and scf.homo_ev is not None:
        fermi = scf.homo_ev

    dos = None
    dos_grid: Optional[Tuple[int, int, int]] = None
    if do_dos:
        if dos_kgrid is not None:
            d1, d2, d3 = (int(n) for n in dos_kgrid)
            grid_dos = (d1, d2, d3)
        else:
            grid_dos = kgrid_from_spacing(crystal, dos_kspacing)
        dos_grid = grid_dos
        _note(
            stream,
            f"\n[{step}] Non-self-consistent DOS grid "
            f"{'×'.join(map(str, grid_dos))}",
        )
        step += 1
        nscf_settings = replace(post, kgrid=grid_dos)
        _run_step(
            command,
            wd,
            "nscf",
            lambda st: write_pw_input(crystal, pseudos, st, calculation="nscf"),
            nscf_settings,
            warnings,
            **common,
        )
        shutil.copyfile(xml_path(wd / "tmp", "quantui"), wd / "nscf.xml")
        nscf = parse_qe_xml(wd / "nscf.xml")
        if nscf.fermi_energy_ev is not None:
            fermi = nscf.fermi_energy_ev  # denser grid → better Fermi level
        dos = gaussian_dos(
            nscf.eigenvalues,
            nscf.weights,
            fermi_ev=fermi,
            sigma_ev=dos_sigma_ev,
        )
        gap = band_gap(nscf.eigenvalues, fermi, n_occupied=n_occ)
        gap_source = "DOS grid"

    if do_bands:
        path = band_path(crystal, npoints=band_npoints, path=band_path_string)
        _note(
            stream,
            f"\n[{step}] Band structure along {path.path} "
            f"({len(path.kpts)} k-points)",
        )
        kpts = path.kpts
        _run_step(
            command,
            wd,
            "bands",
            lambda st: write_pw_input(
                crystal, pseudos, st, calculation="bands", kpoints=kpts
            ),
            post,
            warnings,
            **common,
        )
        shutil.copyfile(xml_path(wd / "tmp", "quantui"), wd / "bands.xml")
        bxml = parse_qe_xml(wd / "bands.xml")
        bands = BandStructure(path=path, eigenvalues=bxml.eigenvalues, fermi_ev=fermi)
        path_gap = band_gap(bxml.eigenvalues, fermi, n_occupied=n_occ)
        # The path passes through the high-symmetry points; a uniform DOS grid
        # may still find a smaller gap off the path, so keep the smaller one.
        if (
            gap is None
            or gap.is_metal
            or (not path_gap.is_metal and path_gap.gap_ev <= gap.gap_ev)
        ):
            gap, gap_source = path_gap, "band path"

    if gap is None:
        gap = band_gap(scf.eigenvalues, fermi, n_occupied=n_occ)
        gap_source = "SCF grid"

    result = PeriodicResult(
        formula=crystal.get_formula(),
        label=crystal.label,
        structure=crystal.to_dict(),
        method=method,
        pseudo_family=pseudos.family,
        ecutwfc_ry=pseudos.ecutwfc,
        ecutrho_ry=pseudos.ecutrho,
        kgrid=grid,  # type: ignore[arg-type]
        occupations=occupations,
        degauss_ry=degauss_ry if occupations == "smearing" else None,
        spin_polarized=bool(spin_polarized),
        energy_hartree=float(scf.total_energy_ha),
        converged=bool(scf.converged),
        n_scf_steps=scf.n_scf_steps,
        fermi_ev=fermi,
        band_gap=gap,
        gap_source=gap_source,
        total_magnetization=scf.total_magnetization,
        bands=bands,
        dos=dos,
        dos_kgrid=dos_grid,
        calc_type=calc_type,
        workdir=str(wd),
        pw_version=scf.pw_version,
        wall_time_s=time.monotonic() - t0,
        warnings=warnings,
        timestamp=started,
    )
    result.save_json(wd / "result.json")
    if not keep_scratch:
        shutil.rmtree(wd / "tmp", ignore_errors=True)
    _note(stream, "\n" + "\n".join(result.summary_lines()))
    return result


__all__ = [
    "PERIODIC_CALC_STEPS",
    "PW_COMMAND_ENV",
    "PwRunError",
    "pw_command",
    "run_pw",
    "run_qe",
]
