"""Crystal (periodic) requests for ``quantui submit`` and the batch worker.

M-QE, QE.9. A periodic request is an ordinary :class:`CalculationRequest`
whose ``molecule`` dict is :meth:`quantui.periodic.Crystal.to_dict` (it has a
``cell``). The batch worker runs it with Quantum ESPRESSO
(:func:`quantui.periodic.run_qe`) inside the QE image, and the app saves the
result under ``<results>/crystals/`` like a Crystals-tab run.

Inputs accepted by ``quantui submit``:

* a structure file: CIF, POSCAR/CONTCAR/``.vasp``, XSF, extended XYZ with a
  lattice (``.extxyz``), or a pw.x input (``.pwi`` / ``.in``);
* ``library:<key>``, a crystal from QuantUI's library (``library:Si``);
* request JSON whose ``molecule`` has a ``cell``.
"""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .base import PERIODIC_CALC_TYPES, CalculationRequest
from .batch_input import BatchInputError

LIBRARY_PREFIX = "library:"
#: Suffixes read as crystal structures (``.xyz`` stays molecular: a crystal
#: in XYZ form needs the extended-XYZ lattice, so it is ``.extxyz`` here).
CRYSTAL_SUFFIXES = frozenset(
    {".cif", ".vasp", ".poscar", ".xsf", ".pwi", ".in", ".extxyz"}
)
_VASP_NAMES = frozenset({"POSCAR", "CONTCAR"})

#: Options the worker passes to ``run_qe`` (see quantui.engines.qe_engine);
#: ``kpoints`` (a preset name) is turned into the two spacings at submit.
PERIODIC_OPTION_KEYS = frozenset(
    {
        "kspacing",
        "dos_kspacing",
        "kgrid",
        "dos_kgrid",
        "band_npoints",
        "ecutwfc",
        "ecutrho",
        "occupations",
        "degauss_ry",
        "spin_polarized",
        "conv_thr",
        "dos_sigma_ev",
        "mpi_procs",
        "timeout_s",
    }
)
PERIODIC_METHOD = "PBE"
PERIODIC_BASIS = "SSSP-efficiency"


class PeriodicInputError(BatchInputError):
    """A crystal input ``quantui submit`` cannot turn into a request."""


def is_crystal_input(path: Path) -> bool:
    """True when *path* names a crystal: ``library:<key>`` or a structure file."""
    text = str(path)
    if text.startswith(LIBRARY_PREFIX):
        return True
    p = Path(path)
    return p.suffix.lower() in CRYSTAL_SUFFIXES or p.name.upper() in _VASP_NAMES


def _label(text: str) -> str:
    import re

    label = re.sub(r"[^A-Za-z0-9_.-]+", "_", text)
    return re.sub(r"\.{2,}", ".", label).strip("_.-") or "crystal"


def load_crystal_input(path: Path) -> Any:
    """The :class:`~quantui.periodic.Crystal` *path* names."""
    from quantui.periodic import CRYSTAL_LIBRARY, CrystalError, build_crystal
    from quantui.periodic import load_crystal as _load

    text = str(path)
    try:
        if text.startswith(LIBRARY_PREFIX):
            key = text[len(LIBRARY_PREFIX) :].strip()
            if key not in CRYSTAL_LIBRARY:
                raise PeriodicInputError(
                    f"unknown library crystal {key!r}; choose one of "
                    f"{', '.join(sorted(CRYSTAL_LIBRARY))}."
                )
            return build_crystal(key)
        return _load(Path(path))
    except CrystalError as exc:
        raise PeriodicInputError(str(exc)) from exc


def kpoint_preset_options(name: str) -> Dict[str, float]:
    """``{"kspacing", "dos_kspacing"}`` for a Crystals-tab k-point preset."""
    from quantui.config import PERIODIC_KPOINT_PRESETS

    for key, (scf, dos) in PERIODIC_KPOINT_PRESETS.items():
        if key.lower() == str(name).strip().lower():
            return {"kspacing": scf, "dos_kspacing": dos}
    raise PeriodicInputError(
        f"unknown k-point preset {name!r}; choose one of "
        f"{', '.join(PERIODIC_KPOINT_PRESETS)}."
    )


def request_from_crystal(
    path: Path,
    *,
    calc_type: Optional[str],
    method: Optional[str] = None,
    basis: Optional[str] = None,
    charge: Optional[int] = None,
    solvent: Optional[str] = None,
    options: Optional[Dict[str, Any]] = None,
    force: bool = False,
) -> Tuple[CalculationRequest, List[str]]:
    """Build a periodic request from a structure file or ``library:<key>``."""
    if not calc_type:
        raise PeriodicInputError(
            f"{path}: a crystal input needs --calc ({', '.join(PERIODIC_CALC_TYPES)})."
        )
    crystal = load_crystal_input(path)
    text = str(path)
    stem = (
        text[len(LIBRARY_PREFIX) :]
        if text.startswith(LIBRARY_PREFIX)
        else Path(path).stem or Path(path).name
    )
    label = _label(stem)
    molecule = crystal.to_dict()
    molecule["label"] = label
    request = CalculationRequest(
        request_id=f"{label[:40]}-{uuid.uuid4().hex[:8]}",
        calc_type=calc_type,
        method=method or PERIODIC_METHOD,
        basis=basis or PERIODIC_BASIS,
        charge=0 if charge is None else int(charge),
        multiplicity=1,
        molecule=molecule,
        options=dict(options or {}),
        solvent=solvent,
        run_context={
            "source_file": (
                Path(text).name if not text.startswith(LIBRARY_PREFIX) else text
            )
        },
    )
    if crystal.magnetic_moments is not None:
        request.options.setdefault("spin_polarized", True)
    warnings = check_periodic_request(request, force)
    return request, warnings


def check_periodic_request(
    request: CalculationRequest, force: bool = False
) -> List[str]:
    """Refuse what the QE worker would refuse; normalise the options.

    Returns warnings (unknown option keys under *force*).
    """
    from quantui.engines.qe_engine import QE_METHODS, QE_PSEUDO_FAMILIES
    from quantui.periodic import Crystal, CrystalError

    if request.calc_type not in PERIODIC_CALC_TYPES:
        raise PeriodicInputError(
            f"calc_type {request.calc_type!r} is not available for crystals; "
            f"choose one of {', '.join(PERIODIC_CALC_TYPES)}."
        )
    if request.method.upper() not in QE_METHODS:
        raise PeriodicInputError(
            f"method {request.method!r}: crystals run with PBE only (the SSSP "
            "pseudopotentials are PBE)."
        )
    request.method = request.method.upper()
    if request.basis not in QE_PSEUDO_FAMILIES:
        raise PeriodicInputError(
            f"basis {request.basis!r}: crystals use plane waves with the "
            f"{', '.join(QE_PSEUDO_FAMILIES)} pseudopotentials; leave --basis out."
        )
    if int(request.charge) != 0 or int(request.molecule.get("charge", 0) or 0) != 0:
        raise PeriodicInputError("charged unit cells are not supported; use charge 0.")
    if request.solvent:
        raise PeriodicInputError("implicit solvent is not available for crystals.")
    try:
        crystal = Crystal.from_dict(request.molecule)
    except (CrystalError, TypeError, ValueError) as exc:
        raise PeriodicInputError(f"molecule: {exc}") from exc
    if crystal.n_atoms < 1:
        raise PeriodicInputError("the crystal has no atoms.")
    try:
        from quantui.periodic.pseudo import sssp_table

        table = sssp_table()
        missing = [e for e in crystal.elements if e not in table]
    except Exception:  # noqa: BLE001 — the worker reports it then
        missing = []
    if missing:
        raise PeriodicInputError(f"no SSSP pseudopotential for {', '.join(missing)}.")
    opts = request.options
    if "kpoints" in opts:
        opts.update(kpoint_preset_options(str(opts.pop("kpoints"))))
    if "spin_polarized" in opts and not isinstance(opts["spin_polarized"], bool):
        word = str(opts["spin_polarized"]).strip().lower()
        if word in ("1", "true", "yes", "on"):
            opts["spin_polarized"] = True
        elif word in ("0", "false", "no", "off"):
            opts["spin_polarized"] = False
        else:
            raise PeriodicInputError(
                f"option spin_polarized={opts['spin_polarized']!r} must be true or false."
            )
    for key in ("kgrid", "dos_kgrid"):
        if key in opts:
            grid = opts[key]
            if (
                not isinstance(grid, (list, tuple))
                or len(grid) != 3
                or not all(isinstance(n, int) and n >= 1 for n in grid)
            ):
                raise PeriodicInputError(
                    f"option {key} must be three positive whole numbers, e.g. [6,6,6]."
                )
    unknown = sorted(k for k in opts if k not in PERIODIC_OPTION_KEYS)
    if not unknown:
        return []
    text = (
        f"option(s) {', '.join(unknown)} are not read by a crystal job "
        f"(it reads {', '.join(sorted(PERIODIC_OPTION_KEYS))})."
    )
    if force:
        return [text]
    raise PeriodicInputError(text + " Use --force to submit anyway.")


def estimate_periodic_resources(request: CalculationRequest) -> Dict[str, Any]:
    """Cores / memory / walltime for a crystal job.

    pw.x parallelises over plane waves and k-points with MPI, so cores grow
    with the cell; memory with atoms; time with the steps run and spin.
    Coarse on purpose (the Crystals-tab library runs in seconds to minutes
    on 4 cores); sites tune it against sacct like the molecular estimate.
    """
    from . import cluster_config as cfg

    nat = len(request.molecule.get("atoms") or [])
    cores = 4 if nat <= 4 else 8 if nat <= 16 else 16
    cores = min(cores, cfg.MAX_CORES)
    memory_gb = min(
        4 if nat <= 4 else 8 if nat <= 16 else 16, cfg.ESTIMATE_MAX_MEMORY_GB
    )
    hours = {"single_point": 0.5, "dos": 1.0, "band_structure": 1.0, "bands_dos": 1.0}
    h = hours.get(request.calc_type, 1.0)
    if nat > 16:
        h *= 2
    if request.options.get("spin_polarized") or request.molecule.get(
        "magnetic_moments"
    ):
        h *= 2
    walltime = (
        "00:30:00"
        if h <= 0.5
        else "01:00:00" if h <= 1 else "02:00:00" if h <= 2 else "04:00:00"
    )
    return {"cores": cores, "memory_gb": memory_gb, "walltime": walltime}


__all__ = [
    "CRYSTAL_SUFFIXES",
    "LIBRARY_PREFIX",
    "PERIODIC_OPTION_KEYS",
    "PeriodicInputError",
    "check_periodic_request",
    "estimate_periodic_resources",
    "is_crystal_input",
    "kpoint_preset_options",
    "load_crystal_input",
    "request_from_crystal",
]
