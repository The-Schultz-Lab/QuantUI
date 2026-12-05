"""2-D relaxed potential energy surface scan.

Two internal coordinates (each a bond, angle or dihedral with its own atoms
and range) are driven over a grid. At every grid point both are held fixed
(ASE ``FixInternals``) while BFGS relaxes everything else, so each energy is
the lowest one the molecule can reach with those two coordinates set.

Points are visited in snake order — along coordinate 2 for the first value of
coordinate 1, back again for the next, and so on — so each constrained
optimization starts from the relaxed geometry of the grid point next to it.

The 1-D scan lives in :mod:`quantui.pes_scan`; this module reuses its
geometry helpers and its PySCF calculator.

Educational value
-----------------
* H2O O–H bond × H–O–H angle: an energy valley with a curved floor.
* A dihedral × dihedral map (e.g. two C–C rotations) shows how the
  conformers and the barriers between them sit on one surface.
"""

from __future__ import annotations

import io
import math
import sys
from dataclasses import dataclass
from typing import IO, Any, Dict, List, Optional, Sequence, Tuple

from .ase_bridge import ASE_AVAILABLE, atoms_to_molecule, molecule_to_atoms
from .molecule import Molecule
from .optimizer import _QuantUIPySCFCalc
from .pes_scan import _HARTREE_TO_KCAL, _moving_fragment, _set_bond_angle
from .session_calc import HARTREE_TO_EV

__all__ = [
    "MAX_2D_GRID_POINTS",
    "PESScan2DResult",
    "ScanAxis",
    "coordinate_deviation",
    "measure_coordinate",
    "pes_scan_2d_from_spectra",
    "run_pes_scan_2d",
    "scan_axes_from_options",
    "scan_2d_problems",
    "scan_axis_problems",
    "snake_order",
]

#: Largest grid (points of coordinate 1 × points of coordinate 2). Every grid
#: point is its own constrained optimization, so the cost grows with the
#: product; 400 (20 × 20) already means hundreds of SCF + gradient cycles.
MAX_2D_GRID_POINTS: int = 400

_N_ATOMS_FOR_TYPE: Dict[str, int] = {"bond": 2, "angle": 3, "dihedral": 4}


def coordinate_label(scan_type: str, atom_indices: Sequence[int]) -> str:
    """Axis label for one coordinate, 1-based atom numbers (``Bond 1–2 / Å``)."""
    idx = [int(i) + 1 for i in atom_indices]
    if scan_type == "bond":
        return f"Bond {idx[0]}–{idx[1]} / Å"
    if scan_type == "angle":
        return f"Angle {idx[0]}–{idx[1]}–{idx[2]} / °"
    return f"Dihedral {idx[0]}–{idx[1]}–{idx[2]}–{idx[3]} / °"


@dataclass
class ScanAxis:
    """One scanned coordinate: type, 0-based atoms, and a linear range.

    Values run from ``start`` to ``stop`` in ``steps`` evenly spaced points
    (Å for a bond, degrees for an angle or dihedral).
    """

    scan_type: str
    atom_indices: List[int]
    start: float
    stop: float
    steps: int

    @property
    def values(self) -> List[float]:
        import numpy as np

        return [float(v) for v in np.linspace(self.start, self.stop, int(self.steps))]

    @property
    def unit(self) -> str:
        return "Å" if self.scan_type == "bond" else "°"

    @property
    def label(self) -> str:
        return coordinate_label(self.scan_type, self.atom_indices)

    @property
    def name(self) -> str:
        """The label without its unit (``Bond 1–2``)."""
        return self.label.split(" / ")[0]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "scan_type": self.scan_type,
            "atom_indices": [int(i) for i in self.atom_indices],
            "start": float(self.start),
            "stop": float(self.stop),
            "steps": int(self.steps),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> ScanAxis:
        return cls(
            scan_type=str(data.get("scan_type", "bond")).lower(),
            atom_indices=[int(i) for i in data.get("atom_indices") or []],
            start=float(data["start"]),
            stop=float(data["stop"]),
            steps=int(data["steps"]),
        )


def scan_axes_from_options(options: dict) -> tuple:
    """The two :class:`~quantui.pes_scan_2d.ScanAxis` of a 2-D scan request.

    Coordinate 1 uses the 1-D scan's keys (``scan_type``, ``atom_indices``,
    ``start``, ``stop``, ``steps``); coordinate 2 the same keys with a
    ``scan2_`` prefix. Atom indices are 0-based.
    """
    axis1 = ScanAxis(
        scan_type=str(options.get("scan_type", "bond")).lower(),
        atom_indices=[int(i) for i in options.get("atom_indices") or [0, 1]],
        start=float(options.get("start", 0.5)),
        stop=float(options.get("stop", 2.0)),
        steps=int(options.get("steps", 5)),
    )
    axis2 = ScanAxis(
        scan_type=str(options.get("scan2_type", "angle")).lower(),
        atom_indices=[int(i) for i in options.get("scan2_atom_indices") or []],
        start=float(options.get("scan2_start", 0.0)),
        stop=float(options.get("scan2_stop", 0.0)),
        steps=int(options.get("scan2_steps", 5)),
    )
    return axis1, axis2


def scan_axis_problems(n_atoms: int, axis: ScanAxis, name: str = "") -> List[str]:
    """Human-readable problems with one coordinate (empty list = OK)."""
    prefix = f"{name}: " if name else ""
    st = axis.scan_type
    if st not in _N_ATOMS_FOR_TYPE:
        return [f"{prefix}the type must be bond, angle or dihedral (got {st!r})."]
    need = _N_ATOMS_FOR_TYPE[st]
    idx = list(axis.atom_indices)
    if len(idx) != need:
        return [f"{prefix}a {st} needs {need} atoms, got {len(idx)}."]
    problems: List[str] = []
    for i in idx:
        if not 0 <= i < n_atoms:
            problems.append(
                f"{prefix}atom {i + 1} is out of range (this molecule has "
                f"{n_atoms} atoms)."
            )
    if len(set(idx)) != len(idx):
        problems.append(f"{prefix}each atom of the coordinate must be different.")
    if int(axis.steps) < 2:
        problems.append(f"{prefix}at least 2 points are needed.")
    if st == "bond" and (axis.start <= 0 or axis.stop <= 0):
        problems.append(f"{prefix}bond lengths must be positive (Å).")
    if axis.start == axis.stop:
        problems.append(f"{prefix}Start and Stop must differ.")
    if st == "angle" and not (0.0 < axis.start < 180.0 and 0.0 < axis.stop < 180.0):
        problems.append(
            f"{prefix}an angle's Start and Stop must lie between 0° and 180° "
            "(180° itself is a straight line)."
        )
    return problems


def scan_2d_problems(n_atoms: int, axis1: ScanAxis, axis2: ScanAxis) -> List[str]:
    """Problems with a 2-D scan set-up (empty list = OK), grid cap included."""
    problems = scan_axis_problems(n_atoms, axis1, "Coordinate 1")
    problems += scan_axis_problems(n_atoms, axis2, "Coordinate 2")
    if axis1.scan_type == axis2.scan_type:
        a, b = list(axis1.atom_indices), list(axis2.atom_indices)
        if a == b or a == b[::-1]:
            problems.append(
                "The two coordinates are the same; choose two different ones."
            )
    n = int(axis1.steps) * int(axis2.steps)
    if n > MAX_2D_GRID_POINTS:
        problems.append(
            f"The grid has {int(axis1.steps)} × {int(axis2.steps)} = {n} points; "
            f"the limit is {MAX_2D_GRID_POINTS} (each point is a full "
            "constrained optimization). Use fewer points on one or both "
            "coordinates."
        )
    return problems


def measure_coordinate(
    atoms: Any, scan_type: str, atom_indices: Sequence[int]
) -> float:
    """Current value of a coordinate of an ASE ``Atoms`` (Å or degrees)."""
    i = [int(k) for k in atom_indices]
    if scan_type == "bond":
        return float(atoms.get_distance(i[0], i[1]))
    if scan_type == "angle":
        return float(atoms.get_angle(i[0], i[1], i[2]))
    return float(atoms.get_dihedral(i[0], i[1], i[2], i[3]))


def coordinate_deviation(scan_type: str, actual: float, target: float) -> float:
    """``|actual − target|``; angles compared on the circle (−170° = 190°)."""
    if scan_type == "bond":
        return abs(float(actual) - float(target))
    return abs((float(actual) - float(target) + 180.0) % 360.0 - 180.0)


def snake_order(n1: int, n2: int) -> List[Tuple[int, int]]:
    """Grid visiting order: row by row, every other row reversed.

    Consecutive points are always grid neighbours, so each constrained
    optimization starts from the geometry of the point next to it.
    """
    order: List[Tuple[int, int]] = []
    for i in range(int(n1)):
        cols = range(int(n2)) if i % 2 == 0 else range(int(n2) - 1, -1, -1)
        order.extend((i, j) for j in cols)
    return order


@dataclass
class PESScan2DResult:
    """Output of a 2-D relaxed scan.

    ``energies_grid[i][j]`` is the energy (Hartree) with coordinate 1 at
    ``values1[i]`` and coordinate 2 at ``values2[j]``; NaN marks a failed
    point. ``coordinates_list`` and ``energies_hartree`` hold the same grid
    flattened row by row — point ``i * len(values2) + j`` — which is the order
    of the saved trajectory, of the Trajectory panel's frames and of the
    plot's click target.
    """

    formula: str
    method: str
    basis: str
    axis1: ScanAxis
    axis2: ScanAxis
    values1: List[float]
    values2: List[float]
    energies_grid: List[List[float]]
    coordinates_list: List[Molecule]
    converged_all: bool
    # Both constrained coordinates measured on each relaxed geometry
    # (flattened like coordinates_list).
    measured: Optional[List[List[float]]] = None

    dimensions: int = 2
    scan_type: str = "2d"

    @property
    def atom_indices(self) -> List[List[int]]:
        return [list(self.axis1.atom_indices), list(self.axis2.atom_indices)]

    @property
    def energies_hartree(self) -> List[float]:
        return [e for row in self.energies_grid for e in row]

    def _finite(self) -> List[float]:
        return [e for e in self.energies_hartree if math.isfinite(e)]

    @property
    def energy_hartree(self) -> float:
        """Lowest energy on the grid (Hartree); NaN when every point failed."""
        finite = self._finite()
        return min(finite) if finite else float("nan")

    @property
    def energy_ev(self) -> float:
        return self.energy_hartree * HARTREE_TO_EV

    @property
    def converged(self) -> bool:
        return self.converged_all

    @property
    def n_steps(self) -> int:
        return len(self.values1) * len(self.values2)

    @property
    def min_grid_index(self) -> Optional[Tuple[int, int]]:
        """``(i, j)`` of the lowest point, ``None`` when every point failed."""
        best: Optional[Tuple[int, int]] = None
        best_e = math.inf
        for i, row in enumerate(self.energies_grid):
            for j, e in enumerate(row):
                if math.isfinite(e) and e < best_e:
                    best, best_e = (i, j), e
        return best

    @property
    def energies_relative_kcal_grid(self) -> List[List[float]]:
        """Grid relative to its lowest point, kcal/mol (NaN stays NaN)."""
        finite = self._finite()
        e_min = min(finite) if finite else math.nan
        return [[(e - e_min) * _HARTREE_TO_KCAL for e in r] for r in self.energies_grid]

    @property
    def energies_relative_kcal(self) -> List[float]:
        return [e for row in self.energies_relative_kcal_grid for e in row]

    @property
    def scan_coordinate_label(self) -> str:
        return f"{self.axis1.name} × {self.axis2.name}"

    def point_label(self, flat_index: int) -> str:
        """``"Bond 1–2 = 0.9000 Å, Angle 2–1–3 = 104.5000 °"`` for one point."""
        i, j = divmod(int(flat_index), len(self.values2))
        return (
            f"{self.axis1.name} = {self.values1[i]:.4f} {self.axis1.unit}, "
            f"{self.axis2.name} = {self.values2[j]:.4f} {self.axis2.unit}"
        )

    def to_spectra(self) -> Dict[str, Any]:
        """The ``spectra["pes_scan"]`` block of ``result.json``.

        Failed points are written as ``null``.
        """

        def _clean(e: float) -> Optional[float]:
            return float(e) if math.isfinite(e) else None

        return {
            "dimensions": 2,
            "scan_type": "2d",
            "coordinates": [self.axis1.to_dict(), self.axis2.to_dict()],
            "values1": [float(v) for v in self.values1],
            "values2": [float(v) for v in self.values2],
            "energies_hartree_grid": [
                [_clean(e) for e in row] for row in self.energies_grid
            ],
            # Flattened like the trajectory (point i * n2 + j).
            "energies_hartree": [_clean(e) for e in self.energies_hartree],
            "measured_coordinates": (
                [[_clean(float(v)) for v in m] for m in self.measured]
                if self.measured is not None
                else None
            ),
            "converged_all": bool(self.converged_all),
        }

    def to_csv(self) -> str:
        """One row per grid point: both coordinates, E (Hartree), ΔE (kcal/mol)."""
        a1, a2 = self.axis1, self.axis2
        lines = [
            f"# 2-D relaxed scan, {self.formula} {self.method}/{self.basis}",
            f"{a1.name} ({a1.unit}),{a2.name} ({a2.unit}),"
            "energy (Hartree),relative energy (kcal/mol)",
        ]
        rel = self.energies_relative_kcal_grid
        for i, v1 in enumerate(self.values1):
            for j, v2 in enumerate(self.values2):
                e = self.energies_grid[i][j]
                if math.isfinite(e):
                    lines.append(f"{v1:.6f},{v2:.6f},{e:.10f},{rel[i][j]:.4f}")
                else:
                    lines.append(f"{v1:.6f},{v2:.6f},,")
        return "\n".join(lines) + "\n"

    def summary(self) -> str:
        finite = self._finite()
        if not finite:
            return "No scan points computed."
        i, j = self.min_grid_index or (0, 0)
        e_range = (max(finite) - min(finite)) * _HARTREE_TO_KCAL
        return "\n".join(
            [
                "=" * 60,
                "2-D PES Scan Results",
                "=" * 60,
                f"  Molecule       : {self.formula}",
                f"  Method/Basis   : {self.method}/{self.basis}",
                f"  Coordinate 1   : {self.axis1.label}",
                f"  Coordinate 2   : {self.axis2.label}",
                f"  Grid           : {len(self.values1)} × {len(self.values2)}",
                f"  Min energy     : {min(finite):.8f} Ha  "
                f"({self.point_label(i * len(self.values2) + j)})",
                f"  Energy range   : {e_range:.2f} kcal/mol",
                f"  All converged  : {'Yes' if self.converged_all else 'No'}",
                "=" * 60,
            ]
        )


def is_2d_scan_block(block: Any) -> bool:
    """True for a saved ``spectra["pes_scan"]`` block of a 2-D scan."""
    return isinstance(block, dict) and int(block.get("dimensions") or 1) == 2


def pes_scan_2d_from_spectra(
    block: Dict[str, Any],
    *,
    formula: str = "",
    method: str = "",
    basis: str = "",
    frames: Optional[List[Molecule]] = None,
) -> PESScan2DResult:
    """Rebuild a :class:`PESScan2DResult` from a saved ``spectra`` block."""
    coords = block.get("coordinates") or []
    if len(coords) != 2:
        raise ValueError("not a 2-D scan block (needs two coordinates)")
    axis1 = ScanAxis.from_dict(coords[0])
    axis2 = ScanAxis.from_dict(coords[1])
    grid = [
        [math.nan if e is None else float(e) for e in row]
        for row in block.get("energies_hartree_grid") or []
    ]
    measured = block.get("measured_coordinates")
    if measured is not None:
        measured = [[math.nan if v is None else float(v) for v in m] for m in measured]
    return PESScan2DResult(
        formula=formula,
        method=method,
        basis=basis,
        axis1=axis1,
        axis2=axis2,
        values1=[float(v) for v in block.get("values1") or axis1.values],
        values2=[float(v) for v in block.get("values2") or axis2.values],
        energies_grid=grid,
        coordinates_list=list(frames or []),
        converged_all=bool(block.get("converged_all", True)),
        measured=measured,
    )


def _drive_coordinate(
    atoms: Any,
    scan_type: str,
    idx: Sequence[int],
    value: float,
    moving: Sequence[int],
) -> None:
    """Move atoms so one coordinate takes *value* (before the relaxation)."""
    if scan_type == "bond":
        atoms.set_distance(idx[0], idx[1], value, fix=0.5)
    elif scan_type == "angle":
        _set_bond_angle(atoms, idx[0], idx[1], idx[2], value, moving)
    else:
        atoms.set_dihedral(idx[0], idx[1], idx[2], idx[3], value, indices=list(moving))


def _fix_internals_kwargs(axes: Sequence[Tuple[str, Sequence[int], float]]) -> dict:
    """``FixInternals`` keyword arguments holding every (type, atoms, value)."""
    kw: Dict[str, list] = {}
    for scan_type, idx, value in axes:
        if scan_type == "bond":
            kw.setdefault("bonds", []).append([float(value), list(idx)])
        elif scan_type == "angle":
            # angles_deg, not the radian ``angles=`` keyword (broken in the
            # supported ASE versions; see quantui.pes_scan.run_pes_scan).
            kw.setdefault("angles_deg", []).append([float(value), list(idx)])
        else:
            kw.setdefault("dihedrals_deg", []).append([float(value), list(idx)])
    return kw


def _reuse_grid_point(
    record: Optional[dict],
    target: Tuple[float, float],
    atoms: Any,
    molecule: Molecule,
    axes: Sequence[ScanAxis],
) -> Optional[tuple]:
    """``(energy, molecule, measured)`` for a reusable stored grid point.

    Same rules as the 1-D scan's checkpoint reuse: the record's grid values
    and both coordinate definitions must match, and the coordinates measured
    on the stored geometry must equal the targets. On success the live
    ``atoms`` are moved onto the stored geometry, so the next point starts
    from there exactly as if this one had just been computed.
    """
    if not record:
        return None
    try:
        values = [float(v) for v in record["values"]]
        if len(values) != 2 or any(
            abs(v - float(t)) > 1e-9 for v, t in zip(values, target)
        ):
            return None
        if record.get("coordinates_2d") != [a.to_dict() for a in axes]:
            return None
        energy_ha = float(record["energy_hartree"])
        symbols = [str(a) for a in record["atoms"]]
        coords = [[float(c) for c in row] for row in record["coordinates"]]
    except (KeyError, TypeError, ValueError):
        return None
    if not symbols or len(coords) != len(symbols) or symbols != list(molecule.atoms):
        return None
    try:
        atoms.set_positions(coords)
        measured = []
        for axis, t in zip(axes, target):
            m = measure_coordinate(atoms, axis.scan_type, axis.atom_indices)
            tol = 1e-3 if axis.scan_type == "bond" else 1e-2
            if coordinate_deviation(axis.scan_type, m, t) > tol:
                return None
            measured.append(m)
    except Exception:  # noqa: BLE001 — malformed geometry: recompute instead
        return None
    point = Molecule(
        atoms=symbols,
        coordinates=coords,
        charge=molecule.charge,
        multiplicity=molecule.multiplicity,
    )
    return energy_ha, point, measured


def run_pes_scan_2d(
    molecule: Molecule,
    method: str = "RHF",
    basis: str = "STO-3G",
    axis1: Optional[ScanAxis] = None,
    axis2: Optional[ScanAxis] = None,
    fmax: float = 0.05,
    max_opt_steps: int = 100,
    progress_stream: Optional[IO[str]] = None,
    checkpoint: Optional[Any] = None,
    resume: bool = False,
    scf_rescue: bool = True,
) -> PESScan2DResult:
    """Relaxed scan over a grid of two internal coordinates.

    Every grid point is a constrained optimization: both coordinates are
    driven to their grid values and held there (ASE ``FixInternals``) while
    BFGS relaxes everything else. Points are visited in snake order
    (:func:`snake_order`), so each optimization starts from its neighbour's
    relaxed geometry.

    Args:
        molecule: Starting geometry.
        method: HF or DFT method (post-HF has no gradients here).
        basis: Basis set.
        axis1: Coordinate 1 (:class:`ScanAxis`), the grid's rows.
        axis2: Coordinate 2, the grid's columns.
        fmax: Force threshold (eV/Å) of each constrained optimization.
        max_opt_steps: BFGS step limit per point.
        progress_stream: Writable stream for the per-point log.
        checkpoint: Optional :class:`~quantui.checkpoint.Checkpoint`; each
            finished point is banked as soon as it completes.
        resume: Reuse the points stored in *checkpoint*; only missing or
            failed points are recomputed.
        scf_rescue: Retry a non-converging SCF through the rescue helper.

    Raises:
        ImportError: ASE or PySCF is missing.
        ValueError: An invalid coordinate, a post-HF method, or a grid larger
            than :data:`MAX_2D_GRID_POINTS`.
    """
    if axis1 is None or axis2 is None:
        raise ValueError("A 2-D scan needs two coordinates (axis1 and axis2).")
    if not ASE_AVAILABLE or _QuantUIPySCFCalc is None:
        raise ImportError(
            "ASE is not installed — cannot run PES scan.\n"
            "  pip install 'ase>=3.22.0'"
        )
    from . import config as _config

    if method.strip().upper() in _config.POST_HF_METHODS:
        raise ValueError(
            f"'{method}' is a post-HF method and cannot be used for a PES "
            "scan — scan with RHF, UHF, or a DFT functional instead."
        )
    axis1 = ScanAxis.from_dict(axis1.to_dict())
    axis2 = ScanAxis.from_dict(axis2.to_dict())
    problems = scan_2d_problems(len(molecule.atoms), axis1, axis2)
    if problems:
        raise ValueError(" ".join(problems))

    import contextlib

    from ase.constraints import FixInternals
    from ase.optimize import BFGS

    from .c_stderr import capture_c_stderr
    from .cancellation import cancel_check_from_stream, raise_if_cancelled
    from .log_utils import emit_progress, emit_status

    atoms = molecule_to_atoms(molecule)
    _stream: IO[str] = progress_stream if progress_stream is not None else sys.stdout
    atoms.calc = _QuantUIPySCFCalc(
        method=method,
        basis=basis,
        charge=molecule.charge,
        spin=molecule.multiplicity - 1,
        scf_rescue=scf_rescue,
        progress_stream=_stream,
        status_label="PES scan",
    )
    _cancel_check = cancel_check_from_stream(_stream)
    atoms.calc.cancel_check = _cancel_check
    _null = io.StringIO()

    axes = (axis1, axis2)
    values1, values2 = axis1.values, axis2.values
    n1, n2 = len(values1), len(values2)
    total = n1 * n2
    moving = [
        (
            _moving_fragment(molecule, a.scan_type, a.atom_indices)
            if a.scan_type in ("angle", "dihedral")
            else []
        )
        for a in axes
    ]
    grid: List[List[float]] = [[math.nan] * n2 for _ in range(n1)]
    frames: List[Optional[Molecule]] = [None] * total
    measured: List[List[float]] = [[math.nan, math.nan] for _ in range(total)]
    converged_all = True
    last_good = molecule

    cached: Dict[Tuple[int, int], dict] = {}
    if resume and checkpoint is not None:
        for rec in checkpoint.completed_points():
            gi = rec.get("grid_index")
            if isinstance(gi, list) and len(gi) == 2 and rec.get("ok"):
                cached[(int(gi[0]), int(gi[1]))] = rec
        if cached:
            n_c = len(cached)
            _stream.write(
                f"\n♻  Resuming 2-D scan — {n_c} point"
                f"{'s' if n_c != 1 else ''} already computed.\n"
            )
            try:
                checkpoint.log_resumed(
                    f"reusing {n_c} previously computed grid point"
                    f"{'s' if n_c != 1 else ''}; only the missing points are "
                    "recomputed"
                )
            except Exception:  # noqa: BLE001 — provenance is never worth a crash
                pass

    for k, (i, j) in enumerate(snake_order(n1, n2), start=1):
        raise_if_cancelled(_cancel_check)
        flat = i * n2 + j
        target = (values1[i], values2[j])
        where = (
            f"{axis1.name} = {target[0]:.4f} {axis1.unit}, "
            f"{axis2.name} = {target[1]:.4f} {axis2.unit}"
        )
        reused = _reuse_grid_point(cached.get((i, j)), target, atoms, molecule, axes)
        if reused is not None:
            e_ha, mol_pt, meas = reused
            grid[i][j] = e_ha
            frames[flat] = mol_pt
            measured[flat] = meas
            last_good = mol_pt
            emit_progress(_stream, k / total)
            _stream.write(
                f"\nGrid point {k}/{total}: {where}  ·  reused from checkpoint\n"
            )
            continue

        emit_status(_stream, f"Grid point {k}/{total} — relaxing (SCF + gradient)…")
        emit_progress(_stream, (k - 1) / total)
        _stream.write(f"\nGrid point {k}/{total}: {where}\n")
        try:
            # Drive both coordinates, twice in case setting the second one
            # moved an atom of the first; FixInternals then holds both exactly
            # while everything else relaxes.
            for _pass in range(2):
                for a, t, mv in zip(axes, target, moving):
                    _drive_coordinate(atoms, a.scan_type, a.atom_indices, t, mv)
            atoms.set_constraint(
                FixInternals(
                    **_fix_internals_kwargs(
                        [(a.scan_type, a.atom_indices, t) for a, t in zip(axes, target)]
                    )
                )
            )
            dyn = BFGS(atoms, logfile=_stream)
            if _cancel_check is not None:
                dyn.attach(lambda: raise_if_cancelled(_cancel_check), interval=1)
            with capture_c_stderr(_stream), contextlib.redirect_stdout(_null):
                ok = bool(dyn.run(fmax=fmax, steps=max_opt_steps))
            converged_all = converged_all and ok
            e_ha = atoms.get_potential_energy() / HARTREE_TO_EV
            mol_pt = atoms_to_molecule(
                atoms, charge=molecule.charge, multiplicity=molecule.multiplicity
            )
            meas = [
                measure_coordinate(atoms, a.scan_type, a.atom_indices) for a in axes
            ]
            grid[i][j] = e_ha
            frames[flat] = mol_pt
            measured[flat] = meas
            last_good = mol_pt
            _stream.write(
                f"  E = {e_ha:.8f} Ha  ({'converged' if ok else 'not converged'})\n"
            )
            # Bank the point at once: a checkpoint written only at the end
            # saves nothing in the one case it exists for.
            if checkpoint is not None:
                checkpoint.append_point(
                    {
                        "index": k,
                        "grid_index": [i, j],
                        "values": [float(target[0]), float(target[1])],
                        "coordinates_2d": [a.to_dict() for a in axes],
                        "energy_hartree": float(e_ha),
                        "ok": bool(ok),
                        "atoms": list(mol_pt.atoms),
                        "coordinates": [
                            [float(c) for c in row] for row in mol_pt.coordinates
                        ],
                    }
                )
        except Exception as exc:  # noqa: BLE001 — one point must not end the scan
            _stream.write(f"  ⚠ Grid point {k} failed: {exc}\n")
            converged_all = False
            frames[flat] = last_good
            # The next point restarts from the last good geometry, not from
            # wherever the failed optimization left the atoms.
            try:
                atoms.set_constraint()
                atoms.set_positions(last_good.coordinates)
            except Exception:  # noqa: BLE001 — best effort
                pass
        finally:
            atoms.set_constraint()

    if checkpoint is not None:
        checkpoint.mark_complete()

    return PESScan2DResult(
        formula=molecule.get_formula(),
        method=method,
        basis=basis,
        axis1=axis1,
        axis2=axis2,
        values1=values1,
        values2=values2,
        energies_grid=grid,
        coordinates_list=[f if f is not None else last_good for f in frames],
        converged_all=converged_all,
        measured=measured,
    )
