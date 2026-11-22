"""
1D Potential Energy Surface (PES) scan using constrained QM optimizations.

Drives a single internal coordinate (bond length, bond angle, or dihedral
angle) through a range of values.  At each scan point all other degrees of
freedom are relaxed via a constrained geometry optimization (BFGS + ASE
FixInternals).  The resulting energy profile and set of geometries can be
plotted and animated in the notebook.

Platform notes
--------------
Requires PySCF and ASE — Linux / macOS / WSL only.

Educational value
-----------------
* H–H bond-stretch curve illustrates dissociation and the bond-strength concept.
* H–O–H angle bending shows the shallow vs. steep sides of the energy well.
* Ethane C–C dihedral scan reveals the staggered / eclipsed energy difference.
* All three examples connect directly to thermochemistry and reaction barriers.
"""

from __future__ import annotations

import io
import logging
import math
import sys
from dataclasses import dataclass
from typing import IO, Any, Dict, List, Optional, Sequence

from .ase_bridge import ASE_AVAILABLE, atoms_to_molecule, molecule_to_atoms
from .molecule import Molecule
from .optimizer import _QuantUIPySCFCalc
from .session_calc import HARTREE_TO_EV

logger = logging.getLogger(__name__)

_HARTREE_TO_KCAL: float = 627.509474  # 1 Ha = 627.509474 kcal/mol


# ============================================================================
# Result dataclass
# ============================================================================


@dataclass
class PESScanResult:
    """Structured output from a completed 1D PES scan.

    Attributes:
        formula: Hill-notation molecular formula of the input molecule.
        method: SCF method used (e.g. ``'RHF'``).
        basis: Basis set used (e.g. ``'STO-3G'``).
        scan_type: One of ``'bond'``, ``'angle'``, ``'dihedral'``.
        atom_indices: 0-based atom indices defining the scanned coordinate.
            Length 2 for bond, 3 for angle, 4 for dihedral.
        scan_parameter_values: Coordinate value at each scan point.
            Angstroms for bond scans; degrees for angle / dihedral scans.
        energies_hartree: SCF energy in Hartrees at each scan point.
            Same length as ``scan_parameter_values``.
        coordinates_list: Geometry (as :class:`~quantui.molecule.Molecule`)
            at each scan point after constrained relaxation.
        converged_all: ``True`` if every constrained geometry optimization
            converged within the force threshold.
    """

    formula: str
    method: str
    basis: str
    scan_type: str
    atom_indices: List[int]
    scan_parameter_values: List[float]
    energies_hartree: List[float]
    coordinates_list: List[Molecule]
    converged_all: bool

    # ── Convenience properties ──────────────────────────────────────────────

    def _finite_energies(self) -> List[float]:
        """``energies_hartree`` with failed-point NaN placeholders dropped.

        Fix (2026-07-14): a failed scan point appends
        ``float("nan")`` to ``energies_hartree`` (see :func:`run_pes_scan`).
        Python's ``min``/``max`` are order-dependent with NaN present — a
        NaN as the first element "wins" (everything compares False against
        it) and poisons the result; a NaN later in the list is correctly
        ignored. Filtering NaN out before any min/max call makes the result
        deterministic regardless of *which* scan point failed.
        """
        return [e for e in self.energies_hartree if math.isfinite(e)]

    @property
    def energy_hartree(self) -> float:
        """Minimum SCF energy across all *successful* scan points (Hartrees)."""
        finite = self._finite_energies()
        return min(finite) if finite else float("nan")

    @property
    def energy_ev(self) -> float:
        """Minimum SCF energy in electronvolts."""
        return self.energy_hartree * HARTREE_TO_EV

    @property
    def converged(self) -> bool:
        """``True`` if all constrained optimizations converged."""
        return self.converged_all

    @property
    def n_steps(self) -> int:
        """Number of scan points completed."""
        return len(self.scan_parameter_values)

    @property
    def energies_relative_kcal(self) -> List[float]:
        """Energy relative to the lowest successful scan point, in kcal/mol.

        Failed points (NaN in ``energies_hartree``) stay NaN here too —
        callers plotting this list should skip non-finite entries.
        """
        finite = self._finite_energies()
        if not finite:
            return []
        e_min = min(finite)
        return [(e - e_min) * _HARTREE_TO_KCAL for e in self.energies_hartree]

    @property
    def scan_unit(self) -> str:
        """Unit label for the scan parameter axis."""
        return "Å" if self.scan_type == "bond" else "°"

    @property
    def scan_coordinate_label(self) -> str:
        """Axis label for the scanned coordinate (1-based atom numbers)."""
        idx = [i + 1 for i in self.atom_indices]
        if self.scan_type == "bond":
            return f"Bond {idx[0]}–{idx[1]} / Å"
        if self.scan_type == "angle":
            return f"Angle {idx[0]}–{idx[1]}–{idx[2]} / °"
        return f"Dihedral {idx[0]}–{idx[1]}–{idx[2]}–{idx[3]} / °"

    def summary(self) -> str:
        """Return a multi-line human-readable result summary."""
        finite = self._finite_energies()
        if not finite:
            return "No scan points computed."
        e_min = min(finite)
        e_max = max(finite)
        # max − min over the scan: not a barrier unless the scan runs from a
        # minimum over the barrier top (the result card says "Energy range").
        e_range = (e_max - e_min) * _HARTREE_TO_KCAL
        min_idx = self.energies_hartree.index(e_min)
        lines = [
            "=" * 60,
            "PES Scan Results",
            "=" * 60,
            f"  Molecule       : {self.formula}",
            f"  Method/Basis   : {self.method}/{self.basis}",
            f"  Scan type      : {self.scan_type}",
            f"  Scan range     : {self.scan_parameter_values[0]:.3f}"
            f" → {self.scan_parameter_values[-1]:.3f} {self.scan_unit}",
            f"  Scan points    : {self.n_steps}",
            f"  Min energy     : {e_min:.8f} Ha  (point {min_idx + 1})",
            f"  Energy range   : {e_range:.2f} kcal/mol",
            f"  All converged  : {'Yes' if self.converged_all else 'No'}",
            "=" * 60,
        ]
        return "\n".join(lines)


# ============================================================================
# Main function
# ============================================================================


def _reuse_scan_point(
    record: Optional[dict],
    value: float,
    atoms: Any,
    molecule: Molecule,
    scan_type: str,
    atom_indices: Sequence[int],
) -> Optional[tuple]:
    """Return ``(energy_hartree, molecule)`` for a reusable point, else ``None``.

    Also moves the live ASE ``atoms`` onto the stored geometry. That is not
    bookkeeping — each scan point relaxes from wherever the previous one
    finished, so skipping a point without moving the atoms would make the next
    computed point start from the wrong place and quietly change the profile.

    Returns ``None`` for anything questionable (no record, a coordinate value
    that no longer matches, malformed geometry). Recomputing a point is cheap
    next to trusting a mismatched one.

    A cached point's ``value`` alone does not identify WHICH
    coordinate it was computed for — a banked O-H bond-scan point at 1.0 A
    and a fresh H-H bond scan targeting 1.0 A compared equal on ``value``
    alone, so the O-H point was reused and returned as if it were the H-H
    point (its real geometry, e.g. an O-H distance of 1.0 A, has whatever
    H-H distance that geometry happens to have — not 1.0 A). Now the
    record's own ``scan_type``/``atom_indices`` must match the current
    scan's, AND the coordinate actually measured from the restored geometry
    (not just the record's self-reported ``value``) must match the target
    — catching a stale/mismatched record even if ``scan_type``/
    ``atom_indices`` were themselves corrupted or from an older checkpoint
    schema that didn't record them at all.
    """
    if not record:
        return None
    try:
        if abs(float(record["value"]) - float(value)) > 1e-9:
            return None
        if str(record.get("scan_type", scan_type)) != str(scan_type):
            return None
        _rec_indices = record.get("atom_indices")
        if _rec_indices is not None and list(_rec_indices) != list(atom_indices):
            return None
        energy_ha = float(record["energy_hartree"])
        symbols = [str(a) for a in record["atoms"]]
        coords = [[float(c) for c in row] for row in record["coordinates"]]
    except (KeyError, TypeError, ValueError):
        return None
    if not symbols or len(coords) != len(symbols):
        return None

    point_molecule = Molecule(
        atoms=symbols,
        coordinates=coords,
        charge=molecule.charge,
        multiplicity=molecule.multiplicity,
    )
    try:
        atoms.set_positions(coords)
    except Exception:  # noqa: BLE001 — a stale live geometry is not fatal
        logger.debug("could not restore ASE positions for a reused scan point")
        return None

    # Cross-check: measure the actual coordinate from the restored geometry
    # itself, independent of anything the record claims about itself.
    try:
        i1, i2 = atom_indices[0], atom_indices[1]
        if scan_type == "bond":
            _actual = float(atoms.get_distance(i1, i2))
            _diff = abs(_actual - float(value))
            _tol = 1e-3
        else:
            if scan_type == "angle":
                _actual = float(atoms.get_angle(i1, i2, atom_indices[2]))
            else:  # dihedral
                _actual = float(
                    atoms.get_dihedral(i1, i2, atom_indices[2], atom_indices[3])
                )
            # Angles/dihedrals wrap at 360 degrees (e.g. -170 and 190 are the
            # same angle) — compare via the shortest angular distance.
            _diff = abs((_actual - float(value) + 180.0) % 360.0 - 180.0)
            _tol = 1e-2
        if _diff > _tol:
            return None
    except Exception:  # noqa: BLE001 — malformed geometry: don't trust it
        return None

    return energy_ha, point_molecule


def _moving_fragment(
    molecule: Molecule, scan_type: str, atom_indices: Sequence[int]
) -> List[int]:
    """Atoms to move with the last scan atom when driving an angle/dihedral.

    Moving only the last atom drags it through its own neighbours (ethane
    H–C–C–H: an H lands on top of another H on the same carbon). Instead
    the whole group on that side moves rigidly: for an angle i1–i2–i3 the
    atoms still connected to i3 once the vertex i2 is removed; for a
    dihedral i1–i2–i3–i4 the atoms on the i3 side of the i2–i3 bond.
    Connectivity is by covalent radii (:mod:`quantui.connectivity`). When
    the two sides are joined (a ring) there is no rigid group to rotate,
    so this falls back to the single last atom.
    """
    from .connectivity import covalent_bonds

    n = len(molecule.atoms)
    last = int(atom_indices[-1])
    if scan_type == "angle":
        a1, vertex = int(atom_indices[0]), int(atom_indices[1])
        cut_node: Optional[int] = vertex
        cut_edge: Optional[frozenset] = None
        seed, forbidden = last, {a1, vertex}
    else:  # dihedral
        a1, a2, a3 = (int(i) for i in atom_indices[:3])
        cut_node = None
        cut_edge = frozenset((a2, a3))
        seed, forbidden = a3, {a1, a2}

    neighbours: Dict[int, List[int]] = {i: [] for i in range(n)}
    for i, j in covalent_bonds(molecule.atoms, molecule.coordinates):
        if cut_node in (i, j) or frozenset((i, j)) == cut_edge:
            continue
        neighbours[i].append(j)
        neighbours[j].append(i)

    seen = {seed}
    stack = [seed]
    while stack:
        for k in neighbours[stack.pop()]:
            if k not in seen:
                seen.add(k)
                stack.append(k)
    if last not in seen or seen & forbidden:
        return [last]
    return sorted(seen)


def _set_bond_angle(
    atoms: Any, i1: int, i2: int, i3: int, target: float, moving: Sequence[int]
) -> None:
    """Rotate the *moving* atoms about vertex *i2* so angle i1–i2–i3 = *target*.

    Same rotation as ``ase.Atoms.set_angle`` with a mask, except that a
    linear (or fully folded) starting angle — where the plane of the angle,
    and so ASE's rotation axis, is undefined ("Cannot rotate: norm(v) ==
    0") — is bent within an arbitrary plane containing the i2–i1 bond.
    """
    import numpy as np

    pos = atoms.get_positions()
    v1 = pos[i1] - pos[i2]
    v3 = pos[i3] - pos[i2]
    v1 = v1 / np.linalg.norm(v1)
    v3 = v3 / np.linalg.norm(v3)
    axis = np.cross(v1, v3)
    if np.linalg.norm(axis) < 1e-6:
        # Linear: any axis perpendicular to the bond defines a valid plane.
        trial = np.eye(3)[int(np.argmin(np.abs(v1)))]
        axis = np.cross(v1, trial)
    axis = axis / np.linalg.norm(axis)
    current = math.degrees(math.acos(float(np.clip(np.dot(v1, v3), -1.0, 1.0))))
    theta = math.radians(float(target) - current)
    # Rodrigues rotation about *axis* through the vertex.
    k = np.array(
        [[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]]
    )
    rot = np.eye(3) + math.sin(theta) * k + (1.0 - math.cos(theta)) * (k @ k)
    idx = list(moving)
    pos[idx] = (pos[idx] - pos[i2]) @ rot.T + pos[i2]
    atoms.set_positions(pos)


def run_pes_scan(
    molecule: Molecule,
    method: str = "RHF",
    basis: str = "STO-3G",
    scan_type: str = "bond",
    atom_indices: List[int] = (0, 1),  # type: ignore[assignment]
    start: float = 0.5,
    stop: float = 2.0,
    steps: int = 10,
    fmax: float = 0.05,
    max_opt_steps: int = 100,
    progress_stream: Optional[IO[str]] = None,
    checkpoint: Optional[Any] = None,
    resume: bool = False,
    grid: str = "linear",
    scf_rescue: bool = True,
) -> PESScanResult:
    """Run a 1D PES scan along an internal coordinate.

    At each scan point the target coordinate is set, a constraint is added to
    hold it there, and a BFGS geometry optimization relaxes all remaining
    degrees of freedom.  The geometry and energy from each constrained
    optimization form the potential energy profile.

    Args:
        molecule: Starting geometry.
        method: SCF method — ``'RHF'``, ``'UHF'``, or a DFT functional.
        basis: Basis set (``'STO-3G'``, ``'6-31G*'``, …).
        scan_type: ``'bond'``, ``'angle'``, or ``'dihedral'``.
        atom_indices: 0-based atom indices defining the coordinate.
            Exactly 2 for bond, 3 for angle, 4 for dihedral.
        start: Starting value of the scanned coordinate
            (Å for bond; degrees for angle/dihedral).
        stop: Ending value.
        steps: Number of evenly spaced scan points (including start and stop).
        grid: ``'linear'`` (default) or ``'log'`` (bond scans only — logarithmic
            spacing in Å).
        fmax: Force convergence threshold (eV/Å) for each constrained optimization.
        max_opt_steps: Maximum BFGS steps per scan point.
        progress_stream: Optional writable stream for per-step progress messages.
        checkpoint: Optional :class:`~quantui.checkpoint.Checkpoint`. Each
            completed point is appended to it as soon as it finishes, so an
            interrupted scan doesn't lose the points it already computed.
        resume: Reuse the points already stored in *checkpoint* and compute
            only the ones still missing. Points are matched by index, and a
            stored point that failed is recomputed rather than accepted — the
            usual reason to resume a scan is that something went wrong.
        scf_rescue: Whether each scan point's SCF automatically retries
            through the shared rescue helper on non-convergence
            (see :mod:`quantui.scf_robust`). Default ``True``.

    Returns:
        :class:`PESScanResult` with the full energy profile and geometries.

    Raises:
        ImportError: If ASE or PySCF is not installed.
        ValueError: If ``atom_indices`` has the wrong length for ``scan_type``,
            or if any index is out of range for the molecule.
        RuntimeError: If the scan fails unexpectedly.
    """

    # --- Dependency checks ---
    if not ASE_AVAILABLE or _QuantUIPySCFCalc is None:
        raise ImportError(
            "ASE is not installed — cannot run PES scan.\n"
            "  pip install 'ase>=3.22.0'"
        )

    # Post-HF methods (MP2/CCSD/CCSD(T)) have no special-casing in
    # _QuantUIPySCFCalc (shared with optimizer.py) — without this guard,
    # method='CCSD' silently falls into the DFT branch (sets mf.xc =
    # "CCSD") and fails deep inside PySCF with a cryptic "LibXCFunctional:
    # name 'CCSD' not found" instead of a clear message.
    from . import config as _config

    if method.strip().upper() in _config.POST_HF_METHODS:
        raise ValueError(
            f"'{method}' is a post-HF method and cannot be used for a PES "
            "scan — QuantUI only has analytical gradients wired up for "
            "HF/DFT methods here. Scan with RHF, UHF, or a DFT functional "
            "instead."
        )

    try:
        import pyscf as _pyscf  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "PySCF is not installed — cannot run PES scan.\n"
            "Note: PySCF is Linux / macOS / WSL only."
        ) from exc

    try:
        import contextlib

        from ase.constraints import FixInternals
        from ase.optimize import BFGS
    except ImportError as exc:
        raise ImportError("ase.optimize.BFGS is not available.") from exc

    # --- Validate atom indices ---
    _expected = {"bond": 2, "angle": 3, "dihedral": 4}
    if scan_type not in _expected:
        raise ValueError(
            f"scan_type must be 'bond', 'angle', or 'dihedral', got {scan_type!r}"
        )
    n_required = _expected[scan_type]
    atom_indices = list(atom_indices)
    if len(atom_indices) != n_required:
        raise ValueError(
            f"scan_type={scan_type!r} requires {n_required} atom indices, "
            f"got {len(atom_indices)}"
        )
    n_atoms = len(molecule.atoms)
    for idx in atom_indices:
        if not (0 <= idx < n_atoms):
            raise ValueError(
                f"Atom index {idx} is out of range for molecule with {n_atoms} atoms."
            )
    if len(set(atom_indices)) != len(atom_indices):
        raise ValueError("Atom indices must be unique.")

    if steps < 2:
        raise ValueError("steps must be >= 2.")

    if scan_type == "angle" and not (0.0 < start < 180.0 and 0.0 < stop < 180.0):
        # 180° is linear (the angle constraint's gradient is undefined there)
        # and a bond angle never exceeds 180°: "190°" is just 170° again.
        raise ValueError(
            "Angle scan Start and Stop must lie between 0° and 180° "
            f"(exclusive), got {start}° to {stop}°."
        )

    # --- Set up ASE atoms + PySCF calculator ---
    atoms = molecule_to_atoms(molecule)
    _stream: IO[str] = progress_stream if progress_stream is not None else sys.stdout
    # The stream lets the calculator's D3-missing and SCF-rescue notices
    # reach the scan log (they were dropped without it).
    atoms.calc = _QuantUIPySCFCalc(
        method=method,
        basis=basis,
        charge=molecule.charge,
        spin=molecule.multiplicity - 1,
        scf_rescue=scf_rescue,
        progress_stream=_stream,
        status_label="PES scan",
    )

    _null = io.StringIO()

    # Cooperative cancel — checked between scan points, per BFGS step,
    # and inside each point's SCF (via the shared calculator).
    from .cancellation import cancel_check_from_stream, raise_if_cancelled

    _cancel_check = cancel_check_from_stream(_stream)
    atoms.calc.cancel_check = _cancel_check

    import numpy as np

    grid = (grid or "linear").lower()
    if (
        grid == "log"
        and scan_type == "bond"
        and start > 0
        and stop > 0
        and start != stop
    ):
        # Keep the requested direction (descending stays descending).
        scan_values = np.geomspace(start, stop, steps).tolist()
    else:
        scan_values = np.linspace(start, stop, steps).tolist()

    energies_hartree: List[float] = []
    coordinates_list: List[Molecule] = []
    converged_all = True
    # Fix (2026-07-14): on a failed scan point, fall back to the
    # last successfully-computed geometry rather than the original input
    # molecule. Snapping every failed frame back to the starting geometry
    # produced a bogus discontinuity in the trajectory animation/plot —
    # the last-good geometry is a far more sensible placeholder for "we
    # don't know where this point landed, but it wasn't back at the start."
    _last_good_molecule = molecule

    # --- Reusable points from a previous attempt ---
    # Keyed by point index, but each record also stores the coordinate value
    # it was computed at and is only reused when that value still matches.
    # That makes the cache self-validating: changing `start`, `stop`, or
    # `steps` shifts the values, the match fails, and the scan simply
    # recomputes — no separate grid-compatibility check to keep in sync.
    _cached_points: Dict[int, dict] = {}
    if resume and checkpoint is not None:
        for _rec in checkpoint.completed_points():
            _idx = _rec.get("index")
            if isinstance(_idx, int) and _rec.get("ok"):
                _cached_points[_idx] = _rec
        if _cached_points:
            _n = len(_cached_points)
            _stream.write(
                f"\n♻  Resuming scan — {_n} point"
                f"{'s' if _n != 1 else ''} already computed.\n"
            )
            try:
                checkpoint.log_resumed(
                    f"reusing {_n} previously computed scan point"
                    f"{'s' if _n != 1 else ''}; "
                    "only the missing points are recomputed"
                )
            except Exception:  # noqa: BLE001 — provenance is never worth a crash
                pass

    i1, i2 = atom_indices[0], atom_indices[1]
    i3 = atom_indices[2] if len(atom_indices) >= 3 else 0
    i4 = atom_indices[3] if len(atom_indices) >= 4 else 0
    _moving = (
        _moving_fragment(molecule, scan_type, atom_indices)
        if scan_type in ("angle", "dihedral")
        else []
    )

    for step_num, val in enumerate(scan_values, start=1):
        raise_if_cancelled(_cancel_check)
        # Live per-point status + exact completion fraction
        # (points already done / total) for the self-correcting time estimate.
        from .log_utils import emit_progress, emit_status

        _reused = _reuse_scan_point(
            _cached_points.get(step_num),
            val,
            atoms,
            molecule,
            scan_type,
            atom_indices,
        )
        if _reused is not None:
            _energy_ha, _mol_at_point = _reused
            energies_hartree.append(_energy_ha)
            coordinates_list.append(_mol_at_point)
            _last_good_molecule = _mol_at_point
            emit_progress(_stream, step_num / steps)
            _stream.write(
                f"\nScan point {step_num}/{steps}: "
                f"{scan_type} = {val:.4f} "
                f"{('Å' if scan_type == 'bond' else '°')}  ·  reused from checkpoint\n"
            )
            continue

        emit_status(
            _stream,
            f"Scan point {step_num}/{steps} — relaxing (SCF + gradient)…",
        )
        emit_progress(_stream, (step_num - 1) / steps)
        _stream.write(
            f"\nScan point {step_num}/{steps}: "
            f"{scan_type} = {val:.4f} {('Å' if scan_type == 'bond' else '°')}\n"
        )

        try:
            # Drive the coordinate to the target value
            if scan_type == "bond":
                atoms.set_distance(i1, i2, val, fix=0.5)

            # Diatomic bond scans have zero relaxable DOF — FixInternals
            # has an off-by-one on 2-atom systems, so skip BFGS entirely.
            _diatomic_bond = scan_type == "bond" and n_atoms <= 2

            if _diatomic_bond:
                ok = True
            else:
                if scan_type == "bond":
                    constraint = FixInternals(bonds=[[val, [i1, i2]]])
                elif scan_type == "angle":
                    _set_bond_angle(atoms, i1, i2, i3, val, _moving)
                    # (2026-07-14): ASE's radian-based `angles=`
                    # kwarg is not just deprecated, it's flat-out broken with
                    # the currently-targeted ASE (>=3.22, verified against
                    # 3.29.0) — internally it does
                    # ``np.asarray(angles); angles[:, 0] = ...`` to convert
                    # to degrees, which raises "setting an array element
                    # with a sequence" for any real angle constraint (the
                    # per-entry [value, [3 indices]] shape isn't
                    # rectangular). Every angle/dihedral PES scan silently
                    # failed at 100% of its points as a result. `angles_deg`
                    # takes the value directly in degrees and skips that
                    # broken reshape entirely.
                    constraint = FixInternals(angles_deg=[[val, [i1, i2, i3]]])
                else:  # dihedral
                    atoms.set_dihedral(i1, i2, i3, i4, val, indices=_moving)
                    constraint = FixInternals(dihedrals_deg=[[val, [i1, i2, i3, i4]]])

                atoms.set_constraint(constraint)

                dyn = BFGS(atoms, logfile=_stream)
                if _cancel_check is not None:
                    dyn.attach(lambda: raise_if_cancelled(_cancel_check), interval=1)
                # Capture fd-2 stderr from PySCF C
                # extensions for the duration of this scan-point optimisation.
                from quantui.c_stderr import capture_c_stderr

                with (
                    capture_c_stderr(_stream),
                    contextlib.redirect_stdout(_null),
                ):
                    ok = bool(dyn.run(fmax=fmax, steps=max_opt_steps))

            converged_all = converged_all and ok

            # Record energy (convert eV → Hartree) and geometry
            e_ev = atoms.get_potential_energy()
            e_ha = e_ev / HARTREE_TO_EV
            energies_hartree.append(e_ha)

            mol_at_point = atoms_to_molecule(
                atoms, charge=molecule.charge, multiplicity=molecule.multiplicity
            )
            coordinates_list.append(mol_at_point)
            _last_good_molecule = mol_at_point

            _stream.write(
                f"  E = {e_ha:.8f} Ha  ({'converged' if ok else 'not converged'})\n"
            )

            # Bank the point immediately. Deferring the write until the scan
            # ends would mean the one scenario a checkpoint exists for — the
            # scan not reaching its end — saves nothing.
            if checkpoint is not None:
                checkpoint.append_point(
                    {
                        "index": step_num,
                        "value": float(val),
                        # Identifies WHICH coordinate this point
                        # belongs to, so a later scan of a different bond/
                        # angle/dihedral (or different atoms) can't have a
                        # coincidentally-matching "value" reuse this point.
                        "scan_type": scan_type,
                        "atom_indices": list(atom_indices),
                        "energy_hartree": float(e_ha),
                        "ok": bool(ok),
                        "atoms": list(mol_at_point.atoms),
                        "coordinates": [
                            [float(c) for c in row] for row in mol_at_point.coordinates
                        ],
                    }
                )

        except Exception as exc:
            logger.warning("PES scan point %s failed", step_num, exc_info=True)
            _stream.write(f"  ⚠ Scan point {step_num} failed: {exc}\n")
            energies_hartree.append(float("nan"))
            coordinates_list.append(_last_good_molecule)
            converged_all = False

        finally:
            # Always clear the constraint before the next scan point
            atoms.set_constraint()

    if checkpoint is not None:
        # Every point was attempted, so there is nothing left to resume even
        # if some of them failed — a failed point is recomputed on a re-run,
        # not resumed into.
        checkpoint.mark_complete()

    return PESScanResult(
        formula=molecule.get_formula(),
        method=method,
        basis=basis,
        scan_type=scan_type,
        atom_indices=list(atom_indices),
        scan_parameter_values=scan_values,
        energies_hartree=energies_hartree,
        coordinates_list=coordinates_list,
        converged_all=converged_all,
    )
