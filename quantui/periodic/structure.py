"""Periodic (crystal) structures for plane-wave engines.

A :class:`Crystal` is the periodic counterpart of :class:`quantui.molecule.Molecule`:
element symbols, Cartesian positions in Å and a 3×3 lattice (rows are the
lattice vectors a, b, c in Å). It converts to and from ASE ``Atoms`` and to the
plain-dict form carried by :class:`quantui.engines.EngineRequest` (the
``molecule`` field gains ``cell`` and ``pbc`` keys for periodic requests).

ASE is needed only to read structure files and for the band-path helpers; the
dataclass itself is pure Python so result files can be reloaded without it.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

Vector = Tuple[float, float, float]

#: File suffixes :func:`load_crystal` hands to ASE, with the ASE format name.
STRUCTURE_FORMATS: Dict[str, Optional[str]] = {
    ".cif": "cif",
    ".vasp": "vasp",
    ".poscar": "vasp",
    ".xsf": "xsf",
    ".in": "espresso-in",
    ".pwi": "espresso-in",
    ".extxyz": "extxyz",
    ".xyz": "extxyz",
}

# File names VASP users keep without a suffix.
_VASP_NAMES = {"POSCAR", "CONTCAR"}


class CrystalError(ValueError):
    """Raised when a periodic structure is malformed or cannot be read."""


def _vec(values: Sequence[Any]) -> Vector:
    if len(values) != 3:
        raise CrystalError(f"Expected 3 components, got {len(values)}.")
    x, y, z = (float(v) for v in values)
    return (x, y, z)


def _det3(m: Sequence[Vector]) -> float:
    (a, b, c), (d, e, f), (g, h, i) = m
    return a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)


@dataclass
class Crystal:
    """A periodic structure: atoms in a unit cell.

    Attributes:
        symbols: Element symbol per atom (``"Si"``).
        positions: Cartesian coordinates in Å, one ``(x, y, z)`` per atom.
        cell: Lattice vectors in Å, rows ``a``, ``b``, ``c``.
        pbc: Periodicity along each lattice vector. Phase 1 supports fully
            periodic (3D) cells; 2D slabs keep ``pbc`` but are run as 3D with
            vacuum, like every plane-wave code.
        label: Display name (``"Silicon (diamond)"``).
        source: Where the structure came from (library key or file name).
    """

    symbols: List[str]
    positions: List[Vector]
    cell: List[Vector]
    pbc: Tuple[bool, bool, bool] = (True, True, True)
    label: str = ""
    source: str = ""
    magnetic_moments: Optional[List[float]] = field(default=None)

    def __post_init__(self) -> None:
        self.symbols = [str(s).strip() for s in self.symbols]
        self.positions = [_vec(p) for p in self.positions]
        self.cell = [_vec(v) for v in self.cell]
        self.pbc = tuple(bool(p) for p in self.pbc)  # type: ignore[assignment]
        if not self.symbols:
            raise CrystalError("A crystal needs at least one atom.")
        if len(self.symbols) != len(self.positions):
            raise CrystalError(
                f"{len(self.symbols)} symbols but {len(self.positions)} positions."
            )
        if len(self.cell) != 3:
            raise CrystalError("The cell needs exactly three lattice vectors.")
        if len(self.pbc) != 3:
            raise CrystalError("pbc needs three flags.")
        if self.volume < 1e-6:
            raise CrystalError(
                "The lattice vectors are linearly dependent (zero cell volume)."
            )
        if self.magnetic_moments is not None:
            if len(self.magnetic_moments) != len(self.symbols):
                raise CrystalError("One magnetic moment per atom is required.")
            self.magnetic_moments = [float(m) for m in self.magnetic_moments]

    # ── Derived properties ────────────────────────────────────────────────

    @property
    def n_atoms(self) -> int:
        return len(self.symbols)

    @property
    def volume(self) -> float:
        """Cell volume in Å³."""
        return abs(_det3(self.cell))

    @property
    def lattice_lengths(self) -> Vector:
        """``(a, b, c)`` in Å."""
        a, b, c = (math.sqrt(sum(x * x for x in v)) for v in self.cell)
        return (a, b, c)

    @property
    def lattice_angles(self) -> Vector:
        """``(alpha, beta, gamma)`` in degrees."""
        a, b, c = self.cell
        la, lb, lc = self.lattice_lengths

        def angle(u: Vector, v: Vector, lu: float, lv: float) -> float:
            dot = sum(x * y for x, y in zip(u, v))
            return math.degrees(math.acos(max(-1.0, min(1.0, dot / (lu * lv)))))

        return (angle(b, c, lb, lc), angle(a, c, la, lc), angle(a, b, la, lb))

    @property
    def elements(self) -> List[str]:
        """Unique element symbols in first-appearance order."""
        seen: List[str] = []
        for s in self.symbols:
            if s not in seen:
                seen.append(s)
        return seen

    def get_formula(self) -> str:
        """Hill-ordered formula of the cell contents (``Si2``, ``Na4Cl4``)."""
        counts = Counter(self.symbols)
        order: List[str] = []
        if "C" in counts:
            order.append("C")
            if "H" in counts:
                order.append("H")
        order += sorted(s for s in counts if s not in order)
        return "".join(f"{s}{counts[s] if counts[s] > 1 else ''}" for s in order)

    def get_reduced_formula(self) -> str:
        """Formula divided by the greatest common count, elements in the order
        they first appear (``NaCl``, ``GaAs``)."""
        counts = Counter(self.symbols)
        g = 0
        for n in counts.values():
            g = math.gcd(g, n)
        g = max(g, 1)
        order = self.elements
        return "".join(
            f"{s}{counts[s] // g if counts[s] // g > 1 else ''}" for s in order
        )

    def scaled_positions(self) -> List[Vector]:
        """Fractional coordinates (crystal coordinates) of every atom."""
        inv = _inverse3(self.cell)
        out: List[Vector] = []
        for p in self.positions:
            # r = f · cell  →  f = r · cell⁻¹
            f = tuple(sum(p[k] * inv[k][j] for k in range(3)) for j in range(3))
            out.append(_vec(f))
        return out

    # ── Conversions ───────────────────────────────────────────────────────

    def to_dict(self) -> Dict[str, Any]:
        """Portable form; also the ``molecule`` field of a periodic request."""
        data: Dict[str, Any] = {
            "atoms": list(self.symbols),
            "coords": [list(p) for p in self.positions],
            "cell": [list(v) for v in self.cell],
            "pbc": list(self.pbc),
            "label": self.label,
            "source": self.source,
        }
        if self.magnetic_moments is not None:
            data["magnetic_moments"] = list(self.magnetic_moments)
        return data

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> Crystal:
        if "cell" not in data:
            raise CrystalError(
                "This structure has no unit cell. Periodic engines need a crystal "
                "(load a CIF or POSCAR file, or pick one from the crystal library)."
            )
        return cls(
            symbols=list(data.get("atoms") or data.get("symbols") or []),
            positions=list(data.get("coords") or data.get("positions") or []),
            cell=list(data["cell"]),
            pbc=tuple(data.get("pbc") or (True, True, True)),  # type: ignore[arg-type]
            label=str(data.get("label") or ""),
            source=str(data.get("source") or ""),
            magnetic_moments=data.get("magnetic_moments"),
        )

    def to_ase(self) -> Any:
        """Return an ``ase.Atoms`` (requires the ``ase`` extra)."""
        from ase import Atoms

        atoms = Atoms(
            symbols=self.symbols,
            positions=self.positions,
            cell=self.cell,
            pbc=self.pbc,
        )
        if self.magnetic_moments is not None:
            atoms.set_initial_magnetic_moments(self.magnetic_moments)
        return atoms

    @classmethod
    def from_ase(cls, atoms: Any, *, label: str = "", source: str = "") -> Crystal:
        cell = [tuple(float(x) for x in row) for row in atoms.cell[:]]
        if abs(_det3(cell)) < 1e-6:  # type: ignore[arg-type]
            raise CrystalError(
                "This structure has no unit cell. Periodic engines need a crystal "
                "structure (CIF, POSCAR, XSF or a pw.x input)."
            )
        moments = None
        if atoms.has("initial_magmoms"):
            mm = [float(m) for m in atoms.get_initial_magnetic_moments()]
            if any(abs(m) > 1e-8 for m in mm):
                moments = mm
        return cls(
            symbols=list(atoms.get_chemical_symbols()),
            positions=[tuple(float(x) for x in p) for p in atoms.get_positions()],  # type: ignore[misc]
            cell=cell,  # type: ignore[arg-type]
            pbc=tuple(bool(p) for p in atoms.pbc),  # type: ignore[arg-type]
            label=label or atoms.get_chemical_formula(mode="hill"),
            source=source,
            magnetic_moments=moments,
        )


def _inverse3(m: Sequence[Vector]) -> List[List[float]]:
    (a, b, c), (d, e, f), (g, h, i) = m
    det = _det3(m)
    if abs(det) < 1e-12:
        raise CrystalError("Singular cell matrix.")
    return [
        [(e * i - f * h) / det, (c * h - b * i) / det, (b * f - c * e) / det],
        [(f * g - d * i) / det, (a * i - c * g) / det, (c * d - a * f) / det],
        [(d * h - e * g) / det, (b * g - a * h) / det, (a * e - b * d) / det],
    ]


def is_periodic_request_structure(data: Dict[str, Any]) -> bool:
    """True when a request's ``molecule`` dict carries a unit cell."""
    return isinstance(data, dict) and data.get("cell") is not None


def load_crystal(path: Union[str, Path], *, index: int = 0) -> Crystal:
    """Read a crystal structure file with ASE.

    Supports CIF, POSCAR/CONTCAR/``.vasp``, XSF, extended XYZ with a lattice,
    and pw.x input files. For multi-structure files, *index* picks one.
    """
    p = Path(path)
    if not p.is_file():
        raise CrystalError(f"No such file: {p}")
    fmt = STRUCTURE_FORMATS.get(p.suffix.lower())
    if fmt is None and p.name.upper() in _VASP_NAMES:
        fmt = "vasp"
    try:
        import ase.io
    except ImportError as exc:  # pragma: no cover - ase is a declared extra
        raise CrystalError(
            "Reading crystal files needs ASE: pip install 'quantui[ase]'."
        ) from exc
    try:
        atoms = ase.io.read(str(p), index=index, format=fmt)
    except Exception as exc:  # noqa: BLE001 — ASE raises many reader-specific types
        raise CrystalError(f"Could not read {p.name}: {exc}") from exc
    if isinstance(atoms, list):  # pragma: no cover - index is an int
        atoms = atoms[0]
    if not all(atoms.pbc):
        if fmt in ("cif", "vasp", "espresso-in"):
            atoms.pbc = True
        elif atoms.cell.volume > 1e-6:
            atoms.pbc = True
    return Crystal.from_ase(atoms, label=p.stem, source=p.name)
