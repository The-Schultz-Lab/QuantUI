"""k-point sampling: Monkhorst–Pack grids and high-symmetry band paths."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Sequence, Tuple

from .structure import Crystal

#: Default reciprocal-space spacing (Å⁻¹, 2π included) for the SCF grid.
#: ~0.2 Å⁻¹ converges total energies of semiconductors to a few meV/atom;
#: metals want the finer DOS value or smearing.
DEFAULT_SCF_KSPACING = 0.20
#: Finer spacing for the non-self-consistent DOS grid.
DEFAULT_DOS_KSPACING = 0.10
#: Default number of k-points along the whole band path.
DEFAULT_BAND_NPOINTS = 120


def reciprocal_lengths(cell: Sequence[Sequence[float]]) -> Tuple[float, float, float]:
    """Lengths |b_i| of the reciprocal lattice vectors (Å⁻¹, with the 2π)."""
    a1, a2, a3 = ([float(x) for x in v] for v in cell)

    def cross(u: List[float], v: List[float]) -> List[float]:
        return [
            u[1] * v[2] - u[2] * v[1],
            u[2] * v[0] - u[0] * v[2],
            u[0] * v[1] - u[1] * v[0],
        ]

    vol = sum(x * y for x, y in zip(a1, cross(a2, a3)))
    if abs(vol) < 1e-12:
        raise ValueError("Singular cell.")
    out = []
    for u, v in ((a2, a3), (a3, a1), (a1, a2)):
        b = [2 * math.pi * c / vol for c in cross(u, v)]
        out.append(math.sqrt(sum(c * c for c in b)))
    return (out[0], out[1], out[2])


def kgrid_from_spacing(
    crystal: Crystal, spacing: float = DEFAULT_SCF_KSPACING
) -> Tuple[int, int, int]:
    """Monkhorst–Pack grid with at most *spacing* Å⁻¹ between k-points.

    Non-periodic directions (``pbc`` False, e.g. the vacuum axis of a slab)
    get a single k-point.
    """
    if spacing <= 0:
        raise ValueError("k-point spacing must be positive.")
    lengths = reciprocal_lengths(crystal.cell)
    grid = [
        max(1, math.ceil(length / spacing - 1e-9)) if periodic else 1
        for length, periodic in zip(lengths, crystal.pbc)
    ]
    return (grid[0], grid[1], grid[2])


_GREEK = {"G": "Γ"}


def pretty_label(label: str) -> str:
    """Display form of an ASE special-point label (``G`` → ``Γ``, ``U,K`` → ``U|K``)."""
    parts = [_GREEK.get(p, p) for p in label.split(",")]
    return "|".join(parts)


@dataclass
class BandPath:
    """A high-symmetry path through the Brillouin zone.

    Attributes:
        path: ASE path string (``"GXWKGLUWLK,UX"``; commas mark jumps).
        kpts: Fractional (crystal) coordinates of each k-point.
        x: Cumulative path distance (Å⁻¹) for plotting.
        label_x: x position of each special point.
        labels: Display label of each special point.
        special_points: Fractional coordinates of the named points.
    """

    path: str
    kpts: List[Tuple[float, float, float]]
    x: List[float]
    label_x: List[float]
    labels: List[str]
    special_points: Dict[str, Tuple[float, float, float]] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "path": self.path,
            "kpts": [list(k) for k in self.kpts],
            "x": list(self.x),
            "label_x": list(self.label_x),
            "labels": list(self.labels),
            "special_points": {k: list(v) for k, v in self.special_points.items()},
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> BandPath:
        return cls(
            path=str(data["path"]),
            kpts=[tuple(float(c) for c in k) for k in data["kpts"]],  # type: ignore[misc]
            x=[float(v) for v in data["x"]],
            label_x=[float(v) for v in data["label_x"]],
            labels=[str(v) for v in data["labels"]],
            special_points={
                k: tuple(float(c) for c in v)  # type: ignore[misc]
                for k, v in (data.get("special_points") or {}).items()
            },
        )


def band_path(
    crystal: Crystal,
    *,
    npoints: int = DEFAULT_BAND_NPOINTS,
    path: str | None = None,
) -> BandPath:
    """Standard high-symmetry path for *crystal*'s Bravais lattice.

    Uses ASE's Setyawan–Curtarolo paths (Comput. Mater. Sci. 49, 299 (2010)),
    expressed in the basis of the cell as given, so the k-points can be fed to
    pw.x in crystal coordinates without re-standardizing the structure.
    """
    from ase.cell import Cell

    cell = Cell(crystal.cell)
    bp = cell.bandpath(path=path, npoints=max(int(npoints), 2), pbc=crystal.pbc)
    x, raw_x, raw_labels = bp.get_linear_kpoint_axis()
    # A path jump ("…K,UX") puts two labels at the same x: show them as "K|U".
    label_x: List[float] = []
    labels: List[str] = []
    for pos, lab in zip(raw_x, raw_labels):
        text = pretty_label(str(lab))
        if label_x and abs(float(pos) - label_x[-1]) < 1e-9:
            labels[-1] = f"{labels[-1]}|{text}"
        else:
            label_x.append(float(pos))
            labels.append(text)
    return BandPath(
        path=str(bp.path),
        kpts=[(float(k[0]), float(k[1]), float(k[2])) for k in bp.kpts],
        x=[float(v) for v in x],
        label_x=label_x,
        labels=labels,
        special_points={
            str(k): (float(v[0]), float(v[1]), float(v[2]))
            for k, v in bp.special_points.items()
        },
    )
