"""Result types for periodic (plane-wave) calculations."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from .analysis import BandGap, DensityOfStates
from .kpoints import BandPath
from .qe_xml import HARTREE_TO_EV

RESULT_SCHEMA = "quantui.periodic/1"


@dataclass
class BandStructure:
    """Eigenvalues along a band path; ``eigenvalues[spin][k][band]`` in eV."""

    path: BandPath
    eigenvalues: List[List[List[float]]]
    fermi_ev: Optional[float]

    @property
    def spin_polarized(self) -> bool:
        return len(self.eigenvalues) == 2

    def to_dict(self) -> Dict[str, Any]:
        return {
            "path": self.path.to_dict(),
            "eigenvalues": self.eigenvalues,
            "fermi_ev": self.fermi_ev,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> BandStructure:
        return cls(
            path=BandPath.from_dict(data["path"]),
            eigenvalues=[
                [[float(e) for e in k] for k in spin] for spin in data["eigenvalues"]
            ],
            fermi_ev=None if data.get("fermi_ev") is None else float(data["fermi_ev"]),
        )


@dataclass
class PeriodicResult:
    """Everything one SCF (+ bands, + DOS) run produced.

    Energies are per unit cell. ``band_gap`` comes from the densest
    information available: the band path when it was computed (it passes
    through the high-symmetry points where band edges usually sit), else the
    DOS grid, else the SCF grid; ``gap_source`` says which.
    """

    formula: str
    label: str
    structure: Dict[str, Any]
    method: str
    pseudo_family: str
    ecutwfc_ry: float
    ecutrho_ry: float
    kgrid: Tuple[int, int, int]
    occupations: str
    degauss_ry: Optional[float]
    spin_polarized: bool
    energy_hartree: float
    converged: bool
    n_scf_steps: int
    fermi_ev: Optional[float]
    band_gap: Optional[BandGap] = None
    gap_source: str = ""
    total_magnetization: Optional[float] = None
    bands: Optional[BandStructure] = None
    dos: Optional[DensityOfStates] = None
    dos_kgrid: Optional[Tuple[int, int, int]] = None
    calc_type: str = "single_point"
    workdir: str = ""
    pw_version: str = ""
    wall_time_s: float = 0.0
    warnings: List[str] = field(default_factory=list)
    engine_id: str = "qe"
    #: When the run started, ``YYYY-MM-DD_HH-MM-SS-ffffff`` like molecular
    #: results (History sorts and labels by it). Empty on results saved
    #: before QE.7b; :mod:`quantui.periodic.history` falls back to the folder.
    timestamp: str = ""

    # ── Convenience ───────────────────────────────────────────────────────

    @property
    def energy_ev(self) -> float:
        return self.energy_hartree * HARTREE_TO_EV

    @property
    def n_atoms(self) -> int:
        return len(self.structure.get("atoms") or [])

    @property
    def energy_per_atom_ev(self) -> float:
        return self.energy_ev / max(self.n_atoms, 1)

    @property
    def is_metal(self) -> Optional[bool]:
        return None if self.band_gap is None else self.band_gap.is_metal

    @property
    def gap_ev(self) -> Optional[float]:
        return None if self.band_gap is None else self.band_gap.gap_ev

    def summary_lines(self) -> List[str]:
        """Plain-text summary for logs and the results card."""
        kg = "×".join(str(n) for n in self.kgrid)
        lines = [
            f"{self.label or self.formula}: {self.method} / {self.pseudo_family}, "
            f"ecutwfc {self.ecutwfc_ry:g} Ry, ecutrho {self.ecutrho_ry:g} Ry, "
            f"k-grid {kg}",
            f"Total energy: {self.energy_hartree:.8f} Ha "
            f"({self.energy_ev:.4f} eV; {self.energy_per_atom_ev:.4f} eV/atom)"
            + ("" if self.converged else "  [SCF NOT converged]"),
        ]
        if self.fermi_ev is not None:
            lines.append(f"Fermi energy: {self.fermi_ev:.4f} eV")
        if self.band_gap is not None:
            if self.band_gap.is_metal:
                lines.append("Band gap: none (metal)")
            else:
                kind = "direct" if self.band_gap.is_direct else "indirect"
                lines.append(
                    f"Band gap: {self.band_gap.gap_ev:.3f} eV ({kind}, from the "
                    f"{self.gap_source})"
                )
        if self.spin_polarized and self.total_magnetization is not None:
            lines.append(f"Total magnetization: {self.total_magnetization:.3f} μB/cell")
        return lines

    # ── Persistence ───────────────────────────────────────────────────────

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": RESULT_SCHEMA,
            "engine_id": self.engine_id,
            "calc_type": self.calc_type,
            "formula": self.formula,
            "label": self.label,
            "structure": self.structure,
            "method": self.method,
            "pseudo_family": self.pseudo_family,
            "ecutwfc_ry": self.ecutwfc_ry,
            "ecutrho_ry": self.ecutrho_ry,
            "kgrid": list(self.kgrid),
            "occupations": self.occupations,
            "degauss_ry": self.degauss_ry,
            "spin_polarized": self.spin_polarized,
            "energy_hartree": self.energy_hartree,
            "converged": self.converged,
            "n_scf_steps": self.n_scf_steps,
            "fermi_ev": self.fermi_ev,
            "band_gap": None if self.band_gap is None else self.band_gap.to_dict(),
            "gap_source": self.gap_source,
            "total_magnetization": self.total_magnetization,
            "bands": None if self.bands is None else self.bands.to_dict(),
            "dos": None if self.dos is None else self.dos.to_dict(),
            "dos_kgrid": None if self.dos_kgrid is None else list(self.dos_kgrid),
            "workdir": self.workdir,
            "pw_version": self.pw_version,
            "wall_time_s": self.wall_time_s,
            "warnings": list(self.warnings),
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> PeriodicResult:
        gap = data.get("band_gap")
        dos_k = data.get("dos_kgrid")
        return cls(
            formula=str(data["formula"]),
            label=str(data.get("label") or ""),
            structure=dict(data["structure"]),
            method=str(data["method"]),
            pseudo_family=str(data.get("pseudo_family") or ""),
            ecutwfc_ry=float(data["ecutwfc_ry"]),
            ecutrho_ry=float(data["ecutrho_ry"]),
            kgrid=tuple(int(n) for n in data["kgrid"]),  # type: ignore[arg-type]
            occupations=str(data.get("occupations") or ""),
            degauss_ry=data.get("degauss_ry"),
            spin_polarized=bool(data.get("spin_polarized")),
            energy_hartree=float(data["energy_hartree"]),
            converged=bool(data["converged"]),
            n_scf_steps=int(data.get("n_scf_steps") or 0),
            fermi_ev=data.get("fermi_ev"),
            band_gap=None if gap is None else BandGap(**gap),
            gap_source=str(data.get("gap_source") or ""),
            total_magnetization=data.get("total_magnetization"),
            bands=(
                None
                if data.get("bands") is None
                else BandStructure.from_dict(data["bands"])
            ),
            dos=(
                None
                if data.get("dos") is None
                else DensityOfStates.from_dict(data["dos"])
            ),
            dos_kgrid=None if dos_k is None else tuple(int(n) for n in dos_k),  # type: ignore[arg-type]
            calc_type=str(data.get("calc_type") or "single_point"),
            workdir=str(data.get("workdir") or ""),
            pw_version=str(data.get("pw_version") or ""),
            wall_time_s=float(data.get("wall_time_s") or 0.0),
            warnings=list(data.get("warnings") or []),
            engine_id=str(data.get("engine_id") or "qe"),
            timestamp=str(data.get("timestamp") or ""),
        )

    def save_json(self, path: Union[str, Path]) -> Path:
        p = Path(path)
        p.write_text(json.dumps(self.to_dict(), indent=1), encoding="utf-8")
        return p

    @classmethod
    def load_json(cls, path: Union[str, Path]) -> PeriodicResult:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
