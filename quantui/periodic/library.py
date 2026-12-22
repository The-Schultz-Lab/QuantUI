"""A small built-in crystal library for teaching periodic DFT.

Primitive cells built with ``ase.build.bulk`` at room-temperature experimental
lattice constants, so a student can run SCF, bands and DOS without a file.
The set covers the textbook cases: covalent semiconductors (Si, Ge, diamond),
a III-V (GaAs), ionic insulators (NaCl, MgO, LiF), simple and noble metals
(Al, Na, Cu, Ag) and one ferromagnet (bcc Fe, spin-polarized).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from .structure import Crystal


@dataclass(frozen=True)
class CrystalEntry:
    """One library crystal: how to build it and what to expect."""

    key: str
    name: str
    formula: str
    structure: str  # ase.build.bulk crystalstructure
    a: float  # lattice constant, Å (conventional cubic / bcc / fcc cell)
    kind: str  # "semiconductor" | "insulator" | "metal"
    notes: str = ""
    magnetic_moment: Optional[float] = None  # initial μB per atom, if magnetic
    c: Optional[float] = None


#: Experimental lattice constants (Å, near room temperature), from standard
#: tables (Kittel, *Introduction to Solid State Physics*, 8th ed.; Ashcroft &
#: Mermin). PBE typically overestimates them by ~1 %.
CRYSTAL_LIBRARY: Dict[str, CrystalEntry] = {
    entry.key: entry
    for entry in (
        CrystalEntry(
            "Si",
            "Silicon",
            "Si",
            "diamond",
            5.431,
            "semiconductor",
            "Indirect gap; PBE ≈ 0.6 eV vs 1.17 eV measured (the classic DFT gap problem).",
        ),
        CrystalEntry(
            "Ge",
            "Germanium",
            "Ge",
            "diamond",
            5.658,
            "semiconductor",
            "PBE closes the small gap (0.74 eV measured): a known GGA failure.",
        ),
        CrystalEntry(
            "C",
            "Diamond",
            "C",
            "diamond",
            3.567,
            "insulator",
            "Wide indirect gap (5.5 eV measured).",
        ),
        CrystalEntry(
            "GaAs",
            "Gallium arsenide",
            "GaAs",
            "zincblende",
            5.653,
            "semiconductor",
            "Direct gap at Γ (1.42 eV measured).",
        ),
        CrystalEntry(
            "NaCl",
            "Sodium chloride (rock salt)",
            "NaCl",
            "rocksalt",
            5.640,
            "insulator",
            "Ionic insulator, direct gap at Γ.",
        ),
        CrystalEntry(
            "MgO",
            "Magnesium oxide",
            "MgO",
            "rocksalt",
            4.212,
            "insulator",
            "Ionic insulator (7.8 eV measured).",
        ),
        CrystalEntry(
            "LiF",
            "Lithium fluoride",
            "LiF",
            "rocksalt",
            4.026,
            "insulator",
            "One of the widest-gap solids (~14 eV).",
        ),
        CrystalEntry(
            "Al",
            "Aluminium",
            "Al",
            "fcc",
            4.05,
            "metal",
            "Nearly-free-electron metal: parabolic bands, √E-like DOS.",
        ),
        CrystalEntry(
            "Na",
            "Sodium",
            "Na",
            "bcc",
            4.23,
            "metal",
            "Alkali metal, the textbook free-electron case.",
        ),
        CrystalEntry(
            "Cu",
            "Copper",
            "Cu",
            "fcc",
            3.615,
            "metal",
            "Noble metal: narrow d bands below the Fermi level.",
        ),
        CrystalEntry(
            "Ag",
            "Silver",
            "Ag",
            "fcc",
            4.086,
            "metal",
            "Noble metal; compare its d-band position with Cu.",
        ),
        CrystalEntry(
            "Fe",
            "Iron (bcc, ferromagnetic)",
            "Fe",
            "bcc",
            2.867,
            "metal",
            "Ferromagnet: run spin-polarized to see split majority/minority bands.",
            magnetic_moment=2.5,
        ),
    )
}


def list_crystals() -> List[Tuple[str, str]]:
    """``(key, display name)`` pairs for a dropdown, in library order."""
    return [(e.key, e.name) for e in CRYSTAL_LIBRARY.values()]


def build_crystal(key: str, *, a: Optional[float] = None) -> Crystal:
    """Return the primitive cell of library crystal *key*.

    *a* overrides the lattice constant (Å), e.g. for an equation-of-state scan.
    """
    try:
        entry = CRYSTAL_LIBRARY[key]
    except KeyError:
        known = ", ".join(CRYSTAL_LIBRARY)
        raise KeyError(f"Unknown crystal {key!r}; choose one of: {known}") from None
    from ase.build import bulk

    lattice = float(a) if a is not None else entry.a
    atoms = bulk(entry.formula, entry.structure, a=lattice, c=entry.c)
    if entry.magnetic_moment is not None:
        atoms.set_initial_magnetic_moments([entry.magnetic_moment] * len(atoms))
    return Crystal.from_ase(atoms, label=entry.name, source=f"library:{key}")
