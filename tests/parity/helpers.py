"""Small helpers shared by the parity tests (test side, may use NumPy)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

AU_TO_DEBYE = 2.541746473  # e·bohr -> Debye (CODATA 2018)
EV_PER_ANG_TO_HARTREE_PER_BOHR = 0.529177210903 / 27.211386245988


def final_coords(data: Dict[str, Any]) -> Optional[List[List[float]]]:
    """QuantUI's saved final geometry (Å) of an optimization."""
    final = data.get("final_molecule") or {}
    coords = final.get("coords") or (data.get("geometry") or {}).get("coordinates")
    return [list(map(float, c)) for c in coords] if coords else None


def max_atom_gradient(gradient: Sequence[Sequence[float]]) -> float:
    """Largest per-atom gradient norm."""
    import numpy as np

    g = np.asarray(gradient, dtype=float).reshape(-1, 3)
    return float(np.sqrt((g**2).sum(axis=1)).max())


def fmax_limit(fmax_ev_ang: float) -> float:
    """ASE's force criterion (eV/Å) as a gradient bound in Eh/bohr, +1 %."""
    return fmax_ev_ang * EV_PER_ANG_TO_HARTREE_PER_BOHR * 1.01 + 1e-6


def dipole_debye(dipole_au: Sequence[float]) -> List[float]:
    return [float(v) * AU_TO_DEBYE for v in dipole_au]


def norm(vec: Sequence[float]) -> float:
    return float(sum(float(v) ** 2 for v in vec) ** 0.5)


def thermo_of(native: Any) -> Dict[str, Any]:
    """The thermochemistry QuantUI attached to a frequency result."""
    thermo = getattr(native, "thermo", None)
    if thermo is None:
        return {}
    return {
        k: getattr(thermo, k, None)
        for k in (
            "zpve_hartree",
            "H_hartree",
            "G_hartree",
            "S_jmol",
            "temperature_k",
            "pressure_atm",
            "symmetry_number",
        )
    }


def sorted_vibrations(freqs: Sequence[float], ints: Sequence[float]):
    pairs = sorted(zip(map(float, freqs), map(float, ints)))
    return [p[0] for p in pairs], [p[1] for p in pairs]
