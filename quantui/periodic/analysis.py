"""Band gaps and densities of states from Kohn–Sham eigenvalues."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence

#: Gaussian broadening for the DOS (eV). 0.1 eV resolves band-edge features on
#: a 0.1 Å⁻¹ grid without the spiky look of a coarser sampling.
DEFAULT_DOS_SIGMA_EV = 0.10
DEFAULT_DOS_STEP_EV = 0.01
#: A gap counts as direct when the smallest direct gap is within this of the
#: fundamental one. Near-degenerate band edges (LiF's valence band maximum
#: sits ~1 meV above Γ, just off it) would otherwise read as "indirect" from a
#: difference far below the accuracy of the k-sampling and the functional.
DIRECT_GAP_TOLERANCE_EV = 0.02

Eigen = Sequence[Sequence[Sequence[float]]]  # [spin][k][band], eV


@dataclass
class BandGap:
    """Band edges relative to a Fermi level.

    For a metal (a band crosses the Fermi level) ``is_metal`` is True and the
    gap fields are 0. Energies are absolute eV (pw.x's zero), k indices point
    into the k-point list the eigenvalues came from.
    """

    is_metal: bool
    gap_ev: float
    direct_gap_ev: Optional[float]
    is_direct: bool
    vbm_ev: Optional[float]
    cbm_ev: Optional[float]
    vbm_k_index: Optional[int]
    cbm_k_index: Optional[int]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def occupied_band_counts(
    nelec: float, *, lsda: bool = False, total_magnetization: Optional[float] = None
) -> Optional[List[int]]:
    """Fully occupied bands per spin channel for an insulator, else ``None``.

    An odd electron count (spin-degenerate) or a non-integer magnetization
    (LSDA) cannot fill whole bands, so the system is metallic and ``None`` is
    returned.
    """
    n = round(nelec)
    if abs(nelec - n) > 1e-3:
        return None
    if not lsda:
        return [n // 2] if n % 2 == 0 else None
    mag = 0.0 if total_magnetization is None else float(total_magnetization)
    m = round(mag)
    if abs(mag - m) > 0.02 or (n + m) % 2:
        return None
    return [(n + m) // 2, (n - m) // 2]


def band_gap(
    eigenvalues: Eigen,
    fermi_ev: Optional[float] = None,
    *,
    n_occupied: Optional[Sequence[int]] = None,
    tol_ev: float = 1e-3,
    direct_tol_ev: float = DIRECT_GAP_TOLERANCE_EV,
) -> BandGap:
    """Classify metal vs insulator and find the (in)direct gap.

    With *n_occupied* (bands filled per spin, from
    :func:`occupied_band_counts`) the edges come from electron counting: the
    valence band maximum is the top of band ``n_occupied`` and the conduction
    band minimum the bottom of the next band; overlapping edges mean a
    (semi)metal. This does not depend on where smearing placed the Fermi
    level. Without it, a band straddling *fermi_ev* marks a metal and the
    edges are the eigenvalues nearest the Fermi level on either side.

    The gap is called direct when the smallest direct gap is within
    *direct_tol_ev* (:data:`DIRECT_GAP_TOLERANCE_EV`) of the fundamental gap;
    ``gap_ev`` is always the fundamental gap and ``direct_gap_ev`` the
    smallest direct one.
    """
    spins = [s for s in eigenvalues if s]
    if not spins:
        raise ValueError("No eigenvalues.")
    nk = min(len(s) for s in spins)
    vb_k: List[Optional[float]] = [None] * nk  # highest occupied at each k
    cb_k: List[Optional[float]] = [None] * nk  # lowest empty at each k
    if n_occupied is not None:
        if len(n_occupied) != len(spins):
            raise ValueError("n_occupied needs one count per spin channel.")
        for spin, nocc in zip(spins, n_occupied):
            for ik in range(nk):
                k = spin[ik]
                if nocc > 0:
                    occ_top = float(k[nocc - 1])
                    prev = vb_k[ik]
                    vb_k[ik] = occ_top if prev is None else max(prev, occ_top)
                if nocc < len(k):
                    empty_bottom = float(k[nocc])
                    prev = cb_k[ik]
                    cb_k[ik] = empty_bottom if prev is None else min(prev, empty_bottom)
    else:
        if fermi_ev is None:
            raise ValueError("Need a Fermi level or occupied-band counts.")
        for spin in spins:
            nbnd = min(len(k) for k in spin)
            for b in range(nbnd):
                vals = [k[b] for k in spin]
                if min(vals) < fermi_ev - tol_ev and max(vals) > fermi_ev + tol_ev:
                    return BandGap(True, 0.0, None, False, None, None, None, None)
            for ik in range(nk):
                for e in spin[ik]:
                    if e <= fermi_ev:
                        top = vb_k[ik]
                        vb_k[ik] = e if top is None else max(top, e)
                    else:
                        bottom = cb_k[ik]
                        cb_k[ik] = e if bottom is None else min(bottom, e)
    vbm: Optional[float] = None
    cbm: Optional[float] = None
    vbm_k: Optional[int] = None
    cbm_k: Optional[int] = None
    for ik in range(nk):
        v, c = vb_k[ik], cb_k[ik]
        if v is not None and (vbm is None or v > vbm):
            vbm, vbm_k = v, ik
        if c is not None and (cbm is None or c < cbm):
            cbm, cbm_k = c, ik
    if vbm is None or cbm is None:
        # No empty band was computed: the gap cannot be measured.
        return BandGap(False, 0.0, None, False, vbm, cbm, vbm_k, cbm_k)
    if cbm - vbm < tol_ev:
        return BandGap(True, 0.0, None, False, vbm, cbm, vbm_k, cbm_k)
    gap = cbm - vbm
    directs = [c - v for v, c in zip(vb_k, cb_k) if v is not None and c is not None]
    direct = min(directs) if directs else None
    is_direct = direct is not None and direct - gap <= direct_tol_ev + 1e-9
    return BandGap(False, gap, direct, is_direct, vbm, cbm, vbm_k, cbm_k)


@dataclass
class DensityOfStates:
    """Total DOS in states/eV per cell, one curve per spin channel."""

    energies_ev: List[float]
    dos: List[List[float]]  # [spin][energy]
    fermi_ev: Optional[float]
    sigma_ev: float

    @property
    def spin_polarized(self) -> bool:
        return len(self.dos) == 2

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> DensityOfStates:
        return cls(
            energies_ev=[float(v) for v in data["energies_ev"]],
            dos=[[float(v) for v in s] for s in data["dos"]],
            fermi_ev=None if data.get("fermi_ev") is None else float(data["fermi_ev"]),
            sigma_ev=float(data["sigma_ev"]),
        )


def gaussian_dos(
    eigenvalues: Eigen,
    weights: Sequence[float],
    *,
    fermi_ev: Optional[float] = None,
    sigma_ev: float = DEFAULT_DOS_SIGMA_EV,
    step_ev: float = DEFAULT_DOS_STEP_EV,
    emin_ev: Optional[float] = None,
    emax_ev: Optional[float] = None,
    spin_degenerate: Optional[bool] = None,
) -> DensityOfStates:
    """Gaussian-broadened total DOS from eigenvalues on a k-point grid.

    The k weights are renormalized so the DOS of each channel integrates to
    the number of bands × (2 for a spin-degenerate run, 1 per LSDA channel).
    """
    if sigma_ev <= 0 or step_ev <= 0:
        raise ValueError("sigma and step must be positive.")
    import numpy as np

    nspin = len(eigenvalues)
    degenerate = (nspin == 1) if spin_degenerate is None else spin_degenerate
    w = np.asarray(weights, dtype=float)
    if w.sum() <= 0:
        raise ValueError("k-point weights sum to zero.")
    w = w / w.sum() * (2.0 if degenerate else 1.0)
    all_e = np.concatenate([np.asarray(s, dtype=float).ravel() for s in eigenvalues])
    lo = float(all_e.min()) - 5 * sigma_ev if emin_ev is None else float(emin_ev)
    hi = float(all_e.max()) + 5 * sigma_ev if emax_ev is None else float(emax_ev)
    grid = np.arange(lo, hi + step_ev / 2, step_ev)
    norm = 1.0 / (sigma_ev * math.sqrt(2.0 * math.pi))
    curves: List[List[float]] = []
    for spin in eigenvalues:
        e = np.asarray(spin, dtype=float)  # (nk, nbnd)
        dos = np.zeros_like(grid)
        for ik in range(e.shape[0]):
            diff = grid[:, None] - e[ik][None, :]
            dos += w[ik] * norm * np.exp(-0.5 * (diff / sigma_ev) ** 2).sum(axis=1)
        curves.append([float(v) for v in dos])
    return DensityOfStates(
        energies_ev=[float(v) for v in grid],
        dos=curves,
        fermi_ev=fermi_ev,
        sigma_ev=float(sigma_ev),
    )
