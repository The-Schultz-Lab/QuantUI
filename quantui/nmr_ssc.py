"""Indirect nuclear spin-spin coupling constants J (Hz) from PySCF.

Uses ``pyscf.prop.ssc`` (pyscf-properties) on a converged closed-shell
RHF/RKS reference. All four non-relativistic Ramsey terms are computed and
reported separately:

* **FC** — Fermi contact (usually the largest for ¹J(C,H) and ²J/³J(H,H)),
* **SD** — spin-dipolar,
* **PSO** — paramagnetic spin-orbit,
* **DSO** — diamagnetic spin-orbit.

The FC and SD perturbations are triplet: their response equations use the
full triplet kernel (HF exchange and the functional's XC kernel). The PSO
perturbation is imaginary, so for DFT its response contains only the exact-
exchange part of the functional (no XC kernel — the usual non-current DFT
treatment; for a pure functional like PBE the PSO term is uncoupled). The
DSO term needs no response.

Only ¹H and ¹³C nuclei are coupled (H–H, C–H, C–C pairs), with the
magnetogyric ratios of those isotopes. Results are for the single, static
geometry: couplings that rotation averages in the real molecule (e.g. within a
CH₃ group) are not averaged here.
"""

from __future__ import annotations

from collections import deque
from typing import IO, Any, Dict, List, Optional, Sequence

#: The coupled nuclei and the isotope each one stands for.
SSC_ISOTOPES: Dict[str, str] = {"H": "1H", "C": "13C"}
#: Ramsey terms included, in the order they are reported.
SSC_TERMS = ("FC", "SD", "PSO", "DSO")
SSC_TERMS_NOTE = (
    "All four terms included: Fermi contact (FC), spin-dipolar (SD), "
    "paramagnetic spin-orbit (PSO) and diamagnetic spin-orbit (DSO). For DFT "
    "the PSO response uses only the functional's exact-exchange part (no XC "
    "kernel for an imaginary perturbation)."
)
_MAX_CYCLE_CPHF = 50
_CPHF_CONV_TOL = 1e-9


def bond_count_matrix(
    atoms: Sequence[str], coords: Sequence[Sequence[float]]
) -> List[List[Optional[int]]]:
    """Fewest bonds between every pair of atoms (``None`` = not connected).

    Bonds by covalent radii (:func:`quantui.connectivity.covalent_bonds`).
    """
    from .connectivity import covalent_bonds

    n = len(atoms)
    nbrs: List[List[int]] = [[] for _ in range(n)]
    for i, j in covalent_bonds(atoms, coords):
        nbrs[i].append(j)
        nbrs[j].append(i)
    out: List[List[Optional[int]]] = []
    for s in range(n):
        dist: List[Optional[int]] = [None] * n
        dist[s] = 0
        q = deque([s])
        while q:
            u = q.popleft()
            for v in nbrs[u]:
                if dist[v] is None:
                    dist[v] = dist[u] + 1  # type: ignore[operator]
                    q.append(v)
        out.append(dist)
    return out


def coupling_label(n_bonds: Optional[int]) -> str:
    """``"¹J"``, ``"²J"``, ``"³J"`` … for a coupling through *n_bonds* bonds."""
    sup = "⁰¹²³⁴⁵⁶⁷⁸⁹"
    if n_bonds is None or n_bonds < 1:
        return "J"
    return "".join(sup[int(d)] for d in str(n_bonds)) + "J"


def coupled_pairs(atom_symbols: Sequence[str]) -> List[tuple]:
    """``(i, j)`` with ``i > j`` for every H–H, C–H and C–C pair."""
    idx = [k for k, s in enumerate(atom_symbols) if s in SSC_ISOTOPES]
    return [(i, j) for a, i in enumerate(idx) for j in idx[:a]]


def ssc_unsupported_reason(mf: Any) -> str:
    """Why SSC cannot run on this SCF object ("" if it can)."""
    from pyscf import scf

    if not isinstance(mf, scf.hf.RHF) or isinstance(mf, scf.rohf.ROHF):
        return "J couplings need a closed-shell RHF/RKS reference."
    if getattr(mf, "with_solvent", None) is not None:
        return "J couplings are computed in the gas phase only."
    return ""


def compute_j_couplings(
    mf: Any,
    atom_symbols: Sequence[str],
    coords_angstrom: Sequence[Sequence[float]],
    *,
    stream: Optional[IO[str]] = None,
) -> Dict[str, Any]:
    """J (Hz) for every H–H, C–H and C–C pair of a converged closed-shell SCF.

    Returns the ``spectra["nmr"]["j_couplings"]`` block::

        {"pairs": [{"atoms": [i, j], "label": "C1–H2", "n_bonds": 1,
                    "j_hz": ..., "fc_hz": ..., "sd_hz": ..., "pso_hz": ...,
                    "dso_hz": ...}, ...],
         "terms": ["FC", "SD", "PSO", "DSO"], "terms_note": "...",
         "isotopes": {"H": "1H", "C": "13C"}, "unit": "Hz"}

    Atom indices are 0-based; pairs are ordered ``i < j``.
    """
    import numpy as np
    from pyscf.data import nist
    from pyscf.data.gyro import get_nuc_g_factor
    from pyscf.prop import ssc as _ssc

    reason = ssc_unsupported_reason(mf)
    if reason:
        raise ValueError(reason)
    pairs = coupled_pairs(atom_symbols)
    block: Dict[str, Any] = {
        "pairs": [],
        "terms": list(SSC_TERMS),
        "terms_note": SSC_TERMS_NOTE,
        "isotopes": dict(SSC_ISOTOPES),
        "unit": "Hz",
    }
    if not pairs:
        return block

    mol = mf.mol
    obj = _ssc.RHF(mf)
    obj.nuc_pair = pairs
    obj.with_fcsd = True
    obj.cphf = True
    obj.max_cycle_cphf = _MAX_CYCLE_CPHF
    obj.conv_tol = _CPHF_CONV_TOL
    obj.verbose = 0
    if stream is not None:
        stream.write(
            f"\nSpin-spin coupling: {len(pairs)} pair(s) " "(FC + SD + PSO + DSO)…\n"
        )

    dm0 = mf.make_rdm1()
    dso = np.asarray(obj.make_dso(mol, dm0))
    mo1 = obj.solve_mo1()[0]
    pso = np.asarray(obj.make_pso(mol, mo1, mf.mo_coeff, mf.mo_occ))
    fcsd = np.asarray(obj.make_fcsd(pairs))
    fc = np.asarray(obj.make_fc(pairs))

    nuc_magneton = 0.5 * (nist.E_MASS / nist.PROTON_MASS)
    au2hz = nist.HARTREE2J / nist.PLANCK * nuc_magneton**2

    def iso(t: Any) -> float:
        return float(np.trace(t) / 3.0)

    bonds = bond_count_matrix(list(atom_symbols), coords_angstrom)
    for k, (i, j) in enumerate(pairs):
        g = get_nuc_g_factor(atom_symbols[i]) * get_nuc_g_factor(atom_symbols[j])
        fc_hz = au2hz * g * iso(fc[k])
        sd_hz = au2hz * g * (iso(fcsd[k]) - iso(fc[k]))
        pso_hz = au2hz * g * iso(pso[k])
        dso_hz = au2hz * g * iso(dso[k])
        a, b = sorted((i, j))
        block["pairs"].append(
            {
                "atoms": [a, b],
                "label": f"{atom_symbols[a]}{a + 1}–{atom_symbols[b]}{b + 1}",
                "n_bonds": bonds[a][b],
                "j_hz": fc_hz + sd_hz + pso_hz + dso_hz,
                "fc_hz": fc_hz,
                "sd_hz": sd_hz,
                "pso_hz": pso_hz,
                "dso_hz": dso_hz,
            }
        )
    block["pairs"].sort(key=lambda p: (p["atoms"][0], p["atoms"][1]))
    return block
