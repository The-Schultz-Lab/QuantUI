"""Quantum ESPRESSO parity: QuantUI's QE engine vs pw.x/dos.x on their own."""

from __future__ import annotations

import math

import pytest

from .compare import ParityCheck
from .quantui_side import run_periodic
from .raw import qe_raw

pytestmark = [
    pytest.mark.skipif(
        not qe_raw.available(),
        reason="Quantum ESPRESSO (pw.x) and the SSSP pseudopotentials are not installed",
    ),
]

full = pytest.mark.parity_full

# (case id, library crystal, QuantUI calc type, marks)
CASES = [
    ("si-bands-dos", "Si", "bands_dos", ()),
    ("al-dos", "Al", "dos", ()),
    ("gaas-bands", "GaAs", "band_structure", (full,)),
    ("fe-scf-spin", "Fe", "single_point", (full,)),
]


def _cart_tpiba(frac, cell, a):
    """Crystal (fractional) k-points of *cell* (Å) -> Cartesian, units 2π/a."""
    import numpy as np

    recip = np.linalg.inv(np.asarray(cell, dtype=float)).T  # rows b_i / 2π
    return (np.asarray(frac, dtype=float) @ recip * a).tolist()


def _same_star(u, v, tol=1e-6):
    """Equal up to the cubic point group (permutations and sign changes)."""
    return all(
        abs(p - q) < tol
        for p, q in zip(sorted(abs(x) for x in u), sorted(abs(x) for x in v))
    )


@pytest.mark.parametrize(
    "case_id,key,calc_type", [pytest.param(*c[:3], id=c[0], marks=c[3]) for c in CASES]
)
def test_qe(case_id, key, calc_type, tmp_path, quantui_home):
    from quantui.periodic import build_crystal

    crystal = build_crystal(key)
    saved, res = run_periodic(crystal.to_dict(), calc_type, tmp_path / "quantui")
    raw_crystal = qe_raw.CRYSTALS[key]
    a = raw_crystal.a_angstrom
    chk = ParityCheck("qe", case_id)

    do_bands = calc_type in ("band_structure", "bands_dos")
    do_dos = calc_type in ("dos", "bands_dos")
    spin = bool(res.spin_polarized)
    bands_tpiba = None
    nbnd = None
    if do_bands:
        assert res.bands is not None, "QuantUI returned no band structure"
        bands_tpiba = _cart_tpiba(res.bands.path.kpts, crystal.cell, a)
        nbnd = min(len(k) for s in res.bands.eigenvalues for k in s)
    # pw.x computes 4 bands more than QuantUI shows, so the highest band
    # compared is not the solver's last (least converged) one.
    raw = qe_raw.run(
        key,
        tmp_path / "raw",
        bands_tpiba=bands_tpiba,
        dos=do_dos,
        spin=spin,
        nbnd=nbnd,
        nbnd_bands=None if nbnd is None else nbnd + 4,
    )
    scf = raw["scf"]

    # Settings QuantUI chose, against SSSP's table and the k-spacing rule.
    chk.check("ecutwfc_ry", res.ecutwfc_ry, raw["ecutwfc"], tol="cutoff_ry")
    chk.check("ecutrho_ry", res.ecutrho_ry, raw["ecutrho"], tol="cutoff_ry")
    chk.equal("kgrid", list(res.kgrid), list(raw["kgrid"]), note="0.20 Å⁻¹ spacing")
    if do_dos:
        chk.equal(
            "dos_kgrid",
            list(res.dos_kgrid or []),
            list(raw["dos_kgrid"]),
            note="0.10 Å⁻¹ spacing",
        )

    # SCF.
    chk.check(
        "total_energy_hartree",
        saved.get("energy_hartree"),
        raw["energy_hartree"],
        note="saved result.json vs pw.x '!' total energy",
    )
    fermi_raw = raw["nscf"].fermi_ev if do_dos else scf.fermi_ev
    chk.check(
        "fermi_ev",
        res.fermi_ev,
        fermi_raw,
        note="from the DOS grid" if do_dos else "from the SCF",
    )
    if spin:
        chk.check(
            "total_magnetization", res.total_magnetization, scf.total_magnetization
        )

    # Band structure along QuantUI's path, recomputed by pw.x at the same
    # Cartesian k-points in its own (ibrav) cell.
    path_gap = grid_gap = None
    if do_bands:
        q_eig = [e for s in res.bands.eigenvalues for k in s for e in k[:nbnd]]
        r_eig = [e for s in raw["bands"].eigenvalues for k in s for e in k[:nbnd]]
        chk.check(
            "band_energies_ev",
            q_eig,
            r_eig,
            note=f"{len(bands_tpiba)} k-points × {nbnd} bands",
        )
        textbook = qe_raw.SPECIAL_POINTS[raw_crystal.lattice]
        sp = res.bands.path.special_points
        for label, frac in sp.items():
            if label not in textbook:
                continue
            cart = _cart_tpiba([frac], crystal.cell, a)[0]
            chk.equal(
                f"special_point_{label}",
                _same_star(cart, textbook[label]),
                True,
                note=f"QuantUI {label} at {[round(c, 4) for c in cart]} (2π/a) vs textbook {textbook[label]}",
            )
        path_gap = qe_raw.gap_by_counting(raw["bands"].eigenvalues, scf.n_electrons)
    if do_dos:
        grid_gap = qe_raw.gap_by_counting(raw["nscf"].eigenvalues, scf.n_electrons)
        _compare_dos(chk, res.dos, raw)
    if res.band_gap is not None and (do_bands or do_dos):
        gaps = [g for g in (path_gap, grid_gap) if g is not None]
        if gaps and min(gaps) > 1e-3:
            chk.check(
                "band_gap_ev",
                res.band_gap.gap_ev,
                min(gaps),
                note="electron counting; smaller of band-path and DOS-grid gaps",
            )
            chk.equal("is_metal", bool(res.band_gap.is_metal), False)
        else:
            chk.equal(
                "is_metal",
                bool(res.band_gap.is_metal),
                True,
                note="raw bands cross the Fermi level or odd electron count",
            )
    chk.finish()


def _compare_dos(chk, dos, raw):
    """QuantUI's Gaussian DOS vs dos.x's, on QuantUI's energy grid."""
    import numpy as np

    assert dos is not None, "QuantUI returned no DOS"
    e_q = np.asarray(dos.energies_ev)
    e_r = np.asarray(raw["dos_energies"])
    lo = max(e_q.min(), e_r.min())
    hi = min(e_q.max(), e_r.max(), raw["dos_complete_below_ev"])
    mask = (e_q >= lo) & (e_q <= hi)
    q_vals, r_vals = [], []
    for q_curve, r_curve in zip(dos.dos, raw["dos"]):
        q_vals += list(np.asarray(q_curve)[mask])
        r_vals += list(np.interp(e_q[mask], e_r, np.asarray(r_curve)))
    chk.check(
        "dos_states_per_ev",
        q_vals,
        r_vals,
        note=(
            f"{int(mask.sum())} energies up to {hi:.2f} eV (all bands computed "
            f"below it), σ = {qe_raw.DOS_SIGMA_EV} eV (dos.x ngauss=0)"
        ),
    )
    # Integrated DOS below the Fermi level = electrons (a units check).
    if dos.fermi_ev is not None and math.isfinite(dos.fermi_ev):
        step = float(e_q[1] - e_q[0])
        below = e_q <= dos.fermi_ev
        n_q = float(sum(np.asarray(c)[below].sum() for c in dos.dos) * step)
        chk.check(
            "dos_electrons_below_fermi",
            n_q,
            raw["scf"].n_electrons,
            tol="dos_states_per_ev",
            note="∫ DOS up to E_F; smearing and the 0.1 eV broadening blur the edge",
        )
