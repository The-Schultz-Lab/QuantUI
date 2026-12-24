"""PBE lattice constants and band gaps of the crystal library, as a weekly check.

M-QE, QE.11. For each library crystal this runs, with QuantUI's own
Quantum ESPRESSO path (:func:`quantui.periodic.run_qe`):

* an equation of state: SCF energies at seven lattice constants around the
  experimental one, fitted with a third-order Birch–Murnaghan curve, giving
  the PBE lattice constant ``a0`` and bulk modulus ``B0``;
* a band structure at the library's (experimental) lattice constant, giving
  the PBE band gap, its kind (direct / indirect) and metal vs insulator.

It then checks them against:

* **all-electron PBE lattice constants** (WIEN2k) of
  Haas, Tran & Blaha, Phys. Rev. B 79, 085104 (2009),
  https://doi.org/10.1103/PhysRevB.79.085104, Table I. SSSP efficiency
  pseudopotentials reproduce all-electron equations of state closely, so a
  1 % tolerance is generous and a miss means a broken setup, not physics;
* **QuantUI's own band gaps** from the first validated run (QE 7.5, SSSP
  1.1.2 efficiency, Standard k-points; recorded in :data:`GAP_BASELINE_EV`),
  to ±0.10 eV: published PBE gaps differ by several tenths of an eV with the
  lattice constant and code used, so the literature is a context column, not
  a pass/fail line;
* physics that must not change: metals are metals, insulators have a gap
  below the measured one (the GGA gap problem), silicon and diamond are
  indirect, GaAs is direct at Γ.

Run it with ``python -m quantui.periodic.benchmark --json out.json --markdown
out.md`` (exit code 1 on a failed check); ``.github/workflows/qe-benchmark.yml``
does that weekly.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .analysis import DIRECT_GAP_TOLERANCE_EV

#: Haas, Tran & Blaha, PRB 79, 085104 (2009), Table I: all-electron PBE
#: lattice constant and the zero-point-corrected experimental one (Å).
LATTICE_REFERENCE: Dict[str, Tuple[float, float]] = {
    "C": (3.575, 3.544),
    "Si": (5.475, 5.415),
    "Ge": (5.769, 5.639),
    "GaAs": (5.757, 5.637),
    "NaCl": (5.714, 5.565),
    "MgO": (4.261, 4.186),
    "LiF": (4.071, 3.960),
    "Al": (4.041, 4.019),
    "Cu": (3.632, 3.596),
    "Ag": (4.152, 4.062),
    "Na": (4.196, 4.209),
}
LATTICE_SOURCE = (
    "Haas, Tran & Blaha, Phys. Rev. B 79, 085104 (2009), Table I "
    "(all-electron WIEN2k PBE)"
)

#: Published PBE gaps (eV), context only: Matsushita, Nakamura & Oshiyama,
#: Phys. Rev. B 84, 075205 (2011), Table I (plane waves, norm-conserving
#: pseudopotentials). Their lattice constants differ from the library's, so
#: these are not pass/fail references.
GAP_LITERATURE_EV: Dict[str, float] = {
    "C": 4.01,
    "Si": 0.61,
    "Ge": 0.0,
    "MgO": 4.95,
    "LiF": 9.70,
    "NaCl": 5.13,
}
GAP_LITERATURE_SOURCE = (
    "Matsushita, Nakamura & Oshiyama, Phys. Rev. B 84, 075205 (2011), Table I"
)

#: Measured gaps (eV) the PBE gap must stay below (the library's notes).
GAP_EXPERIMENT_EV: Dict[str, float] = {
    "C": 5.48,
    "Si": 1.17,
    "Ge": 0.74,
    "GaAs": 1.52,
    "MgO": 7.83,
    "LiF": 14.20,
    "NaCl": 9.0,
}

#: QuantUI's band gaps (eV) at the library lattice constants from the first
#: validated run (QE 7.5, SSSP 1.1.2 efficiency, Standard k-points,
#: 2026-12-24). A change beyond GAP_TOLERANCE_EV means the pseudopotentials,
#: cutoffs, k-points or the gap analysis changed: look before updating it.
GAP_BASELINE_EV: Dict[str, float] = {
    "C": 4.144,
    "Si": 0.575,
    "Ge": 0.029,
    "GaAs": 0.537,
    "NaCl": 5.105,
    "MgO": 4.723,
    "LiF": 9.078,
    "Al": 0.0,
    "Cu": 0.0,
    "Ag": 0.0,
    "Na": 0.0,
}

#: Expected kind of gap at the library geometry ("metal" for metals).
EXPECTED_KIND: Dict[str, str] = {
    "C": "indirect",
    "Si": "indirect",
    "GaAs": "direct",
    "NaCl": "direct",
    "MgO": "direct",
    "LiF": "direct",
    "Al": "metal",
    "Na": "metal",
    "Cu": "metal",
    "Ag": "metal",
}

LATTICE_TOLERANCE_PCT = 1.0
GAP_TOLERANCE_EV = 0.10
#: Same tolerance as the app's gap analysis: a gap counts as direct when the
#: smallest direct gap is within this of the fundamental gap (LiF's VBM sits
#: 1 meV above Γ, just off it).
KIND_TOLERANCE_EV = DIRECT_GAP_TOLERANCE_EV
#: Crystals the weekly check runs (Fe is magnetic and has no reference here).
BENCHMARK_CRYSTALS: Tuple[str, ...] = tuple(LATTICE_REFERENCE)
#: Fractional changes of the lattice constant in the equation of state.
EOS_STRAINS: Tuple[float, ...] = (-0.03, -0.02, -0.01, 0.0, 0.01, 0.02, 0.03)
_EV_A3_TO_GPA = 160.21766208


# ── Equation of state ────────────────────────────────────────────────────


def birch_murnaghan_fit(
    volumes: Sequence[float], energies: Sequence[float]
) -> Tuple[float, float, float, float]:
    """Third-order Birch–Murnaghan fit of E(V).

    Fits E as a cubic polynomial in x = V^(-2/3), which is exactly the BM
    form, and returns ``(V0, E0, B0, B0')`` with B0 in the units of E/V
    (eV/Å³ for eV and Å³). Raises ``ValueError`` when the points do not
    bracket a minimum.
    """
    import numpy as np

    v = np.asarray(volumes, dtype=float)
    e = np.asarray(energies, dtype=float)
    if len(v) < 5:
        raise ValueError("An equation of state needs at least five points.")
    x = v ** (-2.0 / 3.0)
    coeffs = np.polyfit(x, e, 3)
    deriv = np.polyder(coeffs)
    roots = [
        r.real
        for r in np.roots(deriv)
        if abs(r.imag) < 1e-12 and x.min() * 0.9 <= r.real <= x.max() * 1.1
    ]
    roots = [r for r in roots if np.polyval(np.polyder(deriv), r) > 0]
    if not roots:
        raise ValueError("The energies have no minimum inside the scanned range.")
    x0 = min(roots, key=lambda r: abs(r - x.mean()))
    v0 = x0 ** (-1.5)
    e0 = float(np.polyval(coeffs, x0))
    # B = V d²E/dV²; with x = V^(-2/3): dE/dV = E'(x)·dx/dV, etc.
    d1 = np.polyval(deriv, x0)
    d2 = np.polyval(np.polyder(deriv), x0)
    dxdv = -2.0 / 3.0 * v0 ** (-5.0 / 3.0)
    d2xdv2 = 10.0 / 9.0 * v0 ** (-8.0 / 3.0)
    b0 = v0 * (d2 * dxdv**2 + d1 * d2xdv2)

    # B0' from a numerical derivative of B(V) = V E''(V) around V0.
    def bulk(vv: float) -> float:
        xx = vv ** (-2.0 / 3.0)
        dx = -2.0 / 3.0 * vv ** (-5.0 / 3.0)
        ddx = 10.0 / 9.0 * vv ** (-8.0 / 3.0)
        return float(
            vv
            * (np.polyval(np.polyder(deriv), xx) * dx**2 + np.polyval(deriv, xx) * ddx)
        )

    h = 1e-3 * v0
    bp = -v0 * (bulk(v0 + h) - bulk(v0 - h)) / (2 * h) / b0
    return float(v0), e0, float(b0), float(bp)


# ── Results ──────────────────────────────────────────────────────────────


@dataclass
class CrystalBenchmark:
    """One crystal's numbers and checks."""

    key: str
    a_exp_library: float
    a0: Optional[float] = None
    b0_gpa: Optional[float] = None
    a_ref: Optional[float] = None
    a_error_pct: Optional[float] = None
    gap_ev: Optional[float] = None
    gap_kind: str = ""
    gap_baseline_ev: Optional[float] = None
    gap_literature_ev: Optional[float] = None
    gap_experiment_ev: Optional[float] = None
    eos: List[Tuple[float, float]] = field(default_factory=list)  # (a, E eV/cell)
    failures: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    wall_time_s: float = 0.0

    @property
    def passed(self) -> bool:
        return not self.failures


@dataclass
class BenchmarkReport:
    crystals: List[CrystalBenchmark]
    pw_version: str = ""
    kpoints: str = "Standard"
    started: str = ""
    wall_time_s: float = 0.0

    @property
    def passed(self) -> bool:
        return all(c.passed for c in self.crystals)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "passed": self.passed,
            "pw_version": self.pw_version,
            "kpoints": self.kpoints,
            "started": self.started,
            "wall_time_s": self.wall_time_s,
            "lattice_source": LATTICE_SOURCE,
            "gap_literature_source": GAP_LITERATURE_SOURCE,
            "tolerances": {
                "lattice_pct": LATTICE_TOLERANCE_PCT,
                "gap_ev": GAP_TOLERANCE_EV,
            },
            "crystals": [asdict(c) | {"passed": c.passed} for c in self.crystals],
        }


def check_crystal(row: CrystalBenchmark) -> CrystalBenchmark:
    """Fill ``row.failures`` from its numbers (pure; unit-tested)."""
    row.failures = []
    if row.a0 is not None and row.a_ref is not None:
        row.a_error_pct = 100.0 * (row.a0 - row.a_ref) / row.a_ref
        if abs(row.a_error_pct) > LATTICE_TOLERANCE_PCT:
            row.failures.append(
                f"lattice constant {row.a0:.3f} Å is {row.a_error_pct:+.2f} % from "
                f"the all-electron PBE {row.a_ref:.3f} Å (tolerance "
                f"±{LATTICE_TOLERANCE_PCT:g} %)"
            )
    expected = EXPECTED_KIND.get(row.key)
    if expected and row.gap_kind:
        if expected == "metal" and row.gap_kind != "metal":
            row.failures.append(f"a metal came out with a {row.gap_kind} gap")
        elif expected != "metal" and row.gap_kind == "metal":
            row.failures.append("an insulator came out metallic")
        elif expected != "metal" and row.gap_kind != expected:
            row.failures.append(f"gap is {row.gap_kind}, expected {expected}")
    if row.gap_ev is not None and row.gap_experiment_ev is not None:
        if row.gap_kind != "metal" and row.gap_ev >= row.gap_experiment_ev:
            row.failures.append(
                f"PBE gap {row.gap_ev:.2f} eV is not below the measured "
                f"{row.gap_experiment_ev:.2f} eV"
            )
    if row.gap_ev is not None and row.gap_baseline_ev is not None:
        if abs(row.gap_ev - row.gap_baseline_ev) > GAP_TOLERANCE_EV:
            row.failures.append(
                f"gap {row.gap_ev:.3f} eV moved from QuantUI's baseline "
                f"{row.gap_baseline_ev:.3f} eV (tolerance ±{GAP_TOLERANCE_EV:g} eV)"
            )
    return row


def gap_kind(gap: Any) -> str:
    """``"metal"``, ``"direct"`` or ``"indirect"`` for a :class:`BandGap`,
    with :data:`KIND_TOLERANCE_EV` for near-degenerate band edges."""
    if gap.is_metal:
        return "metal"
    if gap.is_direct:
        return "direct"
    if (
        gap.direct_gap_ev is not None
        and gap.direct_gap_ev - gap.gap_ev <= KIND_TOLERANCE_EV
    ):
        return "direct"
    return "indirect"


# ── Running ──────────────────────────────────────────────────────────────


def _volume(crystal: Any) -> float:
    return float(crystal.volume)


def run_crystal(
    key: str,
    *,
    kpoints: str = "Standard",
    workdir: Optional[Path] = None,
    mpi_procs: Optional[int] = None,
    strains: Sequence[float] = EOS_STRAINS,
    log: Any = None,
) -> Tuple[CrystalBenchmark, str]:
    """Run one crystal's equation of state and band structure; check it."""
    from quantui.config import PERIODIC_KPOINT_PRESETS
    from quantui.periodic import build_crystal, run_qe
    from quantui.periodic.library import CRYSTAL_LIBRARY
    from quantui.periodic.qe_xml import HARTREE_TO_EV

    entry = CRYSTAL_LIBRARY[key]
    scf_sp, _dos_sp = PERIODIC_KPOINT_PRESETS[kpoints]
    base = Path(workdir) if workdir else Path(tempfile.mkdtemp(prefix="qe-bench-"))
    row = CrystalBenchmark(
        key=key,
        a_exp_library=entry.a,
        a_ref=LATTICE_REFERENCE.get(key, (None, None))[0],
        gap_baseline_ev=GAP_BASELINE_EV.get(key),
        gap_literature_ev=GAP_LITERATURE_EV.get(key),
        gap_experiment_ev=GAP_EXPERIMENT_EV.get(key),
    )
    t0 = time.monotonic()
    pw_version = ""
    # The k-grid is fixed at the library geometry's so every strained cell
    # uses the same sampling (a grid that jumps between points kinks E(V)).
    from quantui.periodic import kgrid_from_spacing

    grid = kgrid_from_spacing(build_crystal(key), scf_sp)
    vols, energies = [], []
    for s in strains:
        a = entry.a * (1.0 + s)
        crystal = build_crystal(key, a=a)
        res = run_qe(
            crystal,
            "single_point",
            kgrid=grid,
            workdir=str(base / f"{key}_eos_{a:.4f}"),
            mpi_procs=mpi_procs,
            keep_scratch=False,
            stream=log,
        )
        pw_version = res.pw_version
        if not res.converged:
            row.notes.append(f"SCF not converged at a = {a:.4f} Å")
        e_ev = res.energy_hartree * HARTREE_TO_EV
        row.eos.append((a, e_ev))
        vols.append(_volume(crystal))
        energies.append(e_ev)
    try:
        v0, _e0, b0, _bp = birch_murnaghan_fit(vols, energies)
        # Volume per cell scales as a³ for these cubic cells.
        v_lib = _volume(build_crystal(key))
        row.a0 = entry.a * (v0 / v_lib) ** (1.0 / 3.0)
        row.b0_gpa = b0 * _EV_A3_TO_GPA
    except ValueError as exc:
        row.failures.append(f"equation of state: {exc}")
    bands = run_qe(
        build_crystal(key),
        "band_structure",
        kspacing=scf_sp,
        workdir=str(base / f"{key}_bands"),
        mpi_procs=mpi_procs,
        keep_scratch=False,
        stream=log,
    )
    gap = bands.band_gap
    if gap is not None:
        row.gap_kind = gap_kind(gap)
        row.gap_ev = 0.0 if gap.is_metal else round(gap.gap_ev, 4)
        if (
            not gap.is_metal
            and row.gap_kind == "direct"
            and gap.direct_gap_ev is not None
            and gap.direct_gap_ev - gap.gap_ev > 1e-3
        ):
            row.notes.append(
                f"counted as direct: the direct gap ({gap.direct_gap_ev:.4f} eV) is "
                f"within {KIND_TOLERANCE_EV:g} eV of the gap ({gap.gap_ev:.4f} eV)"
            )
    row.wall_time_s = round(time.monotonic() - t0, 1)
    check_crystal(row)
    return row, pw_version


def run_benchmark(
    keys: Sequence[str] = BENCHMARK_CRYSTALS,
    *,
    kpoints: str = "Standard",
    workdir: Optional[Path] = None,
    mpi_procs: Optional[int] = None,
    log: Any = None,
) -> BenchmarkReport:
    """Run every crystal in *keys*; never raises for one crystal's failure."""
    import datetime as _dt

    report = BenchmarkReport(
        crystals=[],
        kpoints=kpoints,
        started=_dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
    )
    t0 = time.monotonic()
    for key in keys:
        if log is not None:
            log.write(f"\n=== {key} ===\n")
        try:
            row, version = run_crystal(
                key, kpoints=kpoints, workdir=workdir, mpi_procs=mpi_procs
            )
            report.pw_version = report.pw_version or version
        except Exception as exc:  # noqa: BLE001 — one crystal must not stop the rest
            from quantui.periodic.library import CRYSTAL_LIBRARY

            row = CrystalBenchmark(key=key, a_exp_library=CRYSTAL_LIBRARY[key].a)
            row.failures.append(f"run failed: {type(exc).__name__}: {exc}")
        report.crystals.append(row)
        if log is not None:
            log.write(
                f"{key}: a0={row.a0} gap={row.gap_ev} ({row.gap_kind}) "
                f"{'ok' if row.passed else 'FAIL: ' + '; '.join(row.failures)}\n"
            )
            log.flush()
    report.wall_time_s = round(time.monotonic() - t0, 1)
    return report


def _f(value: Optional[float], spec: str) -> str:
    return (
        "—"
        if value is None or (isinstance(value, float) and math.isnan(value))
        else format(value, spec)
    )


def report_markdown(report: BenchmarkReport) -> str:
    """The report as a Markdown table (the workflow's run summary)."""
    status = "**All checks passed.**" if report.passed else "**Some checks failed.**"
    lines = [
        "# Quantum ESPRESSO PBE benchmark (QuantUI)",
        "",
        f"{status} · pw.x {report.pw_version or '?'} · k-points {report.kpoints} · "
        f"{report.wall_time_s:.0f} s",
        "",
        "| Crystal | a₀ PBE (Å) | a₀ all-electron (Å) | Δa | B₀ (GPa) | "
        "Gap (eV) | Kind | Baseline (eV) | Lit. PBE (eV) | Expt. (eV) | Check |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for c in report.crystals:
        lines.append(
            f"| {c.key} | {_f(c.a0, '.3f')} | {_f(c.a_ref, '.3f')} | "
            f"{_f(c.a_error_pct, '+.2f')} % | {_f(c.b0_gpa, '.0f')} | "
            f"{_f(c.gap_ev, '.3f')} | {c.gap_kind or '—'} | "
            f"{_f(c.gap_baseline_ev, '.3f')} | {_f(c.gap_literature_ev, '.2f')} | "
            f"{_f(c.gap_experiment_ev, '.2f')} | "
            f"{'ok' if c.passed else '**FAIL**'} |"
        )
    failures = [(c.key, f) for c in report.crystals for f in c.failures]
    if failures:
        lines += ["", "## Failures", ""]
        lines += [f"- **{k}**: {f}" for k, f in failures]
    lines += [
        "",
        f"Lattice constants: equation of state (7 points, ±3 %, Birch–Murnaghan) "
        f"vs {LATTICE_SOURCE}; tolerance ±{LATTICE_TOLERANCE_PCT:g} %. Gaps: band "
        "path at the library's experimental lattice constant, checked against "
        f"QuantUI's baseline (±{GAP_TOLERANCE_EV:g} eV); literature PBE gaps "
        f"({GAP_LITERATURE_SOURCE}) are context only, computed at other lattice "
        "constants.",
    ]
    return "\n".join(lines) + "\n"


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m quantui.periodic.benchmark",
        description="PBE lattice constants and band gaps of QuantUI's crystal "
        "library vs all-electron references (needs pw.x and SSSP).",
    )
    parser.add_argument("--crystals", nargs="*", default=list(BENCHMARK_CRYSTALS))
    parser.add_argument("--kpoints", default="Standard")
    parser.add_argument("--mpi-procs", type=int, default=None)
    parser.add_argument("--workdir", default=None)
    parser.add_argument("--json", dest="json_path", default=None)
    parser.add_argument("--markdown", dest="md_path", default=None)
    args = parser.parse_args(argv)
    report = run_benchmark(
        args.crystals,
        kpoints=args.kpoints,
        workdir=Path(args.workdir) if args.workdir else None,
        mpi_procs=args.mpi_procs,
        log=sys.stdout,
    )
    md = report_markdown(report)
    if args.json_path:
        Path(args.json_path).write_text(json.dumps(report.to_dict(), indent=1))
    if args.md_path:
        Path(args.md_path).write_text(md, encoding="utf-8")
    print(md)
    return 0 if report.passed else 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
