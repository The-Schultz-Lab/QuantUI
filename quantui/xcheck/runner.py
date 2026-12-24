"""Run QuantUI's own entry points and compare with the backend references.

Two QuantUI paths are audited, both read back from the ``result.json`` they
write (what History, Analysis and the batch ingest show):

* ``worker`` — the batch worker (``quantui.backends.worker``), used by
  ``quantui submit``, ``quantui-batch`` and the app's SLURM mode. Covers every
  calc type in the case table.
* ``session`` — the app's in-process path for a single point: the engine
  layer (``quantui.engines.run_calc``) followed by ``save_result``.

Everything runs inside a throw-away QuantUI home (settings, results, jobs and
staging directories), so a user's settings never change what is audited and
nothing is left behind.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import platform
import tempfile
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

from .cases import TOLERANCES, XCase, cases_for

STATUSES = ("fail", "error", "missing", "allowance", "pass", "note", "skip")
# A quantity QuantUI must report for its calc type; absent = fail, not missing.
_CORE = {
    "energy_hartree",
    "frequencies_cm1",
    "excitation_energies_ev",
    "shielding_iso_ppm",
    "scf_variant",
    "point_group",
}
_ENV_KEYS = (
    "QUANTUI_SETTINGS_PATH",
    "QUANTUI_RESULTS_DIR",
    "QUANTUI_JOBS_DIR",
    "QUANTUI_STAGING_DIR",
    "QUANTUI_HOME",
)


@dataclass
class CheckRow:
    """One compared quantity."""

    case_id: str
    path: str
    quantity: str
    status: str
    quantui: Any = None
    reference: Any = None
    max_abs_diff: Optional[float] = None
    tolerance: Optional[str] = None
    note: str = ""


@dataclass
class XcheckReport:
    """All rows of one run, plus where and on what it ran."""

    tier: str
    engine: str
    rows: List[CheckRow] = field(default_factory=list)
    environment: Dict[str, Any] = field(default_factory=dict)
    started_at: str = ""
    elapsed_s: float = 0.0

    @property
    def counts(self) -> Dict[str, int]:
        out = {s: 0 for s in STATUSES}
        for r in self.rows:
            out[r.status] = out.get(r.status, 0) + 1
        return out

    @property
    def ok(self) -> bool:
        """True when nothing failed or errored."""
        c = self.counts
        return c["fail"] == 0 and c["error"] == 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "tier": self.tier,
            "engine": self.engine,
            "ok": self.ok,
            "counts": self.counts,
            "started_at": self.started_at,
            "elapsed_s": round(self.elapsed_s, 1),
            "environment": self.environment,
            "rows": [asdict(r) for r in self.rows],
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, default=_json_default)

    def to_markdown(self) -> str:
        c = self.counts
        verdict = "PASS" if self.ok else "FAIL"
        lines = [
            f"# QuantUI backend cross-check ({self.tier} tier, {self.engine})",
            "",
            f"**Status:** {verdict}  ",
            "**Rows:** " + ", ".join(f"{k} {v}" for k, v in c.items() if v) + "  ",
            f"**Started:** {self.started_at} ({self.elapsed_s:.0f} s)",
            "",
            "| Environment | |",
            "|---|---|",
        ]
        lines += [f"| {k} | {v} |" for k, v in self.environment.items()]
        lines += [
            "",
            "| Status | Case | Path | Quantity | QuantUI | Backend | Max diff | Tolerance | Note |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        order = {s: i for i, s in enumerate(STATUSES)}
        for r in sorted(self.rows, key=lambda r: (order.get(r.status, 99), r.case_id)):
            diff = "" if r.max_abs_diff is None else f"{r.max_abs_diff:.3g}"
            lines.append(
                f"| {r.status} | {r.case_id} | {r.path} | {r.quantity} | "
                f"{_short(r.quantui)} | {_short(r.reference)} | {diff} | "
                f"{r.tolerance or ''} | {_md(r.note)} |"
            )
        return "\n".join(lines) + "\n"


def _json_default(obj: Any) -> Any:
    try:
        import numpy as np

        if isinstance(obj, np.generic):
            return obj.item()
        if isinstance(obj, np.ndarray):
            return obj.tolist()
    except ImportError:  # pragma: no cover
        pass
    return str(obj)


def _md(text: str) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def _short(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.8g}"
    if isinstance(value, (list, tuple)):
        if len(value) > 4:
            head = ", ".join(_short(v) for v in value[:3])
            return f"[{head}, … ({len(value)})]"
        return "[" + ", ".join(_short(v) for v in value) + "]"
    return _md(str(value))


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------


def _tol_text(quantity: str) -> str:
    a, r, unit = TOLERANCES.get(quantity, (0.0, 0.0, ""))
    parts = []
    if a:
        parts.append(f"{a:g} {unit}".strip())
    if r:
        parts.append(f"{r:.0%}")
    return " or ".join(parts) if parts else "exact"


def compare(
    case_id: str,
    path: str,
    quantity: str,
    quantui: Any,
    reference: Any,
    *,
    allowance: Optional[str] = None,
    note: str = "",
) -> CheckRow:
    """Compare one quantity (scalar, list or string) within its tolerance."""
    row = CheckRow(case_id, path, quantity, "pass", quantui, reference)
    row.tolerance = _tol_text(quantity)
    row.note = note
    if reference is None:
        row.status = "skip"
        row.note = note or "no backend reference for this quantity"
        return row
    if quantui is None:
        row.status = "fail" if quantity in _CORE else "missing"
        row.note = note or "QuantUI did not report this quantity"
        return row
    if isinstance(reference, str) or isinstance(quantui, str):
        if str(quantui) != str(reference):
            row.status = "fail"
        if allowance:
            row.status, row.note = "allowance", allowance
        return row
    a_tol, r_tol, _ = TOLERANCES.get(quantity, (0.0, 0.0, ""))
    q = _as_list(quantui)
    r = _as_list(reference)
    if len(q) != len(r):
        row.status = "fail"
        row.note = (note + " " if note else "") + (
            f"length differs: QuantUI {len(q)}, backend {len(r)}"
        )
        return row
    worst = 0.0
    bad = False
    for qv, rv in zip(q, r):
        d = abs(float(qv) - float(rv))
        worst = max(worst, d)
        if d > max(a_tol, r_tol * abs(float(rv))):
            bad = True
    row.max_abs_diff = worst
    if bad:
        row.status = "fail"
    if allowance:
        row.status, row.note = "allowance", allowance
    return row


def _as_list(value: Any) -> List[float]:
    if isinstance(value, (list, tuple)):
        return [float(v) for v in value]
    try:
        import numpy as np

        if isinstance(value, np.ndarray):
            return [float(v) for v in value.ravel()]
    except ImportError:  # pragma: no cover
        pass
    return [float(value)]


# ---------------------------------------------------------------------------
# Isolation and QuantUI-side runs
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def isolated_quantui_home(root: Path) -> Iterator[Path]:
    """Point every QuantUI state location at *root* for the duration."""
    saved = {k: os.environ.get(k) for k in _ENV_KEYS}
    root.mkdir(parents=True, exist_ok=True)
    os.environ["QUANTUI_SETTINGS_PATH"] = str(root / "settings.json")
    os.environ["QUANTUI_RESULTS_DIR"] = str(root / "results")
    os.environ["QUANTUI_JOBS_DIR"] = str(root / "jobs")
    os.environ["QUANTUI_STAGING_DIR"] = str(root / "staging")
    os.environ["QUANTUI_HOME"] = str(root)
    try:
        yield root
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def run_worker_case(case: XCase, workdir: Path) -> Dict[str, Any]:
    """Run *case* through the batch worker; return its ``result.json``."""
    from quantui.backends.worker import run_worker_request

    request_id = f"xcheck-{case.case_id}-{uuid.uuid4().hex[:8]}"
    job_dir = workdir / request_id
    job_dir.mkdir(parents=True)
    request = {
        "request_id": request_id,
        "calc_type": case.calc_type,
        "method": case.method,
        "basis": case.basis,
        "charge": case.charge,
        "multiplicity": case.multiplicity,
        "molecule": {
            "atoms": list(case.atoms),
            "coords": [list(c) for c in case.coords],
            "charge": case.charge,
            "multiplicity": case.multiplicity,
        },
        "options": {**dict(case.options), "preopt_before_run": False},
        "solvent": case.solvent,
    }
    req_path = job_dir / "request.json"
    req_path.write_text(json.dumps(request), encoding="utf-8")
    result = run_worker_request(req_path)
    if result.status != "success":
        msg = (result.error or {}).get("message", "worker failed")
        raise RuntimeError(f"batch worker: {msg}")
    data: Dict[str, Any] = json.loads(
        (job_dir / "result.json").read_text(encoding="utf-8")
    )
    # Where result.json's sidecars (e.g. its ``trajectory_file``) live.
    data["_xcheck_result_dir"] = str(job_dir)
    return data


def run_session_case(case: XCase, workdir: Path, engine: str) -> Dict[str, Any]:
    """Run *case* the way the app does: engine layer + ``save_result``.

    Single points and geometry optimizations (the calc types the engine layer
    owns, and the only ones PyFock supports).
    """
    from quantui.engines import EngineRequest, run_calc
    from quantui.molecule import Molecule
    from quantui.results_storage import load_result, save_result

    if case.calc_type not in ("single_point", "geometry_opt"):
        raise ValueError("the session path covers single points and optimizations")
    req = EngineRequest(
        request_id=f"xcheck-{case.case_id}",
        calc_type=case.calc_type,
        method=case.method,
        basis=case.basis,
        charge=case.charge,
        multiplicity=case.multiplicity,
        molecule={
            "atoms": list(case.atoms),
            "coordinates": [list(c) for c in case.coords],
            "charge": case.charge,
            "multiplicity": case.multiplicity,
        },
        solvent=case.solvent,
        options=dict(case.options),
        # PySCF's log goes to a buffer, as the app sends it to its log panel.
        progress_stream=io.StringIO(),
        warm_start=False,
    )
    # The engine by name (the parity suite also runs xTB through here).
    pref: Any = engine
    result = run_calc(req, pref).to_session_result()
    if case.calc_type == "geometry_opt":
        # The app runs a required single point at the optimized geometry and
        # reports its energy as the last step's (app.py _run_calc_geometry_opt).
        sp = run_calc(
            EngineRequest(
                request_id=f"xcheck-{case.case_id}-sp",
                calc_type="single_point",
                method=case.method,
                basis=case.basis,
                charge=case.charge,
                multiplicity=case.multiplicity,
                molecule={
                    "atoms": list(result.molecule.atoms),
                    "coordinates": [list(c) for c in result.molecule.coordinates],
                },
                solvent=case.solvent,
                progress_stream=io.StringIO(),
                warm_start=False,
            ),
            pref,
        ).to_session_result()
        first_step = (
            float(result.energies_hartree[0])
            if len(result.energies_hartree) > 1
            else None
        )
        if result.energies_hartree:
            result.energies_hartree[-1] = float(sp.energy_hartree)
    if case.calc_type == "geometry_opt":
        # As the app saves it: the geometry block is the final structure.
        saved = save_result(
            result, calc_type="geometry_opt", results_dir=workdir / "results"
        )
    else:
        mol = Molecule(
            list(case.atoms),
            [list(c) for c in case.coords],
            case.charge,
            case.multiplicity,
        )
        saved = save_result(
            result,
            calc_type="single_point",
            results_dir=workdir / "results",
            molecule=mol,
        )
    data: Dict[str, Any] = load_result(saved)
    if case.calc_type == "geometry_opt" and first_step is not None:
        # Step energies are what the optimization plot shows; the saved
        # result keeps only the final (single-point) energy.
        data["_first_step_energy_hartree"] = first_step
    return data


# ---------------------------------------------------------------------------
# Per-calc-type checks
# ---------------------------------------------------------------------------


def _ir(data: Dict[str, Any]) -> Dict[str, Any]:
    ir: Dict[str, Any] = ((data.get("spectra") or {}).get("ir")) or {}
    return ir


def _check_single_point(case: XCase, path: str, data: Dict[str, Any]) -> List[CheckRow]:
    from . import reference as ref

    rows: List[CheckRow] = []
    declared_solvent = data.get("solvent")
    if case.solvent and not declared_solvent:
        rows.append(
            CheckRow(
                case.case_id,
                path,
                "solvent",
                "fail",
                declared_solvent,
                case.solvent,
                note="a solvent was requested but the result is gas phase",
            )
        )
    r = ref.single_point(
        case.atoms,
        case.coords,
        case.method,
        case.basis,
        case.charge,
        case.multiplicity,
        solvent_eps=case.solvent_eps if declared_solvent else None,
        density_fit=bool(data.get("density_fit")),
    )
    expected = ref.expected_variant(case.method, case.multiplicity)
    rows.append(
        compare(
            case.case_id,
            path,
            "scf_variant",
            data.get("scf_variant"),
            r["scf_variant"],
            note=f"expected for {case.method}, multiplicity {case.multiplicity}: {expected}",
        )
    )
    for q in (
        "energy_hartree",
        "homo_lumo_gap_ev",
        "dipole_moment_debye",
        "dipole_vector_debye",
        "mulliken_charges",
        "npa_charges",
    ):
        note = ""
        if q.startswith("dipole") or q.endswith("charges"):
            if case.method.upper() in ("MP2", "CCSD", "CCSD(T)"):
                note = "post-HF: compared with the HF reference's value"
        if q == "npa_charges" and r.get("_npa_error"):
            note = f"backend NAO failed: {r['_npa_error']}"
        if q == "npa_charges" and ("pyfock" in case.engines or "psi4" in case.engines):
            name = "PyFock" if "pyfock" in case.engines else "Psi4"
            rows.append(
                CheckRow(
                    case.case_id,
                    path,
                    q,
                    "skip",
                    note=f"natural charges are not computed on the {name} path",
                )
            )
            continue
        rows.append(
            compare(
                case.case_id,
                path,
                q,
                data.get(q),
                r.get(q),
                allowance=case.allowances.get(q),
                note=note,
            )
        )
    if "spin_square" in r:
        rows.append(
            compare(
                case.case_id,
                path,
                "spin_square",
                data.get("spin_square"),
                r["spin_square"],
            )
        )
    if case.options.get("stability_check"):
        rows += _stability_rows(case, path, data)
    return rows


def _stability_rows(case: XCase, path: str, data: Dict[str, Any]) -> List[CheckRow]:
    """RHF->UHF external instability: QuantUI's reported unrestricted energy."""
    from . import reference as ref

    st = data.get("scf_stability") or {}
    r = ref.spin_polarized_energy(case.atoms, case.coords, case.method, case.basis)
    lower = r["unrestricted_energy_hartree"] < r["restricted_energy_hartree"] - 1e-6
    rows = [
        CheckRow(
            case.case_id,
            path,
            "scf_stability.external_stable",
            "pass" if st.get("external_stable") is (not lower) else "fail",
            st.get("external_stable"),
            not lower,
            note="backend: UHF/UKS from a HOMO/LUMO-mixed guess",
        )
    ]
    if lower:
        rows.append(
            compare(
                case.case_id,
                path,
                "energy_hartree",
                st.get("unrestricted_energy_hartree"),
                r["unrestricted_energy_hartree"],
                note="scf_stability.unrestricted_energy_hartree",
            )
        )
        rows.append(
            compare(
                case.case_id,
                path,
                "spin_square",
                st.get("unrestricted_spin_square"),
                r["unrestricted_spin_square"],
                note="scf_stability.unrestricted_spin_square",
            )
        )
    return rows


def _check_frequency(case: XCase, path: str, data: Dict[str, Any]) -> List[CheckRow]:
    from . import reference as ref

    ir = _ir(data)
    thermo = ir.get("thermo") or {}
    t_k = float(thermo.get("temperature_k") or 298.15)
    p_atm = float(thermo.get("pressure_atm") or 1.0)
    r = ref.frequency(
        case.atoms,
        case.coords,
        case.method,
        case.basis,
        case.charge,
        case.multiplicity,
        temperature_k=t_k,
        pressure_atm=p_atm,
    )
    rows = [
        compare(
            case.case_id,
            path,
            "energy_hartree",
            data.get("energy_hartree"),
            r["energy_hartree"],
        )
    ]
    q_freq = ir.get("frequencies_cm1")
    q_int = ir.get("ir_intensities")
    if q_freq is not None and q_int is not None and len(q_int) == len(q_freq):
        pairs = sorted(zip(q_freq, q_int))
        q_freq = [p[0] for p in pairs]
        q_int = [p[1] for p in pairs]
    r_pairs = sorted(zip(r["frequencies_cm1"], r["ir_intensities"]))
    rows.append(
        compare(case.case_id, path, "frequencies_cm1", q_freq, [p[0] for p in r_pairs])
    )
    rows.append(
        compare(
            case.case_id,
            path,
            "ir_intensities",
            q_int,
            [p[1] for p in r_pairs],
            note="backend: central-difference dipole derivatives",
        )
    )
    rows.append(
        compare(
            case.case_id,
            path,
            "zpve_hartree",
            thermo.get("zpve_hartree"),
            r["zpve_hartree"],
        )
    )
    rows.append(
        compare(
            case.case_id, path, "H_hartree", thermo.get("H_hartree"), r["H_hartree"]
        )
    )
    s_ref, g_ref = r["S_jmol"], r["G_hartree"]
    sigma_q = thermo.get("symmetry_number")
    sigma_r = r["symmetry_number"]
    note = f"T = {t_k} K, P = {p_atm} atm"
    if sigma_q and int(sigma_q) != sigma_r:
        from pyscf.data import nist

        ds = ref.entropy_sigma_shift_jmol(sigma_r, int(sigma_q))
        s_ref += ds
        g_ref -= t_k * ds / (nist.HARTREE2J * nist.AVOGADRO)
        note += (
            f"; backend S, G re-based from PySCF's sigma = {sigma_r} to QuantUI's "
            f"sigma = {sigma_q} ({thermo.get('symmetry_group') or 'point group'})"
        )
        rows.append(
            CheckRow(
                case.case_id,
                path,
                "symmetry_number",
                "note",
                sigma_q,
                sigma_r,
                note="QuantUI takes sigma from its own point group (audit SCF-4); "
                "PySCF's strict detection differs",
            )
        )
    rows.append(
        compare(case.case_id, path, "S_jmol", thermo.get("S_jmol"), s_ref, note=note)
    )
    rows.append(
        compare(
            case.case_id, path, "G_hartree", thermo.get("G_hartree"), g_ref, note=note
        )
    )
    return rows


def _group_sums(
    values: Sequence[float], energies: Sequence[float], tol_ev: float = 1e-3
) -> List[float]:
    sums: List[float] = []
    last = None
    for v, e in zip(values, energies):
        if last is not None and abs(e - last) <= tol_ev:
            sums[-1] += float(v)
        else:
            sums.append(float(v))
        last = e
    return sums


def _check_tddft(case: XCase, path: str, data: Dict[str, Any]) -> List[CheckRow]:
    from . import reference as ref

    uv = (data.get("spectra") or {}).get("uv_vis") or {}
    nstates = int(case.options.get("nstates", 10))
    r = ref.tddft(
        case.atoms,
        case.coords,
        case.method,
        case.basis,
        nstates,
        case.charge,
        case.multiplicity,
    )
    rows = [
        compare(
            case.case_id,
            path,
            "energy_hartree",
            data.get("energy_hartree"),
            r["energy_hartree"],
        ),
        compare(
            case.case_id,
            path,
            "excitation_energies_ev",
            uv.get("excitation_energies_ev"),
            r["excitation_energies_ev"],
        ),
    ]
    e_ref = r["excitation_energies_ev"]
    # Degenerate states may come back in either order: compare per
    # degenerate group (sums), which is what a spectrum shows anyway.
    for q in ("oscillator_strengths", "rotatory_strengths_velocity"):
        if q not in r:
            continue  # open shell: no closed-shell rotatory-strength reference
        qv = uv.get(q)
        rv = r[q]
        if qv is not None and len(qv) == len(rv):
            qv = _group_sums(qv, e_ref)
            rv = _group_sums(rv, e_ref)
        note = "summed over degenerate states (1 meV)"
        if q == "rotatory_strengths_velocity":
            note += "; backend R built from X-Y amplitudes and AO integrals"
            if not qv and not any(abs(x) > 1e-6 for x in rv):
                continue  # achiral: both empty/zero, nothing to compare
        rows.append(compare(case.case_id, path, q, qv, rv, note=note))
    if "_oscillator_strengths_own" not in r:
        return rows
    own = r["_oscillator_strengths_own"]
    worst = max(
        (abs(a - b) for a, b in zip(own, r["oscillator_strengths"])), default=0.0
    )
    rows.append(
        CheckRow(
            case.case_id,
            "reference",
            "oscillator_strengths (self-check)",
            "pass" if worst < 1e-6 else "error",
            own,
            r["oscillator_strengths"],
            worst,
            "1e-06",
            "reference transition moments vs PySCF's oscillator_strength",
        )
    )
    return rows


def _check_nmr(case: XCase, path: str, data: Dict[str, Any]) -> List[CheckRow]:
    from . import reference as ref

    nmr = (data.get("spectra") or {}).get("nmr") or {}
    r = ref.nmr(
        case.atoms, case.coords, case.method, case.basis, case.charge, case.multiplicity
    )
    sig_q = nmr.get("shielding_iso_ppm")
    rows = [
        compare(case.case_id, path, "shielding_iso_ppm", sig_q, r["shielding_iso_ppm"])
    ]
    shifts = nmr.get("chemical_shifts_ppm") or {}
    symbols = nmr.get("atom_symbols") or list(case.atoms)
    if sig_q and shifts:
        implied: Dict[str, List[float]] = {}
        for k, delta in shifts.items():
            i = int(k)
            implied.setdefault(symbols[i], []).append(float(delta) + float(sig_q[i]))
        spread = max((max(v) - min(v) for v in implied.values()), default=0.0)
        refs = {el: round(v[0], 3) for el, v in implied.items()}
        rows.append(
            CheckRow(
                case.case_id,
                path,
                "chemical_shifts_ppm",
                "pass" if spread <= TOLERANCES["chemical_shifts_ppm"][0] else "fail",
                {k: shifts[k] for k in sorted(shifts, key=int)},
                None,
                spread,
                _tol_text("chemical_shifts_ppm"),
                "shift + sigma is the same reference sigma for every atom of an "
                f"element: implied reference {refs} ({nmr.get('reference_key') or 'reference'})",
            )
        )
    if case.options.get("j_couplings"):
        rows.append(_check_j_couplings(case, path, nmr))
    return rows


def _check_j_couplings(case: XCase, path: str, nmr: Dict[str, Any]) -> CheckRow:
    """J (Hz) per pair, matched by atom indices."""
    from . import reference as ref

    r = ref.spin_spin_couplings(
        case.atoms, case.coords, case.method, case.basis, case.charge, case.multiplicity
    )
    block = nmr.get("j_couplings") or {}
    q_by_pair = {
        "-".join(str(a) for a in sorted(p["atoms"])): p["j_hz"]
        for p in block.get("pairs") or []
    }
    q = [q_by_pair.get(k) for k in r["pairs"]] if q_by_pair else None
    if q is not None and any(v is None for v in q):
        return CheckRow(
            case.case_id,
            path,
            "j_coupling_hz",
            "fail",
            sorted(q_by_pair),
            r["pairs"],
            note="QuantUI's pairs differ from the H-H/C-H/C-C pairs expected",
        )
    return compare(
        case.case_id,
        path,
        "j_coupling_hz",
        q,
        r["j_hz"],
        note=f"{len(r['pairs'])} pairs ({', '.join(r['pairs'])}, 0-based); backend: "
        "pyscf.prop.ssc kernel, FC + SD + PSO + DSO",
    )


def _check_geometry_opt(case: XCase, path: str, data: Dict[str, Any]) -> List[CheckRow]:
    from . import reference as ref

    final = data.get("final_molecule") or {}
    coords = final.get("coords") or (data.get("geometry") or {}).get("coordinates")
    if not coords:
        return [
            CheckRow(
                case.case_id,
                path,
                "final_molecule",
                "fail",
                None,
                None,
                note="no final geometry saved",
            )
        ]
    r = ref.stationary_point(
        case.atoms,
        coords,
        case.method,
        case.basis,
        case.charge,
        case.multiplicity,
        # PyFock always fits the density; compare with PySCF doing the same.
        density_fit="pyfock" in case.engines,
    )
    first_rows: List[CheckRow] = []
    if data.get("_first_step_energy_hartree") is not None:
        r0 = ref.stationary_point(
            case.atoms,
            case.coords,
            case.method,
            case.basis,
            case.charge,
            case.multiplicity,
            density_fit="pyfock" in case.engines,
        )
        first_rows.append(
            compare(
                case.case_id,
                path,
                "energy_hartree",
                data["_first_step_energy_hartree"],
                r0["energy_hartree"],
                note="first optimization step (starting geometry)",
            )
        )
    fmax = float(case.options.get("fmax", 0.05))
    limit = ref.fmax_ev_ang_to_hartree_bohr(fmax)
    g = r["max_gradient_hartree_bohr"]
    rows = [
        compare(
            case.case_id,
            path,
            "energy_hartree",
            data.get("energy_hartree"),
            r["energy_hartree"],
            note="backend energy at QuantUI's final geometry",
        ),
        CheckRow(
            case.case_id,
            path,
            "max_gradient_hartree_bohr",
            "pass" if g <= limit * 1.01 + 1e-6 else "fail",
            limit,
            g,
            None,
            f"≤ fmax {fmax} eV/Å",
            "largest per-atom backend gradient at QuantUI's final geometry "
            "(QuantUI column: the convergence limit)",
        ),
    ]
    if case.options.get("keep_symmetry"):
        kept = data.get("symmetry_constraint") or {}
        rows.append(
            compare(
                case.case_id,
                path,
                "point_group",
                kept.get("final_point_group"),
                ref.point_group_numpy(final.get("atoms") or case.atoms, coords),
                note=(
                    f"Keep symmetry (kept {kept.get('point_group') or '?'}): "
                    "reference = NumPy symmetry-element search on QuantUI's "
                    "final coordinates (1e-3 Å)"
                ),
            )
        )
    return first_rows + rows


def _check_pes_scan(case: XCase, path: str, data: Dict[str, Any]) -> List[CheckRow]:
    """Relaxed scan: at every grid point, the backend energy at QuantUI's saved
    constrained geometry, and the constrained coordinates measured on it."""
    from . import reference as ref

    pes = (data.get("spectra") or {}).get("pes_scan") or {}
    traj_name = data.get("trajectory_file")
    result_dir = data.get("_xcheck_result_dir")
    if not traj_name or not result_dir:
        return [
            CheckRow(
                case.case_id,
                path,
                "trajectory_file",
                "fail",
                note="result.json names no trajectory file with the scan geometries",
            )
        ]
    traj = json.loads((Path(result_dir) / traj_name).read_text(encoding="utf-8"))
    frames = [step["coords"] for step in traj["steps"]]
    q_energies = list(pes.get("energies_hartree") or [])
    if int(pes.get("dimensions") or 1) == 2:
        coord_specs = list(pes.get("coordinates") or [])
        grid_values = [list(pes.get("values1") or []), list(pes.get("values2") or [])]
        n2 = len(grid_values[1])

        def targets(k: int) -> List[float]:
            i, j = divmod(k, n2)
            return [grid_values[0][i], grid_values[1][j]]

    else:
        coord_specs = [
            {"scan_type": pes.get("scan_type"), "atom_indices": pes.get("atom_indices")}
        ]
        x_vals = list(pes.get("scan_parameter_values") or [])

        def targets(k: int) -> List[float]:
            return [x_vals[k]]

    # QuantUI must have scanned the coordinates the case asked for.
    for n, spec in enumerate(coord_specs):
        key = "" if n == 0 else "scan2_"
        want = case.options.get(f"{key}atom_indices")
        if want is not None and list(spec.get("atom_indices") or []) != list(want):
            return [
                CheckRow(
                    case.case_id,
                    path,
                    "scan_coordinates",
                    "fail",
                    spec.get("atom_indices"),
                    want,
                    note=f"coordinate {n + 1} scanned other atoms than requested",
                )
            ]
    r = ref.scan_points(
        case.atoms, frames, case.method, case.basis, case.charge, case.multiplicity
    )
    rows = [
        compare(
            case.case_id,
            path,
            "scan_energies_hartree",
            q_energies,
            r["scan_energies_hartree"],
            note=f"backend energy at each of QuantUI's {len(frames)} saved "
            "constrained geometries vs QuantUI's energy for that point",
        )
    ]
    for n, spec in enumerate(coord_specs):
        idx = [int(i) for i in spec.get("atom_indices") or []]
        bond = spec.get("scan_type") == "bond"
        measured, wanted = [], []
        for k, coords in enumerate(frames):
            m = ref.internal_coordinate(coords, idx)
            t = float(targets(k)[n])
            if not bond:
                # Put the measured angle on the same 360-degree branch as t.
                m = t + ((m - t + 180.0) % 360.0 - 180.0)
            measured.append(m)
            wanted.append(t)
        atoms_txt = "-".join(str(i + 1) for i in idx)
        rows.append(
            compare(
                case.case_id,
                path,
                "scan_bond_angstrom" if bond else "scan_angle_degree",
                measured,
                wanted,
                note=f"coordinate {n + 1} ({spec.get('scan_type')} {atoms_txt}) "
                "measured on each saved geometry (QuantUI column) vs the "
                "requested grid value",
            )
        )
    return rows


_CHECKS: Dict[str, Callable[[XCase, str, Dict[str, Any]], List[CheckRow]]] = {
    "pes_scan": _check_pes_scan,
    "single_point": _check_single_point,
    "frequency": _check_frequency,
    "tddft": _check_tddft,
    "nmr": _check_nmr,
    "geometry_opt": _check_geometry_opt,
}


def _environment(engine: str) -> Dict[str, Any]:
    env: Dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(terse=True),
    }
    try:
        import quantui

        env["quantui"] = getattr(quantui, "__version__", "?")
    except Exception:  # noqa: BLE001 — informational only
        env["quantui"] = "?"
    for name in ("pyscf", "numpy", "pyfock", "psi4"):
        try:
            mod = __import__(name)
            env[name] = getattr(mod, "__version__", "installed")
        except Exception:  # noqa: BLE001 — absent is fine
            env[name] = "not installed"
    env["engine"] = engine
    env["omp_num_threads"] = os.environ.get("OMP_NUM_THREADS", "")
    return env


def run_xcheck(
    tier: str = "quick",
    *,
    ids: Optional[Sequence[str]] = None,
    engine: str = "pyscf",
    paths: Optional[Sequence[str]] = None,
    workdir: Optional[Path] = None,
    progress: Optional[Callable[[str], None]] = None,
) -> XcheckReport:
    """Run the cross-check and return the report (never raises for a case).

    *engine* ``pyscf`` audits every path; ``pyfock`` and ``psi4`` run the
    session path with that engine against the PySCF reference (skipped with a
    reason when the engine is not installed). *paths* limits the QuantUI paths
    (``worker``, ``session``).
    """
    cases = cases_for(tier, ids, engine)
    report = XcheckReport(tier=tier if not ids else "selected", engine=engine)
    report.started_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    report.environment = _environment(engine)
    t0 = time.perf_counter()
    say = progress or (lambda _msg: None)
    with contextlib.ExitStack() as stack:
        if workdir is None:
            workdir = Path(
                stack.enter_context(
                    tempfile.TemporaryDirectory(prefix="quantui-xcheck-")
                )
            )
        stack.enter_context(isolated_quantui_home(Path(workdir) / "home"))
        for case in cases:
            case_paths = [p for p in case.paths if not paths or p in paths]
            for path in case_paths:
                say(f"{case.case_id} [{path}]")
                report.rows.extend(_run_one(case, path, engine, Path(workdir)))
    report.elapsed_s = time.perf_counter() - t0
    return report


def _run_one(case: XCase, path: str, engine: str, workdir: Path) -> List[CheckRow]:
    if engine in _ALT_ENGINES:
        module, name = _ALT_ENGINES[engine]
        if importlib.util.find_spec(module) is None:
            return [
                CheckRow(
                    case.case_id,
                    path,
                    "*",
                    "skip",
                    note=f"{name} is not installed here",
                )
            ]
    try:
        if path == "worker":
            data = run_worker_case(case, workdir / "worker")
        elif path == "session":
            data = run_session_case(case, workdir / "session", engine)
        else:
            raise ValueError(f"unknown path {path!r}")
    except Exception as exc:  # noqa: BLE001 — one case must not stop the run
        return [
            CheckRow(
                case.case_id, path, "*", "error", note=f"QuantUI run failed: {exc}"
            )
        ]
    try:
        rows = _CHECKS[case.calc_type](case, path, data)
    except Exception as exc:  # noqa: BLE001 — report it, keep going
        return [
            CheckRow(case.case_id, path, "*", "error", note=f"reference failed: {exc}")
        ]
    if engine in _ALT_ENGINES:
        suffix = (
            "PyFock result vs PySCF with density fitting (cross-engine)"
            if engine == "pyfock"
            else "Psi4 result vs PySCF (cross-engine)"
        )
        for row in rows:
            row.note = (row.note + "; " if row.note else "") + suffix
    return rows


# Engines audited on the session path against PySCF: engine -> (module, name).
_ALT_ENGINES: Dict[str, Tuple[str, str]] = {
    "pyfock": ("pyfock", "PyFock"),
    "psi4": ("psi4", "Psi4"),
}
