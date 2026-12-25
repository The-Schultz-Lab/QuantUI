"""Tolerances and the row recorder for the engine-parity suite.

Every parity test runs one calculation twice: through QuantUI (the engine
layer and ``save_result``, as the app does) and through the engine on its own
(its command-line program or Python API, driven by an input written in
``tests/parity/raw/``). Each quantity is compared with
:meth:`ParityCheck.check` and recorded as a row; :meth:`ParityCheck.finish`
fails the test if any row failed, listing every failed row at once.

A value passes when ``|quantui - raw| <= max(abs, rel * |raw|)``. Change a
tolerance only with a reason in the commit message. A known, intended
difference (QuantUI adding something on purpose) is an *allowance* on that
one check, reported as such, never a wider tolerance here.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

#: quantity -> (absolute, relative, unit)
TOLERANCES: Dict[str, Tuple[float, float, str]] = {
    # The same program on the same input: only SCF convergence noise.
    "energy_hartree": (1e-6, 0.0, "Eh"),
    "correlation_hartree": (1e-6, 0.0, "Eh"),
    "homo_lumo_gap_ev": (1e-4, 0.0, "eV"),
    # Two programs implementing one method (tblite vs the xtb program):
    # orbital energies agree to a few 1e-4 eV at the same SCC tolerance.
    "gap_two_programs_ev": (1e-3, 0.0, "eV"),
    "spin_square": (1e-4, 0.0, ""),
    "dipole_moment_debye": (1e-3, 0.0, "D"),
    "dipole_vector_debye": (1e-3, 0.0, "D"),
    "mulliken_charges": (1e-3, 0.0, "e"),
    "bond_orders": (1e-3, 0.0, ""),
    # Same Hessian code (Psi4) or two programs' finite differences (xTB).
    "frequencies_cm1": (0.5, 0.0, "cm⁻¹"),
    "ir_intensities": (0.5, 0.02, "km/mol"),
    # Thermochemistry: QuantUI recomputes it from the frequencies with its own
    # ideal-gas / RRHO code; the engines use their own physical constants.
    "zpve_hartree": (2e-6, 0.0, "Eh"),
    "H_hartree": (5e-6, 0.0, "Eh"),
    "G_hartree": (5e-6, 0.0, "Eh"),
    "S_jmol": (0.05, 0.0, "J/(mol·K)"),
    "symmetry_number": (0.0, 0.0, ""),
    # Optimizations: QuantUI's final geometry must be a stationary point of
    # the raw engine; the two optimizers stop at slightly different points.
    "max_gradient_hartree_bohr": (0.0, 0.0, "Eh/bohr"),
    # QuantUI's default fmax (0.05 eV/Å) stops a little above a tight
    # optimization's energy: ~3e-5 Eh for acetic acid.
    "opt_energy_hartree": (5e-5, 0.0, "Eh"),
    # Periodic (pw.x): same input, same binary.
    "total_energy_hartree": (2e-6, 0.0, "Eh"),
    "fermi_ev": (2e-3, 0.0, "eV"),
    "total_magnetization": (2e-3, 0.0, "μB/cell"),
    "band_energies_ev": (2e-3, 0.0, "eV"),
    "band_gap_ev": (2e-3, 0.0, "eV"),
    "dos_states_per_ev": (2e-3, 0.01, "states/eV"),
    "cutoff_ry": (0.0, 0.0, "Ry"),
    "kgrid": (0.0, 0.0, ""),
}


@dataclass
class Row:
    engine: str
    case: str
    quantity: str
    status: str  # pass | fail | allowance | note | skip
    quantui: Any = None
    raw: Any = None
    max_abs_diff: Optional[float] = None
    tolerance: str = ""
    note: str = ""


def _as_floats(value: Any) -> Optional[List[float]]:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return [float(value)]
    try:
        import numpy as np

        return [float(v) for v in np.asarray(value, dtype=float).ravel()]
    except (TypeError, ValueError):
        return None


def _short(value: Any) -> Any:
    vals = _as_floats(value)
    if vals is None:
        return value
    if len(vals) == 1:
        return vals[0]
    if len(vals) <= 8:
        return vals
    return f"[{len(vals)} values] {vals[:3]} … {vals[-2:]}"


class ParityCheck:
    """Collects the rows of one case; ``finish()`` asserts none failed."""

    def __init__(self, engine: str, case: str) -> None:
        self.engine = engine
        self.case = case
        self.rows: List[Row] = []

    # ------------------------------------------------------------------
    def check(
        self,
        quantity: str,
        quantui: Any,
        raw: Any,
        *,
        tol: Optional[str] = None,
        allowance: str = "",
        note: str = "",
    ) -> Row:
        """Compare *quantui* with *raw* under the tolerance named *tol*.

        *tol* defaults to *quantity*.
        """
        abs_tol, rel_tol, unit = TOLERANCES[tol or quantity]
        q = _as_floats(quantui)
        r = _as_floats(raw)
        row = Row(
            self.engine,
            self.case,
            quantity,
            "fail",
            _short(quantui),
            _short(raw),
            note=note,
        )
        row.tolerance = _tol_text(abs_tol, rel_tol, unit)
        if q is None or r is None:
            row.note = _join(
                row.note,
                "QuantUI gave no value" if q is None else "raw engine gave no value",
            )
            return self._add(row, allowance)
        if len(q) != len(r):
            row.note = _join(row.note, f"length {len(q)} vs {len(r)}")
            return self._add(row, allowance)
        worst = 0.0
        ok = True
        for a, b in zip(q, r):
            if math.isnan(a) or math.isnan(b):
                ok = False
                continue
            d = abs(a - b)
            worst = max(worst, d)
            if d > max(abs_tol, rel_tol * abs(b)):
                ok = False
        row.max_abs_diff = worst
        row.status = "pass" if ok else "fail"
        return self._add(row, allowance)

    def bound(
        self, quantity: str, value: Optional[float], limit: float, note: str = ""
    ) -> Row:
        """Pass when the raw engine's *value* is at most *limit*.

        Used for "QuantUI's final geometry is a stationary point of the raw
        engine": *value* is the raw engine's largest gradient there.
        """
        unit = TOLERANCES.get(quantity, (0, 0, ""))[2]
        ok = value is not None and abs(float(value)) <= limit
        return self._add(
            Row(
                self.engine,
                self.case,
                quantity,
                "pass" if ok else "fail",
                None,
                value,
                None if value is None else abs(float(value)),
                f"≤ {limit:.3g} {unit}".strip(),
                note,
            ),
            "",
        )

    def equal(self, quantity: str, quantui: Any, raw: Any, note: str = "") -> Row:
        """Exact comparison (labels, integers, grids)."""
        row = Row(
            self.engine,
            self.case,
            quantity,
            "pass" if quantui == raw else "fail",
            quantui,
            raw,
            tolerance="exact",
            note=note,
        )
        return self._add(row, "")

    def note(
        self, quantity: str, text: str, quantui: Any = None, raw: Any = None
    ) -> Row:
        return self._add(
            Row(self.engine, self.case, quantity, "note", quantui, raw, note=text), ""
        )

    def _add(self, row: Row, allowance: str) -> Row:
        if allowance:
            row.status = "allowance"
            row.note = _join(row.note, allowance)
        self.rows.append(row)
        return row

    # ------------------------------------------------------------------
    def finish(self) -> None:
        _record(self.rows)
        failed = [r for r in self.rows if r.status == "fail"]
        if failed:
            lines = [
                f"{r.quantity}: QuantUI {r.quantui} vs raw {r.raw} "
                f"(max |Δ| {r.max_abs_diff}, tol {r.tolerance}) {r.note}".rstrip()
                for r in failed
            ]
            raise AssertionError(
                f"{self.engine} {self.case}: {len(failed)} quantity(ies) differ "
                "between QuantUI and the raw engine:\n  " + "\n  ".join(lines)
            )


def _join(a: str, b: str) -> str:
    return f"{a}; {b}" if a and b else (a or b)


def _tol_text(abs_tol: float, rel_tol: float, unit: str) -> str:
    parts = []
    if abs_tol:
        parts.append(f"{abs_tol:g} {unit}".strip())
    if rel_tol:
        parts.append(f"{rel_tol:g} rel")
    return " or ".join(parts) or "exact"


# ---------------------------------------------------------------------------
# Report sink: rows are appended as JSON lines to $QUANTUI_PARITY_REPORT/rows.jsonl
# (one line per row, so xdist workers can share it); conftest renders the
# Markdown/JSON report at the end of the session.
# ---------------------------------------------------------------------------

REPORT_ENV = "QUANTUI_PARITY_REPORT"


def _record(rows: Sequence[Row]) -> None:
    folder = os.environ.get(REPORT_ENV)
    if not folder:
        return
    path = Path(folder)
    path.mkdir(parents=True, exist_ok=True)
    with open(path / "rows.jsonl", "a", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(asdict(row), default=str) + "\n")


def record_skip(engine: str, case: str, reason: str) -> None:
    _record([Row(engine, case, "*", "skip", note=reason)])


def render_markdown(rows: Sequence[Dict[str, Any]]) -> str:
    counts: Dict[str, int] = {}
    for r in rows:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    engines = sorted({r["engine"] for r in rows})
    out = [
        "# QuantUI engine parity: QuantUI vs the raw engines",
        "",
        "Each case is run through QuantUI and through the engine on its own "
        "(its own program or Python API, from an input written by hand in "
        "`tests/parity/raw/`), and every reported quantity is compared.",
        "",
        "**Totals:** "
        + ", ".join(f"{k} {v}" for k, v in sorted(counts.items()))
        + f" — engines: {', '.join(engines) or 'none'}",
        "",
    ]
    for engine in engines:
        out += [
            f"## {engine}",
            "",
            "| case | quantity | status | QuantUI | raw | max abs diff | tolerance | note |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for r in rows:
            if r["engine"] != engine:
                continue
            diff = r.get("max_abs_diff")
            out.append(
                "| "
                + " | ".join(
                    _cell(v)
                    for v in (
                        r["case"],
                        r["quantity"],
                        _status_icon(r["status"]),
                        r.get("quantui"),
                        r.get("raw"),
                        f"{diff:.2e}" if isinstance(diff, (int, float)) else "",
                        r.get("tolerance", ""),
                        r.get("note", ""),
                    )
                )
                + " |"
            )
        out.append("")
    return "\n".join(out)


def _status_icon(status: str) -> str:
    return {
        "pass": "✅ pass",
        "fail": "❌ FAIL",
        "allowance": "🟡 allowance",
        "note": "ℹ️ note",
        "skip": "⏭ skip",
    }.get(status, status)


def _cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        text = f"{value:.10g}"
    elif isinstance(value, list):
        text = (
            "["
            + ", ".join(f"{v:.6g}" if isinstance(v, float) else str(v) for v in value)
            + "]"
        )
    else:
        text = str(value)
    return text.replace("|", "\\|").replace("\n", " ")


def write_report(folder: Path) -> Tuple[Path, Path]:
    """Build ``parity.json`` and ``parity.md`` from ``rows.jsonl`` in *folder*."""
    rows_file = folder / "rows.jsonl"
    rows: List[Dict[str, Any]] = []
    if rows_file.exists():
        rows = [
            json.loads(line)
            for line in rows_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    folder.mkdir(parents=True, exist_ok=True)
    json_path = folder / "parity.json"
    md_path = folder / "parity.md"
    json_path.write_text(json.dumps(rows, indent=1), encoding="utf-8")
    md_path.write_text(render_markdown(rows), encoding="utf-8")
    return json_path, md_path


def compared_count(folder: Path, engine: str) -> int:
    """Quantities actually compared for *engine* (skip rows do not count)."""
    rows_file = folder / "rows.jsonl"
    if not rows_file.exists():
        return 0
    count = 0
    for line in rows_file.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("engine") == engine and row.get("status") != "skip":
            count += 1
    return count


def main(argv: Sequence[str]) -> int:
    """``python -m tests.parity.compare REPORT_DIR [--require ENGINE]``.

    ``--require ENGINE`` exits 1 when the report holds no compared quantity
    for that engine. pytest exits 0 when every case is skipped, which is what
    happens when the engine failed to install or import, so a parity job
    needs this to tell "all quantities agree" from "nothing ran".
    """
    args = list(argv)
    require = None
    if "--require" in args:
        at = args.index("--require")
        if at + 1 >= len(args):
            print("--require needs an engine name")
            return 2
        require = args[at + 1]
        del args[at : at + 2]
    folder = Path(args[0] if args else ".")
    for out in write_report(folder):
        print(out)
    if require is not None:
        n = compared_count(folder, require)
        print(f"{require}: {n} quantities compared")
        if n == 0:
            print(
                f"No {require} parity case ran: every case was skipped "
                "(is the engine installed and importable?)."
            )
            return 1
    return 0


if __name__ == "__main__":
    import sys

    raise SystemExit(main(sys.argv[1:]))
