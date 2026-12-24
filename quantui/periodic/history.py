"""Crystal runs in History, Analysis and Compare (M-QE, QE.7b).

Crystal runs are saved by :func:`quantui.periodic.run_qe` as
``<results>/crystals/<timestamp>_<formula>_<calc_type>/result.json`` in the
``quantui.periodic/1`` schema, a different shape from the molecular
``result.json`` that :func:`quantui.results_storage.list_results` lists. This
module is the bridge: it finds those folders, gives each the few fields the
History list, the result card and the Compare tab need, and builds the
crystal-only views (result card, DOS overlay, comparison table).

Pure functions apart from reading files; no widgets.
"""

from __future__ import annotations

import datetime as _dt
import html
import json
import re
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .results import RESULT_SCHEMA, PeriodicResult

#: ``calc_type`` History, the Compare list and the Analysis registry use for
#: every crystal run. The periodic step names (``single_point`` …) overlap
#: the molecular ones, so the run's own type stays in ``periodic_calc_type``.
CRYSTAL_CALC_TYPE = "crystal"

#: Periodic calc type → (short badge, card title).
PERIODIC_CALC_LABELS: Dict[str, Tuple[str, str]] = {
    "single_point": ("SCF", "Crystal: energy (SCF)"),
    "band_structure": ("Bands", "Crystal: band structure"),
    "dos": ("DOS", "Crystal: density of states"),
    "bands_dos": ("Bands+DOS", "Crystal: band structure + DOS"),
}

_TS_RE = re.compile(r"^(\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}(?:-\d{1,6})?)")


def is_periodic_data(data: Any) -> bool:
    """True for a crystal ``result.json`` payload (``quantui.periodic/…``)."""
    if not isinstance(data, dict):
        return False
    schema = str(data.get("schema") or "")
    return schema.split("/", 1)[0] == RESULT_SCHEMA.split("/", 1)[0]


def periodic_results_root(results_dir: Optional[Path] = None) -> Path:
    """The folder crystal runs are saved in (``<results>/crystals``)."""
    from quantui.config import PERIODIC_RESULTS_SUBDIR
    from quantui.results_storage import _default_results_dir

    base = Path(results_dir) if results_dir is not None else _default_results_dir()
    return base / PERIODIC_RESULTS_SUBDIR


def list_periodic_results(results_dir: Optional[Path] = None) -> List[Path]:
    """Crystal run folders with a ``result.json``, newest first.

    Folder names start with the run's timestamp, so a name sort is a date
    sort, as for molecular results.
    """
    root = periodic_results_root(results_dir)
    if not root.is_dir():
        return []
    return sorted(
        (d for d in root.iterdir() if d.is_dir() and (d / "result.json").is_file()),
        key=lambda d: d.name,
        reverse=True,
    )


def periodic_timestamp(data: Dict[str, Any], result_dir: Optional[Path]) -> str:
    """The run's timestamp: ``result.json``, else the folder name, else mtime."""
    ts = str(data.get("timestamp") or "")
    if ts:
        return ts
    if result_dir is not None:
        m = _TS_RE.match(Path(result_dir).name)
        if m:
            return m.group(1)
        try:
            mtime = (Path(result_dir) / "result.json").stat().st_mtime
            return _dt.datetime.fromtimestamp(mtime).strftime("%Y-%m-%d_%H-%M-%S-%f")
        except OSError:
            pass
    return ""


def history_view(data: Dict[str, Any], result_dir: Optional[Path] = None) -> dict:
    """The molecular-style fields History and Compare read, for a crystal run.

    ``calc_type`` becomes :data:`CRYSTAL_CALC_TYPE`, ``basis`` the
    pseudopotential family; ``periodic_calc_type`` keeps the run's own step.
    """
    pct = str(data.get("calc_type") or "single_point")
    badge = PERIODIC_CALC_LABELS.get(pct, (pct, pct))[0]
    label = str(data.get("label") or "")
    formula = str(data.get("formula") or "?")
    return {
        "timestamp": periodic_timestamp(data, result_dir),
        "calc_type": CRYSTAL_CALC_TYPE,
        "periodic_calc_type": pct,
        "badge": f"Crystal · {badge}",
        "formula": formula,
        "name": label if label and label != formula else "",
        "method": str(data.get("method") or "PBE"),
        "basis": str(data.get("pseudo_family") or "SSSP"),
        "converged": bool(data.get("converged", False)),
        "energy_hartree": data.get("energy_hartree"),
        "gap_ev": (data.get("band_gap") or {}).get("gap_ev"),
    }


def load_periodic(result_dir: Path) -> PeriodicResult:
    """The :class:`PeriodicResult` saved in *result_dir*."""
    return PeriodicResult.load_json(Path(result_dir) / "result.json")


# ── Result card ──────────────────────────────────────────────────────────


def _fmt(value: Any, spec: str, unit: str = "") -> str:
    try:
        return f"{float(value):{spec}}{unit}"
    except (TypeError, ValueError):
        return "—"


def _lattice_text(structure: Dict[str, Any]) -> str:
    try:
        from .structure import Crystal

        c = Crystal.from_dict(structure)
        la, lb, lc = c.lattice_lengths
        al, be, ga = c.lattice_angles
        return (
            f"a, b, c = {la:.3f}, {lb:.3f}, {lc:.3f} Å · α, β, γ = "
            f"{al:.1f}°, {be:.1f}°, {ga:.1f}° · V = {c.volume:.2f} Å³"
        )
    except Exception:  # noqa: BLE001 — the card must still render
        return ""


def periodic_card_html(data: Dict[str, Any], result_dir: Optional[Path] = None) -> str:
    """History / Results card for a crystal run (the summary lines as a table)."""
    from quantui import theme as _theme

    css = _theme.css
    view = history_view(data, result_dir)
    title = PERIODIC_CALC_LABELS.get(
        view["periodic_calc_type"], ("", "Crystal calculation")
    )[1]
    try:
        result = PeriodicResult.from_dict(data)
    except Exception:  # noqa: BLE001 — show what can be shown
        result = None
    rows: List[Tuple[str, str]] = []
    rows.append(
        (
            "Level of theory",
            f"{html.escape(view['method'])} / {html.escape(view['basis'])}",
        )
    )
    if result is not None:
        kg = "×".join(str(n) for n in result.kgrid)
        rows.append(
            (
                "Plane waves",
                f"ecutwfc {result.ecutwfc_ry:g} Ry · ecutrho {result.ecutrho_ry:g} Ry"
                f" · k-grid {kg}"
                + (
                    " · DOS grid " + "×".join(str(n) for n in result.dos_kgrid)
                    if result.dos_kgrid
                    else ""
                ),
            )
        )
        rows.append(
            (
                "Total energy",
                f"{result.energy_hartree:.8f} Ha · {result.energy_ev:.4f} eV · "
                f"{result.energy_per_atom_ev:.4f} eV/atom"
                + ("" if result.converged else " (SCF NOT converged)"),
            )
        )
        if result.fermi_ev is not None:
            rows.append(("Fermi energy", f"{result.fermi_ev:.4f} eV"))
        gap = result.band_gap
        if gap is not None:
            if gap.is_metal:
                rows.append(("Band gap", "none (metal)"))
            else:
                kind = "direct" if gap.is_direct else "indirect"
                rows.append(
                    (
                        "Band gap",
                        f"{gap.gap_ev:.3f} eV ({kind}, from the "
                        f"{html.escape(result.gap_source)})",
                    )
                )
        if result.spin_polarized and result.total_magnetization is not None:
            rows.append(("Magnetization", f"{result.total_magnetization:.3f} μB/cell"))
        lattice = _lattice_text(result.structure)
        if lattice:
            rows.append(("Cell", html.escape(lattice)))
        if result.wall_time_s:
            rows.append(("Wall time", f"{result.wall_time_s:.1f} s"))
    slurm = data.get("slurm") or {}
    if data.get("execution_backend") == "slurm":
        job = slurm.get("job_id") or "?"
        rows.append(("Run on", f"SLURM batch job {html.escape(str(job))}"))
    body = "".join(
        f'<tr><td style="padding:2px 12px 2px 0;color:{css.TEXT_SECONDARY};'
        f'white-space:nowrap;vertical-align:top">{k}</td><td style="padding:2px 0">'
        f"{v}</td></tr>"
        for k, v in rows
    )
    warnings = "".join(
        f'<div style="{_theme.alert_box_style("warning", padding="4px 8px")}">'
        f"{html.escape(str(w))}</div>"
        for w in (data.get("warnings") or [])
    )
    name = html.escape(view["name"] or view["formula"])
    badge = (
        f'<span style="background:{css.SURFACE_TEAL_BG};color:{css.ACCENT_TEAL};'
        f'border-radius:4px;padding:1px 8px;font-size:12px;font-weight:600">'
        f"{html.escape(title)}</span>"
    )
    folder = ""
    if result_dir is not None:
        folder = (
            f'<div style="color:{css.TEXT_SECONDARY};font-size:12px;margin-top:6px">'
            f"Files: <code>{html.escape(str(result_dir))}</code></div>"
        )
    return (
        f'<div style="border:1px solid {css.BORDER};border-radius:8px;'
        f'padding:10px 14px;margin:6px 0">'
        f'<div style="margin-bottom:6px">{badge} <b style="font-size:15px">{name}</b>'
        f' <span style="color:{css.TEXT_SECONDARY}">'
        f"({html.escape(view['formula'])})</span></div>"
        f'<table style="font-size:13px;border-collapse:collapse">{body}</table>'
        f"{warnings}{folder}</div>"
    )


# ── Compare ──────────────────────────────────────────────────────────────


def comparison_rows(results: Sequence[PeriodicResult]) -> List[Dict[str, Any]]:
    """One row per crystal run: what the Compare table shows."""
    rows = []
    for r in results:
        gap = r.band_gap
        lattice = ""
        try:
            from .structure import Crystal

            la, lb, lc = Crystal.from_dict(r.structure).lattice_lengths
            lattice = (
                f"{la:.3f}"
                if max(la, lb, lc) - min(la, lb, lc) < 1e-3
                else (f"{la:.3f}, {lb:.3f}, {lc:.3f}")
            )
        except Exception:  # noqa: BLE001
            pass
        rows.append(
            {
                "label": r.label or r.formula,
                "formula": r.formula,
                "calc": PERIODIC_CALC_LABELS.get(r.calc_type, (r.calc_type,))[0],
                "kgrid": "×".join(str(n) for n in r.kgrid),
                "ecutwfc_ry": r.ecutwfc_ry,
                "energy_per_atom_ev": r.energy_per_atom_ev,
                "fermi_ev": r.fermi_ev,
                "gap_ev": None if gap is None or gap.is_metal else gap.gap_ev,
                "gap_kind": (
                    ""
                    if gap is None
                    else (
                        "metal"
                        if gap.is_metal
                        else "direct" if gap.is_direct else "indirect"
                    )
                ),
                "lattice_A": lattice,
                "magnetization": (r.total_magnetization if r.spin_polarized else None),
                "converged": r.converged,
            }
        )
    return rows


def comparison_table_html(
    results: Sequence[PeriodicResult], labels: Optional[Sequence[str]] = None
) -> str:
    """HTML table comparing crystal runs (energy per atom, gap, lattice …)."""
    from quantui import theme as _theme

    css = _theme.css
    rows = comparison_rows(results)
    heads = [
        "Run",
        "Calc",
        "a (Å)",
        "k-grid",
        "Cutoff (Ry)",
        "E / atom (eV)",
        "E<sub>F</sub> (eV)",
        "Gap (eV)",
        "M (μB)",
    ]
    th = "".join(
        f'<th style="text-align:left;padding:4px 10px;border-bottom:1px solid '
        f'{css.BORDER}">{h}</th>'
        for h in heads
    )
    trs = []
    for i, row in enumerate(rows):
        label = labels[i] if labels and i < len(labels) else row["label"]
        gap = (
            "metal"
            if row["gap_kind"] == "metal"
            else _fmt(row["gap_ev"], ".3f")
            + (f" ({row['gap_kind']})" if row["gap_kind"] else "")
        )
        cells = [
            html.escape(str(label)),
            html.escape(row["calc"]),
            html.escape(row["lattice_A"] or "—"),
            row["kgrid"],
            _fmt(row["ecutwfc_ry"], "g"),
            _fmt(row["energy_per_atom_ev"], ".4f") + ("" if row["converged"] else " ⚠"),
            _fmt(row["fermi_ev"], ".3f"),
            gap,
            _fmt(row["magnetization"], ".2f"),
        ]
        trs.append(
            "<tr>"
            + "".join(f'<td style="padding:3px 10px">{c}</td>' for c in cells)
            + "</tr>"
        )
    note = (
        f'<div style="color:{css.TEXT_SECONDARY};font-size:12px;margin-top:4px">'
        "Energies per atom are only comparable between runs with the same "
        "pseudopotentials and cutoff (the SSSP cutoff follows the elements). "
        "⚠ = SCF not converged.</div>"
    )
    return (
        f'<table style="font-size:13px;border-collapse:collapse"><tr>{th}</tr>'
        + "".join(trs)
        + f"</table>{note}"
    )


def plot_dos_overlay(
    results: Sequence[PeriodicResult],
    labels: Optional[Sequence[str]] = None,
    *,
    colors: Optional[Sequence[str]] = None,
    window_ev: Tuple[float, float] = (-12.0, 8.0),
    per_atom: bool = True,
    height: int = 420,
) -> Any:
    """DOS of several crystal runs on one axis, each relative to its own
    reference (VBM for an insulator, Fermi level for a metal).

    Spin channels are summed. *per_atom* divides by the atoms in the cell so
    cells of different size compare. Raises ``ValueError`` when no run has
    a DOS.
    """
    import plotly.graph_objects as go

    from quantui.theme import plot_chrome

    from .plots import energy_reference

    chrome = plot_chrome()
    fig = go.Figure()
    drawn = 0
    for i, r in enumerate(results):
        if r.dos is None:
            continue
        e_ref, _ = energy_reference(r)
        scale = 1.0 / max(r.n_atoms, 1) if per_atom else 1.0
        total = [sum(vals) * scale for vals in zip(*r.dos.dos)]
        label = labels[i] if labels and i < len(labels) else (r.label or r.formula)
        line: Dict[str, Any] = {"width": 1.6}
        if colors:
            line["color"] = colors[i % len(colors)]
        fig.add_trace(
            go.Scatter(
                x=[e - e_ref for e in r.dos.energies_ev],
                y=total,
                mode="lines",
                name=str(label),
                line=line,
                hovertemplate="%{x:.2f} eV: %{y:.3f}<extra>"
                + html.escape(str(label))
                + "</extra>",
            )
        )
        drawn += 1
    if not drawn:
        raise ValueError("None of the selected crystal runs has a DOS.")
    fig.add_vline(
        x=0.0, line=dict(color=chrome["axis_line_color"], width=1, dash="dot")
    )
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=60, r=20, t=30, b=50),
        plot_bgcolor=chrome["plot_bgcolor"],
        xaxis=dict(
            title="E − E<sub>VBM</sub> or E − E<sub>F</sub> (eV)",
            range=list(window_ev),
            gridcolor=chrome["grid_color"],
        ),
        yaxis=dict(
            title="DOS (states/eV" + (" per atom)" if per_atom else " per cell)"),
            gridcolor=chrome["grid_color"],
            rangemode="tozero",
        ),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1.0),
    )
    return fig


# ── Batch ingest ─────────────────────────────────────────────────────────

#: Files of a pw.x work folder worth keeping beside ``result.json``.
_RUN_FILE_SUFFIXES = (".in", ".out", ".xml")


def save_periodic_result(
    payload: Dict[str, Any],
    run_dir: Optional[Path] = None,
    *,
    results_dir: Optional[Path] = None,
    extras: Optional[Dict[str, Any]] = None,
) -> Path:
    """Save a crystal ``result.json`` *payload* as a new History entry.

    Used for batch (SLURM) runs: the folder is
    ``<results>/crystals/<timestamp>_<formula>_<calc_type>/``, like the
    Crystals tab's, and the pw.x inputs, outputs and XML copies in *run_dir*
    are copied beside it. *extras* (SLURM provenance) is merged into the
    saved ``result.json``.
    """
    from quantui.results_storage import _atomic_write_text, _safe_name

    data = dict(payload)
    if extras:
        data.update(extras)
    ts = str(data.get("timestamp") or "") or _dt.datetime.now().strftime(
        "%Y-%m-%d_%H-%M-%S-%f"
    )
    data["timestamp"] = ts
    root = periodic_results_root(results_dir)
    name = "_".join(
        [
            ts,
            _safe_name(str(data.get("formula") or "crystal"))[:40],
            _safe_name(str(data.get("calc_type") or "run"))[:20],
        ]
    )
    dest = root / name
    n = 1
    while dest.exists():
        dest = root / f"{name}_{n}"
        n += 1
    dest.mkdir(parents=True)
    if run_dir is not None and Path(run_dir).is_dir():
        for f in sorted(Path(run_dir).iterdir()):
            if f.is_file() and f.suffix in _RUN_FILE_SUFFIXES:
                shutil.copy2(f, dest / f.name)
    data["workdir"] = str(dest)
    _atomic_write_text(dest / "result.json", json.dumps(data, indent=1))
    return dest


__all__ = [
    "CRYSTAL_CALC_TYPE",
    "PERIODIC_CALC_LABELS",
    "comparison_rows",
    "comparison_table_html",
    "history_view",
    "is_periodic_data",
    "list_periodic_results",
    "load_periodic",
    "periodic_card_html",
    "periodic_results_root",
    "periodic_timestamp",
    "plot_dos_overlay",
    "save_periodic_result",
]
