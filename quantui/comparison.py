"""
Side-by-side comparison of multiple quantum chemistry calculations.

Produces:

* An HTML summary table comparing method, basis, energy, gap, and
  convergence across multiple jobs.
* A grouped bar chart (matplotlib) for energy and HOMO–LUMO gap
  comparisons.

All inputs are plain data — either :class:`~quantui.storage.JobMetadata`
objects enriched with parsed results, or lightweight :class:`CalcSummary`
dicts built from ``results.npz`` files.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np

from quantui.theme import PLOT_DATA_COLORS

from .config import HARTREE_TO_EV, HARTREE_TO_KJ_MOL

logger = logging.getLogger(__name__)


# ============================================================================
# Lightweight comparison record
# ============================================================================


@dataclass
class CalcSummary:
    """
    One row in a comparison table.

    Can be built from a :class:`JobMetadata` + ``results.npz``, from a
    :class:`SessionResult`, or by hand.
    """

    label: str
    formula: str
    method: str
    basis: str
    energy_hartree: Optional[float] = None
    homo_lumo_gap_ev: Optional[float] = None
    converged: Optional[bool] = None
    n_iterations: Optional[int] = None
    status: str = ""
    timestamp: str = ""

    @property
    def energy_ev(self) -> Optional[float]:
        if self.energy_hartree is not None:
            return self.energy_hartree * HARTREE_TO_EV
        return None


# ============================================================================
# Builders — turn different data sources into CalcSummary
# ============================================================================


def summary_from_job_metadata(metadata, *, label: str = "") -> CalcSummary:
    """
    Create a :class:`CalcSummary` from a :class:`JobMetadata`.

    If the job's ``results.npz`` file exists, the energy and convergence
    data are loaded.  Otherwise only metadata is included.
    """
    formula = (
        metadata.job_name.split("_")[0]
        if "_" in metadata.job_name
        else metadata.job_name
    )
    calc = CalcSummary(
        label=label or metadata.job_name,
        formula=formula,
        method=metadata.method,
        basis=metadata.basis,
        status=metadata.status,
    )

    results_path = Path(metadata.paths.get("results", ""))
    if results_path.exists():
        try:
            data = np.load(results_path, allow_pickle=False)
            calc.energy_hartree = float(data["energy"])
            calc.converged = bool(data["converged"])
            if "mo_energy" in data:
                mo_e = data["mo_energy"]
                mo_occ = data.get("mo_occ")
                if mo_occ is None:
                    # No occupations saved: guess from the sign of the energies.
                    mo_occ = (mo_e < 0).astype(float)
                from .session_calc import homo_lumo_gap_hartree

                # UHF/UKS (2, n_mo): the gap spans both spin channels.
                gap_ha = homo_lumo_gap_hartree(mo_e, mo_occ)
                if gap_ha is not None:
                    calc.homo_lumo_gap_ev = float(gap_ha * HARTREE_TO_EV)
        except Exception as exc:
            logger.warning("Could not load results for %s: %s", calc.label, exc)

    return calc


def summary_from_session_result(result, *, label: str = "") -> CalcSummary:
    """
    Create a :class:`CalcSummary` from a :class:`SessionResult`.
    """
    return CalcSummary(
        label=label or f"{result.formula} {result.method}/{result.basis}",
        formula=result.formula,
        method=result.method,
        basis=result.basis,
        energy_hartree=result.energy_hartree,
        homo_lumo_gap_ev=result.homo_lumo_gap_ev,
        converged=result.converged,
        n_iterations=result.n_iterations,
        status="COMPLETED",
    )


def summary_from_saved_result(data: dict, *, label: str = "") -> CalcSummary:
    """
    Create a :class:`CalcSummary` from a saved ``result.json`` dict.

    Parameters
    ----------
    data:
        Dict loaded from ``result.json`` via
        :func:`~quantui.results_storage.load_result`.
    label:
        Optional display label.  Defaults to
        ``"<formula> <method>/<basis> (<timestamp>)"``.
    """
    formula = data.get("formula", "?")
    method = data.get("method", "?")
    basis = data.get("basis", "?")
    ts = str(data.get("timestamp", "") or "")
    return CalcSummary(
        label=label or short_label(formula, method, basis, ts),
        formula=formula,
        method=method,
        basis=basis,
        energy_hartree=data.get("energy_hartree"),
        homo_lumo_gap_ev=data.get("homo_lumo_gap_ev"),
        converged=data.get("converged"),
        n_iterations=data.get("n_iterations"),
        status="COMPLETED",
        timestamp=ts,
    )


# ============================================================================
# Labels, ΔE and mismatch warnings (UI/UX review 2026-12-05, UX-18)
# ============================================================================


def _time_parts(timestamp: str) -> Tuple[str, str, str]:
    """``("2026-12-05", "20:54", "20:54:01")`` from a result timestamp."""
    from datetime import datetime

    text = str(timestamp or "")
    for fmt in ("%Y-%m-%d_%H-%M-%S-%f", "%Y-%m-%d_%H-%M-%S", "%Y-%m-%dT%H:%M:%S"):
        try:
            dt = datetime.strptime(text[:26], fmt)
        except ValueError:
            continue
        return dt.strftime("%Y-%m-%d"), dt.strftime("%H:%M"), dt.strftime("%H:%M:%S")
    return "", "", ""


def short_label(
    formula: str,
    method: str,
    basis: str,
    timestamp: str = "",
    *,
    precision: str = "minute",
) -> str:
    """``"H2O · RHF/3-21G · 20:54"``: what a student reads, not a folder ID.

    *precision* ``"second"`` gives ``20:54:01``; ``"date"`` gives
    ``2026-12-05 20:54``.
    """
    day, hm, hms = _time_parts(timestamp)
    when = {"second": hms, "date": f"{day} {hm}" if day else ""}.get(precision, hm)
    return f"{formula} · {method}/{basis}" + (f" · {when}" if when else "")


def unique_short_labels(summaries: Sequence[CalcSummary]) -> List[str]:
    """Short labels for *summaries*; only where two would read the same, the
    seconds (same day) or the date are added, then a counter."""

    def labels(precision: str) -> List[str]:
        return [
            short_label(s.formula, s.method, s.basis, s.timestamp, precision=precision)
            for s in summaries
        ]

    out = labels("minute")
    days = {_time_parts(s.timestamp)[0] for s in summaries}
    finer = labels("second" if len(days) <= 1 else "date")
    out = [f if out.count(o) > 1 else o for o, f in zip(out, finer)]
    base = list(out)
    seen: dict = {}
    for i, lbl in enumerate(base):
        if base.count(lbl) > 1:
            seen[lbl] = seen.get(lbl, 0) + 1
            out[i] = f"{lbl} ({seen[lbl]})"
    return out


def relative_energies_kj(
    summaries: Sequence[CalcSummary], reference_index: int = 0
) -> List[Optional[float]]:
    """ΔE in kJ/mol relative to ``summaries[reference_index]`` (None if missing)."""
    if not summaries:
        return []
    ref = summaries[reference_index].energy_hartree
    return [
        (
            None
            if ref is None or s.energy_hartree is None
            else (s.energy_hartree - ref) * HARTREE_TO_KJ_MOL
        )
        for s in summaries
    ]


def comparison_mismatches(summaries: Sequence[CalcSummary]) -> List[str]:
    """Plain warnings when the compared results are not like with like.

    Total energies are only directly comparable for the same molecule
    (formula) at the same method and basis set.
    """
    out: List[str] = []
    formulas = sorted({s.formula for s in summaries})
    levels = sorted({f"{s.method}/{s.basis}" for s in summaries})
    if len(formulas) > 1:
        out.append(
            f"Different molecules ({', '.join(formulas)}): their total energies "
            "are not comparable. A reaction energy needs balanced reactants and "
            "products — use Reaction energy below."
        )
    if len(levels) > 1:
        out.append(
            f"Different levels of theory ({', '.join(levels)}): total energies "
            "from different methods or basis sets are not directly comparable. "
            "Compare energy differences computed at one level instead."
        )
    return out


# ============================================================================
# HTML comparison table
# ============================================================================


def comparison_table_html(
    summaries: Sequence[CalcSummary], *, reference_index: Optional[int] = None
) -> str:
    """
    Return an HTML ``<table>`` comparing calculation summaries.

    With *reference_index*, a "ΔE (kJ/mol)" column gives each energy relative
    to that row. Suitable for ``IPython.display.HTML``.
    """
    if not summaries:
        return "<p><em>No calculations to compare.</em></p>"

    show_de = reference_index is not None and len(summaries) > 1
    rel = relative_energies_kj(summaries, reference_index or 0) if show_de else []
    header = (
        "<tr>"
        "<th style='text-align:left; padding:6px 12px;'>Result</th>"
        "<th style='text-align:right; padding:6px 12px;'>Energy (Ha)</th>"
        + (
            "<th style='text-align:right; padding:6px 12px;'>ΔE (kJ/mol)</th>"
            if show_de
            else ""
        )
        + "<th style='text-align:right; padding:6px 12px;'>HOMO–LUMO gap (eV)</th>"
        "<th style='text-align:center; padding:6px 12px;'>Converged</th>"
        "<th style='text-align:center; padding:6px 12px;'>Iterations</th>"
        "</tr>"
    )

    rows: List[str] = []
    for k, s in enumerate(summaries):
        de_cell = ""
        if show_de:
            if k == reference_index:
                de_txt = "0 (reference)"
            elif rel[k] is None:
                de_txt = "—"
            else:
                de_txt = f"{rel[k]:+.2f}"
            de_cell = (
                "<td style='padding:4px 12px; text-align:right; "
                f"font-family:monospace;'>{de_txt}</td>"
            )
        e_str = f"{s.energy_hartree:.8f}" if s.energy_hartree is not None else "—"
        g_str = f"{s.homo_lumo_gap_ev:.4f}" if s.homo_lumo_gap_ev is not None else "—"
        # Words, not emoji (UX-31); "No" in bold so it is not missed.
        c_str = (
            "Yes" if s.converged else ("<b>No</b>" if s.converged is not None else "—")
        )
        i_str = str(s.n_iterations) if s.n_iterations is not None else "—"
        rows.append(
            # Explicit, theme-aware row colours: JupyterLab's rendered-HTML
            # CSS stripes odd rows white, which left light text unreadable
            # on every other row in Dark theme.
            f"<tr style='background:var(--q-bg-panel, transparent);"
            f"color:var(--q-text-body, inherit)'>"
            # The label names formula, method/basis and time ("H2O ·
            # RHF/3-21G · 20:54"): one line (table-layout:auto below, as
            # Jupyter's table CSS is fixed-layout).
            "<td style='padding:4px 12px; white-space:nowrap; text-align:left;'>"
            f"{_esc(s.label)}</td>"
            f"<td style='padding:4px 12px; text-align:right; font-family:monospace;'>{e_str}</td>"
            f"{de_cell}"
            f"<td style='padding:4px 12px; text-align:right; font-family:monospace;'>{g_str}</td>"
            f"<td style='padding:4px 12px; text-align:center;'>{c_str}</td>"
            f"<td style='padding:4px 12px; text-align:center;'>{i_str}</td>"
            f"</tr>"
        )

    return (
        '<div style="overflow-x:auto;">'
        '<table style="border-collapse:collapse; width:100%; font-size:14px; '
        'table-layout:auto;">'
        "<thead style='background:var(--q-surface-muted-bg, #f0f4f8);"
        f"color:var(--q-text-strong, inherit)'>{header}</thead>"
        f"<tbody>{''.join(rows)}</tbody>"
        "</table></div>"
    )


def _esc(text: str) -> str:
    """Minimal HTML escaping."""
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


# ============================================================================
# Matplotlib comparison chart
# ============================================================================


def plot_comparison(
    summaries: Sequence[CalcSummary],
    *,
    figsize: Tuple[float, float] = (10, 5),
    title: Optional[str] = None,
):
    """
    Return a matplotlib Figure with grouped bars for energy and HOMO–LUMO gap.

    Parameters
    ----------
    summaries : sequence of CalcSummary
        Two or more calculations to compare.
    figsize : tuple
        Figure size.
    title : str, optional
        Overall title.

    Returns
    -------
    matplotlib.figure.Figure
    """
    import matplotlib.pyplot as plt

    labels = [s.label for s in summaries]
    energies = [s.energy_hartree for s in summaries]
    gaps = [s.homo_lumo_gap_ev for s in summaries]

    has_energies = any(e is not None for e in energies)
    has_gaps = any(g is not None for g in gaps)

    n_panels = int(has_energies) + int(has_gaps)
    if n_panels == 0:
        fig, ax = plt.subplots(figsize=(6, 2))
        ax.text(
            0.5,
            0.5,
            "No energy data available for comparison.",
            ha="center",
            va="center",
            fontsize=12,
            transform=ax.transAxes,
        )
        ax.axis("off")
        return fig

    fig, axes = plt.subplots(1, n_panels, figsize=figsize)
    if n_panels == 1:
        axes = [axes]

    idx = 0
    x = np.arange(len(labels))

    if has_energies:
        ax = axes[idx]
        vals = [e if e is not None else 0.0 for e in energies]
        colours = [
            PLOT_DATA_COLORS["blue"] if e is not None else PLOT_DATA_COLORS["grey"]
            for e in energies
        ]
        ax.bar(x, vals, color=colours, edgecolor="white")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=9)
        ax.set_ylabel("Total Energy (Ha)")
        ax.set_title("Energy Comparison")
        for xi, v, e in zip(x, vals, energies):
            if e is not None:
                ax.text(xi, v, f"{v:.4f}", ha="center", va="bottom", fontsize=8)
        idx += 1

    if has_gaps:
        ax = axes[idx]
        vals = [g if g is not None else 0.0 for g in gaps]
        colours = [
            PLOT_DATA_COLORS["orange"] if g is not None else PLOT_DATA_COLORS["grey"]
            for g in gaps
        ]
        ax.bar(x, vals, color=colours, edgecolor="white")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=9)
        ax.set_ylabel("HOMO–LUMO Gap (eV)")
        ax.set_title("HOMO–LUMO Gap Comparison")
        for xi, v, g in zip(x, vals, gaps):
            if g is not None:
                ax.text(xi, v, f"{v:.2f}", ha="center", va="bottom", fontsize=8)

    fig.suptitle(title or "Calculation Comparison", fontsize=14, fontweight="bold")
    fig.tight_layout()
    return fig


# ============================================================================
# Plotly comparison chart (in-app; themed by the caller's colours)
# ============================================================================


def plot_comparison_plotly(
    summaries: Sequence[CalcSummary],
    *,
    reference_index: int = 0,
    bar_color: str = PLOT_DATA_COLORS["blue"],
    gap_color: str = PLOT_DATA_COLORS["purple"],
    font_color: Optional[str] = None,
    grid_color: Optional[str] = None,
    axis_color: Optional[str] = None,
):
    """ΔE (kJ/mol, vs ``summaries[reference_index]``) and HOMO–LUMO gap bars.

    Total energies of a few hundred Hartree differ in the third decimal, so
    bars of absolute energies all look the same height (UX-18): relative
    energies in kJ/mol are what a student can read and compare. Bar labels are
    the summaries' short labels. Colours come from the caller (the app passes
    theme colours); the defaults suit a light page.
    """
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    labels = [s.label for s in summaries]
    rel = relative_energies_kj(summaries, reference_index)
    gaps = [s.homo_lumo_gap_ev for s in summaries]
    has_e = any(v is not None for v in rel)
    has_gap = any(g is not None for g in gaps)
    panels = [p for p, ok in (("e", has_e), ("gap", has_gap)) if ok]
    ref_label = labels[reference_index] if labels else ""
    titles = {
        "e": f"ΔE vs {ref_label} (kJ/mol)",
        "gap": "HOMO–LUMO gap (eV)",
    }
    fig = make_subplots(
        rows=1,
        cols=max(1, len(panels)),
        subplot_titles=[titles[p] for p in panels] or ["No energies to compare"],
        horizontal_spacing=0.12,
    )
    for col, panel in enumerate(panels, start=1):
        if panel == "e":
            ys = [v if v is not None else 0.0 for v in rel]
            text = [f"{v:+.2f}" if v is not None else "n/a" for v in rel]
            color = bar_color
            hover = "%{x}<br>ΔE = %{y:+.2f} kJ/mol<extra></extra>"
        else:
            ys = [g if g is not None else 0.0 for g in gaps]
            text = [f"{g:.2f}" if g is not None else "n/a" for g in gaps]
            color = gap_color
            hover = "%{x}<br>gap = %{y:.3f} eV<extra></extra>"
        fig.add_trace(
            go.Bar(
                x=labels,
                y=ys,
                text=text,
                textposition="outside",
                cliponaxis=False,
                marker_color=color,
                hovertemplate=hover,
                showlegend=False,
            ),
            row=1,
            col=col,
        )
    fig.update_layout(
        height=360,
        margin=dict(l=60, r=20, t=50, b=90),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        bargap=0.35,
    )
    if font_color:
        fig.update_layout(font=dict(color=font_color))
        fig.update_annotations(font=dict(color=font_color))
    axis = {}
    if grid_color:
        axis["gridcolor"] = grid_color
    if axis_color:
        axis.update(linecolor=axis_color, zerolinecolor=axis_color)
    fig.update_xaxes(tickangle=-20, automargin=True, **axis)
    fig.update_yaxes(automargin=True, zeroline=True, **axis)
    return fig
