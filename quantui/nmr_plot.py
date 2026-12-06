"""NMR chemical-shift stick spectrum (Analysis-tab NMR panel).

Mirrors :mod:`quantui.ir_plot` — pure Plotly figure construction with no widget
dependency so populate paths and unit tests share one builder.
"""

from __future__ import annotations

from math import comb
from typing import Dict, List, Optional, Sequence, Tuple

import plotly.graph_objects as go

from quantui.theme import PLOT_DATA_COLORS, plot_chrome

# Typical display windows (ppm) when peaks are sparse.
_DEFAULT_XRANGE = {
    "¹H": (0.0, 12.0),
    "¹³C": (0.0, 220.0),
}

# Shifts closer than this (ppm) are drawn as one stick (equivalent nuclei).
# Scaled with each nucleus's shift range: ¹H shifts are quoted to 0.01 ppm,
# ¹³C to 0.1 ppm, and symmetry-equivalent carbons in an unsymmetrised
# geometry differ by more than ¹H's 0.05 ppm window (audit VIZ-14).
_MERGE_WINDOW_PPM = {
    "¹H": 0.05,
    "¹³C": 0.5,
}


#: Couplings smaller than this (Hz) do not split a line.
_MIN_SPLIT_HZ = 0.5


def h_couplings_from_block(block: Optional[dict]) -> Dict[Tuple[int, int], float]:
    """``{(i, j): J_Hz}`` (0-based, i < j) for the H–H pairs of a saved
    ``j_couplings`` block; empty when there is none."""
    out: Dict[Tuple[int, int], float] = {}
    for pair in (block or {}).get("pairs") or []:
        label = str(pair.get("label", ""))
        if label.count("H") != 2 or "C" in label:
            continue
        i, j = (int(a) for a in pair["atoms"])
        out[(min(i, j), max(i, j))] = float(pair["j_hz"])
    return out


def first_order_lines(
    groups: Sequence[Sequence[int]],
    couplings: Dict[Tuple[int, int], float],
    group_index: int,
    *,
    spectrometer_mhz: float = 400.0,
) -> List[Tuple[float, float]]:
    """First-order multiplet of one group of equivalent nuclei.

    Each other group of ``m`` equivalent nuclei coupled to this one with
    (group-averaged) ``J`` splits every line into ``m + 1`` lines spaced by
    ``J`` with binomial (Pascal's triangle) intensities. Couplings inside a
    group are not seen (equivalent nuclei). Returns ``(offset_ppm,
    fraction)`` pairs; offsets are from the group's own shift and the
    fractions sum to 1.
    """
    lines: Dict[float, float] = {0.0: 1.0}
    own = list(groups[group_index])
    for k, other in enumerate(groups):
        if k == group_index or not other:
            continue
        js = [
            couplings[(min(a, b), max(a, b))]
            for a in own
            for b in other
            if (min(a, b), max(a, b)) in couplings
        ]
        if not js:
            continue
        j_hz = sum(js) / len(js)
        if abs(j_hz) < _MIN_SPLIT_HZ:
            continue
        m = len(other)
        new: Dict[float, float] = {}
        for pos, w in lines.items():
            for n in range(m + 1):
                off = round(pos + j_hz * (n - m / 2.0), 6)
                new[off] = new.get(off, 0.0) + w * comb(m, n) / 2.0**m
        lines = new
    return sorted((off / float(spectrometer_mhz), w) for off, w in lines.items())


def equivalent_groups(
    shifts: Sequence[Tuple[int, float]],
    atom_symbols: Sequence[str],
    nucleus_label: str = "¹H",
) -> List[List[Tuple[int, float]]]:
    """Group nuclei with the same δ (within the nucleus's merge window).

    Returns lists of ``(atom_index, δ)`` sorted by δ; each list is one set of
    equivalent nuclei.
    """
    pairs = sorted(
        ((int(i), float(d)) for i, d in shifts if int(i) < len(atom_symbols)),
        key=lambda p: p[1],
    )
    window = _MERGE_WINDOW_PPM.get(nucleus_label, 0.05)
    groups: List[List[Tuple[int, float]]] = []
    for idx, delta in pairs:
        if groups and abs(groups[-1][-1][1] - delta) < window:
            groups[-1].append((idx, delta))
        else:
            groups.append([(idx, delta)])
    return groups


def group_equivalent_shifts(
    shifts: Sequence[Tuple[int, float]],
    atom_symbols: Sequence[str],
    nucleus_label: str = "¹H",
) -> List[Tuple[float, float, str]]:
    """Merge equivalent nuclei: ``[(mean δ, count, "H2, H3"), ...]`` by δ.

    Equivalent nuclei (same δ within the nucleus's merge window) share one
    stick, labelled with every atom and as tall as their count — the
    integration a student reads off a real spectrum. Separate labels used to
    print on top of each other.
    """
    return [
        (
            sum(d for _, d in group) / len(group),
            float(len(group)),
            ", ".join(f"{atom_symbols[i]}{i + 1}" for i, _ in group),
        )
        for group in equivalent_groups(shifts, atom_symbols, nucleus_label)
    ]


def plot_nmr_spectrum(
    shifts: Sequence[Tuple[int, float]],
    atom_symbols: Sequence[str],
    *,
    nucleus_label: str = "¹H",
    x_range: Optional[Tuple[float, float]] = None,
    descending: bool = True,
    h_couplings: Optional[Dict[Tuple[int, int], float]] = None,
    spectrometer_mhz: float = 400.0,
) -> go.Figure:
    """Return a stick Plotly figure for isotropic chemical shifts (δ, ppm).

    Args:
        shifts: ``(atom_index, δ ppm)`` pairs for one nucleus type.
        atom_symbols: Full molecule atom list (for peak labels).
        nucleus_label: Display label (``"¹H"`` or ``"¹³C"``).
        x_range: Optional fixed ``(xmin, xmax)`` in ppm.
        descending: Draw δ high → low, left to right (the NMR convention,
            default); ``False`` gives an ascending axis.
        h_couplings: ``{(i, j): J_Hz}`` H–H couplings. Given for ¹H, each
            peak is split into its first-order multiplet
            (:func:`first_order_lines`) at *spectrometer_mhz*.
    """
    pairs = [(int(i), float(d)) for i, d in shifts if i < len(atom_symbols)]
    pairs.sort(key=lambda p: p[1])

    if x_range is not None:
        xmin, xmax = float(x_range[0]), float(x_range[1])
    elif pairs:
        pad = 1.0 if nucleus_label == "¹H" else 10.0
        xmin = min(d for _, d in pairs) - pad
        xmax = max(d for _, d in pairs) + pad
        default_lo, default_hi = _DEFAULT_XRANGE.get(nucleus_label, (0.0, 12.0))
        xmin = min(xmin, default_lo)
        xmax = max(xmax, default_hi)
    else:
        xmin, xmax = _DEFAULT_XRANGE.get(nucleus_label, (0.0, 12.0))

    if xmin >= xmax:
        xmin, xmax = xmax - 1.0, xmax

    fig = go.Figure(
        layout=dict(
            xaxis=dict(
                title="Chemical shift δ (ppm)",
                range=[xmax, xmin] if descending else [xmin, xmax],
                showgrid=True,
                gridcolor=plot_chrome()["grid_color"],
            ),
            yaxis=dict(
                title="",
                showticklabels=False,
                showgrid=False,
                zeroline=False,
                range=[0.0, 1.2],
            ),
            template="plotly_white",
            showlegend=False,
            margin=dict(l=60, r=20, t=20, b=55),
            height=300,
            plot_bgcolor=plot_chrome()["plot_bgcolor"],
        )
    )

    if not pairs:
        return fig

    stick_x: List[Optional[float]] = []
    stick_y: List[Optional[float]] = []
    markers_x: List[float] = []
    markers_y: List[float] = []
    hover_labels: List[str] = []

    split = bool(h_couplings) and nucleus_label == "¹H"
    groups = equivalent_groups(pairs, atom_symbols, nucleus_label)
    members = [[i for i, _ in g] for g in groups]
    for k, group in enumerate(groups):
        delta = sum(d for _, d in group) / len(group)
        height = float(len(group))
        label = ", ".join(f"{atom_symbols[i]}{i + 1}" for i, _ in group)
        if split:
            lines = first_order_lines(
                members, h_couplings or {}, k, spectrometer_mhz=spectrometer_mhz
            )
        else:
            lines = [(0.0, 1.0)]
        for off, frac in lines:
            stick_x.extend([delta + off, delta + off, None])
            stick_y.extend([0.0, height * frac, None])
        markers_x.append(delta)
        markers_y.append(height * max(f for _, f in lines))
        hover_labels.append(label)
    fig.update_yaxes(range=[0.0, max(markers_y) * 1.25])

    fig.add_trace(
        go.Scatter(
            x=stick_x,
            y=stick_y,
            mode="lines",
            line=dict(color=PLOT_DATA_COLORS["teal"], width=2),
            name=f"{nucleus_label} (stick)",
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=markers_x,
            y=markers_y,
            mode="markers+text",
            text=hover_labels,
            textposition="top center",
            marker=dict(color=PLOT_DATA_COLORS["teal"], size=7),
            showlegend=False,
            customdata=[len(g) for g in groups],
            hovertemplate=(
                "%{text}<br>δ = %{x:.2f} ppm (vs. reference)"
                "<br>%{customdata} nucleus/nuclei<extra></extra>"
            ),
        )
    )
    if split:
        fig.add_annotation(
            text=f"First-order splitting at {spectrometer_mhz:g} MHz "
            "(zoom in to see the lines)",
            xref="paper",
            yref="paper",
            x=0.0,
            y=1.0,
            showarrow=False,
            font=dict(size=11),
            xanchor="left",
            yanchor="bottom",
        )
    return fig
