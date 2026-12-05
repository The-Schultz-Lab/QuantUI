"""NMR chemical-shift stick spectrum (Analysis-tab NMR panel).

Mirrors :mod:`quantui.ir_plot` — pure Plotly figure construction with no widget
dependency so populate paths and unit tests share one builder.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import plotly.graph_objects as go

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
    return [
        (
            sum(d for _, d in group) / len(group),
            float(len(group)),
            ", ".join(f"{atom_symbols[i]}{i + 1}" for i, _ in group),
        )
        for group in groups
    ]


def plot_nmr_spectrum(
    shifts: Sequence[Tuple[int, float]],
    atom_symbols: Sequence[str],
    *,
    nucleus_label: str = "¹H",
    x_range: Optional[Tuple[float, float]] = None,
    descending: bool = True,
) -> go.Figure:
    """Return a stick Plotly figure for isotropic chemical shifts (δ, ppm).

    Args:
        shifts: ``(atom_index, δ ppm)`` pairs for one nucleus type.
        atom_symbols: Full molecule atom list (for peak labels).
        nucleus_label: Display label (``"¹H"`` or ``"¹³C"``).
        x_range: Optional fixed ``(xmin, xmax)`` in ppm.
        descending: Draw δ high → low, left to right (the NMR convention,
            default); ``False`` gives an ascending axis.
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
                gridcolor="#e5e7eb",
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
            plot_bgcolor="#fafafa",
        )
    )

    if not pairs:
        return fig

    stick_x: List[Optional[float]] = []
    stick_y: List[Optional[float]] = []
    markers_x: List[float] = []
    markers_y: List[float] = []
    hover_labels: List[str] = []

    for delta, height, label in group_equivalent_shifts(
        pairs, atom_symbols, nucleus_label
    ):
        stick_x.extend([delta, delta, None])
        stick_y.extend([0.0, height, None])
        markers_x.append(delta)
        markers_y.append(height)
        hover_labels.append(label)
    fig.update_yaxes(range=[0.0, max(markers_y) * 1.25])

    fig.add_trace(
        go.Scatter(
            x=stick_x,
            y=stick_y,
            mode="lines",
            line=dict(color="#0d9488", width=2),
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
            marker=dict(color="#0f766e", size=7),
            showlegend=False,
            hovertemplate=(
                "%{text}<br>δ = %{x:.2f} ppm (vs. reference)"
                "<br>%{y:.0f} nucleus/nuclei<extra></extra>"
            ),
        )
    )
    return fig
