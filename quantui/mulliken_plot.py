"""Mulliken population bar chart (Analysis-tab Populations panel).

Accepts per-atom Mulliken charges and returns a Plotly figure. Mirrors the
role of :mod:`quantui.ir_plot` for IR — pure figure construction, no widget
dependency — so the populate path and unit tests can share one builder.
"""

from __future__ import annotations

from typing import List, Sequence

import plotly.graph_objects as go

from quantui.theme import PLOT_DATA_COLORS, plot_chrome


def plot_mulliken_charges(
    atom_symbols: Sequence[str],
    charges: Sequence[float],
    *,
    height: int = 320,
    scheme: str = "Mulliken",
) -> go.Figure:
    """Return a Plotly bar chart of partial charges (Mulliken by default).

    *scheme* only labels the y axis (``"Mulliken"`` or ``"NPA"``).

    Bars are coloured by sign (negative = more electron density / red-ish,
    positive = electron deficient / blue-ish) so students can read polarity
    at a glance. Atom labels are 1-based (``O1``, ``H2``, …), matching the
    Measurement panel and NMR table conventions.
    """
    labels: List[str] = [f"{sym}{i + 1}" for i, sym in enumerate(atom_symbols)]
    values = [float(c) for c in charges]
    colors = [
        PLOT_DATA_COLORS["blue"] if c >= 0 else PLOT_DATA_COLORS["red"] for c in values
    ]
    chrome = plot_chrome()

    fig = go.Figure(
        data=[
            go.Bar(
                x=labels,
                y=values,
                marker_color=colors,
                hovertemplate="%{x}: %{y:+.4f} e<extra></extra>",
            )
        ],
        layout=dict(
            xaxis=dict(title="Atom", showgrid=False),
            yaxis=dict(
                title=f"{scheme} charge (e)",
                zeroline=True,
                zerolinewidth=1.5,
                zerolinecolor=chrome["axis_line_color"],
                showgrid=True,
                gridcolor=chrome["grid_color"],
            ),
            template="plotly_white",
            showlegend=False,
            margin=dict(l=60, r=20, t=20, b=55),
            height=height,
            plot_bgcolor=chrome["plot_bgcolor"],
        ),
    )
    return fig
