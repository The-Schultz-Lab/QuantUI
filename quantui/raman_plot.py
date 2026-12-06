"""
Raman spectrum visualization: stick chart and Lorentzian broadened lineshape.

Accepts vibrational frequencies (cm⁻¹) and Raman activities (Å⁴/amu)
from a frequency calculation and returns a Plotly Figure.

Typical usage::

    from quantui.raman_plot import plot_raman_spectrum
    fig = plot_raman_spectrum(result.frequencies_cm1, result.raman_activities)

See ir_plot.py's module docstring: the
broadened-mode Lorentzian here is the same height-normalized convention
(peak height = supplied activity, area scales with FWHM), deliberately,
not a bug.
"""

from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np
import plotly.graph_objects as go

from quantui.ir_plot import _default_xrange, _grid_for_range, _peak_labels
from quantui.theme import PLOT_DATA_COLORS, plot_chrome


def plot_raman_spectrum(
    frequencies: List[float],
    activities: List[float],
    *,
    fwhm: float = 20.0,
    mode: str = "stick",
    yaxis_title: str = "Raman Activity (Å⁴/amu)",
    labels: Optional[Sequence[Optional[str]]] = None,
    descending: bool = False,
) -> go.Figure:
    """Return a Plotly figure for the Raman scattering spectrum.

    *labels* (optional, aligned with *frequencies*) adds each mode's
    symmetry to the stick hover, and *descending* draws the axis high → low,
    both as in :func:`~quantui.ir_plot.plot_ir_spectrum`.
    """
    real_pairs = [(f, a) for f, a in zip(frequencies, activities) if f > 0]
    sym = _peak_labels(frequencies, labels)
    # See ir_plot.py: the x-range must cover
    # every real (positive) frequency present, not just the fixed
    # 400-4000 cm⁻¹ default, or a real high-frequency mode (O-H stretches
    # routinely sit above 4000 cm⁻¹) is silently clipped off the plot.
    xrange = _default_xrange(tuple(f for f, _ in real_pairs))

    _base_layout = dict(
        xaxis=dict(
            title="Wavenumber (cm⁻¹)",
            range=xrange[::-1] if descending else xrange,
            showgrid=True,
            gridcolor=plot_chrome()["grid_color"],
        ),
        yaxis=dict(
            title=yaxis_title,
            rangemode="tozero",
            showgrid=True,
            gridcolor=plot_chrome()["grid_color"],
        ),
        template="plotly_white",
        showlegend=False,
        margin=dict(l=60, r=20, t=20, b=55),
        height=300,
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )

    fig = go.Figure(layout=_base_layout)

    if not real_pairs:
        return fig

    freqs_real, acts_real = zip(*real_pairs)

    if mode == "broadened":
        _xgrid = _grid_for_range(xrange)
        half_gamma = fwhm / 2.0
        y_broad = np.zeros_like(_xgrid)
        for nu0, act in zip(freqs_real, acts_real):
            y_broad += act * half_gamma**2 / ((_xgrid - nu0) ** 2 + half_gamma**2)

        fig.add_trace(
            go.Scatter(
                x=_xgrid,
                y=y_broad,
                mode="lines",
                line=dict(color=PLOT_DATA_COLORS["green"], width=1.5),
                name="Raman (broadened)",
                hovertemplate="%{x:.0f} cm⁻¹ | %{y:.2f} Å⁴/amu<extra></extra>",
            )
        )
    else:
        x_stick: List[Optional[float]] = []
        y_stick: List[Optional[float]] = []
        for nu, act in zip(freqs_real, acts_real):
            x_stick.extend([nu, nu, None])
            y_stick.extend([0.0, act, None])

        fig.add_trace(
            go.Scatter(
                x=x_stick,
                y=y_stick,
                mode="lines",
                line=dict(color=PLOT_DATA_COLORS["green"], width=2),
                name="Raman (stick)",
                hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=list(freqs_real),
                y=list(acts_real),
                mode="markers",
                marker=dict(color=PLOT_DATA_COLORS["green"], size=6),
                name="Raman (peaks)",
                showlegend=False,
                customdata=sym,
                hovertemplate=(
                    "Wavenumber: %{x:.1f} cm⁻¹"
                    "<br>Activity: %{y:.2f} Å⁴/amu"
                    + ("%{customdata}" if sym else "")
                    + "<extra></extra>"
                ),
            )
        )

    return fig
