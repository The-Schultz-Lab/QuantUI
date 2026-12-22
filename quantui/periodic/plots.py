"""Band-structure and DOS figures (Plotly), for the app and notebooks.

Energies are shown relative to a reference: the valence band maximum for an
insulator (so the gap starts at 0) and the Fermi level for a metal. Spin-up
and spin-down channels use two colours. Pure figure construction, no widgets,
like :mod:`quantui.ir_plot`.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import plotly.graph_objects as go

from quantui.theme import PLOT_DATA_COLORS, plot_chrome

from .analysis import DensityOfStates
from .results import BandStructure, PeriodicResult
from .structure import Crystal

DEFAULT_WINDOW_EV: Tuple[float, float] = (-12.0, 8.0)
_SPIN_COLORS = (PLOT_DATA_COLORS["blue"], PLOT_DATA_COLORS["red"])
_SPIN_NAMES = ("spin ↑", "spin ↓")


def energy_reference(result: PeriodicResult) -> Tuple[float, str]:
    """``(E_ref in eV, axis label)`` for *result*'s plots."""
    gap = result.band_gap
    if gap is not None and not gap.is_metal and gap.vbm_ev is not None:
        return gap.vbm_ev, "E − E<sub>VBM</sub> (eV)"
    if result.fermi_ev is not None:
        return result.fermi_ev, "E − E<sub>F</sub> (eV)"
    return 0.0, "E (eV)"


def _broken_x(x: List[float]) -> List[Optional[float]]:
    """Insert gaps where the path jumps (two consecutive k with the same x)."""
    out: List[Optional[float]] = []
    for i, v in enumerate(x):
        if i and abs(v - x[i - 1]) < 1e-12:
            out.append(None)
        out.append(v)
    return out


def _band_traces(
    bands: BandStructure, e_ref: float, *, show_legend: bool
) -> List[go.Scatter]:
    traces: List[go.Scatter] = []
    xs = bands.path.x
    xb = _broken_x(xs)
    for s, spin in enumerate(bands.eigenvalues):
        nbnd = min(len(k) for k in spin)
        color = _SPIN_COLORS[s % 2]
        for b in range(nbnd):
            ys: List[Optional[float]] = []
            j = 0
            for xv in xb:
                if xv is None:
                    ys.append(None)
                    continue
                ys.append(spin[j][b] - e_ref)
                j += 1
            traces.append(
                go.Scatter(
                    x=xb,
                    y=ys,
                    mode="lines",
                    line=dict(
                        color=color, width=1.6, dash="solid" if s == 0 else "dash"
                    ),
                    name=_SPIN_NAMES[s] if len(bands.eigenvalues) == 2 else "bands",
                    legendgroup=f"spin{s}",
                    showlegend=show_legend and b == 0 and len(bands.eigenvalues) == 2,
                    hovertemplate="%{y:.3f} eV<extra>band " + str(b + 1) + "</extra>",
                    connectgaps=False,
                )
            )
    return traces


def _dos_traces(
    dos: DensityOfStates, e_ref: float, *, show_legend: bool
) -> List[go.Scatter]:
    traces: List[go.Scatter] = []
    ys = [e - e_ref for e in dos.energies_ev]
    for s, curve in enumerate(dos.dos):
        sign = -1.0 if s == 1 else 1.0  # spin-down drawn to the left
        traces.append(
            go.Scatter(
                x=[sign * v for v in curve],
                y=ys,
                mode="lines",
                fill="tozerox",
                line=dict(color=_SPIN_COLORS[s % 2], width=1.4),
                name=_SPIN_NAMES[s] if dos.spin_polarized else "DOS",
                legendgroup=f"spin{s}",
                showlegend=show_legend and dos.spin_polarized,
                hovertemplate="%{y:.2f} eV: %{x:.3f} states/eV<extra></extra>",
            )
        )
    return traces


def plot_bands_dos(
    result: PeriodicResult,
    *,
    window_ev: Tuple[float, float] = DEFAULT_WINDOW_EV,
    height: int = 460,
) -> go.Figure:
    """Band structure (left) and DOS (right) on a shared energy axis.

    Draws whichever of the two the result has; raises ``ValueError`` when it
    has neither (an SCF-only run).
    """
    from plotly.subplots import make_subplots

    if result.bands is None and result.dos is None:
        raise ValueError("This result has no band structure or DOS to plot.")
    e_ref, ylabel = energy_reference(result)
    chrome = plot_chrome()
    both = result.bands is not None and result.dos is not None
    fig = make_subplots(
        rows=1,
        cols=2 if both else 1,
        shared_yaxes=True,
        column_widths=[0.72, 0.28] if both else None,
        horizontal_spacing=0.02,
    )
    col = 1
    if result.bands is not None:
        for tr in _band_traces(result.bands, e_ref, show_legend=True):
            fig.add_trace(tr, row=1, col=col)
        path = result.bands.path
        for xv in path.label_x[1:-1]:
            fig.add_vline(
                x=xv, line=dict(color=chrome["grid_color"], width=1), row=1, col=col
            )
        fig.update_xaxes(
            tickmode="array",
            tickvals=path.label_x,
            ticktext=path.labels,
            range=[path.x[0], path.x[-1]],
            showgrid=False,
            title_text="Wave vector",
            row=1,
            col=col,
        )
        col += 1
    if result.dos is not None:
        for tr in _dos_traces(result.dos, e_ref, show_legend=result.bands is None):
            fig.add_trace(tr, row=1, col=col)
        # Scale to the peaks inside the energy window: semicore d states
        # (Ga 3d at ≈ −15 eV) would otherwise flatten the valence DOS.
        lo, hi = window_ev
        peak = max(
            (
                v
                for curve in result.dos.dos
                for e, v in zip(result.dos.energies_ev, curve)
                if lo <= e - e_ref <= hi
            ),
            default=0.0,
        )
        x_range = None
        if peak > 0:
            left = -1.1 * peak if result.dos.spin_polarized else 0.0
            x_range = [left, 1.1 * peak]
        fig.update_xaxes(
            title_text="DOS (states/eV)",
            range=x_range,
            showgrid=False,
            zeroline=True,
            zerolinecolor=chrome["axis_line_color"],
            row=1,
            col=col,
        )
    if result.fermi_ev is not None and (result.is_metal or result.band_gap is None):
        for c in range(1, (2 if both else 1) + 1):
            label = (
                dict(annotation_text="E<sub>F</sub>", annotation_position="top left")
                if c == 1
                else {}
            )
            fig.add_hline(
                y=result.fermi_ev - e_ref,
                line=dict(color=PLOT_DATA_COLORS["grey"], width=1, dash="dot"),
                row=1,
                col=c,
                **label,
            )
    gap = result.band_gap
    if gap is not None and not gap.is_metal and gap.cbm_ev is not None:
        fig.add_hrect(
            y0=0.0,
            y1=gap.cbm_ev - e_ref,
            fillcolor=PLOT_DATA_COLORS["orange"],
            opacity=0.08,
            line_width=0,
        )
    fig.update_yaxes(
        title_text=ylabel,
        range=list(window_ev),
        showgrid=True,
        gridcolor=chrome["grid_color"],
        zeroline=False,
        row=1,
        col=1,
    )
    title = result.label or result.formula
    if gap is not None:
        title += (
            " — metal"
            if gap.is_metal
            else f" — {'direct' if gap.is_direct else 'indirect'} gap "
            f"{gap.gap_ev:.2f} eV ({result.method})"
        )
    fig.update_layout(
        template="plotly_white",
        title=dict(text=title, x=0.01, font=dict(size=14)),
        height=height,
        margin=dict(l=60, r=20, t=40, b=50),
        plot_bgcolor=chrome["plot_bgcolor"],
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1.0),
        hovermode="closest",
    )
    return fig


def _atom_color(symbol: str) -> str:
    try:
        from ase.data import atomic_numbers
        from ase.data.colors import jmol_colors

        r, g, b = (int(255 * c) for c in jmol_colors[atomic_numbers[symbol]])
        return f"rgb({r},{g},{b})"
    except Exception:  # noqa: BLE001 — colour is cosmetic
        return PLOT_DATA_COLORS["grey"]


def plot_crystal(crystal: Crystal, *, height: int = 360) -> go.Figure:
    """3D view of the unit cell: atoms as spheres, cell edges as lines.

    Atoms on a face, edge or corner are repeated on the opposite side so a
    cubic or fcc cell looks complete, as in a textbook drawing.
    """
    import itertools

    chrome = plot_chrome()
    a, b, c = crystal.cell
    corners = {}
    for i, j, k in itertools.product((0, 1), repeat=3):
        corners[(i, j, k)] = tuple(i * a[n] + j * b[n] + k * c[n] for n in range(3))
    ex: List[Optional[float]] = []
    ey: List[Optional[float]] = []
    ez: List[Optional[float]] = []
    for p0, p1 in itertools.combinations(corners, 2):
        if sum(abs(x - y) for x, y in zip(p0, p1)) == 1:  # cube edge
            for p in (corners[p0], corners[p1]):
                ex.append(p[0])
                ey.append(p[1])
                ez.append(p[2])
            ex.append(None)
            ey.append(None)
            ez.append(None)
    traces: List[go.Scatter3d] = [
        go.Scatter3d(
            x=ex,
            y=ey,
            z=ez,
            mode="lines",
            line=dict(color=chrome["axis_line_color"], width=3),
            hoverinfo="skip",
            showlegend=False,
        )
    ]
    tol = 1e-4
    by_el: dict = {}
    for sym, f in zip(crystal.symbols, crystal.scaled_positions()):
        wrapped = [x % 1.0 for x in f]
        f = (
            0.0 if abs(wrapped[0] - 1.0) < tol else wrapped[0],
            0.0 if abs(wrapped[1] - 1.0) < tol else wrapped[1],
            0.0 if abs(wrapped[2] - 1.0) < tol else wrapped[2],
        )
        shifts = [[0, 1] if abs(x) < tol else [0] for x in f]  # repeat boundary atoms
        for s in itertools.product(*shifts):
            g = [f[n] + s[n] for n in range(3)]
            pos = [g[0] * a[n] + g[1] * b[n] + g[2] * c[n] for n in range(3)]
            by_el.setdefault(sym, []).append(pos)
    for sym, pts in by_el.items():
        traces.append(
            go.Scatter3d(
                x=[p[0] for p in pts],
                y=[p[1] for p in pts],
                z=[p[2] for p in pts],
                mode="markers",
                marker=dict(
                    size=11,
                    color=_atom_color(sym),
                    line=dict(color="#333333", width=1),
                ),
                name=sym,
                hovertemplate=sym + " (%{x:.2f}, %{y:.2f}, %{z:.2f}) Å<extra></extra>",
            )
        )
    fig = go.Figure(data=traces)
    axis = dict(visible=False)
    fig.update_layout(
        scene=dict(
            xaxis=axis,
            yaxis=axis,
            zaxis=axis,
            aspectmode="data",
            camera=dict(eye=dict(x=1.7, y=0.9, z=0.7)),
        ),
        height=height,
        margin=dict(l=0, r=0, t=10, b=0),
        legend=dict(orientation="h", y=0.02),
        paper_bgcolor=chrome["plot_bgcolor"],
    )
    return fig
