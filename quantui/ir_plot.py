"""
IR spectrum visualization: stick chart and Lorentzian broadened lineshape.

Accepts vibrational frequencies (cm⁻¹) and IR intensities (km/mol)
from a frequency calculation and returns a Plotly Figure.

Typical usage::

    from quantui.ir_plot import plot_ir_spectrum
    fig = plot_ir_spectrum(result.frequencies_cm1, result.ir_intensities)
    fig = plot_ir_spectrum(freqs, intensities, mode="broadened", fwhm=30.0)

Broadened-mode normalization
----------------------------
The "broadened" Lorentzian kernel below is HEIGHT-normalized: each peak's
value at its own center equals the supplied intensity, exactly like the
stick plot, so switching FWHM only changes peak width, never peak height
— the usual convention for broadened stick spectra, and the one used
by :mod:`quantui.raman_plot` and the UV-Vis broadening in
app_visualization.py. This is deliberate, NOT a bug: it is not an
area-normalized spectral density, so the AREA under a broadened peak
scales with FWHM (∫ γ²/((x-x0)²+γ²) dx = πγ) even though the peak height
does not. A true physical spectral-density plot (area proportional to
the supplied intensity, independent of the chosen FWHM) would need an
area-normalized Lorentzian (dividing by πγ) and different y-axis units —
intentionally out of scope here, since the height-preserving convention
is what students and most external QM software display by default.

Line shapes, frequency scaling, transmittance
---------------------------------------------
``lineshape="gaussian"`` swaps the Lorentzian for a Gaussian with the SAME
FWHM and the same height normalization (:func:`line_profile`), so toggling
the shape changes only the wings: a Lorentzian's long tails carry more area
(π/2·FWHM vs √(π/(4 ln 2))·FWHM ≈ 1.064·FWHM for the Gaussian).

``scale_factor`` multiplies every harmonic frequency before plotting
(:func:`scale_frequencies`). Harmonic frequencies from HF/DFT are
systematically too high (anharmonicity, method error), so comparisons with
experiment use an empirical scale factor for the method/basis pair; the
NIST Computational Chemistry Comparison and Benchmark Database (CCCBDB,
https://cccbdb.nist.gov) lists precomputed vibrational scaling factors.
The default 1.0 plots the unscaled frequencies.

``yaxis_mode="transmittance"`` draws %T = 100·10^(−A), the way an FTIR
instrument shows a spectrum (bands hang down from 100 %). Computed
intensities are not absorbances (they lack concentration and path length),
so A is the intensity curve normalized so the strongest band reaches
A = 1 (10 %T): band *positions* and *relative* depths are meaningful, the
absolute %T is not. Overlapping bands add in absorbance, not in %T, so the
transform is applied to the summed curve (:func:`transmittance_percent`).
"""

from __future__ import annotations

from typing import List, Optional, Sequence, cast

import numpy as np
import plotly.graph_objects as go

from quantui.theme import PLOT_DATA_COLORS, plot_chrome

# x-axis range is low → high wavenumber; ``plot_ir_spectrum(descending=True)``
# flips it to the FTIR convention (high → low), which the app uses by default.
# This used to be the FIXED plot range/grid
# regardless of the actual data: a real water/STO-3G calculation has O-H
# stretches at 4486.7/4788.3 cm⁻¹, which used to be clipped off the right
# edge in stick mode (Plotly's xaxis.range) and never even entered the
# broadened kernel (evaluated only on this fixed grid) — computed modes
# silently invisible. ``_default_xrange``/``_grid_for_range`` below widen
# this default window to always cover every real (positive) frequency
# actually present, while leaving the familiar 400–4000 cm⁻¹ look
# untouched for the common case where every mode already falls inside it.
_DEFAULT_XRANGE = [400, 4000]


def _default_xrange(freqs_real: tuple) -> List[float]:
    """[xmin, xmax] covering 400–4000 cm⁻¹ AND every real frequency present.

    A fixed margin keeps a peak sitting exactly at the edge from being
    clipped by the axis border or cut off mid-lineshape in broadened mode.
    """
    if not freqs_real:
        return [float(_DEFAULT_XRANGE[0]), float(_DEFAULT_XRANGE[1])]
    # At least 100 cm⁻¹, or 4 % of the span: a 4788 cm⁻¹ stick 100 cm⁻¹ from
    # the edge of a 4500 cm⁻¹ axis still sat on the frame (UX-20).
    span = max(_DEFAULT_XRANGE[1], max(freqs_real)) - min(
        _DEFAULT_XRANGE[0], min(freqs_real)
    )
    margin = max(100.0, 0.04 * span)
    lo = min(_DEFAULT_XRANGE[0], min(freqs_real) - margin)
    hi = max(_DEFAULT_XRANGE[1], max(freqs_real) + margin)
    return [float(max(0.0, lo)), float(hi)]


def _grid_for_range(xrange: List[float]) -> np.ndarray:
    # numpy's stubs (as pinned: mypy~=1.10.0) resolve this call to `Any`
    # rather than `ndarray[Any, dtype[Any]]` for non-literal float bounds
    # — pyscf has no type stubs (ignore_missing_imports) for the same
    # underlying reason elsewhere in this codebase, and the fix there is
    # the same: an explicit cast documents the real, known return type
    # instead of silencing the check.
    return cast(np.ndarray, np.arange(xrange[0], xrange[1] + 1.0, 1.0))


#: Absorbance given to the strongest band in transmittance mode (10 %T).
TRANSMITTANCE_PEAK_ABSORBANCE = 1.0

LINESHAPES = ("lorentzian", "gaussian")


def scale_frequencies(frequencies: Sequence[float], factor: float) -> List[float]:
    """Each frequency multiplied by *factor* (an empirical scale factor).

    Imaginary modes (stored as negative numbers) are scaled too, so their
    sign — and the "≤ 0 is skipped" rule in the plot — is unchanged.
    """
    f = float(factor)
    if not np.isfinite(f) or f <= 0:
        raise ValueError("scale factor must be a positive number")
    return [float(v) * f for v in frequencies]


def line_profile(
    x: np.ndarray, center: float, fwhm: float, lineshape: str = "lorentzian"
) -> np.ndarray:
    """Unit-HEIGHT line profile: 1 at *center*, 0.5 at ±FWHM/2.

    ``"lorentzian"``: γ²/((x−x₀)²+γ²) with γ = FWHM/2.
    ``"gaussian"``: exp(−4 ln2 (x−x₀)²/FWHM²).
    """
    if fwhm <= 0:
        raise ValueError("fwhm must be positive")
    shape = str(lineshape).lower()
    if shape == "gaussian":
        return cast(
            np.ndarray, np.exp(-4.0 * np.log(2.0) * (x - center) ** 2 / fwhm**2)
        )
    if shape == "lorentzian":
        half = fwhm / 2.0
        return cast(np.ndarray, half**2 / ((x - center) ** 2 + half**2))
    raise ValueError(f"unknown lineshape {lineshape!r}; use one of {LINESHAPES}")


def broadened_spectrum(
    x: np.ndarray,
    centers: Sequence[float],
    heights: Sequence[float],
    fwhm: float,
    lineshape: str = "lorentzian",
) -> np.ndarray:
    """Sum of height-normalized profiles: peak *i* has height ``heights[i]``."""
    y: np.ndarray = np.zeros_like(np.asarray(x, dtype=float))
    for c, h in zip(centers, heights):
        y += float(h) * line_profile(x, float(c), fwhm, lineshape)
    return y


def transmittance_percent(
    absorbance_like: Sequence[float] | np.ndarray,
    peak_absorbance: float = TRANSMITTANCE_PEAK_ABSORBANCE,
) -> np.ndarray:
    """%T = 100·10^(−A), with A scaled so the largest value is *peak_absorbance*.

    All-zero input gives 100 %T everywhere.
    """
    a = np.asarray(absorbance_like, dtype=float)
    top = float(np.max(a)) if a.size else 0.0
    if top > 0:
        a = a * (peak_absorbance / top)
    return cast(np.ndarray, 100.0 * np.power(10.0, -np.clip(a, 0.0, None)))


def _peak_labels(
    frequencies: Sequence[float], labels: Optional[Sequence[Optional[str]]]
) -> Optional[List[str]]:
    """Hover suffix per plotted (positive-frequency) peak, or ``None``."""
    if labels is None or len(labels) != len(frequencies) or not any(labels):
        return None
    from quantui.symmetry import html_irrep

    return [
        f"<br>Symmetry: {html_irrep(lbl)}" if lbl else ""
        for f, lbl in zip(frequencies, labels)
        if f > 0
    ]


def plot_ir_spectrum(
    frequencies: List[float],
    intensities: List[float],
    *,
    fwhm: float = 20.0,
    mode: str = "stick",
    yaxis_title: str = "IR Intensity (km/mol)",
    descending: bool = False,
    labels: Optional[Sequence[Optional[str]]] = None,
    scale_factor: float = 1.0,
    lineshape: str = "lorentzian",
    yaxis_mode: str = "intensity",
    color: str = PLOT_DATA_COLORS["blue"],
) -> go.Figure:
    """Return a Plotly figure for the IR absorption spectrum.

    Args:
        frequencies: Vibrational frequencies in cm⁻¹ (harmonic, unscaled).
            Values ≤ 0 (imaginary / translation / rotation) are silently skipped.
        intensities: IR intensities in km/mol, same length as *frequencies*.
        fwhm: Full width at half maximum of each band in cm⁻¹.
            Only used when ``mode="broadened"``. Default: 20.
        mode: Display mode.
            ``"stick"`` — vertical bars at each active frequency.
            ``"broadened"`` — line-shape convolution of all peaks.
        descending: Draw the wavenumber axis high → low (4000 → 400 cm⁻¹),
            the FTIR convention. Default ``False`` (low → high).
        labels: Optional symmetry label per mode, aligned with
            *frequencies* (``None`` entries allowed); shown in the stick
            hover.
        scale_factor: Empirical frequency scale factor applied before
            plotting (1.0 = unscaled). Shown in the x-axis title when it is
            not 1, and always recorded in ``fig.layout.meta``.
        lineshape: ``"lorentzian"`` (default) or ``"gaussian"``, same FWHM
            and height normalization (see the module docstring).
        yaxis_mode: ``"intensity"`` (default, km/mol) or
            ``"transmittance"`` (%T, bands pointing down).
        color: Line, stick and marker colour. The app passes the theme's
            info accent so the spectrum reads on every palette (UX-20); the
            default is a mid-tone blue that keeps 3:1 on light and dark
            backgrounds (UX-32).

    Returns:
        :class:`plotly.graph_objects.Figure` ready for display or wrapping
        in a :class:`~plotly.graph_objects.FigureWidget`.
    """
    scaled = scale_frequencies(frequencies, scale_factor)
    is_scaled = abs(float(scale_factor) - 1.0) > 1e-12
    transmittance = str(yaxis_mode).lower() == "transmittance"
    real_pairs = [(f, i) for f, i in zip(scaled, intensities) if f > 0]
    unscaled_real = [f for f in frequencies if f > 0]
    sym = _peak_labels(frequencies, labels)
    freqs_real_for_range = tuple(f for f, _ in real_pairs)
    xrange = _default_xrange(freqs_real_for_range)

    x_title = "Wavenumber (cm⁻¹)"
    if is_scaled:
        x_title = f"Wavenumber (cm⁻¹, scaled × {float(scale_factor):.4g})"
    if transmittance:
        yaxis = dict(
            title="Transmittance (%)",
            range=[0, 105],
            showgrid=True,
            gridcolor=plot_chrome()["grid_color"],
        )
    else:
        yaxis = dict(
            title=yaxis_title,
            rangemode="tozero",
            showgrid=True,
            gridcolor=plot_chrome()["grid_color"],
        )
    _base_layout = dict(
        xaxis=dict(
            title=x_title,
            range=xrange[::-1] if descending else xrange,
            showgrid=True,
            gridcolor=plot_chrome()["grid_color"],
        ),
        yaxis=yaxis,
        template="plotly_white",
        showlegend=False,
        margin=dict(l=60, r=20, t=20, b=55),
        height=300,
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        # Provenance travels with the figure into the HTML export.
        meta=dict(
            frequency_scale_factor=float(scale_factor),
            lineshape=str(lineshape).lower(),
            yaxis_mode="transmittance" if transmittance else "intensity",
        ),
    )

    fig = go.Figure(layout=_base_layout)

    if not real_pairs:
        return fig

    freqs_real, ints_real = zip(*real_pairs)

    if mode == "broadened":
        _xgrid = _grid_for_range(xrange)
        y_broad = broadened_spectrum(_xgrid, freqs_real, ints_real, fwhm, lineshape)
        if transmittance:
            y_plot = transmittance_percent(y_broad)
            hover = "%{x:.0f} cm⁻¹ | %{y:.1f} %T<extra></extra>"
        else:
            y_plot = y_broad
            hover = "%{x:.0f} cm⁻¹ | %{y:.2f} km/mol<extra></extra>"
        fig.add_trace(
            go.Scatter(
                x=_xgrid,
                y=y_plot,
                mode="lines",
                line=dict(color=color, width=1.5),
                name="IR (broadened)",
                hovertemplate=hover,
            )
        )
    else:  # stick
        if transmittance:
            tips = [float(t) for t in transmittance_percent(ints_real)]
            base = 100.0
        else:
            tips = [float(i) for i in ints_real]
            base = 0.0
        x_stick: List[Optional[float]] = []
        y_stick: List[Optional[float]] = []
        for nu, tip in zip(freqs_real, tips):
            x_stick.extend([nu, nu, None])
            y_stick.extend([base, tip, None])

        fig.add_trace(
            go.Scatter(
                x=x_stick,
                y=y_stick,
                mode="lines",
                line=dict(color=color, width=2),
                name="IR (stick)",
                hoverinfo="skip",
            )
        )
        # Hover suffix: symmetry label and, when scaled, the harmonic value.
        extra: Optional[List[str]] = None
        if sym is not None or is_scaled:
            extra = []
            for k, f_unscaled in enumerate(unscaled_real):
                part = sym[k] if sym is not None else ""
                if is_scaled:
                    part += f"<br>Unscaled: {f_unscaled:.1f} cm⁻¹"
                extra.append(part)
        y_label = (
            "Transmittance: %{y:.1f} %"
            if transmittance
            else "Intensity: %{y:.2f} km/mol"
        )
        # Marker dots at each stick tip — matches the UV-Vis spectrum
        # affordance and gives users a hover-target that surfaces the
        # exact frequency / intensity for each mode.
        fig.add_trace(
            go.Scatter(
                x=list(freqs_real),
                y=tips,
                mode="markers",
                marker=dict(color=color, size=6),
                name="IR (peaks)",
                showlegend=False,
                customdata=extra,
                hovertemplate=(
                    "Wavenumber: %{x:.1f} cm⁻¹<br>"
                    + y_label
                    + ("%{customdata}" if extra else "")
                    + "<extra></extra>"
                ),
            )
        )

    return fig
