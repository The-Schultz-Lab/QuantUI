"""Overlay one kind of spectrum from several saved results on one figure.

Kinds: IR, Raman, UV-Vis and NMR (¹H, ¹³C). Each saved result contributes
one series (peak positions and heights read from its ``result.json``
``spectra`` block); the figure draws every series in its own colour with a
legend entry naming formula, method and basis.

The line shapes are the ones the Analysis panels use, from the same
functions: :func:`quantui.ir_plot.broadened_spectrum` (height-normalized
Lorentzian: each band peaks at its stick height, so FWHM changes width, not
height — see :mod:`quantui.ir_plot`) for every kind, the IR/Raman x-range
rules of :mod:`quantui.ir_plot`, the UV-Vis window of
:func:`quantui.app_visualization.uv_default_range`, and the merging of
equivalent nuclei of :func:`quantui.nmr_plot.group_equivalent_shifts`.

*normalize* divides each series by its own maximum (stick or broadened), so
band positions and relative intensities can be compared between molecules
of very different absolute intensity. Pure figure construction; nothing is
saved.
"""

from __future__ import annotations

import html
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import plotly.graph_objects as go

from quantui import theme as _theme

#: Most results drawn on one overlay.
MAX_SERIES = 6
MIN_SERIES = 2


@dataclass(frozen=True)
class KindInfo:
    title: str
    x_title: str
    y_title: str
    fwhm_default: float
    fwhm_unit: str
    descending: bool


KINDS: Dict[str, KindInfo] = {
    "ir": KindInfo(
        "IR", "Wavenumber (cm⁻¹)", "IR intensity (km/mol)", 20.0, "cm⁻¹", True
    ),
    "raman": KindInfo(
        "Raman", "Raman shift (cm⁻¹)", "Raman activity (Å⁴/amu)", 20.0, "cm⁻¹", False
    ),
    "uv_vis": KindInfo(
        "UV-Vis", "Wavelength (nm)", "Oscillator strength", 20.0, "nm", False
    ),
    "nmr_1h": KindInfo("¹H NMR", "Chemical shift δ (ppm)", "Nuclei", 0.02, "ppm", True),
    "nmr_13c": KindInfo(
        "¹³C NMR", "Chemical shift δ (ppm)", "Nuclei", 1.0, "ppm", True
    ),
}

_NMR_NUCLEUS = {"nmr_1h": ("H", "¹H"), "nmr_13c": ("C", "¹³C")}
_NMR_DEFAULT_RANGE = {"nmr_1h": (0.0, 12.0), "nmr_13c": (0.0, 220.0)}


@dataclass
class SpectrumSeries:
    """One result's peaks for one kind of spectrum."""

    label: str
    positions: List[float]
    heights: List[float]
    peak_labels: List[str] = field(default_factory=list)


def _floats(values: Any) -> List[float]:
    out = []
    for v in values or []:
        try:
            out.append(float(v))
        except (TypeError, ValueError):
            out.append(float("nan"))
    return out


def _peaks(data: Mapping[str, Any], kind: str) -> Optional[Tuple[list, list, list]]:
    """``(positions, heights, peak_labels)`` for *kind*, or None if absent."""
    spectra = data.get("spectra") or {}
    if kind in ("ir", "raman"):
        ir = spectra.get("ir") or {}
        freqs = _floats(ir.get("frequencies_cm1"))
        key = "ir_intensities" if kind == "ir" else "raman_activities"
        ints = _floats(ir.get(key))
        if not freqs or len(ints) != len(freqs):
            return None
        pairs = [(f, i) for f, i in zip(freqs, ints) if f > 0 and np.isfinite(i)]
        if not pairs:
            return None
        return [p[0] for p in pairs], [max(p[1], 0.0) for p in pairs], []
    if kind == "uv_vis":
        uv = spectra.get("uv_vis") or {}
        osc = _floats(uv.get("oscillator_strengths"))
        wl = _floats(uv.get("wavelengths_nm"))
        if not wl:
            from quantui.app_visualization import _EV_NM

            wl = [
                _EV_NM / e if e > 0 else 0.0
                for e in _floats(uv.get("excitation_energies_ev"))
            ]
        if not osc or len(wl) != len(osc):
            return None
        pairs = sorted(
            (w, max(f, 0.0)) for w, f in zip(wl, osc) if w > 0 and np.isfinite(f)
        )
        if not pairs:
            return None
        return [p[0] for p in pairs], [p[1] for p in pairs], []
    if kind in _NMR_NUCLEUS:
        nmr = spectra.get("nmr") or {}
        symbols = [str(s) for s in nmr.get("atom_symbols") or []]
        raw = nmr.get("chemical_shifts_ppm") or {}
        element, label = _NMR_NUCLEUS[kind]
        shifts = []
        for k, v in raw.items():
            try:
                i, d = int(k), float(v)
            except (TypeError, ValueError):
                continue
            if 0 <= i < len(symbols) and symbols[i] == element:
                shifts.append((i, d))
        if not shifts:
            return None
        from quantui.nmr_plot import group_equivalent_shifts

        groups = group_equivalent_shifts(shifts, symbols, label)
        return [g[0] for g in groups], [g[1] for g in groups], [g[2] for g in groups]
    raise ValueError(f"unknown spectrum kind {kind!r}; use one of {sorted(KINDS)}")


def available_kinds(data: Mapping[str, Any]) -> List[str]:
    """Spectrum kinds a saved result has, in :data:`KINDS` order."""
    return [k for k in KINDS if _peaks(data, k) is not None]


def result_label(data: Mapping[str, Any]) -> str:
    """``"H2O B3LYP/6-31G*"`` for a saved result."""
    return (
        f"{data.get('formula') or '?'} {data.get('method') or '?'}/"
        f"{data.get('basis') or '?'}"
    )


def unique_labels(datas: Sequence[Mapping[str, Any]]) -> List[str]:
    """One legend label per result; repeats get their timestamp appended."""
    base = [result_label(d) for d in datas]
    out = []
    for lbl, d in zip(base, datas):
        if base.count(lbl) > 1:
            lbl = f"{lbl} ({d.get('timestamp') or '?'})"
        out.append(lbl)
    return out


def series_from_saved(
    datas: Sequence[Mapping[str, Any]], kind: str
) -> Tuple[List[SpectrumSeries], List[str]]:
    """Series for every result that has *kind*; and the labels of those without."""
    if kind not in KINDS:
        raise ValueError(f"unknown spectrum kind {kind!r}")
    labels = unique_labels(datas)
    series: List[SpectrumSeries] = []
    missing: List[str] = []
    for lbl, d in zip(labels, datas):
        peaks = _peaks(d, kind)
        if peaks is None:
            missing.append(lbl)
        else:
            series.append(SpectrumSeries(lbl, *peaks))
    return series, missing


# ── Figure ──────────────────────────────────────────────────────────────────


def _x_range(kind: str, series: Sequence[SpectrumSeries], fwhm: float) -> List[float]:
    allx = [x for s in series for x in s.positions]
    if kind in ("ir", "raman"):
        from quantui.ir_plot import _default_xrange

        return _default_xrange(tuple(x for x in allx if x > 0))
    if kind == "uv_vis":
        from quantui.app_visualization import uv_default_range

        lo, hi = uv_default_range(allx, max(float(fwhm), 1.0) / 2.0)
        return [float(lo), float(hi)]
    lo_d, hi_d = _NMR_DEFAULT_RANGE[kind]
    pad = 1.0 if kind == "nmr_1h" else 10.0
    if not allx:
        return [lo_d, hi_d]
    return [min(lo_d, min(allx) - pad), max(hi_d, max(allx) + pad)]


def _grid(kind: str, xr: Sequence[float]) -> np.ndarray:
    if kind in ("ir", "raman"):
        from quantui.ir_plot import _grid_for_range

        return _grid_for_range(list(xr))
    if kind == "uv_vis":
        n = max(600, int((xr[1] - xr[0]) * 2.0))
    else:
        n = 4000
    grid: np.ndarray = np.linspace(xr[0], xr[1], n)
    return grid


def broadened_series(
    s: SpectrumSeries, grid: np.ndarray, fwhm: float, normalize: bool
) -> np.ndarray:
    """The series on *grid* with the shared height-normalized Lorentzian."""
    from quantui.ir_plot import broadened_spectrum

    y = broadened_spectrum(grid, s.positions, s.heights, float(fwhm), "lorentzian")
    top = float(np.max(y)) if y.size else 0.0
    if normalize and top > 0:
        y = y / top
    return y


def stick_heights(s: SpectrumSeries, normalize: bool) -> List[float]:
    top = max(s.heights) if s.heights else 0.0
    if normalize and top > 0:
        return [h / top for h in s.heights]
    return list(s.heights)


def build_overlay_figure(
    series: Sequence[SpectrumSeries],
    kind: str,
    *,
    mode: str = "stick",
    fwhm: Optional[float] = None,
    normalize: bool = False,
    colors: Sequence[str] = (),
) -> go.Figure:
    """One Plotly figure with every series of *kind*.

    *mode* ``"stick"`` or ``"broadened"``; *fwhm* in the kind's own unit
    (:attr:`KindInfo.fwhm_unit`, default :attr:`KindInfo.fwhm_default`);
    *colors* one per series (cycled).
    """
    if kind not in KINDS:
        raise ValueError(f"unknown spectrum kind {kind!r}")
    info = KINDS[kind]
    width = float(fwhm) if fwhm is not None else info.fwhm_default
    if width <= 0:
        raise ValueError("FWHM must be positive")
    broadened = str(mode).lower() == "broadened"
    xr = _x_range(kind, series, width)
    palette = list(colors) or [_theme.ACCENT_INFO]
    y_title = "Normalized (each to its maximum)" if normalize else info.y_title
    fig = go.Figure(
        layout=dict(
            xaxis=dict(
                title=info.x_title,
                range=xr[::-1] if info.descending else xr,
                showgrid=True,
            ),
            yaxis=dict(title=y_title, rangemode="tozero", showgrid=True),
            template="plotly_white",
            showlegend=True,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0.0),
            margin=dict(l=60, r=20, t=50, b=55),
            height=360,
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            meta=dict(
                kind=kind,
                mode="broadened" if broadened else "stick",
                fwhm=width,
                fwhm_unit=info.fwhm_unit,
                normalized=bool(normalize),
            ),
        )
    )
    grid = _grid(kind, xr) if broadened else None
    unit = info.fwhm_unit
    for k, s in enumerate(series):
        color = palette[k % len(palette)]
        name = s.label
        if broadened and grid is not None:
            y = broadened_series(s, grid, width, normalize)
            fig.add_trace(
                go.Scatter(
                    x=grid.tolist(),
                    y=[float(v) for v in y],
                    mode="lines",
                    line=dict(color=color, width=2),
                    name=name,
                    hovertemplate=(
                        f"{html.escape(name)}<br>%{{x:.2f}} {unit} | %{{y:.3g}}"
                        "<extra></extra>"
                    ),
                )
            )
            continue
        tips = stick_heights(s, normalize)
        xs: List[Optional[float]] = []
        ys: List[Optional[float]] = []
        for x, t in zip(s.positions, tips):
            xs.extend([x, x, None])
            ys.extend([0.0, t, None])
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="lines",
                line=dict(color=color, width=2),
                name=name,
                legendgroup=f"s{k}",
                hoverinfo="skip",
            )
        )
        extra = (
            [f"<br>{html.escape(p)}" for p in s.peak_labels] if s.peak_labels else None
        )
        fig.add_trace(
            go.Scatter(
                x=list(s.positions),
                y=tips,
                mode="markers",
                marker=dict(color=color, size=6),
                name=f"{name} (peaks)",
                legendgroup=f"s{k}",
                showlegend=False,
                customdata=extra,
                hovertemplate=(
                    f"{html.escape(name)}<br>%{{x:.2f}} {unit} | %{{y:.3g}}"
                    + ("%{customdata}" if extra else "")
                    + "<extra></extra>"
                ),
            )
        )
    return fig


def overlay_csv(fig: go.Figure, *, title: str = "") -> str:
    """Per-series ``x,y`` sections of an overlay figure (peak markers only
    in stick mode, the curve in broadened mode)."""
    lines: List[str] = [f"# {title}"] if title else []
    meta = dict(getattr(fig.layout, "meta", None) or {})
    if meta:
        lines.append(
            "# mode={mode}, fwhm={fwhm:g} {fwhm_unit}, normalized={normalized}".format(
                **{
                    **{"mode": "", "fwhm": 0.0, "fwhm_unit": "", "normalized": False},
                    **meta,
                }
            )
        )
    stick = meta.get("mode") == "stick"
    for trace in fig.data:
        name = str(getattr(trace, "name", "") or "series")
        if stick and getattr(trace, "mode", "") != "markers":
            continue
        if stick and name.endswith(" (peaks)"):
            name = name[: -len(" (peaks)")]
        lines.append("")
        lines.append(f"# {name}")
        lines.append("x,y")
        for x, y in zip(trace.x or (), trace.y or ()):
            if x is None or y is None:
                continue
            lines.append(f"{x},{y}")
    return "\n".join(lines) + "\n"
