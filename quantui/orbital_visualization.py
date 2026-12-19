"""
Orbital energy-level diagram and cube-file isosurface visualization.

Two capabilities, each with progressively heavier dependencies:

1. **Orbital energy diagram** (matplotlib only) — works everywhere.
   Draws a horizontal‐line energy‐level diagram with HOMO/LUMO labels,
   colour-coded by occupation.  Input is a NumPy array of MO energies
   (from ``results.npz`` or a live ``SessionResult``).

2. **Cube-file isosurface** (plotly + engine-native cube generation).
   Generates a volumetric cube file for a selected MO, then renders an
   isosurface in 3-D using ``plotly.graph_objects.Isosurface``. PySCF and
   PyFock results each use their own basis evaluator.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from html import escape as _html_escape
from pathlib import Path
from typing import Any, List, Optional, Tuple

import numpy as np

from quantui import theme as _theme
from quantui.viz_assets import script_json as _script_json

logger = logging.getLogger(__name__)

# Energy-level diagram colours: mid-tones that keep 3:1 on light and dark
# plot backgrounds (UX-32; the old #2171b5 was 2.85:1 on Dark and the grey
# virtual levels 1.7:1 on Bright).
_C_OCC = _theme.PLOT_DATA_COLORS["blue"]
_C_LUMO = _theme.PLOT_DATA_COLORS["orange"]
_C_VIRT = _theme.PLOT_DATA_COLORS["grey"]
# Chrome defaults for figures built outside the app (the app re-themes).
_CHROME = _theme.plot_chrome()

# Conversion factor — PySCF stores MO energies in Hartree
HARTREE_TO_EV: float = 27.211386245988
BOHR_PER_ANGSTROM: float = 1.8897261254578281

# Light-weight chemistry tables for drawing atom/bond overlays on cube plots.
_COVALENT_RADII_ANGSTROM = {
    1: 0.31,
    5: 0.84,
    6: 0.76,
    7: 0.71,
    8: 0.66,
    9: 0.57,
    14: 1.11,
    15: 1.07,
    16: 1.05,
    17: 1.02,
    35: 1.20,
    53: 1.39,
}
_CPK_COLORS = {
    1: "#f8fafc",  # H
    5: "#f59e0b",  # B
    6: "#374151",  # C
    7: "#2563eb",  # N
    8: "#dc2626",  # O
    9: "#22c55e",  # F
    14: "#f59e0b",  # Si
    15: "#f97316",  # P
    16: "#facc15",  # S
    17: "#16a34a",  # Cl
    35: "#b45309",  # Br
    53: "#7c3aed",  # I
}
_ATOMIC_SYMBOLS = {
    1: "H",
    5: "B",
    6: "C",
    7: "N",
    8: "O",
    9: "F",
    14: "Si",
    15: "P",
    16: "S",
    17: "Cl",
    35: "Br",
    53: "I",
}


# ============================================================================
# Data container
# ============================================================================


@dataclass
class OrbitalInfo:
    """Lightweight container extracted from a PySCF results file."""

    mo_energies_ev: np.ndarray  # shape (n_mo,)
    n_occupied: int
    homo_energy_ev: float
    lumo_energy_ev: float
    homo_lumo_gap_ev: float
    formula: str  # for chart title
    # Optional symmetry labels, one per MO ("1a1", "1b1", "1πg"), and the
    # caption naming their group (quantui.symmetry.label_mo_irreps).
    irreps: Optional[List[str]] = None
    irrep_caption: Optional[str] = None
    # Unrestricted (UHF/UKS) results: ``mo_energies_ev`` / ``n_occupied``
    # describe the alpha channel and these the beta channel. HOMO/LUMO/gap
    # are then the frontier values over BOTH channels:
    # max(HOMO_a, HOMO_b), min(LUMO_a, LUMO_b) (audit VIZ-4).
    mo_energies_beta_ev: Optional[np.ndarray] = None
    n_occupied_beta: Optional[int] = None

    @property
    def unrestricted(self) -> bool:
        return _is_unrestricted(self)

    @property
    def n_virtual(self) -> int:
        return len(self.mo_energies_ev) - self.n_occupied


def _is_unrestricted(info: Any) -> bool:
    """True when ``info`` carries a beta channel (duck-typed: callers and
    tests may pass a plain namespace with only the restricted fields)."""
    return (
        getattr(info, "mo_energies_beta_ev", None) is not None
        and getattr(info, "n_occupied_beta", None) is not None
    )


def load_orbital_info(
    results_path: Path,
    *,
    formula: str = "",
    mo_occ: Optional[np.ndarray] = None,
) -> OrbitalInfo:
    """
    Load orbital energies from a ``results.npz`` file.

    Parameters
    ----------
    results_path : Path
        Path to the ``.npz`` file saved by the PySCF calculation script.
        Must contain at least ``mo_energy``; optionally ``mo_occ``.
    formula : str
        Molecule formula (used in chart title).  If empty, uses the
        stem of *results_path*.
    mo_occ : ndarray, optional
        Occupation numbers.  If *None*, they are read from the file or
        inferred by assuming all orbitals with energy below the midpoint
        between the two lowest-energy unoccupied orbitals are filled.

    Returns
    -------
    OrbitalInfo
    """
    data = np.load(results_path, allow_pickle=False)
    mo_energy_ha: np.ndarray = np.asarray(data["mo_energy"])

    # Determine occupation
    if mo_occ is not None:
        occ = np.asarray(mo_occ)
    elif "mo_occ" in data:
        occ = np.asarray(data["mo_occ"])
    else:
        # Fallback: assume orbitals with energy < 0 are occupied
        occ = (mo_energy_ha < 0).astype(float)

    # UHF (2, n_mo) is handled per spin channel by orbital_info_from_arrays.
    return orbital_info_from_arrays(
        mo_energy_ha, occ, formula=formula or results_path.stem
    )


def orbital_info_from_arrays(
    mo_energy: np.ndarray,
    mo_occ: np.ndarray,
    formula: str = "",
) -> OrbitalInfo:
    """
    Build an :class:`OrbitalInfo` directly from NumPy arrays.

    Useful when working with a live ``SessionResult`` where the data is
    already in memory (no ``.npz`` on disk).
    """
    mo_energy = np.asarray(mo_energy, dtype=float)
    mo_occ = np.asarray(mo_occ, dtype=float)

    beta_ev: Optional[np.ndarray] = None
    n_occ_b: Optional[int] = None
    if mo_energy.ndim == 2:
        # UHF/UKS: alpha in the primary fields, beta alongside (audit VIZ-4).
        occ_b = mo_occ[1] if mo_occ.ndim == 2 else mo_occ
        # One-electron systems: PySCF's empty beta orbitals just duplicate
        # alpha (zero two-electron potential), so show alpha alone
        # (see session_calc.frontier_orbital_energies).
        if float(mo_occ.sum() if mo_occ.ndim == 2 else 2 * mo_occ.sum()) > 1.0 + 1e-8:
            beta_ev = mo_energy[1] * HARTREE_TO_EV
            n_occ_b = int((occ_b > 0).sum())
        mo_energy = mo_energy[0]
    if mo_occ.ndim == 2:
        mo_occ = mo_occ[0]

    mo_ev = mo_energy * HARTREE_TO_EV
    n_occ = int((mo_occ > 0).sum())

    if n_occ == 0 or n_occ >= len(mo_ev):
        raise ValueError(
            f"Cannot determine HOMO/LUMO: n_occupied={n_occ}, n_total={len(mo_ev)}"
        )

    homo = float(mo_ev[n_occ - 1])
    lumo = float(mo_ev[n_occ])
    if beta_ev is not None and n_occ_b is not None:
        if n_occ_b > 0:
            homo = max(homo, float(beta_ev[n_occ_b - 1]))
        if n_occ_b < len(beta_ev):
            lumo = min(lumo, float(beta_ev[n_occ_b]))

    return OrbitalInfo(
        mo_energies_ev=mo_ev,
        n_occupied=n_occ,
        homo_energy_ev=homo,
        lumo_energy_ev=lumo,
        homo_lumo_gap_ev=lumo - homo,
        formula=formula,
        mo_energies_beta_ev=beta_ev,
        n_occupied_beta=n_occ_b,
    )


# ============================================================================
# Matplotlib energy-level diagram
# ============================================================================


def plot_orbital_diagram(
    info: OrbitalInfo,
    *,
    max_orbitals: int = 20,
    figsize: Tuple[float, float] = (6, 8),
    title: Optional[str] = None,
):
    """
    Draw a horizontal-line orbital energy-level diagram using matplotlib.

    Occupied orbitals are drawn in blue, virtual in grey.  HOMO and LUMO
    are highlighted and labelled.  An arrow annotates the gap.

    Parameters
    ----------
    info : OrbitalInfo
        Orbital data to plot.
    max_orbitals : int
        Show at most this many orbitals centred on the HOMO–LUMO region.
        Keeps the diagram readable for large basis sets.
    figsize : tuple
        Matplotlib figure size ``(width, height)`` in inches.
    title : str, optional
        Custom title; defaults to ``"Orbital Energy Levels — {formula}"``.

    Returns
    -------
    matplotlib.figure.Figure
    """
    import matplotlib.patches as mpatches
    from matplotlib.figure import Figure

    energies = info.mo_energies_ev
    n_occ = info.n_occupied
    n_total = len(energies)

    # Window around HOMO/LUMO
    half = max_orbitals // 2
    start = max(0, n_occ - half)
    end = min(n_total, n_occ + half)
    subset = energies[start:end]
    subset_occ = np.arange(start, end) < n_occ

    # Use Figure directly (not plt.subplots) to avoid triggering the IPython
    # GUI event loop in interactive / test environments.
    fig = Figure(figsize=figsize)
    ax = fig.add_subplot(111)

    # Draw energy levels
    line_half_width = 0.3
    for i, (e, occ) in enumerate(zip(subset, subset_occ)):
        color = _C_OCC if occ else _C_VIRT
        lw = 2.5 if (start + i == n_occ - 1 or start + i == n_occ) else 1.5
        ax.plot(
            [-line_half_width, line_half_width],
            [e, e],
            color=color,
            linewidth=lw,
            solid_capstyle="round",
        )

    # Unrestricted (UHF/UKS): beta levels in a second column to the right;
    # the HOMO/LUMO labels and gap arrow then mark the frontier orbitals over
    # both channels (audit VIZ-4).
    beta_dx = 0.0
    if _is_unrestricted(info):
        beta_dx = 2 * line_half_width + 0.3
        e_b = np.asarray(info.mo_energies_beta_ev, dtype=float)
        n_occ_b = int(info.n_occupied_beta or 0)
        b_start = max(0, n_occ_b - half)
        b_end = min(len(e_b), n_occ_b + half)
        for j in range(b_start, b_end):
            ax.plot(
                [beta_dx - line_half_width, beta_dx + line_half_width],
                [e_b[j], e_b[j]],
                color=_C_OCC if j < n_occ_b else _C_VIRT,
                linewidth=2.5 if j in (n_occ_b - 1, n_occ_b) else 1.5,
                solid_capstyle="round",
            )
        ax.set_xticks([0.0, beta_dx])
        ax.set_xticklabels(["α", "β"])

    # HOMO / LUMO labels
    homo_idx_in_subset = n_occ - 1 - start
    lumo_idx_in_subset = n_occ - start

    if 0 <= homo_idx_in_subset < len(subset):
        ax.annotate(
            "HOMO",
            xy=(beta_dx + line_half_width + 0.05, info.homo_energy_ev),
            fontsize=10,
            fontweight="bold",
            color=_C_OCC,
            va="center",
        )

    if 0 <= lumo_idx_in_subset < len(subset):
        ax.annotate(
            "LUMO",
            xy=(beta_dx + line_half_width + 0.05, info.lumo_energy_ev),
            fontsize=10,
            fontweight="bold",
            color=_C_LUMO,
            va="center",
        )

    # Gap arrow
    if 0 <= homo_idx_in_subset < len(subset) and 0 <= lumo_idx_in_subset < len(subset):
        mid_x = -line_half_width - 0.15
        ax.annotate(
            "",
            xy=(mid_x, info.lumo_energy_ev),
            xytext=(mid_x, info.homo_energy_ev),
            arrowprops=dict(arrowstyle="<->", color=_C_LUMO, lw=1.5),
        )
        gap_mid = (info.homo_energy_ev + info.lumo_energy_ev) / 2.0
        ax.text(
            mid_x - 0.05,
            gap_mid,
            f"{info.homo_lumo_gap_ev:.2f} eV",
            fontsize=9,
            color=_C_LUMO,
            ha="right",
            va="center",
            fontweight="bold",
        )

    # Axis labels and styling
    ax.set_ylabel("Energy (eV)", fontsize=12)
    ax.set_xlim(-0.9, 1.0 + beta_dx)
    if not _is_unrestricted(info):
        ax.set_xticks([])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["bottom"].set_visible(False)
    ax.set_title(
        title or f"Orbital Energy Levels — {info.formula}",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )

    # Legend
    occ_patch = mpatches.Patch(color=_C_OCC, label="Occupied")
    virt_patch = mpatches.Patch(color=_C_VIRT, label="Virtual")
    ax.legend(handles=[occ_patch, virt_patch], loc="lower right", fontsize=9)

    fig.tight_layout()
    return fig


# ============================================================================
# Plotly interactive energy-level diagram
# ============================================================================


# Occupied MOs more than this far below the HOMO are treated as core.
# Valence levels sit well inside it (F 2s is ~30 eV below the HOMO in
# fluorocarbons); 1s/2p core levels are hundreds of eV down. Defined on
# energies rather than per-element shell counts so it stays right for ECP
# bases, whose MO list has no core orbitals to begin with.
CORE_ORBITAL_GAP_EV = 50.0


def count_core_orbitals(info: OrbitalInfo) -> int:
    """Number of occupied MOs lying more than CORE_ORBITAL_GAP_EV below the HOMO."""
    cutoff = float(info.homo_energy_ev) - CORE_ORBITAL_GAP_EV
    return int(sum(1 for e in info.mo_energies_ev[: info.n_occupied] if e < cutoff))


# Default view of the in-app energy diagram: this many eV below the HOMO and
# above the LUMO. Showing every virtual (up to +95 eV at 3-21G) left HOMO and
# LUMO in a sliver of the plot (UI/UX review 2026-12-05, UX-19).
FRONTIER_WINDOW_EV = 15.0


def _plotly_irrep(label: str) -> str:
    """``"4a1"`` → ``"4a<sub>1</sub>"`` (Plotly text supports ``<sub>``)."""
    from quantui.symmetry import html_irrep

    m = re.fullmatch(r"(\d*)(.+)", str(label))
    if not m:
        return _html_escape(str(label))
    return m.group(1) + html_irrep(m.group(2))


def plot_orbital_diagram_plotly(
    info: OrbitalInfo,
    *,
    max_orbitals: int = 20,
    yrange: Optional[Tuple[float, float]] = None,
    title: Optional[str] = None,
    width: Optional[int] = 560,
    height: int = 520,
    font_scale: float = 1.0,
    show_core: bool = True,
    frontier_window_ev: Optional[float] = None,
):
    """Interactive Plotly orbital energy-level diagram.

    Returns a ``plotly.graph_objects.Figure`` suitable for embedding in a
    ``go.FigureWidget``.  Each MO is drawn as a short horizontal line;
    hover shows the MO index and energy in eV.  HOMO/LUMO are highlighted
    with labels and a gap annotation.

    Parameters
    ----------
    info:
        Orbital data.
    max_orbitals:
        Maximum number of MOs to display, centred on the HOMO–LUMO gap.
    yrange:
        Explicit ``(y_min, y_max)`` in eV; auto-computed when ``None``.
    title:
        Custom plot title; defaults to ``"Orbital Energy Levels — {formula}"``.
    width, height:
        Figure dimensions in pixels. ``width=None`` lets the figure fill its
        container (the app caps it with CSS).
    frontier_window_ev:
        With no explicit *yrange*, limit the automatic Y range to this many
        eV below the HOMO and above the LUMO; the subtitle says how many
        levels are outside it. ``None`` (default) fits every level shown.
    show_core:
        When ``False``, leave out core orbitals (:func:`count_core_orbitals`)
        so the auto Y range frames the valence levels; the subtitle says how
        many were hidden.

    Returns
    -------
    plotly.graph_objects.Figure
    """
    import plotly.graph_objects as go

    scale = max(0.5, float(font_scale))
    # Base sizes raised: at 1.00 the subtitle and gap label
    # rendered at ~9 px.
    fs_title = max(9, int(round(15 * scale)))
    fs_axis = max(8, int(round(13 * scale)))
    fs_label = max(8, int(round(13 * scale)))
    fs_gap = max(8, int(round(13 * scale)))
    fs_sub = max(8, int(round(12 * scale)))

    energies = info.mo_energies_ev
    n_occ = info.n_occupied
    n_total = len(energies)
    half = max_orbitals // 2

    def _window(n_tot: int, n_oc: int, n_core: int) -> Tuple[int, int, int]:
        start_ = max(0, n_oc - half)
        end_ = min(n_tot, n_oc + half)
        hidden = 0
        if not show_core:
            hidden = max(0, n_core - start_)
            start_ = max(start_, n_core)
        return start_, end_, hidden

    start, end, n_core_hidden = _window(n_total, n_occ, count_core_orbitals(info))

    irreps = info.irreps if info.irreps and len(info.irreps) == n_total else None

    def _sym(idx: int) -> str:
        return f" ({_plotly_irrep(irreps[idx])})" if irreps else ""

    # One column per spin channel. Restricted: a single centred column.
    # Unrestricted (UHF/UKS): alpha left, beta right, each with its own
    # occupied/virtual levels; the HOMO/LUMO labels and the gap arrow mark the
    # frontier orbitals over both channels (audit VIZ-4).
    if _is_unrestricted(info):
        LHW = 0.25
        e_b = np.asarray(info.mo_energies_beta_ev, dtype=float)
        n_occ_b = int(info.n_occupied_beta or 0)
        cut = float(info.homo_energy_ev) - CORE_ORBITAL_GAP_EV
        n_core_b = int(sum(1 for e in e_b[:n_occ_b] if e < cut))
        start_b, end_b, _ = _window(len(e_b), n_occ_b, n_core_b)
        columns = [
            ("α", energies, n_occ, start, end, -0.35, _sym),
            ("β", e_b, n_occ_b, start_b, end_b, 0.35, lambda _i: ""),
        ]
    else:
        LHW = 0.3  # half-width of each horizontal line in x
        columns = [("", energies, n_occ, start, end, 0.0, _sym)]

    traces = []
    shown: List[float] = []
    for spin, ch_e, ch_nocc, ch_start, ch_end, cx, ch_sym in columns:
        tag = f" {spin}" if spin else ""
        for idx in range(ch_start, ch_end):
            e = float(ch_e[idx])
            shown.append(e)
            is_homo = idx == ch_nocc - 1
            is_lumo = idx == ch_nocc
            is_occ = idx < ch_nocc
            name = f"MO #{idx + 1}{tag}{ch_sym(idx)}"

            if is_homo:
                color, lw = _C_OCC, 3.0
                hover = f"{name} — HOMO<br>{e:+.4f} eV"
            elif is_lumo:
                color, lw = _C_LUMO, 3.0
                hover = f"{name} — LUMO<br>{e:+.4f} eV"
            elif is_occ:
                color, lw = _C_OCC, 1.5
                hover = f"{name} (occupied)<br>{e:+.4f} eV"
            else:
                color, lw = _C_VIRT, 1.5
                hover = f"{name} (virtual)<br>{e:+.4f} eV"

            traces.append(
                go.Scatter(
                    x=[cx - LHW, cx + LHW],
                    y=[e, e],
                    mode="lines",
                    line=dict(color=color, width=lw),
                    hovertemplate=hover + "<extra></extra>",
                    showlegend=False,
                    name="",
                )
            )

    homo_e = info.homo_energy_ev
    lumo_e = info.lumo_energy_ev
    gap = info.homo_lumo_gap_ev
    bracket_x = columns[0][5] - LHW - 0.15
    x_right = columns[-1][5] + LHW + 0.05

    if _is_unrestricted(info):
        # Name the channel holding each frontier orbital (alpha on a tie).
        homo_from_a = float(energies[n_occ - 1]) >= homo_e - 1e-12
        lumo_from_a = float(energies[n_occ]) <= lumo_e + 1e-12
        homo_lbl = (
            f"{_sym(n_occ - 1) if homo_from_a else ''} ({'α' if homo_from_a else 'β'})"
        )
        lumo_lbl = (
            f"{_sym(n_occ) if lumo_from_a else ''} ({'α' if lumo_from_a else 'β'})"
        )
    else:
        homo_lbl = _sym(n_occ - 1)
        lumo_lbl = _sym(n_occ)

    annotations = [
        dict(
            # In the right margin, just past the line end: inside the plot a
            # y gridline at the same energy ran through the label.
            x=1.0,
            xshift=4,
            y=homo_e,
            xref="paper",
            yref="y",
            text=f"<b>HOMO</b>{homo_lbl}",
            showarrow=False,
            font=dict(size=fs_label, color=_C_OCC),
            xanchor="left",
            yanchor="middle",
        ),
        dict(
            # In the right margin, just past the line end: inside the plot a
            # y gridline at the same energy ran through the label.
            x=1.0,
            xshift=4,
            y=lumo_e,
            xref="paper",
            yref="y",
            text=f"<b>LUMO</b>{lumo_lbl}",
            showarrow=False,
            font=dict(size=fs_label, color=_C_LUMO),
            xanchor="left",
            yanchor="middle",
        ),
        dict(
            x=bracket_x,
            y=homo_e,
            ax=bracket_x,
            ay=lumo_e,
            xref="x",
            yref="y",
            axref="x",
            ayref="y",
            text=f"<b>{gap:.2f} eV</b>",
            font=dict(size=fs_gap, color=_C_LUMO),
            arrowhead=2,
            arrowwidth=1.5,
            arrowcolor=_C_LUMO,
            xanchor="right",
        ),
    ]
    if _is_unrestricted(info):
        for col in columns:  # spin-channel header under each column
            annotations.append(
                dict(
                    x=col[5],
                    y=0.0,
                    xref="x",
                    yref="paper",
                    text=f"<b>{col[0]}</b>",
                    showarrow=False,
                    font=dict(size=fs_label),
                    yanchor="top",
                )
            )

    span = max(shown) - min(shown)
    margin = max(0.5, span * 0.08 + 0.5)
    clipped = False
    if yrange is None:
        y_min = min(shown) - margin
        y_max = max(shown) + margin
        if frontier_window_ev is not None and frontier_window_ev > 0:
            lo = float(homo_e) - float(frontier_window_ev)
            hi = float(lumo_e) + float(frontier_window_ev)
            if y_min < lo or y_max > hi:
                y_min, y_max = max(y_min, lo), min(y_max, hi)
                clipped = True
    else:
        y_min, y_max = yrange
    # Levels drawn but outside the view: say so rather than hide them
    # silently (the default frontier window, or a Y range set by hand).
    n_outside = sum(1 for e in shown if e < y_min or e > y_max)

    subtitles = []
    if irreps and info.irrep_caption:
        subtitles.append(info.irrep_caption)
    if n_core_hidden:
        s_ = "s" if n_core_hidden > 1 else ""
        subtitles.append(
            f"{n_core_hidden} core orbital{s_} hidden (tick Show core orbitals)"
        )
    if n_outside:
        s_ = "s" if n_outside > 1 else ""
        where = (
            f"beyond ±{frontier_window_ev:g} eV of the gap"
            if clipped
            else "outside the Y range"
        )
        subtitles.append(f"{n_outside} level{s_} {where} not shown (widen Y range)")

    fig = go.Figure(data=traces)
    fig.update_layout(
        width=width,
        autosize=width is None,
        height=height,
        margin=dict(l=60, r=110, t=50 + 18 * len(subtitles), b=30),
        title=dict(
            text=(title or f"Orbital Energy Levels — {info.formula}")
            + "".join(
                f"<br><span style='font-size:{fs_sub}px'>{t}</span>" for t in subtitles
            ),
            font=dict(size=fs_title, family="Arial"),
        ),
        xaxis=dict(
            # Room left of the gap arrow for its label, which is right-anchored
            # at the arrow; at [-0.9, 0.9] it ran over the Y tick labels.
            # Ends just past the level lines; HOMO/LUMO labels sit in the
            # right margin beyond it.
            range=[bracket_x - 0.75 - 0.3 * (scale - 1.0), x_right],
            showticklabels=False,
            showgrid=False,
            zeroline=False,
            fixedrange=True,
        ),
        yaxis=dict(
            title=dict(text="Energy (eV)", font=dict(size=fs_axis)),
            range=[y_min, y_max],
            showgrid=True,
            gridcolor=_CHROME["grid_color"],
            tickformat=".1f",
            tickfont=dict(size=fs_axis),
        ),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        annotations=annotations,
        hovermode="closest",
    )
    return fig


# ============================================================================
# Summary HTML (for notebooks)
# ============================================================================


def orbital_summary_html(info: OrbitalInfo) -> str:
    """
    Return an HTML card summarising orbital energies.

    Designed for ``IPython.display.HTML`` inside a Jupyter cell.
    """
    a = " (α)" if _is_unrestricted(info) else ""  # counts below are alpha-only
    return (
        '<div style="background:var(--q-bg-panel,#f8fafc); padding:12px; border-radius:6px; '
        'border:1px solid var(--q-border,#7d8ea3); margin:8px 0; font-family:monospace;">'
        f"<b>Orbital Summary — {_html_escape(info.formula)}</b><br>"
        f"Occupied MOs{a}: {info.n_occupied} &nbsp;|&nbsp; "
        f"Virtual MOs{a}: {info.n_virtual} &nbsp;|&nbsp; "
        f"Total{a}: {len(info.mo_energies_ev)}<br>"
        + (
            f"β occupied: {info.n_occupied_beta}; "
            "HOMO/LUMO below are the frontier values over α and β<br>"
            if _is_unrestricted(info)
            else ""
        )
        + f"HOMO energy: {info.homo_energy_ev:+.4f} eV &nbsp;|&nbsp; "
        f"LUMO energy: {info.lumo_energy_ev:+.4f} eV<br>"
        f"<b>HOMO–LUMO gap: {info.homo_lumo_gap_ev:.4f} eV</b>"
        "</div>"
    )


# ============================================================================
# Cube-file generation (PySCF — Linux only)
# ============================================================================


def infer_charge_and_spin(
    mol_atom: Optional[list],
    mo_occ: Optional[np.ndarray | list],
    basis: Optional[str] = None,
) -> Tuple[int, int]:
    """Infer ``(charge, spin)`` for a ``gto.Mole`` from atoms + MO occupations.

    Cube/isosurface generation from saved MO data does not have direct access
    to the original ``Molecule.charge`` / ``Molecule.multiplicity`` — only the
    atom list and the MO coefficients/occupations that came out of the SCF.
    PySCF's ``Mole.build()`` requires ``charge``/``spin`` consistent with the
    actual electron count, so passing the default ``charge=0, spin=0`` fails
    to build for any charged or open-shell (odd-electron) molecule.

    This reconstructs both from data that's always available:

    - ``spin`` (PySCF's ``2S = n_alpha - n_beta``) is ``n_alpha - n_beta``
      when ``mo_occ`` is 2-D (UHF/UKS, shape ``(2, n_mo)``). When ``mo_occ``
      is 1-D, it is the count of singly-occupied orbitals: a
      1-D array is NOT necessarily closed-shell — ROHF is 1-D too (values
      2/1/0), and by the standard ROHF convention every singly-occupied
      orbital is alpha, so that count IS 2S directly. This is 0 for a
      genuine closed-shell RHF/RKS/MP2/CCSD/CCSD(T) reference (no singly-
      occupied orbitals) and correct for ROHF, without needing to know
      which SCF variant actually produced ``mo_occ``.
    - ``charge`` is the effective nuclear charge (sum of atomic numbers in
      ``mol_atom``, minus each ECP's core-electron count when ``basis`` is
      given — a bare atomic-number sum overcounts an ECP system
      by however many core electrons the ECP replaced, since ``mo_occ``
      only counts the explicit/valence electrons the calculation used)
      minus the total electron count (``sum(mo_occ)`` over all spin
      channels).

    Returns ``(0, 0)`` if ``mol_atom`` or ``mo_occ`` is falsy/``None`` so
    callers can pass through directly without a separate None-check.
    """
    if not mol_atom or mo_occ is None:
        return 0, 0
    from .molecule import ATOMIC_NUMBERS

    occ = np.asarray(mo_occ, dtype=float)
    if occ.ndim == 2:
        n_alpha = float(occ[0].sum())
        n_beta = float(occ[1].sum())
        spin = int(round(n_alpha - n_beta))
        n_electrons = n_alpha + n_beta
    else:
        spin = int(np.sum(np.isclose(occ, 1.0)))
        n_electrons = float(occ.sum())

    # Code review — the ``pyscf.gto`` import and the ``load_ecp`` table
    # lookup used to run once per atom instead of once per unique element,
    # even though every atom of the same element gets the same answer. For
    # a large cube-export molecule (the interactive "Generate" path this
    # feeds) that's needless repeated work: hoist the import out of the
    # loop and cache the per-element core-electron count.
    _ecp_core_electrons: dict[str, int] = {}
    _gto: Any = None
    if basis:
        try:
            import pyscf.gto as _gto_mod

            _gto = _gto_mod
        except (ImportError, OSError):
            # Match the pre-refactor behavior: any failure to even import
            # pyscf.gto (not just a load_ecp lookup failure) falls back to
            # the all-electron count rather than raising out of this
            # function — infer_charge_and_spin has no PySCF hard dependency
            # otherwise, and a caller (e.g. cube-export's Generate path)
            # must not crash just because ECP data couldn't be resolved.
            _gto = None

    def _core_electrons_for(sym: str) -> int:
        if not basis or _gto is None:
            return 0
        if sym in _ecp_core_electrons:
            return _ecp_core_electrons[sym]
        try:
            _ecp_data = _gto.basis.load_ecp(basis, sym)
            core_electrons = int(_ecp_data[0]) if _ecp_data else 0
        except Exception:
            # e.g. a basis name PySCF does not know: count all electrons.
            logger.debug("No ECP data for %s/%s", basis, sym, exc_info=True)
            core_electrons = 0
        _ecp_core_electrons[sym] = core_electrons
        return core_electrons

    nuclear_charge = 0
    for sym, _pos in mol_atom:
        z = ATOMIC_NUMBERS.get(sym, 0)
        nuclear_charge += z - _core_electrons_for(sym)

    charge = int(round(nuclear_charge - n_electrons))
    return charge, spin


def _resolution_label(nx: int, ny: int, nz: int) -> str:
    """Named preset matching *nx/ny/nz*, or ``"custom"``.

    Only a cubic grid matching one of :data:`ISO_RESOLUTION_PRESETS` gets its
    friendly name back; anything else (a non-cubic grid, or a value nobody
    picked from the dropdown) is reported honestly as custom rather than
    guessed at.
    """
    if nx == ny == nz:
        for label, grid in ISO_RESOLUTION_PRESETS.items():
            if grid == nx:
                return label
    return "custom"


def _write_cube_provenance(
    output_path: Path,
    *,
    basis: str,
    nx: int,
    ny: int,
    nz: int,
    charge: int,
    spin: int,
    method: str = "",
    quantity: str = "orbital",
) -> None:
    """Overwrite a freshly written cube file's two free-text comment lines
    with QuantUI provenance.

    The Gaussian cube format reserves exactly its first two lines for
    human-readable comments — everything from line 3 on (atom count, grid
    header, atoms, volumetric data) is untouched, so this is safe to do
    *after* :func:`pyscf.tools.cubegen.orbital` writes the file rather than
    reimplementing its grid-computation logic just to pass a custom comment
    through. Without this, every cube QuantUI writes carries cubegen's own
    fixed comment ("Orbital value in real space (1/Bohr^3)") and nothing
    about which basis, grid, or charge/spin state produced it — unrecoverable
    once the file has been handed to Avogadro / VMD / Multiwfn or emailed on.
    """
    line1 = (
        f"QuantUI {quantity} cube — {method}/{basis}"
        if method
        else f"QuantUI {quantity} cube — basis {basis}"
    )
    label = _resolution_label(nx, ny, nz)
    line2 = f"grid {nx}x{ny}x{nz} ({label}); charge={charge} spin={spin}"
    text = output_path.read_text(encoding="utf-8")
    lines = text.split("\n")
    if len(lines) < 2:
        return  # not a well-formed cube file; leave it alone rather than corrupt it
    lines[0] = line1
    lines[1] = line2
    output_path.write_text("\n".join(lines), encoding="utf-8")


def generate_cube_file(
    results_path: Path,
    orbital_index: int,
    output_path: Path,
    *,
    nx: int = 60,
    ny: int = 60,
    nz: int = 60,
    margin: float = 5.0,
    method: str = "",
) -> Path:
    """
    Generate a Gaussian cube file for a molecular orbital.

    Requires PySCF and the original ``mol`` object data.  This function
    is Linux/WSL only.

    Parameters
    ----------
    results_path : Path
        Path to ``results.npz`` (must also contain ``mol_atom`` and
        ``mol_basis`` keys, added by an extended script template).
    orbital_index : int
        0-based MO index to visualise.
    output_path : Path
        Where to write the ``.cube`` file.
    nx, ny, nz : int
        Grid resolution along each axis.
    margin : float
        Extra space (Bohr) beyond atomic extents.
    method : str
        Method/functional label for the provenance comment.
        ``results.npz`` doesn't carry it, so this has to come from
        the caller; omitted from the comment when blank.

    Returns
    -------
    Path
        The written cube file path.

    Raises
    ------
    ImportError
        If PySCF is not available.
    """
    try:
        from pyscf import gto
        from pyscf.tools import cubegen
    except ImportError as exc:
        raise ImportError(
            "PySCF is required for cube file generation (Linux/WSL only).\n"
            "  conda install -c conda-forge pyscf"
        ) from exc

    # allow_pickle=False: results.npz may come from someone else's folder, and
    # unpickling an object array runs arbitrary code. Every key read here is a
    # plain numeric or string array (mol_atom/mol_basis are saved as str).
    data = np.load(results_path, allow_pickle=False)
    mo_coeff = data["mo_coeff"]
    mo_occ = data["mo_occ"] if "mo_occ" in data else None
    if mo_coeff.ndim == 3:
        mo_coeff = mo_coeff[0]

    atom_str = str(data["mol_atom"]) if "mol_atom" in data else None
    basis_str = str(data["mol_basis"]) if "mol_basis" in data else None

    if atom_str is None or basis_str is None:
        raise ValueError(
            "results.npz does not contain 'mol_atom'/'mol_basis' keys. "
            "Re-run the calculation with the updated script template."
        )

    # Charge/spin aren't stored in results.npz — infer them from the MO
    # occupations (when present) so charged/open-shell molecules don't fail
    # to build. mol_atom here is a PySCF-format string, not the (symbol,
    # coords) tuple list infer_charge_and_spin expects, so parse it first.
    charge, spin = 0, 0
    if mo_occ is not None:
        parsed_atoms = [
            (tok.split()[0], [0.0, 0.0, 0.0])
            for tok in atom_str.replace(";", "\n").splitlines()
            if tok.strip()
        ]
        charge, spin = infer_charge_and_spin(parsed_atoms, mo_occ, basis=basis_str)

    mol = gto.M(
        atom=atom_str, basis=basis_str, unit="Angstrom", charge=charge, spin=spin
    )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    cubegen.orbital(
        mol,
        str(output_path),
        mo_coeff[:, orbital_index],
        nx=nx,
        ny=ny,
        nz=nz,
        margin=margin,
    )
    _write_cube_provenance(
        output_path,
        basis=basis_str,
        nx=nx,
        ny=ny,
        nz=nz,
        charge=charge,
        spin=spin,
        method=method,
    )
    logger.info("Wrote cube file: %s", output_path)
    return output_path


def generate_cube_from_arrays(
    mol_atom: list,
    mol_basis: str,
    mo_coeff: np.ndarray,
    orbital_index: int,
    output_path: Path,
    *,
    nx: int = 60,
    ny: int = 60,
    nz: int = 60,
    margin: float = 5.0,
    charge: int = 0,
    spin: int = 0,
    method: str = "",
) -> Path:
    """
    Generate a cube file from in-session MO data (no ``.npz`` file required).

    Unlike :func:`generate_cube_file`, this function takes the atom list
    and MO coefficient array directly, as stored in :class:`SessionResult`
    or :class:`OptimizationResult`.

    Parameters
    ----------
    mol_atom : list
        Atom list in PySCF format — list of ``(symbol, [x, y, z])`` tuples
        with coordinates in Angstrom.
    mol_basis : str
        Basis set string (e.g. ``'6-31G*'``).
    mo_coeff : ndarray
        MO coefficient matrix, shape ``(n_ao, n_mo)`` for RHF or
        ``(2, n_ao, n_mo)`` for UHF.  Alpha-spin coefficients are used for UHF.
    orbital_index : int
        0-based MO index to visualise.
    output_path : Path
        Where to write the ``.cube`` file.
    nx, ny, nz : int
        Grid resolution along each axis.
    margin : float
        Extra space (Bohr) beyond atomic extents.
    charge : int
        Total molecular charge. Required for charged species (e.g. H3O+,
        NH4+, OH-) — without it PySCF's electron-count check fails at
        ``mol.build()``. Default 0 (neutral).
    spin : int
        PySCF's ``2S = n_alpha - n_beta``. Required for open-shell
        (odd-electron) molecules — default 0 assumes closed-shell.
    method : str
        Method/functional label for the provenance comment,
        e.g. ``'B3LYP'``. Best-effort: the caller's current method
        selection, not necessarily re-verified against what actually produced
        *mo_coeff* (this function has no way to check that). Omitted from the
        comment entirely when blank, rather than guessed at.

    Returns
    -------
    Path
        The written cube file path.

    Raises
    ------
    ImportError
        If PySCF is not available.
    """
    try:
        from pyscf import gto
        from pyscf.tools import cubegen
    except ImportError as exc:
        raise ImportError(
            "PySCF is required for cube file generation (Linux/WSL only).\n"
            "  conda install -c conda-forge pyscf"
        ) from exc

    mol = gto.M(
        atom=mol_atom, basis=mol_basis, unit="Angstrom", charge=charge, spin=spin
    )

    coeff = np.asarray(mo_coeff)
    if coeff.ndim == 3:
        coeff = coeff[0]  # UHF: use alpha spin

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    cubegen.orbital(
        mol,
        str(output_path),
        coeff[:, orbital_index],
        nx=nx,
        ny=ny,
        nz=nz,
        margin=margin,
    )
    _write_cube_provenance(
        output_path,
        basis=mol_basis,
        nx=nx,
        ny=ny,
        nz=nz,
        charge=charge,
        spin=spin,
        method=method,
    )
    logger.info("Wrote cube file: %s", output_path)
    return output_path


# Surfaces other than single orbitals. Default
# isovalues in atomic units: 0.002 e/bohr^3 is the classic "molecular
# surface" used for ESP maps (roughly the van der Waals envelope).
SURFACE_KINDS = ("orbital", "density", "spin", "esp")
DEFAULT_SURFACE_ISOVALUE = {
    "orbital": 0.02,
    "density": 0.002,
    "spin": 0.002,
    "esp": 0.002,
}


def density_matrices(mo_coeff: Any, mo_occ: Any) -> Tuple[np.ndarray, np.ndarray]:
    """Alpha and beta AO density matrices from orbitals and occupations.

    Handles restricted closed-shell (occupations 2/0), restricted open-shell
    (2/1/0: singly occupied orbitals are alpha) and unrestricted results
    (``(2, n_ao, n_mo)`` coefficients with ``(2, n_mo)`` occupations).
    """
    coeff = np.asarray(mo_coeff, dtype=float)
    occ = np.asarray(mo_occ, dtype=float)
    if coeff.ndim == 3:
        if occ.ndim != 2:
            raise ValueError("unrestricted orbitals need per-spin occupations")
        dm_a = (coeff[0] * occ[0]) @ coeff[0].T
        dm_b = (coeff[1] * occ[1]) @ coeff[1].T
        return dm_a, dm_b
    if occ.ndim != 1:
        raise ValueError("restricted orbitals need one occupation per orbital")
    occ_a = (occ > 0.5).astype(float)
    occ_b = (occ > 1.5).astype(float)
    return (coeff * occ_a) @ coeff.T, (coeff * occ_b) @ coeff.T


def esp_surface_range(
    density: np.ndarray, potential: np.ndarray, isovalue: float
) -> Optional[float]:
    """Symmetric colour range (a.u.) for an ESP map on the ρ = *isovalue* surface.

    The 95th percentile of |V| over grid points whose density is close to
    the isovalue, so one extreme point (near a nucleus poking through a
    coarse grid) cannot wash the map out. ``None`` if no point qualifies.
    """
    rho = np.asarray(density, dtype=float).ravel()
    pot = np.asarray(potential, dtype=float).ravel()
    near = (rho > 0.7 * isovalue) & (rho < 1.4 * isovalue)
    if not near.any():
        return None
    value = float(np.percentile(np.abs(pot[near]), 95))
    return value if value > 0 else None


def generate_surface_cubes(
    kind: str,
    mol_atom: list,
    mol_basis: str,
    mo_coeff: Any,
    mo_occ: Any,
    output_path: Path,
    *,
    esp_output_path: Optional[Path] = None,
    nx: int = 60,
    ny: int = 60,
    nz: int = 60,
    margin: float = 5.0,
    charge: int = 0,
    spin: int = 0,
    method: str = "",
) -> dict:
    """Write the cube(s) for a density-type surface.

    *kind* is ``"density"`` (total electron density), ``"spin"`` (alpha minus
    beta; positive = excess alpha) or ``"esp"`` (total density, plus the
    molecular electrostatic potential on the same grid at
    *esp_output_path*, to colour the density surface).

    Returns ``{"cube": Path, "esp_cube": Path | None, "esp_range": float | None}``.
    ``esp_range`` is a suggested symmetric colour range in a.u.

    ECPs are attached for heavy-element bases: the potential's nuclear term
    uses the ECP-reduced core charges, as the SCF did.
    """
    if kind not in ("density", "spin", "esp"):
        raise ValueError(f"unknown surface kind {kind!r}")
    try:
        from pyscf import gto
        from pyscf.tools import cubegen
    except ImportError as exc:
        raise ImportError(
            "PySCF is required for cube file generation (Linux/WSL only).\n"
            "  conda install -c conda-forge pyscf"
        ) from exc
    from quantui.inorganic_guards import ecp_for_basis

    mol = gto.M(
        atom=mol_atom,
        basis=mol_basis,
        ecp=ecp_for_basis(mol_basis, [str(a[0]) for a in mol_atom]),
        unit="Angstrom",
        charge=charge,
        spin=spin,
    )
    dm_a, dm_b = density_matrices(mo_coeff, mo_occ)
    dm = dm_a - dm_b if kind == "spin" else dm_a + dm_b

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    grid = dict(nx=nx, ny=ny, nz=nz, margin=margin)
    rho = cubegen.density(mol, str(output_path), dm, **grid)
    _write_cube_provenance(
        output_path,
        basis=mol_basis,
        nx=nx,
        ny=ny,
        nz=nz,
        charge=charge,
        spin=spin,
        method=method,
        quantity="spin density" if kind == "spin" else "electron density",
    )
    result: dict = {"cube": output_path, "esp_cube": None, "esp_range": None}
    if kind == "esp":
        esp_path = (
            Path(esp_output_path)
            if esp_output_path is not None
            else output_path.with_name(output_path.stem + "_esp.cube")
        )
        # Same Cube construction arguments, so the same grid: the viewer
        # samples the potential at the density surface's vertices.
        pot = cubegen.mep(mol, str(esp_path), dm, **grid)
        _write_cube_provenance(
            esp_path,
            basis=mol_basis,
            nx=nx,
            ny=ny,
            nz=nz,
            charge=charge,
            spin=spin,
            method=method,
            quantity="electrostatic potential",
        )
        result["esp_cube"] = esp_path
        result["esp_range"] = esp_surface_range(
            rho, pot, DEFAULT_SURFACE_ISOVALUE["esp"]
        )
    logger.info("Wrote %s cube: %s", kind, output_path)
    return result


def generate_pyfock_cube_from_arrays(
    mol_atom: list,
    mol_basis: str,
    mo_coeff: np.ndarray,
    orbital_index: int,
    output_path: Path,
    *,
    nx: int = 60,
    ny: int = 60,
    nz: int = 60,
    margin: float = 5.0,
    charge: int = 0,
    spin: int = 0,
    method: str = "",
    ncores: int = 1,
) -> Path:
    """Generate a selected orbital cube with PyFock's native basis evaluator."""
    if spin != 0:
        raise ValueError(
            "PyFock orbital cubes currently require a closed-shell result."
        )
    try:
        from pyfock import Basis, Mol
        from pyfock.Utils import write_orbital_cube
    except (ImportError, OSError) as exc:
        raise ImportError(
            "PyFock is required to generate a cube for this result.\n"
            "  pip install 'quantui[pyfock]'"
        ) from exc

    atoms = [
        [str(symbol), float(coords[0]), float(coords[1]), float(coords[2])]
        for symbol, coords in mol_atom
    ]
    mol = Mol(atoms=atoms, charge=charge)
    basis = Basis(mol, {"all": Basis.load(mol=mol, basis_name=mol_basis)})
    coeff = np.asarray(mo_coeff, dtype=float)
    if coeff.ndim == 3:
        coeff = coeff[0]
    if orbital_index < 0 or orbital_index >= coeff.shape[1]:
        raise IndexError(f"Orbital index {orbital_index} is out of range.")

    vector = coeff[:, orbital_index]
    cart_to_sph = np.asarray(basis.cart2sph_basis(), dtype=float)
    if vector.shape[0] == cart_to_sph.shape[0]:
        vector = cart_to_sph.T @ vector
    elif vector.shape[0] != cart_to_sph.shape[1]:
        raise ValueError(
            "PyFock MO coefficient count does not match the selected basis."
        )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_orbital_cube(
        mol,
        basis,
        vector,
        str(output_path),
        nx=nx,
        ny=ny,
        nz=nz,
        ncores=max(1, int(ncores)),
    )
    _write_cube_provenance(
        output_path,
        basis=mol_basis,
        nx=nx,
        ny=ny,
        nz=nz,
        charge=charge,
        spin=spin,
        method=method,
    )
    logger.info("Wrote PyFock cube file: %s", output_path)
    return output_path


# ============================================================================
# Cube-file isosurface viewer (plotly — works anywhere)
# ============================================================================

# Max grid points handed to one go.Isosurface trace. The cube grid is a fixed
# resolution regardless of molecule size, so the volume is strided down to this
# cap at render time to keep the figure payload bounded; the saved .cube keeps
# full resolution.
# Named grid presets. cubegen cost scales as nx*ny*nz,
# so these are roughly 0.3x / 1x / 2.4x / 4.6x the work of the 60^3 default.
ISO_RESOLUTION_PRESETS: dict[str, int] = {
    "coarse": 40,
    "medium": 60,
    "fine": 80,
    "very fine": 100,
}
# Labels carry the grid and a plain adjective. The precise cost multipliers
# they used to quote were noise at the point of choosing — the ordering is what
# the user is actually deciding between, and the real wait depends on the
# molecule and basis anyway.
ISO_RESOLUTION_OPTIONS: list[tuple[str, str]] = [
    ("Coarse (40³) — fastest", "coarse"),
    ("Medium (60³) — default", "medium"),
    ("Fine (80³) — slower", "fine"),
    ("Very fine (100³) — slowest", "very fine"),
]
DEFAULT_ISO_RESOLUTION: str = "medium"

_MAX_ISOSURFACE_POINTS = 48_000

# ⚠️ The two-knob problem, and which knob matters where.
#
# There are two independent resolution controls: the cubegen grid (real
# fidelity, and what lands in the saved .cube) and the render stride below
# (display only). Raising the grid without raising the cap would make the user
# wait longer and then throw the extra detail away.
#
# BUT that only applies to the PLOTLY path. py3Dmol — the primary orbital
# renderer — isosurfaces the cube in the browser at full resolution and never
# strides, so there a finer grid is visible immediately. The cap exists solely
# to bound the Plotly figure payload.
#
# So the cap scales with the chosen grid, preserving the same fraction of
# detail the 60^3 default keeps, with a ceiling: past a few hundred thousand
# points a Plotly Isosurface trace becomes painful to interact with, and a
# fallback renderer that locks up the tab is worse than one that is smooth and
# slightly coarse.
_MAX_ISOSURFACE_POINTS_CEILING = 250_000


def max_render_points(grid_points: int) -> int:
    """Render-stride cap appropriate to a *grid_points*³ cubegen grid.

    Keeps the fraction of retained detail constant relative to the 60³ default
    rather than the absolute count, so "fine" actually looks finer.
    """
    scaled = _MAX_ISOSURFACE_POINTS * (max(1, grid_points) / 60.0) ** 3
    return int(min(_MAX_ISOSURFACE_POINTS_CEILING, max(_MAX_ISOSURFACE_POINTS, scaled)))


def parse_cube_file(cube_path: Path) -> dict:
    """
    Parse a Gaussian cube file into a dict of NumPy arrays.

    Returns
    -------
    dict with keys:
        atoms : list of (Z, x, y, z)
        origin : ndarray (3,)
        axes : ndarray (3, 3) — row i is the step vector for axis i
        nx, ny, nz : int
        data : ndarray (nx, ny, nz) — volumetric data
    """
    with open(cube_path) as fh:
        # First two lines are comments
        fh.readline()
        fh.readline()

        parts = fh.readline().split()
        n_atoms = abs(int(parts[0]))
        origin = np.array([float(x) for x in parts[1:4]])

        axes = np.zeros((3, 3))
        dims = []
        for i in range(3):
            parts = fh.readline().split()
            dims.append(int(parts[0]))
            axes[i] = [float(x) for x in parts[1:4]]

        nx, ny, nz = dims

        atoms = []
        for _ in range(n_atoms):
            parts = fh.readline().split()
            z = int(parts[0])
            x, y, zz = float(parts[2]), float(parts[3]), float(parts[4])
            atoms.append((z, x, y, zz))

        # Volumetric data
        vals: List[float] = []
        for line in fh:
            vals.extend(float(v) for v in line.split())

        data = np.array(vals).reshape((nx, ny, nz))

    return {
        "atoms": atoms,
        "origin": origin,
        "axes": axes,
        "nx": nx,
        "ny": ny,
        "nz": nz,
        "data": data,
    }


def enclosed_electron_fraction(cube_path: Path, isovalue: float) -> Optional[float]:
    """Fraction of the electrons inside the ρ >= *isovalue* surface.

    The density counterpart of :func:`enclosed_density_fraction`: the cube
    already holds ρ, so the enclosed share is a straight ratio of sums.
    """
    try:
        cube = parse_cube_file(Path(cube_path))
        rho = np.asarray(cube["data"], dtype=float)
        total = float(rho[rho > 0].sum())
        if total <= 0.0:
            return None
        inside = float(rho[rho >= float(isovalue)].sum())
        return max(0.0, min(1.0, inside / total))
    except Exception as exc:  # noqa: BLE001 — a readout must never break a render
        logger.debug("enclosed_electron_fraction failed: %s", exc)
        return None


def enclosed_density_fraction(cube_path: Path, isovalue: float) -> Optional[float]:
    """Fraction of the orbital's probability density inside |psi| >= *isovalue*.

    An isovalue is an amplitude threshold on the wavefunction, which is not an
    intuitive quantity — the question people actually have is "how much of the
    orbital am I looking at?". That is the integral of |psi|^2 over the region
    the surface encloses, divided by the total, and it is a straight sum over
    the cube grid that already exists on disk.

    Returned as a fraction in [0, 1], or None if the cube cannot be read. The
    caller shows it next to the slider; it must never be the reason a render
    fails, hence the broad catch.
    """
    try:
        cube = parse_cube_file(Path(cube_path))
        data = np.asarray(cube["data"], dtype=float)
        # Voxel volume = |a . (b x c)| for the three step vectors. Constant, so
        # it cancels in the ratio — computed anyway to keep the intent readable
        # and in case a caller ever wants an absolute integral.
        density = data * data
        total = float(density.sum())
        if total <= 0.0:
            return None
        inside = float(density[np.abs(data) >= float(isovalue)].sum())
        return max(0.0, min(1.0, inside / total))
    except Exception as exc:  # noqa: BLE001 — a readout must never break a render
        logger.debug("enclosed_density_fraction failed: %s", exc)
        return None


def _build_molecule_overlay_data(atoms: list[tuple[int, float, float, float]]) -> dict:
    """Build marker and bond segments from cube atom records."""
    atom_x: List[float] = []
    atom_y: List[float] = []
    atom_z: List[float] = []
    atom_colors: List[str] = []
    atom_sizes: List[float] = []
    atom_labels: List[str] = []

    for z_num, x, y, z in atoms:
        atom_x.append(x)
        atom_y.append(y)
        atom_z.append(z)
        atom_colors.append(_CPK_COLORS.get(z_num, "#9ca3af"))
        atom_sizes.append(max(6.0, 15.0 * _COVALENT_RADII_ANGSTROM.get(z_num, 0.75)))
        atom_labels.append(_ATOMIC_SYMBOLS.get(z_num, str(z_num)))

    # None entries deliberately break a Plotly line trace between bond
    # segments (x=[x1,x2,None,x3,x4,None,...]) so consecutive bonds don't
    # visually connect.
    bond_x: List[Optional[float]] = []
    bond_y: List[Optional[float]] = []
    bond_z: List[Optional[float]] = []
    for i, (zi, xi, yi, zi_pos) in enumerate(atoms):
        for zj, xj, yj, zj_pos in atoms[i + 1 :]:
            ri = _COVALENT_RADII_ANGSTROM.get(zi, 0.75)
            rj = _COVALENT_RADII_ANGSTROM.get(zj, 0.75)
            cutoff = (ri + rj) * 1.25 * BOHR_PER_ANGSTROM
            dist = float(
                np.sqrt((xi - xj) ** 2 + (yi - yj) ** 2 + (zi_pos - zj_pos) ** 2)
            )
            if dist <= cutoff:
                bond_x.extend([xi, xj, None])
                bond_y.extend([yi, yj, None])
                bond_z.extend([zi_pos, zj_pos, None])

    return {
        "atom_x": atom_x,
        "atom_y": atom_y,
        "atom_z": atom_z,
        "atom_colors": atom_colors,
        "atom_sizes": atom_sizes,
        "atom_labels": atom_labels,
        "bond_x": bond_x,
        "bond_y": bond_y,
        "bond_z": bond_z,
    }


# Named phase-colour pairs. These are conventions people
# recognise from other software, not arbitrary picks, which is why they are
# presets rather than only a colour picker.
ORBITAL_COLOR_SCHEMES: dict[str, tuple[str, str]] = {
    "blue-red": ("#2166ac", "#b2182b"),
    "orange-blue": ("#e08214", "#2166ac"),
    "yellow-blue": ("#e6c619", "#2b4b9b"),
    "green-purple": ("#1b7837", "#762a83"),
    "teal-magenta": ("#01807e", "#c51b7d"),
}
ORBITAL_COLOR_OPTIONS: list[tuple[str, str]] = [
    ("Blue / Red — Avogadro, Jmol", "blue-red"),
    ("Orange / Blue", "orange-blue"),
    ("Yellow / Blue — journal figures", "yellow-blue"),
    ("Green / Purple", "green-purple"),
    ("Teal / Magenta", "teal-magenta"),
]
DEFAULT_ORBITAL_COLORS: str = "blue-red"


def orbital_colors(scheme: str) -> tuple[str, str]:
    """(positive, negative) hex pair for *scheme*, falling back to the default."""
    return ORBITAL_COLOR_SCHEMES.get(
        scheme, ORBITAL_COLOR_SCHEMES[DEFAULT_ORBITAL_COLORS]
    )


# Builds the viewer and registers the live-update bridge.
#
# ⚠️ The cube is embedded ONCE, as a JS string, and every 3Dmol call is made
# from it client-side. The obvious implementation — view.addModel(cube) plus two
# view.addVolumetricData(cube) from Python — embeds the payload THREE times,
# which at the 100^3 grid means ~39 MB of HTML per render (measured
# 2026-08-04). One copy is not a micro-optimisation here.
#
# Doing the work in JS is also what makes the controls live. Isovalue, opacity,
# colours and background can then be changed on the existing viewer, so the
# camera the user rotated into survives — a Python re-render cannot preserve it,
# because it replaces the whole viewer (camera state does not
# persist across atomic HTML swaps).
_ISO_VIEWER_JS = """
(function(){
  var UID="__UID__", DATA=__DATA__, FMT=__FMT__;
  var WITH_SURFACES=__WITH_SURFACES__, SCENE=__SCENE__;
  // MODE: "orbital" / "spin" draw +iso and -iso lobes; "density" draws one
  // surface; "esp" draws the density surface coloured by VOL (the potential
  // on the same grid), red = negative to blue = positive over +-range.
  var MODE=__MODE__, VOL=__VOL__, volObj=null;
  var state={iso:__ISO__, op:__OP__, pos:__POS__, neg:__NEG__, bg:__BG__, wf:__WF__,
             range:__RANGE__};
  function v(){ return window["viewer_"+UID]; }

  // NOTE: Isosurfaces are SHAPES, not surfaces. viewer.addVolumetricData() routes
  // to addIsosurface(), which does this.shapes.push(...) — so
  // removeAllSurfaces() iterates this.surfaces, finds nothing, and removes
  // nothing. Using it meant every update stacked another layer on the old one:
  // a lower isovalue engulfed the previous surface (looked like it worked), a
  // higher one hid inside it (looked dead), and stacked translucent layers read
  // as steadily more opaque. Reported 2026-08-04.
  //
  // So the shapes are tracked explicitly and removed by reference. removeShape
  // is exact; removeAllShapes() would also take out anything else ever added.
  var shapes=[];
  function surfaces(){
    // The molecule placeholder (shown before the first Generate) carries XYZ
    // text in DATA, not a cube: feeding that to addVolumetricData(...,"cube")
    // when a slider moves would draw garbage or throw (audit VIZ-8).
    if(!WITH_SURFACES){ return; }
    var vw=v(); if(!vw){ return; }
    for(var i=0;i<shapes.length;i++){
      try{ vw.removeShape(shapes[i]); }catch(e){}
    }
    shapes=[];
    if(MODE==="esp"){
      // Parse the potential once; adjustVolumeStyle keeps a VolumeData as is.
      if(!volObj){ volObj=new $3Dmol.VolumeData(VOL,"cube"); }
      shapes.push(vw.addVolumetricData(DATA,"cube",
        {isoval: state.iso, opacity: state.op, smoothness: 5, wireframe: state.wf,
         voldata: volObj,
         volscheme: {gradient: "rwb", min: -state.range, max: state.range}}));
      return;
    }
    if(MODE==="density"){
      shapes.push(vw.addVolumetricData(DATA,"cube",
        {isoval: state.iso, color: state.pos, opacity: state.op, smoothness: 5,
         wireframe: state.wf}));
      return;
    }
    // smoothness = Laplacian smoothing passes 3Dmol.js runs on the raw
    // marching-cubes mesh. Default (1) leaves visible triangle facets on the
    // lobes; the roughness is the mesh, not the grid, so more cubegen points
    // don't fix it but a few smoothing passes do (smooth lobes).
    shapes.push(vw.addVolumetricData(DATA,"cube",
      {isoval: state.iso, color: state.pos, opacity: state.op, smoothness: 5,
       wireframe: state.wf}));
    shapes.push(vw.addVolumetricData(DATA,"cube",
      {isoval: -state.iso, color: state.neg, opacity: state.op, smoothness: 5,
       wireframe: state.wf}));
  }

  function build(){
    var vw=v();
    if(!vw){ setTimeout(build,50); return; }
    vw.addModel(DATA,FMT);
    vw.setStyle({}, {__STYLE__:{}});
    if(WITH_SURFACES){ surfaces(); }
    vw.setBackgroundColor(state.bg);
    vw.zoomTo();
    __ORIENT__
    // Restore the orientation the previous viewer had, but only for the same
    // scene: carrying a camera onto a different molecule would frame it
    // arbitrarily. SCENE is the element sequence, so switching ORBITALS (or
    // going from the molecule placeholder to the first surface) keeps the
    // view while switching MOLECULES re-frames.
    // A freshly built viewer is never busy. Bumping the sequence invalidates
    // any in-flight busy(true) from the previous viewer, so a stale retry can
    // never land on this one and leave it dimmed with nothing to clear it.
    window.__quantuiIsoBusySeq=(window.__quantuiIsoBusySeq||0)+1;
    var saved=window.__quantuiIsoLastView;
    if(saved && saved.key===SCENE){
      try{ vw.setView(saved.view); }catch(e){}
    }
    vw.render();
  }

  // Called when a generate starts, i.e. the last moment this viewer exists.
  function stash(){
    var vw=v(); if(!vw){ return; }
    try{ window.__quantuiIsoLastView={key:SCENE, view:vw.getView()}; }catch(e){}
  }

  // Live update. Camera is untouched unless the caller asks for a rebuild, and
  // even then getView/setView carries it across — changing an isovalue must
  // not throw away an orientation the user chose.
  window["__quantuiIsoUpdate_"+UID] = function(opts){
    var vw=v(); if(!vw){ return false; }
    var geom=false;
    if(opts.iso!==undefined && opts.iso!==state.iso){ state.iso=opts.iso; geom=true; }
    if(opts.op!==undefined && opts.op!==state.op){ state.op=opts.op; geom=true; }
    if(opts.pos!==undefined && opts.pos!==state.pos){ state.pos=opts.pos; geom=true; }
    if(opts.neg!==undefined && opts.neg!==state.neg){ state.neg=opts.neg; geom=true; }
    // Wireframe is baked into the shape at creation (addVolumetricData), same
    // as colour/opacity above — there is no "restyle" call for an existing
    // isosurface shape, so a toggle rebuilds it like every other appearance
    // change here.
    if(opts.wf!==undefined && opts.wf!==state.wf){ state.wf=opts.wf; geom=true; }
    if(opts.range!==undefined && opts.range!==state.range){ state.range=opts.range; geom=true; }
    if(opts.bg!==undefined){ state.bg=opts.bg; vw.setBackgroundColor(state.bg); }
    if(geom){
      var cam=null;
      try{ cam=vw.getView(); }catch(e){}
      surfaces();
      if(cam){ try{ vw.setView(cam); }catch(e){} }
    }
    vw.render();
    return true;
  };
  // Last viewer to load owns the unqualified name; the bridge uses it so the
  // kernel does not have to track uids.
  window.__quantuiIsoUpdate = window["__quantuiIsoUpdate_"+UID];
  // (7) Busy state WITHOUT an output swap. Replacing the viewer with a
  // "Generating..." message collapsed the panel from ~620px to nothing, so the
  // accordion jumped and the page scrolled. Dimming the existing surface keeps
  // the layout identical and still reads as busy.
  window["__quantuiIsoBusy_"+UID] = function(on){
    if(on){ stash(); }   // (1) capture the camera before the viewer is replaced
    var host=document.getElementById("3dmolviewer_"+UID);
    if(!host){ return false; }
    host.style.transition="opacity 0.25s ease";
    host.style.opacity = on ? "0.25" : "1";
    var tag=document.getElementById("orb_busy_"+UID);
    if(tag){ tag.style.display = on ? "block" : "none"; }
    return true;
  };
  window.__quantuiIsoBusy = window["__quantuiIsoBusy_"+UID];
  window.__quantuiIsoCapture = function(transparent){
    var vw=v(); if(!vw || !vw.pngURI){ return null; }
    if(!transparent){ return vw.pngURI(); }
    // Transparent EXPORT without a transparent VIEW: drop the background,
    // capture, put it back. The user asked for the preview to stay opaque.
    var uri=null;
    try{
      vw.setBackgroundColor(state.bg, 0.0); vw.render();
      uri=vw.pngURI();
    } finally {
      vw.setBackgroundColor(state.bg, 1.0); vw.render();
    }
    return uri;
  };
  build();
})();
"""


def render_orbital_isosurface_py3dmol(
    cube_path: Path,
    *,
    isovalue: float = 0.02,
    opacity: float = 0.85,
    wireframe: bool = False,
    width: int = 760,
    height: int = 620,
    color_scheme: str = DEFAULT_ORBITAL_COLORS,
    bgcolor: str = "white",
    style: str = "stick",
    capture_class: str = "",
) -> str:
    """Interactive orbital isosurface, with live client-side controls.

    Emits an empty py3Dmol viewer plus one JS block that embeds the cube a
    single time and does all the 3Dmol work in the browser. See ``_ISO_VIEWER_JS``
    for why that matters (payload size, and camera-preserving live updates).

    Parameters
    ----------
    isovalue, opacity
        Initial surface threshold and transparency. Both are changeable live via
        ``window.__quantuiIsoUpdate`` without rebuilding the viewer.
    wireframe
        Surface finish. Re-scoped from the original
        "metallic" request after reading the vendored 3Dmol.js: Lambert
        shading has no specular term, so glossy/metallic isn't reachable on
        this backend — wireframe is what the renderer can actually do.
        Changeable live, same as isovalue/opacity, though 3Dmol.js rebuilds
        the shape to apply it (no in-place restyle for volumetric data).
    color_scheme
        Key into :data:`ORBITAL_COLOR_SCHEMES`.
    bgcolor
        Scene background. Note the EXPORT background is chosen at capture time,
        not here — see ``__quantuiIsoCapture``.
    capture_class
        CSS class of the hidden Textarea receiving PNG data URIs. Empty omits
        the Save-PNG button entirely, so it can never render with nowhere to
        deliver to.
    """
    cube_text = Path(cube_path).read_text()
    return _build_iso_viewer(
        cube_text,
        data_format="cube",
        scene_key=_scene_key(cube_text),
        with_surfaces=True,
        isovalue=isovalue,
        opacity=opacity,
        wireframe=wireframe,
        width=width,
        height=height,
        color_scheme=color_scheme,
        bgcolor=bgcolor,
        style=style,
        capture_class=capture_class,
    )


def render_surface_py3dmol(
    cube_path: Path,
    *,
    mode: str,
    esp_cube_path: Optional[Path] = None,
    esp_range: float = 0.05,
    isovalue: float = 0.002,
    opacity: float = 0.85,
    wireframe: bool = False,
    width: int = 760,
    height: int = 620,
    color_scheme: str = DEFAULT_ORBITAL_COLORS,
    bgcolor: str = "white",
    style: str = "stick",
    capture_class: str = "",
) -> str:
    """Density-type surface viewer: same viewer and live
    controls as :func:`render_orbital_isosurface_py3dmol`.

    *mode* ``"density"`` draws one surface; ``"spin"`` draws positive
    (excess alpha) and negative (excess beta) lobes in the scheme's two
    colours; ``"esp"`` colours the density surface by the potential in
    *esp_cube_path*, red (negative, electron-rich) through white to blue
    (positive, electron-poor) over ±*esp_range* a.u.
    """
    cube_text = Path(cube_path).read_text()
    vol_text = (
        Path(esp_cube_path).read_text()
        if mode == "esp" and esp_cube_path is not None
        else None
    )
    return _build_iso_viewer(
        cube_text,
        data_format="cube",
        scene_key=_scene_key(cube_text),
        with_surfaces=True,
        isovalue=isovalue,
        opacity=opacity,
        wireframe=wireframe,
        width=width,
        height=height,
        color_scheme=color_scheme,
        bgcolor=bgcolor,
        style=style,
        capture_class=capture_class,
        mode="orbital" if mode == "spin" else mode,
        voldata_text=vol_text,
        vol_range=esp_range,
    )


def esp_legend_html(esp_range: float) -> str:
    """Colour bar for an ESP map: red (−range) → white → blue (+range)."""
    kcal = esp_range * 627.5095
    return (
        '<div style="display:flex;align-items:center;gap:8px;font-size:12px;'
        'margin:4px 0">'
        f"<span>−{esp_range:.3f} a.u.<br><small>(−{kcal:.0f} kcal/mol)</small></span>"
        '<span style="display:inline-block;width:220px;height:14px;'
        "border:1px solid #999;border-radius:3px;"
        'background:linear-gradient(to right,#ff0000,#ffffff,#0000ff)"></span>'
        f"<span>+{esp_range:.3f} a.u.<br><small>(+{kcal:.0f} kcal/mol)</small></span>"
        '<span style="color:var(--q-text-secondary,#666)">red: electron-rich (attracts a + charge) · '
        "blue: electron-poor</span></div>"
    )


def _scene_key(cube_text: str) -> str:
    """Identity of the molecule in a cube, used to decide whether a saved
    camera still applies. A different orbital of the same molecule must keep
    the user's orientation, a different molecule must not.

    Keyed on the element sequence (atomic numbers in atom order), the one thing
    a cube and the XYZ molecule placeholder share: cube atom records carry Bohr
    coordinates, XYZ carries Angstrom, so hashing either form of the geometry
    meant the placeholder's camera never carried into the first isosurface
    (audit VIZ-10). See :func:`_scene_key_from_xyz`.
    """
    lines = cube_text.splitlines()
    try:
        n_atoms = abs(int(lines[2].split()[0]))
        zs = [int(float(ln.split()[0])) for ln in lines[6 : 6 + n_atoms]]
    except Exception:  # noqa: BLE001 — a bad header only costs camera reuse
        return _hash_key("".join(lines[:8]))
    return _hash_key(",".join(str(z) for z in zs))


def _hash_key(text: str) -> str:
    import hashlib

    return hashlib.sha1(text.encode()).hexdigest()[:16]


def render_molecule_placeholder_py3dmol(
    molecule: Any,
    *,
    width: int = 760,
    height: int = 620,
    bgcolor: str = "white",
    style: str = "stick",
) -> str:
    """The same viewer shell, showing only the molecule — no surfaces.

    Shown before the first Generate so the panel is never empty: the first
    isosurface then fades in over an existing viewer rather than appearing in a
    collapsed panel, and the camera the user set while inspecting the structure
    carries into the isosurface (same scene key).
    """
    xyz = (
        f"{len(molecule.atoms)}\n{molecule.get_formula()}\n"
        f"{molecule.to_xyz_string()}"
    )
    return _build_iso_viewer(
        xyz,
        data_format="xyz",
        # Keyed on the geometry, so a cube of this same molecule reuses the
        # camera the user set here.
        scene_key=_scene_key_from_xyz(xyz),
        with_surfaces=False,
        width=width,
        height=height,
        bgcolor=bgcolor,
        style=style,
    )


def _scene_key_from_xyz(xyz: str) -> str:
    """Same key as :func:`_scene_key` for an XYZ block: the element sequence
    as atomic numbers, so a cube of this molecule matches it."""
    from quantui.config import ATOMIC_NUMBERS

    zs = []
    for ln in xyz.splitlines()[2:]:
        if not ln.strip():
            continue
        sym = ln.split()[0]
        zs.append(str(ATOMIC_NUMBERS.get(sym.capitalize(), sym)))
    return _hash_key(",".join(zs))


def _build_iso_viewer(
    data_text: str,
    *,
    data_format: str,
    scene_key: str,
    with_surfaces: bool,
    isovalue: float = 0.02,
    opacity: float = 0.85,
    wireframe: bool = False,
    width: int = 760,
    height: int = 620,
    color_scheme: str = DEFAULT_ORBITAL_COLORS,
    bgcolor: str = "white",
    style: str = "stick",
    capture_class: str = "",
    mode: str = "orbital",
    voldata_text: Optional[str] = None,
    vol_range: float = 0.05,
) -> str:

    from quantui.viz_assets import coords_from_model_text, make_view, orient_js

    pos_color, neg_color = orbital_colors(color_scheme)

    view = make_view(width=width, height=height)
    view_html = view._make_html()

    m = re.search(r"3dmolviewer_(\w+)", view_html)
    if m is None:
        logger.error("could not find py3Dmol viewer id; isosurface unavailable")
        return '<p style="color:var(--q-accent-error,#b91c1c);padding:8px">Viewer could not be built.</p>'
    uid = m.group(1)

    js = (
        _ISO_VIEWER_JS.replace("__UID__", uid)
        .replace("__DATA__", _script_json(data_text))
        .replace("__FMT__", _script_json(data_format))
        .replace("__WITH_SURFACES__", "true" if with_surfaces else "false")
        .replace("__SCENE__", _script_json(scene_key))
        .replace("__ISO__", repr(float(isovalue)))
        .replace("__OP__", repr(float(opacity)))
        .replace("__WF__", "true" if wireframe else "false")
        .replace("__POS__", _script_json(pos_color))
        .replace("__NEG__", _script_json(neg_color))
        .replace("__BG__", _script_json(bgcolor))
        .replace("__STYLE__", style)
        .replace("__MODE__", _script_json(mode))
        .replace("__VOL__", _script_json(voldata_text))
        .replace("__RANGE__", repr(float(vol_range)))
        .replace(
            "__ORIENT__",
            orient_js("vw", coords_from_model_text(data_text, data_format)),
        )
    )
    busy = (
        f'<div id="orb_busy_{uid}" style="display:none;position:absolute;'
        "top:50%;left:0;right:0;transform:translateY(-50%);text-align:center;"
        'font-size:13px;color:var(--q-text-body,#334155);font-style:italic;pointer-events:none">'
        '<i class="fa fa-spinner fa-spin" aria-hidden="true"></i> Generating…</div>'
    )
    # position:relative on the wrapper so the overlay is placed against the
    # viewer rather than the page.
    body = (
        f'<div style="position:relative">{view_html}{busy}</div>'
        f"<script>{js}</script>"
    )
    if capture_class:
        body += _png_capture_controls(uid, capture_class)
    # Framed like every other 3-D viewer (theme.frame_viewer_html), so the
    # isosurface panel matches the molecule and trajectory viewers.
    return _theme.frame_viewer_html(body, width=width)


# Matches app_visualization._STEPPER_BTN_STYLE so in-viewer controls look like
# one family. Duplicated rather than imported: app_visualization imports from
# this module, and importing back would close the cycle.
_ORB_BTN_STYLE = (
    f"padding:2px 9px;border:1px solid {_theme.css.BORDER};border-radius:4px;"
    "background:var(--q-bg-panel,#f8fafc);color:var(--q-text-body,#334155);cursor:pointer;font-size:13px;line-height:1.4;"
)

# JS->kernel bridge for "save what I am looking at".
#
# Direction matters: the live log (live_log.py) pushes kernel -> JS, and there
# is no equivalent in this codebase for coming back the other way. The trick used
# here is the standard one for ipywidgets: write into a hidden Textarea's DOM
# node and dispatch an 'input' event, which the widget's own view is already
# listening for, so it syncs `value` back to the kernel like a user typing.
#
# Why a DOM button rather than the Python Button next to "Export cube": a
# Python button would need kernel -> JS -> kernel, and the kernel cannot ask
# the browser for anything synchronously. A DOM button captures and posts in
# one direction, which is also why the frame steppers are built this way.
#
# ⚠️ The capture MUST come from the live viewer, not a re-render. Camera
# state does not persist across atomic HTML swaps, so anything that
# re-renders first exports the default camera rather than the one the user
# rotated into — which is the entire value of client-side capture.
_PNG_CAPTURE_JS = """
(function(){
  var UID="__UID__", CLS="__CLS__";
  var btn=document.getElementById("orb_png_"+UID);
  if(!btn){ return; }
  btn.addEventListener("click", function(){
    var cap=window["__CAPFN__"];
    if(!cap){ btn.textContent="\\u26a0 viewer not ready"; return; }
    // Transparency is decided HERE, at capture, not by the live viewer — the
    // preview stays opaque while the exported file has no background.
    var wantAlpha=false;
    var cb=document.querySelector("."+CLS+"-transparent input");
    if(cb){ wantAlpha=!!cb.checked; }
    var uri=null;
    try{ uri=cap(wantAlpha); }catch(e){ btn.textContent="\\u26a0 capture failed"; return; }
    if(!uri){ btn.textContent="\\u26a0 capture failed"; return; }
    function findInbox(){
      var selectors=["."+CLS+" textarea","textarea."+CLS,"."+CLS+" .widget-textarea textarea"];
      for(var i=0;i<selectors.length;i++){
        var el=document.querySelector(selectors[i]);
        if(el){ return el; }
      }
      var all=document.querySelectorAll("textarea");
      for(var j=0;j<all.length;j++){
        var t=all[j];
        if(t.classList && t.classList.contains(CLS)){ return t; }
        if(t.closest && t.closest("."+CLS)){ return t; }
      }
      return null;
    }
    function deliver(tries){
      var box=findInbox();
      if(!box){
        if(tries>0){ setTimeout(function(){ deliver(tries-1); }, 50); return; }
        btn.textContent="\\u26a0 no inbox"; return;
      }
      box.value=uri;
      box.dispatchEvent(new Event("input", {bubbles:true}));
      var old=btn.textContent;
      btn.textContent="\\u2713 saved";
      setTimeout(function(){ btn.textContent=old; }, 2000);
    }
    deliver(20);
  });
})();
"""


def _png_capture_controls(
    uid: str, capture_class: str, capture_fn: str = "__quantuiIsoCapture"
) -> str:
    """A 'Save PNG' button wired to the viewer identified by *uid*.

    *capture_fn* is the name of the global JS function (already defined
    elsewhere, e.g. ``window[capture_fn] = function(transparent){...}``) that
    does the actual ``pngURI()`` capture. Defaults to the isosurface viewer's
    bare, unscoped global for backward compatibility. Callers with
    multiple live viewers of the same kind on a page (e.g. a fresh uid per
    render) must pass a uid-scoped name to avoid one viewer's button
    capturing another viewer's frame.
    """
    js = (
        _PNG_CAPTURE_JS.replace("__UID__", uid)
        .replace("__CLS__", capture_class)
        .replace("__CAPFN__", capture_fn)
    )
    return (
        f'<div style="margin:4px 0 2px;padding:0 8px 6px;font-size:13px;">'
        f'<button id="orb_png_{uid}" type="button" '
        f'title="Save this view as a PNG, exactly as you have rotated it" '
        f'style="{_ORB_BTN_STYLE}">\u2b07 Save PNG</button>'
        f"</div><script>{js}</script>"
    )


# Generic, viewer-agnostic UID-scoped capture function.
# Relocated here from app_visualization.py (2026-08-26) once a fourth viewer
# (the molecule viewer) needed it from visualization_py3dmol.py, a module
# below app_visualization.py in the import graph — this module has no
# app-level dependencies, so it is the safe common home. Unlike
# _PNG_CAPTURE_JS above (which reads live isosurface render options off the
# viewer), this one only calls pngURI() on window["viewer_"+UID] — a global
# 3Dmol.js sets for every viewer regardless of what is displayed in it — so
# it works unmodified for the reorg-geometry, trajectory, vibrational, and
# molecule viewers alike. Each caller gets its own uid-scoped
# window[capture_fn] so one render's button can never capture a different
# render's (possibly already-detached) viewer.
_GENERIC_CAPTURE_JS = """
(function(){
  var UID="__UID__";
  window["__CAPFN__"] = function(transparent){
    var vw = window["viewer_"+UID];
    if(!vw || !vw.pngURI){ return null; }
    if(!transparent){ return vw.pngURI(); }
    var uri=null;
    try{
      vw.setBackgroundColor(__BG__, 0.0); vw.render();
      uri=vw.pngURI();
    } finally {
      vw.setBackgroundColor(__BG__, 1.0); vw.render();
    }
    return uri;
  };
})();
"""


def plot_cube_isosurface(
    cube_path: Path,
    *,
    isovalue: float = 0.02,
    opacity: float = 0.4,
    width: int = 760,
    height: int = 620,
    title: Optional[str] = None,
    show_molecule: bool = False,
    show_grid: bool = True,
    scene_bgcolor: str = "white",
    axis_color: str = _CHROME["font_color"],
    max_points: Optional[int] = None,
    title_color: Optional[str] = None,
    bond_color: str = _CHROME["axis_line_color"],
):
    """
    Render an orbital isosurface from a cube file using Plotly.

    Draws both positive and negative lobes (blue / red) of the MO at
    the given *isovalue*.

    Parameters
    ----------
    cube_path : Path
        Path to a Gaussian ``.cube`` file.
    isovalue : float
        Isosurface threshold (e.g. 0.02 for orbitals).
    opacity : float
        Surface opacity (0–1).
    width, height : int
        Figure size in pixels.
    title : str, optional
        Figure title.

    Returns
    -------
    plotly.graph_objects.Figure
    """
    import plotly.graph_objects as go

    cube = parse_cube_file(cube_path)
    nx, ny, nz = cube["nx"], cube["ny"], cube["nz"]
    data = cube["data"]
    origin = cube["origin"]
    axes = cube["axes"]

    # Downsample so the browser payload + plotly.js isosurfacing stay bounded.
    # Stride each axis so the total point count stays under _MAX_ISOSURFACE_POINTS.
    total = nx * ny * nz
    stride = 1
    cap = _MAX_ISOSURFACE_POINTS if max_points is None else int(max_points)
    if total > cap:
        stride = int(np.ceil((total / cap) ** (1.0 / 3.0)))
    data = data[::stride, ::stride, ::stride]

    # Build coordinate grids (Bohr), strided to match the downsampled volume.
    x = origin[0] + np.arange(nx)[::stride] * axes[0, 0]
    y = origin[1] + np.arange(ny)[::stride] * axes[1, 1]
    z = origin[2] + np.arange(nz)[::stride] * axes[2, 2]
    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")

    fig = go.Figure()

    # Both lobes in a single trace (half the payload of two): surfaces at
    # -isovalue (red) and +isovalue (blue), via a step colorscale split at the
    # midpoint of [-isovalue, +isovalue].
    fig.add_trace(
        go.Isosurface(
            x=X.flatten(),
            y=Y.flatten(),
            z=Z.flatten(),
            value=data.flatten(),
            isomin=-isovalue,
            isomax=isovalue,
            surface_count=2,
            opacity=opacity,
            colorscale=[
                [0.0, "rgb(222,45,38)"],
                [0.5, "rgb(222,45,38)"],
                [0.5, "rgb(49,130,189)"],
                [1.0, "rgb(49,130,189)"],
            ],
            cmin=-isovalue,
            cmax=isovalue,
            showscale=False,
            name=f"±{isovalue}",
            caps=dict(x_show=False, y_show=False, z_show=False),
        )
    )

    if show_molecule and cube["atoms"]:
        overlay = _build_molecule_overlay_data(cube["atoms"])
        if overlay["bond_x"]:
            fig.add_trace(
                go.Scatter3d(
                    x=overlay["bond_x"],
                    y=overlay["bond_y"],
                    z=overlay["bond_z"],
                    mode="lines",
                    line=dict(color=bond_color, width=6),
                    name="Bonds",
                    showlegend=False,
                    hoverinfo="skip",
                )
            )
        fig.add_trace(
            go.Scatter3d(
                x=overlay["atom_x"],
                y=overlay["atom_y"],
                z=overlay["atom_z"],
                mode="markers",
                marker=dict(
                    size=overlay["atom_sizes"],
                    color=overlay["atom_colors"],
                    opacity=1.0,
                    line=dict(color=bond_color, width=1),
                ),
                text=overlay["atom_labels"],
                hovertemplate="%{text}<extra></extra>",
                name="Atoms",
                showlegend=False,
            )
        )

    fig.update_layout(
        width=width,
        height=height,
        title=dict(
            text=title or "Molecular Orbital Isosurface",
            font=dict(color=title_color or axis_color),
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=0, r=0, t=48, b=0),
        font=dict(color=axis_color),
        scene=dict(
            xaxis=dict(
                title="X (Bohr)",
                showgrid=show_grid,
                showbackground=show_grid,
                zeroline=False,
                color=axis_color,
            ),
            yaxis=dict(
                title="Y (Bohr)",
                showgrid=show_grid,
                showbackground=show_grid,
                zeroline=False,
                color=axis_color,
            ),
            zaxis=dict(
                title="Z (Bohr)",
                showgrid=show_grid,
                showbackground=show_grid,
                zeroline=False,
                color=axis_color,
            ),
            bgcolor=scene_bgcolor,
            aspectmode="data",
        ),
    )

    return fig


# ── Orbital gallery ──────────────────────────────────────────────────────────
#
# A grid of small viewers for the orbitals around the HOMO-LUMO gap, so a
# student can compare them side by side. Each tile is its own minimal 3Dmol
# viewer (none of the main viewer's page-wide hooks), and the tiles share one
# camera: rotating one rotates them all.

#: Cube grid for gallery tiles: coarse on purpose (several cubes per click,
#: each embedded in the page); the main viewer is for close inspection.
GALLERY_GRID = 32

_SUBSCRIPT = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")


def pretty_irrep(label: str) -> str:
    """'3a1' → '3a₁', '1b2g' → '1b₂g': digits after a letter become subscripts."""
    return re.sub(
        r"(?<=[A-Za-z])(\d+)", lambda m: m.group(1).translate(_SUBSCRIPT), label
    )


def compact_cube_text(cube_text: str, digits: int = 4) -> str:
    """The same cube with its grid values written to *digits* significant figures.

    Gallery tiles embed their cubes in the page; PySCF writes ``%13.5E``, and
    four figures are plenty for a thumbnail isosurface. Header and atom lines
    are kept as written.
    """
    lines = cube_text.splitlines()
    n_atoms = int(lines[2].split()[0])
    header = 6 + abs(n_atoms) + (1 if n_atoms < 0 else 0)
    values = np.array(" ".join(lines[header:]).split(), dtype=float)
    fmt = f"{{:.{max(1, digits - 1)}e}}"
    body = [
        " ".join(fmt.format(v) for v in values[i : i + 6])
        for i in range(0, len(values), 6)
    ]
    return "\n".join(lines[:header] + body) + "\n"


#: "Orbitals each side of the gap" choices for the gallery.
GALLERY_SPANS = (2, 3, 4)


@dataclass
class GalleryTile:
    """One gallery viewer: a two-line caption and the cube to draw."""

    label: str
    caption: str
    cube_text: str
    detail: str = ""


def gallery_orbital_indices(n_occ: int, n_total: int, each_side: int = 3) -> list:
    """``[(label, index), …]`` from HOMO−(n−1) up to LUMO+(n−1), clipped to range.

    Labels use a true minus sign (HOMO−1), matching the energy diagram.
    """
    out = []
    for k in range(each_side - 1, -1, -1):
        idx = n_occ - 1 - k
        if 0 <= idx < n_total:
            out.append(("HOMO" if k == 0 else f"HOMO−{k}", idx))
    for k in range(each_side):
        idx = n_occ + k
        if 0 <= idx < n_total:
            out.append(("LUMO" if k == 0 else f"LUMO+{k}", idx))
    return out


def gallery_caption(
    label: str,
    index: int,
    energy_hartree: Optional[float],
    irrep: Optional[str] = None,
) -> Tuple[str, str]:
    """``("HOMO−1 · 3a₁", "−0.552 Eh (−15.02 eV) · MO 3")``; unknown parts omitted.

    ``index`` is the 0-based array index; the caption shows the 1-based MO
    number the diagram's hover and the "By index" input use (audit VIZ-5).
    """
    title = f"{label} · {pretty_irrep(irrep)}" if irrep else label
    detail = []
    if energy_hartree is not None:
        e = float(energy_hartree)
        detail.append(f"{e:.3f} Eh ({e * 27.211386245988:.2f} eV)".replace("-", "−"))
    detail.append(f"MO {int(index) + 1}")
    return title, " · ".join(detail)


_GALLERY_TILE_JS = """
(function(){
  var UID="__UID__", GROUP="__GROUP__", DATA=__DATA__;
  var ISO=__ISO__, POS=__POS__, NEG=__NEG__, BG=__BG__;
  function build(){
    var vw=window["viewer_"+UID];
    if(!vw){ setTimeout(build,50); return; }
    vw.addModel(DATA,"cube");
    vw.setStyle({}, {stick:{radius:0.12}});
    vw.addVolumetricData(DATA,"cube",{isoval: ISO, color: POS, opacity: 0.85, smoothness: 5});
    vw.addVolumetricData(DATA,"cube",{isoval: -ISO, color: NEG, opacity: 0.85, smoothness: 5});
    vw.setBackgroundColor(BG);
    vw.zoomTo();
    __ORIENT__
    vw.render();
    // One camera for the whole gallery: link this viewer both ways with
    // every tile already built in the same group.
    var reg=(window.__quantuiGallery=window.__quantuiGallery||{});
    var peers=(reg[GROUP]=reg[GROUP]||[]);
    for(var i=0;i<peers.length;i++){
      try{ vw.linkViewer(peers[i]); peers[i].linkViewer(vw); }catch(e){}
    }
    if(peers.length){ try{ vw.setView(peers[0].getView()); vw.render(); }catch(e){} }
    peers.push(vw);
  }
  build();
})();
"""


_GALLERY_VIEWER_JS = """<script>
(function(){
  function mk(){
    if(typeof $3Dmolpromise === 'undefined' || !$3Dmolpromise){ setTimeout(mk,50); return; }
    $3Dmolpromise.then(function(){
      window["viewer___UID__"] = $3Dmol.createViewer(
        document.getElementById("3dmolviewer___UID__"), {backgroundColor: __BG__});
    });
  }
  mk();
})();
</script>"""


def build_orbital_gallery_html(
    tiles: List[GalleryTile],
    *,
    isovalue: float = 0.02,
    color_scheme: str = DEFAULT_ORBITAL_COLORS,
    bgcolor: str = "white",
    tile_px: int = 230,
    columns: Optional[int] = None,
) -> str:
    """HTML grid of small linked orbital viewers (one per tile).

    *columns* defaults to two rows' worth (occupied above, virtual below for an
    even split), at most four.
    """
    import html as _html
    import uuid

    from quantui.viz_assets import coords_from_model_text, make_view, orient_js

    if not tiles:
        return '<p style="padding:8px">No orbitals to show.</p>'
    if columns is None:
        columns = min(4, max(1, -(-len(tiles) // 2)))
    pos, neg = orbital_colors(color_scheme)
    group = uuid.uuid4().hex[:10]
    cells = []
    for n, tile in enumerate(tiles):
        if n == 0:
            # The first tile carries the (vendored, offline) 3Dmol.js loader;
            # the others reuse the page's $3Dmolpromise instead of embedding
            # the ~0.7 MB library again each.
            view_html = make_view(width=tile_px, height=tile_px)._make_html()
            m = re.search(r"3dmolviewer_(\w+)", view_html)
            if m is None:
                return '<p style="padding:8px">Viewer could not be built.</p>'
            uid = m.group(1)
        else:
            uid = f"g{group}{n}"
            view_html = (
                f'<div id="3dmolviewer_{uid}" style="position:relative;'
                f'width:{int(tile_px)}px;height:{int(tile_px)}px"></div>'
                + _GALLERY_VIEWER_JS.replace("__UID__", uid).replace(
                    "__BG__", _script_json(bgcolor)
                )
            )
        js = (
            _GALLERY_TILE_JS.replace("__UID__", uid)
            .replace("__GROUP__", group)
            .replace("__DATA__", _script_json(tile.cube_text))
            .replace("__ISO__", repr(float(isovalue)))
            .replace("__POS__", _script_json(pos))
            .replace("__NEG__", _script_json(neg))
            .replace("__BG__", _script_json(bgcolor))
            .replace(
                "__ORIENT__",
                orient_js("vw", coords_from_model_text(tile.cube_text, "cube")),
            )
        )
        cells.append(
            '<div class="quantui-gallery-tile" style="display:flex;'
            'flex-direction:column;align-items:center">'
            f'<div style="font-size:12px;font-weight:600;margin:2px 0 0;'
            f'text-align:center">{_html.escape(tile.caption)}</div>'
            f'<div style="font-size:12px;margin:0 0 2px;text-align:center;'
            f'min-height:14px">{_html.escape(tile.detail)}</div>'
            f"{view_html}<script>{js}</script></div>"
        )
    return (
        f'<div class="quantui-orbital-gallery" data-group="{group}" '
        f'style="display:grid;grid-template-columns:repeat({int(columns)},'
        f'{int(tile_px) + 8}px);gap:8px;justify-content:start">'
        + "".join(cells)
        + "</div>"
        '<p style="font-size:12px;margin:4px 0 0">Drag any tile: all tiles turn '
        "together. Coarse grid for speed; use Generate above for a detailed "
        "view of one orbital.</p>"
    )


# ── Frontier-orbital cubes saved with a result ─────────────────────────────
#
# The Viewer (desktop installer and browser build) has no PySCF, so it cannot
# evaluate an orbital on a grid: a result stores only the basis-set *name*.
# When a calculation's orbitals are saved, the HOMO and LUMO (each spin, for
# unrestricted results) are therefore also written as gzipped cubes at the
# Isosurface panel's default grid, about 0.4 MB each, and the Viewer draws
# those. Density, ESP and other orbitals still need the full app.

#: Folder inside a result directory holding the saved cubes.
FRONTIER_CUBES_DIR = "frontier_cubes"
#: Set to 0 to skip writing them (large batch campaigns).
FRONTIER_CUBES_ENV = "QUANTUI_FRONTIER_CUBES"


def _frontier_targets(mo_occ: Any) -> List[Tuple[str, str, int]]:
    """``(spin, label, index)`` for each HOMO/LUMO in *mo_occ*."""
    occ = np.asarray(mo_occ, dtype=float)
    spins = [("alpha", occ[0]), ("beta", occ[1])] if occ.ndim == 2 else [("", occ)]
    out: List[Tuple[str, str, int]] = []
    for spin, row in spins:
        filled = np.nonzero(row > 0.5)[0]
        if not len(filled):
            continue
        homo = int(filled[-1])
        out.append((spin, "HOMO", homo))
        if homo + 1 < len(row):
            out.append((spin, "LUMO", homo + 1))
    return out


def save_frontier_cubes(
    result_dir: Path,
    *,
    mol_atom: list,
    mol_basis: str,
    mo_coeff: Any,
    mo_occ: Any,
    method: str = "",
) -> List[str]:
    """Write the HOMO/LUMO cubes for the Viewer; return their labels.

    Needs PySCF (the full app or a batch job). Never raises: a result is
    complete without them.
    """
    import gzip
    import json
    import os
    import tempfile

    if os.environ.get(FRONTIER_CUBES_ENV, "1").strip().lower() in ("0", "false", "no"):
        return []
    labels: List[str] = []
    try:
        targets = _frontier_targets(mo_occ)
        charge, spin = infer_charge_and_spin(mol_atom, mo_occ, basis=mol_basis)
        coeff = np.asarray(mo_coeff)
        out_dir = Path(result_dir) / FRONTIER_CUBES_DIR
        entries = []
        grid = ISO_RESOLUTION_PRESETS[DEFAULT_ISO_RESOLUTION]
        with tempfile.TemporaryDirectory() as tmp:
            for spin_name, label, index in targets:
                c = coeff[1] if spin_name == "beta" else coeff
                cube = Path(tmp) / "mo.cube"
                generate_cube_from_arrays(
                    mol_atom,
                    mol_basis,
                    c,
                    index,
                    cube,
                    nx=grid,
                    ny=grid,
                    nz=grid,
                    charge=charge,
                    spin=spin,
                    method=method,
                )
                name = f"{spin_name or 'mo'}_{index}.cube.gz"
                text = compact_cube_text(cube.read_text())
                out_dir.mkdir(exist_ok=True)
                (out_dir / name).write_bytes(gzip.compress(text.encode(), 6))
                full = f"{label} ({spin_name[0]})" if spin_name else label
                entries.append(
                    {"label": full, "index": index, "spin": spin_name, "file": name}
                )
                labels.append(full)
        if entries:
            (out_dir / "index.json").write_text(
                json.dumps({"grid": grid, "orbitals": entries}, indent=1)
            )
    except Exception as exc:  # noqa: BLE001 — optional extra for the Viewer
        logger.info("Frontier cubes not saved (%s)", exc)
    return labels


def _frontier_index(result_dir: Path) -> List[dict]:
    import json

    try:
        data = json.loads(
            (Path(result_dir) / FRONTIER_CUBES_DIR / "index.json").read_text()
        )
        return [e for e in data.get("orbitals", []) if isinstance(e, dict)]
    except (OSError, ValueError, AttributeError):
        return []


def frontier_cube_labels(result_dir: Path) -> List[str]:
    """Labels of the cubes saved with *result_dir* (e.g. ``["HOMO", "LUMO"]``)."""
    return [str(e.get("label")) for e in _frontier_index(result_dir)]


def load_frontier_cube(
    result_dir: Path, orbital_index: int, *, beta: bool, dest: Path
) -> bool:
    """Write the saved cube for *orbital_index* to *dest*; False if none."""
    import gzip

    spins = ("beta",) if beta else ("alpha", "")
    for entry in _frontier_index(result_dir):
        try:
            entry_index = int(entry.get("index", -1))
        except (TypeError, ValueError):  # malformed index.json entry
            continue
        if entry_index != int(orbital_index):
            continue
        if entry.get("spin", "") not in spins:
            continue
        name = str(entry.get("file", ""))
        if not name or Path(name).name != name or name in (".", ".."):
            # index.json comes with the results folder; a path in it must
            # not reach outside frontier_cubes/.
            return False
        try:
            raw = (Path(result_dir) / FRONTIER_CUBES_DIR / name).read_bytes()
            Path(dest).write_text(gzip.decompress(raw).decode())
        except (OSError, KeyError, ValueError):
            return False
        return True
    return False
