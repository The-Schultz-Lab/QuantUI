"""Contour map of a 2-D relaxed scan (PES Scan panel).

Pure Plotly figure construction, no widgets, so the panel and the tests share
one builder. The map shows energy relative to the lowest grid point
(kcal/mol); a marker sits on every computed grid point and carries the
point's index (``customdata``), which is what a click sends to the
Trajectory panel to show that geometry.
"""

from __future__ import annotations

import math
from typing import Any, List, Optional

import plotly.graph_objects as go

from quantui.theme import PLOT_DATA_COLORS


def _none_if_nan(v: float) -> Optional[float]:
    return float(v) if math.isfinite(v) else None


def build_pes_2d_figure(result: Any, *, link_hint: bool = True) -> go.Figure:
    """Contour + grid-point markers for a :class:`PESScan2DResult`-like object.

    x is coordinate 1 (``values1``), y is coordinate 2 (``values2``); the
    flattened point index of grid cell ``(i, j)`` is ``i * len(values2) + j``.
    """
    v1: List[float] = [float(v) for v in result.values1]
    v2: List[float] = [float(v) for v in result.values2]
    n2 = len(v2)
    rel = result.energies_relative_kcal_grid  # [i][j]
    grid = result.energies_grid
    a1, a2 = result.axis1, result.axis2
    click = " — click to view geometry" if link_hint else ""

    # Plotly's z is indexed [row = y][column = x].
    z = [[_none_if_nan(rel[i][j]) for i in range(len(v1))] for j in range(n2)]

    fig = go.Figure()
    fig.add_trace(
        go.Contour(
            x=v1,
            y=v2,
            z=z,
            name="ΔE",
            colorscale="Viridis",
            contours=dict(coloring="heatmap", showlabels=True),
            line=dict(width=0.5),
            connectgaps=False,
            colorbar=dict(title=dict(text="ΔE / kcal mol⁻¹", side="right")),
            hoverinfo="skip",
        )
    )

    ok_x: List[float] = []
    ok_y: List[float] = []
    ok_idx: List[int] = []
    ok_hover: List[str] = []
    bad_x: List[float] = []
    bad_y: List[float] = []
    bad_hover: List[str] = []
    for i, x in enumerate(v1):
        for j, y in enumerate(v2):
            flat = i * n2 + j
            head = f"{a1.name} = {x:.4f} {a1.unit}<br>{a2.name} = {y:.4f} {a2.unit}<br>"
            e = grid[i][j]
            if math.isfinite(e):
                ok_x.append(x)
                ok_y.append(y)
                ok_idx.append(flat)
                ok_hover.append(
                    head + f"ΔE = {rel[i][j]:.3f} kcal/mol<br>E = {e:.8f} Ha<br>"
                    f"Point {flat + 1}/{len(v1) * n2}{click}"
                )
            else:
                bad_x.append(x)
                bad_y.append(y)
                bad_hover.append(head + "<b>failed to converge</b>")

    if ok_x:
        fig.add_trace(
            go.Scatter(
                x=ok_x,
                y=ok_y,
                customdata=ok_idx,
                mode="markers",
                name="Grid points",
                marker=dict(
                    size=7,
                    color="rgba(255,255,255,0.85)",
                    line=dict(color="#1f2937", width=1),
                ),
                hovertext=ok_hover,
                hoverinfo="text",
            )
        )
        best = min(
            range(len(ok_idx)), key=lambda k: grid[ok_idx[k] // n2][ok_idx[k] % n2]
        )
        fig.add_trace(
            go.Scatter(
                x=[ok_x[best]],
                y=[ok_y[best]],
                customdata=[ok_idx[best]],
                mode="markers",
                name="Minimum",
                marker=dict(
                    # Dark outline: the gold star alone is lost on the
                    # light end of the colour scale.
                    size=16,
                    color="#ca8a04",
                    symbol="star",
                    line=dict(width=1.5, color="#1c1915"),
                ),
                hovertext=[ok_hover[best] + "<br><b>Minimum energy</b>"],
                hoverinfo="text",
            )
        )
    if bad_x:
        fig.add_trace(
            go.Scatter(
                x=bad_x,
                y=bad_y,
                mode="markers",
                name="Failed",
                marker=dict(size=11, color=PLOT_DATA_COLORS["red"], symbol="x"),
                hovertext=bad_hover,
                hoverinfo="text",
            )
        )

    fig.update_layout(
        xaxis_title=a1.label,
        yaxis_title=a2.label,
        height=460,
        margin=dict(l=70, r=20, t=30, b=55),
        hovermode="closest",
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=1.01, x=0.0),
    )
    return fig


def click_link_js(div_id: str, n2: int) -> str:
    """Script sending a clicked grid point to the Trajectory panel.

    With the workspace on, the click also reaches the kernel (a hidden inbox,
    ``app_pane_views.pes_pick_js``), which shows the point in the viewer pane.

    A marker carries its point index in ``customdata``; a click on the map
    itself reports ``pointIndex = [row (coordinate 2), column (coordinate
    1)]``, which is turned into the same index.
    """
    from quantui.app_pane_views import pes_pick_js

    return (
        """
<script>
(function(){
  var N2=__N2__;
  function attach(){
    var gd=document.getElementById("__DIV__");
    if(!gd || !gd.on){ setTimeout(attach,100); return; }
    gd.on("plotly_click", function(ev){
      if(!ev.points||!ev.points.length) return;
      var pt=ev.points[0], i=null;
      if(typeof pt.customdata==="number"){ i=pt.customdata; }
      else if(Array.isArray(pt.pointIndex) && pt.pointIndex.length===2){
        i=pt.pointIndex[1]*N2+pt.pointIndex[0];
      }
      if(i!==null && window.__quantuiTrajGoTo){ window.__quantuiTrajGoTo(i); }
      if(i!==null){ __PANE_PICK__ }
    });
  }
  attach();
})();
</script>""".replace("__N2__", str(int(n2)))
        .replace("__DIV__", div_id)
        .replace("__PANE_PICK__", pes_pick_js("i"))
    )
