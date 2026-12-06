"""Trajectory, Geometries and PES Scan drive the workspace pane's viewer
(DEC-036: pane viewer, controls in the panel).

Mirrors ``test_app_pane_views.py``: the viewer moves into the pane with the
"Showing … — Back to structure" banner, the panel keeps a note, and the same
lifecycle (collapse / new result / pick mode → the structure). New here: the
stepper is built in two halves, the viewer for the pane and the controls for
the panel, and a PES-plot click reaches the kernel through a hidden inbox.

Widget-level checks; the browser side (the pane viewer following the
panel's stepper, a click on a plotted point) needs a Voila look.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from quantui.app_pane_views import (
    GEOMETRIES,
    PES_PICK_INBOX_CLASS,
    PES_SCAN,
    TRAJECTORY,
    claim,
    holder,
    show_pes_point,
)
from quantui.molecule import Molecule

pytest.importorskip("py3Dmol")

WATER = [[0.0, 0.0, 0.117], [0.0, 0.757, -0.469], [0.0, -0.757, -0.469]]


def _water() -> Molecule:
    return Molecule(["O", "H", "H"], WATER)


def _make_app(tmp_path, monkeypatch, *, workspace: bool = True):
    path = tmp_path / "settings.json"
    path.write_text(
        json.dumps({"_schema_version": 1, "ui": {"workspace_layout": workspace}})
    )
    monkeypatch.setenv("QUANTUI_SETTINGS_PATH", str(path))
    from quantui.app import QuantUIApp

    return QuantUIApp()


@pytest.fixture
def app(tmp_path, monkeypatch):
    return _make_app(tmp_path, monkeypatch)


@pytest.fixture
def app_off(tmp_path, monkeypatch):
    return _make_app(tmp_path, monkeypatch, workspace=False)


def _walk(w):
    yield w
    for c in getattr(w, "children", ()):
        yield from _walk(c)


def _in(root, widget) -> bool:
    return any(w is widget for w in _walk(root))


def _count(root, widget) -> int:
    return sum(1 for w in _walk(root) if w is widget)


def _html(out) -> str:
    return "".join(o["data"]["text/html"] for o in out.outputs)


def _acc(app, name):
    return app._ana_accordions[app._ana_panel_names.index(name)]


def _available(app, *names):
    for name in names:
        app._activate_ana_panel(name, auto_select=False)


def _traj_result(n: int = 3):
    frames = [
        Molecule(["H", "H"], [[0.0, 0.0, 0.0], [0.0, 0.0, 0.70 + 0.02 * k]])
        for k in range(n)
    ]
    return SimpleNamespace(
        trajectory=frames,
        energies_hartree=[-1.0 - 0.01 * k for k in range(n)],
        formula="H2",
    )


def _pending_trajectory(app, n: int = 3):
    """Like a populate step: data waiting for the panel to open."""
    _available(app, TRAJECTORY)
    res = _traj_result(n)
    app._pending_traj_result = res
    app._last_traj_result = res
    return res


def _geoms():
    return [
        {
            "label": "R_neutral — neutral optimized",
            "atoms": ["H", "H"],
            "coordinates": [[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]],
            "note": "E_neutral(R_neutral)",
        },
        {
            "label": "R_cation — cation optimized",
            "atoms": ["H", "H"],
            "coordinates": [[0.0, 0.0, 0.0], [0.0, 0.0, 0.80]],
            "note": "E_cation(R_cation)",
        },
    ]


def _with_geometries(app):
    from quantui.app_analysis import render_reorg_geometries

    _available(app, GEOMETRIES)
    app._reorg_geometries = _geoms()
    render_reorg_geometries(app)


# ---------------------------------------------------------------------------
# The split builders
# ---------------------------------------------------------------------------


class TestViewerParts:
    def test_trajectory_halves(self):
        from quantui.app_visualization import build_trajectory_viewer_parts

        xyz = ["2\nH2\nH 0 0 0\nH 0 0 0.74", "2\nH2\nH 0 0 0\nH 0 0 0.70"]
        parts = build_trajectory_viewer_parts(xyz, formula="H2")
        # One fragment for the single-column layout: viewer + stepper.
        assert "3dmolviewer_" in parts.combined and "st_play_" in parts.combined
        # The pane half has no buttons, and follows the panel's stepper.
        assert "3dmolviewer_" in parts.viewer
        assert "st_play_" not in parts.viewer
        assert "__quantuiStepCur_" in parts.viewer
        # The panel half: buttons, slider, label; no viewer of its own.
        for el in ("st_prev_", "st_play_", "st_next_", "st_slider_", "st_lbl_"):
            assert el in parts.controls
        assert '<div id="3dmolviewer_' not in parts.controls
        uid = parts.viewer.split("3dmolviewer_", 1)[1].split('"', 1)[0]
        assert f"st_play_{uid}" in parts.controls

    def test_trajectory_start_frame(self):
        from quantui.app_visualization import build_trajectory_viewer_parts

        xyz = ["2\nH2\nH 0 0 0\nH 0 0 0.7"] * 4
        parts = build_trajectory_viewer_parts(xyz, start_index=1)
        assert "START=1" in parts.viewer
        assert "Step 1 / 3" in parts.controls
        clamped = build_trajectory_viewer_parts(xyz, start_index=99)
        assert "START=3" in clamped.viewer

    def test_static_structure_has_no_controls(self):
        from quantui.app_visualization import build_trajectory_viewer_parts

        parts = build_trajectory_viewer_parts(["2\nH2\nH 0 0 0\nH 0 0 0.74"])
        assert parts.controls == ""
        assert parts.viewer == parts.combined

    def test_reorg_halves(self):
        from quantui.app_visualization import build_reorg_geometry_viewer_parts

        parts = build_reorg_geometry_viewer_parts(_geoms())
        assert "st_ab_" in parts.combined
        assert "st_ab_" not in parts.viewer and "st_ab_" in parts.controls
        assert "START=0" in parts.viewer
        assert build_reorg_geometry_viewer_parts(_geoms()[:1]).controls == ""
        empty = build_reorg_geometry_viewer_parts([])
        assert "No geometries available" in empty.combined

    def test_combined_fragment_is_unchanged(self):
        """The single-column viewer and exports keep the old fragment."""
        import re

        from quantui.app_visualization import (
            build_trajectory_viewer_html,
            build_trajectory_viewer_parts,
        )

        xyz = ["2\nH2\nH 0 0 0\nH 0 0 0.74", "2\nH2\nH 0 0 0\nH 0 0 0.70"]

        def norm(h):
            return re.sub(r"\d{8,}", "UID", h)

        assert norm(build_trajectory_viewer_html(xyz, formula="H2")) == norm(
            build_trajectory_viewer_parts(xyz, formula="H2").combined
        )

    def test_a_parked_viewer_is_not_reported_as_failed(self):
        """Controls without their viewer on the page (pane shows the
        structure) must not say the 3D viewer failed to load."""
        from quantui.app_visualization import _STEPPER_JS

        tail = _STEPPER_JS.split("else if(t>200)", 1)[1]
        assert 'document.getElementById("3dmolviewer_"+UID)' in tail
        assert 'window["__quantuiStepCur_"+UID]=cur;' in _STEPPER_JS


# ---------------------------------------------------------------------------
# Trajectory
# ---------------------------------------------------------------------------


class TestTrajectory:
    def test_opening_the_panel_plays_in_the_pane(self, app):
        _pending_trajectory(app)
        acc = _acc(app, TRAJECTORY)
        acc.selected_index = 0
        assert holder(app) == TRAJECTORY
        assert app._ws_body.children[0] is app._traj_viewer_output
        assert "Trajectory" in app._pv_banner_text.value
        # The panel: energy chart and controls stay, the viewer is a note.
        assert not _in(acc, app._traj_viewer_output)
        assert _in(acc, app._pv_notes[TRAJECTORY][0])
        assert _in(acc, app._traj_controls_output)
        assert app._traj_controls_output.layout.display == ""
        assert "st_play_" in _html(app._traj_controls_output)
        assert "st_play_" not in _html(app._traj_viewer_output)
        assert "Step or play it" in app._pv_notes[TRAJECTORY][1].value
        # One viewer: the pane's copy is the only one.
        assert _count(app._ws_shell, app._traj_viewer_output) == 1

    def test_controls_hide_while_the_pane_shows_the_structure(self, app):
        _pending_trajectory(app)
        _acc(app, TRAJECTORY).selected_index = 0
        app._pv_back_btn.click()
        assert holder(app) == ""
        assert app._ws_body.children[0] is app._ana_viewer_row
        assert app._traj_controls_output.layout.display == "none"
        # "Show in viewer" brings it (and the controls) back.
        note_btn = app._pv_notes[TRAJECTORY][2]
        assert note_btn.layout.display == ""
        note_btn.click()
        assert holder(app) == TRAJECTORY
        assert app._traj_controls_output.layout.display == ""

    def test_collapsing_the_panel_releases(self, app):
        _pending_trajectory(app)
        acc = _acc(app, TRAJECTORY)
        acc.selected_index = 0
        acc.selected_index = None
        assert holder(app) == ""
        assert not _in(app._ws_pane, app._traj_viewer_output)

    def test_rerender_while_in_the_pane_keeps_one_viewer(self, app):
        res = _pending_trajectory(app)
        acc = _acc(app, TRAJECTORY)
        acc.selected_index = 0
        app._show_opt_trajectory(res)  # e.g. a theme switch
        assert holder(app) == TRAJECTORY
        assert app._ws_body.children[0] is app._traj_viewer_output
        assert not _in(acc, app._traj_viewer_output)
        assert _count(app._ws_shell, app._traj_viewer_output) == 1
        assert _count(acc, app._pv_notes[TRAJECTORY][0]) == 1

    def test_new_result_gives_the_pane_back_and_drops_the_viewer(self, app):
        from quantui.app import _AnalysisContext

        _pending_trajectory(app)
        _acc(app, TRAJECTORY).selected_index = 0
        ctx = _AnalysisContext(
            calc_type="nmr", formula="H2O", method="RHF", basis="STO-3G"
        )
        app._apply_analysis_context(ctx)
        assert holder(app) == ""
        assert app._ws_body.children[0] is app._ana_viewer_row
        assert app._traj_viewer_output.outputs == ()
        assert app._traj_controls_output.outputs == ()

    def test_pick_mode_takes_the_structure_back(self, app):
        app._set_molecule(_water())
        _pending_trajectory(app)
        _acc(app, TRAJECTORY).selected_index = 0
        app.root_tab.selected_index = app._tab_index("calculate")
        app.calc_type_dd.value = "PES Scan"
        assert holder(app) == ""
        assert claim(app, TRAJECTORY) is False

    def test_another_panel_replaces_it(self, app):
        _pending_trajectory(app)
        _available(app, "Vibrational")
        _acc(app, TRAJECTORY).selected_index = 0
        claim(app, "Vibrational")
        assert holder(app) == "Vibrational"
        assert not _in(app._ws_pane, app._traj_viewer_output)
        assert app._traj_controls_output.layout.display == "none"

    def test_fallback_keeps_the_viewer_with_its_stepper(self, app_off):
        _pending_trajectory(app_off)
        acc = _acc(app_off, TRAJECTORY)
        acc.selected_index = 0
        assert holder(app_off) == ""
        assert _in(acc, app_off._traj_viewer_output)
        assert "st_play_" in _html(app_off._traj_viewer_output)
        assert app_off._traj_controls_output.outputs == ()
        assert not _in(acc, app_off._pv_notes[TRAJECTORY][0])

    def test_workspace_toggle_rebuilds_the_halves(self, app):
        _pending_trajectory(app)
        acc = _acc(app, TRAJECTORY)
        acc.selected_index = 0
        app.workspace_layout_cb.value = False
        assert holder(app) == ""
        assert _in(acc, app._traj_viewer_output)
        assert "st_play_" in _html(app._traj_viewer_output)
        assert app._traj_controls_output.outputs == ()
        assert app._traj_controls_output.layout.display == ""
        app.workspace_layout_cb.value = True
        assert not _in(acc, app._traj_viewer_output)
        assert _in(acc, app._pv_notes[TRAJECTORY][0])
        assert "st_play_" not in _html(app._traj_viewer_output)
        assert "st_play_" in _html(app._traj_controls_output)


# ---------------------------------------------------------------------------
# Geometries (reorganization energy)
# ---------------------------------------------------------------------------


class TestGeometries:
    def test_opening_the_panel_claims(self, app):
        _with_geometries(app)
        acc = _acc(app, GEOMETRIES)
        acc.selected_index = 0
        assert holder(app) == GEOMETRIES
        assert app._ws_body.children[0] is app._reorg_geom_output
        assert "Relaxation geometries" in app._pv_banner_text.value
        assert "st_ab_" in _html(app._reorg_controls_output)
        assert "st_ab_" not in _html(app._reorg_geom_output)
        assert app._reorg_controls_output.layout.display == ""
        acc.selected_index = None
        assert holder(app) == ""

    def test_switching_the_view_claims_and_relabels(self, app):
        _with_geometries(app)
        app._reorg_view_toggle.value = "overlay"
        assert holder(app) == GEOMETRIES
        assert "Relaxation overlay" in app._pv_banner_text.value
        # The overlay has no stepper.
        assert app._reorg_controls_output.outputs == ()
        app._reorg_view_toggle.value = "step"
        assert "Relaxation geometries" in app._pv_banner_text.value
        assert "st_ab_" in _html(app._reorg_controls_output)

    def test_populating_does_not_claim(self, app):
        app._pv_suppress = True  # as while a result is applied
        try:
            _with_geometries(app)
            app._reorg_view_toggle.value = "overlay"
        finally:
            app._pv_suppress = False
        assert holder(app) == ""

    def test_fallback(self, app_off):
        _with_geometries(app_off)
        acc = _acc(app_off, GEOMETRIES)
        app_off._reorg_view_toggle.value = "overlay"
        app_off._reorg_view_toggle.value = "step"
        assert _in(acc, app_off._reorg_geom_output)
        assert "st_ab_" in _html(app_off._reorg_geom_output)
        assert app_off._reorg_controls_output.outputs == ()


# ---------------------------------------------------------------------------
# PES Scan: a click on a point shows its geometry in the pane
# ---------------------------------------------------------------------------


def _pes_ready(app, n: int = 4):
    _pending_trajectory(app, n)
    _available(app, PES_SCAN)
    from quantui.app_pane_views import set_pes_linked

    set_pes_linked(app, True)


class TestPesScan:
    def test_the_note_takes_the_hint_place(self, app, app_off):
        acc = _acc(app, PES_SCAN)
        assert _in(acc, app._pv_notes[PES_SCAN][0])
        assert not _in(acc, app._pes_plot_hint)
        acc_off = _acc(app_off, PES_SCAN)
        assert _in(acc_off, app_off._pes_plot_hint)
        assert not _in(acc_off, app_off._pv_notes[PES_SCAN][0])

    def test_opening_the_panel_keeps_the_structure(self, app):
        _pes_ready(app)
        _acc(app, PES_SCAN).selected_index = 0
        assert holder(app) == ""

    def test_a_click_builds_and_shows_the_point(self, app):
        _pes_ready(app)
        assert app._traj_viewer_output.outputs == ()
        app._pv_pes_inbox.value = "2 1700000000000"
        assert holder(app) == PES_SCAN
        assert app._ws_body.children[0] is app._traj_viewer_output
        # Built on the clicked point, though the Trajectory panel never opened.
        assert "START=2" in _html(app._traj_viewer_output)
        assert "Scan geometry" in app._pv_banner_text.value
        assert "PES Scan panel" in app._pv_banner_text.value
        assert "Click another point" in app._pv_notes[PES_SCAN][1].value
        assert app._traj_controls_output.layout.display == ""

    def test_further_clicks_do_not_rebuild(self, app):
        _pes_ready(app)
        show_pes_point(app, 1)
        first = app._traj_viewer_output.outputs
        app._pv_pes_inbox.value = "3 1700000000001"
        assert holder(app) == PES_SCAN
        assert app._traj_viewer_output.outputs is first

    def test_then_opening_trajectory_keeps_the_same_viewer(self, app):
        _pes_ready(app)
        show_pes_point(app, 1)
        first = app._traj_viewer_output.outputs
        _acc(app, TRAJECTORY).selected_index = 0
        assert holder(app) == TRAJECTORY
        assert app._ws_body.children[0] is app._traj_viewer_output
        assert app._traj_viewer_output.outputs is first
        assert _count(app._ws_shell, app._traj_viewer_output) == 1

    def test_collapsing_the_pes_panel_releases(self, app):
        _pes_ready(app)
        acc = _acc(app, PES_SCAN)
        acc.selected_index = 0
        show_pes_point(app, 0)
        acc.selected_index = None
        assert holder(app) == ""

    def test_unlinked_profile_hides_the_note(self, app):
        from quantui.app_pane_views import set_pes_linked

        _pes_ready(app)
        set_pes_linked(app, False)
        assert app._pv_notes[PES_SCAN][0].layout.display == "none"
        set_pes_linked(app, True)
        assert app._pv_notes[PES_SCAN][0].layout.display == ""

    def test_the_inbox_sits_in_the_note(self, app):
        assert app._pv_pes_inbox in app._pv_notes[PES_SCAN][0].children
        assert PES_PICK_INBOX_CLASS in app._pv_pes_inbox._dom_classes

    def test_garbage_in_the_inbox_is_ignored(self, app):
        _pes_ready(app)
        app._pv_pes_inbox.value = "not-a-number"
        assert holder(app) == ""

    def test_no_pane_without_the_workspace(self, app_off):
        _pes_ready(app_off)
        assert show_pes_point(app_off, 1) is False
        assert holder(app_off) == ""

    def test_new_result_forgets_the_link(self, app):
        from quantui.app import _AnalysisContext

        _pes_ready(app)
        show_pes_point(app, 1)
        ctx = _AnalysisContext(
            calc_type="nmr", formula="H2O", method="RHF", basis="STO-3G"
        )
        app._apply_analysis_context(ctx)
        assert holder(app) == ""
        assert app._pv_pes_linked is False


class TestPesClickScripts:
    def test_1d_profile_posts_the_click(self, app):
        from quantui.pes_scan import PESScanResult

        res = PESScanResult(
            scan_type="bond",
            atom_indices=[0, 1],
            scan_parameter_values=[0.7, 0.8, 0.9],
            energies_hartree=[-1.0, -1.1, -1.05],
            coordinates_list=[],
            formula="H2",
            method="RHF",
            basis="STO-3G",
            converged_all=True,
        )
        app._show_pes_scan_result(res)
        html = _html(app._pes_plot_html)
        assert "__quantuiTrajGoTo" in html
        assert PES_PICK_INBOX_CLASS in html
        assert app._pv_pes_linked is True

    def test_1d_star_carries_its_point_index(self, app):
        from quantui.pes_scan import PESScanResult

        res = PESScanResult(
            scan_type="bond",
            atom_indices=[0, 1],
            scan_parameter_values=[0.7, 0.8, 0.9],
            energies_hartree=[-1.0, -1.1, -1.05],
            coordinates_list=[],
            formula="H2",
            method="RHF",
            basis="STO-3G",
            converged_all=True,
        )
        app._show_pes_scan_result(res)
        star = next(t for t in app._last_pes_fig.data if t.marker.symbol == "star")
        # The minimum is scan point 1; a click on the star opens that point.
        assert list(star.customdata) == [1]
        # Markers without an index (failed points) open nothing.
        assert 'typeof pt.customdata!=="number"' in _html(app._pes_plot_html)

    def test_2d_map_posts_the_click(self):
        from quantui.pes_scan_2d_plot import click_link_js

        js = click_link_js("quantui-pes-plot", 3)
        assert "__quantuiTrajGoTo" in js
        assert PES_PICK_INBOX_CLASS in js
        assert "Date.now()" in js  # a repeat click is a change too
