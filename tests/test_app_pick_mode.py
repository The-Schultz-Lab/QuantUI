"""Pick modes on the workspace viewer (quantui/app_pick_mode.py).

With the two-pane workspace on, the Calculate tab has no viewer of its own:
Edit Structure and PES scan click-to-pick work through the pane's viewer, in
an explicit pick mode (measure / edit / scan), one at a time. With the
workspace off, the Calculate viewer and its tool wiring are unchanged.

Widget-level and HTML-content checks; the browser side (a click reaching the
tool's inbox, the overlay) is checked headlessly and in Voilà.
"""

from __future__ import annotations

import json

import pytest

from quantui.app_pick_mode import (
    BANNER_CLASS,
    MODE_EDIT,
    MODE_MEASURE,
    MODE_SCAN,
    banner_text,
    pick_mode,
)
from quantui.molecule import Molecule
from quantui.visualization_py3dmol import PY3DMOL_AVAILABLE

WATER = [[0.0, 0.0, 0.117], [0.0, 0.757, -0.469], [0.0, -0.757, -0.469]]

needs_py3dmol = pytest.mark.skipif(
    not PY3DMOL_AVAILABLE, reason="py3Dmol not installed"
)


def _water() -> Molecule:
    return Molecule(["O", "H", "H"], WATER)


def _make_app(tmp_path, monkeypatch, *, workspace: bool = True):
    path = tmp_path / "settings.json"
    if not workspace:
        path.write_text(
            json.dumps({"_schema_version": 1, "ui": {"workspace_layout": False}})
        )
    monkeypatch.setenv("QUANTUI_SETTINGS_PATH", str(path))
    from quantui.app import QuantUIApp

    app = QuantUIApp()
    if PY3DMOL_AVAILABLE:
        # The pick wiring is py3Dmol-only; pin the backend so the tests do
        # not depend on which viewers happen to be installed.
        app._viz_backend_preference = "py3dmol"
    app._set_molecule(_water())
    return app


@pytest.fixture
def app(tmp_path, monkeypatch):
    return _make_app(tmp_path, monkeypatch)


@pytest.fixture
def app_off(tmp_path, monkeypatch):
    return _make_app(tmp_path, monkeypatch, workspace=False)


def _html(out) -> str:
    return "".join(
        o.get("data", {}).get("text/html", "")
        for o in out.outputs
        if o.get("output_type") == "display_data"
    )


def _pane(app) -> str:
    return _html(app._analysis_mol_output)


# ---------------------------------------------------------------------------
# One viewer
# ---------------------------------------------------------------------------


class TestOneViewer:
    def test_calculate_tab_has_no_viewer_of_its_own(self, app):
        assert app.viz_output.layout.display == "none"
        assert app.viz_output.outputs == ()
        assert app.viz_style_dd.layout.display == "none"
        if app.viz_backend_toggle is not None:
            assert app.viz_backend_toggle.layout.display == "none"
        # Still in the tree (hidden, not removed): the layout can come back.
        assert app.viz_output in app.mol_input_container.children
        assert app._analysis_displayed_molecule is app._molecule

    def test_tools_never_render_the_hidden_viewer(self, app):
        app._edit_accordion.selected_index = 0
        app.calc_type_dd.value = "PES Scan"
        app._viz_style = "stick"
        app._rerender_3d_views(keep_picks=True)
        assert app.viz_output.outputs == ()

    def test_off_keeps_the_calculate_viewer(self, app_off):
        assert app_off.viz_output.layout.display in ("", None)
        assert "<div" in _html(app_off.viz_output)
        assert app_off._ws_pick_banner.layout.display == "none"

    def test_turning_the_layout_off_brings_the_viewer_back(self, app):
        from quantui.app_workspace import apply_workspace_layout

        apply_workspace_layout(app, False)
        assert app.viz_output.layout.display == ""
        assert "<div" in _html(app.viz_output)
        apply_workspace_layout(app, True)
        assert app.viz_output.layout.display == "none"
        assert app.viz_output.outputs == ()


# ---------------------------------------------------------------------------
# Edit Structure
# ---------------------------------------------------------------------------


class TestEditMode:
    def test_starts_in_measure_mode(self, app):
        assert pick_mode(app) == MODE_MEASURE
        assert app._ws_pick_banner.layout.display == "none"
        assert BANNER_CLASS in app._ws_pick_banner._dom_classes

    def test_opening_edit_structure_switches_the_mode(self, app):
        app._edit_accordion.selected_index = 0
        assert pick_mode(app) == MODE_EDIT
        assert app._ws_pick_banner.layout.display == ""
        assert "Clicking picks atoms for <b>Edit Structure</b>" in (
            app._ws_pick_banner_html.value
        )
        assert app._ws_pick_btn.description == "Done"
        from quantui.app_workspace import viewer_render_kwargs

        assert viewer_render_kwargs(app)["show_atom_indices"] is True

    @needs_py3dmol
    def test_clicks_go_to_the_edit_inbox_not_measure(self, app):
        app._edit_accordion.selected_index = 0
        html = _pane(app)
        assert "quantui-edit-pick-inbox" in html
        assert "quantui-measure-inbox" not in html.split("<script>")[-1]

    def test_picks_show_in_the_list_and_footer(self, app):
        app._edit_accordion.selected_index = 0
        app._edit_pick_inbox.value = "0"
        app._edit_pick_inbox.value = "1"
        assert app._edit_atoms_txt.value == "1 2"
        assert app._measure_picks == []
        rows = app._ws_atom_html.value
        assert '<tr data-atom="0" class="is-picked">' in rows
        assert '<tr data-atom="1" class="is-picked">' in rows
        # A row click goes to the edit inbox too.
        assert ".quantui-edit-pick-inbox textarea" in rows
        assert "Picking for Edit Structure" in app._ws_footer.value
        assert "O1 → H2" in app._ws_footer.value

    def test_typed_atoms_also_update_the_list(self, app):
        app._edit_accordion.selected_index = 0
        app._edit_atoms_txt.value = "3"
        assert '<tr data-atom="2" class="is-picked">' in app._ws_atom_html.value

    @needs_py3dmol
    def test_an_edit_redraws_the_pane_with_the_new_structure(self, app):
        from quantui.app_structure_edit import on_set_bond

        app._edit_accordion.selected_index = 0
        app._edit_atoms_txt.value = "1 2"
        app._edit_value.value = 1.10
        on_set_bond(app)
        assert app._analysis_displayed_molecule is app._molecule
        html = _pane(app)
        assert "quantui-edit-pick-inbox" in html
        assert "var INITIAL=[0, 1];" in html  # picks redrawn on the new viewer

    def test_clear_selection_clears_the_edit_picks(self, app):
        app._edit_accordion.selected_index = 0
        app._edit_atoms_txt.value = "1 2"
        app._ws_atom_clear_btn.click()
        assert app._edit_atoms_txt.value == ""

    @needs_py3dmol
    def test_done_closes_the_panel_and_restores_measuring(self, app):
        app._edit_accordion.selected_index = 0
        app._ws_pick_btn.click()
        assert app._edit_accordion.selected_index is None
        assert pick_mode(app) == MODE_MEASURE
        assert app._ws_pick_banner.layout.display == "none"
        assert "quantui-measure-inbox" in _pane(app)
        assert "quantui-edit-pick-inbox" not in _pane(app)

    def test_closing_the_panel_also_leaves(self, app):
        app._edit_accordion.selected_index = 0
        app._edit_accordion.selected_index = None
        assert pick_mode(app) == MODE_MEASURE

    def test_measure_readout_says_measuring_is_off(self, app):
        app._edit_accordion.selected_index = 0
        assert "Measuring is off" in app._measure_readout.value
        app._measure_clear_btn.click()  # still on screen in the pane
        assert "Measuring is off" in app._measure_readout.value
        app._edit_accordion.selected_index = None
        assert "Measuring is off" not in app._measure_readout.value


# ---------------------------------------------------------------------------
# PES scan
# ---------------------------------------------------------------------------


class TestScanMode:
    def test_pes_scan_switches_the_mode(self, app):
        app.calc_type_dd.value = "PES Scan"
        assert pick_mode(app) == MODE_SCAN
        text = app._ws_pick_banner_html.value
        assert "Clicking picks atoms for <b>the PES scan</b>" in text
        assert "2 atoms for a bond" in text

    @needs_py3dmol
    def test_clicks_fill_the_scan_atoms(self, app):
        app.calc_type_dd.value = "PES Scan"
        assert "quantui-pes-pick-inbox" in _pane(app)
        app._scan_pick_inbox.value = "2"
        app._scan_pick_inbox.value = "0"
        assert (app._scan_atom1.value, app._scan_atom2.value) == (3, 1)
        assert '<tr data-atom="2" class="is-picked">' in app._ws_atom_html.value
        assert ".quantui-pes-pick-inbox textarea" in app._ws_atom_html.value
        assert "Picking for PES scan" in app._ws_footer.value

    def test_banner_follows_the_scan_type(self, app):
        app.calc_type_dd.value = "PES Scan"
        app._scan_type_dd.value = "Angle"
        assert "3 atoms for an angle" in app._ws_pick_banner_html.value

    def test_done_pauses_and_pick_atoms_resumes(self, app):
        app.calc_type_dd.value = "PES Scan"
        app._ws_pick_btn.click()
        assert pick_mode(app) == MODE_MEASURE
        state, text, label = banner_text(app)
        assert state == "paused" and label == "Pick atoms"
        assert "is-paused" in app._ws_pick_banner._dom_classes
        app._ws_pick_btn.click()
        assert pick_mode(app) == MODE_SCAN
        assert "is-paused" not in app._ws_pick_banner._dom_classes

    def test_choosing_pes_scan_again_ends_a_pause(self, app):
        app.calc_type_dd.value = "PES Scan"
        app._ws_pick_btn.click()
        app.calc_type_dd.value = "Single Point"
        assert app._ws_pick_banner.layout.display == "none"
        app.calc_type_dd.value = "PES Scan"
        assert pick_mode(app) == MODE_SCAN

    def test_leaving_pes_scan_leaves_the_mode(self, app):
        app.calc_type_dd.value = "PES Scan"
        app.calc_type_dd.value = "Single Point"
        assert pick_mode(app) == MODE_MEASURE


# ---------------------------------------------------------------------------
# Exactly one mode; where and when
# ---------------------------------------------------------------------------


class TestSwitching:
    @needs_py3dmol
    def test_edit_wins_over_scan_and_closing_it_hands_over(self, app):
        app.calc_type_dd.value = "PES Scan"
        app._edit_accordion.selected_index = 0
        assert pick_mode(app) == MODE_EDIT
        html = _pane(app)
        assert "quantui-edit-pick-inbox" in html
        assert "quantui-pes-pick-inbox" not in html
        app._ws_pick_btn.click()  # Done → Edit Structure closes
        assert pick_mode(app) == MODE_SCAN
        assert "quantui-pes-pick-inbox" in _pane(app)

    def test_only_on_the_calculate_tab(self, app):
        app._edit_accordion.selected_index = 0
        app.root_tab.selected_index = app._tab_index("analysis")
        assert pick_mode(app) == MODE_MEASURE
        assert app._ws_pick_banner.layout.display == "none"
        app.root_tab.selected_index = app._tab_index("calculate")
        assert pick_mode(app) == MODE_EDIT

    def test_a_shown_result_comes_back_after_picking(self, app):
        result = _water()
        app._show_result_3d(result, extra_output=app._analysis_mol_output)
        app._ws_result_label = "H2O · Single Point"
        app._edit_accordion.selected_index = 0
        assert app._analysis_displayed_molecule is app._molecule
        assert "Input structure" in app._ws_caption.value
        app._edit_accordion.selected_index = None
        assert app._analysis_displayed_molecule is result
        assert app._ws_source == "result"
        assert "H2O · Single Point" in app._ws_caption.value

    def test_a_new_result_pauses_picking(self, app):
        app.calc_type_dd.value = "PES Scan"
        result = _water()
        app._show_result_3d(result, extra_output=app._analysis_mol_output)
        assert pick_mode(app) == MODE_MEASURE
        assert app._ws_pick_paused is True
        assert app._analysis_displayed_molecule is result
        assert "quantui-pes-pick-inbox" not in _pane(app)
        # Going away and back does not undo the pause …
        app.root_tab.selected_index = app._tab_index("analysis")
        app.root_tab.selected_index = app._tab_index("calculate")
        assert pick_mode(app) == MODE_MEASURE
        # … the banner's button does.
        app._ws_pick_btn.click()
        assert pick_mode(app) == MODE_SCAN

    def test_style_change_keeps_the_tool_wiring(self, app):
        app._edit_accordion.selected_index = 0
        app._edit_atoms_txt.value = "2"
        app.viz_style_dd.value = "stick"
        assert pick_mode(app) == MODE_EDIT
        if PY3DMOL_AVAILABLE:
            assert "quantui-edit-pick-inbox" in _pane(app)
            assert "var INITIAL=[1];" in _pane(app)

    def test_layout_off_leaves_the_mode_and_the_calculate_viewer_takes_over(self, app):
        from quantui.app_workspace import apply_workspace_layout

        app._edit_accordion.selected_index = 0
        apply_workspace_layout(app, False)
        assert pick_mode(app) == MODE_MEASURE
        assert app._ws_pick_banner.layout.display == "none"
        if PY3DMOL_AVAILABLE:
            assert "quantui-edit-pick-inbox" in _html(app.viz_output)
        apply_workspace_layout(app, True)
        assert pick_mode(app) == MODE_EDIT

    def test_switching_to_plotlymol_updates_the_banner(self, app):
        if app.viz_backend_toggle_ana is None:
            pytest.skip("only one 3D backend installed")
        app._edit_accordion.selected_index = 0
        app._set_viz_preference("plotlymol", persist=False)
        assert pick_mode(app) == MODE_EDIT
        assert "needs the py3Dmol viewer" in app._ws_pick_banner_html.value
        app._set_viz_preference("py3dmol", persist=False)
        assert "Clicking picks atoms" in app._ws_pick_banner_html.value

    def test_plotlymol_banner_explains_typing(self, app):
        app._edit_accordion.selected_index = 0
        app._ws_pick_backend = "plotlymol"
        state, text, _label = banner_text(app)
        assert state == "active"
        assert "needs the py3Dmol viewer" in text


# ---------------------------------------------------------------------------
# Workspace off: unchanged
# ---------------------------------------------------------------------------


class TestWorkspaceOff:
    @needs_py3dmol
    def test_edit_structure_wires_the_calculate_viewer(self, app_off):
        before = _pane(app_off)
        app_off._edit_accordion.selected_index = 0
        assert pick_mode(app_off) == MODE_MEASURE
        assert "quantui-edit-pick-inbox" in _html(app_off.viz_output)
        assert _pane(app_off) == before  # the Analysis viewer is untouched

    @needs_py3dmol
    def test_pes_scan_wires_the_calculate_viewer(self, app_off):
        app_off.calc_type_dd.value = "PES Scan"
        assert pick_mode(app_off) == MODE_MEASURE
        assert "quantui-pes-pick-inbox" in _html(app_off.viz_output)
        app_off._scan_pick_inbox.value = "2"
        app_off._scan_pick_inbox.value = "0"
        assert (app_off._scan_atom1.value, app_off._scan_atom2.value) == (3, 1)

    def test_banner_never_shows(self, app_off):
        app_off._edit_accordion.selected_index = 0
        app_off.calc_type_dd.value = "PES Scan"
        assert app_off._ws_pick_banner.layout.display == "none"


# ---------------------------------------------------------------------------
# Calculation setup dialog
# ---------------------------------------------------------------------------


class TestSetupDialog:
    def test_hint_still_says_to_close_the_dialog_to_pick(self, app):
        assert "close the dialog first" in app._sd_hint.value

    def test_scan_picks_work_once_the_dialog_closes(self, app):
        from quantui.app_setup_dialog import close_setup_dialog, open_setup_dialog

        open_setup_dialog(app)
        app.calc_type_dd.value = "PES Scan"  # chosen inside the dialog
        assert pick_mode(app) == MODE_SCAN
        close_setup_dialog(app)
        assert pick_mode(app) == MODE_SCAN
        app._scan_pick_inbox.value = "1"
        app._scan_pick_inbox.value = "2"
        assert (app._scan_atom1.value, app._scan_atom2.value) == (2, 3)


def test_banner_css_uses_theme_variables():
    from quantui.app_pick_mode import PICK_BANNER_CSS
    from quantui.app_workspace import WORKSPACE_CSS

    assert PICK_BANNER_CSS in WORKSPACE_CSS
    assert "#" not in PICK_BANNER_CSS.split("*/", 1)[1]
