"""Persistent molecule workspace: two-pane layout, view toolbar, atom list,
status footer and atom-list ↔ 3D selection sync (quantui/app_workspace.py).

Widget-level and HTML-content checks. The browser side (row click → inbox,
sticky pane, narrow-window stacking) is checked with a headless browser and
in Voilà; see the module docstring.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from quantui.app_workspace import (
    ATOM_LIST_CLASS,
    atom_list_html,
    job_state,
    selection_text,
    viewer_render_kwargs,
)
from quantui.molecule import Molecule
from quantui.user_settings import UserSettings
from quantui.visualization_py3dmol import PY3DMOL_AVAILABLE

WATER = [[0.0, 0.0, 0.117], [0.0, 0.757, -0.469], [0.0, -0.757, -0.469]]


def _water() -> Molecule:
    return Molecule(["O", "H", "H"], WATER)


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setenv("QUANTUI_SETTINGS_PATH", str(tmp_path / "settings.json"))
    from quantui.app import QuantUIApp

    return QuantUIApp()


def _walk(w):
    yield w
    for c in getattr(w, "children", ()):
        yield from _walk(c)


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------


class TestAtomListHtml:
    def test_one_row_per_atom_with_1_based_index(self):
        html = atom_list_html(_water())
        assert html.count("<tr data-atom=") == 3
        assert '<tr data-atom="0"><td>1</td><td>O</td>' in html
        assert "0.7570" in html and "-0.4690" in html

    def test_picked_rows_are_highlighted_with_pick_order(self):
        html = atom_list_html(_water(), [2, 0])
        assert '<tr data-atom="2" class="is-picked">' in html
        assert '<tr data-atom="0" class="is-picked">' in html
        assert '<tr data-atom="1">' in html
        assert '<span class="quantui-ws-pick">1</span>3' in html
        assert '<span class="quantui-ws-pick">2</span>1' in html

    def test_charge_columns_only_when_present_and_matching(self):
        assert "Mulliken" not in atom_list_html(_water())
        html = atom_list_html(_water(), mulliken=[-0.8, 0.4, 0.4], npa=[-0.9, 0.45])
        assert "q Mulliken" in html and "-0.800" in html and "+0.400" in html
        assert "q NPA" not in html  # wrong length → no column
        html = atom_list_html(_water(), npa=[-0.9, 0.45, 0.45])
        assert "q NPA" in html and "+0.450" in html

    def test_row_click_writes_to_the_measure_inbox(self):
        # Same transport as a viewer click: one Python path for both.
        from quantui.app_measurement import MEASURE_INBOX_CLASS

        html = atom_list_html(_water())
        assert f".{MEASURE_INBOX_CLASS} textarea" in html
        assert "tr[data-atom]" in html
        assert "dispatchEvent(new Event('input',{bubbles:true}))" in html
        # The handler sits in a "-quoted attribute: no double quotes inside.
        handler = html.split('onclick="', 1)[1].split('">', 1)[0]
        assert '"' not in handler

    def test_no_molecule(self):
        assert "No structure" in atom_list_html(None)


class TestSelectionText:
    def test_none(self):
        assert "none" in selection_text(_water(), [])

    def test_single_atom_shows_coordinates(self):
        assert selection_text(_water(), [1]) == "Selected: H2 (0.000, 0.757, -0.469 Å)"

    def test_chain_shows_the_measurement(self):
        text = selection_text(_water(), [1, 0])
        assert text.startswith("Selected: H2 → O1 (")
        assert "Å" in text


class TestJobState:
    @staticmethod
    def _app(running=False, states=("done", "done", "pending", "pending")):
        return SimpleNamespace(
            _calc_running=running,
            calc_type_dd=SimpleNamespace(value="Frequency"),
            step_progress=SimpleNamespace(_states=list(states)),
        )

    def test_idle(self):
        assert job_state(self._app())[0] == "idle"

    def test_running_names_the_calc(self):
        key, label = job_state(self._app(running=True))
        assert key == "running" and "Frequency" in label

    def test_done_and_failed(self):
        assert job_state(self._app(states=["done"] * 4))[0] == "done"
        assert job_state(self._app(states=["done", "done", "fail", "pending"]))[0] == (
            "failed"
        )


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------


class TestSetting:
    def test_default_on(self):
        assert UserSettings().ui.workspace_layout is True

    def test_round_trip_and_junk(self, tmp_path):
        path = tmp_path / "settings.json"
        s = UserSettings()
        s.ui.workspace_layout = False
        s.save(path)
        assert UserSettings.load(path).ui.workspace_layout is False
        path.write_text(
            json.dumps({"_schema_version": 1, "ui": {"workspace_layout": "no"}})
        )
        assert UserSettings.load(path).ui.workspace_layout is True


# ---------------------------------------------------------------------------
# App layout
# ---------------------------------------------------------------------------


class TestLayout:
    def test_default_is_two_panes(self, app):
        assert app._ws_enabled is True
        # Tabs first in the DOM (keyboard order, UX-26); CSS draws the pane
        # on the left (order: -1).
        assert app._ws_row.children == (app._ws_main, app._ws_pane)
        assert app.root_tab in app._ws_main.children
        assert app._ws_viewer_block in app._ws_pane.children
        # Moved, not copied: one Analysis viewer, now outside the tab.
        assert app._analysis_mol_output not in list(_walk(app.analysis_tab_panel))
        assert app._analysis_mol_output in list(_walk(app._ws_pane))
        assert app._ws_footer in app._ws_shell.children

    def test_panels_stay_in_the_analysis_tab(self, app):
        for acc in app._ana_accordions:
            assert acc in app.analysis_tab_panel.children

    def test_setting_off_restores_the_single_column(self, app, tmp_path):
        app.workspace_layout_cb.value = False
        assert app._ws_row.children == (app._ws_main,)
        kids = list(app.analysis_tab_panel.children)
        assert kids.index(app._ws_viewer_block) == (
            kids.index(app._analysis_context_lbl) + 1
        )
        assert app._ws_pane.children == ()
        saved = json.loads((tmp_path / "settings.json").read_text())
        assert saved["ui"]["workspace_layout"] is False
        app.workspace_layout_cb.value = True
        assert app._ws_viewer_block in app._ws_pane.children
        assert app._ws_viewer_block not in app.analysis_tab_panel.children

    def test_setting_off_at_startup(self, tmp_path, monkeypatch):
        path = tmp_path / "s.json"
        path.write_text(
            json.dumps({"_schema_version": 1, "ui": {"workspace_layout": False}})
        )
        monkeypatch.setenv("QUANTUI_SETTINGS_PATH", str(path))
        from quantui.app import QuantUIApp

        app = QuantUIApp()
        assert app.workspace_layout_cb.value is False
        assert app._ws_viewer_block in app.analysis_tab_panel.children
        assert viewer_render_kwargs(app).get("width") is None

    def test_viewer_is_smaller_in_the_pane(self, app):
        from quantui.config import WORKSPACE_VIEWER_WIDTH

        assert viewer_render_kwargs(app)["width"] == WORKSPACE_VIEWER_WIDTH

    def test_viewer_mode_gets_the_workspace_too(self, tmp_path, monkeypatch):
        monkeypatch.setenv("QUANTUI_SETTINGS_PATH", str(tmp_path / "settings.json"))
        from quantui.app import QuantUIApp

        app = QuantUIApp(viewer=True)
        assert app._ws_viewer_block in app._ws_pane.children


class TestToolbar:
    def test_style_is_one_source_of_truth(self, app):
        app._ws_style_tb.value = "stick"
        assert app.viz_style_dd.value == "stick" and app._viz_style == "stick"
        app.viz_style_dd.value = "line"
        assert app._ws_style_tb.value == "line"

    def test_backend_toggle_moved_into_the_toolbar(self, app):
        if app.viz_backend_toggle_ana is None:
            pytest.skip("only one 3D backend installed")
        assert app.viz_backend_toggle_ana in app._ws_toolbar.children
        hits = [
            w for w in _walk(app._ws_viewer_block) if w is app.viz_backend_toggle_ana
        ]
        assert len(hits) == 1

    def test_labels_toggle_drives_atom_indices(self, app):
        assert viewer_render_kwargs(app)["show_atom_indices"] is False
        app._ws_labels_tb.value = True
        assert viewer_render_kwargs(app)["show_atom_indices"] is True


# ---------------------------------------------------------------------------
# Viewer content + selection sync
# ---------------------------------------------------------------------------


class TestViewerContent:
    def test_input_is_previewed_before_a_result(self, app):
        app._set_molecule(_water())
        assert app._ws_source == "input"
        assert app._analysis_displayed_molecule is app._molecule
        assert len(app._analysis_mol_output.outputs) == 1
        assert "Input structure" in app._ws_caption.value
        assert "Atoms (3)" in app._ws_atom_count.value
        assert "(input)" in app._ws_footer.value

    def test_result_takes_over_and_is_not_replaced_by_a_new_input(self, app):
        app._set_molecule(_water())
        result_mol = _water()
        app._show_result_3d(result_mol, extra_output=app._analysis_mol_output)
        assert app._ws_source == "result"
        assert app._analysis_displayed_molecule is result_mol
        app._set_molecule(Molecule(["H", "H"], [[0, 0, 0], [0, 0, 0.74]]))
        assert app._analysis_displayed_molecule is result_mol
        assert "Atoms (3)" in app._ws_atom_count.value

    def test_no_preview_in_the_single_column_layout(self, app):
        app.workspace_layout_cb.value = False
        app._set_molecule(_water())
        assert app._analysis_displayed_molecule is None

    def test_charges_appear_for_a_result_only(self, app):
        app._set_molecule(_water())
        app._last_mulliken_charges = [-0.8, 0.4, 0.4]
        from quantui.app_workspace import refresh_workspace

        refresh_workspace(app)
        assert "Mulliken" not in app._ws_atom_html.value  # input preview
        app._show_result_3d(_water(), extra_output=app._analysis_mol_output)
        assert "q Mulliken" in app._ws_atom_html.value


class TestSelectionSync:
    def test_pick_highlights_row_and_footer(self, app):
        app._set_molecule(_water())
        app._measure_inbox.value = "1"  # viewer click or row click
        assert app._measure_picks == [1]
        assert '<tr data-atom="1" class="is-picked">' in app._ws_atom_html.value
        assert "Selected: H2" in app._ws_footer.value

    def test_clear_button(self, app):
        app._set_molecule(_water())
        app._measure_inbox.value = "0"
        app._ws_atom_clear_btn.click()
        assert app._measure_picks == []
        assert "is-picked" not in app._ws_atom_html.value
        assert "Selected: none" in app._ws_footer.value

    def test_style_and_labels_keep_the_selection(self, app):
        app._set_molecule(_water())
        app._measure_inbox.value = "0"
        app._measure_inbox.value = "2"
        app._ws_style_tb.value = "stick"
        app._ws_labels_tb.value = True
        assert app._measure_picks == [0, 2]

    def test_new_input_clears_the_selection(self, app):
        app._set_molecule(_water())
        app._measure_inbox.value = "0"
        app._set_molecule(_water())
        assert app._measure_picks == []

    @pytest.mark.skipif(not PY3DMOL_AVAILABLE, reason="py3Dmol not installed")
    def test_kept_picks_are_redrawn_on_the_new_viewer(self):
        from quantui.app_measurement import finalize_analysis_html
        from quantui.visualization_py3dmol import render_molecule_html
        from quantui.viz_backend_router import VizBackend

        app = SimpleNamespace(_measure_picks=[0, 2])
        html = render_molecule_html(_water(), backend="py3dmol")
        kept = finalize_analysis_html(app, html, VizBackend.PY3DMOL, keep_picks=True)
        assert "var INITIAL=[0, 2];" in kept
        assert app._measure_picks == [0, 2]
        fresh = finalize_analysis_html(app, html, VizBackend.PY3DMOL)
        assert "var INITIAL=[];" in fresh
        assert app._measure_picks == []


class TestFooter:
    def test_job_state_follows_the_run_state(self, app):
        app._set_molecule(_water())
        assert "Idle" in app._ws_footer.value
        app._calc_running = True
        app.run_btn.disabled = True  # what _begin_run_lock does
        assert "Running" in app._ws_footer.value
        app._calc_running = False
        app.step_progress.fail(2, "boom")
        assert "Failed" in app._ws_footer.value

    def test_charge_and_multiplicity(self, app):
        app._set_molecule(_water())
        assert "charge 0 · mult 1" in app._ws_footer.value


def test_atom_list_class_is_styled():
    from quantui.app_workspace import WORKSPACE_CSS

    assert f".{ATOM_LIST_CLASS} tr.is-picked" in WORKSPACE_CSS
    assert "@media (max-width:" in WORKSPACE_CSS
    assert "position: sticky" in WORKSPACE_CSS


def test_turning_the_layout_off_drops_the_input_preview(app):
    app._set_molecule(_water())
    app._measure_inbox.value = "0"
    app.workspace_layout_cb.value = False
    assert app._analysis_displayed_molecule is None
    assert app._analysis_mol_output.outputs == ()
    assert app._measure_picks == []
    app.workspace_layout_cb.value = True
    assert app._analysis_displayed_molecule is app._molecule


def test_toolbar_is_the_fixed_head_of_the_pane(app):
    # Only the body (viewer, measurement, atom list) scrolls inside the
    # height-capped pane; the toolbar + caption head stays visible.
    from quantui.app_workspace import BODY_CLASS, HEAD_CLASS, WORKSPACE_CSS

    assert app._ws_viewer_block.children == (app._ws_head, app._ws_body)
    assert app._ws_toolbar in app._ws_head.children
    assert app._ws_caption in app._ws_head.children
    assert app._ana_viewer_row in app._ws_body.children
    assert app._ws_atom_box in app._ws_body.children
    assert HEAD_CLASS in app._ws_head._dom_classes
    assert BODY_CLASS in app._ws_body._dom_classes
    body_rule = WORKSPACE_CSS.split(f".{BODY_CLASS} {{", 1)[1].split("}", 1)[0]
    assert "overflow-y: auto" in body_rule


def test_selection_scroll_moves_only_the_atom_list():
    # scrollIntoView would also scroll the pane body, moving the viewer away
    # from the pointer while atoms are being clicked in it.
    from quantui.app_workspace import _SCROLL_PUSH_JS

    assert "scrollIntoView" not in _SCROLL_PUSH_JS
    assert "scrollTop" in _SCROLL_PUSH_JS
