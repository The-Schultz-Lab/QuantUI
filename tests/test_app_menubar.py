"""Menu bar and calculation-setup dialog (quantui/app_menubar.py,
quantui/app_setup_dialog.py).

Widget-level checks: every menu item drives an existing widget or handler,
item state mirrors the real buttons, one menu is open at a time, and the
dialog moves the one Calculation Setup panel in and back out. The browser
side (drop-down positioning, Esc, outside click, backdrop) is checked with a
headless browser and in Voilà.
"""

from __future__ import annotations

import json

import pytest

from quantui import app_menubar as mb
from quantui.app_setup_dialog import (
    BACKDROP_CLASS,
    DIALOG_CLOSE_CLASS,
    close_setup_dialog,
    dialog_open,
    open_setup_dialog,
    run_from_dialog,
)
from quantui.molecule import Molecule
from quantui.user_settings import UserSettings

WATER = [[0.0, 0.0, 0.117], [0.0, 0.757, -0.469], [0.0, -0.757, -0.469]]


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setenv("QUANTUI_SETTINGS_PATH", str(tmp_path / "settings.json"))
    from quantui.app import QuantUIApp

    return QuantUIApp()


def _walk(w):
    yield w
    for c in getattr(w, "children", ()):
        yield from _walk(c)


def _item(app, key):
    return app._mb_items[key][1]


def _choose(app, key):
    item, _btn = app._mb_items[key]
    mb.choose_item(app, item)


def _record_clicks(button):
    """Replace a button's handlers with a recorder (no real side effects)."""
    calls = []
    button._click_handlers.callbacks = [lambda b: calls.append(b)]
    return calls


# ---------------------------------------------------------------------------
# Structure
# ---------------------------------------------------------------------------


class TestStructure:
    def test_five_menus_in_order_under_the_header(self, app):
        assert list(app._mb_titles) == ["File", "Calculate", "View", "Results", "Help"]
        assert mb.MENUBAR_CLASS in app._mb_row._dom_classes
        assert app._mb_row in app._mb_host.children

    def test_all_menus_start_closed(self, app):
        assert app._mb_open == ""
        assert all(lst.layout.display == "none" for lst in app._mb_lists.values())

    def test_every_menu_item_has_a_tooltip(self, app):
        for _key, (item, btn) in app._mb_items.items():
            assert item.tip, item.key
            assert btn.tooltip

    def test_help_menu_shows_the_version(self, app):
        import quantui

        html = "".join(getattr(c, "value", "") for c in app._mb_lists["Help"].children)
        assert f"QuantUI {quantui.__version__}" in html

    def test_menubar_css_uses_theme_variables_only(self):
        import re

        css = mb.MENUBAR_CSS
        assert "var(--q-bg-panel)" in css and "var(--q-border)" in css
        # No hard-coded hex colours: all colour comes from theme tokens.
        assert not re.search(r"#[0-9a-fA-F]{3,6}\b", css)

    def test_page_js_targets_the_real_classes(self):
        js = mb.menubar_js()
        for cls in (mb.MENU_OPEN_CLASS, mb.MENUBAR_CLASS, DIALOG_CLOSE_CLASS):
            assert cls in js
        assert BACKDROP_CLASS in js
        assert "Escape" in js
        for token in ("__OPEN__", "__BAR__", "__CLOSE__", "__BACKDROP__"):
            assert token not in js

    def test_viewer_mode_has_no_menus(self, tmp_path, monkeypatch):
        monkeypatch.setenv("QUANTUI_SETTINGS_PATH", str(tmp_path / "s.json"))
        from quantui.app import QuantUIApp

        viewer = QuantUIApp(viewer=True)
        assert viewer._mb_row.children == ()
        assert viewer._mb_row.layout.display == "none"


# ---------------------------------------------------------------------------
# Open / close
# ---------------------------------------------------------------------------


class TestOpenClose:
    def test_one_menu_open_at_a_time(self, app):
        mb.toggle_menu(app, "File")
        assert app._mb_open == "File"
        assert app._mb_lists["File"].layout.display == ""
        assert mb.MENU_OPEN_CLASS in app._mb_titles["File"]._dom_classes
        mb.toggle_menu(app, "View")
        assert app._mb_open == "View"
        assert app._mb_lists["File"].layout.display == "none"
        assert mb.MENU_OPEN_CLASS not in app._mb_titles["File"]._dom_classes

    def test_second_click_closes(self, app):
        app._mb_titles["Help"].click()
        assert app._mb_open == "Help"
        app._mb_titles["Help"].click()
        assert app._mb_open == ""
        assert app._mb_lists["Help"].layout.display == "none"

    def test_choosing_an_item_closes_the_menu(self, app):
        mb.open_menu(app, "Results")
        _item(app, "history_tab").click()
        assert app._mb_open == ""
        assert app.root_tab.selected_index == app._tab_index("history")


# ---------------------------------------------------------------------------
# Item state mirrors the real widgets
# ---------------------------------------------------------------------------


class TestItemState:
    def test_run_disabled_without_a_molecule_and_says_why(self, app):
        mb.open_menu(app, "Calculate")
        run = _item(app, "run")
        assert run.disabled
        assert "Load a molecule" in run.tooltip

    def test_run_follows_the_real_button(self, app):
        app._set_molecule(Molecule(["O", "H", "H"], WATER), "water")
        mb.open_menu(app, "Calculate")
        assert not _item(app, "run").disabled
        # A run starting while the menu is open: the item follows live.
        app._calc_running = True
        app.run_btn.disabled = True
        assert _item(app, "run").disabled
        assert "already running" in _item(app, "run").tooltip

    def test_cancel_follows_the_real_button(self, app):
        mb.open_menu(app, "Calculate")
        assert _item(app, "cancel").disabled
        assert "No calculation is running" in _item(app, "cancel").tooltip
        app.cancel_btn.disabled = False
        assert not _item(app, "cancel").disabled

    def test_exports_mirror_their_buttons(self, app):
        mb.open_menu(app, "File")
        for key in ("export_xyz", "export_script", "export_gjf", "export_bundle"):
            assert _item(app, key).disabled, key
        app._set_molecule(Molecule(["O", "H", "H"], WATER), "water")
        mb.open_menu(app, "File")
        for key in ("export_xyz", "export_script", "export_gjf"):
            assert not _item(app, key).disabled, key
        assert _item(app, "export_bundle").disabled

    def test_cluster_jobs_only_with_the_cluster_tab(self, app, monkeypatch):
        mb.open_menu(app, "Calculate")
        assert _item(app, "cluster_jobs").layout.display == "none"
        order = app._root_tab_order() + ["slurm_jobs"]
        monkeypatch.setattr(app, "_root_tab_order", lambda: order)
        mb.open_menu(app, "Calculate")
        assert _item(app, "cluster_jobs").layout.display == ""

    def test_analysis_panels_unavailable_until_a_result(self, app):
        mb.open_menu(app, "Results")
        name = app._ana_panel_names[0]
        btn = _item(app, "panel_0")
        assert btn.disabled and "Available after:" in btn.tooltip
        # Menu items carry the panel's own title (UX-29).
        assert btn.description == "Energy-level Diagram"
        app._ana_available.add(name)
        mb.open_menu(app, "Results")
        assert not _item(app, "panel_0").disabled

    def test_disabled_item_is_not_run(self, app):
        calls = _record_clicks(app.run_btn)
        _choose(app, "run")  # no molecule → Run unavailable
        assert calls == []


# ---------------------------------------------------------------------------
# Actions call the existing handlers
# ---------------------------------------------------------------------------


class TestActions:
    def test_run_clicks_the_real_run_button(self, app):
        app._set_molecule(Molecule(["O", "H", "H"], WATER), "water")
        calls = _record_clicks(app.run_btn)
        app.root_tab.selected_index = app._tab_index("history")
        _choose(app, "run")
        assert len(calls) == 1
        assert app.root_tab.selected_index == app._tab_index("calculate")

    def test_cancel_clicks_the_real_cancel_button(self, app):
        app.cancel_btn.disabled = False
        calls = _record_clicks(app.cancel_btn)
        _choose(app, "cancel")
        assert len(calls) == 1

    def test_export_clicks_the_real_button_and_shows_the_export_panel(self, app):
        app._set_molecule(Molecule(["O", "H", "H"], WATER), "water")
        calls = _record_clicks(app.export_xyz_btn)
        _choose(app, "export_xyz")
        assert len(calls) == 1
        assert app.root_tab.selected_index == app._tab_index("results")
        assert app.advanced_accordion.selected_index == 0

    def test_style_item_sets_the_shared_style(self, app):
        if app.viz_style_dd.disabled:
            pytest.skip("no 3D viewer")
        _choose(app, "style_stick")
        assert app.viz_style_dd.value == "stick"
        # The workspace toolbar is linked to the same dropdown.
        assert app._ws_style_tb.value == "stick"
        mb.open_menu(app, "View")
        assert _item(app, "style_stick").icon == "dot-circle-o"
        assert _item(app, "style_line").icon == "circle-o"

    def test_labels_and_workspace_toggles(self, app):
        if not app.viz_style_dd.disabled:
            before = app._ws_labels_tb.value
            _choose(app, "labels")
            assert app._ws_labels_tb.value is (not before)
        ws = app.workspace_layout_cb.value
        _choose(app, "workspace")
        assert app.workspace_layout_cb.value is (not ws)
        assert app._ws_enabled is (not ws)

    def test_theme_item_sets_the_theme_dropdown(self, app):
        _choose(app, "theme_Bright")
        assert app.theme_btn.value == "Bright"
        mb.open_menu(app, "View")
        assert _item(app, "theme_Bright").icon == "dot-circle-o"

    def test_load_molecule_and_upload_open_the_input_sub_tabs(self, app):
        _choose(app, "upload_structure")
        tab = mb._input_tab(app)
        assert app.root_tab.selected_index == app._tab_index("calculate")
        assert tab.selected_index == 3
        _choose(app, "load_molecule")
        assert tab.selected_index == 0

    def test_load_molecule_re_expands_a_collapsed_editor(self, app):
        app._set_molecule(Molecule(["O", "H", "H"], WATER), "water")
        app._on_collapse_mol_input(None)
        assert app.mol_input_expanded not in app.mol_input_container.children
        _choose(app, "load_molecule")
        assert app.mol_input_expanded in app.mol_input_container.children

    def test_jump_to_panel_expands_it_on_the_analysis_tab(self, app):
        name = app._ana_panel_names[1]
        app._ana_available.add(name)
        app._ana_accordions[1].selected_index = None
        _choose(app, "panel_1")
        assert app.root_tab.selected_index == app._tab_index("analysis")
        assert app._ana_accordions[1].selected_index == 0
        assert app._ana_active == name
        # DEC-009: the panel stays in the DOM; nothing was hidden.
        assert app._ana_accordions[1].layout.display == ""

    def test_help_items_open_the_help_panel(self, app):
        _choose(app, "help_menus")
        assert app.help_tab_panel.layout.display == ""
        assert app.help_topic_dd.value == "menu_bar"

    def test_report_issue_opens_but_never_toggles_shut(self, app):
        _choose(app, "report_issue")
        assert app._issue_overlay.layout.display == ""
        _choose(app, "report_issue")
        assert app._issue_overlay.layout.display == ""

    def test_exit_arms_the_header_confirm_once(self, app):
        calls = _record_clicks(app._exit_btn)
        _choose(app, "exit")
        assert len(calls) == 1
        app._exit_cancel_btn.layout.display = ""  # armed
        _choose(app, "exit")
        assert len(calls) == 1


# ---------------------------------------------------------------------------
# Setting
# ---------------------------------------------------------------------------


class TestMenuBarSetting:
    def test_default_on(self, app):
        assert UserSettings().ui.menu_bar is True
        assert app.menu_bar_cb.value is True
        assert app._mb_row.layout.display == ""

    def test_toggle_persists_and_hides_live(self, app, tmp_path):
        mb.open_menu(app, "File")
        app.menu_bar_cb.value = False
        assert app._mb_row.layout.display == "none"
        assert app._mb_open == ""
        saved = json.loads((tmp_path / "settings.json").read_text())
        assert saved["ui"]["menu_bar"] is False
        app.menu_bar_cb.value = True
        assert app._mb_row.layout.display == ""

    def test_saved_off_starts_hidden(self, tmp_path, monkeypatch):
        path = tmp_path / "s.json"
        monkeypatch.setenv("QUANTUI_SETTINGS_PATH", str(path))
        s = UserSettings()
        s.ui.menu_bar = False
        s.save(path)
        from quantui.app import QuantUIApp

        a = QuantUIApp()
        assert a.menu_bar_cb.value is False
        assert a._mb_row.layout.display == "none"

    def test_invalid_value_falls_back(self, tmp_path):
        path = tmp_path / "s.json"
        path.write_text(json.dumps({"_schema_version": 1, "ui": {"menu_bar": "no"}}))
        assert UserSettings.load(path).ui.menu_bar is True

    def test_the_settings_checkbox_is_on_the_settings_tab(self, app):
        assert app.menu_bar_cb in set(_walk(app._status_tab_panel))


# ---------------------------------------------------------------------------
# Setup dialog
# ---------------------------------------------------------------------------


class TestSetupDialog:
    def test_starts_closed_with_the_panel_on_the_calculate_tab(self, app):
        assert not dialog_open(app)
        assert app._setup_dialog.layout.display == "none"
        assert app.calc_setup_panel in set(_walk(app._calculate_tab_panel))
        assert app._sd_open_btn in set(_walk(app._calculate_tab_panel))

    def test_open_moves_the_one_panel_into_the_dialog(self, app):
        app.method_dd.value = app.method_dd.options[-1]
        open_setup_dialog(app)
        assert dialog_open(app)
        assert app._setup_dialog.layout.display == ""
        assert app._sd_body.children == (app.calc_setup_panel,)
        on_tab = set(_walk(app._calculate_tab_panel))
        assert app.calc_setup_panel not in on_tab
        assert app._sd_placeholder in on_tab
        # Same widgets, same state.
        assert app.method_dd in set(_walk(app._sd_body))
        assert app.method_dd.value == app.method_dd.options[-1]

    def test_close_puts_it_back_in_the_same_place(self, app):
        host_before = mb_parent(app._calculate_tab_panel, app.calc_setup_panel)
        open_setup_dialog(app)
        close_setup_dialog(app)
        assert not dialog_open(app)
        assert app._setup_dialog.layout.display == "none"
        assert app._sd_body.children == ()
        assert mb_parent(app._calculate_tab_panel, app.calc_setup_panel) == host_before
        assert app._sd_placeholder not in set(_walk(app._calculate_tab_panel))

    def test_open_twice_and_close_twice_are_harmless(self, app):
        open_setup_dialog(app)
        open_setup_dialog(app)
        close_setup_dialog(app)
        close_setup_dialog(app)
        tab = list(_walk(app._calculate_tab_panel))
        assert tab.count(app.calc_setup_panel) == 1

    def test_menu_item_and_tab_button_open_it(self, app):
        _choose(app, "setup_dialog")
        assert dialog_open(app)
        app._sd_close_btn.click()
        assert not dialog_open(app)
        app._sd_open_btn.click()
        assert dialog_open(app)
        app._sd_done_btn.click()
        assert not dialog_open(app)

    def test_opening_closes_an_open_menu(self, app):
        mb.open_menu(app, "File")
        open_setup_dialog(app)
        assert app._mb_open == ""

    def test_dialog_run_mirrors_the_real_run_button(self, app):
        assert app._sd_run_btn.disabled
        assert "Load a molecule" in app._sd_run_btn.tooltip
        app._set_molecule(Molecule(["O", "H", "H"], WATER), "water")
        assert not app._sd_run_btn.disabled

    def test_run_from_the_dialog_closes_it_and_clicks_run(self, app):
        app._set_molecule(Molecule(["O", "H", "H"], WATER), "water")
        calls = _record_clicks(app.run_btn)
        open_setup_dialog(app)
        app.root_tab.selected_index = app._tab_index("results")
        app._sd_run_btn.click()
        assert len(calls) == 1
        assert not dialog_open(app)
        assert app.root_tab.selected_index == app._tab_index("calculate")
        assert app.calc_setup_panel in set(_walk(app._calculate_tab_panel))

    def test_run_from_the_dialog_does_nothing_when_run_is_unavailable(self, app):
        calls = _record_clicks(app.run_btn)
        open_setup_dialog(app)
        run_from_dialog(app)
        assert calls == []
        assert dialog_open(app)

    def test_title_names_the_molecule(self, app):
        app._set_molecule(Molecule(["O", "H", "H"], WATER), "water")
        open_setup_dialog(app)
        assert "H<sub>2</sub>O" in app._sd_title.value

    def test_close_button_is_the_esc_target(self, app):
        assert DIALOG_CLOSE_CLASS in app._sd_close_btn._dom_classes
        assert BACKDROP_CLASS in app._setup_dialog._dom_classes


def mb_parent(root, child):
    from quantui.app_setup_dialog import _find_parent

    hit = _find_parent(root, child)
    return None if hit is None else (id(hit[0]), hit[1])


# ---------------------------------------------------------------------------
# Help + wording
# ---------------------------------------------------------------------------


class TestHelpAndWording:
    def test_help_topic_exists(self):
        from quantui.help_content import HELP_TOPICS

        body = HELP_TOPICS["menu_bar"]["body"]
        assert "Esc" in body and "setup dialog" in body

    def test_new_modules_name_no_other_product(self):
        import pathlib
        import re

        pkg = pathlib.Path(mb.__file__).parent
        for name in ("app_menubar.py", "app_setup_dialog.py"):
            text = (pkg / name).read_text(encoding="utf-8")
            assert not re.search(r"gauss", text, re.IGNORECASE), name
