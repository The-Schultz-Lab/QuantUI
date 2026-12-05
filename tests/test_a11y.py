"""Keyboard and screen-reader layer (app_a11y; UI/UX review 2026-12-05).

The script itself runs in the browser and is checked by hand (screen reader,
keyboard) — these tests pin what the Python side provides: the class names
are filled in, every behaviour the review asked for is present, and the live
region announces run state once per change.
"""

from __future__ import annotations

import ipywidgets as widgets
import pytest

from quantui import app_a11y


class TestScript:
    def test_class_names_are_filled_in(self):
        js = app_a11y.a11y_js()
        assert "__" + "BAR__" not in js
        assert "__BACKDROP__" not in js
        from quantui.app_menubar import MENU_ITEM_CLASS, MENUBAR_CLASS

        assert f".{MENUBAR_CLASS}" in js
        assert f".{MENU_ITEM_CLASS}" in js

    @pytest.mark.parametrize(
        "needle",
        [
            '"role","menubar"',
            '"role","menu"',
            '"role","menuitem"',
            '"aria-expanded"',
            '"aria-haspopup"',
            '"aria-disabled"',
            '"role","dialog"',
            '"aria-modal"',
            '"aria-live","polite"',
            '"role","status"',
            "ArrowDown",
            "ArrowUp",
            "ArrowLeft",
            "ArrowRight",
            '"Home"',
            '"End"',
            "Escape",
        ],
    )
    def test_behaviour_present(self, needle):
        assert needle in app_a11y.a11y_js()

    def test_installed_once_per_page(self):
        assert "window.__quantuiA11y" in app_a11y.a11y_js()

    def test_status_chip_leaves_the_tab_order(self):
        js = app_a11y.a11y_js()
        assert ".quantui-status-chip" in js
        assert '"tabindex","-1"' in js


class TestSkipLink:
    def test_skip_link_targets_molecule_input(self):
        html = app_a11y.skip_link_html()
        assert 'class="quantui-skip-link"' in html
        assert ".quantui-mol-input" in html
        assert "Skip to molecule input" in html

    def test_handler_has_no_double_quotes(self):
        # It sits inside a "-quoted onclick attribute.
        assert '"' not in app_a11y._SKIP_JS

    def test_hidden_until_focused(self):
        css = app_a11y.A11Y_CSS
        assert "a.quantui-skip-link {" in css
        assert "a.quantui-skip-link:focus {" in css
        assert "left: -9999px" in css


class _App:
    pass


class TestLiveRegion:
    def test_region_is_hidden_html(self):
        app = _App()
        region = app_a11y.build_live_region(app)
        assert isinstance(region, widgets.HTML)
        assert app_a11y.LIVE_REGION_CLASS in region._dom_classes
        assert app_a11y.SR_ONLY_CLASS in region._dom_classes

    def test_announces_each_change_once(self):
        app = _App()
        region = app_a11y.build_live_region(app)
        app_a11y.announce_job_state(app, "idle", "Idle")
        assert region.value == ""  # start-up: nothing to say
        app_a11y.announce_job_state(app, "running", "Running Frequency…")
        assert "Running Frequency" in region.value
        region.value = "sentinel"
        app_a11y.announce_job_state(app, "running", "Running Frequency…")
        assert region.value == "sentinel"  # same state: no repeat
        app_a11y.announce_job_state(app, "done", "Done")
        assert "finished" in region.value
        app_a11y.announce_job_state(app, "failed", "Failed")
        assert "failed" in region.value

    def test_announce_escapes(self):
        app = _App()
        region = app_a11y.build_live_region(app)
        app_a11y.announce(app, "<b>x</b>")
        assert "<b>" not in region.value

    def test_announce_without_region_is_a_no_op(self):
        app_a11y.announce(_App(), "nothing to do")


def test_footer_refresh_feeds_the_live_region():
    from quantui import app_workspace

    app = _App()
    region = app_a11y.build_live_region(app)
    app._calc_running = True
    app_workspace.refresh_footer(app)
    assert "Running" in region.value
