"""UX backlog polish for 0.15.0 (UI/UX review 2026-12-05, DEC-036).

Menu reasons shown inline (UX-22), icons instead of emoji (UX-31), theme
colours in plots and run boxes (UX-32), themed scrollbars and selection,
flatter nested boxes, instant run feedback (UX-34) and accessible names for
icon-only controls.

The browser side (how the lines look, what a screen reader says) needs a
human check; these tests pin the widget state, the CSS and the page script.
"""

from __future__ import annotations

import pathlib
import re

import pytest

from quantui import app_menubar as mb
from quantui import theme

PKG = pathlib.Path(theme.__file__).parent


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setenv("QUANTUI_SETTINGS_PATH", str(tmp_path / "settings.json"))
    from quantui.app import QuantUIApp

    return QuantUIApp()


def _hex_rgb(h: str) -> tuple:
    h = h.lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    return tuple(int(h[i : i + 2], 16) for i in (0, 2, 4))


def _lum(c: tuple) -> float:
    def ch(v: int) -> float:
        s = v / 255
        return s / 12.92 if s <= 0.03928 else ((s + 0.055) / 1.055) ** 2.4

    r, g, b = (ch(x) for x in c)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _ratio(fg: str, bg: str) -> float:
    a, b = _lum(_hex_rgb(fg)), _lum(_hex_rgb(bg))
    return (max(a, b) + 0.05) / (min(a, b) + 0.05)


# ---------------------------------------------------------------------------
# UX-22: the reason under an unavailable menu item
# ---------------------------------------------------------------------------


class TestMenuReasons:
    def test_disabled_item_shows_its_reason_line(self, app):
        mb.open_menu(app, "Calculate")
        _item, btn = app._mb_items["run"]
        line = app._mb_reasons["run"]
        assert btn.disabled
        assert line.layout.display == ""
        assert "Load a molecule first" in line.value
        assert f'id="{mb.reason_id("run")}"' in line.value
        assert mb.MENU_REASON_TEXT_CLASS in line.value
        # The tooltip stays too.
        assert btn.tooltip.startswith("Unavailable: ")

    def test_enabled_item_has_no_reason_line(self, app):
        mb.open_menu(app, "Calculate")
        btn = app._mb_items["setup_dialog"][1]
        line = app._mb_reasons["setup_dialog"]
        assert not btn.disabled
        assert line.layout.display == "none"
        assert line.value == ""

    def test_reason_line_follows_its_item(self, app):
        lst = app._mb_lists["Calculate"]
        kids = list(lst.children)
        btn = app._mb_items["run"][1]
        assert kids[kids.index(btn) + 1] is app._mb_reasons["run"]

    def test_reason_clears_when_item_becomes_available(self, app):
        mb.open_menu(app, "Calculate")
        assert app._mb_reasons["run"].layout.display == ""
        app.run_btn.disabled = False  # observer refreshes the open menu
        assert app._mb_reasons["run"].layout.display == "none"
        assert not app._mb_items["run"][1].disabled

    def test_reason_text_is_escaped(self):
        html = mb.reason_html("x", "<b>&")
        assert "&lt;b&gt;&amp;" in html

    def test_reason_id_is_a_valid_dom_id(self):
        assert mb.reason_id("ana panel/1") == "quantui-mr-ana-panel-1"

    def test_css_styles_the_line_with_a_text_token(self):
        assert f".{mb.MENU_REASON_CLASS}" in mb.MENUBAR_CSS
        token = mb.MENU_REASON_TOKEN.replace("_", "-")
        assert f"color: var(--q-{token}) !important" in mb.MENUBAR_CSS
        # Not faded like the disabled item itself.
        rule = mb.MENUBAR_CSS[mb.MENUBAR_CSS.index(f".{mb.MENU_REASON_CLASS} {{") :]
        rule = rule[: rule.index("}")]
        assert "opacity" not in rule

    @pytest.mark.parametrize("palette_id", theme.PALETTE_IDS)
    def test_reason_line_contrast_on_menu_background(self, palette_id):
        p = theme.get_palette(palette_id)
        fg = getattr(p, mb.MENU_REASON_TOKEN)
        # The drop-down list sits on bg_panel.
        assert _ratio(fg, p.bg_panel) >= 4.5, palette_id

    def test_page_script_links_reason_as_description(self):
        from quantui import app_a11y

        js = app_a11y.a11y_js()
        assert f".{mb.MENU_REASON_CLASS}" in js
        assert '"aria-describedby"' in js
        assert "__REASON__" not in js
