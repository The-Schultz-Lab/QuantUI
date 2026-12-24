"""UXP2.25: status shown by shape and words, not colour alone.

The 2026-12-23 accessibility audit found success and error nearly the same
colour under deuteranopia on every dark palette, and warning and error the
same on Warm. Status marks now differ in shape, status lines carry a
screen-reader word, and warning buttons are outlined.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from quantui import theme
from quantui.app_a11y import SR_ONLY_CLASS
from quantui.app_workspace import status_chip_html

ROOT = Path(__file__).resolve().parents[1]


def _shape(svg: str) -> str:
    return re.search(r'<path d="([^"]+)" fill="currentColor"', svg).group(1)


class TestStatusIcons:
    def test_every_kind_has_its_own_shape(self):
        shapes = {k: _shape(theme.status_icon_svg(k)) for k in theme.STATUS_KINDS}
        # success and info share the disc but differ in the glyph on top.
        outlines = {
            shapes[k] for k in ("success", "warning", "error", "running", "idle")
        }
        assert len(outlines) == 5

    @pytest.mark.parametrize("kind", ("success", "warning", "error", "info"))
    def test_filled_marks_carry_a_glyph(self, kind):
        svg = theme.status_icon_svg(kind)
        assert 'stroke="var(--q-page-bg)"' in svg

    def test_icons_are_decorative(self):
        for kind in theme.STATUS_KINDS:
            svg = theme.status_icon_svg(kind)
            assert 'aria-hidden="true"' in svg
            assert 'fill="currentColor"' in svg

    def test_unknown_kind_falls_back_to_info(self):
        assert theme.status_icon_svg("nope") == theme.status_icon_svg("info")


class TestStatusHtml:
    def test_sr_class_matches_app_a11y(self):
        assert theme.SR_ONLY_CLASS == SR_ONLY_CLASS

    @pytest.mark.parametrize("kind", ("success", "warning", "error"))
    def test_line_has_icon_word_and_text(self, kind):
        out = theme.status_html(kind, "Cube export failed.")
        assert "quantui-status-icon" in out
        assert (
            f'<span class="{SR_ONLY_CLASS}">{theme.STATUS_WORDS[kind]}: </span>' in out
        )
        assert "Cube export failed." in out
        assert f"var(--q-accent-{kind})" in out

    def test_font_size_is_optional(self):
        assert "font-size:12px" in theme.status_html("error", "x", font_size="12px")
        assert "font-size" not in theme.status_html("error", "x")


class TestJobChip:
    @pytest.mark.parametrize(
        "key,kind",
        [
            ("idle", "idle"),
            ("running", "running"),
            ("done", "success"),
            ("warn", "warning"),
            ("failed", "error"),
        ],
    )
    def test_chip_mark_matches_the_state(self, key, kind):
        html = status_chip_html(key, "Label")
        assert _shape(theme.status_icon_svg(kind)) in html
        assert "&#9679;" not in html

    def test_done_and_failed_chips_differ_in_shape(self):
        done = _shape(status_chip_html("done", "Done"))
        failed = _shape(status_chip_html("failed", "Failed"))
        assert done != failed


class TestOutlinedWarningButtons:
    def test_rule_reaches_the_page(self):
        block = theme.theme_css_block("Hot Pink")
        assert "html body button.jupyter-button.mod-warning" in block
        assert "background-color: transparent" in theme.outlined_warning_button_css()

    def test_outranks_the_filled_app_rule_but_not_disabled(self):
        # app._APP_CSS: button.jupyter-button.mod-warning = (0, 2, 1).
        # Outlined: html body button.jupyter-button.mod-warning = (0, 2, 3).
        # Disabled: .jupyter-button.mod-warning:disabled = (0, 3, 0).
        from quantui.app import _APP_CSS

        assert "button.jupyter-button.mod-warning" in _APP_CSS
        assert ".jupyter-button.mod-warning:disabled" in theme.disabled_button_css()

    def test_hover_fills_with_page_coloured_text(self):
        css = theme.outlined_warning_button_css()
        assert ":hover:not(:disabled)" in css
        assert "color: var(--q-page-bg)" in css

    @pytest.mark.parametrize("palette_id", theme.PALETTE_IDS)
    def test_outlined_text_is_readable(self, palette_id):
        from tests.test_theme_contrast import _ratio

        p = theme.get_palette(palette_id)
        for bg in (p.bg_panel, p.page_bg, p.surface_sunken):
            assert _ratio(p.accent_warning, bg) >= 4.5


BARE_STATUS = re.compile(
    r"""f'<span style="color:\{_theme\.css\.ACCENT_(ERROR|WARNING)\}[^"]*">"""
    r"""(?!&#1000[37];|&#9888;|⚠|✓|✗)"""
)


@pytest.mark.parametrize(
    "module",
    ["app_exports.py", "app_periodic.py", "app_runflow.py", "app_xyz_input.py"],
)
def test_converted_modules_have_no_bare_colour_only_status_spans(module):
    """Error/warning lines built as a one-line coloured span with no mark."""
    text = (ROOT / "quantui" / module).read_text(encoding="utf-8")
    hits = [
        line.strip()
        for line in text.splitlines()
        if BARE_STATUS.search(line) and line.rstrip().endswith("</span>'")
    ]
    assert hits == []
