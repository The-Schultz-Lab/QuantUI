"""Theme colour contrast guarantees (M-THEME THEME.5 / THEME.6).

User report (2026-07-29): *"Fix dark mode contrasts and add borders (current
approach does not work)."*

THEME.5 fixed structural separation with mid-tone ``BORDER`` tokens. THEME.6
retired the whole-page CSS invert filter in favour of preset palettes with
explicit light/dark (and tinted) values — these tests assert each palette's
border tokens still clear WCAG 1.4.11's 3:1 bar against its own panel/page
backgrounds.

Platform-independent: pure colour maths, no widgets.
"""

from __future__ import annotations

import pytest

from quantui import theme

# WCAG 2.1 SC 1.4.11 (Non-text Contrast): UI components need 3:1 against adjacent
# backgrounds. Borders are UI components, not body text.
UI_COMPONENT_MIN = 3.0


def _hex_rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    if len(h) == 3:  # CSS shorthand (#444)
        h = "".join(c * 2 for c in h)
    return tuple(int(h[i : i + 2], 16) for i in (0, 2, 4))  # type: ignore[return-value]


def _relative_luminance(c: tuple[int, int, int]) -> float:
    def channel(v: int) -> float:
        s = v / 255
        return s / 12.92 if s <= 0.03928 else ((s + 0.055) / 1.055) ** 2.4

    r, g, b = (channel(x) for x in c)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _contrast(a: tuple[int, int, int], b: tuple[int, int, int]) -> float:
    la, lb = _relative_luminance(a), _relative_luminance(b)
    hi, lo = max(la, lb), min(la, lb)
    return (hi + 0.05) / (lo + 0.05)


class TestContrastMathIsCorrect:
    """Guard the measuring instrument before trusting its measurements."""

    def test_white_on_black_is_maximal(self):
        assert _contrast((255, 255, 255), (0, 0, 0)) == pytest.approx(21.0, abs=0.01)

    def test_identical_colours_have_no_contrast(self):
        assert _contrast((120, 120, 120), (120, 120, 120)) == pytest.approx(1.0)


class TestPaletteRegistry:
    def test_presets_ship(self):
        assert set(theme.PALETTE_IDS) == {
            "Warm",
            "Bright",
            "Dark",
            "Midnight",
            "Dark Blue",
            "Dark Maroon",
            "Hot Pink",
        }

    def test_theme_css_block_sets_page_background_var(self):
        block = theme.theme_css_block("Dark")
        assert "--q-page-bg:" in block
        assert "--jp-layout-color1:" in block
        assert "quantui-theme-css" in block

    @pytest.mark.parametrize("palette_id", theme.PALETTE_IDS)
    def test_jupyterlab_bridge_tracks_palette(self, palette_id):
        palette = theme.get_palette(palette_id)
        bridge = palette.jupyterlab_variables()
        assert bridge["--jp-layout-color0"] == palette.page_bg
        assert bridge["--jp-layout-color1"] == palette.bg_panel
        assert bridge["--jp-layout-color2"] == palette.bg_panel
        # Fields sit a step below the panel (UXP2.25, layered tint).
        assert bridge["--jp-input-background"] == palette.surface_sunken
        assert bridge["--jp-ui-font-color1"] == palette.text_body

    @pytest.mark.parametrize("palette_id", theme.PALETTE_IDS)
    def test_plotly_colours_track_palette(self, palette_id):
        colours = theme.plotly_colors(palette_id)
        palette = theme.get_palette(palette_id)
        assert colours["plot_bgcolor"] == palette.bg_panel
        assert colours["paper_bgcolor"] == palette.page_bg
        # Axis/zero lines follow the palette too (M-THEME), not the
        # plotly_white template's pale default.
        assert colours["axis_line_color"] == palette.border_strong


class TestBordersMeetContrastBar:
    @pytest.mark.parametrize("palette_id", theme.PALETTE_IDS)
    def test_border_clears_ui_bar_on_panel_and_page(self, palette_id):
        palette = theme.get_palette(palette_id)
        for bg in (palette.bg_panel, palette.page_bg):
            assert (
                _contrast(_hex_rgb(palette.border), _hex_rgb(bg)) >= UI_COMPONENT_MIN
            ), palette_id

    @pytest.mark.parametrize("palette_id", theme.PALETTE_IDS)
    def test_strong_border_clears_ui_bar_on_panel_and_page(self, palette_id):
        palette = theme.get_palette(palette_id)
        for bg in (palette.bg_panel, palette.page_bg):
            assert (
                _contrast(_hex_rgb(palette.border_strong), _hex_rgb(bg))
                >= UI_COMPONENT_MIN
            ), palette_id

    def test_strong_is_actually_stronger_than_default_on_light(self):
        palette = theme.get_palette("Bright")
        assert _contrast(
            _hex_rgb(palette.border_strong), _hex_rgb(palette.bg_panel)
        ) > _contrast(_hex_rgb(palette.border), _hex_rgb(palette.bg_panel))

    def test_the_old_values_would_fail_on_inverted_dark(self):
        """Documents why mid-tone borders replaced #e2e8f0 under the old filter."""
        inverted_panel = tuple(255 - x for x in _hex_rgb(theme.BG_PANEL))
        for old in ("#e2e8f0", "#e5e7eb", "#cbd5e1", "#c0ccd8"):
            old_inv = tuple(255 - x for x in _hex_rgb(old))
            assert _contrast(old_inv, inverted_panel) < UI_COMPONENT_MIN


class TestTokensAreActuallyUsed:
    def test_app_css_has_no_unreplaced_sentinels(self):
        from quantui.app import _APP_CSS

        assert "__Q_" not in _APP_CSS

    def test_app_css_uses_css_variables(self):
        from quantui.app import _APP_CSS

        assert "var(--q-border)" in _APP_CSS
        assert "var(--q-text-strong)" in _APP_CSS
        assert "var(--q-text-body)" in _APP_CSS
        assert "var(--q-accent-info)" in _APP_CSS
        assert "var(--q-page-bg)" in _APP_CSS
        assert ".widget-dropdown select" in _APP_CSS
        assert "-webkit-slider-runnable-track" in _APP_CSS

    def test_theme_css_block_styles_widget_tabs(self):
        block = theme.theme_css_block("Dark")
        assert ".lm-TabBar-tab" in block
        assert ".lm-AccordionPanel-title" in block
        assert "quantui-info-box" in block
        assert ".jupyter-button.mod-danger" in block
        assert "var(--q-bg-panel)" in block
        assert ":not(.mod-danger)" in block

    def test_theme_css_block_styles_sliders_with_webkit_track(self):
        block = theme.theme_css_block("Dark")
        assert "-webkit-slider-runnable-track" in block
        assert "quantui-range" in block
        assert "var(--q-accent-info)" in block

    def test_selected_toggle_is_styled_after_the_neutral_rule(self):
        # UIA.8: the neutral-button rule (!important) flattened .mod-active,
        # so the selected ToggleButtons option was indistinguishable.
        block = theme.theme_css_block("Dark")
        neutral = block.index(".jupyter-button:not(.mod-info)")
        active = block.index(".jupyter-button.mod-active:not(.mod-info)")
        assert active > neutral

    def test_theme_css_styles_ipywidgets8_nouislider(self):
        # UIA.5: ipywidgets 8 sliders are noUiSlider divs; the native-range
        # rules never reached them, so the track and handle went unthemed.
        from quantui.app import _APP_CSS

        for css in (theme.theme_css_block("Dark"), _APP_CSS):
            assert ".widget-slider .noUi-connects" in css
            assert ".widget-slider .noUi-handle" in css

    def test_app_css_preserves_accent_buttons(self):
        from quantui.app import _APP_CSS

        assert ".jupyter-button.mod-danger" in _APP_CSS
        assert ".jupyter-button.mod-warning" in _APP_CSS
        assert ":not(.mod-danger)" in _APP_CSS

    def test_jupyterlab_bridge_maps_semantic_button_colors(self):
        palette = theme.get_palette("Dark")
        bridge = palette.jupyterlab_variables()
        assert bridge["--jp-error-color1"] == palette.accent_error
        assert bridge["--jp-warn-color1"] == palette.accent_warning
        assert bridge["--jp-success-color1"] == palette.accent_success

    def test_midnight_uses_pure_black_surfaces(self):
        palette = theme.get_palette("Midnight")
        assert palette.page_bg == "#000000"
        assert palette.bg_panel == "#000000"
        assert palette.is_dark is True

    def test_hot_pink_uses_pink_tinted_surfaces(self):
        # UXP2.25 (layered tint): the panel is the old #3b0d3f with its
        # saturation cut, still plum; the header band carries the pink.
        palette = theme.get_palette("Hot Pink")
        assert palette.page_bg == "#1a0514"
        assert palette.bg_panel == "#2f1631"
        assert palette.surface_header == "#6a1e47"
        assert palette.chrome_accent == "#ec4899"
        assert palette.is_dark is True

    def test_no_viewer_border_is_drawn_from_a_css_class(self):
        from quantui.app import _APP_CSS

        assert "quantui-viewer-frame" not in _APP_CSS

    @pytest.mark.parametrize("width", [600, 420])
    def test_rendered_fragment_carries_its_own_sized_border(self, width):
        pytest.importorskip("py3Dmol")
        from quantui.molecule import Molecule
        from quantui.visualization_py3dmol import render_molecule_html

        mol = Molecule(atoms=["N", "N"], coordinates=[[0, 0, 0], [0, 0, 1.10]])
        html = render_molecule_html(mol, width=width)

        assert html.startswith(f'<div style="width:{width}px;max-width:100%;')
        assert f"border:1px solid {theme.css.BORDER_STRONG}" in html
        assert "Molecule Information" in html

    def test_no_viewer_output_carries_a_frame_class(self):
        import pathlib

        builders = (pathlib.Path(theme.__file__).parent / "app_builders.py").read_text(
            encoding="utf-8"
        )
        assert 'add_class("quantui-viewer-frame")' not in builders

    def test_the_calculate_viewer_reserves_room_for_the_whole_fragment(self):
        import pathlib
        import re

        builders = (pathlib.Path(theme.__file__).parent / "app_builders.py").read_text(
            encoding="utf-8"
        )
        block = re.search(
            r"app\.viz_output = widgets\.Output\((.*?)\n    \)", builders, re.S
        )
        assert block is not None, "viz_output construction not found"
        body = block.group(1)
        assert "min_height=" in body, "a fixed height clips the fragment's border"
        assert re.search(r"[^_]height=", body) is None

    def test_the_analysis_backend_toggle_keeps_the_border(self):
        import pathlib

        app_src = (pathlib.Path(theme.__file__).parent / "app.py").read_text(
            encoding="utf-8"
        )
        rerender = app_src[app_src.index("def _rerender_3d_views") :]
        rerender = rerender[: rerender.index("def _update_analysis_backend_label")]
        assert "_render_molecule_html(" in rerender
        assert "_display_molecule(" not in rerender


class TestEveryViewerIsFramed:
    """Every 3-D viewer frames identically, and nothing clips the frame."""

    @staticmethod
    def _src(name: str) -> str:
        import pathlib

        return (pathlib.Path(theme.__file__).parent / name).read_text(encoding="utf-8")

    @classmethod
    def _body(cls, module: str, func: str) -> str:
        src = cls._src(module)
        body = src[src.index(f"def {func}(") :]
        end = body.find("\n\n\n")
        return body if end == -1 else body[:end]

    @pytest.mark.parametrize(
        "builder",
        [
            "build_preopt_preview_html",
            "build_trajectory_viewer_html",
            "build_vib_viewer_html",
        ],
    )
    def test_every_animation_builder_returns_a_framed_fragment(self, builder):
        import re

        body = self._body("app_visualization.py", builder)
        n_returns = len(re.findall(r"^ +return ", body, re.M))
        assert n_returns, f"no returns found in {builder}"
        assert body.count("frame_viewer_html") == n_returns, (
            f"{builder} has {n_returns} return paths but frames only "
            f"{body.count('frame_viewer_html')} of them"
        )

    def test_both_vibration_backends_frame_their_animation(self):
        for fn in ("_render_vib_mode_py3dmol", "_render_vib_mode_plotlymol"):
            body = self._body("app_visualization.py", fn)
            assert "frame_viewer_html" in body, f"{fn} emits an unframed animation"

    def test_the_standalone_export_is_left_unframed(self):
        body = self._body("app_visualization.py", "build_vib_export_html")
        assert "frame_viewer_html" not in body

    @pytest.mark.parametrize(
        "module,widget",
        [
            ("app_builders.py", "app.viz_output"),
            ("app_builders.py", "app.preopt_preview_output"),
            ("app_builders.py", "app.vib_output"),
            ("app_builders.py", "app._traj_viewer_output"),
            ("app_visualization.py", "viewer_output"),
        ],
    )
    def test_no_viewer_host_pins_a_fixed_height(self, module, widget):
        import re

        src = self._src(module)
        block = src[src.index(f"{widget} = widgets.Output(") :]
        block = block[: block.index("\n    )") + 6]
        assert re.search(r"[^_]height=", block) is None, (
            f"{widget} pins a fixed height; overflow:hidden will clip the "
            "frame's bottom border"
        )

    def test_the_preopt_host_no_longer_draws_its_own_border(self):
        src = self._src("app_builders.py")
        block = src[src.index("app.preopt_preview_output = widgets.Output(") :]
        block = block[: block.index("\n    )") + 6]
        assert "border=" not in block


class TestRetiredValues:
    def test_retired_border_greys_are_gone_from_in_app_chrome(self):
        import pathlib
        import re

        pkg = pathlib.Path(theme.__file__).parent
        retired = re.compile(
            r"border[a-z_-]*\s*[:=]\s*f?\"?[^;\"]*#(e2e8f0|e5e7eb|cbd5e1|c0ccd8)",
            re.IGNORECASE,
        )
        offenders = [
            f.name
            for f in pkg.glob("*.py")
            if f.name != "analytics.py"
            and retired.search(f.read_text(encoding="utf-8"))
        ]
        assert offenders == [], f"retired border greys still used in: {offenders}"

    # Light-theme text colours that fail contrast on the default Dark palette
    # (audit UI-7): #166534/#92400e ~2.1:1, #0369a1 2.5:1, #b22/#b91c1c/
    # #dc2626 ~2.3:1, #6b7280 3.0:1 on Dark bg_panel. The audited chrome
    # modules must use theme tokens instead.
    UI7_FILES = (
        "app_formatters.py",
        "app_analysis.py",
        "app_exports.py",
        "app_xyz_input.py",
        "app_builders.py",
        "help_content.py",
    )

    def test_light_only_text_colours_are_gone_from_audited_chrome(self):
        import pathlib
        import re

        pkg = pathlib.Path(theme.__file__).parent
        retired = re.compile(
            r"(?:color|background)\s*:\s*"
            r"#(166534|92400e|0369a1|b22|b91c1c|dc2626|6b7280|f8f9fa)"
            r"(?![0-9a-fA-F])",
            re.IGNORECASE,
        )
        offenders = [
            f"{name}: {m.group(0)}"
            for name in self.UI7_FILES
            for m in retired.finditer((pkg / name).read_text(encoding="utf-8"))
        ]
        assert offenders == [], f"light-only colours still used: {offenders}"


class TestFaintTextMeetsAA:
    """text_faint / text_subtle are text, so WCAG AA 4.5:1 (audit UI-7).

    Every palette, not only Light and Dark: the UI/UX review (2026-12-05,
    UX-24) measured Hot Pink 3.47, Dark Maroon 3.78, Midnight 4.41 and Dark
    Blue 4.46 here.
    """

    @pytest.mark.parametrize("palette_id", theme.PALETTE_IDS)
    @pytest.mark.parametrize("token", ["text_faint", "text_subtle"])
    def test_faint_tokens_clear_4_5_on_panel(self, palette_id, token):
        p = theme.get_palette(palette_id)
        ratio = _contrast(_hex_rgb(getattr(p, token)), _hex_rgb(p.bg_panel))
        assert ratio >= 4.5, f"{palette_id}.{token} {ratio:.2f}:1"


# Tokens used as text. Every one must clear WCAG AA (4.5:1) on both
# backgrounds text sits on, in every palette (UX-24). The *_alt / *_light
# accents, purple and teal are fills and chart colours, not text.
TEXT_TOKENS = (
    "text_heading",
    "text_label",
    "text_secondary",
    "text_muted",
    "text_muted_light",
    "text_faint",
    "text_subtle",
    "text_body",
    "text_strong",
    "text_slate",
    "text_slate_dark",
    "accent_error",
    "accent_success",
    "accent_warning",
    "accent_info",
)
# Accent buttons draw page_bg-coloured text on the accent fill (theme.
# _accent_button_css).
BUTTON_FILLS = ("accent_info", "accent_success", "accent_warning", "accent_error")
TEXT_AA = 4.5


def _ratio(fg: str, bg: str) -> float:
    return _contrast(_hex_rgb(fg), _hex_rgb(bg))


class TestEveryPaletteMeetsAA:
    """Contrast computed from the palette tokens, for every palette.

    Adding a palette (or changing a token) that fails here is a regression
    of the 2026-12-05 contrast fixes.
    """

    @pytest.mark.parametrize("palette_id", theme.PALETTE_IDS)
    @pytest.mark.parametrize("token", TEXT_TOKENS)
    def test_text_token_on_panel_and_page(self, palette_id, token):
        p = theme.get_palette(palette_id)
        for bg_name in ("bg_panel", "page_bg"):
            ratio = _ratio(getattr(p, token), getattr(p, bg_name))
            assert (
                ratio >= TEXT_AA
            ), f"{palette_id}: {token} on {bg_name} is {ratio:.2f}:1"

    @pytest.mark.parametrize("palette_id", theme.PALETTE_IDS)
    @pytest.mark.parametrize("fill", BUTTON_FILLS)
    def test_accent_button_text(self, palette_id, fill):
        p = theme.get_palette(palette_id)
        ratio = _ratio(p.page_bg, getattr(p, fill))
        assert ratio >= TEXT_AA, f"{palette_id}: button text on {fill} {ratio:.2f}:1"

    @pytest.mark.parametrize("palette_id", theme.PALETTE_IDS)
    def test_focus_ring_is_visible_on_both_backgrounds(self, palette_id):
        # The focus ring is drawn in accent_info (theme.focus_ring_css):
        # a UI component, so 3:1 (WCAG 1.4.11 / 2.4.11).
        p = theme.get_palette(palette_id)
        for bg_name in ("bg_panel", "page_bg"):
            ratio = _ratio(p.accent_info, getattr(p, bg_name))
            assert ratio >= UI_COMPONENT_MIN, f"{palette_id} on {bg_name}"

    def test_light_run_button_was_the_failing_case(self):
        # Documents UX-24: the old Light success green failed 4.5:1.
        assert _ratio("#ffffff", "#16a34a") < TEXT_AA
        assert _ratio(theme.PAGE_BG, theme.ACCENT_SUCCESS) >= TEXT_AA


class TestHotPinkWarningColour:
    """UXP2.24: "Yellow button with hot pink colour scheme is not pretty"."""

    def test_warning_is_orange_not_the_shared_amber(self):
        p = theme.get_palette("Hot Pink")
        assert p.accent_warning == "#fb923c"
        assert p.accent_warning != theme.get_palette("Dark").accent_warning

    def test_dark_maroon_shares_the_orange(self):
        # UXP2.24 question 3 (instructor, 2026-12-24): the other red-toned
        # dark palette gets the same orange.
        dm = theme.get_palette("Dark Maroon")
        hp = theme.get_palette("Hot Pink")
        assert dm.accent_warning == hp.accent_warning == "#fb923c"
        assert dm.accent_warning_light == hp.accent_warning_light

    @pytest.mark.parametrize("palette_id", ("Hot Pink", "Dark Maroon"))
    def test_warning_stays_distinct_from_error(self, palette_id):
        # Warning buttons (Stop, Cancel, Clear) must not read as danger.
        p = theme.get_palette(palette_id)
        assert p.accent_warning.lower() != p.accent_error.lower()
        r, g, _ = _hex_rgb(p.accent_warning)
        er, eg, _ = _hex_rgb(p.accent_error)
        assert g - eg > 20, "warning should be clearly more orange than error red"


class TestFocusAndDisabledChrome:
    def test_theme_block_has_one_focus_visible_rule(self):
        css = theme.focus_ring_css()
        assert css in theme._widget_chrome_css()
        assert "focus-visible" in theme.theme_css_block("Dark")
        assert css.count("{") == 1, "one rule, not one per control"
        assert "outline: 2px solid var(--q-accent-info)" in css
        assert "outline-offset: 2px" in css
        for sel in (
            "button.jupyter-button:focus-visible",
            ".jupyter-widgets select:focus-visible",
            ".widget-dropdown select:focus-visible",
            ".jupyter-widgets input:focus-visible",
            ".lm-TabBar-tab:focus-visible",
        ):
            assert sel in css, sel

    def test_app_css_carries_the_focus_ring_too(self):
        from quantui.app import _APP_CSS

        assert theme.focus_ring_css() in _APP_CSS
        assert theme.disabled_button_css() in _APP_CSS

    def test_disabled_accent_buttons_are_restyled_not_just_faded(self):
        css = theme.disabled_button_css()
        for mod in ("mod-primary", "mod-info", "mod-success", "mod-warning"):
            assert f".jupyter-button.{mod}:disabled" in css
        assert "background-color: var(--q-bg-panel)" in css
        assert "color: var(--q-text-subtle)" in css
        assert "dashed" in css
        assert "cursor: not-allowed" in css
        # Comes after the enabled accent rules in the theme block.
        block = theme.theme_css_block("Dark")
        assert block.index(".jupyter-button.mod-success:disabled") > block.index(
            ".jupyter-button.mod-success, button.jupyter-button.mod-success"
        )


class TestNoRawHexReintroducedInMigratedChrome:
    """M-THEME Execution Sequence step 1: migrated chrome must keep using tokens."""

    MIGRATED_FILES = (
        "app_formatters.py",
        "app_builders.py",
        "app.py",
        "app_runflow.py",
        "descriptor_cards.py",
        "help_content.py",
        "app_analysis.py",
        "app_history.py",
        "calc_log.py",
        "progress.py",
    )

    MIGRATED_TOKENS = (
        "TEXT_HEADING",
        "TEXT_LABEL",
        "TEXT_SECONDARY",
        "TEXT_MUTED",
        "TEXT_MUTED_LIGHT",
        "TEXT_FAINT",
        "TEXT_SUBTLE",
        "TEXT_BODY",
        "TEXT_STRONG",
        "TEXT_SLATE",
        "TEXT_SLATE_DARK",
        "BG_PANEL",
        "BORDER_LEGACY",
        "ACCENT_ERROR",
        "ACCENT_ERROR_ALT",
        "ACCENT_SUCCESS",
        "ACCENT_SUCCESS_BG",
        "ACCENT_SUCCESS_ALT",
        "ACCENT_WARNING",
        "ACCENT_WARNING_LIGHT",
        "ACCENT_INFO",
        "ACCENT_PURPLE",
        "ACCENT_TEAL",
    )

    def test_no_migrated_value_appears_as_a_raw_literal(self):
        import pathlib
        import re

        pkg = pathlib.Path(theme.__file__).parent
        offenders: list[str] = []
        for fname in self.MIGRATED_FILES:
            path = pkg / fname
            text = path.read_text(encoding="utf-8")
            for token in self.MIGRATED_TOKENS:
                value = getattr(theme, token)
                if not isinstance(value, str) or not value.startswith("#"):
                    continue
                pattern = re.compile(re.escape(value) + r"(?![0-9a-fA-F])")
                if pattern.search(text):
                    offenders.append(f"{fname}: {value} ({token})")
        assert offenders == [], (
            "raw hex reintroduced where a theme.py token exists: " f"{offenders}"
        )


def test_slider_rules_do_not_mix_engine_pseudo_elements():
    """A selector list with both ::-webkit-* and ::-moz-* is invalid as a
    whole, so the browser drops the rule (the scrubber track vanished)."""
    css = theme.slider_chrome_css()
    for rule in css.split("}"):
        selector = rule.split("{")[0]
        assert not ("::-webkit-" in selector and "::-moz-" in selector), selector
    assert "input.quantui-range[type=range]::-webkit-slider-runnable-track" in css
    assert ".widget-slider input[type=range]::-webkit-slider-thumb" in css


# ── UXP2.25: layered tint ────────────────────────────────────────────────────
# Every palette now has four surfaces instead of one: page_bg, bg_panel
# (raised panels), surface_sunken (fields, logs) and surface_header (root
# tab bar). Text, control edges and the accents must hold up on each surface
# they are drawn on.

LAYER_SURFACES = ("page_bg", "bg_panel", "surface_sunken")
DARK_TINTED = ("Dark", "Dark Blue", "Dark Maroon", "Hot Pink")


class TestLayeredTint:
    @pytest.mark.parametrize("palette_id", theme.PALETTE_IDS)
    @pytest.mark.parametrize("token", TEXT_TOKENS)
    def test_text_clears_aa_on_sunken_fields(self, palette_id, token):
        p = theme.get_palette(palette_id)
        ratio = _ratio(getattr(p, token), p.surface_sunken)
        assert ratio >= TEXT_AA, f"{palette_id}: {token} on sunken {ratio:.2f}:1"

    @pytest.mark.parametrize("palette_id", theme.PALETTE_IDS)
    @pytest.mark.parametrize("token", ("text_body", "text_strong"))
    def test_tab_and_toggle_labels_clear_aa(self, palette_id, token):
        # Tab labels sit on the header band, the selected toggle's label on
        # surface_selected.
        p = theme.get_palette(palette_id)
        for bg in ("surface_header", "surface_selected"):
            ratio = _ratio(getattr(p, token), getattr(p, bg))
            assert ratio >= TEXT_AA, f"{palette_id}: {token} on {bg} {ratio:.2f}:1"

    @pytest.mark.parametrize("palette_id", theme.PALETTE_IDS)
    def test_field_edges_clear_ui_bar_on_every_layer(self, palette_id):
        p = theme.get_palette(palette_id)
        for bg in LAYER_SURFACES:
            ratio = _ratio(p.border, getattr(p, bg))
            assert ratio >= UI_COMPONENT_MIN, f"{palette_id}: border on {bg}"

    @pytest.mark.parametrize("palette_id", theme.PALETTE_IDS)
    def test_tab_underline_is_visible(self, palette_id):
        # The current tab's marker bar sits on the header band, over the
        # raised panel colour of the tab itself.
        p = theme.get_palette(palette_id)
        for bg in ("surface_header", "bg_panel", "page_bg"):
            ratio = _ratio(p.chrome_accent, getattr(p, bg))
            assert ratio >= UI_COMPONENT_MIN, f"{palette_id}: underline on {bg}"

    @pytest.mark.parametrize("palette_id", theme.PALETTE_IDS)
    def test_focus_ring_is_visible_on_sunken_and_header(self, palette_id):
        p = theme.get_palette(palette_id)
        for bg in ("surface_sunken", "surface_header"):
            ratio = _ratio(p.accent_info, getattr(p, bg))
            assert ratio >= UI_COMPONENT_MIN, f"{palette_id}: focus on {bg}"

    @pytest.mark.parametrize("palette_id", DARK_TINTED)
    def test_dark_palettes_are_layered(self, palette_id):
        # The point of the change: fields below the panel, header above it.
        p = theme.get_palette(palette_id)
        assert _relative_luminance(_hex_rgb(p.surface_sunken)) < _relative_luminance(
            _hex_rgb(p.bg_panel)
        )
        assert _relative_luminance(_hex_rgb(p.surface_header)) > _relative_luminance(
            _hex_rgb(p.bg_panel)
        )

    def test_midnight_stays_pure_black(self):
        p = theme.get_palette("Midnight")
        assert p.surface_sunken == p.surface_header == "#000000"

    @pytest.mark.parametrize("palette_id", theme.PALETTE_IDS)
    def test_new_tokens_reach_the_page(self, palette_id):
        block = theme.theme_css_block(palette_id)
        for name in (
            "surface-sunken",
            "surface-header",
            "border-subtle",
            "surface-selected",
            "chrome-accent",
        ):
            assert f"--q-{name}:" in block

    def test_widgets_no_longer_paint_one_flat_panel(self):
        block = theme.theme_css_block("Hot Pink")
        assert ".jupyter-widgets, .lm-Widget { background-color: transparent" in block
        assert ".widget-tab-contents { background-color: var(--q-bg-panel)" in block
        assert "var(--q-surface-header)" in block
        assert "var(--q-surface-sunken)" in block

    def test_root_tab_bar_is_tinted_but_nested_ones_are_flat(self):
        css = theme.tab_bar_css()
        assert css.index("var(--q-surface-header)") < css.index(
            ".widget-tab-contents .lm-TabBar"
        )
        assert ".widget-tab-contents .lm-TabBar, " in css
        assert "mod-current::before { background: var(--q-chrome-accent)" in css

    def test_field_rules_outrank_the_app_css(self):
        # app._APP_CSS loads after the theme block with single-class
        # !important field rules; ``html body`` gives ours two more elements.
        css = theme.sunken_field_css()
        assert "html body .widget-dropdown select" in css
        assert "html body .widget-text input:not([type=range])" in css

    def test_selected_toggle_uses_the_chrome_accent(self):
        block = theme.theme_css_block("Hot Pink")
        assert "var(--q-surface-selected)" in block
        assert "inset 0 -2px 0 var(--q-chrome-accent)" in block
