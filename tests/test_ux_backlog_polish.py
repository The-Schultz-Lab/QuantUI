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


# ---------------------------------------------------------------------------
# UX-32: theme colours in run boxes, the live log and plot traces
# ---------------------------------------------------------------------------

# (box surface, text tokens drawn on it)
ALERT_PAIRS = {
    "error": ("surface_error_bg", ("accent_error", "text_body", "text_strong")),
    "warning": ("surface_warning_bg", ("accent_warning", "text_body")),
    "info": ("surface_info_bg", ("accent_info", "text_body", "text_strong")),
}
# Colours the run log (QuantUIApp._render_log) draws text in, on bg_panel.
LOG_TEXT_TOKENS = (
    "text_heading",
    "text_body",
    "text_strong",
    "text_slate",
    "text_slate_dark",
    "text_subtle",
    "accent_info",
    "accent_purple",
    "accent_teal",
    "accent_success",
    "accent_warning",
    "accent_error",
)


class TestAlertBoxes:
    @pytest.mark.parametrize("palette_id", theme.PALETTE_IDS)
    @pytest.mark.parametrize("kind", sorted(ALERT_PAIRS))
    def test_box_text_clears_aa(self, palette_id, kind):
        p = theme.get_palette(palette_id)
        bg, fgs = ALERT_PAIRS[kind]
        for fg in fgs:
            ratio = _ratio(getattr(p, fg), getattr(p, bg))
            assert ratio >= 4.5, f"{palette_id}: {fg} on {bg} {ratio:.2f}:1"

    def test_error_surface_is_a_css_variable(self):
        block = theme.theme_css_block("Dark")
        assert "--q-surface-error-bg: #450a0a" in block
        assert theme.css.SURFACE_ERROR_BG == "var(--q-surface-error-bg)"

    @pytest.mark.parametrize("kind", sorted(ALERT_PAIRS))
    def test_style_uses_tokens_only(self, kind):
        style = theme.alert_box_style(kind)
        assert "#" not in style
        assert "var(--q-surface-" in style
        assert "var(--q-text-body)" in style

    LIGHT_ONLY = re.compile(
        r"#(fef2f2|fca5a5|7f1d1d|991b1b|fffbeb|fcd34d|92400e|fffbe6|fff5f5"
        r"|d32f2f|eff6ff|93c5fd|0366d6|1e3a5f|6d28d9|1d4ed8|0f766e|d97706"
        r"|0891b2|166534|374151)(?![0-9a-fA-F])",
        re.IGNORECASE,
    )

    @pytest.mark.parametrize(
        "name",
        [
            "app.py",
            "app_slurm.py",
            "app_runflow.py",
            "help_content.py",
            "backends/slurm_errors.py",
        ],
    )
    def test_no_light_only_box_or_log_colours(self, name):
        text = (PKG / name).read_text(encoding="utf-8")
        assert self.LIGHT_ONLY.findall(text) == [], name

    def test_failed_and_cancelled_boxes_use_tokens(self):
        src = (PKG / "app.py").read_text(encoding="utf-8")
        for title in (
            "&#9888; Calculation Failed",
            "&#9632; Calculation cancelled",
            "&#9888; Result NOT saved",
            "&#9888; Dependency Not Available",
        ):
            i = src.index(title)
            window = src[max(0, i - 400) : i]
            assert "alert_box_style(" in window, title

    def test_slurm_error_panel_is_themed(self):
        from quantui.backends.slurm_errors import format_error_html

        html = format_error_html("SCF not converged")
        assert "var(--q-surface-error-bg)" in html
        assert "fa-times-circle" in html


class TestLogColours:
    @pytest.mark.parametrize("palette_id", theme.PALETTE_IDS)
    @pytest.mark.parametrize("token", LOG_TEXT_TOKENS)
    def test_log_text_on_panel(self, palette_id, token):
        p = theme.get_palette(palette_id)
        ratio = _ratio(getattr(p, token), p.bg_panel)
        assert ratio >= 4.5, f"{palette_id}: {token} {ratio:.2f}:1"

    def test_render_log_uses_only_tokens(self, app):
        app._render_log(
            "=" * 50
            + "\n  ✗ failed\n  Molecule: H2O\n    Energy: -76\n"
            + "Warning: x\nError here\nMO energies\n  occupied: 1\n"
            + "E(MP2) = 1\n── Final SCF\n"
        )
        html = app._log_output_html.value
        colours = re.findall(r"color:([^;\"]+)", html)
        assert colours and all(c.startswith("var(--q-") for c in colours), colours


class TestPlotDataColours:
    @pytest.mark.parametrize("name", sorted(theme.PLOT_DATA_COLORS))
    @pytest.mark.parametrize("palette_id", theme.PALETTE_IDS)
    def test_trace_colour_keeps_3_to_1(self, name, palette_id):
        colour = theme.PLOT_DATA_COLORS[name]
        p = theme.get_palette(palette_id)
        tc = theme.plotly_colors(palette_id)
        for bg in (p.bg_panel, p.page_bg, tc["scene_bgcolor"]):
            ratio = _ratio(colour, bg)
            assert ratio >= 3.0, f"{name} on {palette_id} {bg}: {ratio:.2f}:1"

    # Literal colours still allowed in the plot modules: the PES minimum star
    # (gold, outlined) and the white grid-point markers on the 2-D heatmap.
    ALLOWED = {"ca8a04", "1c1915", "1f2937"}
    PLOT_MODULES = (
        "ecd_plot.py",
        "ir_plot.py",
        "mulliken_plot.py",
        "nmr_plot.py",
        "pes_scan_2d_plot.py",
        "raman_plot.py",
        "comparison.py",
    )

    @pytest.mark.parametrize("name", PLOT_MODULES)
    def test_plot_modules_take_colours_from_the_theme(self, name):
        text = (PKG / name).read_text(encoding="utf-8")
        found = {
            m.group(1).lower()
            for m in re.finditer(r"(?<![\w-])\"#([0-9a-fA-F]{6})\"", text)
        }
        assert found <= self.ALLOWED, f"{name}: {sorted(found - self.ALLOWED)}"

    def test_energy_diagram_levels_use_data_colours(self):
        pytest.importorskip("plotly")
        import numpy as np

        from quantui.orbital_visualization import (
            OrbitalInfo,
            plot_orbital_diagram_plotly,
        )

        info = OrbitalInfo(
            mo_energies_ev=np.array([-16.0, -11.0, 2.0, 8.0]),
            n_occupied=2,
            homo_energy_ev=-11.0,
            lumo_energy_ev=2.0,
            homo_lumo_gap_ev=13.0,
            formula="H2",
        )
        fig = plot_orbital_diagram_plotly(info)
        colours = {t.line.color for t in fig.data if getattr(t, "line", None)}
        assert theme.PLOT_DATA_COLORS["blue"] in colours
        assert theme.PLOT_DATA_COLORS["orange"] in colours
        assert colours <= set(theme.PLOT_DATA_COLORS.values()) | {None}

    def test_ir_default_colour(self):
        pytest.importorskip("plotly")
        from quantui.ir_plot import plot_ir_spectrum

        fig = plot_ir_spectrum([1000.0, 1600.0], [10.0, 50.0])
        assert fig.data[0].line.color == theme.PLOT_DATA_COLORS["blue"]
        assert fig.layout.xaxis.gridcolor == theme.plot_chrome()["grid_color"]


# ---------------------------------------------------------------------------
# Themed scrollbars and selection; flatter nested boxes
# ---------------------------------------------------------------------------


class TestScrollbarsAndSelection:
    def test_in_theme_block(self):
        chrome = theme._widget_chrome_css()
        for css in (theme.scrollbar_css(), theme.selection_css()):
            assert css in chrome
        assert "::selection" in theme.theme_css_block("Dark")

    def test_scrollbar_uses_tokens(self):
        css = theme.scrollbar_css()
        assert "scrollbar-color: var(--q-border-strong) var(--q-bg-panel)" in css
        for part in ("::-webkit-scrollbar", "-thumb", "-track", "-corner"):
            assert part in css
        assert "#" not in css

    def test_selection_uses_tokens(self):
        css = theme.selection_css()
        assert "::selection" in css
        assert "background: var(--q-accent-info)" in css
        assert "color: var(--q-page-bg)" in css

    @pytest.mark.parametrize("palette_id", theme.PALETTE_IDS)
    def test_thumb_visible_and_selection_readable(self, palette_id):
        p = theme.get_palette(palette_id)
        assert _ratio(p.border_strong, p.bg_panel) >= 3.0
        assert _ratio(p.page_bg, p.accent_info) >= 4.5


class TestNestedBoxes:
    def test_inner_tab_panel_loses_its_frame(self):
        css = theme.nested_box_css()
        assert css in theme._widget_chrome_css()
        for sel in theme.NESTED_TAB_SELECTORS:
            assert sel in css
            # Only a tab panel inside another tab's panel.
            assert sel.startswith(".widget-tab-contents ")
        assert "border: none" in css
        assert "background: transparent" in css
        # The tabs still read as a group: one line under the tab bar.
        assert "border-top: 1px solid var(--q-border)" in css

    def test_overrides_the_general_panel_rule(self):
        chrome = theme._widget_chrome_css()
        assert chrome.index(theme.nested_box_css()) > chrome.index(
            ".widget-tab-contents "
        )

    def test_molecule_input_is_a_tab_inside_the_root_tab(self, app):
        import ipywidgets as widgets

        def walk(w):
            yield w
            for c in getattr(w, "children", ()):
                yield from walk(c)

        inner = [
            w
            for w in walk(app.root_tab)
            if isinstance(w, widgets.Tab) and w is not app.root_tab
        ]
        assert inner, "expected a nested tab set (Molecule Input)"


# ---------------------------------------------------------------------------
# UX-34: instant feedback on Run
# ---------------------------------------------------------------------------


def _water():
    from quantui.molecule import Molecule

    return Molecule(
        ["O", "H", "H"],
        [[0.0, 0.0, 0.117], [0.0, 0.757, -0.469], [0.0, -0.757, -0.469]],
    )


@pytest.fixture
def water_app(app):
    app._set_molecule(_water())
    app.method_dd.value = "RHF"
    app.basis_dd.value = "STO-3G"
    return app


class TestInstantRunFeedback:
    def test_click_shows_starting_before_the_worker_runs(self, water_app):
        from unittest.mock import patch

        from quantui import app_runflow as rf
        from quantui.app_workspace import job_state

        app = water_app
        seen = {}

        def worker():
            # What the page shows the moment the worker thread starts.
            seen["button"] = (app.run_btn.disabled, app.run_btn.description)
            seen["icon"] = app.run_btn.icon
            seen["status"] = app.run_status.value
            seen["job"] = job_state(app)
            seen["chip"] = app._activity_btn.value

        with patch.object(app, "_run_in_thread", side_effect=worker):
            app._on_run_clicked(None)
            import time

            time.sleep(0.2)
        assert seen["button"] == (True, rf.RUN_STARTING_LABEL)
        assert seen["icon"] == rf.RUN_BUSY_ICON
        assert seen["status"] == "Starting…"
        assert seen["job"] == ("starting", "Starting…")
        assert "Starting…" in seen["chip"]
        assert rf.RUN_BUSY_CLASS in app.run_btn._dom_classes

    def test_click_is_announced_politely(self, water_app):
        from unittest.mock import patch

        from quantui import app_a11y

        app = water_app
        region = app_a11y.build_live_region(app)  # built in display()
        with patch.object(app, "_run_in_thread"):
            app._on_run_clicked(None)
        assert "Starting the calculation" in region.value

    def test_worker_hands_over_to_the_running_state(self, water_app):
        from quantui import app_runflow as rf
        from quantui.app_workspace import job_state

        app = water_app
        rf.mark_run_starting(app)
        app._begin_run_lock()
        rf.mark_run_running(app)
        assert app.run_btn.description == rf.RUN_RUNNING_LABEL
        assert job_state(app)[0] == "running"
        assert "Running" in app._ws_footer.value

    def test_end_of_run_restores_the_button(self, water_app):
        from quantui import app_runflow as rf

        app = water_app
        idle = (app.run_btn.description, app.run_btn.icon)
        rf.mark_run_starting(app)
        app._begin_run_lock()
        rf.mark_run_running(app)
        app._end_run_lock()
        assert not app.run_btn.disabled
        assert (app.run_btn.description, app.run_btn.icon) == idle
        assert rf.RUN_BUSY_CLASS not in app.run_btn._dom_classes

    def test_validation_failure_restores_the_button(self, water_app):
        from unittest.mock import patch

        from quantui.app_workspace import job_state

        app = water_app
        idle = (app.run_btn.description, app.run_btn.icon)
        with (
            patch(
                "quantui.inorganic_guards.preflight_messages",
                return_value=["No basis for Xx"],
            ),
            patch.object(app, "_run_in_thread") as worker,
        ):
            app._on_run_clicked(None)
        assert worker.call_count == 0
        assert not app.run_btn.disabled
        assert (app.run_btn.description, app.run_btn.icon) == idle
        assert job_state(app)[0] == "idle"
        assert "Adjust the settings" in app.run_status.value

    def test_error_in_validation_still_restores_the_button(self, water_app):
        from unittest.mock import patch

        app = water_app
        with (
            patch("quantui.app_runflow._start_run", side_effect=RuntimeError("boom")),
            pytest.raises(RuntimeError),
        ):
            from quantui.app_runflow import on_run_clicked

            on_run_clicked(app, None)
        assert not app.run_btn.disabled
        assert not app._run_starting

    def test_worker_that_fails_early_restores_the_button(self, water_app):
        from unittest.mock import patch

        from quantui import app_runflow as rf

        app = water_app
        idle = app.run_btn.description
        rf.mark_run_starting(app)
        app._begin_run_lock()
        with patch.object(app, "_do_run", side_effect=OSError(28, "disk full")):
            app._run_in_thread()
        assert not app.run_btn.disabled
        assert app.run_btn.description == idle
        assert not app._run_starting

    def test_busy_style_outranks_the_disabled_style(self):
        from quantui.app import _APP_CSS

        assert "button.jupyter-button.mod-success.quantui-run-busy:disabled" in _APP_CSS
        assert "cursor: progress" in _APP_CSS


# ---------------------------------------------------------------------------
# Accessible names for icon-only buttons and unlabelled fields
# ---------------------------------------------------------------------------


def _app_roots(app):
    import ipywidgets as widgets

    roots = []
    for v in vars(app).values():
        if isinstance(v, widgets.Widget):
            roots.append(v)
        elif isinstance(v, (list, tuple)):
            roots += [x for x in v if isinstance(x, widgets.Widget)]
        elif isinstance(v, dict):
            roots += [x for x in v.values() if isinstance(x, widgets.Widget)]
    return roots


class TestAccessibleNames:
    def test_every_built_control_can_be_named(self, app):
        from quantui.app_a11y import unnamed_controls

        names = {id(v): k for k, v in vars(app).items()}
        bad = [
            f"{names.get(id(w), type(w).__name__)}: {why}"
            for w, why in unnamed_controls(_app_roots(app))
        ]
        assert bad == []

    def test_after_a_molecule_loads_too(self, app):
        from quantui.app_a11y import unnamed_controls

        app._set_molecule(_water())
        assert unnamed_controls(_app_roots(app)) == []

    def test_the_scan_catches_unnamed_controls(self):
        import ipywidgets as widgets

        from quantui.app_a11y import unnamed_controls

        box = widgets.VBox(
            [
                widgets.Button(icon="refresh"),
                widgets.Button(description="?"),
                widgets.Button(description="?", tooltip="Help on methods"),
                widgets.Button(description="Run"),
                widgets.Dropdown(options=["a"]),
                widgets.Dropdown(options=["a"], tooltip="Format"),
                widgets.ToggleButtons(options=["▶", "Stop"]),
                widgets.Text(placeholder="search name or formula"),
                widgets.Textarea(),
            ]
        )
        bridge = widgets.Textarea()
        bridge.add_class("quantui-orb-png-inbox")
        box.children = (*box.children, bridge)
        found = unnamed_controls([box])
        # refresh icon, "?", bare Dropdown, "▶" option, bare Textarea.
        assert len(found) == 5, found

    def test_bridge_fields_leave_the_tab_order(self):
        from quantui import app_a11y

        js = app_a11y.a11y_js()
        assert '[class$="-inbox"] textarea' in js
        assert '"tabindex","-1"' in js

    def test_help_buttons_have_a_tooltip_for_their_name(self, app):
        helps = [
            w
            for k, w in vars(app).items()
            if k.endswith("_help_btn") and hasattr(w, "description")
        ]
        assert helps
        for w in helps:
            assert w.tooltip.strip(), w

    def test_page_script_names_icon_buttons_from_tooltips(self):
        from quantui import app_a11y

        js = app_a11y.a11y_js()
        assert "iconNames()" in js
        assert 'setAttribute("aria-label", tip)' in js
        assert "GLYPH" in js

    def test_atom_table_fields_are_named(self, app):
        import ipywidgets as widgets

        from quantui.app_a11y import _walk_widgets

        tips = {
            w.tooltip
            for w in _walk_widgets(_app_roots(app))
            if isinstance(w, (widgets.FloatText, widgets.Text)) and w.tooltip
        }
        assert {"Element symbol", "x coordinate (Å)", "z coordinate (Å)"} <= tips


def test_long_menus_scroll_inside_their_frame():
    # The bar's overflow:visible rule (0,2,0) used to outrank the list's own
    # overflow, so a long Results menu spilled past its frame (headless
    # Voilà check, 2026-12-06).
    css = mb.MENUBAR_CSS
    rule = f".{mb.MENUBAR_CLASS} .widget-box.{mb.MENU_LIST_CLASS} {{"
    assert rule in css
    body = css[css.index(rule) :]
    body = body[: body.index("}")]
    assert "overflow-y: auto !important" in body
    assert css.index(rule) > css.index(f".{mb.MENUBAR_CLASS} .widget-box {{")
