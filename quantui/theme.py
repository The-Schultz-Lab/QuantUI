"""Theme colour tokens and preset palettes.

QuantUI themes are **preset palettes** backed by CSS custom properties. Each
palette defines independent light/dark (or tinted) values — the whole-page
``filter: invert(1) hue-rotate(180deg)`` approach is no longer used.

Inline HTML and app chrome reference tokens via ``theme.css.BORDER`` etc.
(``var(--q-border)``), so a theme switch updates every surface that uses those
vars without re-rendering widget HTML.

Plot/3-D modules still carry some hardcoded plot colours; those are routed
through ``plotly_colors()`` where the app layer applies themes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

# ── Default (Light) token values ─────────────────────────────────────────────
# Kept as module-level names for tests and callers that need a concrete hex.

BORDER = "#7d8ea3"
BORDER_STRONG = "#64748b"
BORDER_LEGACY = "#ccc"
BG_PANEL = "#f8fafc"
PAGE_BG = "#ffffff"

TEXT_HEADING = "#000"
TEXT_LABEL = "#444"
TEXT_SECONDARY = "#555"
TEXT_MUTED = "#666"
# #777 was 4.28:1 on BG_PANEL (UI/UX review 2026-12-05, UX-24).
TEXT_MUTED_LIGHT = "#6b6b6b"
# Faint/subtle text clears WCAG AA 4.5:1 on BG_PANEL (audit UI-7; was
# #888 at 3.4:1 and #94a3b8 at 2.5:1).
TEXT_FAINT = "#707070"
TEXT_SUBTLE = "#64748b"
TEXT_BODY = "#334155"
TEXT_STRONG = "#1e293b"
TEXT_SLATE = "#64748b"
TEXT_SLATE_DARK = "#475569"

ACCENT_ERROR = "#b91c1c"
ACCENT_ERROR_ALT = "#c00"
# #16a34a gave the Run button 3.30:1 (white text) and success text 3.15:1
# on BG_PANEL; #15803d clears 4.5:1 for both (UX-24).
ACCENT_SUCCESS = "#15803d"
ACCENT_SUCCESS_BG = "#f0fff0"
ACCENT_SUCCESS_ALT = "#4caf50"
ACCENT_WARNING = "#b45309"
ACCENT_WARNING_LIGHT = "#f59e0b"
ACCENT_INFO = "#2563eb"
ACCENT_PURPLE = "#7c3aed"
# #0d9488 was 3.58:1 on BG_PANEL; the run log uses teal as text (UX-32).
ACCENT_TEAL = "#0f766e"

SURFACE_INFO_BG = "#eff6ff"
SURFACE_PURPLE_BG = "#f5f3ff"
SURFACE_WARNING_BG = "#fffbeb"
SURFACE_TEAL_BG = "#f0fdfa"
SURFACE_GREEN_BG = "#f0fdf4"
SURFACE_ORANGE_BG = "#fff7ed"
SURFACE_MUTED_BG = "#e0e7ef"
# Error boxes (run failed, result not saved); was a light-only #fef2f2 in
# app.py (UX-32).
SURFACE_ERROR_BG = "#fef2f2"

# Layered surfaces (M-UX2 UXP2.25, "layered tint"). The palette colour used
# to cover every surface evenly, so cards, inputs and the page were one tone.
# Now: page_bg behind everything, bg_panel for raised panels (tab panels,
# accordions), surface_sunken for fields and logs, surface_header for the
# root tab bar, border_subtle for decorative panel edges (control edges keep
# ``border``, >= 3:1), surface_selected + chrome_accent for the current tab
# and the selected toggle.
SURFACE_SUNKEN = "#ffffff"
SURFACE_HEADER = "#e0e9fc"
BORDER_SUBTLE = "#d3dae1"
SURFACE_SELECTED = "#cedcf9"
CHROME_ACCENT = "#2563eb"

_TOKEN_FIELDS: Tuple[str, ...] = (
    "page_bg",
    "border",
    "border_strong",
    "border_legacy",
    "bg_panel",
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
    "accent_error_alt",
    "accent_success",
    "accent_success_bg",
    "accent_success_alt",
    "accent_warning",
    "accent_warning_light",
    "accent_info",
    "accent_purple",
    "accent_teal",
    "surface_info_bg",
    "surface_purple_bg",
    "surface_warning_bg",
    "surface_teal_bg",
    "surface_green_bg",
    "surface_orange_bg",
    "surface_muted_bg",
    "surface_error_bg",
    "surface_sunken",
    "surface_header",
    "border_subtle",
    "surface_selected",
    "chrome_accent",
)


@dataclass(frozen=True)
class ThemePalette:
    """One named preset palette — all chrome/plot base colours."""

    palette_id: str
    display_name: str
    is_dark: bool
    page_bg: str
    border: str
    border_strong: str
    border_legacy: str
    bg_panel: str
    text_heading: str
    text_label: str
    text_secondary: str
    text_muted: str
    text_muted_light: str
    text_faint: str
    text_subtle: str
    text_body: str
    text_strong: str
    text_slate: str
    text_slate_dark: str
    accent_error: str
    accent_error_alt: str
    accent_success: str
    accent_success_bg: str
    accent_success_alt: str
    accent_warning: str
    accent_warning_light: str
    accent_info: str
    accent_purple: str
    accent_teal: str
    surface_info_bg: str
    surface_purple_bg: str
    surface_warning_bg: str
    surface_teal_bg: str
    surface_green_bg: str
    surface_orange_bg: str
    surface_muted_bg: str
    surface_error_bg: str
    surface_sunken: str
    surface_header: str
    border_subtle: str
    surface_selected: str
    chrome_accent: str

    def css_variables(self) -> Dict[str, str]:
        """Map ``--q-*`` custom-property names to hex values."""
        out: Dict[str, str] = {}
        for field in _TOKEN_FIELDS:
            key = field.replace("_", "-")
            out[f"--q-{key}"] = getattr(self, field)
        return out

    def jupyterlab_variables(self) -> Dict[str, str]:
        """Bridge QuantUI palette tokens onto JupyterLab/Voilà ``--jp-*`` vars.

        ipywidgets tab bars, dropdowns, and inputs read JupyterLab theme
        variables — not ``--q-*`` — so palette switches must remap both.
        """
        p = self
        surface = p.bg_panel
        return {
            "--jp-layout-color0": p.page_bg,
            "--jp-layout-color1": surface,
            "--jp-layout-color2": surface,
            "--jp-layout-color3": surface,
            "--jp-ui-font-color0": p.text_strong,
            "--jp-ui-font-color1": p.text_body,
            "--jp-ui-font-color2": p.text_muted,
            "--jp-ui-font-color3": p.text_subtle,
            "--jp-content-font-color0": p.text_strong,
            "--jp-content-font-color1": p.text_body,
            "--jp-content-font-color2": p.text_muted,
            "--jp-content-font-color3": p.text_subtle,
            "--jp-border-color0": p.border,
            "--jp-border-color1": p.border,
            "--jp-border-color2": p.border_strong,
            "--jp-input-background": p.surface_sunken,
            "--jp-input-border-color": p.border,
            "--jp-input-active-background": p.surface_sunken,
            "--jp-input-hover-background": p.surface_sunken,
            "--jp-cell-editor-background": surface,
            "--jp-cell-editor-active-background": surface,
            "--jp-toolbar-background": surface,
            "--jp-toolbar-active-background": surface,
            "--jp-brand-color1": p.accent_info,
            "--jp-brand-color2": p.accent_info,
            "--jp-error-color0": p.accent_error,
            "--jp-error-color1": p.accent_error,
            "--jp-warn-color0": p.accent_warning,
            "--jp-warn-color1": p.accent_warning,
            "--jp-success-color0": p.accent_success,
            "--jp-success-color1": p.accent_success,
            "--jp-info-color0": p.accent_info,
            "--jp-info-color1": p.accent_info,
            "--jp-ui-inverse-font-color0": p.page_bg,
            "--jp-ui-inverse-font-color1": p.page_bg,
            "--jp-inverse-layout-color0": p.text_strong if p.is_dark else p.page_bg,
            "--jp-inverse-layout-color1": p.text_body if p.is_dark else p.bg_panel,
        }


def _accent_button_css() -> str:
    """Keep semantic ipywidgets buttons visibly distinct from chrome."""
    return (
        ".jupyter-button.mod-primary, button.jupyter-button.mod-primary "
        "{ background-color: var(--q-accent-info) !important; "
        "color: var(--q-page-bg) !important; "
        "border-color: var(--q-accent-info) !important; }\n"
        ".jupyter-button.mod-info, button.jupyter-button.mod-info "
        "{ background-color: var(--q-accent-info) !important; "
        "color: var(--q-page-bg) !important; "
        "border-color: var(--q-accent-info) !important; }\n"
        ".jupyter-button.mod-success, button.jupyter-button.mod-success "
        "{ background-color: var(--q-accent-success) !important; "
        "color: var(--q-page-bg) !important; "
        "border-color: var(--q-accent-success) !important; }\n"
        ".jupyter-button.mod-warning, button.jupyter-button.mod-warning "
        "{ background-color: var(--q-accent-warning) !important; "
        "color: var(--q-page-bg) !important; "
        "border-color: var(--q-accent-warning) !important; }\n"
        ".jupyter-button.mod-danger, button.jupyter-button.mod-danger "
        "{ background-color: var(--q-accent-error) !important; "
        "color: var(--q-page-bg) !important; "
        "border-color: var(--q-accent-error) !important; }\n"
        f"{disabled_button_css()}"
    )


def outlined_warning_button_css() -> str:
    """Warning buttons are outlined, not filled (UXP2.25).

    Every ``button_style="warning"`` button is a secondary action: Stop,
    Cancel, Cancel job, Clear, Revert, Reject, the basis-switch suggestion
    and "Go to Results" after a run with warnings. Filled, Stop sat next to
    Run as a second solid button, and under deuteranopia Run's green and the
    warning orange look alike. Outlined: warning-coloured text and edge on
    the panel (accent_warning clears 4.5:1 on every surface,
    tests/test_theme_contrast.py), filled on hover. ``html body`` outranks
    the filled rule in app._APP_CSS; :func:`disabled_button_css` (one more
    class) still wins for disabled buttons.
    """
    sel = "html body .jupyter-button.mod-warning, html body button.jupyter-button.mod-warning"
    hover = (
        "html body .jupyter-button.mod-warning:hover:not(:disabled), "
        "html body button.jupyter-button.mod-warning:hover:not(:disabled)"
    )
    return (
        f"{sel} "
        "{ background-color: transparent !important; "
        "color: var(--q-accent-warning) !important; "
        "border: 1px solid var(--q-accent-warning) !important; "
        "font-weight: 600 !important; }\n"
        f"{hover} "
        "{ background-color: var(--q-accent-warning) !important; "
        "color: var(--q-page-bg) !important; }\n"
    )


_ACCENT_MODS: Tuple[str, ...] = (
    "mod-primary",
    "mod-info",
    "mod-success",
    "mod-warning",
    "mod-danger",
)


def disabled_button_css() -> str:
    """A disabled accent button reads as disabled on every palette.

    Opacity alone was not enough: a 60 % bright green on navy looked like an
    ordinary muted green, so a disabled Run looked clickable (UI/UX review
    2026-12-05, UX-25). Disabled accent buttons drop to the panel surface with
    subtle text and a dashed border. ``:disabled`` adds a pseudo-class, so
    these rules outrank the enabled accent rules above.
    """
    sel = ", ".join(
        f".jupyter-button.{m}:disabled, button.jupyter-button.{m}:disabled"
        for m in _ACCENT_MODS
    )
    return (
        f"{sel} "
        "{ background-color: var(--q-bg-panel) !important; "
        "color: var(--q-text-subtle) !important; "
        "border: 1px dashed var(--q-border-strong) !important; "
        "opacity: 1 !important; box-shadow: none !important; "
        "cursor: not-allowed !important; }\n"
    )


# Everything a keyboard user can land on. One rule, so every control shows
# the same ring (UX-21: the old ring was the browser's 1 px default, the same
# look as an open menu title, and the Theme select had none at all).
_FOCUSABLE_SELECTORS: Tuple[str, ...] = (
    ".jupyter-widgets button",
    "button.jupyter-button",
    ".jupyter-widgets select",
    ".jupyter-widgets input",
    ".jupyter-widgets textarea",
    ".widget-dropdown select",
    ".lm-TabBar-tab",
    ".p-TabBar-tab",
    ".lm-AccordionPanel-title",
    ".jupyter-widget-Collapse-header",
    ".p-Collapse-header",
    "a",
    "summary",
    "[tabindex]",
)


def focus_ring_css() -> str:
    """A visible keyboard focus ring (WCAG 2.4.7 / 2.4.11).

    2 px in the palette's ``accent_info`` (>= 3:1 against both the panel and
    page backgrounds on every palette; ``tests/test_theme_contrast.py``),
    offset so it sits on the background rather than on the control's own
    fill. ``:focus-visible`` keeps mouse clicks free of the ring.
    """
    sel = ", ".join(f"{s}:focus-visible" for s in _FOCUSABLE_SELECTORS)
    return (
        f"{sel} "
        "{ outline: 2px solid var(--q-accent-info) !important; "
        "outline-offset: 2px !important; }\n"
    )


def scrollbar_css() -> str:
    """Scrollbars in the palette's colours, not the browser's light default.

    ``scrollbar-color`` (Firefox, Chrome 121+) plus ``::-webkit-scrollbar``
    for older WebKit/Blink. Thumb ``border_strong`` on a ``bg_panel`` track:
    >= 3:1 in every palette (tests/test_theme_contrast.py), so the thumb is
    findable (UI/UX review 2026-12-05, §4: scrollbars left unthemed).
    """
    return (
        "html, body, * "
        "{ scrollbar-color: var(--q-border-strong) var(--q-bg-panel) !important; }\n"
        "::-webkit-scrollbar { width: 12px; height: 12px; "
        "background: var(--q-bg-panel); }\n"
        "::-webkit-scrollbar-track, ::-webkit-scrollbar-corner "
        "{ background: var(--q-bg-panel); }\n"
        "::-webkit-scrollbar-thumb { background: var(--q-border-strong); "
        "border-radius: 6px; border: 3px solid var(--q-bg-panel); }\n"
        "::-webkit-scrollbar-thumb:hover { background: var(--q-text-subtle); }\n"
    )


def selection_css() -> str:
    """Selected text in the palette's accent (was the browser default).

    ``page_bg`` text on ``accent_info``: the accent-button pair, >= 4.5:1 in
    every palette.
    """
    return (
        "::selection { background: var(--q-accent-info) !important; "
        "color: var(--q-page-bg) !important; }\n"
    )


# Tab sets inside another tab's panel (Calculate → Molecule Input → Library
# was three borders deep; review §4). ipywidgets 8 class first, then the
# deprecated one.
NESTED_TAB_SELECTORS: Tuple[str, ...] = (
    ".widget-tab-contents .jupyter-widget-tab > .widget-tab-contents",
    ".widget-tab-contents .widget-tab > .widget-tab-contents",
)


def nested_box_css() -> str:
    """Flatten a box that sits directly inside another box.

    The inner tab panel loses its frame and its own background; one line
    under its tab bar still groups the tabs with their content.
    """
    sel = ", ".join(NESTED_TAB_SELECTORS)
    return (
        f"{sel} "
        "{ border: none !important; "
        "border-top: 1px solid var(--q-border) !important; "
        "background: transparent !important; "
        "padding: 12px 0 4px !important; }\n"
    )


# Root tab bar first, then the same parts inside a tab panel, which outrank
# them (one more class) and drop the header tint.
_TAB_BAR_PARTS: Tuple[str, ...] = (
    ".lm-TabBar",
    ".p-TabBar",
    ".lm-TabBar-content",
    ".p-TabBar-content",
)


def tab_bar_css() -> str:
    """The root tab bar is the app's header band (UXP2.25, layered tint).

    The bar takes ``surface_header`` (the palette hue, toned toward the
    page); the current tab takes the raised panel colour, so it joins the
    panel below it. Its marker is ipywidgets' own top bar (a ``::before``
    painted ``--jp-brand-color1``, i.e. accent_info), repainted in
    ``chrome_accent`` (>= 3:1 on the header and the panel,
    tests/test_theme_contrast.py). Tab sets inside a tab panel stay flat:
    no tint, same marker.
    """
    bar = ", ".join(_TAB_BAR_PARTS)
    nested_bar = ", ".join(f".widget-tab-contents {s}" for s in _TAB_BAR_PARTS)
    return (
        f"{bar} "
        "{ background: var(--q-surface-header) !important; "
        "border-color: var(--q-border-subtle) !important; }\n"
        ".lm-TabBar-tab, .p-TabBar-tab "
        "{ background: transparent !important; "
        "color: var(--q-text-body) !important; "
        "border-color: transparent !important; }\n"
        ".lm-TabBar-tab.lm-mod-current, .p-TabBar-tab.p-mod-current "
        "{ background: var(--q-bg-panel) !important; "
        "color: var(--q-text-strong) !important; "
        "border-color: var(--q-border-subtle) !important; "
        "border-bottom-color: var(--q-bg-panel) !important; "
        "font-weight: 600 !important; }\n"
        ".lm-TabBar-tab.lm-mod-current::before, "
        ".p-TabBar-tab.p-mod-current::before "
        "{ background: var(--q-chrome-accent) !important; }\n"
        f"{nested_bar} "
        "{ background: transparent !important; }\n"
        ".widget-tab-contents .lm-TabBar-tab.lm-mod-current, "
        ".widget-tab-contents .p-TabBar-tab.p-mod-current "
        "{ background: transparent !important; "
        "border-color: transparent !important; }\n"
    )


# Fields and logs sit a step below the panel. ``html body`` puts these
# above app._APP_CSS's single-class field rules, which load later and also
# use !important.
_FIELD_SELECTORS: Tuple[str, ...] = (
    ".jupyter-widgets select",
    ".jupyter-widgets input",
    ".jupyter-widgets textarea",
    ".widget-text input",
    ".widget-textarea textarea",
    ".widget-dropdown select",
    ".widget-combobox select",
    ".widget-select select",
    ".widget-int input",
    ".widget-float input",
)


def sunken_field_css() -> str:
    """Inputs and the run log take ``surface_sunken`` (UXP2.25).

    Field edges keep ``border`` (>= 3:1 on the sunken fill, WCAG 1.4.11).
    Range sliders are left to :func:`slider_chrome_css`.
    """
    sel = (
        ", ".join(f"html body {s}" for s in _FIELD_SELECTORS if "input" not in s)
        + ", "
        + ", ".join(
            f"html body {s}:not([type=range])" for s in _FIELD_SELECTORS if "input" in s
        )
    )
    return (
        f"{sel} "
        "{ background-color: var(--q-surface-sunken) !important; "
        "color: var(--q-text-body) !important; "
        "border-color: var(--q-border) !important; }\n"
        '.quantui-run-output, [class*="quantui-live-log"] '
        "{ background-color: var(--q-surface-sunken) !important; "
        "border-radius: 6px; }\n"
    )


def _neutral_button_css() -> str:
    """Default/neutral buttons blend with unified chrome surfaces."""
    return (
        ".jupyter-button:not(.mod-info):not(.mod-success):not(.mod-warning)"
        ":not(.mod-danger):not(.mod-primary), "
        "button.jupyter-button:not(.mod-info):not(.mod-success)"
        ":not(.mod-warning):not(.mod-danger):not(.mod-primary) "
        "{ background-color: var(--q-bg-panel) !important; "
        "color: var(--q-text-body) !important; "
        "border: 1px solid var(--q-border) !important; "
        "border-radius: 5px !important; }\n"
        # Selected ToggleButtons option. Same selector plus .mod-active so it
        # outranks the rule above; without it the chosen option looked exactly
        # like the others.
        ".jupyter-button.mod-active:not(.mod-info):not(.mod-success)"
        ":not(.mod-warning):not(.mod-danger):not(.mod-primary), "
        "button.jupyter-button.mod-active:not(.mod-info):not(.mod-success)"
        ":not(.mod-warning):not(.mod-danger):not(.mod-primary) "
        "{ background-color: var(--q-surface-selected) !important; "
        "color: var(--q-text-strong) !important; "
        "border-color: var(--q-chrome-accent) !important; "
        "box-shadow: inset 0 -2px 0 var(--q-chrome-accent) !important; "
        "font-weight: 600 !important; }\n"
    )


def slider_chrome_css() -> str:
    """High-contrast range-slider styling for ipywidgets and in-viewer scrubbers.

    WebKit requires ``-webkit-slider-runnable-track`` / ``-webkit-slider-thumb``;
    styling ``input[type=range]`` alone is often ignored. Thumb uses the accent
    colour with a page-bg ring so it stays visible on every palette.
    """
    bases = (
        ".jupyter-widgets input[type=range]",
        ".widget-slider input[type=range]",
        ".widget-hslider input[type=range]",
        "input.quantui-range[type=range]",
    )
    selectors = ", ".join(bases)

    def pseudo(name: str) -> str:
        return ", ".join(f"{b}::{name}" for b in bases)

    # One rule per engine: a selector list that mixes ::-webkit-* and
    # ::-moz-* pseudo-elements is invalid as a whole, so the combined rule was
    # dropped and Chromium drew no track at all.
    webkit_track = pseudo("-webkit-slider-runnable-track")
    webkit_thumb = pseudo("-webkit-slider-thumb")
    moz_track = pseudo("-moz-range-track")
    moz_thumb = pseudo("-moz-range-thumb")
    track_body = (
        "{ height: 10px !important; border-radius: 5px !important; "
        "background: var(--q-border-strong) !important; "
        "border: 1px solid var(--q-border) !important; "
        "box-shadow: inset 0 0 0 1px var(--q-page-bg) !important; }\n"
    )
    thumb_body = (
        "{ -webkit-appearance: none !important; appearance: none !important; "
        "width: 20px !important; height: 20px !important; "
        "border-radius: 50% !important; "
        "background: var(--q-accent-info) !important; "
        "border: 2px solid var(--q-page-bg) !important; "
        "box-shadow: 0 0 0 1px var(--q-accent-info), "
        "0 1px 4px rgba(0,0,0,0.45) !important; "
        "cursor: pointer !important; margin-top: -6px !important; }\n"
    )
    return (
        f"{selectors} "
        "{ -webkit-appearance: none !important; appearance: none !important; "
        "width: 100% !important; height: 20px !important; "
        "background: transparent !important; "
        "accent-color: var(--q-accent-info) !important; "
        "cursor: pointer !important; }\n"
        f"{webkit_track} {track_body}"
        f"{moz_track} {track_body}"
        f"{webkit_thumb} {thumb_body}"
        f"{moz_thumb} {thumb_body.replace(' margin-top: -6px !important;', '')}"
        ".widget-hslider .widget-readout, "
        ".widget-slider .widget-readout, "
        ".widget-float-slider .widget-readout "
        "{ color: var(--q-text-strong) !important; "
        "font-weight: 600 !important; min-width: 3.2em !important; }\n"
        f"{_nouislider_css()}"
    )


def _nouislider_css() -> str:
    """ipywidgets 8 sliders are noUiSlider ``div``s, not ``input[type=range]``.

    The native-range rules above only reach QuantUI's own in-viewer scrubbers.
    Without these, ``.noUi-connects`` (full track width) took the panel colour
    and hid the track on every palette, and the white handle vanished on
    Light.
    """
    scope = (".widget-slider", ".widget-hslider", ".widget-vslider")

    def sel(part: str) -> str:
        return ", ".join(f"{s} {part}" for s in scope)

    return (
        f"{sel('.noUi-target')}, {sel('.noUi-connects')} "
        "{ background: var(--q-border-strong) !important; "
        "border: none !important; box-shadow: none !important; "
        "border-radius: 3px !important; }\n"
        f"{sel('.noUi-connect')} "
        "{ background: var(--q-accent-info) !important; }\n"
        f"{sel('.noUi-handle')} "
        "{ background: var(--q-accent-info) !important; "
        "border: 2px solid var(--q-page-bg) !important; "
        "box-shadow: 0 0 0 1px var(--q-accent-info), "
        "0 1px 3px rgba(0,0,0,0.45) !important; "
        "cursor: pointer !important; }\n"
    )


def _widget_chrome_css() -> str:
    """CSS rules for ipywidgets/Lumino chrome (palette-agnostic — uses vars)."""
    surface = "var(--q-bg-panel)"
    return (
        "html, body, .voila-app, #voila-app-main "
        "{ background-color: var(--q-page-bg) !important; "
        "color: var(--q-text-body) !important; }\n"
        # Layered surfaces (UXP2.25): widgets are see-through, so the page
        # shows behind the app and only the containers below paint a raised
        # panel. Painting every widget bg_panel made the whole screen one
        # tone (2026-12-23 accessibility mock-ups).
        ".jp-OutputArea-output, .widget-html-content, .jp-RenderedHTMLCommon, "
        ".jupyter-widgets, .lm-Widget "
        "{ background-color: transparent !important; "
        "color: var(--q-text-body) !important; }\n"
        ".widget-tab-contents "
        f"{{ background-color: {surface} !important; "
        "color: var(--q-text-body) !important; "
        "border-color: var(--q-border-subtle) !important; }\n"
        # JupyterLab zebra-stripes tables shown through an Output with its
        # light-theme row colour (#f5f5f5): near-white rows under light text
        # on dark palettes (viewer audit VA.3, UV-Vis state table).
        ".jp-RenderedHTMLCommon tbody tr:nth-child(odd), "
        ".jp-RenderedHTMLCommon tbody tr:nth-child(even), "
        ".jp-RenderedHTMLCommon tbody tr:hover "
        "{ background: transparent !important; "
        "color: var(--q-text-body) !important; }\n"
        # py3Dmol viewers have a fixed pixel width; on a narrow window that
        # spilled past their panel. 3Dmol sizes its canvas from the
        # container, so capping the container is enough (viewer audit VA.8).
        'div[id^="3dmolviewer_"] { max-width: 100% !important; }\n'
        f"{tab_bar_css()}"
        ".lm-AccordionPanel-title, .lm-AccordionPanel-child, "
        ".p-Collapse-header, .p-Collapse-contents "
        f"{{ background: {surface} !important; "
        "color: var(--q-text-body) !important; "
        "border-color: var(--q-border-subtle) !important; }\n"
        f"{sunken_field_css()}"
        f"{_neutral_button_css()}"
        f"{_accent_button_css()}"
        f"{outlined_warning_button_css()}"
        f"{focus_ring_css()}"
        f"{slider_chrome_css()}"
        f"{scrollbar_css()}"
        f"{selection_css()}"
        f"{nested_box_css()}"
        ".quantui-info-box "
        f"{{ background: {surface} !important; "
        "color: var(--q-text-body) !important; "
        # One thin accent border, no 4 px side stripe (UX-33).
        "border: 1px solid var(--q-accent-info) !important; "
        "padding: 10px; border-radius: 5px; margin-bottom: 10px; }\n"
        ".quantui-info-box small "
        "{ color: var(--q-text-muted) !important; }\n"
    )


def _light_palette() -> ThemePalette:
    """Bright: white page, slate text, blue accent (called "Light" before 0.14)."""
    return ThemePalette(
        palette_id="Bright",
        display_name="Bright",
        is_dark=False,
        page_bg=PAGE_BG,
        border=BORDER,
        border_strong=BORDER_STRONG,
        border_legacy=BORDER_LEGACY,
        bg_panel=BG_PANEL,
        text_heading=TEXT_HEADING,
        text_label=TEXT_LABEL,
        text_secondary=TEXT_SECONDARY,
        text_muted=TEXT_MUTED,
        text_muted_light=TEXT_MUTED_LIGHT,
        text_faint=TEXT_FAINT,
        text_subtle=TEXT_SUBTLE,
        text_body=TEXT_BODY,
        text_strong=TEXT_STRONG,
        text_slate=TEXT_SLATE,
        text_slate_dark=TEXT_SLATE_DARK,
        accent_error=ACCENT_ERROR,
        accent_error_alt=ACCENT_ERROR_ALT,
        accent_success=ACCENT_SUCCESS,
        accent_success_bg=ACCENT_SUCCESS_BG,
        accent_success_alt=ACCENT_SUCCESS_ALT,
        accent_warning=ACCENT_WARNING,
        accent_warning_light=ACCENT_WARNING_LIGHT,
        accent_info=ACCENT_INFO,
        accent_purple=ACCENT_PURPLE,
        accent_teal=ACCENT_TEAL,
        surface_info_bg=SURFACE_INFO_BG,
        surface_purple_bg=SURFACE_PURPLE_BG,
        surface_warning_bg=SURFACE_WARNING_BG,
        surface_teal_bg=SURFACE_TEAL_BG,
        surface_green_bg=SURFACE_GREEN_BG,
        surface_orange_bg=SURFACE_ORANGE_BG,
        surface_muted_bg=SURFACE_MUTED_BG,
        surface_error_bg=SURFACE_ERROR_BG,
        surface_sunken=SURFACE_SUNKEN,
        surface_header=SURFACE_HEADER,
        border_subtle=BORDER_SUBTLE,
        surface_selected=SURFACE_SELECTED,
        chrome_accent=CHROME_ACCENT,
    )


def _dark_palette() -> ThemePalette:
    return ThemePalette(
        palette_id="Dark",
        display_name="Dark",
        is_dark=True,
        page_bg="#0f172a",
        border="#64748b",
        border_strong="#94a3b8",
        border_legacy="#475569",
        bg_panel="#222832",
        text_heading="#f8fafc",
        text_label="#e2e8f0",
        text_secondary="#cbd5e1",
        text_muted="#94a3b8",
        text_muted_light="#94a3b8",
        # >= 4.5:1 on bg_panel #1e293b (audit UI-7; #64748b was 3.1:1).
        text_faint="#8794aa",
        text_subtle="#8794aa",
        text_body="#e2e8f0",
        text_strong="#f1f5f9",
        text_slate="#94a3b8",
        text_slate_dark="#cbd5e1",
        accent_error="#f87171",
        accent_error_alt="#ef4444",
        accent_success="#4ade80",
        accent_success_bg="#14532d",
        accent_success_alt="#22c55e",
        accent_warning="#fbbf24",
        accent_warning_light="#fcd34d",
        accent_info="#60a5fa",
        accent_purple="#a78bfa",
        accent_teal="#2dd4bf",
        surface_info_bg="#1e3a5f",
        surface_purple_bg="#2e1f5e",
        surface_warning_bg="#422006",
        surface_teal_bg="#134e4a",
        surface_green_bg="#14532d",
        surface_orange_bg="#431407",
        surface_muted_bg="#334155",
        surface_error_bg="#450a0a",
        surface_sunken="#141b2c",
        surface_header="#2e4d79",
        border_subtle="#363f4d",
        surface_selected="#2e415a",
        chrome_accent="#60a5fa",
    )


def _midnight_palette() -> ThemePalette:
    return ThemePalette(
        palette_id="Midnight",
        display_name="Midnight",
        is_dark=True,
        page_bg="#000000",
        border="#64748b",
        border_strong="#94a3b8",
        border_legacy="#475569",
        bg_panel="#000000",
        text_heading="#f8fafc",
        text_label="#e2e8f0",
        text_secondary="#cbd5e1",
        text_muted="#94a3b8",
        text_muted_light="#94a3b8",
        # >= 4.5:1 on black (#64748b was 4.41:1; UX-24).
        text_faint="#7c8aa0",
        text_subtle="#7c8aa0",
        text_body="#e2e8f0",
        text_strong="#f1f5f9",
        text_slate="#94a3b8",
        text_slate_dark="#cbd5e1",
        accent_error="#f87171",
        accent_error_alt="#ef4444",
        accent_success="#4ade80",
        accent_success_bg="#052e16",
        accent_success_alt="#22c55e",
        accent_warning="#fbbf24",
        accent_warning_light="#fcd34d",
        accent_info="#60a5fa",
        accent_purple="#a78bfa",
        accent_teal="#2dd4bf",
        surface_info_bg="#000000",
        surface_purple_bg="#000000",
        surface_warning_bg="#000000",
        surface_teal_bg="#000000",
        surface_green_bg="#000000",
        surface_orange_bg="#000000",
        surface_muted_bg="#111111",
        surface_error_bg="#1a0000",
        surface_sunken="#000000",
        surface_header="#000000",
        border_subtle="#1e232a",
        surface_selected="#132132",
        chrome_accent="#60a5fa",
    )


def _dark_blue_palette() -> ThemePalette:
    return ThemePalette(
        palette_id="Dark Blue",
        display_name="Dark Blue",
        is_dark=True,
        page_bg="#0a1628",
        border="#7a9fcc",
        border_strong="#8fb0d9",
        border_legacy="#3d5a80",
        bg_panel="#182637",
        text_heading="#e8f0ff",
        text_label="#c5d9f2",
        text_secondary="#a8c4e8",
        text_muted="#8fb0d9",
        text_muted_light="#7a9fcc",
        # >= 4.5:1 on bg_panel (#6b8fbf was 4.46:1; UX-24).
        text_faint="#7a9fcc",
        text_subtle="#7a9fcc",
        text_body="#d6e6ff",
        text_strong="#f0f6ff",
        text_slate="#8fb0d9",
        text_slate_dark="#a8c4e8",
        accent_error="#f87171",
        accent_error_alt="#ef4444",
        accent_success="#4ade80",
        accent_success_bg="#0d3320",
        accent_success_alt="#22c55e",
        accent_warning="#fbbf24",
        accent_warning_light="#fcd34d",
        accent_info="#7eb6ff",
        accent_purple="#a78bfa",
        accent_teal="#5eead4",
        surface_info_bg="#0f2847",
        surface_purple_bg="#1a1a4e",
        surface_warning_bg="#3d2a06",
        surface_teal_bg="#0d3330",
        surface_green_bg="#0d3320",
        surface_orange_bg="#3d1a0a",
        surface_muted_bg="#1a3352",
        surface_error_bg="#2a1530",
        surface_sunken="#0e1a2c",
        surface_header="#36537a",
        border_subtle="#354a64",
        surface_selected="#2c435f",
        chrome_accent="#7eb6ff",
    )


def _hot_pink_palette() -> ThemePalette:
    return ThemePalette(
        palette_id="Hot Pink",
        display_name="Hot Pink",
        is_dark=True,
        page_bg="#1a0514",
        border="#ca89ab",
        border_strong="#f472b6",
        border_legacy="#db2777",
        bg_panel="#2f1631",
        text_heading="#fff0f6",
        text_label="#f3d4e5",
        text_secondary="#dabacb",
        text_muted="#c28ea9",
        text_muted_light="#b27492",
        # >= 4.5:1 on bg_panel (#db2777 was 3.47:1; UX-24).
        text_faint="#bd91a7",
        text_subtle="#bd91a7",
        text_body="#fce7f3",
        text_strong="#fff5f8",
        text_slate="#c28ea9",
        text_slate_dark="#dabacb",
        accent_error="#f87171",
        accent_error_alt="#ef4444",
        accent_success="#4ade80",
        accent_success_bg="#1a3320",
        accent_success_alt="#22c55e",
        # Orange, not the amber #fbbf24 of the other dark palettes: yellow
        # warning buttons clashed with the pink (UXP2.24). 7.25:1 on bg_panel
        # (7.05:1 on the pre-UXP2.25 panel), 8.63:1 for page_bg text on it.
        accent_warning="#fb923c",
        accent_warning_light="#fdba74",
        accent_info="#38bdf8",
        accent_purple="#e879f9",
        accent_teal="#2dd4bf",
        surface_info_bg="#2d0f35",
        surface_purple_bg="#4a0d52",
        surface_warning_bg="#3d1a20",
        surface_teal_bg="#1a2e2a",
        surface_green_bg="#1a3320",
        surface_orange_bg="#3d2010",
        surface_muted_bg="#4a1548",
        surface_error_bg="#4a0d2a",
        surface_sunken="#1f091b",
        surface_header="#6a1e47",
        border_subtle="#682550",
        surface_selected="#552046",
        chrome_accent="#ec4899",
    )


def _dark_maroon_palette() -> ThemePalette:
    return ThemePalette(
        palette_id="Dark Maroon",
        display_name="Dark Maroon",
        is_dark=True,
        page_bg="#1a0a0f",
        border="#8e747d",
        border_strong="#a06b7d",
        border_legacy="#6b4554",
        bg_panel="#25161a",
        text_heading="#fce8ef",
        text_label="#e1c8d0",
        text_secondary="#c3b1b7",
        text_muted="#a59298",
        text_muted_light="#958288",
        # >= 4.5:1 on bg_panel (#986878 was 3.78:1; UX-24).
        text_faint="#a19198",
        text_subtle="#a19198",
        text_body="#f0d8e0",
        text_strong="#fff5f8",
        text_slate="#a59298",
        text_slate_dark="#c3b1b7",
        accent_error="#f87171",
        accent_error_alt="#ef4444",
        accent_success="#4ade80",
        accent_success_bg="#1a3320",
        accent_success_alt="#22c55e",
        # The Hot Pink orange (UXP2.24 question 3, instructor 2026-12-24):
        # the amber clashed with the red-toned chrome too. 7.68:1 on
        # bg_panel, 8.48:1 for page_bg text on it.
        accent_warning="#fb923c",
        accent_warning_light="#fdba74",
        accent_info="#93c5fd",
        accent_purple="#c4b5fd",
        accent_teal="#5eead4",
        surface_info_bg="#2d1219",
        surface_purple_bg="#2a1a3d",
        surface_warning_bg="#3d2a10",
        surface_teal_bg="#1a2e2a",
        surface_green_bg="#1a3320",
        surface_orange_bg="#3d2010",
        surface_muted_bg="#3d2430",
        surface_error_bg="#3d1015",
        surface_sunken="#1d0d12",
        surface_header="#5a3541",
        border_subtle="#442a32",
        surface_selected="#442a32",
        chrome_accent="#c27a92",
    )


def _warm_palette() -> ThemePalette:
    """Warm (default): cream page, warm charcoal text, deep teal accent.

    Every text token is at least 4.5:1 on ``page_bg``, ``bg_panel`` and
    ``surface_muted_bg``; button text (``page_bg``) at least 4.5:1 on each
    accent fill; borders and ``accent_info`` (focus ring) at least 3:1.
    """
    return ThemePalette(
        palette_id="Warm",
        display_name="Warm",
        is_dark=False,
        page_bg="#fffaf0",
        border="#8a7b66",
        border_strong="#776953",
        border_legacy="#ddd3c2",
        bg_panel="#fbf4e6",
        text_heading="#1c1915",
        text_label="#46403a",
        text_secondary="#4d4640",
        text_muted="#625a52",
        text_muted_light="#655d55",
        text_faint="#69615a",
        text_subtle="#69615a",
        text_body="#34302b",
        text_strong="#25221e",
        text_slate="#625a52",
        text_slate_dark="#4d4640",
        accent_error="#b4231b",
        accent_error_alt="#a8201a",
        accent_success="#2c6e3a",
        accent_success_bg="#eaf3e3",
        accent_success_alt="#35733f",
        accent_warning="#9a4b00",
        accent_warning_light="#985c06",
        accent_info="#0d6a6c",
        accent_purple="#6b3fa0",
        accent_teal="#0f6b5c",
        surface_info_bg="#e2f0ec",
        surface_purple_bg="#f2ebf6",
        surface_warning_bg="#fbefd6",
        surface_teal_bg="#e3f1ea",
        surface_green_bg="#e9f3e2",
        surface_orange_bg="#fcecdc",
        surface_muted_bg="#efe6d6",
        surface_error_bg="#f9e3dc",
        surface_sunken="#fffaf0",
        surface_header="#ddeaea",
        border_subtle="#d9d0c0",
        surface_selected="#cbd8ce",
        chrome_accent="#0d6a6c",
    )


PALETTES: Dict[str, ThemePalette] = {
    p.palette_id: p
    for p in (
        _warm_palette(),
        _light_palette(),
        _dark_palette(),
        _midnight_palette(),
        _dark_blue_palette(),
        _dark_maroon_palette(),
        _hot_pink_palette(),
    )
}

PALETTE_IDS: Tuple[str, ...] = tuple(PALETTES.keys())
DEFAULT_PALETTE_ID = "Warm"

# Old palette ids still accepted (saved settings, scripts): old id → current id.
PALETTE_ALIASES: Dict[str, str] = {"Light": "Bright"}


def resolve_palette_id(palette_id: str) -> str:
    """Map an old palette id to its current name; unknown ids pass through."""
    return PALETTE_ALIASES.get(palette_id, palette_id)


def get_palette(palette_id: str) -> ThemePalette:
    """Return a palette by id (old ids accepted), falling back to the default."""
    return PALETTES.get(resolve_palette_id(palette_id), PALETTES[DEFAULT_PALETTE_ID])


LOGO_CLASS = "quantui-logo"


def logo_css(palette: ThemePalette) -> str:
    """Header logo backdrop: a soft light disc on dark palettes (UX-35).

    The logo's blue core is drawn for light backgrounds; on navy it was a dim
    dot. Light palettes need nothing.
    """
    if not palette.is_dark:
        return f".{LOGO_CLASS} {{ background: none !important; }}\n"
    return (
        f".{LOGO_CLASS} {{ border-radius: 50% !important; background: "
        "radial-gradient(circle at center, rgba(241,245,249,0.92) 0, "
        "rgba(241,245,249,0.92) 30%, rgba(241,245,249,0) 62%) !important; }\n"
    )


def theme_css_block(palette_id: str) -> str:
    """Inject CSS custom properties for *palette_id*."""
    palette = get_palette(palette_id)
    merged: Dict[str, str] = {}
    merged.update(palette.css_variables())
    merged.update(palette.jupyterlab_variables())
    lines = [f"  {k}: {v};" for k, v in merged.items()]
    vars_block = "\n".join(lines)
    chrome = _widget_chrome_css() + logo_css(palette)
    css_text = ":root {\n" f"{vars_block}\n" "}\n" f"{chrome}"
    return theme_injection_html(css_text)


def theme_injection_html(css_text: str, *, style_id: str = "quantui-theme-css") -> str:
    """Return HTML that installs *css_text* on ``document.head`` (Voilà-safe).

    ``<style>`` tags emitted inside widget Output areas are not always applied
    globally under Voilà; installing (or updating) a single head ``<style>``
    element keeps palette + JupyterLab bridge vars authoritative.
    """
    import json

    payload = json.dumps(css_text)
    sid = json.dumps(style_id)
    return (
        "<script>"
        "(function(){"
        f"var id={sid};"
        f"var css={payload};"
        "var el=document.getElementById(id);"
        "if(!el){el=document.createElement('style');el.id=id;document.head.appendChild(el);}"
        "el.textContent=css;"
        "})();"
        "</script>"
    )


def _lighter(a: str, b: str) -> str:
    """Return whichever of two ``#rrggbb`` colours has the higher luminance."""

    def lum(h: str) -> float:
        h = h.lstrip("#")
        if len(h) == 3:
            h = "".join(c * 2 for c in h)
        r, g, b_ = (int(h[i : i + 2], 16) / 255 for i in (0, 2, 4))
        return 0.2126 * r + 0.7152 * g + 0.0722 * b_

    return a if lum(a) >= lum(b) else b


def plotly_colors(palette_id: str) -> dict:
    """Plotly layout colours for the selected palette."""
    palette = get_palette(palette_id)
    return {
        "plot_bgcolor": palette.bg_panel,
        "paper_bgcolor": palette.page_bg,
        "font_color": palette.text_strong,
        "grid_color": palette.border,
        # Axis and zero lines: one step stronger than the grid, so they stay
        # visible on dark palettes (the plotly_white default is a pale
        # blue-gray meant for white backgrounds).
        "axis_line_color": palette.border_strong,
        # Dark palettes: the panel colour rather than pure black, so 3D
        # viewers sit in the page instead of punching a black hole in it.
        # Light palettes use the lighter of page and panel (white for Bright,
        # the cream page for Warm) so plotted colours keep their contrast.
        "scene_bgcolor": (
            palette.bg_panel
            if palette.is_dark
            else _lighter(palette.page_bg, palette.bg_panel)
        ),
    }


# Data colours for plot traces (UI/UX review 2026-12-05, UX-32). Plots sit
# on the palette's surfaces (a cream page to pure black), and the same
# figure goes into standalone exports, so these are mid-tones: each keeps
# >= 3:1 against bg_panel, page_bg and the 3D scene colour of every palette
# (tests/test_theme_contrast.py). The old #2563eb / #2171b5 blues were 2.8:1
# on Dark, the grey "virtual" levels 1.7:1 on Bright.
PLOT_DATA_COLORS: Dict[str, str] = {
    "blue": "#3b82f6",
    "red": "#ef4444",
    "orange": "#e6550d",
    "green": "#059669",
    "teal": "#0d9488",
    "purple": "#8b5cf6",
    "grey": "#808080",
}


def plot_chrome(palette_id: str = DEFAULT_PALETTE_ID) -> dict:
    """Grid, axis-line and font colours for a plot module's own defaults.

    The app re-themes every in-app figure (``QuantUIApp._apply_plotly_theme``);
    this gives the plot modules the same palette-derived chrome when they are
    used on their own, instead of fixed light-theme greys.
    """
    return plotly_colors(palette_id)


# ── Status cues by shape and word, not colour alone (UXP2.25) ───────────────
# Under deuteranopia success green and error red are nearly the same colour
# on every dark palette (ΔE 9), and on Warm warning and error are ΔE 4
# (2026-12-23 audit). So every status mark has its own shape, and a status
# line says its state in words for screen readers.

SR_ONLY_CLASS = "quantui-sr-only"  # same class as app_a11y.SR_ONLY_CLASS

STATUS_KINDS: Tuple[str, ...] = (
    "success",
    "warning",
    "error",
    "info",
    "running",
    "idle",
)

_STATUS_COLOR: Dict[str, str] = {
    "success": "var(--q-accent-success)",
    "warning": "var(--q-accent-warning)",
    "error": "var(--q-accent-error)",
    "info": "var(--q-accent-info)",
    "running": "var(--q-accent-warning)",
    "idle": "var(--q-text-subtle)",
}

STATUS_WORDS: Dict[str, str] = {
    "success": "Success",
    "warning": "Warning",
    "error": "Error",
    "info": "Note",
    "running": "Running",
    "idle": "Idle",
}

# (filled shape, glyph drawn over it in the page colour); 16 x 16 box.
_STATUS_SHAPES: Dict[str, Tuple[str, str]] = {
    # disc + tick
    "success": ("M8 1a7 7 0 100 14A7 7 0 008 1z", "M4.6 8.3l2.2 2.2 4.6-4.8"),
    # triangle + exclamation mark
    "warning": ("M8 1.2l7.2 13.1H.8z", "M8 5.8v3.9M8 11.7v.5"),
    # octagon + cross
    "error": ("M5 1h6l4 4v6l-4 4H5l-4-4V5z", "M5.6 5.6l4.8 4.8M10.4 5.6l-4.8 4.8"),
    # disc + "i"
    "info": ("M8 1a7 7 0 100 14A7 7 0 008 1z", "M8 7.2v4.6M8 4.6v.4"),
    # ring with a filled quarter: in progress
    "running": (
        "M8 1a7 7 0 100 14A7 7 0 008 1zm0 2a5 5 0 110 10A5 5 0 018 3z"
        "M8 3a5 5 0 015 5H8z",
        "",
    ),
    # hollow ring: nothing happening
    "idle": ("M8 1a7 7 0 100 14A7 7 0 008 1zm0 2a5 5 0 110 10A5 5 0 018 3z", ""),
}


def status_icon_svg(kind: str) -> str:
    """A 1 em status mark whose shape says the state (UXP2.25).

    Filled in ``currentColor`` (set ``color`` on a parent), glyph in the page
    colour; decorative to screen readers (``aria-hidden``), so pair it with
    words, as :func:`status_html` does.
    """
    shape, glyph = _STATUS_SHAPES.get(kind, _STATUS_SHAPES["info"])
    stroke = (
        f'<path d="{glyph}" fill="none" stroke="var(--q-page-bg)" '
        'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>'
        if glyph
        else ""
    )
    return (
        '<svg class="quantui-status-icon" width="1em" height="1em" '
        'viewBox="0 0 16 16" aria-hidden="true" focusable="false" '
        'style="flex:none;vertical-align:-0.125em">'
        f'<path d="{shape}" fill="currentColor" fill-rule="evenodd"/>{stroke}</svg>'
    )


def status_html(kind: str, text_html: str, *, font_size: str = "") -> str:
    """A status line: shape icon, a hidden "Error:"-style word, then the text.

    *text_html* must already be escaped. Sighted users get the shape as well
    as the colour; screen readers hear the state word first.
    """
    color = _STATUS_COLOR.get(kind, _STATUS_COLOR["info"])
    size = f"font-size:{font_size};" if font_size else ""
    word = STATUS_WORDS.get(kind, "Note")
    return (
        f'<span class="quantui-status quantui-status-{kind}" '
        f'style="color:{color};{size}display:inline-flex;align-items:baseline;'
        f'gap:5px">{status_icon_svg(kind)}'
        f'<span><span class="{SR_ONLY_CLASS}">{word}: </span>{text_html}</span></span>'
    )


_ALERT_TOKENS: Dict[str, Tuple[str, str]] = {
    "error": ("surface-error-bg", "accent-error"),
    "warning": ("surface-warning-bg", "accent-warning"),
    "info": ("surface-info-bg", "accent-info"),
}


def alert_box_style(kind: str = "error", *, padding: str = "14px") -> str:
    """Inline style for a run error / warning / info box, from theme tokens.

    Replaces light-only boxes (#fef2f2 on a dark page, UX-32). Text inside
    uses ``text_body`` and the accent; both clear 4.5:1 on the box surface in
    every palette (tests/test_theme_contrast.py).
    """
    bg, edge = _ALERT_TOKENS[kind]
    return (
        f"background:var(--q-{bg});border:1px solid var(--q-{edge});"
        f"border-radius:8px;padding:{padding};margin:8px 0;"
        "color:var(--q-text-body)"
    )


class _CssVarRefs:
    """CSS ``var(--q-*)`` references for inline HTML — theme-switchable."""

    BORDER = "var(--q-border)"
    BORDER_STRONG = "var(--q-border-strong)"
    BORDER_LEGACY = "var(--q-border-legacy)"
    BG_PANEL = "var(--q-bg-panel)"
    PAGE_BG = "var(--q-page-bg)"
    TEXT_HEADING = "var(--q-text-heading)"
    TEXT_LABEL = "var(--q-text-label)"
    TEXT_SECONDARY = "var(--q-text-secondary)"
    TEXT_MUTED = "var(--q-text-muted)"
    TEXT_MUTED_LIGHT = "var(--q-text-muted-light)"
    TEXT_FAINT = "var(--q-text-faint)"
    TEXT_SUBTLE = "var(--q-text-subtle)"
    TEXT_BODY = "var(--q-text-body)"
    TEXT_STRONG = "var(--q-text-strong)"
    TEXT_SLATE = "var(--q-text-slate)"
    TEXT_SLATE_DARK = "var(--q-text-slate-dark)"
    ACCENT_ERROR = "var(--q-accent-error)"
    ACCENT_ERROR_ALT = "var(--q-accent-error-alt)"
    ACCENT_SUCCESS = "var(--q-accent-success)"
    ACCENT_SUCCESS_BG = "var(--q-accent-success-bg)"
    ACCENT_SUCCESS_ALT = "var(--q-accent-success-alt)"
    ACCENT_WARNING = "var(--q-accent-warning)"
    ACCENT_WARNING_LIGHT = "var(--q-accent-warning-light)"
    ACCENT_INFO = "var(--q-accent-info)"
    ACCENT_PURPLE = "var(--q-accent-purple)"
    ACCENT_TEAL = "var(--q-accent-teal)"
    SURFACE_INFO_BG = "var(--q-surface-info-bg)"
    SURFACE_PURPLE_BG = "var(--q-surface-purple-bg)"
    SURFACE_WARNING_BG = "var(--q-surface-warning-bg)"
    SURFACE_TEAL_BG = "var(--q-surface-teal-bg)"
    SURFACE_GREEN_BG = "var(--q-surface-green-bg)"
    SURFACE_ORANGE_BG = "var(--q-surface-orange-bg)"
    SURFACE_MUTED_BG = "var(--q-surface-muted-bg)"
    SURFACE_ERROR_BG = "var(--q-surface-error-bg)"
    SURFACE_SUNKEN = "var(--q-surface-sunken)"
    SURFACE_HEADER = "var(--q-surface-header)"
    BORDER_SUBTLE = "var(--q-border-subtle)"
    SURFACE_SELECTED = "var(--q-surface-selected)"
    CHROME_ACCENT = "var(--q-chrome-accent)"


css = _CssVarRefs()


def frame_viewer_html(view_html: str, *, width: int, controls: str = "") -> str:
    """Wrap a 3-D viewer fragment in the standard frame, sized to the viewer."""
    if controls:
        controls = f'<div style="padding:0 8px 6px">{controls}</div>'
    return (
        f'<div style="width:{width}px;max-width:100%;'
        f"border:1px solid {css.BORDER_STRONG};border-radius:6px;"
        f'overflow:hidden">{view_html}{controls}</div>'
    )


__all__ = [
    "PLOT_DATA_COLORS",
    "alert_box_style",
    "plot_chrome",
    "ACCENT_ERROR",
    "ACCENT_ERROR_ALT",
    "ACCENT_INFO",
    "ACCENT_PURPLE",
    "ACCENT_SUCCESS",
    "ACCENT_SUCCESS_ALT",
    "ACCENT_SUCCESS_BG",
    "ACCENT_TEAL",
    "ACCENT_WARNING",
    "ACCENT_WARNING_LIGHT",
    "BG_PANEL",
    "BORDER",
    "BORDER_LEGACY",
    "BORDER_STRONG",
    "DEFAULT_PALETTE_ID",
    "PALETTE_ALIASES",
    "PAGE_BG",
    "PALETTE_IDS",
    "PALETTES",
    "TEXT_BODY",
    "TEXT_FAINT",
    "TEXT_HEADING",
    "TEXT_LABEL",
    "TEXT_MUTED",
    "TEXT_MUTED_LIGHT",
    "TEXT_SECONDARY",
    "TEXT_SLATE",
    "TEXT_SLATE_DARK",
    "TEXT_STRONG",
    "TEXT_SUBTLE",
    "ThemePalette",
    "css",
    "disabled_button_css",
    "focus_ring_css",
    "nested_box_css",
    "outlined_warning_button_css",
    "STATUS_KINDS",
    "STATUS_WORDS",
    "status_html",
    "status_icon_svg",
    "sunken_field_css",
    "tab_bar_css",
    "scrollbar_css",
    "selection_css",
    "frame_viewer_html",
    "LOGO_CLASS",
    "logo_css",
    "get_palette",
    "resolve_palette_id",
    "plotly_colors",
    "theme_css_block",
    "theme_injection_html",
]
