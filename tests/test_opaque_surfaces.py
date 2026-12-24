"""Surfaces that content passes behind stay opaque under the layered tint.

The layered-tint chrome (UXP2.25, ``theme._widget_chrome_css``) makes every
widget transparent with ``.jupyter-widgets, .lm-Widget {background-color:
transparent !important}``. A one-class rule with a plain ``background`` then
loses, so the sticky status bar went see-through (the tab content showed under
it), and so did the Help drawer, open menus, the setup dialog and the
completion banner. Each now uses a two-class ``.lm-Widget.X`` selector with
``!important``, which wins whatever order the style blocks load in.
"""

from __future__ import annotations

import re

import pytest

from quantui import app as app_mod
from quantui import app_menubar, app_pick_mode, app_setup_dialog, app_workspace, theme


def _opaque_rule(css: str, cls: str) -> bool:
    """True if ``.lm-Widget.<cls> { background...: ... !important }`` exists."""
    pattern = (
        r"\.lm-Widget\."
        + re.escape(cls)
        + r"(?![\w-])[^{}]*\{[^}]*background(?:-color)?:"
        r"[^;}]*!important"
    )
    return re.search(pattern, css) is not None


@pytest.mark.parametrize(
    ("css", "cls"),
    [
        (app_workspace.WORKSPACE_CSS, app_workspace.FOOTER_CLASS),
        (app_workspace.WORKSPACE_CSS, app_workspace.PANE_CLASS),
        (app_menubar.MENUBAR_CSS, app_menubar.MENU_LIST_CLASS),
        (app_setup_dialog.SETUP_DIALOG_CSS, app_setup_dialog.PANEL_CLASS),
        (app_setup_dialog.SETUP_DIALOG_CSS, "quantui-modal-head"),
        (app_setup_dialog.SETUP_DIALOG_CSS, "quantui-modal-foot"),
        (app_pick_mode.PICK_BANNER_CSS, app_pick_mode.BANNER_CLASS),
        (app_mod._APP_CSS, "quantui-drawer"),
        (app_mod._APP_CSS, "quantui-completion-banner"),
    ],
)
def test_surface_outranks_transparent_widgets(css, cls):
    assert _opaque_rule(css, cls), f".lm-Widget.{cls} needs an !important background"


def test_transparent_widget_rule_is_one_class():
    """The rule being outranked: if it ever gains a second class, the
    ``.lm-Widget.X`` overrides above no longer win."""
    chrome = theme._widget_chrome_css()
    assert ".jupyter-widgets, .lm-Widget " in chrome
    assert "background-color: transparent !important" in chrome
