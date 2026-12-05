"""Warm default palette and the Light → Bright rename (0.14)."""

from __future__ import annotations

import json

from quantui import theme
from quantui.user_settings import ThemeSettings, UserSettings


def test_warm_is_the_default():
    assert theme.DEFAULT_PALETTE_ID == "Warm"
    assert ThemeSettings().palette == "Warm"
    assert theme.PALETTE_IDS[0] == "Warm"
    assert theme.get_palette("no-such-palette").palette_id == "Warm"


def test_light_is_now_bright():
    assert "Light" not in theme.PALETTE_IDS
    assert theme.resolve_palette_id("Light") == "Bright"
    assert theme.get_palette("Light").palette_id == "Bright"
    assert theme.plotly_colors("Light") == theme.plotly_colors("Bright")


def test_saved_light_setting_loads_as_bright(tmp_path):
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({"_schema_version": 1, "theme": {"palette": "Light"}}))
    assert UserSettings.load(path).theme.palette == "Bright"


def test_warm_is_light_and_cream():
    warm = theme.get_palette("Warm")
    assert warm.is_dark is False
    assert warm.page_bg == "#fffaf0"
    assert warm.accent_info == "#0d6a6c"


def test_saved_light_opens_the_app_on_bright(tmp_path, monkeypatch):
    import pytest

    pytest.importorskip("pyscf")
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({"_schema_version": 1, "theme": {"palette": "Light"}}))
    monkeypatch.setenv("QUANTUI_SETTINGS_PATH", str(path))
    from quantui.app import QuantUIApp

    app = QuantUIApp()
    assert app.theme_btn.value == "Bright"


def test_raman_plot_follows_a_theme_switch():
    import pytest

    pytest.importorskip("pyscf")
    from quantui.app import QuantUIApp

    app = QuantUIApp()
    app.theme_btn.value = "Dark"
    app._last_raman_freqs = [1600.0, 3700.0, 3800.0]
    app._last_raman_acts = [5.0, 80.0, 30.0]
    app._last_raman_labels = None
    app._update_raman_figure("Stick", 20.0)
    dark_font = app._last_raman_fig.layout.font.color
    app.theme_btn.value = "Bright"
    assert (
        app._last_raman_fig.layout.font.color
        == theme.plotly_colors("Bright")["font_color"]
    )
    assert app._last_raman_fig.layout.font.color != dark_font


def test_pes_minimum_star_has_an_outline():
    import pytest

    pytest.importorskip("plotly")
    from quantui.pes_scan_2d_plot import build_pes_2d_figure
    from tests.test_pes_scan_2d import _fake_result

    fig = build_pes_2d_figure(_fake_result())
    star = next(t for t in fig.data if t.name == "Minimum")
    assert star.marker.line.width >= 1.5
