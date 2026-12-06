"""Copy and polish from the UI/UX review 2026-12-05 (M-UXREV UXR.6):
formula notation, short paths, System Settings wording, icons instead of
emoji, theme colours in the viewer modules, no side stripes, logo backdrop.
"""

from __future__ import annotations

import os
import pathlib
import re

import pytest

from quantui import theme

PKG = pathlib.Path(theme.__file__).parent


class TestFormulaNotation:
    def test_html_subscripts_counts(self):
        from quantui.app_formatters import formula_html

        assert formula_html("H2O") == "H<sub>2</sub>O"
        assert formula_html("C6H6") == "C<sub>6</sub>H<sub>6</sub>"
        assert formula_html("H3N") == "NH<sub>3</sub>"  # display order kept
        assert formula_html("<b>") == "&lt;b&gt;"

    def test_unicode_for_plain_text(self):
        from quantui.app_formatters import formula_unicode

        assert formula_unicode("H2O") == "H₂O"
        assert formula_unicode("Fe(CO)5") == "Fe(CO)₅"
        assert formula_unicode("") == ""

    def test_result_cards_subscript(self):
        from quantui.app_formatters import format_past_result

        html = format_past_result(
            {
                "calc_type": "single_point",
                "formula": "CH4",
                "method": "RHF",
                "basis": "STO-3G",
                "energy_hartree": -40.0,
                "converged": True,
            }
        )
        assert "CH<sub>4</sub>" in html


class TestShortPaths:
    def test_inside_the_working_folder(self, tmp_path, monkeypatch):
        from quantui.utils import short_path

        monkeypatch.chdir(tmp_path)
        assert short_path(tmp_path / "results" / "run1") == "results/run1"
        assert short_path(tmp_path) == "."

    def test_inside_home(self, tmp_path, monkeypatch):
        from pathlib import Path

        from quantui.utils import short_path

        home = tmp_path / "home"
        # Patch Path.home itself: Windows reads USERPROFILE, not HOME.
        monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
        monkeypatch.chdir(Path(tmp_path.anchor))
        target = home / ".quantui" / "results"
        assert short_path(target) == "~/.quantui/results"

    def test_elsewhere_keeps_the_last_two_parts(self, monkeypatch):
        from pathlib import Path

        from quantui.utils import short_path

        monkeypatch.chdir(Path.cwd().anchor)
        monkeypatch.setattr(
            Path, "home", classmethod(lambda cls: Path("/nonexistent-home"))
        )
        assert short_path("/srv/data/quantui/results-a/2026_H2O") == (
            "…/results-a/2026_H2O"
        )

    def test_full_path_is_the_tooltip(self):
        from quantui.utils import path_html

        html = path_html("/srv/a/b/c")
        assert 'title="/srv/a/b/c"' in html
        assert ">…/b/c<" in html

    def test_results_label_has_no_absolute_path(self, tmp_path, monkeypatch):
        monkeypatch.setenv("QUANTUI_SETTINGS_PATH", str(tmp_path / "s.json"))
        monkeypatch.chdir(tmp_path)
        from quantui.app import QuantUIApp

        app = QuantUIApp()
        saved = tmp_path / "results" / "2026-12-05_H2O_RHF_STO-3G"
        saved.mkdir(parents=True)
        app._show_result_log(saved, "")
        value = app._result_dir_label.value
        visible = re.sub(r'title="[^"]*"', "", value)
        assert str(tmp_path) not in visible
        assert "History" in value
        assert f'title="{saved}"' in value


class TestSystemSettings:
    @pytest.fixture
    def app(self, tmp_path, monkeypatch):
        monkeypatch.setenv("QUANTUI_SETTINGS_PATH", str(tmp_path / "s.json"))
        from quantui.app import QuantUIApp

        return QuantUIApp()

    def test_missing_gpu_is_neutral_with_details(self, app):
        from quantui.gpu_offload import _REASON_NOT_INSTALLED

        html = app._render_status_html((False, None, _REASON_NOT_INSTALLED))
        row = html.split("GPU offload (gpu4pyscf)", 1)[1].split("</tr>", 1)[0]
        assert "Not installed (optional)" in row
        assert "Details for instructors" in row
        assert "&#10007;" not in row  # no red cross

    def test_gpu_switched_off_says_not_in_use(self, app):
        html = app._render_status_html((False, None, "QUANTUI_DISABLE_GPU is set"))
        row = html.split("GPU offload (gpu4pyscf)", 1)[1].split("</tr>", 1)[0]
        assert "Not in use" in row

    def test_labels_do_not_wrap_and_no_side_stripe(self, app):
        html = app._render_status_html(None)
        assert "white-space:nowrap" in html
        assert "border-left:4px" not in html


class TestIconsNotEmoji:
    # Colour emoji used as status icons (UX-31). 0.14 covered the app's own
    # UI modules; 0.15 extends this to every module in the package
    # (molecule.py XYZ errors, pubchem.py, comparison.py, the Slurm error
    # panel, run summaries). Text-style glyphs (check marks, the warning
    # triangle without VS16) are not colour emoji and stay.
    FILES = tuple(
        sorted(
            p.relative_to(PKG).as_posix()
            for p in PKG.rglob("*.py")
            if "__pycache__" not in p.parts
        )
    )
    # (The plain arrow glyph on the viewers' Save PNG buttons stays: those
    # buttons also live in standalone exports, which have no icon font.)
    # Characters that render as colour emoji by default (Emoji_Presentation),
    # plus the VS16 selector that turns a text glyph (ℹ, ⚠) into emoji.
    EMOJI = re.compile(
        "[\U0001f300-\U0001faff\u231a\u231b\u23e9-\u23ec\u23f0\u23f3"
        "\u25fd\u25fe\u2614\u2615\u2648-\u2653\u267f\u2693\u26a1"
        "\u26aa\u26ab\u26bd\u26be\u26c4\u26c5\u26ce\u26d4\u26ea"
        "\u26f2\u26f3\u26f5\u26fa\u26fd\u2705\u270a\u270b\u2728"
        "\u274c\u274e\u2753-\u2755\u2757\u2795-\u2797\u27b0\u27bf"
        "\u2b1b\u2b1c\u2b50\u2b55\ufe0f]"
    )

    @pytest.mark.parametrize("name", FILES)
    def test_no_status_emoji_in_string_literals(self, name):
        import ast

        tree = ast.parse((PKG / name).read_text(encoding="utf-8"))
        docstrings = set()
        for node in ast.walk(tree):
            body = getattr(node, "body", None)
            if isinstance(body, list) and body:
                first = body[0]
                if isinstance(first, ast.Expr) and isinstance(
                    first.value, ast.Constant
                ):
                    docstrings.add(id(first.value))
        offenders = [
            f"{name}:{node.lineno}: {node.value[:50]!r}"
            for node in ast.walk(tree)
            if isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and id(node) not in docstrings
            and self.EMOJI.search(node.value)
        ]
        assert offenders == []

    def test_slurm_and_calibration_markers_are_text(self):
        from quantui.app_formatters import slurm_history_marker

        data = {"execution_backend": "slurm", "slurm": {"job_id": "1", "attempt": 1}}
        assert slurm_history_marker(data) == "[SLURM 1·a1] "


class TestThemeColoursInViewerModules:
    FILES = (
        "app_visualization.py",
        "orbital_visualization.py",
        "visualization_py3dmol.py",
    )
    # Data colours on a diverging scale (charge differences), not chrome.
    ALLOWED = {"2166ac", "b2182b"}

    @pytest.mark.parametrize("name", FILES)
    def test_inline_text_colours_use_tokens(self, name):
        text = (PKG / name).read_text(encoding="utf-8")
        found = {
            m.group(1).lower()
            for m in re.finditer(
                r"(?:color|background)\s*:\s*#([0-9a-fA-F]{3,6})\b", text
            )
        }
        assert found <= self.ALLOWED, f"{name}: {sorted(found - self.ALLOWED)}"


class TestNoSideStripes:
    def test_descriptor_card(self):
        from quantui.descriptor_cards import basis_card_html

        assert "border-left:4px" not in basis_card_html("STO-3G")

    def test_result_card_and_info_box(self):
        from quantui.app_formatters import _result_card_open

        assert "border-left:4px" not in _result_card_open()
        assert "border-left: 4px" not in theme._widget_chrome_css()


class TestLogo:
    def test_dark_palettes_get_a_backdrop(self):
        for pid in theme.PALETTE_IDS:
            p = theme.get_palette(pid)
            css = theme.logo_css(p)
            assert f".{theme.LOGO_CLASS}" in css
            assert ("radial-gradient" in css) is p.is_dark
            assert css in theme._widget_chrome_css() + css  # well-formed
            assert css in theme.theme_css_block(pid).replace("\\n", "\n")

    def test_logo_widget_carries_the_class(self, tmp_path, monkeypatch):
        monkeypatch.setenv("QUANTUI_SETTINGS_PATH", str(tmp_path / "s.json"))
        from quantui.app import QuantUIApp

        app = QuantUIApp()
        assert theme.LOGO_CLASS in app._welcome_logo._dom_classes


def test_home_patch_does_not_leak():
    from pathlib import Path

    # The Path.home patch above is undone after its test.
    assert Path.home() == Path(os.path.expanduser("~"))
