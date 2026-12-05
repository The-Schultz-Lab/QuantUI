"""Instructor course preset (quantui/course_preset.py; M-UXREV UXR.7).

Full lists by default; environment, preset file or the settings file's
``course`` section trim the Method / Basis Set dropdowns; unknown names are
ignored with a warning and never leave a dropdown empty.
"""

from __future__ import annotations

import json
import logging

import pytest

from quantui import config
from quantui.course_preset import (
    ENV_BASIS_SETS,
    ENV_METHODS,
    ENV_PRESET_FILE,
    CoursePreset,
    limit,
    load_course_preset,
    note_html,
)


@pytest.fixture
def no_settings(tmp_path, monkeypatch):
    path = tmp_path / "settings.json"
    monkeypatch.setenv("QUANTUI_SETTINGS_PATH", str(path))
    for var in (ENV_METHODS, ENV_BASIS_SETS, ENV_PRESET_FILE):
        monkeypatch.delenv(var, raising=False)
    return path


class TestLoad:
    def test_default_is_no_limit(self, no_settings):
        preset = load_course_preset(environ={})
        assert preset == CoursePreset()
        assert not preset.active

    def test_environment_lists(self, no_settings):
        preset = load_course_preset(
            environ={ENV_METHODS: "b3lyp, RHF", ENV_BASIS_SETS: "sto-3g,6-31g*"}
        )
        # QuantUI's spelling and order, not the order typed.
        assert preset.methods == ("RHF", "B3LYP")
        assert preset.basis_sets == ("STO-3G", "6-31G*")
        assert preset.active
        assert preset.source == "environment"

    def test_unknown_names_are_ignored_with_a_warning(self, no_settings, caplog):
        with caplog.at_level(logging.WARNING, logger="quantui.course_preset"):
            preset = load_course_preset(environ={ENV_METHODS: "RHF, NotAMethod"})
        assert preset.methods == ("RHF",)
        assert "NotAMethod" in caplog.text

    def test_nothing_valid_means_full_list(self, no_settings, caplog):
        with caplog.at_level(logging.WARNING, logger="quantui.course_preset"):
            preset = load_course_preset(environ={ENV_METHODS: "nope, never"})
        assert preset.methods == ()
        assert "no valid methods" in caplog.text

    def test_preset_file(self, no_settings, tmp_path):
        f = tmp_path / "course.json"
        f.write_text(
            json.dumps(
                {"name": "CHEM 2100", "methods": ["RHF"], "basis_sets": ["STO-3G"]}
            )
        )
        preset = load_course_preset(environ={ENV_PRESET_FILE: str(f)})
        assert preset.name == "CHEM 2100"
        assert preset.methods == ("RHF",)
        assert preset.basis_sets == ("STO-3G",)
        assert preset.source.startswith("file")

    def test_unreadable_preset_file_is_ignored(self, no_settings, tmp_path, caplog):
        f = tmp_path / "broken.json"
        f.write_text("{not json")
        with caplog.at_level(logging.WARNING, logger="quantui.course_preset"):
            preset = load_course_preset(environ={ENV_PRESET_FILE: str(f)})
        assert not preset.active
        assert "could not be read" in caplog.text
        assert not load_course_preset(
            environ={ENV_PRESET_FILE: str(tmp_path / "missing.json")}
        ).active

    def test_wrong_types_are_ignored(self, no_settings, tmp_path, caplog):
        f = tmp_path / "course.json"
        f.write_text(json.dumps({"methods": [1, 2], "basis_sets": "STO-3G"}))
        with caplog.at_level(logging.WARNING, logger="quantui.course_preset"):
            preset = load_course_preset(environ={ENV_PRESET_FILE: str(f)})
        assert preset.methods == ()
        # A plain string is accepted as a comma list.
        assert preset.basis_sets == ("STO-3G",)
        assert "must be a list" in caplog.text

    def test_settings_file_course_section(self, no_settings):
        no_settings.write_text(
            json.dumps(
                {
                    "_schema_version": 1,
                    "course": {"methods": ["UHF", "RHF"], "basis_sets": []},
                }
            )
        )
        preset = load_course_preset(environ={})
        assert preset.methods == ("RHF", "UHF")
        assert preset.basis_sets == ()
        assert preset.source == "settings"

    def test_environment_wins_per_list(self, no_settings, tmp_path):
        no_settings.write_text(
            json.dumps(
                {
                    "_schema_version": 1,
                    "course": {"methods": ["UHF"], "basis_sets": ["3-21G"]},
                }
            )
        )
        preset = load_course_preset(environ={ENV_METHODS: "B3LYP"})
        assert preset.methods == ("B3LYP",)
        assert preset.basis_sets == ("3-21G",)  # from the settings file

    def test_settings_save_keeps_the_course_section(self, no_settings):
        from quantui.user_settings import UserSettings

        no_settings.write_text(
            json.dumps({"_schema_version": 1, "course": {"methods": ["RHF"]}})
        )
        s = UserSettings.load()
        s.ui.menu_bar = False
        s.save()
        assert load_course_preset(environ={}).methods == ("RHF",)


class TestLimit:
    def test_no_limit(self):
        assert limit(["A", "B"], ()) == ["A", "B"]

    def test_keeps_order_of_options(self):
        assert limit(["A", "B", "C"], ("C", "A")) == ["A", "C"]

    def test_never_empty(self, caplog):
        with caplog.at_level(logging.WARNING, logger="quantui.course_preset"):
            assert limit(["A", "B"], ("Z",)) == ["A", "B"]
        assert "allows none" in caplog.text


class TestNote:
    def test_empty_without_preset(self):
        assert note_html(CoursePreset()) == ""

    def test_names_course_and_lists(self):
        html = note_html(CoursePreset(name="CHEM <2100>", methods=("RHF",)))
        assert "CHEM &lt;2100&gt;" in html
        assert "methods" in html and "basis sets" not in html


class TestApp:
    def _app(self, monkeypatch, tmp_path, **env):
        monkeypatch.setenv("QUANTUI_SETTINGS_PATH", str(tmp_path / "s.json"))
        for var in (ENV_METHODS, ENV_BASIS_SETS, ENV_PRESET_FILE):
            monkeypatch.delenv(var, raising=False)
        for k, v in env.items():
            monkeypatch.setenv(k, v)
        from quantui.app import QuantUIApp

        return QuantUIApp()

    def test_full_lists_by_default(self, monkeypatch, tmp_path):
        app = self._app(monkeypatch, tmp_path)
        assert len(app.method_dd.options) > 2
        assert "STO-3G" in app.basis_dd.options and "cc-pVDZ" in app.basis_dd.options
        assert app._course_note.value == ""

    def test_preset_trims_the_dropdowns(self, monkeypatch, tmp_path):
        app = self._app(
            monkeypatch,
            tmp_path,
            QUANTUI_COURSE_METHODS="B3LYP,RHF",
            QUANTUI_COURSE_BASIS_SETS="STO-3G,6-31G*",
        )
        assert tuple(app.method_dd.options) == ("RHF", "B3LYP")
        assert tuple(app.basis_dd.options) == ("STO-3G", "6-31G*")
        assert app.method_dd.value in app.method_dd.options
        assert app.basis_dd.value in app.basis_dd.options
        assert "Course preset" in app._course_note.value
        assert app._course_note in app.calc_setup_panel.children

    def test_default_method_outside_the_preset(self, monkeypatch, tmp_path):
        if config.DEFAULT_METHOD == "B3LYP":
            pytest.skip("the default is already in this preset")
        app = self._app(monkeypatch, tmp_path, QUANTUI_COURSE_METHODS="B3LYP")
        assert app.method_dd.value == "B3LYP"

    def test_open_shell_does_not_pick_a_hidden_uhf(self, monkeypatch, tmp_path):
        from quantui.molecule import Molecule

        app = self._app(monkeypatch, tmp_path, QUANTUI_COURSE_METHODS="RHF,B3LYP")
        app.method_dd.value = "RHF"
        radical = Molecule(
            ["O", "H"], [[0.0, 0.0, 0.0], [0.0, 0.0, 0.97]], multiplicity=2
        )
        app._set_molecule(radical)  # would switch to UHF without a preset
        assert app.method_dd.value == "RHF"

    def test_open_shell_still_switches_without_a_preset(self, monkeypatch, tmp_path):
        from quantui.molecule import Molecule

        app = self._app(monkeypatch, tmp_path)
        app.method_dd.value = "RHF"
        radical = Molecule(
            ["O", "H"], [[0.0, 0.0, 0.0], [0.0, 0.0, 0.97]], multiplicity=2
        )
        app._set_molecule(radical)
        assert app.method_dd.value == "UHF"
