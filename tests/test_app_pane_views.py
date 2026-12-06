"""One viewer: Analysis panels drive the workspace pane (app_pane_views),
plus the rest of M-UXREV UXR.4 — no Results-tab duplicate, the pane's empty
state, Lighting in the pane toolbar, the setup-dialog heading row, the
narrow layout and small-molecule zoom (UI/UX review 2026-12-05, UX-7…14).

Widget-level checks; the browser side (viewer re-creation after a move,
sizes) needs a Voilà look.
"""

from __future__ import annotations

import json

import pytest

from quantui.app_pane_views import (
    ISOSURFACE,
    PANE_VIEWS,
    claim,
    holder,
)
from quantui.molecule import Molecule

WATER = [[0.0, 0.0, 0.117], [0.0, 0.757, -0.469], [0.0, -0.757, -0.469]]


def _water() -> Molecule:
    return Molecule(["O", "H", "H"], WATER)


def _make_app(tmp_path, monkeypatch, *, workspace: bool = True):
    path = tmp_path / "settings.json"
    path.write_text(
        json.dumps({"_schema_version": 1, "ui": {"workspace_layout": workspace}})
    )
    monkeypatch.setenv("QUANTUI_SETTINGS_PATH", str(path))
    from quantui.app import QuantUIApp

    return QuantUIApp()


@pytest.fixture
def app(tmp_path, monkeypatch):
    return _make_app(tmp_path, monkeypatch)


@pytest.fixture
def app_off(tmp_path, monkeypatch):
    return _make_app(tmp_path, monkeypatch, workspace=False)


def _walk(w):
    yield w
    for c in getattr(w, "children", ()):
        yield from _walk(c)


def _in(root, widget) -> bool:
    return any(w is widget for w in _walk(root))


def _viewer(app, name):
    return getattr(app, PANE_VIEWS[name][0])


def _acc(app, name):
    return app._ana_accordions[app._ana_panel_names.index(name)]


def _available(app, name):
    app._activate_ana_panel(name, auto_select=False)


def _prepare(app, name):
    """The Trajectory panel draws its viewer (or its note) per result."""
    if name == "Trajectory":
        from types import SimpleNamespace

        frames = [
            Molecule(["H", "H"], [[0.0, 0.0, 0.0], [0.0, 0.0, z]]) for z in (0.70, 0.74)
        ]
        app._show_opt_trajectory(
            SimpleNamespace(
                trajectory=frames, energies_hartree=[-1.0, -1.1], formula="H2"
            )
        )


# ---------------------------------------------------------------------------
# Panel viewers live in the pane, not in their panels
# ---------------------------------------------------------------------------


class TestPlacement:
    @pytest.mark.parametrize("name", list(PANE_VIEWS))
    def test_panel_viewer_is_not_in_its_panel(self, app, name):
        _prepare(app, name)
        acc = _acc(app, name)
        assert not _in(acc, _viewer(app, name))
        # DEC-009: the panel stays; a note takes the viewer's place.
        assert _in(acc, app._pv_notes[name][0])
        assert acc in app.analysis_tab_panel.children

    @pytest.mark.parametrize("name", list(PANE_VIEWS))
    def test_fallback_keeps_each_panel_viewer(self, app_off, name):
        _prepare(app_off, name)
        acc = _acc(app_off, name)
        assert _in(acc, _viewer(app_off, name))
        assert not _in(acc, app_off._pv_notes[name][0])

    def test_turning_the_workspace_off_puts_viewers_back(self, app):
        _prepare(app, "Trajectory")
        _available(app, "Vibrational")
        assert claim(app, "Vibrational")
        app.workspace_layout_cb.value = False
        assert holder(app) == ""
        for name in PANE_VIEWS:
            assert _in(_acc(app, name), _viewer(app, name))
        app.workspace_layout_cb.value = True
        for name in PANE_VIEWS:
            assert not _in(_acc(app, name), _viewer(app, name))


class TestClaim:
    def test_needs_data(self, app):
        assert claim(app, "Vibrational") is False
        assert holder(app) == ""

    def test_claim_and_back(self, app):
        _available(app, "Vibrational")
        assert claim(app, "Vibrational") is True
        assert app._ws_body.children[0] is app.vib_output
        assert app._ana_viewer_row not in app._ws_body.children
        assert app._pv_banner.layout.display == ""
        assert "Vibrational" in app._pv_banner_text.value
        assert "Shown in the viewer pane" in app._pv_notes["Vibrational"][1].value
        app._pv_back_btn.click()
        assert holder(app) == ""
        assert app._ws_body.children[0] is app._ana_viewer_row
        assert app._pv_banner.layout.display == "none"
        # Still out of the panel: one viewer.
        assert not _in(_acc(app, "Vibrational"), app.vib_output)

    def test_one_holder_at_a_time(self, app):
        _available(app, "Vibrational")
        _available(app, "Populations")
        claim(app, "Vibrational")
        claim(app, "Populations")
        assert holder(app) == "Populations"
        assert app._ws_body.children[0] is app._mulliken_mol_output
        assert not _in(app._ws_pane, app.vib_output)
        assert not _in(_acc(app, "Vibrational"), app.vib_output)

    def test_opening_the_panel_claims_closing_releases(self, app):
        _available(app, "Populations")
        acc = _acc(app, "Populations")
        acc.selected_index = 0
        assert holder(app) == "Populations"
        acc.selected_index = None
        assert holder(app) == ""

    def test_note_button_claims(self, app):
        _available(app, "Populations")
        app._pv_notes["Populations"][2].click()
        assert holder(app) == "Populations"

    def test_results_menu_jump_claims(self, app):
        from quantui.app_menubar import jump_to_panel

        _available(app, "Vibrational")
        jump_to_panel(app, "Vibrational")
        assert holder(app) == "Vibrational"

    def test_choosing_a_mode_claims(self, app):
        _available(app, "Vibrational")
        app.vib_mode_dd.options = [("Mode 7: 1650 cm⁻¹", 7), ("Mode 8", 8)]
        app.vib_mode_dd.value = 8
        assert holder(app) == "Vibrational"
        assert "Mode 8" in app._pv_banner_text.value

    def test_new_result_gives_the_pane_back(self, app):
        _available(app, "Vibrational")
        claim(app, "Vibrational")
        app._show_result_3d(_water(), extra_output=app._analysis_mol_output)
        assert holder(app) == ""
        assert app._ws_body.children[0] is app._ana_viewer_row

    def test_applying_a_context_does_not_claim(self, app):
        from quantui.app import _AnalysisContext

        _available(app, "Populations")
        claim(app, "Populations")
        ctx = _AnalysisContext(
            calc_type="nmr", formula="H2O", method="RHF", basis="STO-3G"
        )
        app._apply_analysis_context(ctx)
        assert holder(app) == ""
        assert app._pv_suppress is False

    def test_suppressed_while_a_context_is_applied(self, app):
        _available(app, "Populations")
        app._pv_suppress = True
        _acc(app, "Populations").selected_index = 0
        assert holder(app) == ""

    def test_pick_mode_takes_the_structure_back(self, app):
        app._set_molecule(_water())
        _available(app, "Vibrational")
        claim(app, "Vibrational")
        app.root_tab.selected_index = app._tab_index("calculate")
        app.calc_type_dd.value = "PES Scan"
        assert holder(app) == ""
        assert app._ws_body.children[0] is app._ana_viewer_row
        # ...and while picking, panels cannot take it.
        assert claim(app, "Vibrational") is False

    def test_no_claims_without_the_workspace(self, app_off):
        _available(app_off, "Vibrational")
        assert claim(app_off, "Vibrational") is False


class TestIsosurface:
    def test_opening_without_a_surface_keeps_the_structure(self, app):
        _available(app, ISOSURFACE)
        _acc(app, ISOSURFACE).selected_index = 0
        assert holder(app) == ""
        # "Show in viewer" only once there is something to show.
        assert app._pv_notes[ISOSURFACE][2].layout.display == "none"

    def test_generate_claims(self, app):
        from quantui.app_pane_views import claim_for_surface

        _available(app, ISOSURFACE)
        claim_for_surface(app, "HOMO")
        assert holder(app) == ISOSURFACE
        assert app._ws_body.children[0] is app._orb_iso_output
        assert "Surface: HOMO" in app._pv_banner_text.value

    def test_side_by_side_keeps_the_surface_in_the_panel(self, app):
        from quantui.app_pane_views import claim_for_surface

        _available(app, ISOSURFACE)
        claim_for_surface(app)
        app._iso_side_cb.value = True
        assert holder(app) == ""
        assert _in(_acc(app, ISOSURFACE), app._orb_iso_output)
        assert claim(app, ISOSURFACE) is False
        # The checkbox sits with the surface controls.
        assert app._iso_side_cb in app._orb_iso_controls.children
        app._iso_side_cb.value = False
        assert not _in(_acc(app, ISOSURFACE), app._orb_iso_output)


# ---------------------------------------------------------------------------
# No Results-tab duplicate (UX-7)
# ---------------------------------------------------------------------------


class TestResultsViewer:
    def _column(self, app):
        from quantui.app_workspace import _results_viewer_column

        return _results_viewer_column(app)

    def test_hidden_with_the_workspace(self, app):
        assert self._column(app).layout.display == "none"
        app._show_result_3d(_water(), extra_output=app._analysis_mol_output)
        assert app.result_viz_output.outputs == ()
        assert len(app._analysis_mol_output.outputs) == 1

    def test_fallback_keeps_it(self, app_off):
        assert self._column(app_off).layout.display == ""
        app_off._show_result_3d(_water(), extra_output=app_off._analysis_mol_output)
        assert len(app_off.result_viz_output.outputs) == 1

    def test_turning_the_workspace_off_redraws_the_shown_result(self, app):
        app._show_result_3d(_water(), extra_output=app._analysis_mol_output)
        app.workspace_layout_cb.value = False
        assert self._column(app).layout.display == ""
        assert len(app.result_viz_output.outputs) == 1
        app.workspace_layout_cb.value = True
        assert app.result_viz_output.outputs == ()


# ---------------------------------------------------------------------------
# Pane empty state (UX-10), Lighting (UX-11)
# ---------------------------------------------------------------------------


class TestEmptyState:
    def test_no_dead_controls_before_a_molecule(self, app):
        assert app._ws_empty.layout.display == ""
        assert app._ws_toolbar.layout.display == "none"
        assert app._measure_panel.layout.display == "none"
        assert app._ws_atom_box.layout.display == "none"
        assert app._ws_caption.layout.display == "none"
        assert app._ws_empty_load_btn.description.startswith("Load molecule")

    def test_controls_appear_with_a_molecule(self, app):
        app._set_molecule(_water())
        assert app._ws_empty.layout.display == "none"
        assert app._ws_toolbar.layout.display == ""
        assert app._measure_panel.layout.display == ""
        assert app._ws_atom_box.layout.display == ""
        assert app._ws_caption.layout.display == ""
        # The viewer output itself is never hidden (3D needs a sized box).
        assert app._analysis_mol_output.layout.display in (None, "")

    def test_load_button_opens_the_molecule_input(self, app):
        app.root_tab.selected_index = app._tab_index("history")
        app._ws_empty_load_btn.click()
        assert app.root_tab.selected_index == app._tab_index("calculate")

    def test_no_empty_state_in_the_single_column(self, app_off):
        assert app_off._ws_empty.layout.display == "none"


class TestLighting:
    def test_lighting_sits_in_the_pane_toolbar(self, app, app_off):
        if app.viz_lighting_dd.layout.visibility == "hidden":
            pytest.skip("PlotlyMol not installed: Lighting does not apply")
        assert app.viz_lighting_dd in app._ws_toolbar.children
        assert app.viz_lighting_dd not in app.viz_controls_box.children
        assert app_off.viz_lighting_dd in app_off.viz_controls_box.children
        assert app_off.viz_lighting_dd not in app_off._ws_toolbar.children


# ---------------------------------------------------------------------------
# Setup dialog (UX-12, UX-13)
# ---------------------------------------------------------------------------


class TestSetupDialogHeading:
    def test_button_sits_in_the_heading_row(self, app):
        row = app._sd_open_row
        assert row in app.calc_setup_panel.children
        assert app._sd_open_btn in row.children
        assert "Calculation Setup" in row.children[0].value
        assert "-" not in str(row.layout.margin or "")

    def test_heading_hidden_inside_the_dialog(self, app):
        from quantui.app_setup_dialog import close_setup_dialog, open_setup_dialog

        open_setup_dialog(app)
        assert app._sd_open_row.layout.display == "none"
        close_setup_dialog(app)
        assert app._sd_open_row.layout.display == ""

    def test_footer_note_is_short(self, app):
        assert "Changes apply to the Calculate tab" in app._sd_hint.value
        assert "nothing is lost" not in app._sd_hint.value


# ---------------------------------------------------------------------------
# Narrow layout (UX-9), keyboard order (UX-26)
# ---------------------------------------------------------------------------


def test_narrow_layout_keeps_the_tabs_near_the_top():
    from quantui.app_workspace import BODY_CLASS, WORKSPACE_CSS

    narrow = WORKSPACE_CSS.split("@media (max-width:", 1)[1]
    narrow = narrow.split("\n}\n", 1)[0]
    body_rule = narrow.split(f".{BODY_CLASS} {{", 1)[1].split("}", 1)[0]
    assert "max-height:" in body_rule and "overflow-y: auto" in body_rule
    assert "overflow-x: auto" in narrow  # tab bar scrolls, labels not clipped
    assert "min-width: max-content" in narrow


def test_pane_is_drawn_first_but_comes_after_the_tabs():
    from quantui.app_workspace import PANE_CLASS, WORKSPACE_CSS

    rule = WORKSPACE_CSS.split(f".{PANE_CLASS} {{", 1)[1].split("}", 1)[0]
    assert "order: -1" in rule


# ---------------------------------------------------------------------------
# Small-molecule zoom (UX-14)
# ---------------------------------------------------------------------------


class TestFitZoom:
    def test_small_molecule_is_zoomed_in(self):
        from quantui.viz_assets import fit_zoom_factor

        f = fit_zoom_factor(WATER)
        assert 1.5 < f <= 3.0

    def test_large_molecule_is_left_alone(self):
        from quantui.viz_assets import fit_zoom_factor

        coords = [[x, 0.0, 0.0] for x in range(0, 12)]
        assert fit_zoom_factor(coords) == 1.0

    def test_degenerate_input(self):
        from quantui.viz_assets import fit_zoom_factor, fit_zoom_js

        assert fit_zoom_factor([]) == 1.0
        assert fit_zoom_factor("nonsense") == 1.0
        assert fit_zoom_js("v", [[0, 0, 0], [0, 0, 20]]) == ""
        assert fit_zoom_js("v", WATER).startswith("v.zoom(")

    def test_single_atom_is_capped(self):
        from quantui.viz_assets import fit_zoom_factor

        assert fit_zoom_factor([[0.0, 0.0, 0.0]]) == 3.0

    def test_molecule_viewer_zooms_water(self):
        pytest.importorskip("py3Dmol")
        from quantui.visualization_py3dmol import render_molecule_html

        html = render_molecule_html(_water(), width=440)
        assert ".zoom(" in html
