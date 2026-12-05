"""Structure overlay: Kabsch superposition and RMSD report."""

from __future__ import annotations

import json

import numpy as np
import pytest

from quantui.structure_overlay import (
    check_same_atoms,
    overlay_structures,
    overlay_summary_rows,
    saved_structure,
)

ETHANOL_ATOMS = ["C", "C", "O", "H", "H", "H", "H", "H", "H"]
ETHANOL = np.array(
    [
        [-0.748, -0.015, 0.024],
        [0.558, 0.420, -0.596],
        [0.716, 1.789, -0.258],
        [-1.586, 0.552, -0.394],
        [-0.948, -1.088, -0.065],
        [-0.684, 0.247, 1.083],
        [0.571, 0.307, -1.683],
        [1.394, -0.154, -0.193],
        [1.585, 2.054, -0.598],
    ]
)


def _rot(axis, angle):
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k


def test_rigid_motion_gives_zero_rmsd():
    moved = ETHANOL @ _rot([1, 2, 3], 0.7).T + [3.0, -1.0, 2.0]
    ov = overlay_structures(ETHANOL_ATOMS, ETHANOL, ETHANOL_ATOMS, moved)
    assert ov.rmsd_all_ang < 1e-9
    assert ov.rmsd_heavy_ang < 1e-9
    assert ov.max_displacement_ang < 1e-9
    assert np.allclose(ov.coords_b_aligned, ETHANOL, atol=1e-9)
    assert (
        "Verdict",
        "Same structure (all-atom RMSD below 0.01 Å)",
    ) in overlay_summary_rows(ov)


def test_one_displaced_hydrogen():
    b = ETHANOL.copy()
    b[8] += [0.0, 0.0, 0.5]  # move the hydroxyl H
    b = b @ _rot([0, 0, 1], 1.1).T
    ov = overlay_structures(ETHANOL_ATOMS, ETHANOL, ETHANOL_ATOMS, b)
    assert ov.max_displacement_index == 8
    assert ov.max_displacement_atom == "H9"
    # Heavy atoms untouched: their own fit is exact.
    assert ov.rmsd_heavy_ang < 1e-9
    assert 0.0 < ov.rmsd_all_ang < 0.5
    # RMSD consistent with the per-atom displacements.
    assert ov.rmsd_all_ang == pytest.approx(
        float(np.sqrt(np.mean(ov.displacements_ang**2)))
    )


def test_mirror_image_is_not_superimposed():
    mirror = ETHANOL * [1, 1, -1]
    ov = overlay_structures(ETHANOL_ATOMS, ETHANOL, ETHANOL_ATOMS, mirror)
    assert ov.rmsd_all_ang > 0.1  # proper rotations only


def test_heavy_rmsd_absent_for_single_heavy_atom():
    atoms = ["O", "H", "H"]
    a = [[0, 0, 0.117], [0, 0.757, -0.469], [0, -0.757, -0.469]]
    b = [[0, 0, 0.117], [0, 0.80, -0.47], [0, -0.80, -0.47]]
    ov = overlay_structures(atoms, a, atoms, b)
    assert ov.rmsd_heavy_ang is None
    assert "fewer than two" in dict(overlay_summary_rows(ov))["Heavy-atom RMSD"]


@pytest.mark.parametrize(
    "atoms_b, message",
    [
        (["O", "H"], "different numbers of atoms"),
        (["O", "H", "F"], "contain different atoms"),
        (["H", "O", "H"], "different order"),
    ],
)
def test_different_atom_lists_are_refused(atoms_b, message):
    with pytest.raises(ValueError, match=message):
        check_same_atoms(["O", "H", "H"], atoms_b)


def test_saved_structure_prefers_final_trajectory_frame(tmp_path):
    from quantui.molecule import Molecule
    from quantui.results_storage import save_trajectory

    start = Molecule(["H", "H"], [[0, 0, 0], [0, 0, 0.9]])
    final = Molecule(["H", "H"], [[0, 0, 0], [0, 0, 0.74]])
    save_trajectory(tmp_path, [start, final], [-1.0, -1.1])
    data = {
        "calc_type": "geometry_opt",
        "geometry": {"atoms": ["H", "H"], "coordinates": [[0, 0, 0], [0, 0, 0.9]]},
    }
    atoms, xyz = saved_structure(tmp_path, data)
    assert atoms == ["H", "H"] and xyz[1][2] == pytest.approx(0.74)
    # Other calc types use the geometry block; frequency falls back to spectra.
    data["calc_type"] = "single_point"
    assert saved_structure(tmp_path, data)[1][1][2] == pytest.approx(0.9)
    freq = {"spectra": {"molecule": {"atoms": ["H"], "coords": [[0, 0, 0]]}}}
    assert saved_structure(None, freq) == (["H"], [[0.0, 0.0, 0.0]])
    assert saved_structure(None, {}) is None
    json.dumps(data)  # untouched, still plain data


def test_overlay_view_builds_two_models():
    pytest.importorskip("py3Dmol")
    from quantui.structure_overlay import overlay_view_html

    b = ETHANOL.copy()
    b[8] += 0.3
    ov = overlay_structures(ETHANOL_ATOMS, ETHANOL, ETHANOL_ATOMS, b)
    html = overlay_view_html(ov, second_color="#f59e0b")
    assert html.count("addModel") == 2
    assert "opacity" in html and "H9" in html
    assert "cdn.jsdelivr" not in html
