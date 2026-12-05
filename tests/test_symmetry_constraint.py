"""Keep symmetry: symmetrization, the ASE constraint, and the optimizer option."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("pyscf")

from quantui.symmetry import detect_point_group  # noqa: E402
from quantui.symmetry_constraint import (  # noqa: E402
    SymmetryConstraint,
    symmetrize_structure,
    symmetry_info,
)

NH3 = np.array(
    [
        [0.0, 0.0, 0.1162],
        [0.0, 0.9377, -0.2712],
        [0.8121, -0.4689, -0.2712],
        [-0.8121, -0.4689, -0.2712],
    ]
)
CH4 = np.array(
    [
        [0.0, 0.0, 0.0],
        [0.6291, 0.6291, 0.6291],
        [-0.6291, -0.6291, 0.6291],
        [-0.6291, 0.6291, -0.6291],
        [0.6291, -0.6291, -0.6291],
    ]
)
_ANG = np.radians(np.arange(6) * 60.0)
C6H6 = np.vstack(
    [
        np.c_[1.39 * np.cos(_ANG), 1.39 * np.sin(_ANG), 0 * _ANG],
        np.c_[2.47 * np.cos(_ANG), 2.47 * np.sin(_ANG), 0 * _ANG],
    ]
)
CASES = [
    ("C3v", ["N", "H", "H", "H"], NH3),
    ("Td", ["C", "H", "H", "H", "H"], CH4),
    (
        "Dooh",
        ["C", "O", "O"],
        np.array([[0, 0, 0], [0, 0, 1.16], [0, 0, -1.16]], float),
    ),
    (
        "Coov",
        ["C", "H", "N"],
        np.array([[0, 0, 0], [0, 0, 1.07], [0, 0, -1.15]], float),
    ),
    (
        "C2v",
        ["O", "H", "H"],
        np.array([[0, 0, 0.1173], [0, 0.7572, -0.4692], [0, -0.7572, -0.4692]]),
    ),
    ("D6h", ["C"] * 6 + ["H"] * 6, C6H6),
]


def _distort(x, seed, scale=0.001):
    rng = np.random.default_rng(seed)
    rot = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    if np.linalg.det(rot) < 0:
        rot[:, 0] *= -1
    return x @ rot.T + rng.normal(scale=scale, size=x.shape) + [0.4, -0.3, 0.2]


def _is_symmetric_field(ops, v, atol=1e-10):
    """R_g v_i = v_{π_g(i)} for every operation (an invariant vector field)."""
    for rot, perm in zip(ops.rotations, ops.permutations):
        if not np.allclose(v @ rot.T, v[perm], atol=atol):
            return False
    if ops.linear_axis is not None:
        z = ops.linear_axis
        if not np.allclose(v - np.outer(v @ z, z), 0.0, atol=atol):
            return False
    return True


@pytest.mark.parametrize("group, atoms, x", CASES, ids=[c[0] for c in CASES])
def test_symmetrize_recovers_group_exactly(group, atoms, x):
    # Benzene: PySCF detection itself drops to C2h above ~0.0005 Å noise.
    xd = _distort(x, 1, scale=0.0002 if group == "D6h" else 0.001)
    out = symmetrize_structure(atoms, xd)
    assert out.group == group and out.ops is not None
    assert out.ops.max_violation(out.coords) < 1e-10
    assert 0.0 < out.max_shift_ang < 0.01
    assert (
        out.ops.order
        == {"C3v": 6, "Td": 24, "Dooh": 2, "Coov": 1, "C2v": 4, "D6h": 24}[group]
    )
    # Exact symmetry: detected even at a 1e-4 Å tolerance.
    assert detect_point_group(atoms, out.coords.tolist(), 1e-4).group == group
    # A projection: applying it twice changes nothing.
    assert np.allclose(out.ops.symmetrize_positions(out.coords), out.coords, atol=1e-12)


@pytest.mark.parametrize("group, atoms, x", CASES, ids=[c[0] for c in CASES])
def test_forces_are_symmetrized(group, atoms, x):
    out = symmetrize_structure(
        atoms, _distort(x, 2, scale=0.0002 if group == "D6h" else 0.001)
    )
    f = np.random.default_rng(3).normal(size=x.shape)
    fs = out.ops.symmetrize_vectors(f)
    assert _is_symmetric_field(out.ops, fs)
    assert np.allclose(out.ops.symmetrize_vectors(fs), fs, atol=1e-12)
    # An already symmetric field is left alone (true forces at a symmetric
    # geometry are not changed by the constraint).
    assert np.allclose(out.ops.symmetrize_vectors(fs), fs)
    # The projection is orthogonal: it never increases the norm.
    assert np.linalg.norm(fs) <= np.linalg.norm(f) + 1e-12


def test_ase_constraint_adjusts_in_place():
    from ase import Atoms

    out = symmetrize_structure(["N", "H", "H", "H"], _distort(NH3, 4))
    atoms = Atoms("NH3", positions=out.coords)
    con = SymmetryConstraint(out.ops)
    atoms.set_constraint(con)
    # A non-symmetric step is projected back onto the C3v configurations.
    new = atoms.positions + np.random.default_rng(5).normal(scale=0.05, size=(4, 3))
    atoms.set_positions(new)
    assert out.ops.max_violation(atoms.positions) < 1e-10
    f = np.random.default_rng(6).normal(size=(4, 3))
    con.adjust_forces(atoms, f)
    assert _is_symmetric_field(out.ops, f)
    assert con.get_removed_dof(atoms) == 0
    assert "C3v" in repr(con.copy())


def test_c1_has_nothing_to_keep():
    x = np.array([[0, 0, 0], [1.1, 0, 0], [0.2, 1.3, 0.1], [-0.4, 0.3, 1.2]])
    out = symmetrize_structure(["C", "H", "F", "Cl"], x)
    assert out.group == "C1" and out.ops is None
    assert np.array_equal(out.coords, x)
    assert "nothing to keep" in out.note
    info = symmetry_info(out, None)
    assert info["applied"] is False and info["kept"] is False
    assert info["point_group"] == "C1"


def test_loose_group_is_mentioned():
    # 0.02 Å off C3v: only Cs within 0.01 Å, nearly C3v within 0.05 Å.
    x = NH3.copy()
    x[1, 1] += 0.02
    out = symmetrize_structure(["N", "H", "H", "H"], x)
    assert out.group == "Cs" and out.ops is not None and out.ops.order == 2
    assert "nearly C3v" in out.note and "only Cs is kept" in out.note


def test_frozen_atoms_and_keep_symmetry_are_refused():
    pytest.importorskip("ase")
    from quantui.molecule import Molecule
    from quantui.optimizer import optimize_geometry

    mol = Molecule(["N", "H", "H", "H"], NH3.tolist())
    with pytest.raises(ValueError, match="frozen atoms"):
        optimize_geometry(mol, keep_symmetry=True, frozen_atoms=[0], steps=1)


@pytest.mark.slow
def test_optimization_keeps_c3v_and_matches_unconstrained_energy():
    pytest.importorskip("ase")
    import io

    from quantui.molecule import Molecule
    from quantui.optimizer import optimize_geometry

    distorted = _distort(NH3, 7, scale=0.001)
    kept = optimize_geometry(
        Molecule(["N", "H", "H", "H"], distorted.tolist()),
        method="RHF",
        basis="STO-3G",
        fmax=0.01,
        keep_symmetry=True,
        progress_stream=io.StringIO(),
    )
    info = kept.symmetry_constraint
    assert info["point_group"] == "C3v" and info["applied"] and info["kept"]
    assert info["final_point_group"] == "C3v"
    # Every frame is exactly C3v (tight tolerance), not only the last.
    for frame in kept.trajectory:
        assert detect_point_group(frame.atoms, frame.coordinates, 1e-4).group == "C3v"

    free = optimize_geometry(
        Molecule(["N", "H", "H", "H"], NH3.tolist()),
        method="RHF",
        basis="STO-3G",
        fmax=0.01,
        progress_stream=io.StringIO(),
    )
    assert free.symmetry_constraint is None
    assert kept.converged and free.converged
    assert kept.energy_hartree == pytest.approx(free.energy_hartree, abs=2e-6)


@pytest.mark.slow
def test_optimization_c1_runs_unconstrained():
    pytest.importorskip("ase")
    import io

    from quantui.molecule import Molecule
    from quantui.optimizer import optimize_geometry

    stream = io.StringIO()
    res = optimize_geometry(
        Molecule(["H", "F"], [[0.0, 0.0, 0.0], [0.0, 0.0, 0.95]]),
        method="RHF",
        basis="STO-3G",
        keep_symmetry=True,
        progress_stream=stream,
    )
    # HF is linear (C∞v): kept along its axis.
    assert res.symmetry_constraint["point_group"] == "Coov"
    assert "Keep symmetry" in stream.getvalue()


def test_result_card_and_saved_round_trip(tmp_path):
    from quantui.app_formatters import format_past_result, symmetry_constraint_row
    from quantui.results_storage import load_result, save_result

    info = {
        "requested": True,
        "point_group": "C3v",
        "applied": True,
        "kept": True,
        "final_point_group": "C3v",
        "start_max_shift_angstrom": 0.003,
        "note": "Starting structure symmetrized to C3v.",
    }
    row = symmetry_constraint_row(info)
    assert "C<sub>3v</sub>" in row and "kept through the optimization" in row
    assert symmetry_constraint_row(None) == ""
    c1 = symmetry_constraint_row(
        {"requested": True, "point_group": "C1", "applied": False}
    )
    assert "Nothing to keep" in c1

    from types import SimpleNamespace

    res = SimpleNamespace(
        formula="H3N",
        method="RHF",
        basis="STO-3G",
        energy_hartree=-55.45,
        converged=True,
        symmetry_constraint=info,
    )
    d = save_result(res, calc_type="geometry_opt", results_dir=tmp_path)
    data = load_result(d)
    assert data["symmetry_constraint"]["point_group"] == "C3v"
    assert "Symmetry kept" in format_past_result(data, d)


def test_batch_option_is_known_and_boolean():
    from quantui.backends.batch_input import BOOLEAN_OPTION_KEYS, CALC_OPTION_KEYS

    assert "keep_symmetry" in CALC_OPTION_KEYS["geometry_opt"]
    assert "keep_symmetry" in BOOLEAN_OPTION_KEYS


def test_worker_payload_carries_the_record():
    from types import SimpleNamespace

    from quantui.backends.slurm_ingest import _basic_result
    from quantui.backends.worker_payload import optimization_result_payload

    res = SimpleNamespace(
        energy_hartree=-1.0,
        converged=True,
        n_steps=3,
        method="RHF",
        basis="STO-3G",
        formula="H2",
        molecule=None,
        symmetry_constraint={"requested": True, "point_group": "Dooh"},
    )
    payload = optimization_result_payload(res, trajectory_file="t.json")
    assert payload["symmetry_constraint"]["point_group"] == "Dooh"
    record = SimpleNamespace(request_obj=SimpleNamespace(method="RHF", basis="STO-3G"))
    assert _basic_result(payload, record).symmetry_constraint["point_group"] == "Dooh"


def test_dispatch_sends_keep_symmetry_for_geometry_opt():
    from types import SimpleNamespace

    from quantui.backends.dispatch import build_calculation_request

    mol = SimpleNamespace(
        atoms=["N", "H", "H", "H"],
        coordinates=NH3.tolist(),
        charge=0,
        get_formula=lambda: "H3N",
    )
    app = SimpleNamespace(
        _molecule=mol,
        method_dd=SimpleNamespace(value="RHF"),
        basis_dd=SimpleNamespace(value="STO-3G"),
        mult_si=SimpleNamespace(value=1),
        calc_type_dd=SimpleNamespace(value="Geometry Opt"),
        solvent_dd=SimpleNamespace(value=""),
        solvent_cb=SimpleNamespace(value=False),
        fmax_fi=SimpleNamespace(value=0.05),
        max_steps_si=SimpleNamespace(value=50),
        frozen_atoms_txt=SimpleNamespace(value=""),
        keep_symmetry_cb=SimpleNamespace(value=True),
        _user_settings=SimpleNamespace(
            compute=SimpleNamespace(execution_backend="local")
        ),
    )
    req = build_calculation_request(app, request_id="ks")
    assert req.options["keep_symmetry"] is True
    app.keep_symmetry_cb.value = False
    assert (
        "keep_symmetry" not in build_calculation_request(app, request_id="k2").options
    )


def test_checkbox_shown_with_geometry_opt_options():
    from quantui.app import QuantUIApp

    app = QuantUIApp()
    app.calc_type_dd.value = "Geometry Opt"

    def _walk(w):
        yield w
        for c in getattr(w, "children", ()) or ():
            yield from _walk(c)

    assert any(w is app.keep_symmetry_cb for w in _walk(app.calc_extra_opts))
    assert app.keep_symmetry_cb.value is False  # opt-in
