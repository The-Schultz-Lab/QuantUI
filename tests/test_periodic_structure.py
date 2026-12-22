"""Crystal model, structure files, crystal library and k-point helpers."""

from __future__ import annotations

import math

import pytest

from quantui.periodic import (
    CRYSTAL_LIBRARY,
    Crystal,
    CrystalError,
    band_path,
    build_crystal,
    kgrid_from_spacing,
    list_crystals,
    load_crystal,
)
from quantui.periodic.kpoints import BandPath, pretty_label, reciprocal_lengths

pytest.importorskip("ase")

SI_CELL = [(0.0, 2.7155, 2.7155), (2.7155, 0.0, 2.7155), (2.7155, 2.7155, 0.0)]


def si() -> Crystal:
    return Crystal(
        symbols=["Si", "Si"],
        positions=[(0, 0, 0), (1.35775, 1.35775, 1.35775)],
        cell=SI_CELL,
        label="Silicon",
    )


class TestCrystal:
    def test_basic_properties(self):
        c = si()
        assert c.n_atoms == 2
        assert c.get_formula() == "Si2"
        assert c.get_reduced_formula() == "Si"
        assert c.volume == pytest.approx(5.431**3 / 4, rel=1e-4)
        assert c.lattice_lengths[0] == pytest.approx(5.431 / math.sqrt(2), rel=1e-4)
        assert c.lattice_angles == pytest.approx((60.0, 60.0, 60.0))

    def test_scaled_positions(self):
        frac = si().scaled_positions()
        assert frac[0] == pytest.approx((0, 0, 0), abs=1e-12)
        assert frac[1] == pytest.approx((0.25, 0.25, 0.25), abs=1e-9)

    def test_hill_formula_and_reduction(self):
        c = Crystal(
            symbols=["Na", "Cl", "Na", "Cl"],
            positions=[(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0)],
            cell=[(4, 0, 0), (0, 4, 0), (0, 0, 4)],
        )
        assert c.get_formula() == "Cl2Na2"
        assert c.get_reduced_formula() == "NaCl"
        assert c.elements == ["Na", "Cl"]

    @pytest.mark.parametrize(
        "kwargs, match",
        [
            (dict(symbols=[], positions=[], cell=SI_CELL), "at least one atom"),
            (dict(symbols=["Si"], positions=[], cell=SI_CELL), "positions"),
            (
                dict(
                    symbols=["Si"],
                    positions=[(0, 0, 0)],
                    cell=[(1, 0, 0), (2, 0, 0), (0, 0, 1)],
                ),
                "zero cell volume",
            ),
            (
                dict(
                    symbols=["Si"],
                    positions=[(0, 0, 0)],
                    cell=SI_CELL,
                    magnetic_moments=[1, 2],
                ),
                "magnetic moment",
            ),
        ],
    )
    def test_validation(self, kwargs, match):
        with pytest.raises(CrystalError, match=match):
            Crystal(**kwargs)

    def test_dict_round_trip(self):
        c = si()
        c.magnetic_moments = [0.5, 0.5]
        d = c.to_dict()
        assert d["cell"][0] == pytest.approx([0.0, 2.7155, 2.7155])
        back = Crystal.from_dict(d)
        assert back == c

    def test_from_dict_without_cell_is_a_clear_error(self):
        with pytest.raises(CrystalError, match="no unit cell"):
            Crystal.from_dict({"atoms": ["H"], "coords": [[0, 0, 0]]})

    def test_ase_round_trip(self):
        atoms = si().to_ase()
        assert atoms.pbc.all()
        back = Crystal.from_ase(atoms, label="Silicon")
        assert back.positions[1] == pytest.approx(si().positions[1])
        for got, want in zip(back.cell, si().cell):
            assert got == pytest.approx(want)

    def test_from_ase_rejects_molecule(self):
        from ase import Atoms

        with pytest.raises(CrystalError, match="no unit cell"):
            Crystal.from_ase(Atoms("H2", positions=[(0, 0, 0), (0, 0, 0.74)]))


class TestLoadCrystal:
    @pytest.mark.parametrize(
        "name, fmt", [("si.cif", "cif"), ("POSCAR", "vasp"), ("si.xsf", "xsf")]
    )
    def test_reads_common_formats(self, tmp_path, name, fmt):
        import ase.io

        path = tmp_path / name
        ase.io.write(str(path), si().to_ase(), format=fmt)
        c = load_crystal(path)
        assert c.get_formula() == "Si2"
        assert c.volume == pytest.approx(si().volume, rel=1e-4)
        assert all(c.pbc)
        assert c.source == name

    def test_missing_file(self, tmp_path):
        with pytest.raises(CrystalError, match="No such file"):
            load_crystal(tmp_path / "nope.cif")

    def test_garbage_file(self, tmp_path):
        bad = tmp_path / "bad.cif"
        bad.write_text("this is not a cif\n")
        with pytest.raises(CrystalError):
            load_crystal(bad)


class TestLibrary:
    @pytest.mark.parametrize("key", list(CRYSTAL_LIBRARY))
    def test_every_entry_builds(self, key):
        c = build_crystal(key)
        entry = CRYSTAL_LIBRARY[key]
        from ase.formula import Formula

        assert set(c.elements) == set(Formula(entry.formula).count())
        assert c.n_atoms in (1, 2)
        assert c.source == f"library:{key}"
        assert (c.magnetic_moments is not None) == (entry.magnetic_moment is not None)

    def test_lattice_override(self):
        assert build_crystal("Si", a=5.5).volume == pytest.approx(5.5**3 / 4)

    def test_unknown_key(self):
        with pytest.raises(KeyError, match="Unknown crystal"):
            build_crystal("Unobtainium")

    def test_list_crystals(self):
        keys = [k for k, _ in list_crystals()]
        assert keys[0] == "Si" and "Fe" in keys


class TestKpoints:
    def test_reciprocal_lengths_cubic(self):
        assert reciprocal_lengths([(2, 0, 0), (0, 4, 0), (0, 0, 8)]) == pytest.approx(
            (math.pi, math.pi / 2, math.pi / 4)
        )

    def test_grid_from_spacing(self):
        c = si()
        assert kgrid_from_spacing(c, 0.2) == (11, 11, 11)
        coarse = kgrid_from_spacing(c, 1.0)
        assert coarse == (3, 3, 3)

    def test_non_periodic_axis_gets_one_point(self):
        c = Crystal(
            symbols=["C"],
            positions=[(0, 0, 0)],
            cell=[(2.46, 0, 0), (-1.23, 2.13, 0), (0, 0, 15)],
            pbc=(True, True, False),
        )
        assert kgrid_from_spacing(c, 0.2)[2] == 1

    def test_bad_spacing(self):
        with pytest.raises(ValueError):
            kgrid_from_spacing(si(), 0)

    def test_fcc_band_path(self):
        bp = band_path(si(), npoints=60)
        assert bp.path == "GXWKGLUWLK,UX"
        assert len(bp.kpts) == 60 == len(bp.x)
        assert bp.labels[0] == "Γ"
        assert "K|U" in bp.labels  # the path jump is merged into one tick
        assert len(bp.labels) == len(bp.label_x)
        assert bp.kpts[0] == pytest.approx((0, 0, 0))
        assert bp.special_points["X"] == pytest.approx((0.5, 0.0, 0.5))

    def test_band_path_round_trip(self):
        bp = band_path(si(), npoints=20)
        assert BandPath.from_dict(bp.to_dict()) == bp

    def test_pretty_label(self):
        assert pretty_label("G") == "Γ"
        assert pretty_label("K,U") == "K|U"
