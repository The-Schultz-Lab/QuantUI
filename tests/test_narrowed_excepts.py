"""Broad excepts narrowed to the failures they exist for (audit LEAD-1).

``results_storage`` best-effort exports used ``except Exception``, which
also hid programming errors. Each now catches only its expected failure:
the missing optional library (ImportError) or the file system (OSError,
plus zipfile's ValueError for pre-1980 timestamps). Anything else
propagates.
"""

from __future__ import annotations

import builtins
import shutil

import pytest

from quantui import results_storage as rs


def _block_import(monkeypatch, name):
    real = builtins.__import__

    def _imp(mod, *a, **k):
        if mod == name or mod.startswith(name + "."):
            raise ImportError(f"no {name}")
        return real(mod, *a, **k)

    monkeypatch.setattr(builtins, "__import__", _imp)


class TestExportCube:
    def test_io_error_returns_none(self, tmp_path, monkeypatch):
        src = tmp_path / "homo.cube"
        src.write_text("cube")

        def _deny(*_a, **_k):
            raise PermissionError("read-only")

        monkeypatch.setattr(shutil, "copy2", _deny)
        assert rs.export_cube(src, tmp_path, orbital_label="HOMO") is None

    def test_a_bug_is_not_swallowed(self, tmp_path, monkeypatch):
        src = tmp_path / "homo.cube"
        src.write_text("cube")

        def _bug(*_a, **_k):
            raise TypeError("bad argument")

        monkeypatch.setattr(shutil, "copy2", _bug)
        with pytest.raises(TypeError):
            rs.export_cube(src, tmp_path, orbital_label="HOMO")

    def test_still_copies(self, tmp_path):
        src = tmp_path / "in.cube"
        src.write_text("cube")
        out = tmp_path / "out"
        out.mkdir()
        dest = rs.export_cube(src, out, orbital_label="HOMO")
        assert dest is not None and dest.read_text() == "cube"


class TestExportBundle:
    @pytest.mark.parametrize(
        "exc", [OSError("disk full"), ValueError("ZIP does not support 1970")]
    )
    def test_expected_failures_return_none(self, tmp_path, monkeypatch, exc):
        result_dir = tmp_path / "r"
        result_dir.mkdir()

        def _fail(*_a, **_k):
            raise exc

        monkeypatch.setattr(shutil, "make_archive", _fail)
        assert rs.export_result_bundle(result_dir) is None

    def test_a_bug_is_not_swallowed(self, tmp_path, monkeypatch):
        result_dir = tmp_path / "r"
        result_dir.mkdir()

        def _bug(*_a, **_k):
            raise KeyError("oops")

        monkeypatch.setattr(shutil, "make_archive", _bug)
        with pytest.raises(KeyError):
            rs.export_result_bundle(result_dir)


def test_save_trajectory_ase_without_ase(tmp_path, monkeypatch):
    from quantui.molecule import Molecule

    _block_import(monkeypatch, "ase")
    mol = Molecule(["H", "H"], [[0, 0, 0], [0, 0, 0.74]])
    assert rs.save_trajectory_ase(tmp_path, frames=[mol], energies=[-1.1]) is None


def test_save_molden_without_pyscf(tmp_path, monkeypatch):
    _block_import(monkeypatch, "pyscf")
    out = rs.save_molden(
        tmp_path,
        pyscf_mol_atom=[("H", [0, 0, 0]), ("H", [0, 0, 0.74])],
        pyscf_mol_basis="sto-3g",
        mo_coeff=None,
        mo_energy_hartree=None,
        mo_occ=None,
    )
    assert out is None
