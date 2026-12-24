"""M-NCPULL: merge, zip export and zip import of saved results."""

from __future__ import annotations

import io
import json
import zipfile
from datetime import datetime
from pathlib import Path

import pytest

from quantui import results_merge as rm

NAME_A = "2026-12-01_10-00-00-000001_H2O_RHF_STO-3G"
NAME_B = "2026-12-02_11-30-00-123456_CH4_B3LYP_6-31Gx"
NAME_OLD = "2025-09-01_09-00-00-000000_NH3_RHF_STO-3G"


def make_result(root: Path, name: str, payload=None, *, extra=True) -> Path:
    d = root / name
    d.mkdir(parents=True)
    data = {"_schema_version": 2, "energy_hartree": -1}
    if payload is not None:
        data = payload
    text = data if isinstance(data, str) else json.dumps(data)
    (d / "result.json").write_text(text)
    if extra:
        (d / "pyscf.log").write_text("log")
        (d / "isosurfaces").mkdir()
        (d / "isosurfaces" / "homo.cube").write_text("cube" * 100)
        (d / "vib_frames").mkdir()
        (d / "vib_frames" / "index.json").write_text("{}")
    return d


@pytest.fixture
def src(tmp_path):
    s = tmp_path / "src"
    s.mkdir()
    return s


@pytest.fixture
def dst(tmp_path):
    d = tmp_path / "dst"
    d.mkdir()
    return d


class TestNames:
    def test_valid(self):
        assert rm.is_result_dir_name(NAME_A)
        assert rm.is_result_dir_name(NAME_A + "_2")
        assert rm.is_result_dir_name(NAME_A + "_ncshare")

    @pytest.mark.parametrize(
        "bad",
        [
            "results",
            "../" + NAME_A,
            NAME_A + "; rm -rf ~",
            NAME_A + " x",
            NAME_A + "$(id)",
            "-rf",
            "2026-12-01_10-00-00-000001_H₂O_RHF",
        ],
    )
    def test_invalid(self, bad):
        assert not rm.is_result_dir_name(bad)

    def test_timestamp(self):
        assert rm.result_timestamp(NAME_A) == datetime(2026, 12, 1, 10, 0, 0, 1)
        assert rm.result_timestamp("nope") is None


class TestMerge:
    def test_adds_new(self, src, dst):
        make_result(src, NAME_A)
        make_result(src, NAME_B)
        rep = rm.merge_results(src, dst)
        assert rep.added == [NAME_A, NAME_B]
        assert (dst / NAME_A / "isosurfaces" / "homo.cube").is_file()
        assert rep.n_new == 2
        assert "2 added" in rep.summary()
        # no temp folders left behind
        assert sorted(p.name for p in dst.iterdir()) == [NAME_A, NAME_B]

    def test_identical_is_skipped(self, src, dst):
        make_result(src, NAME_A)
        make_result(dst, NAME_A)
        rep = rm.merge_results(src, dst)
        assert rep.already_here == [NAME_A] and not rep.added
        assert rep.n_new == 0

    def test_clash_kept_side_by_side(self, src, dst):
        make_result(src, NAME_A, {"_schema_version": 2, "energy_hartree": -2})
        make_result(dst, NAME_A, {"_schema_version": 2, "energy_hartree": -1})
        rep = rm.merge_results(src, dst, clash_suffix="ncshare")
        assert rep.renamed == [(NAME_A, NAME_A + "_ncshare")]
        assert (
            json.loads((dst / NAME_A / "result.json").read_text())["energy_hartree"]
            == -1
        )
        # A second, different clash counts up; a repeat merge is a no-op.
        src2 = src.parent / "src2"
        make_result(src2, NAME_A, {"_schema_version": 2, "energy_hartree": -3})
        rep2 = rm.merge_results(src2, dst, clash_suffix="ncshare")
        assert rep2.renamed == [(NAME_A, NAME_A + "_ncshare_2")]
        rep3 = rm.merge_results(src, dst, clash_suffix="ncshare")
        assert rep3.already_here == [NAME_A] and not rep3.renamed

    @pytest.mark.parametrize(
        "payload,ok",
        [
            ({"formula": "H2O"}, True),  # pre-versioning build
            ({"_schema_version": 1}, True),
            ({"_schema_version": 2}, True),
            ("not json", False),
            ([1, 2], False),
            ({"_schema_version": "two"}, False),
            ({"_schema_version": 0}, False),
        ],
    )
    def test_schema_check(self, src, dst, payload, ok):
        make_result(src, NAME_A, payload, extra=False)
        rep = rm.merge_results(src, dst)
        assert bool(rep.added) is ok
        assert bool(rep.skipped) is (not ok)

    def test_newer_schema_merged_and_flagged(self, src, dst):
        make_result(src, NAME_A, {"_schema_version": 99}, extra=False)
        rep = rm.merge_results(src, dst)
        assert rep.added == [NAME_A] and rep.newer_schema == [NAME_A]
        assert any("newer QuantUI" in ln for ln in rep.details())

    def test_non_results_skipped(self, src, dst):
        (src / "random").mkdir()
        make_result(src, "not-a-result-name", extra=False)
        rep = rm.merge_results(src, dst)
        assert {n for n, _ in rep.skipped} == {"random", "not-a-result-name"}
        assert not any(dst.iterdir())

    def test_names_filter(self, src, dst):
        make_result(src, NAME_A)
        make_result(src, NAME_B)
        rep = rm.merge_results(src, dst, names=[NAME_B])
        assert rep.added == [NAME_B]

    def test_default_target_is_history_folder(self, src, tmp_path, monkeypatch):
        monkeypatch.setenv("QUANTUI_RESULTS_DIR", str(tmp_path / "hist"))
        make_result(src, NAME_A)
        rm.merge_results(src)
        assert (tmp_path / "hist" / NAME_A / "result.json").is_file()


@pytest.fixture
def marker(tmp_path, monkeypatch):
    path = tmp_path / "marker.json"
    monkeypatch.setenv("QUANTUI_EXPORT_MARKER", str(path))
    return path


class TestExport:
    def test_zip_and_manifest(self, src, tmp_path, marker):
        make_result(src, NAME_A)
        make_result(src, NAME_B)
        (src / "stray").mkdir()
        out = rm.export_results_zip(src, output_dir=tmp_path / "out")
        assert out.path is not None and out.path.suffix == ".zip"
        assert out.names == [NAME_A, NAME_B]
        with zipfile.ZipFile(out.path) as zf:
            names = zf.namelist()
            man = json.loads(zf.read("manifest.json"))
        assert f"{NAME_A}/result.json" in names
        assert f"{NAME_A}/isosurfaces/homo.cube" in names
        assert [r["name"] for r in man["results"]] == [NAME_A, NAME_B]
        assert man["format"] == "quantui-results-export"
        assert not list((tmp_path / "out").glob("*.part"))

    def test_skip_regenerable(self, src, tmp_path, marker):
        make_result(src, NAME_A)
        out = rm.export_results_zip(
            src, output_dir=tmp_path / "out", skip_regenerable=True
        )
        with zipfile.ZipFile(out.path) as zf:
            names = zf.namelist()
        assert f"{NAME_A}/pyscf.log" in names
        assert not any("isosurfaces" in n or "vib_frames" in n for n in names)

    def test_new_only_uses_marker(self, src, tmp_path, marker):
        make_result(src, NAME_A)
        first = rm.export_results_zip(src, output_dir=tmp_path / "o1", new_only=True)
        assert first.names == [NAME_A]
        again = rm.export_results_zip(src, output_dir=tmp_path / "o2", new_only=True)
        assert again.path is None and "No new results" in again.message
        make_result(src, NAME_B)
        third = rm.export_results_zip(src, output_dir=tmp_path / "o3", new_only=True)
        assert third.names == [NAME_B]
        # Without new_only everything goes again.
        full = rm.export_results_zip(src, output_dir=tmp_path / "o4")
        assert full.names == [NAME_A, NAME_B]

    def test_since(self, src, tmp_path, marker):
        make_result(src, NAME_OLD)
        make_result(src, NAME_A)
        out = rm.export_results_zip(
            src, output_dir=tmp_path / "o", since=datetime(2026, 1, 1)
        )
        assert out.names == [NAME_A]

    def test_missing_folder(self, tmp_path, marker):
        out = rm.export_results_zip(tmp_path / "nope")
        assert out.path is None and "No results folder" in out.message


class TestImport:
    def test_roundtrip(self, src, dst, tmp_path, marker):
        make_result(src, NAME_A)
        make_result(src, NAME_B)
        z = rm.export_results_zip(src, output_dir=tmp_path / "out").path
        rep = rm.import_results_zip(z, dst)
        assert rep.added == [NAME_A, NAME_B]
        rep2 = rm.import_results_zip(z.read_bytes(), dst)
        assert rep2.already_here == [NAME_A, NAME_B]

    def test_wrapped_folder_and_single_result(self, src, dst, tmp_path):
        make_result(src, NAME_A)
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.write(src / NAME_A / "result.json", f"results/{NAME_A}/result.json")
        assert rm.import_results_zip(buf.getvalue(), dst).added == [NAME_A]
        # export_result_bundle layout: one result folder at top level
        dst2 = tmp_path / "dst2"
        buf2 = io.BytesIO()
        with zipfile.ZipFile(buf2, "w") as zf:
            zf.write(src / NAME_A / "result.json", f"{NAME_A}/result.json")
        assert rm.import_results_zip(buf2.getvalue(), dst2).added == [NAME_A]

    def test_rejects_traversal(self, dst, tmp_path):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("../evil.txt", "x")
        with pytest.raises(ValueError, match="Unsafe"):
            rm.import_results_zip(buf.getvalue(), dst)
        assert not (tmp_path / "evil.txt").exists()

    def test_bad_zip(self, dst):
        with pytest.raises(zipfile.BadZipFile):
            rm.import_results_zip(b"not a zip", dst)


class TestCrystals:
    """Quantum ESPRESSO runs live one level down, in ``crystals/``."""

    CRYSTAL = "2026-12-03_08-00-00-000000_Si_bands"

    def test_merge_nested(self, src, dst):
        make_result(src / "crystals", self.CRYSTAL, {"schema": "quantui.periodic/1"})
        make_result(src, NAME_A)
        rep = rm.merge_results(src, dst)
        assert rep.added == [NAME_A, f"crystals/{self.CRYSTAL}"]
        assert (dst / "crystals" / self.CRYSTAL / "result.json").is_file()
        assert not rep.skipped
        again = rm.merge_results(src, dst)
        assert again.already_here == [NAME_A, f"crystals/{self.CRYSTAL}"]

    def test_export_import_roundtrip(self, src, dst, tmp_path, marker):
        make_result(src / "crystals", self.CRYSTAL, {"schema": "quantui.periodic/1"})
        out = rm.export_results_zip(src, output_dir=tmp_path / "o")
        assert out.names == [f"crystals/{self.CRYSTAL}"]
        rep = rm.import_results_zip(out.path, dst)
        assert rep.added == [f"crystals/{self.CRYSTAL}"]
        assert (dst / "crystals" / self.CRYSTAL / "result.json").is_file()
        again = rm.export_results_zip(src, output_dir=tmp_path / "o2", new_only=True)
        assert again.path is None

    def test_relname(self):
        assert rm.is_result_relname(f"crystals/{self.CRYSTAL}")
        assert not rm.is_result_relname(f"other/{self.CRYSTAL}")
        assert not rm.is_result_relname("crystals/../x")
