"""results_merge — move saved results between machines and merge them.

Two routes bring results from another machine (in practice NCShare) into the
local History folder, and both end in :func:`merge_results`:

* **Zip** (no credentials): :func:`export_results_zip` packs many result
  folders plus a ``manifest.json`` on the source machine;
  :func:`import_results_zip` unpacks one safely into a temp folder and merges
  it into the local results folder.
* **SSH**: :mod:`quantui.ncshare_pull` streams the missing folders over the
  user's own ``ssh`` client into a temp folder, then merges the same way.

Merge rules (never overwrite):

* folder absent locally → copied in (to a hidden temp name, then renamed, so
  a half-copied result never shows up in History);
* present with a byte-identical ``result.json`` → skipped as already here;
* present but different → copied as ``<name>_<suffix>`` (``_ncshare`` for an
  SSH pull, ``_imported`` for a zip), counting up if that is taken too.

Each ``result.json`` must parse as a JSON object with a known
``_schema_version`` (absent = the earliest builds; anything up to the current
version). Results from a *newer* QuantUI are still merged and flagged, since
History reads unknown fields loosely. Unreadable results are skipped and
listed, never fatal.

This module has no GUI imports so the CLI (``quantui export`` /
``quantui pull``) stays fast.
"""

from __future__ import annotations

import io
import json
import os
import re
import shutil
import tempfile
import zipfile
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Iterable, Optional, Union

from .results_storage import _SCHEMA_VERSION, _default_results_dir

#: Name of a saved result folder: ``<timestamp-µs>_<formula>_<method>_<basis>``
#: plus optional ``_N`` / ``_ncshare`` tails. ASCII only: names also travel
#: into a remote shell command (``ncshare_pull``), so nothing looser passes.
RESULT_DIR_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}-\d{6}_[A-Za-z0-9_\-]+$", re.ASCII
)

#: Sub-folders that QuantUI rebuilds on demand (orbital isosurface cubes and
#: the vibrational-animation cache). Often most of a result's bytes.
REGENERABLE_DIRS = ("isosurfaces", "vib_frames")

#: Result folders one level down: Quantum ESPRESSO crystal runs live in
#: ``<results>/crystals/<name>`` (``config.PERIODIC_RESULTS_SUBDIR``).
NESTED_RESULT_DIRS = ("crystals",)

MANIFEST_NAME = "manifest.json"
MARKER_NAME = "last_export.json"


def is_result_dir_name(name: str) -> bool:
    """True when *name* looks like a QuantUI result folder name."""
    return bool(RESULT_DIR_RE.match(name)) and len(name) <= 255


def result_timestamp(name: str) -> Optional[datetime]:
    """Parse the timestamp prefix of a result folder name, or ``None``."""
    try:
        return datetime.strptime(name[:26], "%Y-%m-%d_%H-%M-%S-%f")
    except ValueError:
        return None


@dataclass
class MergeReport:
    """What :func:`merge_results` did, folder by folder."""

    added: list[str] = field(default_factory=list)
    already_here: list[str] = field(default_factory=list)
    #: ``(source name, name it was saved under)`` for clashes kept side by side.
    renamed: list[tuple[str, str]] = field(default_factory=list)
    #: ``(name, reason)`` for folders not merged.
    skipped: list[tuple[str, str]] = field(default_factory=list)
    #: Merged, but written by a newer QuantUI than this one.
    newer_schema: list[str] = field(default_factory=list)

    @property
    def n_new(self) -> int:
        """Folders that now exist locally and did not before."""
        return len(self.added) + len(self.renamed)

    def extend(self, other: MergeReport) -> None:
        self.added += other.added
        self.already_here += other.already_here
        self.renamed += other.renamed
        self.skipped += other.skipped
        self.newer_schema += other.newer_schema

    def summary(self) -> str:
        """One plain sentence, e.g. ``3 added, 5 already here, 1 skipped.``"""
        parts = [f"{len(self.added)} added"]
        if self.renamed:
            parts.append(f"{len(self.renamed)} kept as a second copy (name clash)")
        parts.append(f"{len(self.already_here)} already here")
        if self.skipped:
            parts.append(f"{len(self.skipped)} skipped")
        return ", ".join(parts) + "."

    def details(self) -> list[str]:
        """Extra lines worth showing under :meth:`summary`."""
        lines = [f"{src} → saved as {dst}" for src, dst in self.renamed]
        lines += [f"Skipped {name}: {why}" for name, why in self.skipped]
        if self.newer_schema:
            lines.append(
                f"{len(self.newer_schema)} result(s) come from a newer QuantUI; "
                "update QuantUI if any of them look incomplete."
            )
        return lines


def _check_result_json(path: Path) -> tuple[Optional[bytes], str, bool]:
    """Read and validate one ``result.json``.

    Returns ``(raw bytes, "", newer)`` or ``(None, reason, False)``.
    """
    try:
        raw = path.read_bytes()
    except OSError as exc:
        return None, f"could not read result.json ({exc.strerror or exc})", False
    try:
        data = json.loads(raw.decode("utf-8"))
    except (ValueError, RecursionError):
        return None, "result.json is not valid JSON", False
    if not isinstance(data, dict):
        return None, "result.json is not a JSON object", False
    version = data.get("_schema_version", 1)
    if isinstance(version, bool) or not isinstance(version, int) or version < 1:
        return None, f"unknown result.json schema version {version!r}", False
    return raw, "", version > _SCHEMA_VERSION


def _copy_in(src: Path, target_dir: Path, name: str) -> None:
    """Copy *src* to ``target_dir/name`` via a hidden temp name + rename."""
    tmp = Path(tempfile.mkdtemp(prefix=f".{name[:40]}.", dir=target_dir))
    try:
        shutil.copytree(src, tmp, dirs_exist_ok=True, symlinks=False)
        os.replace(tmp, target_dir / name)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise


def iter_result_dirs(results_dir: Path) -> list[tuple[str, Path]]:
    """``(relative name, path)`` of every result folder, sorted by name.

    Covers the History folder itself and :data:`NESTED_RESULT_DIRS`
    (``crystals/<name>`` for Quantum ESPRESSO runs).
    """
    out: list[tuple[str, Path]] = []
    for prefix, base in [("", results_dir)] + [
        (f"{sub}/", results_dir / sub) for sub in NESTED_RESULT_DIRS
    ]:
        if not base.is_dir():
            continue
        for d in sorted(base.iterdir()):
            if (
                d.is_dir()
                and (d / "result.json").is_file()
                and is_result_dir_name(d.name)
            ):
                out.append((prefix + d.name, d))
    return out


def is_result_relname(rel: str) -> bool:
    """``<name>`` or ``<nested>/<name>`` with a valid result folder name."""
    head, _, tail = rel.partition("/")
    if tail:
        return head in NESTED_RESULT_DIRS and is_result_dir_name(tail)
    return is_result_dir_name(head)


def _merge_level(
    source_dir: Path,
    target_dir: Path,
    prefix: str,
    clash_suffix: str,
    wanted: Optional[set[str]],
    report: MergeReport,
) -> None:
    for src in sorted(p for p in source_dir.iterdir() if p.is_dir()):
        name = src.name
        rel = prefix + name
        if not prefix and name in NESTED_RESULT_DIRS:
            continue
        if wanted is not None and rel not in wanted:
            continue
        if name.startswith((".", "__MACOSX")):
            continue
        if not (src / "result.json").is_file():
            report.skipped.append((rel, "no result.json (not a QuantUI result)"))
            continue
        if not is_result_dir_name(name):
            report.skipped.append((rel, "folder name is not a QuantUI result name"))
            continue
        raw, reason, newer = _check_result_json(src / "result.json")
        if raw is None:
            report.skipped.append((rel, reason))
            continue
        target_dir.mkdir(parents=True, exist_ok=True)
        dest_name = name
        n = 0
        while (target_dir / dest_name).exists():
            try:
                same = (target_dir / dest_name / "result.json").read_bytes() == raw
            except OSError:
                same = False
            if same:
                break
            n += 1
            dest_name = f"{name}_{clash_suffix}" + (f"_{n}" if n > 1 else "")
        else:
            try:
                _copy_in(src, target_dir, dest_name)
            except OSError as exc:
                report.skipped.append((rel, f"copy failed ({exc.strerror or exc})"))
                continue
            if dest_name == name:
                report.added.append(rel)
            else:
                report.renamed.append((rel, prefix + dest_name))
            if newer:
                report.newer_schema.append(prefix + dest_name)
            continue
        report.already_here.append(rel)


def merge_results(
    source_dir: Path,
    target_dir: Optional[Path] = None,
    *,
    clash_suffix: str = "imported",
    names: Optional[Iterable[str]] = None,
) -> MergeReport:
    """Merge every result folder in *source_dir* into *target_dir*.

    *target_dir* defaults to the History folder (``QUANTUI_RESULTS_DIR`` or
    ``./results``). Crystal runs in ``crystals/`` merge into ``crystals/``.
    *names* (relative names, e.g. ``crystals/<name>``) limits the merge to
    those folders. Never overwrites anything in *target_dir*; see the module
    docstring for the rules.
    """
    source_dir = Path(source_dir)
    target_dir = Path(target_dir) if target_dir is not None else _default_results_dir()
    target_dir.mkdir(parents=True, exist_ok=True)
    report = MergeReport()
    wanted = set(names) if names is not None else None
    _merge_level(source_dir, target_dir, "", clash_suffix, wanted, report)
    for sub in NESTED_RESULT_DIRS:
        if (source_dir / sub).is_dir():
            _merge_level(
                source_dir / sub,
                target_dir / sub,
                f"{sub}/",
                clash_suffix,
                wanted,
                report,
            )
    return report


# ── Zip export (source machine) ───────────────────────────────────────────


@dataclass
class ExportSummary:
    """What :func:`export_results_zip` wrote."""

    path: Optional[Path]
    names: list[str]
    n_bytes: int = 0
    message: str = ""


def _marker_path() -> Path:
    env = os.environ.get("QUANTUI_EXPORT_MARKER")
    return Path(env) if env else Path.home() / ".quantui" / MARKER_NAME


def _read_marker(results_dir: Path) -> set[str]:
    try:
        data = json.loads(_marker_path().read_text(encoding="utf-8"))
        entry = data.get(str(results_dir.resolve()), {})
        return set(entry.get("exported", []))
    except (OSError, ValueError, AttributeError, TypeError):
        return set()


def _write_marker(results_dir: Path, names: Iterable[str]) -> None:
    path = _marker_path()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            data = {}
    except (OSError, ValueError):
        data = {}
    key = str(results_dir.resolve())
    old = data.get(key, {}) if isinstance(data.get(key), dict) else {}
    exported = sorted(set(old.get("exported", [])) | set(names))
    data[key] = {"exported": exported, "last": datetime.now().isoformat()}
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
        os.replace(tmp, path)
    except OSError:
        pass


def default_export_dir() -> Path:
    """``~/quantui-exports``: visible in a JupyterLab file browser (unlike
    ``~/.quantui``), so an export made on NCShare is easy to download."""
    return Path.home() / "quantui-exports"


def export_results_zip(
    results_dir: Optional[Path] = None,
    *,
    output_dir: Optional[Path] = None,
    new_only: bool = False,
    skip_regenerable: bool = False,
    since: Optional[datetime] = None,
    remember: bool = True,
) -> ExportSummary:
    """Zip many result folders, with a ``manifest.json``, for moving elsewhere.

    *new_only* leaves out folders included in an earlier export of the same
    results folder (tracked in ``~/.quantui/last_export.json``); *since*
    leaves out results whose timestamp is older. *skip_regenerable* leaves out
    :data:`REGENERABLE_DIRS`. Returns a summary with ``path=None`` when there
    is nothing to export or writing failed (``message`` says which).
    """
    from . import __version__

    results_dir = (
        Path(results_dir) if results_dir is not None else _default_results_dir()
    )
    if not results_dir.is_dir():
        return ExportSummary(None, [], message=f"No results folder at {results_dir}.")
    done = _read_marker(results_dir) if new_only else set()
    names = []
    for rel, _path in iter_result_dirs(results_dir):
        if rel in done:
            continue
        if since is not None:
            ts = result_timestamp(rel.rsplit("/", 1)[-1])
            if ts is None or ts < since:
                continue
        names.append(rel)
    if not names:
        return ExportSummary(None, [], message="No new results to export.")
    out_dir = Path(output_dir) if output_dir is not None else default_export_dir()
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        return ExportSummary(None, names, message=f"Could not create {out_dir}: {exc}")
    zip_path = out_dir / f"quantui-results_{stamp}.zip"
    entries = []
    total = 0
    tmp = zip_path.with_name(zip_path.name + ".part")
    try:
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, allowZip64=True) as zf:
            for name in names:
                root = results_dir / name
                n_bytes = 0
                for path in sorted(root.rglob("*")):
                    inner = path.relative_to(root)
                    if path.is_symlink() or not path.is_file():
                        continue
                    if skip_regenerable and inner.parts[0] in REGENERABLE_DIRS:
                        continue
                    n_bytes += path.stat().st_size
                    zf.write(path, f"{name}/{inner.as_posix()}")
                entries.append({"name": name, "bytes": n_bytes})
                total += n_bytes
            manifest = {
                "format": "quantui-results-export",
                "format_version": 1,
                "quantui_version": __version__,
                "created": datetime.now().isoformat(timespec="seconds"),
                "skip_regenerable": skip_regenerable,
                "results": entries,
            }
            zf.writestr(MANIFEST_NAME, json.dumps(manifest, indent=1))
        os.replace(tmp, zip_path)
    except (OSError, ValueError) as exc:
        try:
            tmp.unlink()
        except OSError:
            pass
        return ExportSummary(None, names, message=f"Could not write the zip: {exc}")
    if remember:
        _write_marker(results_dir, names)
    return ExportSummary(zip_path, names, total, message="")


# ── Zip import (this machine) ─────────────────────────────────────────────

ZipSource = Union[bytes, str, Path]


def safe_extract_zip(source: ZipSource, dest: Path) -> None:
    """Unpack a zip into *dest*, refusing members that would land outside it.

    Rejects absolute paths and ``..`` segments before anything is written,
    and skips symlink members (zip stores them as small files flagged in
    ``external_attr``).
    """
    dest = Path(dest).resolve()
    dest.mkdir(parents=True, exist_ok=True)
    fileobj: Union[io.BytesIO, str] = (
        io.BytesIO(source) if isinstance(source, bytes) else str(source)
    )
    with zipfile.ZipFile(fileobj) as zf:
        infos = zf.infolist()
        for info in infos:
            target = (dest / info.filename).resolve()
            if target != dest and dest not in target.parents:
                raise ValueError(f"Unsafe path in archive: {info.filename}")
        for info in infos:
            mode = (info.external_attr >> 16) & 0o170000
            if mode == 0o120000:  # symlink
                continue
            zf.extract(info, dest)


def _result_roots(folder: Path) -> list[Path]:
    """Folders under *folder* that directly hold result directories.

    Accepts an export zip (results at top level), a zipped results folder
    (one wrapper folder), or a single zipped result (folder with
    ``result.json`` at top level).
    """
    if any((p / "result.json").is_file() for p in folder.iterdir() if p.is_dir()):
        return [folder]
    if any((folder / sub).is_dir() for sub in NESTED_RESULT_DIRS):
        return [folder]
    subs = [
        p
        for p in folder.iterdir()
        if p.is_dir() and not p.name.startswith((".", "__MACOSX"))
    ]
    if len(subs) == 1:
        return _result_roots(subs[0])
    return [folder]


def import_results_zip(
    source: ZipSource,
    target_dir: Optional[Path] = None,
    *,
    clash_suffix: str = "imported",
) -> MergeReport:
    """Unpack a results zip into a temp folder and merge it into *target_dir*.

    Raises ``zipfile.BadZipFile`` / ``ValueError`` (unsafe member) /
    ``OSError`` for an archive that cannot be read at all.
    """
    target_dir = Path(target_dir) if target_dir is not None else _default_results_dir()
    target_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="quantui-import-") as tmp:
        safe_extract_zip(source, Path(tmp))
        report = MergeReport()
        for root in _result_roots(Path(tmp)):
            report.extend(merge_results(root, target_dir, clash_suffix=clash_suffix))
        return report
