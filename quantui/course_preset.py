"""Instructor course preset: limit the Method and Basis Set lists.

Off by default: students see every method and basis set QuantUI supports.
An instructor (or a deployment such as NCShare) can trim both lists to what a
course uses, e.g. only RHF and B3LYP with STO-3G and 6-31G*. Only the
Calculate tab's dropdowns change; History, Compare and saved results keep
working with anything.

Where the preset comes from (first one that sets a list wins, per list):

1. ``QUANTUI_COURSE_METHODS`` / ``QUANTUI_COURSE_BASIS_SETS`` — comma-separated
   names in the environment (handy in a container definition).
2. ``QUANTUI_COURSE_PRESET`` — path to a JSON file
   ``{"name": "CHEM 2100", "methods": [...], "basis_sets": [...]}``.
3. The ``course`` section of the settings file (``~/.quantui/settings.json``):
   ``{"course": {"name": ..., "methods": [...], "basis_sets": [...]}}``.

Names are matched without regard to case and stored in QuantUI's spelling.
Unknown names are ignored with a log warning; a list in which nothing is
valid falls back to the full list (also with a warning), so a typo can never
leave a dropdown empty. The lists keep QuantUI's own order.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, List, Mapping, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

ENV_METHODS = "QUANTUI_COURSE_METHODS"
ENV_BASIS_SETS = "QUANTUI_COURSE_BASIS_SETS"
ENV_PRESET_FILE = "QUANTUI_COURSE_PRESET"


@dataclass(frozen=True)
class CoursePreset:
    """The allowed names (empty tuple = no limit) and where they came from."""

    name: str = ""
    methods: Tuple[str, ...] = ()
    basis_sets: Tuple[str, ...] = ()
    source: str = ""

    @property
    def active(self) -> bool:
        return bool(self.methods or self.basis_sets)


def _split_env(value: str) -> List[str]:
    return [p.strip() for p in value.split(",") if p.strip()]


def _as_names(raw: Any, what: str, source: str) -> List[str]:
    """A list of strings from JSON, or [] (with a warning) for anything else."""
    if raw is None:
        return []
    if isinstance(raw, str):
        return _split_env(raw)
    if isinstance(raw, (list, tuple)) and all(isinstance(x, str) for x in raw):
        return [x.strip() for x in raw if x.strip()]
    logger.warning(
        "Course preset (%s): %s must be a list of names; ignored", source, what
    )
    return []


def _read_file(path: str) -> Mapping[str, Any]:
    try:
        data = json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        logger.warning(
            "Course preset file %s could not be read (%s); ignored", path, exc
        )
        return {}
    if not isinstance(data, dict):
        logger.warning("Course preset file %s is not a JSON object; ignored", path)
        return {}
    return data


def _canonical(
    names: Iterable[str], supported: Sequence[str], what: str, source: str
) -> Tuple[str, ...]:
    """Keep the supported names (QuantUI's spelling and order); warn on the rest."""
    by_upper = {s.upper(): s for s in supported}
    wanted = set()
    for name in names:
        hit = by_upper.get(name.upper())
        if hit is None:
            logger.warning(
                "Course preset (%s): unknown %s %r ignored", source, what, name
            )
        else:
            wanted.add(hit)
    return tuple(s for s in supported if s in wanted)


def _settings_course(settings_path: Optional[Path]) -> Mapping[str, Any]:
    """The ``course`` section of the settings file ({} when absent).

    Read straight from the file: it is an instructor/deployment setting with
    no control in the app, so it is not part of ``UserSettings`` (whose
    ``save`` keeps sections it does not know).
    """
    from quantui.user_settings import UserSettings

    path = UserSettings._resolve_path(settings_path)
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        return {}  # UserSettings.load already warned about this file
    course = data.get("course") if isinstance(data, dict) else None
    if course is None:
        return {}
    if not isinstance(course, dict):
        logger.warning("Settings 'course' section is not an object; ignored")
        return {}
    return course


def load_course_preset(
    settings_path: Optional[Path] = None,
    environ: Optional[Mapping[str, str]] = None,
    *,
    supported_methods: Optional[Sequence[str]] = None,
    supported_basis_sets: Optional[Sequence[str]] = None,
) -> CoursePreset:
    """Read the preset from the environment, a preset file, or settings."""
    from quantui import config

    env = os.environ if environ is None else environ
    methods_all = list(supported_methods or config.SUPPORTED_METHODS)
    bases_all = list(supported_basis_sets or config.SUPPORTED_BASIS_SETS)

    layers: List[Tuple[str, Mapping[str, Any]]] = []
    env_layer = {}
    if env.get(ENV_METHODS, "").strip():
        env_layer["methods"] = _split_env(env[ENV_METHODS])
    if env.get(ENV_BASIS_SETS, "").strip():
        env_layer["basis_sets"] = _split_env(env[ENV_BASIS_SETS])
    if env_layer:
        layers.append(("environment", env_layer))
    path = env.get(ENV_PRESET_FILE, "").strip()
    if path:
        layers.append((f"file {path}", _read_file(path)))
    course = _settings_course(settings_path)
    if course:
        layers.append(("settings", course))

    name = ""
    methods: Tuple[str, ...] = ()
    bases: Tuple[str, ...] = ()
    sources: List[str] = []
    for source, layer in layers:
        if not name and isinstance(layer.get("name"), str):
            name = str(layer["name"]).strip()
        if not methods:
            raw = _as_names(layer.get("methods"), "methods", source)
            if raw:
                methods = _canonical(raw, methods_all, "method", source)
                if not methods:
                    logger.warning(
                        "Course preset (%s): no valid methods; showing all", source
                    )
                else:
                    sources.append(source)
        if not bases:
            raw = _as_names(layer.get("basis_sets"), "basis_sets", source)
            if raw:
                bases = _canonical(raw, bases_all, "basis set", source)
                if not bases:
                    logger.warning(
                        "Course preset (%s): no valid basis sets; showing all", source
                    )
                elif source not in sources:
                    sources.append(source)
    return CoursePreset(
        name=name,
        methods=methods,
        basis_sets=bases,
        source=", ".join(sources),
    )


def limit(options: Sequence[str], allowed: Sequence[str]) -> List[str]:
    """*options* trimmed to *allowed*, in *options*' order.

    No limit (empty *allowed*), or a limit that would leave nothing (e.g. an
    engine that supports none of the course's methods), gives *options*
    unchanged.
    """
    if not allowed:
        return list(options)
    kept = [o for o in options if o in set(allowed)]
    if not kept:
        logger.warning(
            "Course preset allows none of %s; showing all", ", ".join(options)
        )
        return list(options)
    return kept


def note_html(preset: CoursePreset) -> str:
    """One line under Calculation Setup saying the lists are limited."""
    import html as _html

    from quantui import theme as _theme

    if not preset.active:
        return ""
    what = " and ".join(
        w
        for w, on in (("methods", preset.methods), ("basis sets", preset.basis_sets))
        if on
    )
    course = f" for {_html.escape(preset.name)}" if preset.name else ""
    return (
        f'<div style="font-size:12px;color:{_theme.css.TEXT_SECONDARY};margin:0 0 6px">'
        f"Course preset{course}: your instructor chose which {what} are "
        "offered.</div>"
    )


__all__ = [
    "ENV_BASIS_SETS",
    "ENV_METHODS",
    "ENV_PRESET_FILE",
    "CoursePreset",
    "limit",
    "load_course_preset",
    "note_html",
]
