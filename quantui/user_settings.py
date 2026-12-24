"""
User preference persistence for QuantUI.

Settings are stored at ``~/.quantui/settings.json`` (override with the
``QUANTUI_SETTINGS_PATH`` environment variable for testing). The schema is
section-based for additive growth — new feature areas (theme, defaults,
etc.) add their own top-level sections without breaking existing readers.

Robustness rules
----------------
- **Atomic writes** — write to ``settings.json.tmp`` then rename, so a
  crash mid-write cannot corrupt the file.
- **Graceful fallback** — missing file, malformed JSON, unknown schema
  version, missing sections, or invalid field values all silently fall
  back to defaults with a single warning log. Startup never crashes on
  bad settings.
- **Additive-friendly** — new fields use defaults if absent in older
  saved files. Unknown fields are tolerated on read (no crash).
- **Schema versioning** — ``_schema_version`` is bumped only for breaking
  changes; additive changes keep the same version. Mismatched versions
  fall back to defaults.

Typical usage
-------------
>>> from quantui.user_settings import UserSettings
>>> settings = UserSettings.load()              # at app startup
>>> settings.viz.default_backend = "py3dmol"
>>> settings.save()                              # on settings change
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

_SCHEMA_VERSION = 1
_LOG = logging.getLogger(__name__)

# Valid values for VizSettings.default_backend. Kept in sync with
# quantui.viz_backend_router.VizPreference values; not imported here to keep
# this module zero-dependency for unit testing.
_VALID_VIZ_BACKENDS = ("auto", "py3dmol", "plotlymol")

# Vibrational animation playback rate. Clamped to a sensible range on load
# so a corrupt value can't produce a 0-ms or absurdly high interval.
_VIB_FPS_MIN = 1
_VIB_FPS_MAX = 120
_VIB_FPS_DEFAULT = 10

# Valid values for VizSettings.iso_resolution. Kept in sync with
# orbital_visualization.ISO_RESOLUTION_PRESETS; not imported, for the same
# zero-dependency reason as _VALID_VIZ_BACKENDS above.
_VALID_ISO_RESOLUTIONS = ("coarse", "medium", "fine", "very fine")

# Valid values for VizSettings.ir_axis: wavenumber direction of the IR plot.
_VALID_IR_AXES = ("descending", "ascending")

# Valid values for VizSettings.dipole_arrow: which end the dipole arrow's head
# points at. "physics" (− → +, the IUPAC dipole vector) or "chemistry" (the
# crossed arrow, + → −).
_VALID_DIPOLE_ARROWS = ("physics", "chemistry")

_VALID_EXECUTION_BACKENDS = ("local", "slurm")

_VALID_QUANTUM_ENGINES = ("auto", "pyscf", "pyfock", "psi4", "xtb")

_VALID_THEME_PALETTES = (
    "Warm",
    "Bright",
    "Dark",
    "Midnight",
    "Dark Blue",
    "Dark Maroon",
    "Hot Pink",
)

# Old palette names in saved settings → current names.
_PALETTE_RENAMES = {"Light": "Bright"}

# Default settings path. The QUANTUI_SETTINGS_PATH env var overrides for tests.
DEFAULT_SETTINGS_PATH = Path.home() / ".quantui" / "settings.json"


@dataclass
class VizSettings:
    """Visualization-related user preferences."""

    default_backend: str = "auto"  # one of _VALID_VIZ_BACKENDS
    vib_framerate_fps: int = _VIB_FPS_DEFAULT  # py3Dmol vib-animation fps
    # Orbital-isosurface cubegen grid. Named rather
    # than numeric so the meaning survives a change to the underlying grid
    # sizes, and so a settings file written by a future version with more
    # presets degrades to the default instead of a nonsense number.
    iso_resolution: str = "medium"  # one of _VALID_ISO_RESOLUTIONS
    # IR spectrum x-axis direction. "descending" (4000 → 400 cm⁻¹) is the
    # FTIR / textbook convention; "ascending" was QuantUI's original layout.
    ir_axis: str = "descending"  # one of _VALID_IR_AXES
    dipole_arrow: str = "physics"  # one of _VALID_DIPOLE_ARROWS


@dataclass
class ThemeSettings:
    """Visual theme preferences (preset palette selection)."""

    palette: str = "Warm"


@dataclass
class ComputeSettings:
    """Compute-related user preferences."""

    # Whether GPU offload may engage when a CUDA device is detected. Default on
    # — the historical behavior. Users on consumer cards (weak FP64, see
    # gpu_offload.is_low_fp64_device) may want this off, since offload can be
    # slower than a many-core CPU there. ``QUANTUI_DISABLE_GPU=1`` still wins
    # over this setting.
    gpu_enabled: bool = True

    # Whether to apply density fitting (resolution of the identity) on the SCF
    # path. Default **off**: DF is a targeted speedup (big for TD-DFT and larger
    # systems, roughly neutral or slightly slower for small single points), and
    # a teaching tool should not silently approximate integrals. See
    # quantui.density_fitting; per-calc-type defaults are set only once the
    # size crossover is measured.
    density_fit: bool = False

    # Where calculations run: in the Jupyter kernel (local) or via SLURM batch
    # (cluster). SLURM is only offered in the UI when ``sbatch`` is available.
    execution_backend: str = "local"

    # Where SLURM job folders are created. Empty means the
    # default ``~/.quantui/staging``; clusters with small home quotas should
    # point this at scratch or a project directory. ``QUANTUI_STAGING_DIR``
    # in the environment overrides it when set.
    slurm_job_root: str = ""

    # Which quantum chemistry library evaluates integrals and runs SCF.
    # ``auto`` keeps PySCF when both engines are installed; native Windows with
    # only PyFock selects PyFock.
    quantum_engine: str = "auto"

    # Whether the IR-intensity finite-difference loop may fan displaced SCFs
    # out to parallel CPU workers (see quantui.freq_ir_workers). Default off.
    # ``QUANTUI_FREQ_PARALLEL`` in the environment overrides this when set.
    freq_parallel: bool = False


@dataclass
class UISettings:
    """App-shell layout preferences."""

    # Two-pane workspace: a persistent 3D viewer, view
    # toolbar and atom list beside the tabs. Off falls back to the single
    # column of tabs, with the viewer at the top of the Analysis tab.
    workspace_layout: bool = True

    # Menu bar (File / Calculate / View / Results / Help) under the app
    # header. Off hides it; the tabs work the same either way.
    menu_bar: bool = True


@dataclass
class NCShareSettings:
    """Where "Pull from NCShare" connects (History tab, ``quantui pull``).

    No keys or passphrases: the user's own ssh client and agent hold those.
    """

    uid: str = ""
    host: str = "login.ncshare.org"
    remote_path: str = "~/.quantui/results"
    skip_regenerable: bool = True


@dataclass
class UserSettings:
    """Root user settings container — section-based for additive growth."""

    viz: VizSettings = field(default_factory=VizSettings)
    theme: ThemeSettings = field(default_factory=ThemeSettings)
    compute: ComputeSettings = field(default_factory=ComputeSettings)
    ui: UISettings = field(default_factory=UISettings)
    ncshare: NCShareSettings = field(default_factory=NCShareSettings)

    @classmethod
    def load(cls, path: Path | None = None) -> UserSettings:
        """Load settings from disk, falling back to defaults on any failure.

        Missing file, malformed JSON, unknown schema version, malformed
        sections, and invalid field values all return the default
        ``UserSettings`` with one warning log per failure mode.
        """
        resolved = cls._resolve_path(path)
        if not resolved.exists():
            return cls()
        try:
            data = json.loads(resolved.read_text(encoding="utf-8"))
        except (OSError, ValueError, RecursionError) as exc:
            # ValueError covers JSONDecodeError AND UnicodeDecodeError
            # (non-UTF-8 bytes); RecursionError a pathologically nested
            # file. Any of them used to escape and crash app construction
            # (audit DATA-12).
            _LOG.warning(
                "Failed to read settings at %s (%s); using defaults",
                resolved,
                exc,
            )
            return cls()
        return cls._from_dict(data)

    @classmethod
    def _from_dict(cls, data: object) -> UserSettings:
        """Parse a deserialized JSON object into a UserSettings instance."""
        if not isinstance(data, dict):
            _LOG.warning(
                "Settings root is not a JSON object (got %s); using defaults",
                type(data).__name__,
            )
            return cls()

        version = data.get("_schema_version")
        if version != _SCHEMA_VERSION:
            _LOG.warning(
                "Settings schema version %r does not match current %r; "
                "using defaults",
                version,
                _SCHEMA_VERSION,
            )
            return cls()

        viz_section = data.get("viz", {})
        if not isinstance(viz_section, dict):
            _LOG.warning(
                "Settings 'viz' section is not an object (got %s); "
                "using viz defaults",
                type(viz_section).__name__,
            )
            viz_section = {}

        viz = VizSettings()
        candidate_backend = viz_section.get("default_backend", viz.default_backend)
        if (
            isinstance(candidate_backend, str)
            and candidate_backend in _VALID_VIZ_BACKENDS
        ):
            viz.default_backend = candidate_backend
        else:
            _LOG.warning(
                "Invalid viz.default_backend %r; using %r",
                candidate_backend,
                viz.default_backend,
            )

        candidate_fps = viz_section.get("vib_framerate_fps", viz.vib_framerate_fps)
        if (
            isinstance(candidate_fps, int)
            and not isinstance(candidate_fps, bool)
            and _VIB_FPS_MIN <= candidate_fps <= _VIB_FPS_MAX
        ):
            viz.vib_framerate_fps = candidate_fps
        else:
            _LOG.warning(
                "Invalid viz.vib_framerate_fps %r; using %r",
                candidate_fps,
                viz.vib_framerate_fps,
            )

        candidate_iso = viz_section.get("iso_resolution", viz.iso_resolution)
        if isinstance(candidate_iso, str) and candidate_iso in _VALID_ISO_RESOLUTIONS:
            viz.iso_resolution = candidate_iso
        else:
            _LOG.warning(
                "Invalid viz.iso_resolution %r; using %r",
                candidate_iso,
                viz.iso_resolution,
            )

        candidate_axis = viz_section.get("ir_axis", viz.ir_axis)
        if isinstance(candidate_axis, str) and candidate_axis in _VALID_IR_AXES:
            viz.ir_axis = candidate_axis
        else:
            _LOG.warning(
                "Invalid viz.ir_axis %r; using %r",
                candidate_axis,
                viz.ir_axis,
            )

        candidate_arrow = viz_section.get("dipole_arrow", viz.dipole_arrow)
        if isinstance(candidate_arrow, str) and candidate_arrow in _VALID_DIPOLE_ARROWS:
            viz.dipole_arrow = candidate_arrow
        else:
            _LOG.warning(
                "Invalid viz.dipole_arrow %r; using %r",
                candidate_arrow,
                viz.dipole_arrow,
            )

        compute_section = data.get("compute", {})
        if not isinstance(compute_section, dict):
            _LOG.warning(
                "Settings 'compute' section is not an object (got %s); "
                "using compute defaults",
                type(compute_section).__name__,
            )
            compute_section = {}

        theme_section = data.get("theme", {})
        if not isinstance(theme_section, dict):
            _LOG.warning(
                "Settings 'theme' section is not an object (got %s); "
                "using theme defaults",
                type(theme_section).__name__,
            )
            theme_section = {}

        theme = ThemeSettings()
        candidate_palette = theme_section.get("palette", theme.palette)
        # Palettes renamed in 0.14 ("Light" is now "Bright").
        if isinstance(candidate_palette, str):
            candidate_palette = _PALETTE_RENAMES.get(
                candidate_palette, candidate_palette
            )
        if (
            isinstance(candidate_palette, str)
            and candidate_palette in _VALID_THEME_PALETTES
        ):
            theme.palette = candidate_palette
        else:
            _LOG.warning(
                "Invalid theme.palette %r; using %r",
                candidate_palette,
                theme.palette,
            )

        compute = ComputeSettings()
        if "gpu_enabled" in compute_section:
            candidate_gpu = compute_section["gpu_enabled"]
            if isinstance(candidate_gpu, bool):
                compute.gpu_enabled = candidate_gpu
            else:
                _LOG.warning(
                    "Invalid compute.gpu_enabled %r; using %r",
                    candidate_gpu,
                    compute.gpu_enabled,
                )
        if "density_fit" in compute_section:
            candidate_df = compute_section["density_fit"]
            if isinstance(candidate_df, bool):
                compute.density_fit = candidate_df
            else:
                _LOG.warning(
                    "Invalid compute.density_fit %r; using %r",
                    candidate_df,
                    compute.density_fit,
                )
        if "execution_backend" in compute_section:
            candidate_backend = compute_section["execution_backend"]
            if (
                isinstance(candidate_backend, str)
                and candidate_backend in _VALID_EXECUTION_BACKENDS
            ):
                compute.execution_backend = candidate_backend
            else:
                _LOG.warning(
                    "Invalid compute.execution_backend %r; using %r",
                    candidate_backend,
                    compute.execution_backend,
                )
        if "slurm_job_root" in compute_section:
            candidate_root = compute_section["slurm_job_root"]
            if isinstance(candidate_root, str):
                compute.slurm_job_root = candidate_root.strip()
            else:
                _LOG.warning(
                    "Invalid compute.slurm_job_root %r; using %r",
                    candidate_root,
                    compute.slurm_job_root,
                )
        if "quantum_engine" in compute_section:
            candidate_engine = compute_section["quantum_engine"]
            if (
                isinstance(candidate_engine, str)
                and candidate_engine in _VALID_QUANTUM_ENGINES
            ):
                compute.quantum_engine = candidate_engine
            else:
                _LOG.warning(
                    "Invalid compute.quantum_engine %r; using %r",
                    candidate_engine,
                    compute.quantum_engine,
                )
        if "freq_parallel" in compute_section:
            candidate_fp = compute_section["freq_parallel"]
            if isinstance(candidate_fp, bool):
                compute.freq_parallel = candidate_fp
            else:
                _LOG.warning(
                    "Invalid compute.freq_parallel %r; using %r",
                    candidate_fp,
                    compute.freq_parallel,
                )

        ui_section = data.get("ui", {})
        if not isinstance(ui_section, dict):
            _LOG.warning(
                "Settings 'ui' section is not an object (got %s); " "using ui defaults",
                type(ui_section).__name__,
            )
            ui_section = {}
        ui = UISettings()
        if "workspace_layout" in ui_section:
            candidate_ws = ui_section["workspace_layout"]
            if isinstance(candidate_ws, bool):
                ui.workspace_layout = candidate_ws
            else:
                _LOG.warning(
                    "Invalid ui.workspace_layout %r; using %r",
                    candidate_ws,
                    ui.workspace_layout,
                )
        if "menu_bar" in ui_section:
            candidate_mb = ui_section["menu_bar"]
            if isinstance(candidate_mb, bool):
                ui.menu_bar = candidate_mb
            else:
                _LOG.warning(
                    "Invalid ui.menu_bar %r; using %r",
                    candidate_mb,
                    ui.menu_bar,
                )

        ncshare = NCShareSettings()
        nc_section = data.get("ncshare", {})
        if not isinstance(nc_section, dict):
            _LOG.warning("Settings 'ncshare' section is not an object; using defaults")
            nc_section = {}
        for key in ("uid", "host", "remote_path"):
            if key in nc_section:
                candidate = nc_section[key]
                if isinstance(candidate, str) and "\n" not in candidate:
                    value = candidate.strip()
                    if value or key == "uid":
                        setattr(ncshare, key, value)
                else:
                    _LOG.warning("Invalid ncshare.%s %r; using default", key, candidate)
        if "skip_regenerable" in nc_section:
            candidate_sr = nc_section["skip_regenerable"]
            if isinstance(candidate_sr, bool):
                ncshare.skip_regenerable = candidate_sr
            else:
                _LOG.warning(
                    "Invalid ncshare.skip_regenerable %r; using %r",
                    candidate_sr,
                    ncshare.skip_regenerable,
                )

        return cls(viz=viz, theme=theme, compute=compute, ui=ui, ncshare=ncshare)

    def to_dict(self) -> dict:
        """Serialize to a dict for JSON storage with the current schema version."""
        return {
            "_schema_version": _SCHEMA_VERSION,
            "viz": asdict(self.viz),
            "theme": asdict(self.theme),
            "compute": asdict(self.compute),
            "ui": asdict(self.ui),
            "ncshare": asdict(self.ncshare),
        }

    def save(self, path: Path | None = None) -> None:
        """Write settings to disk atomically (write to .tmp then rename).

        Does not raise on filesystem failure — logs a warning and continues.
        Callers should not assume the save succeeded on a hostile filesystem;
        the next load will fall back to defaults if the file is missing.
        """
        resolved = self._resolve_path(path)
        try:
            resolved.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            _LOG.warning(
                "Failed to create settings parent dir %s (%s); save aborted",
                resolved.parent,
                exc,
            )
            return

        payload = self._merge_unknown(self._read_existing(resolved), self.to_dict())
        tmp = resolved.with_suffix(resolved.suffix + ".tmp")
        try:
            tmp.write_text(
                json.dumps(payload, indent=2) + "\n",
                encoding="utf-8",
            )
            os.replace(tmp, resolved)
        except OSError as exc:
            _LOG.warning(
                "Failed to save settings to %s (%s)",
                resolved,
                exc,
            )
            try:
                if tmp.exists():
                    tmp.unlink()
            except OSError:
                pass

    @staticmethod
    def _read_existing(resolved: Path) -> dict:
        """Return the settings file's current JSON object, or ``{}``."""
        try:
            data = json.loads(resolved.read_text(encoding="utf-8"))
        except (OSError, ValueError, RecursionError):
            return {}
        return data if isinstance(data, dict) else {}

    @staticmethod
    def _merge_unknown(existing: dict, ours: dict) -> dict:
        """Carry sections/keys this version does not know into *ours*.

        A save used to rewrite the file from the three known sections only,
        erasing anything a newer QuantUI (or a hand edit) had added (audit
        DATA-12). Only a same-schema-version file is merged; known keys
        always take this instance's values.
        """
        if existing.get("_schema_version") != ours.get("_schema_version"):
            return ours
        merged = dict(existing)
        for key, value in ours.items():
            old = existing.get(key)
            if isinstance(value, dict) and isinstance(old, dict):
                merged[key] = {**old, **value}
            else:
                merged[key] = value
        return merged

    @classmethod
    def _resolve_path(cls, path: Path | None) -> Path:
        if path is not None:
            return Path(path)
        env_override = os.environ.get("QUANTUI_SETTINGS_PATH")
        if env_override:
            return Path(env_override)
        return DEFAULT_SETTINGS_PATH
