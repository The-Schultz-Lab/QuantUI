"""Export helpers used by QuantUIApp."""

from __future__ import annotations

import html as _html
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from . import theme as _theme
from .config import SUPPORTED_METHODS
from .downloads import offer_download, saved_with_download_html
from .results_storage import _safe_name

logger = logging.getLogger(__name__)


def general_figures_dir() -> Path:
    """Folder for viewer/plot PNGs that are not tied to a calculation run."""
    dest = Path.home() / ".quantui" / "figures"
    dest.mkdir(parents=True, exist_ok=True)
    return dest


def export_destination(
    app: Any,
    category: str,
    *name_parts: str,
    suffix: str,
    general_if_no_result: bool = False,
    timestamp: bool = False,
) -> Path:
    """The one place that decides where a new export lands and what it's
    called.

    Before this, each exporter picked its own destination and built its own
    filename inline (``on_export_xyz`` / ``on_export_mol`` / ``on_export_pdb``
    below all repeat the same three-line pattern), so "where did it save?"
    had a different answer depending on which button was pressed. New
    exporters should call this instead of repeating that pattern; the three
    existing structure exporters are left as-is deliberately — they already
    work, and retrofitting working export paths carries real regression risk
    for no user-facing benefit. This is about not repeating the inconsistency
    as the export surface grows.

    Every part of ``name_parts`` is sanitised (:func:`_safe_name`) and joined
    with underscores, so a caller passes meaningful pieces (formula, a
    geometry label, ...) instead of building a filename by hand.

    Files land next to the calculation's own results (``app._last_result_dir``)
    so everything about one run stays in one folder. Unlike the existing
    exporters (which fall back to the current working directory when no
    result folder exists yet), this raises — silently writing outside the
    result folder is a worse default for anything added from here on.

    Args:
        app: the running QuantUIApp (only ``_last_result_dir`` is read).
        category: a short, human-readable export kind, used only in the
            error message (e.g. ``"reorg geometry"``).
        *name_parts: filename-stem pieces, sanitised and joined with ``"_"``.
        suffix: file extension including the leading dot (e.g. ``".xyz"``).

    Returns:
        The full destination path (parent directory already exists, since it
        is always an existing result directory).

    Raises:
        ValueError: no result directory is available yet.
    """
    result_dir = getattr(app, "_last_result_dir", None)
    using_general = result_dir is None or not isinstance(result_dir, Path)
    if using_general:
        if general_if_no_result:
            dest_dir = general_figures_dir()
        else:
            raise ValueError(
                f"No result folder yet — run a calculation before exporting {category}."
            )
    elif isinstance(result_dir, Path):
        dest_dir = result_dir
    else:
        raise ValueError(
            f"No result folder yet — run a calculation before exporting {category}."
        )
    parts = list(name_parts)
    if timestamp and using_general:
        parts.append(datetime.now().strftime("%Y-%m-%d_%H-%M-%S-%f"))
    stem = "_".join(_safe_name(str(p)) for p in parts if p)
    return dest_dir / f"{stem}{suffix}"


def on_export(app: Any, btn: Any) -> None:
    """Export a standalone Python calculation script."""
    if app._molecule is None:
        app.export_status.value = "Load a molecule first."
        return
    # The script is always a PySCF script. Say so when the app is set to
    # another engine, and refuse a method PySCF does not have (GFN2-xTB)
    # with a reason instead of a "method not supported" error.
    engine_name = getattr(app, "_alt_engine_name", None)
    if engine_name and app.method_dd.value not in SUPPORTED_METHODS:
        app.export_status.value = (
            f"Export Script writes a PySCF script, and {app.method_dd.value} "
            f"is a {engine_name} method. Switch the engine to PySCF in "
            "System Settings to export a script."
        )
        return
    try:
        from quantui import PySCFCalculation

        calc = PySCFCalculation(
            app._molecule,
            method=app.method_dd.value,
            basis=app.basis_dd.value,
        )
        # The basis set is embedded verbatim in
        # the filename (e.g. "6-31G*.py"), and "*" is invalid in a Windows
        # filename — this export silently failed there. _safe_name (already
        # used by results_storage for the same purpose) replaces anything
        # that isn't alphanumeric/underscore/hyphen with "x".
        fname = (
            f"{_safe_name(app._molecule.get_formula())}"
            f"_{_safe_name(app.method_dd.value)}_{_safe_name(app.basis_dd.value)}.py"
        )
        # Next to the result files of the run on this molecule; otherwise the
        # working directory. Not ``_last_result_dir``, which follows the last
        # result viewed (History included) and so could put this molecule's
        # script into an unrelated result's folder (audit UI-5).
        dest = _structure_export_dest(app, fname)
        # Follow the calc type, solvent and density fitting the
        # app would use, instead of always a gas-phase single point.
        from quantui.app_runflow import _CALC_TYPE_KEYS
        from quantui.calculator import SCRIPT_FULL_CALC_TYPES

        ct_label = app.calc_type_dd.value
        calc_type = _CALC_TYPE_KEYS.get(ct_label, "single_point")
        solvent = app.solvent_dd.value if app.solvent_cb.value else None
        settings = getattr(app, "_user_settings", None)
        density_fit = bool(
            getattr(getattr(settings, "compute", None), "density_fit", False)
        )
        nstates_w = getattr(app, "nstates_si", None)
        calc.generate_calculation_script(
            dest,
            calc_type=calc_type,
            solvent=solvent,
            density_fit=density_fit,
            nstates=int(nstates_w.value) if nstates_w is not None else 10,
        )
        status = f"Saved: {dest}"
        if engine_name:
            status += (
                f" — a PySCF script; the app is set to run {engine_name}, so "
                "its numbers can differ slightly from a run here."
            )
        if calc_type not in SCRIPT_FULL_CALC_TYPES:
            status += (
                f" — the script runs the SCF at this geometry only, not the "
                f"{ct_label} workflow."
            )
        app.export_status.value = status
        offer_download(app, dest)
    except Exception as exc:
        logger.warning("Calculation script export failed", exc_info=True)
        app.export_status.value = f"Error: {exc}"


def on_export_gaussian(app: Any, btn: Any) -> None:
    """Export the current setup as a Gaussian-format input file (``.gjf``).

    Same inputs as Export Script: the Calculate-tab method, basis,
    calculation type, solvent, TD-DFT state count and "optimize first" box.
    The geometry is the optimized one when the last run optimized this
    molecule, else the loaded structure.
    """
    if app._molecule is None:
        app.export_status.value = "Load a molecule first."
        return
    from quantui.gaussian_input import (
        GaussianExportError,
        gaussian_filename,
        gaussian_input_for_molecule,
    )

    try:
        from quantui.app_runflow import _CALC_TYPE_KEYS
        from quantui.backends.batch_input import SOLVENT_CALC_TYPES
        from quantui.optimizer import OptimizationResult

        method = app.method_dd.value
        basis = app.basis_dd.value
        calc_type = _CALC_TYPE_KEYS.get(app.calc_type_dd.value, "single_point")
        result = _current_run_result(app)
        from_opt = isinstance(result, OptimizationResult)
        mol = result.molecule if from_opt else app._molecule
        solvent = (
            app.solvent_dd.value
            if app.solvent_cb.value and calc_type in SOLVENT_CALC_TYPES
            else None
        )
        # The "optimize before this calc" box only counts while it is shown
        # (it is hidden, and its value ignored, for Opt/TS/IRC/Reorg).
        preopt = getattr(app, "_freq_preopt_cb", None)
        opt_first = bool(
            preopt is not None
            and preopt.value
            and getattr(preopt.layout, "display", "") != "none"
        )
        nstates_w = getattr(app, "nstates_si", None)
        gi = gaussian_input_for_molecule(
            mol,
            method=method,
            basis=basis,
            calc_type=calc_type,
            solvent=solvent,
            nstates=int(nstates_w.value) if nstates_w is not None else 10,
            opt_first=opt_first,
        )
        dest = _structure_export_dest(
            app, gaussian_filename(mol.get_formula(), method, basis)
        )
        dest.write_text(gi.text, encoding="utf-8")
        status = f"Saved: {dest}"
        if from_opt:
            status += " (optimized geometry from the last run)"
        if gi.notes:
            status += " — " + " ".join(gi.notes)
        app.export_status.value = status
        offer_download(app, dest)
    except GaussianExportError as exc:
        app.export_status.value = f"Not exported: {exc}"
    except Exception as exc:
        logger.warning("Gaussian-format export failed: %s", exc)
        app.export_status.value = f"Error: {exc}"


def history_export_gaussian(
    app: Any, data: dict, result_dir: Path, status_html: Any
) -> None:
    """Offer a saved History result as a ``.gjf`` input download.

    Built in memory (``text_download_link_html``): nothing is written into
    the result folder, so it also works in read-only viewer mode.
    """
    import html as _h

    from .downloads import text_download_link_html
    from .gaussian_input import (
        GaussianExportError,
        gaussian_filename,
        gaussian_input_for_saved_result,
    )

    try:
        mol = app._mol_from_result_dir(result_dir, data)
        if mol is None:
            status_html.value = (
                f'<span style="color:{_theme.css.TEXT_FAINT}">This result has no '
                "saved geometry to export.</span>"
            )
            return
        gi = gaussian_input_for_saved_result(data, mol)
        fname = gaussian_filename(
            mol.get_formula(), str(data.get("method", "")), str(data.get("basis", ""))
        )
        link = text_download_link_html(gi.text, fname)
        notes = "".join(
            f'<div style="color:{_theme.css.TEXT_SECONDARY};font-size:12px">'
            f"{_h.escape(n)}</div>"
            for n in gi.notes
        )
        status_html.value = link + notes
    except GaussianExportError as exc:
        status_html.value = _theme.status_html(
            "warning", f"Not exported: {_h.escape(str(exc))}"
        )
    except Exception as exc:  # noqa: BLE001 — an export must not break History
        logger.warning("Gaussian-format export from History failed: %s", exc)
        status_html.value = _theme.status_html("error", f"Error: {_h.escape(str(exc))}")


def on_export_xyz(app: Any, btn: Any) -> None:
    """Export molecule geometry to an XYZ file.

    Provenance: the comment line carries charge and
    multiplicity alongside method/basis, matching
    :func:`on_export_reorg_geometries`'s format — before this fix the two
    XYZ exporters disagreed (reorg had charge/multiplicity, this one didn't),
    and charge/multiplicity is exactly the kind of thing unrecoverable from a
    bare geometry once it's been handed off.
    """
    if app._molecule is None:
        app.struct_export_status.value = "Load a molecule first."
        return
    try:
        mol, method, basis = export_molecule_and_label(app)
        fname = f"{_safe_name(mol.get_formula())}_{_safe_name(method)}_{_safe_name(basis)}.xyz"
        xyz_body = mol.to_xyz_string()
        comment = (
            f"{mol.get_formula()}  charge={mol.charge} multiplicity={mol.multiplicity}  "
            f"{method}/{basis}"
        )
        full_xyz = f"{len(mol.atoms)}\n{comment}\n{xyz_body}\n"
        dest = _structure_export_dest(app, fname)
        dest.write_text(full_xyz, encoding="utf-8")
        app.struct_export_status.value = f"Saved: {dest}"
        offer_download(app, dest)
    except Exception as exc:
        logger.warning("Structure export failed", exc_info=True)
        app.struct_export_status.value = f"Error: {exc}"


def on_export_mol(app: Any, btn: Any) -> None:
    """Export molecule geometry to a MOL file via RDKit."""
    if app._molecule is None:
        app.struct_export_status.value = "Load a molecule first."
        return
    try:
        from rdkit import Chem

        mol, method, basis = export_molecule_and_label(app)
        fname = f"{_safe_name(mol.get_formula())}_{_safe_name(method)}_{_safe_name(basis)}.mol"
        rdmol = molecule_to_rdkit(mol)
        if rdmol is None:
            app.struct_export_status.value = "RDKit could not parse the structure."
            return
        mol_block = Chem.MolToMolBlock(rdmol)
        dest = _structure_export_dest(app, fname)
        dest.write_text(mol_block, encoding="utf-8")
        app.struct_export_status.value = _saved_status(dest, rdmol)
        offer_download(app, dest)
    except Exception as exc:
        logger.warning("Structure export failed", exc_info=True)
        app.struct_export_status.value = f"Error: {exc}"


def on_export_pdb(app: Any, btn: Any) -> None:
    """Export molecule geometry to a PDB file via RDKit."""
    if app._molecule is None:
        app.struct_export_status.value = "Load a molecule first."
        return
    try:
        from rdkit import Chem

        mol, method, basis = export_molecule_and_label(app)
        fname = f"{_safe_name(mol.get_formula())}_{_safe_name(method)}_{_safe_name(basis)}.pdb"
        rdmol = molecule_to_rdkit(mol)
        if rdmol is None:
            app.struct_export_status.value = "RDKit could not parse the structure."
            return
        pdb_block = Chem.MolToPDBBlock(rdmol)
        dest = _structure_export_dest(app, fname)
        dest.write_text(pdb_block, encoding="utf-8")
        app.struct_export_status.value = _saved_status(dest, rdmol)
        offer_download(app, dest)
    except Exception as exc:
        logger.warning("Structure export failed", exc_info=True)
        app.struct_export_status.value = f"Error: {exc}"


def on_export_reorg_geometries(app: Any, btn: Any) -> None:
    """Export every retained reorg-energy geometry as its own XYZ file.

    ``app._reorg_geometries`` (built by ``reorg_geometries()``) is already
    deduplicated to the DISTINCT geometries behind a run — R_neutral once,
    plus one R_ion per channel — so this writes exactly that many files, not
    one per energy. Each file is named for what it holds:
    ``<formula>_R_neutral_<method>_<basis>.xyz`` /
    ``<formula>_R_hole_<method>_<basis>.xyz`` rather than three files all
    called ``geometry.xyz``.

    Provenance: each file's comment line carries the charge,
    multiplicity, method/basis, and which of the four λ energies were
    evaluated on that geometry (``note`` — already computed by
    ``reorg_geometries()`` for the viewer, reused here rather than
    recomputed) — the whole point of a free-text XYZ comment line, and
    otherwise unrecoverable from the file six months later.
    """
    status = getattr(app, "_reorg_export_status", None)

    def _set_status(msg: str) -> None:
        if status is not None:
            status.value = msg

    geoms = getattr(app, "_reorg_geometries", None)
    if not geoms:
        _set_status("No geometries to export yet.")
        return

    from quantui.molecule import Molecule

    method, basis = displayed_level(app)
    saved: list[str] = []
    try:
        for g in geoms:
            # "R_neutral — optimized neutral" -> "R_neutral"
            tag = g["label"].split(" — ")[0]
            mol = Molecule(
                atoms=list(g["atoms"]),
                coordinates=[list(c) for c in g["coordinates"]],
                charge=int(g.get("charge", 0)),
                multiplicity=int(g.get("multiplicity", 1)),
            )
            dest = export_destination(
                app,
                "reorg geometry",
                mol.get_formula(),
                tag,
                method,
                basis,
                suffix=".xyz",
            )
            comment = (
                f"{tag}  charge={mol.charge} multiplicity={mol.multiplicity}  "
                f"{method}/{basis}  {g.get('note', '')}"
            )
            full_xyz = f"{len(mol.atoms)}\n{comment}\n{mol.to_xyz_string()}\n"
            dest.write_text(full_xyz, encoding="utf-8")
            saved.append(dest.name)
    except Exception as exc:
        logger.warning("Reorganization geometry export failed", exc_info=True)
        _set_status(f"Error: {_html.escape(str(exc))}")  # HTML widget (APP-12)
        return
    _set_status(f"Saved {len(saved)} file(s): " + ", ".join(saved))


def _current_run_result(app: Any) -> Any:
    """The last run's result, if it was computed for the active molecule.

    ``_last_result`` outlives a molecule load: optimise A, load B, and an
    export used to write A's geometry (or B's geometry under A's method and
    basis). The run records which loaded molecule it started from; any load
    or structure edit replaces that object (audit APP-8 / UI-5).
    """
    result = getattr(app, "_last_result", None)
    if result is None:
        return None
    if getattr(app, "_last_result_molecule", None) is not app._molecule:
        return None
    return result


def _structure_export_dest(app: Any, fname: str) -> Path:
    """Where a structure export goes: the folder of the run that produced
    the exported result, else the working directory.

    Not ``_last_result_dir``: that follows the last result *viewed*, so a
    History view used to send the export into an unrelated result's folder
    (and its bundle zip).
    """
    run_dir = getattr(app, "_last_result_run_dir", None)
    if _current_run_result(app) is not None and isinstance(run_dir, Path):
        return run_dir / fname
    return Path(fname)


def displayed_level(app: Any) -> tuple[str, str]:
    """(method, basis) of the result shown in the Analysis panels.

    Provenance for exports of what is on display: after a History load the
    setup dropdowns describe the *next* run, not the result being exported
    (audit UI-14). Falls back to the dropdowns before any result is shown.
    """
    level = getattr(app, "_displayed_level", None)
    if isinstance(level, tuple) and len(level) == 2 and level[0]:
        return str(level[0]), str(level[1])
    return (
        str(getattr(getattr(app, "method_dd", None), "value", "") or ""),
        str(getattr(getattr(app, "basis_dd", None), "value", "") or ""),
    )


def export_molecule_and_label(app: Any) -> tuple[Any, str, str]:
    """Return (molecule, method, basis) for structure export.

    For geometry optimization results, returns the final optimized geometry.
    Falls back to the currently loaded molecule for all other calculation types.
    The last run's result is used only while its molecule is still the loaded
    one; otherwise method/basis come from the current setup.
    """
    from quantui.optimizer import OptimizationResult

    result = _current_run_result(app)
    if isinstance(result, OptimizationResult):
        mol = result.molecule
    else:
        assert app._molecule is not None
        mol = app._molecule
    method = (
        getattr(result, "method", app.method_dd.value)
        if result is not None
        else app.method_dd.value
    )
    basis = (
        getattr(result, "basis", app.basis_dd.value)
        if result is not None
        else app.basis_dd.value
    )
    return mol, method, basis


# Data URIs from 3Dmol's pngURI(). Anchored and length-bounded: this value
# arrives from the browser, and while it is the user's own page rather than an
# untrusted party, decoding whatever lands in a widget traitlet without
# checking its shape is not a habit worth having.
_PNG_URI_PREFIX = "data:image/png;base64,"
_MAX_PNG_BYTES = 64 * 1024 * 1024


def _requested_dpi(app: Any) -> int:
    try:
        return int(getattr(app._iso_png_dpi, "value", 300))
    except Exception:  # noqa: BLE001 — a missing widget must not stop a save
        return 300


def _with_dpi(
    raw: bytes, dpi: Optional[int], *, metadata: Optional[dict[str, str]] = None
) -> bytes:
    """Stamp *dpi* into the PNG's pHYs chunk, and optionally provenance
    into ``tEXt`` chunks — one re-encode for both, since
    Pillow does both in the same ``save()`` call. *dpi* of ``None`` skips the
    pHYs stamp and writes metadata only — for exporters that intentionally
    don't offer a DPI setting (e.g. the reorg-geometry PNG, which deliberately
    doesn't inherit the isosurface panel's DPI control).

    ⚠️ This sets the PRINT size, not the pixel count. The capture is whatever
    the canvas holds, and re-encoding cannot invent detail — at 300 dpi a
    760 px image simply declares itself 2.5 inches wide. That is what makes a
    figure land at the right physical size in Word or LaTeX instead of being
    scaled by hand, which is the actual complaint DPI settings answer.

    *metadata*, if given, becomes one ``tEXt`` chunk per key — method, basis,
    grid resolution, whatever the caller has. A PNG has no comment-line
    equivalent to an XYZ or cube file, so this is the export's only chance to
    carry that context; without it a figure someone emailed you a year later
    is orphaned from what produced it, same argument as the cube export's
    comment header.
    Read back with ``PIL.Image.open(path).text``.

    Pillow is already a dependency (via matplotlib). If anything goes wrong the
    original bytes are returned: a PNG without the metadata is a mild loss, a
    failed export is not.
    """
    try:
        import io

        from PIL import Image
        from PIL.PngImagePlugin import PngInfo

        with Image.open(io.BytesIO(raw)) as im:
            im.load()
            buf = io.BytesIO()
            pnginfo = None
            if metadata:
                pnginfo = PngInfo()
                for key, value in metadata.items():
                    if value:
                        pnginfo.add_text(key, str(value))
            save_kwargs: dict[str, Any] = {"format": "PNG", "pnginfo": pnginfo}
            if dpi is not None:
                save_kwargs["dpi"] = (dpi, dpi)
            # RGBA is preserved, so a transparent capture stays transparent.
            im.save(buf, **save_kwargs)
            return buf.getvalue()
    except Exception as exc:  # noqa: BLE001
        logger.warning("could not finalize PNG (dpi=%s): %s", dpi, exc)
        return raw


def on_orb_png_captured(app: Any, change: dict) -> None:
    """Write a PNG captured from the live isosurface viewer.

    Fires when the viewer's Save-PNG button writes a data URI into the hidden
    inbox Textarea. The image is whatever the user is actually looking at,
    camera included — which is the entire reason capture happens client-side
    rather than by re-rendering server-side.

    The inbox is cleared afterwards so saving the same view twice re-triggers
    the traitlet (an unchanged value would not fire ``observe``).
    """
    import base64
    import binascii

    uri = (change or {}).get("new") or ""
    if not uri:
        return

    def _fail(msg: str) -> None:
        app._iso_export_status.value = _theme.status_html("error", _html.escape(msg))
        # Clear even on failure, or a retry of the identical capture is silent.
        _clear_inbox(app)

    def _clear_inbox(a: Any) -> None:
        box = getattr(a, "_orb_png_inbox", None)
        if box is not None and box.value:
            box.value = ""

    if not uri.startswith(_PNG_URI_PREFIX):
        logger.warning("PNG capture: unexpected data URI prefix")
        _fail("Capture failed (unexpected image format).")
        return
    if len(uri) > _MAX_PNG_BYTES:
        _fail("Capture failed (image too large).")
        return

    result_dir = getattr(app, "_last_result_dir", None)
    if result_dir is None or not isinstance(result_dir, Path):
        _fail("No result folder available.")
        return

    try:
        raw = base64.b64decode(uri[len(_PNG_URI_PREFIX) :], validate=True)
    except (binascii.Error, ValueError) as exc:
        logger.warning("PNG capture: could not decode payload: %s", exc)
        _fail("Capture failed (corrupt image data).")
        return

    # Filename: the user's, falling back to the orbital label. Sanitised
    # either way — this builds a filesystem path, and a name typed into a text
    # box is exactly where a stray "../" or "/" arrives.
    # str() rather than trusting the attribute: this runs against real widgets
    # in the app but also against partially-built ones, and a non-string here
    # would turn a successful capture into a traceback on the .strip() below.
    typed = getattr(getattr(app, "_iso_png_name", None), "value", "")
    typed = typed.strip() if isinstance(typed, str) else ""
    label = typed or getattr(app, "_last_cube_orbital", None) or "orbital"
    label = str(label)
    if label.lower().endswith(".png"):
        label = label[:-4]
    safe = "".join(c if c.isalnum() or c in "-_+ " else "_" for c in str(label))
    safe = safe.strip() or "orbital"
    dest = Path(result_dir) / f"{safe}.png"

    # Provenance: best-effort from
    # the live UI state, same caveat as the cube path — not re-verified
    # against what actually produced the captured image (e.g. after a
    # History replay). The resolution key is read directly from the dropdown
    # here rather than reverse-mapped from a grid size, since this call site
    # has the preset name itself.
    metadata = {
        "Software": "QuantUI",
        "Orbital": label,
        "Method": displayed_level(app)[0],
        "Basis": displayed_level(app)[1],
        "Isosurface resolution": str(
            getattr(getattr(app, "_iso_resolution_dd", None), "value", "") or ""
        ),
    }
    raw = _with_dpi(raw, _requested_dpi(app), metadata=metadata)
    try:
        dest.write_bytes(raw)
    except OSError as exc:
        logger.warning("PNG capture: could not write %s: %s", dest, exc)
        _fail("Could not write the image (see log).")
        return

    logger.info("Saved orbital PNG: %s (%d bytes)", dest, len(raw))
    app._iso_export_status.value = saved_with_download_html(dest)
    _clear_inbox(app)


def on_reorg_png_captured(app: Any, change: dict) -> None:
    """Write a PNG captured from the live reorg-geometry viewer.

    Same capture/decode/save shape as ``on_orb_png_captured``, fed by its own
    inbox (``_reorg_png_inbox`` / ``_REORG_PNG_INBOX_CLASS``) so a capture from
    this viewer is never mistaken for an isosurface capture. Filename/location
    goes through ``export_destination`` since this is a new exporter,
    not a retrofit of existing behaviour.

    Deliberately skips the isosurface panel's DPI-stamping/custom-name extras
    (``_iso_png_dpi`` / ``_iso_png_name``) — those are isosurface-panel
    controls, and wiring them in here would make an unrelated panel's PNG
    export depend on a setting the user set for a different viewer.
    """
    import base64
    import binascii

    uri = (change or {}).get("new") or ""
    if not uri:
        return

    geom_tag = "geometry"
    if "\n" in uri:
        uri, geom_tag = uri.split("\n", 1)
        geom_tag = (geom_tag or "geometry").strip() or "geometry"

    status = getattr(app, "_reorg_export_status", None)

    def _fail(msg: str) -> None:
        if status is not None:
            status.value = _theme.status_html("error", _html.escape(msg))
        _clear_inbox(app)

    def _clear_inbox(a: Any) -> None:
        box = getattr(a, "_reorg_png_inbox", None)
        if box is not None and box.value:
            box.value = ""

    if not uri.startswith(_PNG_URI_PREFIX):
        logger.warning("reorg PNG capture: unexpected data URI prefix")
        _fail("Capture failed (unexpected image format).")
        return
    if len(uri) > _MAX_PNG_BYTES:
        _fail("Capture failed (image too large).")
        return

    try:
        raw = base64.b64decode(uri[len(_PNG_URI_PREFIX) :], validate=True)
    except (binascii.Error, ValueError) as exc:
        logger.warning("reorg PNG capture: could not decode payload: %s", exc)
        _fail("Capture failed (corrupt image data).")
        return

    mol = getattr(app, "_molecule", None)
    formula = mol.get_formula() if mol is not None else "molecule"
    method, basis = displayed_level(app)

    try:
        dest = export_destination(
            app, "reorg geometry PNG", formula, geom_tag, method, basis, suffix=".png"
        )
    except ValueError as exc:
        _fail(str(exc))
        return

    # Provenance — metadata only, no DPI stamp (see
    # _with_dpi's docstring for why this exporter skips DPI intentionally).
    raw = _with_dpi(
        raw,
        None,
        metadata={"Software": "QuantUI", "Method": method, "Basis": basis},
    )
    try:
        dest.write_bytes(raw)
    except OSError as exc:
        logger.warning("reorg PNG capture: could not write %s: %s", dest, exc)
        _fail("Could not write the image (see log).")
        return

    logger.info("Saved reorg geometry PNG: %s (%d bytes)", dest, len(raw))
    if status is not None:
        status.value = saved_with_download_html(dest)
    _clear_inbox(app)


def on_vib_png_captured(app: Any, change: dict) -> None:
    """Write a PNG captured from the live vibrational single-viewer.

    Same capture/decode/save shape as ``on_reorg_png_captured``, fed by its
    own inbox (``_vib_png_inbox`` / ``_VIB_PNG_INBOX_CLASS``). Only the
    single-persistent-viewer (py3Dmol) path renders the Save-PNG button — see
    ``build_vib_viewer_html`` — so this never fires from the legacy per-mode
    plotlymol3d fallback, which has no equivalent capture bridge.
    """
    import base64
    import binascii

    uri = (change or {}).get("new") or ""
    if not uri:
        return

    status = getattr(app, "_vib_png_status", None)

    def _fail(msg: str) -> None:
        if status is not None:
            status.value = _theme.status_html("error", _html.escape(msg))
        _clear_inbox(app)

    def _clear_inbox(a: Any) -> None:
        box = getattr(a, "_vib_png_inbox", None)
        if box is not None and box.value:
            box.value = ""

    if not uri.startswith(_PNG_URI_PREFIX):
        logger.warning("vib PNG capture: unexpected data URI prefix")
        _fail("Capture failed (unexpected image format).")
        return
    if len(uri) > _MAX_PNG_BYTES:
        _fail("Capture failed (image too large).")
        return

    try:
        raw = base64.b64decode(uri[len(_PNG_URI_PREFIX) :], validate=True)
    except (binascii.Error, ValueError) as exc:
        logger.warning("vib PNG capture: could not decode payload: %s", exc)
        _fail("Capture failed (corrupt image data).")
        return

    mol = getattr(app, "_last_vib_molecule", None)
    formula = mol.get_formula() if mol is not None else "molecule"

    mode_label = "mode"
    freq_cm1: str = ""
    raw_mode = getattr(getattr(app, "vib_mode_dd", None), "value", None)
    try:
        if raw_mode is None:
            raise TypeError("no mode selected")
        mode_number = int(raw_mode)
        mode_label = f"mode{mode_number}"
        freq_result = getattr(app, "_last_vib_freq_result", None)
        freqs = getattr(freq_result, "frequencies_cm1", None) if freq_result else None
        if freqs and 0 < mode_number <= len(freqs):
            freq_cm1 = f"{freqs[mode_number - 1]:.1f}"
    except (TypeError, ValueError):
        pass  # no mode selected yet — fall back to the generic "mode" label

    method, basis = displayed_level(app)

    try:
        dest = export_destination(
            app, "vibrational mode PNG", formula, mode_label, suffix=".png"
        )
    except ValueError as exc:
        _fail(str(exc))
        return

    # Provenance — same argument as the reorg/trajectory
    # exporters: cheap now, unrecoverable once the file has left the machine.
    metadata = {"Software": "QuantUI", "Method": method, "Basis": basis}
    if freq_cm1:
        metadata["Frequency (cm-1)"] = freq_cm1
    raw = _with_dpi(raw, None, metadata=metadata)
    try:
        dest.write_bytes(raw)
    except OSError as exc:
        logger.warning("vib PNG capture: could not write %s: %s", dest, exc)
        _fail("Could not write the image (see log).")
        return

    logger.info("Saved vibrational mode PNG: %s (%d bytes)", dest, len(raw))
    if status is not None:
        status.value = saved_with_download_html(dest)
    _clear_inbox(app)


def _on_mol_png_captured(
    app: Any,
    change: dict,
    *,
    inbox_attr: str,
    status_attr: str,
    molecule: Any,
    slot_label: str,
) -> None:
    """Shared implementation for the molecule (top) viewer's three Save-PNG
    buttons — Calculate-tab preview, Results-tab viewer,
    Analysis-tab viewer. These are the same underlying viewer
    (``visualization_py3dmol.render_molecule_html``) rendered into three
    independent output slots, not three different viewers, so one shared
    implementation parameterized by which slot fired beats three near-copies
    of ``on_reorg_png_captured``'s shape.

    Each slot has its own persistent inbox/status attribute (never shared —
    see the class-name comment on ``_MOL_*_PNG_INBOX_CLASS`` in
    ``app_builders.py`` for why) and its own ``slot_label`` so a capture from
    two slots showing the same molecule doesn't overwrite the same filename.
    ``molecule`` is resolved by the caller at fire time (``app._molecule``
    for Calculate/Results, ``app._analysis_displayed_molecule`` for
    Analysis) since the Analysis-tab viewer can show a different molecule
    than the one currently loaded on the Calculate tab (e.g. after a History
    replay).
    """
    import base64
    import binascii

    uri = (change or {}).get("new") or ""
    if not uri:
        return

    status = getattr(app, status_attr, None)

    def _fail(msg: str) -> None:
        if status is not None:
            status.value = _theme.status_html("error", _html.escape(msg))
        _clear_inbox(app)

    def _clear_inbox(a: Any) -> None:
        box = getattr(a, inbox_attr, None)
        if box is not None and box.value:
            box.value = ""

    if not uri.startswith(_PNG_URI_PREFIX):
        logger.warning(
            "molecule PNG capture (%s): unexpected data URI prefix", slot_label
        )
        _fail("Capture failed (unexpected image format).")
        return
    if len(uri) > _MAX_PNG_BYTES:
        _fail("Capture failed (image too large).")
        return

    try:
        raw = base64.b64decode(uri[len(_PNG_URI_PREFIX) :], validate=True)
    except (binascii.Error, ValueError) as exc:
        logger.warning(
            "molecule PNG capture (%s): could not decode payload: %s", slot_label, exc
        )
        _fail("Capture failed (corrupt image data).")
        return

    formula = molecule.get_formula() if molecule is not None else "molecule"
    # The Analysis viewer shows the displayed result; the Calculate/Results
    # previews show the loaded molecule, described by the current setup.
    if slot_label == "analysis":
        method, basis = displayed_level(app)
    else:
        method = str(getattr(getattr(app, "method_dd", None), "value", "") or "")
        basis = str(getattr(getattr(app, "basis_dd", None), "value", "") or "")

    try:
        dest = export_destination(
            app,
            "molecule PNG",
            formula,
            slot_label,
            suffix=".png",
            general_if_no_result=True,
            timestamp=True,
        )
    except ValueError as exc:
        _fail(str(exc))
        return

    # Provenance — same argument as every other exporter
    # in this module: cheap now, unrecoverable once the file has left the
    # machine.
    raw = _with_dpi(
        raw,
        None,
        metadata={"Software": "QuantUI", "Method": method, "Basis": basis},
    )
    try:
        dest.write_bytes(raw)
    except OSError as exc:
        logger.warning(
            "molecule PNG capture (%s): could not write %s: %s", slot_label, dest, exc
        )
        _fail("Could not write the image (see log).")
        return

    logger.info("Saved molecule PNG (%s): %s (%d bytes)", slot_label, dest, len(raw))
    if status is not None:
        status.value = saved_with_download_html(dest)
    _clear_inbox(app)


def on_mol_calc_png_captured(app: Any, change: dict) -> None:
    """Save-PNG button on the Calculate-tab molecule preview."""
    _on_mol_png_captured(
        app,
        change,
        inbox_attr="_mol_calc_png_inbox",
        status_attr="_mol_calc_png_status",
        molecule=getattr(app, "_molecule", None),
        slot_label="calc",
    )


def on_mol_results_png_captured(app: Any, change: dict) -> None:
    """Save-PNG button on the Results-tab molecule viewer."""
    _on_mol_png_captured(
        app,
        change,
        inbox_attr="_mol_results_png_inbox",
        status_attr="_mol_results_png_status",
        molecule=getattr(app, "_molecule", None),
        slot_label="results",
    )


def on_mol_analysis_png_captured(app: Any, change: dict) -> None:
    """Save-PNG button on the Analysis-tab molecule viewer.

    Uses ``_analysis_displayed_molecule``, not ``_molecule`` — the Analysis
    tab can show a molecule from a History replay that differs from whatever
    is currently loaded on the Calculate tab.
    """
    _on_mol_png_captured(
        app,
        change,
        inbox_attr="_mol_analysis_png_inbox",
        status_attr="_mol_analysis_png_status",
        molecule=getattr(app, "_analysis_displayed_molecule", None),
        slot_label="analysis",
    )


def on_traj_png_captured(
    app: Any, change: dict, *, formula: str = "", status: Any = None
) -> None:
    """Write a PNG captured from the live trajectory viewer.

    Same capture/decode/save shape as ``on_reorg_png_captured``, but the
    trajectory panel's widgets (unlike the isosurface/reorg accordions) are
    rebuilt fresh on every render rather than constructed once in
    ``app_builders``, so there is no persistent ``app._traj_png_inbox`` /
    ``app._traj_export_status`` to look up: the inbox to clear and the status
    label to update are passed in directly by the caller
    (``app_visualization.show_opt_trajectory``), which is the one place that
    still holds a reference to this render's widgets. Clearing reads the
    firing widget straight off ``change["owner"]`` for the same reason.
    """
    import base64
    import binascii

    uri = (change or {}).get("new") or ""
    if not uri:
        return

    inbox = (change or {}).get("owner")

    def _fail(msg: str) -> None:
        if status is not None:
            status.value = _theme.status_html("error", _html.escape(msg))
        _clear_inbox()

    def _clear_inbox() -> None:
        if inbox is None:
            return
        if getattr(inbox, "value", ""):
            inbox.value = ""

    if not uri.startswith(_PNG_URI_PREFIX):
        logger.warning("trajectory PNG capture: unexpected data URI prefix")
        _fail("Capture failed (unexpected image format).")
        return
    if len(uri) > _MAX_PNG_BYTES:
        _fail("Capture failed (image too large).")
        return

    try:
        raw = base64.b64decode(uri[len(_PNG_URI_PREFIX) :], validate=True)
    except (binascii.Error, ValueError) as exc:
        logger.warning("trajectory PNG capture: could not decode payload: %s", exc)
        _fail("Capture failed (corrupt image data).")
        return

    formula = formula or "molecule"
    method, basis = displayed_level(app)

    try:
        dest = export_destination(
            app, "trajectory PNG", formula, "trajectory", suffix=".png"
        )
    except ValueError as exc:
        _fail(str(exc))
        return

    # Provenance — same argument as the reorg exporter:
    # cheap now, unrecoverable once the file has left the machine.
    raw = _with_dpi(
        raw,
        None,
        metadata={"Software": "QuantUI", "Method": method, "Basis": basis},
    )
    try:
        dest.write_bytes(raw)
    except OSError as exc:
        logger.warning("trajectory PNG capture: could not write %s: %s", dest, exc)
        _fail("Could not write the image (see log).")
        return

    logger.info("Saved trajectory PNG: %s (%d bytes)", dest, len(raw))
    if status is not None:
        status.value = saved_with_download_html(dest)
    _clear_inbox()


def on_iso_export_cube(app: Any, btn: Any) -> None:
    """Copy the last-generated cube file to the result folder.

    Reads ``app._last_cube_path`` (set by the isosurface render path in
    ``app_visualization.py``) and copies it to
    ``<result_dir>/<orbital_label>.cube`` so the user can hand a
    friendly-named cube to Avogadro / VMD / Multiwfn without scrolling
    through ``isosurfaces/<formula>_<orb>_<timestamp>.cube``.
    """
    from quantui.results_storage import export_cube

    src = getattr(app, "_last_cube_path", None)
    label = getattr(app, "_last_cube_orbital", None) or "orbital"
    result_dir = getattr(app, "_last_result_dir", None)
    if src is None or not isinstance(src, Path) or not src.exists():
        app._iso_export_status.value = _theme.status_html(
            "error", "Generate an isosurface first."
        )
        return
    if result_dir is None or not isinstance(result_dir, Path):
        app._iso_export_status.value = _theme.status_html(
            "error", "No result folder available."
        )
        return
    dest = export_cube(src, result_dir, orbital_label=label)
    if dest is None:
        app._iso_export_status.value = _theme.status_html(
            "error", "Cube export failed (see log)."
        )
        return
    saved = [dest.name]
    # An ESP map is two cubes: the density surface and the potential.
    esp = getattr(app, "_last_esp_cube_path", None)
    if isinstance(esp, Path) and esp.exists():
        esp_dest = export_cube(esp, result_dir, orbital_label=f"{label}_potential")
        if esp_dest is not None:
            saved.append(esp_dest.name)
    from .downloads import download_link_html

    app._iso_export_status.value = (
        f'<span style="color:#2a7">Saved: {", ".join(saved)}</span> '
        + " ".join(download_link_html(dest.parent / name) for name in saved)
    )


def on_export_bundle(app: Any, btn: Any) -> None:
    """Zip the entire result folder for sharing."""
    from quantui.results_storage import export_result_bundle

    result_dir = getattr(app, "_last_result_dir", None)
    if result_dir is None or not isinstance(result_dir, Path):
        app._export_bundle_status.value = "Run or load a calculation first."
        return
    out_path = export_result_bundle(result_dir)
    if out_path is None:
        app._export_bundle_status.value = "Bundle export failed (see log)."
        return
    app._export_bundle_status.value = f"Saved: {out_path}"
    offer_download(app, out_path)


_BOND_NOTE_PROP = "quantui_bond_note"


def _saved_status(dest: Any, rdmol: Any) -> str:
    """Status text for a saved MOL/PDB, with a warning if bonds were approximated."""
    status = f"Saved: {dest}"
    if rdmol.HasProp(_BOND_NOTE_PROP):
        status += f" (warning: {rdmol.GetProp(_BOND_NOTE_PROP)})"
    return status


def molecule_to_rdkit(mol: Any) -> Any:
    """Convert a Molecule to an RDKit Mol with inferred bonds (best-effort)."""
    try:
        from rdkit import Chem

        xyz_block = f"{len(mol.atoms)}\n{mol.get_formula()}\n{mol.to_xyz_string()}\n"
        rdmol = Chem.MolFromXYZBlock(xyz_block)
        if rdmol is None:
            return None
        if len(mol.atoms) < 2:
            return rdmol
        try:
            from rdkit.Chem import rdDetermineBonds

            rdDetermineBonds.DetermineBonds(rdmol, charge=mol.charge)
        except Exception:  # noqa: BLE001 — optional probe; reported via the note
            # Bond orders need a closed-shell Lewis structure (radicals,
            # metals and some ions fail). Fall back to connectivity only and
            # say so — the file used to be reported "Saved" with whatever
            # the failed call left behind (audit UI-14).
            rdmol = Chem.MolFromXYZBlock(xyz_block)
            note = "bond orders could not be determined; bonds written as single"
            try:
                from rdkit.Chem import rdDetermineBonds

                rdDetermineBonds.DetermineConnectivity(rdmol)
            except Exception:  # noqa: BLE001 — optional probe; reported via the note
                note = "bonds could not be determined; the file has atoms only"
            rdmol.SetProp(_BOND_NOTE_PROP, note)
        return rdmol
    except Exception:
        # Callers report "RDKit could not parse the structure"; keep the cause.
        logger.warning("RDKit conversion failed", exc_info=True)
        return None
