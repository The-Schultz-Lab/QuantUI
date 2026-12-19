"""Interactive XYZ input tab: atom table, cleanup preview, and text sync."""

from __future__ import annotations

import html
import logging
from typing import Any, List, Tuple

import ipywidgets as widgets

from quantui import theme as _theme
from quantui.molecule import ISOTOPE_NOTE, has_isotope_labels, parse_xyz_input
from quantui.utils import status_icon
from quantui.xyz_input import (
    format_xyz_body,
    load_molecule_from_xyz_text,
    propose_xyz_cleanup,
)

logger = logging.getLogger(__name__)

# Atom-table column widths, shared by the header and every row.
_SYM_W = "52px"
_COORD_W = "92px"


def build_xyz_interactive_widgets(app: Any, *, layout_fn: Any) -> None:
    """Create the atom-row builder and cleanup preview widgets on ``app``."""
    app._layout_fn = layout_fn
    app._xyz_table_rows = []

    # Header cells reuse the row's widths and gap so each title sits over its
    # column; the old &nbsp;-padded line drifted off Y and Z (audit D11).
    def _head(text: str, width: str) -> widgets.HTML:
        return widgets.HTML(
            f'<span style="font-size:12px;color:{_theme.css.TEXT_MUTED};'
            f'font-weight:600">{text}</span>',
            layout=layout_fn(width=width),
        )

    app.xyz_table_header = widgets.HBox(
        [
            _head("Element", _SYM_W),
            _head("X (Å)", _COORD_W),
            _head("Y (Å)", _COORD_W),
            _head("Z (Å)", _COORD_W),
        ],
        layout=layout_fn(gap="6px", margin="6px 0 0 0"),
    )
    app.xyz_table_box = widgets.VBox(
        layout=layout_fn(gap="4px", width="440px"),
    )
    # Says when the table does not show what the text above holds (UX-16).
    app.xyz_table_note = widgets.HTML(value="", layout=layout_fn(display="none"))
    app.xyz_add_atom_btn = widgets.Button(
        description="Add atom",
        icon="plus",
        layout=layout_fn(width="110px", height="28px"),
        tooltip="Add a blank row to the atom table",
    )
    app.xyz_fill_table_btn = widgets.Button(
        description="Fill table from text",
        icon="table",
        layout=layout_fn(width="160px", height="28px"),
        tooltip="Parse the textarea above into the atom table",
    )
    app.xyz_apply_table_btn = widgets.Button(
        description="Apply table to text",
        icon="pencil",
        layout=layout_fn(width="160px", height="28px"),
        tooltip="Write the atom table into the textarea above",
    )
    app.xyz_cleanup_btn = widgets.Button(
        description="Clean up coordinates",
        icon="magic",
        button_style="",
        layout=layout_fn(width="180px", height="28px"),
        tooltip="Propose a normalized version of the coordinate text",
    )
    app.xyz_cleanup_notes = widgets.HTML(value="")
    app.xyz_cleanup_preview = widgets.Textarea(
        disabled=True,
        tooltip="Cleaned-up coordinates (preview)",
        layout=layout_fn(width="440px", height="110px"),
    )
    app.xyz_cleanup_accept_btn = widgets.Button(
        description="Accept cleanup",
        icon="check",
        button_style="success",
        layout=layout_fn(width="150px", height="30px"),
    )
    app.xyz_cleanup_reject_btn = widgets.Button(
        description="Reject",
        icon="times",
        button_style="warning",
        layout=layout_fn(width="100px", height="30px"),
    )
    app.xyz_cleanup_preview_box = widgets.VBox(
        [
            widgets.HTML(
                f'<span style="font-size:13px;color:{_theme.css.TEXT_BODY}">'
                "Proposed cleanup</span>"
            ),
            app.xyz_cleanup_notes,
            app.xyz_cleanup_preview,
            widgets.HBox(
                [app.xyz_cleanup_accept_btn, app.xyz_cleanup_reject_btn],
                layout=layout_fn(gap="8px", margin="4px 0 0"),
            ),
        ],
        layout=layout_fn(gap="4px", margin="8px 0 0"),
    )
    app.xyz_cleanup_preview_box.layout.display = "none"

    _add_xyz_table_row(app, layout_fn, symbol="O", x=0.0, y=0.0, z=0.0)
    _add_xyz_table_row(app, layout_fn, symbol="H", x=0.757, y=0.587, z=0.0)
    _add_xyz_table_row(app, layout_fn, symbol="H", x=-0.757, y=0.587, z=0.0)


def _add_xyz_table_row(
    app: Any,
    layout_fn: Any,
    *,
    symbol: str = "H",
    x: float = 0.0,
    y: float = 0.0,
    z: float = 0.0,
) -> None:
    sym_w = widgets.Text(
        value=symbol,
        layout=layout_fn(width=_SYM_W),
        placeholder="H",
        # The column headings are separate text; tooltips name each field.
        tooltip="Element symbol",
    )
    x_w, y_w, z_w = (
        widgets.FloatText(
            value=v,
            layout=layout_fn(width=_COORD_W),
            step=0.01,
            tooltip=f"{axis} coordinate (Å)",
        )
        for axis, v in (("x", x), ("y", y), ("z", z))
    )
    remove_btn = widgets.Button(
        icon="trash",
        layout=layout_fn(width="36px", height="28px"),
        tooltip="Remove this atom row",
    )

    row_box = widgets.HBox(
        [sym_w, x_w, y_w, z_w, remove_btn],
        layout=layout_fn(gap="6px", align_items="center"),
    )
    row_data = (sym_w, x_w, y_w, z_w, remove_btn)
    app._xyz_table_rows.append(row_data)
    app.xyz_table_box.children = (*app.xyz_table_box.children, row_box)

    def _remove(_btn: Any, *, _row=row_data, _box=row_box) -> None:
        if _row in app._xyz_table_rows:
            app._xyz_table_rows.remove(_row)
        children = list(app.xyz_table_box.children)
        if _box in children:
            children.remove(_box)
            app.xyz_table_box.children = tuple(children)

    remove_btn.on_click(_remove)


# Bad lines listed under the XYZ box; the rest are summarised as "N more".
_MAX_LISTED_PROBLEMS = 8

# Above this many atoms "Load XYZ" does not rebuild the atom table (five
# widgets per row); the note says so and "Fill table from text" does it.
_AUTO_TABLE_MAX_ATOMS = 60

_STALE_CLASS = "quantui-xyz-stale"


def set_xyz_msg(app: Any, text: str, kind: str = "info") -> None:
    """Show *text* (plain, escaped here) under the XYZ buttons.

    ``kind="error"`` uses the error colour and an icon.
    """
    if not text:
        app.xyz_msg.value = ""
        return
    color = _theme.css.ACCENT_ERROR if kind == "error" else _theme.css.TEXT_BODY
    icon = status_icon("error") + " " if kind == "error" else ""
    app.xyz_msg.value = (
        f'<div style="font-size:13px;color:{color};white-space:pre-wrap;'
        f'word-break:break-word;margin:4px 0">{icon}{html.escape(text)}</div>'
    )


def xyz_error_html(text: str, exc: BaseException) -> str:
    """The parse error for *text*: every bad line, wrapped, in the error colour.

    Falls back to the parser's own message when the problem is not about
    individual lines (empty input, a multi-frame file).
    """
    from quantui.molecule import xyz_line_problems

    problems = xyz_line_problems(text)
    color = _theme.css.ACCENT_ERROR
    if not problems:
        return (
            f'<div style="font-size:13px;color:{color};white-space:pre-wrap;'
            f'word-break:break-word;margin:4px 0">{status_icon("error")} '
            f"{html.escape(str(exc))}</div>"
        )
    shown = problems[:_MAX_LISTED_PROBLEMS]
    more = len(problems) - len(shown)
    items = "".join(
        f'<li style="margin:1px 0">{html.escape(p)}</li>' for p in shown
    ) + (
        f'<li style="margin:1px 0;list-style:none">… and {more} more</li>'
        if more > 0
        else ""
    )
    n = len(problems)
    return (
        f'<div style="font-size:13px;color:{color};margin:4px 0;'
        f'word-break:break-word">{status_icon("error")} The coordinates could not be read '
        f"({n} problem{'s' if n != 1 else ''}):"
        f'<ul style="margin:2px 0 4px;padding-left:20px">{items}</ul>'
        f'<span style="color:{_theme.css.TEXT_SECONDARY}">'
        "Each line needs an element symbol and x, y, z in Å, for example:"
        f'</span><br><code style="color:{_theme.css.TEXT_BODY}">'
        "H  0.000  0.757  0.587</code></div>"
    )


def mark_table_stale(app: Any, reason: str) -> None:
    """Dim the atom table and say why it differs from the text above."""
    app.xyz_table_box.add_class(_STALE_CLASS)
    app.xyz_table_note.value = (
        f'<span style="font-size:12px;color:{_theme.css.TEXT_SECONDARY}">'
        f"{html.escape(reason)}</span>"
    )
    app.xyz_table_note.layout.display = ""


def mark_table_current(app: Any) -> None:
    app.xyz_table_box.remove_class(_STALE_CLASS)
    app.xyz_table_note.value = ""
    app.xyz_table_note.layout.display = "none"


def on_xyz_add_atom(app: Any, _btn: Any = None) -> None:
    _add_xyz_table_row(app, app._layout_fn)


def table_rows_to_atoms_coords(app: Any) -> Tuple[List[str], List[List[float]]]:
    atoms: List[str] = []
    coords: List[List[float]] = []
    for sym_w, x_w, y_w, z_w, _remove in app._xyz_table_rows:
        sym = sym_w.value.strip()
        if not sym:
            continue
        atoms.append(sym)
        coords.append([float(x_w.value), float(y_w.value), float(z_w.value)])
    if not atoms:
        raise ValueError("Add at least one atom with an element symbol.")
    return atoms, coords


def sync_textarea_from_table(app: Any) -> None:
    atoms, coords = table_rows_to_atoms_coords(app)
    app.xyz_area.value = format_xyz_body(atoms, coords)


def sync_table_from_textarea(app: Any, *, layout_fn: Any) -> None:
    atoms, coords = parse_xyz_input(app.xyz_area.value.strip())
    app.xyz_table_box.children = ()
    app._xyz_table_rows.clear()
    for sym, (x, y, z) in zip(atoms, coords):
        _add_xyz_table_row(app, layout_fn, symbol=sym, x=x, y=y, z=z)


def on_xyz_apply_table(app: Any, _btn: Any = None) -> None:
    try:
        sync_textarea_from_table(app)
        mark_table_current(app)
        set_xyz_msg(app, "Updated coordinate text from the atom table.")
    except ValueError as exc:  # a bad cell the student can fix
        set_xyz_msg(app, f"Table error: {exc}", "error")
    except Exception as exc:
        logger.warning("Atom table -> text sync failed", exc_info=True)
        set_xyz_msg(app, f"Table error: {exc}", "error")


def on_xyz_fill_table(app: Any, _btn: Any = None) -> None:
    text = app.xyz_area.value.strip()
    try:
        sync_table_from_textarea(app, layout_fn=app._layout_fn)
        mark_table_current(app)
        set_xyz_msg(app, "Filled atom table from coordinate text.")
    except Exception as exc:
        if not isinstance(exc, ValueError):  # ValueError: bad student input
            logger.warning("Text -> atom table sync failed", exc_info=True)
        app.xyz_msg.value = xyz_error_html(text, exc)
        mark_table_stale(
            app, "The atom table was not updated: the text above has errors."
        )


def on_xyz_cleanup(app: Any, _btn: Any = None) -> None:
    text = app.xyz_area.value.strip()
    if not text:
        set_xyz_msg(app, "Paste or enter coordinates before cleaning up.")
        return
    try:
        cleaned, notes = propose_xyz_cleanup(text)
    except Exception as exc:
        if not isinstance(exc, ValueError):  # ValueError: bad student input
            logger.warning("XYZ cleanup proposal failed", exc_info=True)
        set_xyz_msg(app, f"Cleanup error: {exc}", "error")
        return

    if cleaned.strip() == text.strip():
        set_xyz_msg(app, "Coordinates are already in standard format.")
        app.xyz_cleanup_preview_box.layout.display = "none"
        return

    note_html = "".join(f'<li style="margin:2px 0">{note}</li>' for note in notes)
    app.xyz_cleanup_notes.value = (
        f'<ul style="margin:4px 0 6px;padding-left:18px;'
        f'color:{_theme.css.TEXT_MUTED};font-size:12px">{note_html}</ul>'
    )
    app.xyz_cleanup_preview.value = cleaned
    app.xyz_cleanup_preview_box.layout.display = ""
    set_xyz_msg(app, "Review the proposed cleanup, then accept or reject.")


def on_xyz_cleanup_accept(app: Any, _btn: Any = None) -> None:
    app.xyz_area.value = app.xyz_cleanup_preview.value
    app.xyz_cleanup_preview_box.layout.display = "none"
    set_xyz_msg(app, "Accepted cleanup — coordinate text updated.")
    try:
        sync_table_from_textarea(app, layout_fn=app._layout_fn)
        mark_table_current(app)
    except ValueError:
        pass  # cleaned text still not parseable: the table keeps its rows
    except Exception:
        logger.warning("Atom table not refreshed after cleanup", exc_info=True)


def on_xyz_cleanup_reject(app: Any, _btn: Any = None) -> None:
    app.xyz_cleanup_preview_box.layout.display = "none"
    set_xyz_msg(app, "Cleanup rejected — original text unchanged.")


def on_load_xyz(app: Any, _btn: Any = None) -> None:
    """Load geometry from the textarea using calc-setup charge/multiplicity."""
    text = app.xyz_area.value.strip()
    if not text:
        set_xyz_msg(app, "Enter or paste coordinates first.")
        return
    try:
        mol, spin_note = load_molecule_from_xyz_text(
            text,
            charge=int(app.charge_si.value),
            multiplicity=int(app.mult_si.value),
        )
    except Exception as exc:
        if not isinstance(exc, ValueError):  # ValueError: bad student input
            logger.warning("Loading XYZ text failed", exc_info=True)
        app.xyz_msg.value = xyz_error_html(text, exc)
        mark_table_stale(
            app,
            "The atom table below was not updated: the text above has errors.",
        )
        return
    app._set_molecule(
        mol,
        "Loaded from XYZ input",
        sync_charge_mult=False,
    )
    if spin_note:
        msg = (
            f"Loaded {mol.get_formula()}. Note: {spin_note} "
            "Adjust charge or multiplicity in Calculation Setup before running."
        )
    else:
        msg = f"Loaded {mol.get_formula()} ({len(mol.atoms)} atoms)."
    if has_isotope_labels(text):
        msg += f" {ISOTOPE_NOTE}"
    set_xyz_msg(app, msg)
    # The table shows what was just loaded, not the previous structure.
    if len(mol.atoms) <= _AUTO_TABLE_MAX_ATOMS:
        try:
            sync_table_from_textarea(app, layout_fn=app._layout_fn)
            mark_table_current(app)
        except ValueError as exc:
            logger.debug("atom table sync after load failed: %s", exc)
    else:
        mark_table_stale(
            app,
            f"The atom table is not filled automatically for {len(mol.atoms)} "
            "atoms; press Fill table from text to edit them here.",
        )


def load_structure_bytes(app: Any, filename: str, content: bytes) -> str:
    """Load an uploaded/selected structure file into the app; return a message.

    Shared by the Upload File tab and the Files tab's "Load as molecule".
    Raises ``ValueError`` (student-readable) when the file cannot be read.
    """
    from quantui.structure_upload import read_uploaded_structure

    up = read_uploaded_structure(
        filename,
        content,
        charge=int(app.charge_si.value),
        multiplicity=int(app.mult_si.value),
    )
    mol = up.molecule
    app._set_molecule(
        mol,
        f"Loaded from file {filename}",
        sync_charge_mult=up.charge_mult_from_file,
    )
    notes = list(up.notes)
    try:
        from quantui.connectivity import describe_disconnection

        warn = describe_disconnection(mol.atoms, mol.coordinates)
        if warn:
            notes.append(warn)
    except Exception:  # noqa: BLE001 — the warning is advisory
        pass
    msg = (
        f"Loaded {mol.get_formula()} ({len(mol.atoms)} atoms, charge "
        f"{app._molecule.charge}, multiplicity {app._molecule.multiplicity})."
    )
    return html.escape(msg) + "".join(f"<br>• {html.escape(str(n))}" for n in notes)


def on_structure_upload(app: Any, change: Any = None) -> None:
    """FileUpload observer: read the chosen file and load it."""
    widget = app.structure_upload
    files = widget.value
    if not files:
        return
    item = files[0] if isinstance(files, (list, tuple)) else next(iter(files.values()))
    name = str(item.get("name", "upload"))
    content = bytes(item.get("content", b""))
    try:
        app.upload_msg.value = load_structure_bytes(app, name, content)
    except ValueError as exc:
        app.upload_msg.value = f'<span style="color:{_theme.css.ACCENT_ERROR}">⚠ {html.escape(str(exc))}</span>'
    finally:
        # Clear so choosing the same file again fires the observer again.
        try:
            widget.value = ()
        except Exception:  # noqa: BLE001
            pass
