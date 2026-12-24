"""History → "Move results between computers": zip export/import, NCShare pull.

Three controls in one closed accordion under the History picker:

* **Export results (.zip)** — on the machine that ran the calculations
  (usually NCShare): zips every result, or only those not exported before,
  with a download link and a copy in ``~/quantui-exports``.
* **Import results (.zip)** — on the laptop: unpacks the zip and merges it
  into the History folder (never overwrites; see ``results_merge``).
* **Pull from NCShare** — on the laptop, with an SSH key set up: fetches the
  results missing here straight from NCShare and merges them.

Viewer mode never shows this (it stays read-only); a browser (Pyodide) build
has no ssh, so it offers export/import only. Slow work runs off the kernel
thread and reports back through ``app._queue_main_thread_callback``.
"""

from __future__ import annotations

import html as _html
import logging
import sys
import threading
from typing import Any, Callable

import ipywidgets as widgets

from . import theme as _theme

logger = logging.getLogger(__name__)

IN_BROWSER = sys.platform == "emscripten"


def _in_background(app: Any, work: Callable[[], Any], on_done: Any, name: str) -> None:
    """Run *work()* on a thread, then ``on_done(value, error)`` on the kernel."""

    def _target() -> None:
        value: Any = None
        error: BaseException | None = None
        try:
            value = work()
        except Exception as exc:  # noqa: BLE001 — shown to the user
            error = exc
            logger.info("Results transfer %s failed: %s", name, exc)
        app._queue_main_thread_callback(on_done, value, error)

    try:
        threading.Thread(target=_target, daemon=True, name=name).start()
    except RuntimeError:
        _target()


def _status(widget: Any, text: str, *, error: bool = False, extra: str = "") -> None:
    color = _theme.css.ACCENT_ERROR if error else _theme.css.TEXT_SECONDARY
    widget.value = (
        f'<div style="font-size:12px;color:{color};margin:2px 0">'
        f"{_html.escape(text)}</div>{extra}"
    )


def _detail_html(lines: list[str]) -> str:
    if not lines:
        return ""
    items = "".join(f"<li>{_html.escape(ln)}</li>" for ln in lines[:20])
    more = f"<li>… and {len(lines) - 20} more</li>" if len(lines) > 20 else ""
    return (
        f'<ul style="font-size:12px;color:{_theme.css.TEXT_SECONDARY};'
        f'margin:2px 0 4px 16px;padding:0">{items}{more}</ul>'
    )


def _hint_html(hint: str) -> str:
    if not hint:
        return ""
    return (
        f'<div style="font-size:12px;color:{_theme.css.TEXT_BODY};margin:2px 0 4px">'
        f"{_html.escape(hint)}</div>"
    )


def _after_merge(app: Any, report: Any) -> None:
    if report is not None and report.n_new:
        try:
            app._refresh_results_browser()
        except Exception:  # noqa: BLE001 — refresh is best-effort
            logger.warning("History refresh after merge failed", exc_info=True)
        periodic = getattr(app, "_periodic", None)
        new = report.added + [dst for _src, dst in report.renamed]
        if periodic is not None and any("/" in n for n in new):
            try:
                periodic.refresh_previous()
            except Exception:  # noqa: BLE001
                logger.warning("Crystals refresh after merge failed", exc_info=True)


def build_transfer_section(app: Any, *, layout_fn: Any) -> Any:
    """Build the accordion; stores its widgets on *app* and returns it."""
    head = widgets.HTML(
        f'<p style="font-size:12px;color:{_theme.css.TEXT_SECONDARY};margin:0 0 6px">'
        "Bring results run on NCShare (or another computer) into this History. "
        "Nothing here is ever overwritten: a result that is already here is "
        "skipped, and a different one with the same name is kept as a second "
        "copy.</p>"
    )

    # ── Export ────────────────────────────────────────────────────────────
    app._xfer_new_only_cb = widgets.Checkbox(
        value=True,
        description="Only results not exported before",
        indent=False,
        layout=layout_fn(width="auto"),
    )
    app._xfer_export_skip_cb = widgets.Checkbox(
        value=False,
        description="Leave out isosurfaces and animation cache (rebuilt on demand)",
        indent=False,
        layout=layout_fn(width="auto"),
    )
    app._xfer_export_btn = widgets.Button(
        description="Export results (.zip)",
        icon="file-archive-o",
        tooltip="Zip the saved results here so you can move them to another computer",
        layout=layout_fn(width="190px", flex="0 0 auto"),
    )
    app._xfer_export_html = widgets.HTML("")
    app._xfer_export_btn.on_click(lambda _b: on_export(app))

    # ── Import ────────────────────────────────────────────────────────────
    app._xfer_upload = widgets.FileUpload(
        accept=".zip",
        multiple=False,
        description="Import results (.zip)",
        tooltip="Merge a results zip (from Export results) into this History",
        layout=layout_fn(width="190px", flex="0 0 auto"),
    )
    app._xfer_import_html = widgets.HTML("")
    app._xfer_upload.observe(
        app._safe_cb(lambda change: on_import_upload(app, change["new"])),
        names="value",
    )

    sections: list[Any] = [
        head,
        widgets.HTML('<b style="font-size:13px">On the computer with the results</b>'),
        widgets.HBox(
            [app._xfer_export_btn, app._xfer_new_only_cb],
            layout=layout_fn(align_items="center", gap="8px", flex_wrap="wrap"),
        ),
        app._xfer_export_skip_cb,
        app._xfer_export_html,
        widgets.HTML(
            '<b style="font-size:13px">On this computer</b>'
            f'<span style="font-size:12px;color:{_theme.css.TEXT_SECONDARY}"> '
            "— import a zip from Export results:</span>"
        ),
        app._xfer_upload,
        app._xfer_import_html,
    ]

    if not IN_BROWSER:
        sections += _build_pull_widgets(app, layout_fn=layout_fn)

    app._xfer_accordion = widgets.Accordion(
        children=[widgets.VBox(sections, layout=layout_fn(padding="4px", gap="4px"))],
        selected_index=None,
        layout=layout_fn(margin="8px 0 0"),
    )
    app._xfer_accordion.set_title(0, "Move results between computers (NCShare)")
    return app._xfer_accordion


def _build_pull_widgets(app: Any, *, layout_fn: Any) -> list[Any]:
    nc = app._user_settings.ncshare
    style = {"description_width": "120px"}
    app._xfer_uid_txt = widgets.Text(
        value=nc.uid,
        description="NCShare user ID:",
        placeholder="the name you log in with",
        style=style,
        layout=layout_fn(width="360px", max_width="100%"),
    )
    app._xfer_host_txt = widgets.Text(
        value=nc.host,
        description="Host:",
        style=style,
        layout=layout_fn(width="360px", max_width="100%"),
    )
    app._xfer_path_txt = widgets.Text(
        value=nc.remote_path,
        description="Results folder:",
        style=style,
        layout=layout_fn(width="360px", max_width="100%"),
    )
    app._xfer_pull_skip_cb = widgets.Checkbox(
        value=nc.skip_regenerable,
        description="Leave out isosurfaces and animation cache (faster)",
        indent=False,
        layout=layout_fn(width="auto"),
    )
    app._xfer_pull_btn = widgets.Button(
        description="Pull from NCShare",
        icon="cloud-download",
        button_style="primary",
        tooltip="Fetch the NCShare results missing here, using your SSH key",
        layout=layout_fn(width="190px", flex="0 0 auto"),
    )
    app._xfer_pull_html = widgets.HTML("")
    app._xfer_pull_btn.on_click(lambda _b: on_pull(app))
    return [
        widgets.HTML(
            '<b style="font-size:13px">Or pull straight from NCShare</b>'
            f'<span style="font-size:12px;color:{_theme.css.TEXT_SECONDARY}"> '
            "— needs an SSH key on your NCShare profile; no password is stored."
            "</span>"
        ),
        app._xfer_uid_txt,
        app._xfer_host_txt,
        app._xfer_path_txt,
        app._xfer_pull_skip_cb,
        app._xfer_pull_btn,
        app._xfer_pull_html,
    ]


# ── Callbacks ─────────────────────────────────────────────────────────────


def on_export(app: Any) -> None:
    from .results_merge import export_results_zip

    btn = app._xfer_export_btn
    btn.disabled = True
    _status(app._xfer_export_html, "Zipping results…")
    results_dir = app._get_results_dir()
    new_only = bool(app._xfer_new_only_cb.value)
    skip = bool(app._xfer_export_skip_cb.value)

    def _done(summary: Any, error: BaseException | None) -> None:
        btn.disabled = False
        if error is not None:
            _status(app._xfer_export_html, f"Export failed: {error}", error=True)
            return
        if summary.path is None:
            _status(app._xfer_export_html, summary.message, error=bool(summary.names))
            return
        from .downloads import download_link_html

        mb = summary.n_bytes / (1024 * 1024)
        _status(
            app._xfer_export_html,
            f"Exported {len(summary.names)} result(s), {mb:.1f} MB before "
            f"compression, to {summary.path}.",
            extra=download_link_html(summary.path),
        )

    _in_background(
        app,
        lambda: export_results_zip(
            results_dir, new_only=new_only, skip_regenerable=skip
        ),
        _done,
        "quantui-results-export",
    )


def on_import_upload(app: Any, value: Any) -> None:
    if not value:
        return
    import zipfile

    from .results_merge import import_results_zip

    item = value[0]
    name = item["name"]
    data = bytes(item["content"])
    _status(app._xfer_import_html, f"Importing {name}…")
    target = app._get_results_dir()

    def _done(report: Any, error: BaseException | None) -> None:
        try:
            app._xfer_upload.value = ()
        except Exception:  # noqa: BLE001 — older ipywidgets: leave it set
            pass
        if error is not None:
            msg = (
                f"{name} is not a zip file."
                if isinstance(error, zipfile.BadZipFile)
                else f"Could not import {name}: {error}"
            )
            _status(app._xfer_import_html, msg, error=True)
            return
        _status(
            app._xfer_import_html,
            f"{name}: {report.summary()}",
            extra=_detail_html(report.details()),
        )
        _after_merge(app, report)

    _in_background(
        app, lambda: import_results_zip(data, target), _done, "quantui-results-import"
    )


def _target_from_fields(app: Any) -> Any:
    from .ncshare_pull import DEFAULT_HOST, DEFAULT_REMOTE_PATH, NCShareTarget

    return NCShareTarget(
        uid=app._xfer_uid_txt.value.strip(),
        host=app._xfer_host_txt.value.strip() or DEFAULT_HOST,
        remote_path=app._xfer_path_txt.value.strip() or DEFAULT_REMOTE_PATH,
    )


def _remember_fields(app: Any, target: Any, skip: bool) -> None:
    nc = app._user_settings.ncshare
    if (nc.uid, nc.host, nc.remote_path, nc.skip_regenerable) == (
        target.uid,
        target.host,
        target.remote_path,
        skip,
    ):
        return
    nc.uid, nc.host, nc.remote_path = target.uid, target.host, target.remote_path
    nc.skip_regenerable = skip
    app._user_settings.save()


def on_pull(app: Any) -> None:
    from .ncshare_pull import PullError, pull_from_ncshare

    target = _target_from_fields(app)
    skip = bool(app._xfer_pull_skip_cb.value)
    try:
        target.validate()
    except PullError as exc:
        _status(app._xfer_pull_html, str(exc), error=True, extra=_hint_html(exc.hint))
        return
    _remember_fields(app, target, skip)
    btn = app._xfer_pull_btn
    btn.disabled = True
    _status(app._xfer_pull_html, f"Connecting to {target.host}…")
    local_dir = app._get_results_dir()

    def _progress(done: int, total: int, name: str) -> None:
        app._queue_main_thread_callback(
            _status, app._xfer_pull_html, f"Fetching {done} of {total}: {name}"
        )

    def _done(result: Any, error: BaseException | None) -> None:
        btn.disabled = False
        if error is not None:
            hint = getattr(error, "hint", "")
            _status(app._xfer_pull_html, str(error), error=True, extra=_hint_html(hint))
            return
        _status(
            app._xfer_pull_html,
            result.summary(),
            extra=_detail_html(result.report.details()),
        )
        _after_merge(app, result.report)

    _in_background(
        app,
        lambda: pull_from_ncshare(
            target, local_dir, skip_regenerable=skip, progress=_progress
        ),
        _done,
        "quantui-ncshare-pull",
    )
