"""A scrolling list of checkboxes with the ``SelectMultiple`` interface.

Compare used a ``SelectMultiple`` list box, which needs Ctrl/Shift-click to
pick more than one row — not obvious to students. This keeps
the attributes the app reads and writes (``options`` as ``(label, value)``
pairs, ``value`` as a tuple of the checked values) so callers are unchanged.
"""

from __future__ import annotations

import html
from typing import Any, Callable, List, Optional, Sequence, Tuple

import ipywidgets as widgets


class CheckList(widgets.VBox):
    """Checkboxes for ``(label, value)`` options; empty values are notes."""

    def __init__(
        self,
        options: Sequence[Tuple[str, Any]] = (),
        *,
        safe_cb: Optional[Callable[[Callable], Callable]] = None,
        **kwargs: Any,
    ) -> None:
        kwargs.setdefault(
            "layout",
            widgets.Layout(max_height="260px", overflow_y="auto", width="100%"),
        )
        super().__init__(**kwargs)
        self._options: List[Tuple[str, Any]] = []
        self._boxes: List[Tuple[widgets.Checkbox, Any]] = []
        self._listeners: List[Callable[[], None]] = []
        # The app's exception-logging wrapper for the checkbox observers
        # (an exception in a raw .observe handler vanishes in Voilà).
        self._safe_cb = safe_cb or (lambda f: f)
        self.options = list(options)

    def on_change(self, callback: Callable[[], None]) -> None:
        """Call *callback* (no arguments) whenever a box is ticked or unticked."""
        self._listeners.append(callback)

    def _fire(self, _change: Any = None) -> None:
        for cb in list(self._listeners):
            cb()

    @property
    def options(self) -> List[Tuple[str, Any]]:
        return list(self._options)

    @options.setter
    def options(self, options: Sequence[Tuple[str, Any]]) -> None:
        self._options = [(str(lbl), val) for lbl, val in options]
        rows: List[Any] = []
        self._boxes = []
        for label, value in self._options:
            if value in ("", None):
                rows.append(widgets.HTML(f"<i>{html.escape(label)}</i>"))
                continue
            box = widgets.Checkbox(
                value=False,
                description=label,
                indent=False,
                layout=widgets.Layout(width="auto", margin="0"),
            )
            box.observe(self._safe_cb(self._fire), names="value")
            self._boxes.append((box, value))
            rows.append(box)
        self.children = tuple(rows)
        self._fire()

    @property
    def value(self) -> Tuple[Any, ...]:
        return tuple(v for box, v in self._boxes if box.value)

    @value.setter
    def value(self, values: Sequence[Any]) -> None:
        wanted = set(values or ())
        for box, v in self._boxes:
            box.value = v in wanted
