"""
Issue tracking for QuantUI.

User-reported issues are stored in a local SQLite database alongside the
session event log.  Each issue captures a description and a snapshot of the
app state at the time of the report, making it possible to reconstruct the
sequence of events leading up to a problem.

Database location
-----------------
``<log_dir>/issues.db``  where ``<log_dir>`` is the same directory used by
``calc_log`` (``~/.quantui/logs`` by default, or ``$QUANTUI_LOG_DIR``).

Instructor collection (DEC-035 item 8)
--------------------------------------
When ``$QUANTUI_ISSUE_DIR`` names a folder (a course deployment sets it, for
example on NCShare), every report is also written there as one JSON file,
so the instructor collects them in one place; the Report Issue dialog then
says "your instructor" sees it. Without it reports stay on this computer.

Public API
----------
``log_issue(description, context, session_id)``
    Save an issue and mirror it to the event log.

``get_issues(n)``
    Return the *n* most recent issues as a list of dicts.

``clear_issues()``
    Delete all issue records (drops and recreates the table).

``report_issue(description, context, session_id)``
    :func:`log_issue`, then a copy to the instructor's folder when set.
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator, Optional

logger = logging.getLogger(__name__)

_LOCK = threading.Lock()

# ---------------------------------------------------------------------------
# Path helpers (mirror calc_log so both use the same QUANTUI_LOG_DIR env var)
# ---------------------------------------------------------------------------


def _log_dir() -> Path:
    env = os.environ.get("QUANTUI_LOG_DIR")
    return Path(env) if env else Path.home() / ".quantui" / "logs"


def _db_path() -> Path:
    return _log_dir() / "issues.db"


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------

_CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS issues (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp    TEXT    NOT NULL,
    description  TEXT    NOT NULL,
    session_id   TEXT,
    context_json TEXT
);
"""


@contextmanager
def _connect(path: Path) -> Iterator[sqlite3.Connection]:
    """Open *path*, commit on success, and always CLOSE the connection.

    ``sqlite3.connect`` used as a context manager only commits/rolls back;
    it never closes, so every call leaked a connection (audit DATA-17).
    """
    conn = sqlite3.connect(str(path))
    try:
        with conn:
            yield conn
    finally:
        conn.close()


def _init_db() -> None:
    db = _db_path()
    db.parent.mkdir(parents=True, exist_ok=True)
    with _connect(db) as conn:
        conn.execute(_CREATE_TABLE)
        conn.commit()


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def log_issue(
    description: str,
    context: Optional[dict] = None,
    session_id: Optional[str] = None,
) -> int:
    """Save an issue report to SQLite and the event log.

    Args:
        description: Free-text description of the observed issue.
        context:     Optional snapshot dict (molecule, settings, last result,
                     recent events).  Stored as JSON in the DB.
        session_id:  Caller-supplied session identifier for cross-referencing
                     with the event log.

    Returns:
        The auto-incremented issue id.
    """
    _init_db()
    ts = datetime.now(timezone.utc).isoformat()
    ctx_json = json.dumps(context or {}, ensure_ascii=False)
    with _LOCK:
        with _connect(_db_path()) as conn:
            cursor = conn.execute(
                "INSERT INTO issues (timestamp, description, session_id, context_json)"
                " VALUES (?, ?, ?, ?)",
                (ts, description, session_id, ctx_json),
            )
            conn.commit()
            issue_id: int = cursor.lastrowid  # type: ignore[assignment]

    # Mirror to the sequential event log so issues appear in context
    try:
        from quantui import calc_log as _clog

        _clog.log_event(
            "issue_filed",
            description[:200],
            issue_id=issue_id,
            session_id=session_id,
        )
    except Exception:
        # The issue is already stored in SQLite; only the event-log mirror is lost.
        logger.debug("issue_filed event not written", exc_info=True)

    return issue_id


def get_issues(n: int = 50) -> list[dict]:
    """Return the *n* most recent issues, newest first.

    Args:
        n: Maximum number of issues to return.

    Returns:
        List of dicts with keys: ``id``, ``timestamp``, ``description``,
        ``session_id``, ``context``.
    """
    db = _db_path()
    if not db.exists():
        return []
    with _connect(db) as conn:
        rows = conn.execute(
            "SELECT id, timestamp, description, session_id, context_json"
            " FROM issues ORDER BY id DESC LIMIT ?",
            (n,),
        ).fetchall()
    return [
        {
            "id": row[0],
            "timestamp": row[1],
            "description": row[2],
            "session_id": row[3],
            "context": json.loads(row[4] or "{}"),
        }
        for row in rows
    ]


# ---------------------------------------------------------------------------
# Instructor collection (DEC-035 item 8)
# ---------------------------------------------------------------------------

#: Folder where a course deployment collects reports (one JSON file each).
ISSUE_DIR_ENV = "QUANTUI_ISSUE_DIR"

#: Who sees a report: the instructor (collection folder set), nobody else
#: yet on an NCShare-style cluster session without one, or this computer.
AUDIENCE_INSTRUCTOR = "instructor"
AUDIENCE_CLUSTER_LOCAL = "cluster-local"
AUDIENCE_LOCAL = "local"


def instructor_issue_dir() -> Optional[Path]:
    """The instructor's collection folder from ``$QUANTUI_ISSUE_DIR``, or None."""
    raw = os.environ.get(ISSUE_DIR_ENV, "").strip()
    return Path(raw).expanduser() if raw else None


def issue_audience() -> str:
    """Who will see a report filed now (see the ``AUDIENCE_*`` constants)."""
    if instructor_issue_dir() is not None:
        return AUDIENCE_INSTRUCTOR
    try:
        from quantui.app_launcher import is_hpc_jupyterlab_session

        if is_hpc_jupyterlab_session():
            return AUDIENCE_CLUSTER_LOCAL
    except ImportError:
        pass
    return AUDIENCE_LOCAL


def _reporter() -> str:
    """The login name, made safe for a file name ("unknown" if unavailable)."""
    import getpass
    import re

    try:
        name = getpass.getuser()
    except (KeyError, OSError):  # no passwd entry / no login name
        name = "unknown"
    return re.sub(r"[^A-Za-z0-9._-]", "_", name)[:40] or "unknown"


@dataclass(frozen=True)
class IssueReceipt:
    """What :func:`report_issue` did with a report."""

    issue_id: int
    #: The file written to the instructor's folder, or None.
    sent_to: Optional[Path] = None
    #: Why sending to the instructor's folder failed, or None.
    send_error: Optional[str] = None


def report_issue(
    description: str,
    context: Optional[dict] = None,
    session_id: Optional[str] = None,
) -> IssueReceipt:
    """Save a report locally and, when configured, send it to the instructor.

    The local save (:func:`log_issue`) always happens first. With
    ``$QUANTUI_ISSUE_DIR`` set, the report is also written to that folder as
    ``<UTC time>-<login>-<id>.json``; a failure there is returned (not
    raised), since the report is already saved on this computer.
    """
    issue_id = log_issue(description, context=context, session_id=session_id)
    folder = instructor_issue_dir()
    if folder is None:
        return IssueReceipt(issue_id)
    now = datetime.now(timezone.utc)
    user = _reporter()
    payload = {
        "issue_id": issue_id,
        "timestamp": now.isoformat(),
        "user": user,
        "host": os.uname().nodename if hasattr(os, "uname") else "",
        "session_id": session_id,
        "description": description,
        "context": context or {},
    }
    dest = folder / f"{now:%Y%m%dT%H%M%SZ}-{user}-{issue_id}.json"
    try:
        folder.mkdir(parents=True, exist_ok=True)
        dest.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, default=str),
            encoding="utf-8",
        )
    except OSError as exc:
        return IssueReceipt(issue_id, send_error=f"{type(exc).__name__}: {exc}")
    return IssueReceipt(issue_id, sent_to=dest)


def clear_issues() -> None:
    """Delete all issue records from the database.

    Drops and recreates the ``issues`` table.  The database file itself is
    kept so the path remains stable.
    """
    db = _db_path()
    if not db.exists():
        return
    with _LOCK:
        with _connect(db) as conn:
            conn.execute("DROP TABLE IF EXISTS issues")
            conn.execute(_CREATE_TABLE)
            conn.commit()
