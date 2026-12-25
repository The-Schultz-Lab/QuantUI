"""ncshare_pull — fetch saved results from NCShare over SSH and merge them.

Uses the user's own OpenSSH client (``ssh``, shipped with macOS, Linux and
Windows 10+), so QuantUI stores no keys or passphrases and needs no new
Python dependency. Every call runs with ``BatchMode=yes`` and a connect
timeout, so a missing key or an unknown host key fails at once with a
plain message instead of hanging on a prompt nobody can see.

Steps (:func:`pull_from_ncshare`):

1. ``ssh`` lists the remote result folders (those holding ``result.json``).
2. Names already in the local History folder are left out; only missing
   folders are fetched.
3. ``ssh … tar -cf - <names>`` streams them into a temp folder. Each tar
   member is checked before it is written: only regular files and folders,
   only under a requested result folder, no absolute or ``..`` paths.
4. :func:`quantui.results_merge.merge_results` merges the temp folder in.

Remote names must match the result-folder pattern and are ``shlex.quote``-d
before they reach the remote shell.
"""

from __future__ import annotations

import re
import shlex
import shutil
import subprocess
import tarfile
import tempfile
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Optional, Sequence

from .results_merge import (
    NESTED_RESULT_DIRS,
    REGENERABLE_DIRS,
    MergeReport,
    is_result_relname,
    merge_results,
    result_timestamp,
)
from .results_storage import _default_results_dir

DEFAULT_HOST = "login.ncshare.org"
DEFAULT_REMOTE_PATH = "~/.quantui/results"
CONNECT_TIMEOUT_S = 15
LIST_TIMEOUT_S = 90
#: Keep each remote ``tar`` command line well under ARG_MAX.
_MAX_ARGS_CHARS = 60_000

_UID_RE = re.compile(r"^[A-Za-z0-9._][A-Za-z0-9._-]{0,63}$")
_HOST_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9.-]{0,252}$")
_NO_DIR_TAG = "QUANTUI_NO_RESULTS_DIR"

ProgressFn = Callable[[int, int, str], None]


class PullError(Exception):
    """A pull failed. ``str(exc)`` says what happened; ``hint`` what to do."""

    def __init__(self, message: str, hint: str = "") -> None:
        super().__init__(message)
        self.hint = hint


@dataclass
class NCShareTarget:
    """Where to pull from. Nothing secret: keys stay with ssh / ssh-agent."""

    uid: str
    host: str = DEFAULT_HOST
    remote_path: str = DEFAULT_REMOTE_PATH

    def validate(self) -> None:
        """Raise :class:`PullError` for a value that is unsafe to pass on."""
        if not self.uid or not _UID_RE.match(self.uid):
            raise PullError(
                "Enter your NCShare user ID (letters, digits, '.', '_' or '-').",
                "It is the name you log in to NCShare with.",
            )
        if not _HOST_RE.match(self.host or ""):
            raise PullError(f"'{self.host}' is not a valid host name.")
        if not self.remote_path or any(c in self.remote_path for c in "\n\r\0"):
            raise PullError("Enter the results folder path on NCShare.")

    @property
    def destination(self) -> str:
        return f"{self.uid}@{self.host}"

    def ssh_test_command(self) -> str:
        """What to type in a terminal to check the connection by hand."""
        return f"ssh {self.destination}"


def remote_path_expr(path: str) -> str:
    """Quote *path* for a POSIX remote shell, keeping a leading ``~`` live."""
    path = path.strip()
    if path == "~":
        return '"$HOME"'
    if path.startswith("~/"):
        return '"$HOME"/' + shlex.quote(path[2:])
    return shlex.quote(path)


def ssh_command(
    target: NCShareTarget, remote_cmd: str, *, ssh: str = "ssh"
) -> list[str]:
    """The argv that runs *remote_cmd* on *target*, never prompting."""
    return [
        ssh,
        "-o",
        "BatchMode=yes",
        "-o",
        f"ConnectTimeout={CONNECT_TIMEOUT_S}",
        "-o",
        "ServerAliveInterval=15",
        "-o",
        "ServerAliveCountMax=4",
        "--",
        target.destination,
        remote_cmd,
    ]


def list_command(target: NCShareTarget) -> str:
    """Remote shell code printing one result folder per line (relative:
    ``<name>``, or ``crystals/<name>`` for crystal runs)."""
    p = remote_path_expr(target.remote_path)
    globs = " ".join(["*/"] + [f"{shlex.quote(sub)}/*/" for sub in NESTED_RESULT_DIRS])
    return (
        f"cd {p} 2>/dev/null || {{ echo {_NO_DIR_TAG} >&2; exit 3; }}; "
        f'for d in {globs}; do [ -f "${{d}}result.json" ] && '
        "printf '%s\\n' \"${d%/}\"; done; true"
    )


def tar_command(
    target: NCShareTarget, names: Sequence[str], *, skip_regenerable: bool
) -> str:
    """Remote shell code streaming *names* as one tar archive on stdout."""
    for name in names:
        if not is_result_relname(name):
            raise ValueError(f"Refusing unexpected remote folder name: {name!r}")
    excludes = ""
    if skip_regenerable:
        excludes = " ".join(
            f"--exclude={shlex.quote('*/' + d)}" for d in REGENERABLE_DIRS
        )
        excludes += " "
    quoted = " ".join(shlex.quote(n) for n in names)
    return (
        f"cd {remote_path_expr(target.remote_path)} && tar -cf - {excludes}-- {quoted}"
    )


def explain_ssh_failure(
    target: NCShareTarget, stderr: str, returncode: Optional[int] = None
) -> PullError:
    """Turn ssh's stderr into a plain :class:`PullError` with a next step."""
    text = stderr or ""
    low = text.lower()
    test = target.ssh_test_command()
    if _NO_DIR_TAG in text:
        return PullError(
            f"No results folder at {target.remote_path} on {target.host}.",
            "Check the path in the NCShare settings, or run one calculation "
            "on NCShare first.",
        )
    if "permission denied" in low and "publickey" in low:
        return PullError(
            f"{target.host} refused your SSH key.",
            "If your key has a passphrase, load it first with `ssh-add` "
            "(Windows: start the 'OpenSSH Authentication Agent' service). "
            "Check that its public key is uploaded to your NCShare profile, "
            f"then test in a terminal with `{test}`.",
        )
    if "host key verification failed" in low or "no matching host key" in low:
        return PullError(
            f"{target.host}'s host key is not known on this computer yet.",
            f"Run `{test}` once in a terminal and answer 'yes' to trust it.",
        )
    if "remote host identification has changed" in low:
        return PullError(
            f"{target.host}'s host key changed since you last connected.",
            "Ask NCShare support whether this is expected before going on.",
        )
    if "could not resolve hostname" in low or "name or service not known" in low:
        return PullError(
            f"Could not find the host {target.host}.",
            "Check the host name and your internet connection.",
        )
    if any(
        s in low
        for s in (
            "timed out",
            "connection refused",
            "network is unreachable",
            "no route to host",
            "connection closed",
            "connection reset",
        )
    ):
        return PullError(
            f"Could not reach {target.host}.",
            "Check your internet connection (and VPN, if your campus needs "
            f"one), then try `{test}` in a terminal.",
        )
    last = next((ln for ln in reversed(text.strip().splitlines()) if ln.strip()), "")
    code = f" (exit code {returncode})" if returncode is not None else ""
    return PullError(
        f"ssh to {target.host} failed{code}" + (f": {last}" if last else "."),
        f"Try `{test}` in a terminal to see the full message.",
    )


def _ssh_missing() -> PullError:
    return PullError(
        "No OpenSSH client (ssh) found on this computer.",
        "On Windows install 'OpenSSH Client' under Settings → Apps → "
        "Optional features; macOS and Linux include it.",
    )


def list_remote_results(
    target: NCShareTarget, *, run: Callable[..., Any] = subprocess.run
) -> list[str]:
    """Names of the result folders on NCShare (valid names only, sorted)."""
    target.validate()
    try:
        proc = run(
            ssh_command(target, list_command(target)),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=LIST_TIMEOUT_S,
        )
    except FileNotFoundError:
        raise _ssh_missing() from None
    except subprocess.TimeoutExpired:
        raise PullError(
            f"{target.host} did not answer within {LIST_TIMEOUT_S} s.",
            f"Try `{target.ssh_test_command()}` in a terminal.",
        ) from None
    if proc.returncode != 0:
        raise explain_ssh_failure(target, proc.stderr, proc.returncode)
    names = {ln.strip() for ln in (proc.stdout or "").splitlines()}
    return sorted(n for n in names if is_result_relname(n))


def plan_pull(
    remote_names: Sequence[str],
    local_dir: Path,
    *,
    since: Optional[datetime] = None,
) -> list[str]:
    """Remote names to fetch: not already in *local_dir*, newer than *since*."""
    out = []
    for name in remote_names:
        if (local_dir / name).exists():
            continue
        if since is not None:
            ts = result_timestamp(name.rsplit("/", 1)[-1])
            if ts is None or ts < since:
                continue
        out.append(name)
    return out


def _batches(names: Sequence[str]) -> list[list[str]]:
    batches: list[list[str]] = []
    cur: list[str] = []
    size = 0
    for n in names:
        if cur and size + len(n) + 3 > _MAX_ARGS_CHARS:
            batches.append(cur)
            cur, size = [], 0
        cur.append(n)
        size += len(n) + 3
    if cur:
        batches.append(cur)
    return batches


def _member_path(member: tarfile.TarInfo, allowed: set[str]) -> Optional[PurePosixPath]:
    """Relative path for a tar member, or ``None`` to skip it (raises if unsafe)."""
    raw = member.name
    if raw.startswith("/") or "\\" in raw or "\0" in raw:
        raise PullError(f"Refused an unsafe path in the NCShare archive: {raw!r}")
    path = PurePosixPath(raw)
    parts = [p for p in path.parts if p not in ("", ".")]
    if not parts or ".." in parts:
        raise PullError(f"Refused an unsafe path in the NCShare archive: {raw!r}")
    # On Windows a component such as "D:x" is drive-relative and would land
    # outside the destination when joined (and "x:y" names an NTFS stream).
    # No QuantUI result file has a colon in its name.
    if any(":" in p for p in parts):
        raise PullError(f"Refused an unsafe path in the NCShare archive: {raw!r}")
    if parts[0] in NESTED_RESULT_DIRS:
        if len(parts) == 1:
            return None  # the bare crystals/ entry: created as needed
        key = f"{parts[0]}/{parts[1]}"
    else:
        key = parts[0]
    if key not in allowed:
        raise PullError(f"NCShare sent a folder that was not asked for: {key!r}")
    if not (member.isfile() or member.isdir()):
        return None  # links, devices, fifos: never written
    return PurePosixPath(*parts)


def _result_key(rel: PurePosixPath) -> str:
    parts = rel.parts
    return f"{parts[0]}/{parts[1]}" if parts[0] in NESTED_RESULT_DIRS else parts[0]


def extract_tar_stream(
    fileobj: Any,
    dest: Path,
    allowed: set[str],
    *,
    on_folder: Optional[Callable[[str], None]] = None,
) -> None:
    """Write a streamed tar archive under *dest*, member by member, safely."""
    dest = Path(dest)
    seen: set[str] = set()
    with tarfile.open(fileobj=fileobj, mode="r|") as tf:
        for member in tf:
            rel = _member_path(member, allowed)
            if rel is None:
                continue
            top = _result_key(rel)
            if top not in seen:
                seen.add(top)
                if on_folder is not None:
                    on_folder(top)
            out = dest.joinpath(*rel.parts)
            if member.isdir():
                out.mkdir(parents=True, exist_ok=True)
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            src = tf.extractfile(member)
            if src is None:
                continue
            with open(out, "wb") as fh:
                shutil.copyfileobj(src, fh)


def fetch_results(
    target: NCShareTarget,
    names: Sequence[str],
    dest: Path,
    *,
    skip_regenerable: bool = False,
    progress: Optional[ProgressFn] = None,
    popen: Callable[..., Any] = subprocess.Popen,
) -> None:
    """Stream *names* from NCShare into *dest* (one ``ssh … tar`` per batch)."""
    target.validate()
    total = len(names)
    done = 0

    def _on_folder(name: str) -> None:
        nonlocal done
        done += 1
        if progress is not None:
            progress(done, total, name)

    for batch in _batches(names):
        cmd = ssh_command(
            target, tar_command(target, batch, skip_regenerable=skip_regenerable)
        )
        with tempfile.TemporaryFile() as err:
            try:
                proc = popen(
                    cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=err
                )
            except FileNotFoundError:
                raise _ssh_missing() from None
            try:
                extract_tar_stream(proc.stdout, dest, set(batch), on_folder=_on_folder)
            except tarfile.TarError as exc:
                proc.kill()
                proc.wait()
                err.seek(0)
                stderr = err.read().decode("utf-8", "replace")
                if stderr.strip():
                    raise explain_ssh_failure(target, stderr, proc.returncode) from exc
                raise PullError(
                    f"The download from {target.host} broke off: {exc}"
                ) from exc
            except BaseException:
                proc.kill()
                proc.wait()
                raise
            finally:
                if proc.stdout is not None:
                    proc.stdout.close()
            rc = proc.wait()
            if rc != 0:
                err.seek(0)
                raise explain_ssh_failure(
                    target, err.read().decode("utf-8", "replace"), rc
                )


@dataclass
class PullResult:
    """Outcome of :func:`pull_from_ncshare`."""

    remote_count: int
    fetched: list[str] = field(default_factory=list)
    report: MergeReport = field(default_factory=MergeReport)

    def summary(self) -> str:
        if not self.fetched:
            return (
                f"Nothing new: all {self.remote_count} result(s) on NCShare are "
                "already here."
            )
        return f"Fetched {len(self.fetched)} of {self.remote_count}: " + (
            self.report.summary()
        )


def pull_from_ncshare(
    target: NCShareTarget,
    local_dir: Optional[Path] = None,
    *,
    since: Optional[datetime] = None,
    skip_regenerable: bool = False,
    progress: Optional[ProgressFn] = None,
    run: Callable[..., Any] = subprocess.run,
    popen: Callable[..., Any] = subprocess.Popen,
) -> PullResult:
    """List, diff, fetch and merge NCShare results into *local_dir*.

    Raises :class:`PullError` with a plain message (and ``hint``) on failure;
    nothing is merged unless every batch arrived whole.
    """
    local_dir = Path(local_dir) if local_dir is not None else _default_results_dir()
    remote = list_remote_results(target, run=run)
    todo = plan_pull(remote, local_dir, since=since)
    result = PullResult(remote_count=len(remote), fetched=list(todo))
    if not todo:
        return result
    local_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="quantui-ncshare-") as tmp:
        fetch_results(
            target,
            todo,
            Path(tmp),
            skip_regenerable=skip_regenerable,
            progress=progress,
            popen=popen,
        )
        result.report = merge_results(
            Path(tmp), local_dir, clash_suffix="ncshare", names=todo
        )
    return result
