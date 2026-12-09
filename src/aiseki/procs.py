"""Process identity and liveness, safe against PID reuse.

A process is identified by ``(pid, start)``, where ``start`` is a token that changes when the PID is reused: the
start time in clock ticks from ``/proc/<pid>/stat`` on Linux, the ``ps`` start time elsewhere (macOS, used for
development and tests).
"""

from __future__ import annotations

import os
import pwd
import subprocess
import sys
from dataclasses import dataclass
from typing import Any

_LINUX = sys.platform.startswith("linux")
PS = "/bin/ps" if os.path.exists("/bin/ps") else "ps"
"""Not looked up on PATH: jobs may run with a minimal environment."""


@dataclass(frozen=True)
class ProcRef:
    """A process identified by PID and start token."""

    pid: int
    start: str

    def to_dict(self) -> dict[str, Any]:
        return {"pid": self.pid, "start": self.start}

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> ProcRef | None:
        return cls(int(data["pid"]), str(data["start"])) if data else None


def _stat_fields(pid: int) -> list[str] | None:
    """Fields of ``/proc/<pid>/stat`` after the command name (field 3 onwards), or None."""
    try:
        with open(f"/proc/{pid}/stat", "rb") as fh:
            raw = fh.read().decode("ascii", "replace")
    except OSError:
        return None
    # The command name is in parentheses and may contain spaces or parentheses: split after the last ')'.
    return raw[raw.rfind(")") + 2 :].split()


def _ps(fields: str, pids: list[int]) -> dict[int, str]:
    """``ps -o pid=,<fields>=`` for the given PIDs (non-Linux fallback)."""
    if not pids:
        return {}
    try:
        out = subprocess.run(
            [PS, "-o", f"pid=,{fields}=", "-p", ",".join(map(str, pids))],
            capture_output=True,
            text=True,
            check=False,
        ).stdout
    except OSError:
        return {}
    result: dict[int, str] = {}
    for line in out.splitlines():
        head, _, rest = line.strip().partition(" ")
        if head.isdigit():
            result[int(head)] = rest.strip()
    return result


def start_tokens(pids: list[int]) -> dict[int, str]:
    """Start tokens of the given PIDs that exist (missing PIDs are left out)."""
    if _LINUX:
        tokens = {}
        for pid in pids:
            fields = _stat_fields(pid)
            if fields is not None and len(fields) > 19:
                tokens[pid] = fields[19]  # field 22: starttime
        return tokens
    return _ps("lstart", pids)


def current() -> ProcRef:
    """The calling process."""
    pid = os.getpid()
    token = start_tokens([pid]).get(pid)
    if token is None:
        raise RuntimeError("cannot read the start time of the current process")
    return ProcRef(pid, token)


def ref(pid: int) -> ProcRef | None:
    """A reference to a running process, or None if it does not exist."""
    token = start_tokens([pid]).get(pid)
    return None if token is None else ProcRef(pid, token)


def pid_exists(pid: int) -> bool:
    """True if a process with this PID exists (also when it belongs to another user)."""
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def alive(refs: list[ProcRef]) -> set[ProcRef]:
    """The subset of ``refs`` whose process still runs (same PID and same start token)."""
    candidates = [r for r in refs if pid_exists(r.pid)]
    tokens = start_tokens([r.pid for r in candidates])
    return {r for r in candidates if tokens.get(r.pid) == r.start}


def group_alive(pgid: int) -> bool:
    """True if any process in the process group still exists."""
    if pgid <= 1:
        return False
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def pgid_of(pid: int) -> int | None:
    try:
        return os.getpgid(pid)
    except (ProcessLookupError, PermissionError):
        return None


def sid_of(pid: int) -> int | None:
    try:
        return os.getsid(pid)
    except (ProcessLookupError, PermissionError):
        return None


def parents(pids: list[int]) -> dict[int, int]:
    """Parent PIDs of the given processes (missing processes are left out)."""
    if _LINUX:
        result = {}
        for pid in pids:
            fields = _stat_fields(pid)
            if fields is not None and len(fields) > 1:
                result[pid] = int(fields[1])
        return result
    return {pid: int(value) for pid, value in _ps("ppid", pids).items() if value.isdigit()}


def user_name() -> str:
    """The calling user's login name (the numeric uid where no name exists, e.g. in some containers)."""
    try:
        return pwd.getpwuid(os.getuid()).pw_name
    except KeyError:
        return str(os.getuid())


def owners(pids: list[int]) -> dict[int, str]:
    """User names owning the given processes (missing processes are left out)."""
    if not _LINUX:
        return _ps("user", pids)
    result = {}
    for pid in pids:
        try:
            uid = os.stat(f"/proc/{pid}").st_uid
        except OSError:
            continue
        try:
            result[pid] = pwd.getpwuid(uid).pw_name
        except KeyError:
            result[pid] = str(uid)
    return result
