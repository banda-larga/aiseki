"""The ledger: the shared state of all jobs, a JSON file guarded by ``flock``.

Writers hold an exclusive lock on ``<home>/lock`` and replace ``ledger.json`` atomically (write a temporary file,
fsync, rename), so a reader never sees a partial file and a writer killed at any point leaves the previous version
intact. Readers do not lock. ``flock`` locks are released by the kernel when their holder dies, so ``kill -9`` never
leaves the ledger locked. The home must be on a local filesystem (``flock`` is unreliable over NFS).
"""

from __future__ import annotations

import fcntl
import json
import os
import stat
import time
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from aiseki.jobs import Job

VERSION = 1
HISTORY_KEEP = 2000
EVENTS_MAX_BYTES = 1_000_000


@dataclass
class LedgerState:
    next_id: int = 1
    jobs: dict[int, Job] = field(default_factory=dict)
    pass_time: float = 0.0
    """When the last scheduling pass ran (its GPU snapshot is ``view``)."""
    view: dict[str, Any] = field(default_factory=dict)
    """The last pass's per-GPU accounting, for ``status``."""
    held: dict[str, dict[str, Any]] = field(default_factory=dict)
    """Outside processes counted at a recent peak: ``"<pid>:<gpu>"`` -> start token, GiB, when the peak was seen."""

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": VERSION,
            "next_id": self.next_id,
            "pass_time": self.pass_time,
            "jobs": {str(i): job.to_dict() for i, job in sorted(self.jobs.items())},
            "view": self.view,
            "held": self.held,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LedgerState:
        if data.get("version", VERSION) > VERSION:
            raise RuntimeError("the ledger was written by a newer aiseki; upgrade aiseki")
        return cls(
            next_id=int(data.get("next_id", 1)),
            jobs={int(k): Job.from_dict(v) for k, v in data.get("jobs", {}).items()},
            pass_time=float(data.get("pass_time", 0.0)),
            view=data.get("view", {}),
            held=data.get("held", {}),
        )


def write_atomic(path: Path, text: str, *, mode: int | None = None) -> None:
    """Replace ``path`` with ``text`` so that readers see either the old or the new content, never a mix."""
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with open(tmp, "w") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        if mode is not None:
            os.chmod(tmp, mode)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    with suppress(OSError):  # make the rename itself durable; not every filesystem allows fsync on a directory
        fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


class Ledger:
    """Files under the aiseki home: ``ledger.json``, ``peaks.json``, ``history.jsonl``, ``events.log``, ``logs/``."""

    def __init__(self, home: Path) -> None:
        self.home = home
        self.path = home / "ledger.json"
        self.peaks_path = home / "peaks.json"
        self.history_path = home / "history.jsonl"
        self.events_path = home / "events.log"
        self.logs = home / "logs"
        if not home.is_dir():
            home.mkdir(parents=True, exist_ok=True)
            os.chmod(home, 0o700)
        # A group-writable home is shared by a team: the files everyone appends to are made group-writable too.
        self.shared = bool(home.stat().st_mode & stat.S_IWGRP)
        if not self.logs.is_dir():
            self.logs.mkdir(exist_ok=True)
            if self.shared:
                os.chmod(self.logs, 0o2775)

    # -- reading and writing -------------------------------------------------------------------------------------

    def read(self) -> LedgerState:
        """The current state, without locking (writes are atomic renames)."""
        try:
            text = self.path.read_text()
        except FileNotFoundError:
            return LedgerState()
        try:
            return LedgerState.from_dict(json.loads(text))
        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            raise LedgerCorrupt(self.path, exc) from exc

    @contextmanager
    def lock(self, name: str = "lock", blocking: bool = True) -> Iterator[bool]:
        """Hold an exclusive ``flock`` on ``<home>/<name>``; yields False if ``blocking`` is off and it is taken."""
        fd = os.open(self.home / name, os.O_RDONLY | os.O_CREAT, 0o644)  # flock needs no write access
        try:
            if self.shared:
                st = os.fstat(fd)
                if st.st_uid == os.getuid() and not (st.st_mode & stat.S_IRGRP):
                    os.fchmod(fd, 0o644)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
            except BlockingIOError:
                yield False
                return
            yield True
        finally:
            os.close(fd)  # closing the descriptor releases the lock

    @contextmanager
    def transaction(self) -> Iterator[LedgerState]:
        """Lock, read, let the caller modify the state, write it back. Nothing is written if the body raises."""
        with self.lock():
            try:
                state = self.read()
            except LedgerCorrupt as exc:
                state = self._recover(exc)
            yield state
            write_atomic(
                self.path, json.dumps(state.to_dict(), separators=(",", ":")), mode=0o664 if self.shared else None
            )

    def _recover(self, exc: LedgerCorrupt) -> LedgerState:
        """Keep a corrupt ledger aside and start empty. Running jobs' GPU memory is still seen (as outside usage)."""
        backup = self.path.with_name(f"ledger.corrupt.{int(time.time())}.json")
        os.replace(self.path, backup)
        self.event(f"ledger unreadable ({exc.cause}); moved to {backup.name}, starting empty")
        return LedgerState()

    # -- peaks, history and events (callers hold the ledger lock) ---------------------------------------------------

    def read_peaks(self) -> dict[str, Any]:
        try:
            data = json.loads(self.peaks_path.read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            return {}
        return data if isinstance(data, dict) else {}

    def write_peaks(self, peaks: dict[str, Any]) -> None:
        write_atomic(self.peaks_path, json.dumps(peaks, indent=1, sort_keys=True), mode=0o664 if self.shared else None)

    def append_history(self, record: dict[str, Any]) -> None:
        self._append(self.history_path, json.dumps(record, separators=(",", ":")) + "\n")
        if self.history_path.stat().st_size > 4_000_000:
            lines = self.history_path.read_text().splitlines()[-HISTORY_KEEP:]
            write_atomic(self.history_path, "\n".join(lines) + "\n", mode=0o664 if self.shared else None)

    def read_history(self, limit: int | None = None) -> list[dict[str, Any]]:
        try:
            lines = self.history_path.read_text().splitlines()
        except FileNotFoundError:
            return []
        records = []
        for line in lines[-limit:] if limit else lines:
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue  # a line cut by a crash
        return records

    def event(self, message: str) -> None:
        """Append a line to ``events.log`` (rotated at 1 MB to ``events.log.1``)."""
        with suppress(OSError):  # the event log is a debugging aid; never fail a job over it
            if self.events_path.exists() and self.events_path.stat().st_size > EVENTS_MAX_BYTES:
                os.replace(self.events_path, self.events_path.with_name("events.log.1"))
            self._append(self.events_path, f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}\n")

    def _append(self, path: Path, text: str) -> None:
        fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
        try:
            if self.shared and os.fstat(fd).st_uid == os.getuid():
                os.fchmod(fd, 0o664)  # whoever created it, the team must be able to append
            os.write(fd, text.encode())
        finally:
            os.close(fd)

    def log_path(self, job_id: int) -> Path:
        return self.logs / f"{job_id}.log"


class LedgerCorrupt(RuntimeError):
    def __init__(self, path: Path, cause: Exception) -> None:
        super().__init__(f"{path} is unreadable: {cause}")
        self.cause = cause
