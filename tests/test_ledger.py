"""Crash safety and locking of the ledger and the settings."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from aiseki import procs
from aiseki.jobs import Job, State
from aiseki.ledger import Ledger
from aiseki.settings import Settings, default_home, load_settings, save_setting


def make_job(job_id: int) -> Job:
    return Job(job_id, "n", "k", "me", ["x"], "/", 1.0, "1G", state=State.WAITING, reserved={0: 1.0}, peak={1: 2.0})


def test_job_round_trip() -> None:
    job = make_job(3)
    job.supervisor = procs.current()
    assert Job.from_dict(json.loads(json.dumps(job.to_dict()))) == job


def test_transaction_writes_and_body_errors_write_nothing(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "h")
    with ledger.transaction() as state:
        state.jobs[1] = make_job(1)
        state.next_id = 2
    with pytest.raises(RuntimeError), ledger.transaction() as state:
        state.jobs.clear()
        raise RuntimeError("boom")
    assert list(ledger.read().jobs) == [1]
    assert oct(os.stat(tmp_path / "h").st_mode & 0o777) == "0o700"


def test_corrupt_ledger_is_set_aside(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path)
    ledger.path.write_text('{"jobs": {"1": ')  # what a torn write would look like (atomic writes prevent it)
    with ledger.transaction() as state:
        assert not state.jobs
    assert list(tmp_path.glob("ledger.corrupt.*.json"))
    assert "unreadable" in ledger.events_path.read_text()


def test_lock_is_released_when_its_holder_is_killed(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path)
    code = (
        "import sys, time; from pathlib import Path; from aiseki.ledger import Ledger\n"
        "with Ledger(Path(sys.argv[1])).lock():\n"
        "    print('locked', flush=True); time.sleep(60)\n"
    )
    holder = subprocess.Popen([sys.executable, "-c", code, str(tmp_path)], stdout=subprocess.PIPE, text=True)
    assert holder.stdout is not None and holder.stdout.readline().strip() == "locked"
    with ledger.lock(blocking=False) as acquired:
        assert not acquired
    holder.send_signal(signal.SIGKILL)
    holder.wait()
    with ledger.lock(blocking=False) as acquired:
        assert acquired


def test_kill_9_during_writes_never_leaves_a_broken_ledger(tmp_path: Path) -> None:
    """A writer killed at random points: the ledger always parses, leftover temporary files are swept."""
    code = (
        "import sys; from pathlib import Path; from aiseki.ledger import Ledger; from aiseki.jobs import Job\n"
        "ledger = Ledger(Path(sys.argv[1]))\n"
        "i = 0\n"
        "while True:\n"
        "    i += 1\n"
        "    with ledger.transaction() as state:\n"
        "        state.jobs = {j: Job(j, 'n' * 2000, 'k', 'me', ['x'], '/', 1.0, '1G') for j in range(i % 50)}\n"
    )
    ledger = Ledger(tmp_path)
    for delay in (0.05, 0.11, 0.17, 0.23, 0.31):
        writer = subprocess.Popen([sys.executable, "-c", code, str(tmp_path)])
        time.sleep(0.4 + delay)
        writer.send_signal(signal.SIGKILL)
        writer.wait()
        ledger.read()  # raises if the file were torn
    from aiseki.scheduler import Scheduler

    (tmp_path / ".ledger.json.999999.tmp").write_text("partial")  # as left by a writer killed mid-write
    Scheduler(tmp_path, backend="fake:/nonexistent")._sweep_tmp()
    assert not list(tmp_path.glob(".*.tmp"))


def test_proc_refs_detect_pid_reuse() -> None:
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    ref = procs.ref(child.pid)
    assert ref is not None and procs.alive([ref]) == {ref}
    assert procs.alive([procs.ProcRef(child.pid, "another start time")]) == set()
    child.kill()
    child.wait()
    assert procs.alive([ref]) == set()


def test_settings_layers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AISEKI_MARGIN", raising=False)
    monkeypatch.delenv("AISEKI_AGE", raising=False)
    save_setting(tmp_path, "margin", "3G")
    save_setting(tmp_path, "age", "10m")
    assert load_settings(tmp_path).margin == 3.0 and load_settings(tmp_path).age == 600.0
    monkeypatch.setenv("AISEKI_MARGIN", "1.5")
    assert load_settings(tmp_path).margin == 1.5
    assert load_settings(tmp_path, {"margin": "0"}).margin == 0.0
    save_setting(tmp_path, "age", None)
    assert load_settings(tmp_path).age == Settings().age
    with pytest.raises(ValueError, match="unknown setting"):
        save_setting(tmp_path, "nope", "1")
    with pytest.raises(ValueError, match="on_exceed"):
        save_setting(tmp_path, "on_exceed", "explode")


def test_home_is_per_user_not_per_install(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """uvx, uv tool and pip installs live in different environments; the queue must not."""
    monkeypatch.delenv("AISEKI_HOME", raising=False)
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    assert default_home() == tmp_path / "state" / "aiseki"
    monkeypatch.delenv("XDG_STATE_HOME")
    assert default_home() == Path(os.path.expanduser("~")) / ".local" / "state" / "aiseki"
    assert sys.prefix not in str(default_home())
    monkeypatch.setenv("AISEKI_HOME", str(tmp_path / "x"))
    assert default_home() == tmp_path / "x"


def test_a_group_writable_home_is_shared(tmp_path: Path) -> None:
    """Team homes: files that every member appends to stay group-writable; lock files need no write access."""
    home = tmp_path / "team"
    home.mkdir()
    os.chmod(home, 0o2775)
    ledger = Ledger(home)
    assert ledger.shared
    with ledger.transaction():
        ledger.append_history({"id": 1})
        ledger.event("hello")
    for path in (ledger.history_path, ledger.events_path):
        assert os.stat(path).st_mode & 0o777 == 0o664
    assert os.stat(ledger.logs).st_mode & 0o7777 == 0o2775
    os.chmod(home / "lock", 0o444)
    with ledger.lock(blocking=False) as acquired:  # read-only lock file: still lockable
        assert acquired
    assert not Ledger(tmp_path / "private").shared


def test_shared_home_survives_restrictive_umask(tmp_path: Path) -> None:
    """Under umask 0077, files created in a group-writable shared home remain group-accessible."""
    home = tmp_path / "team-umask"
    home.mkdir()
    os.chmod(home, 0o2775)
    old_umask = os.umask(0o077)
    try:
        ledger = Ledger(home)
        with ledger.transaction():
            ledger.write_peaks({"k": {"runs": []}})
            ledger.append_history({"id": 1})
            ledger.event("hello")
        save_setting(home, "margin", "3G")
    finally:
        os.umask(old_umask)
    for path in (ledger.path, ledger.peaks_path, ledger.history_path, ledger.events_path, home / "config.json"):
        assert os.stat(path).st_mode & 0o777 == 0o664, path.name
    assert os.stat(home / "lock").st_mode & 0o040  # group-readable for flock
