"""End-to-end behaviour with real processes on a simulated GPU machine (fake backend)."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
from conftest import Machine, max_concurrent, wait_until

from aiseki import procs
from aiseki.jobs import State


def test_run_blocks_and_returns_the_exit_code(machine) -> None:
    m: Machine = machine([24])
    sched = m.scheduler()
    assert sched.run(m.job(2, 0.2), mem="4G") == 0
    assert sched.run(m.job(2, 0.2, exit=3), mem="4G") == 3
    assert not sched.ledger.read().jobs
    history = sched.ledger.read_history()
    assert [r["exit"] for r in history] == [0, 3]


def test_the_job_sees_its_gpus_and_reservation(machine, tmp_path: Path) -> None:
    m: Machine = machine([24, 40])
    sched = m.scheduler()
    out = tmp_path / "env.json"
    code = "import json, os, sys; json.dump({k: v for k, v in os.environ.items() if k.startswith(('AISEKI_', 'CUDA_'))}, open(sys.argv[1], 'w'))"
    assert sched.run([sys.executable, "-c", code, str(out)], mem="10G", gpus=2) == 0
    env = json.loads(out.read_text())
    assert env["CUDA_VISIBLE_DEVICES"] == "0,1"
    assert env["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"
    assert env["AISEKI_MEM_GIB"] == "10.00"
    assert env["AISEKI_MEM_FRACTION"] == "0.250"  # 10 GiB of the 40 GiB GPU (the smallest fraction)
    assert env["AISEKI_HOME"] == str(m.home)


def test_jobs_wait_for_room_and_never_overcommit(machine) -> None:
    m: Machine = machine([24, 24])
    sched = m.scheduler()
    ids = [sched.submit(m.job(9, 0.6), mem="10G", name=f"j{i}") for i in range(10)]
    for job_id in ids:
        assert sched.wait(job_id, timeout=60) == 0
    records = m.read_records()
    assert len(records) == 10
    for gpu in (0, 1):
        assert max_concurrent(records, gpu) <= 20  # two 10 GiB jobs per 24 GiB GPU at most
    assert max(max_concurrent(records, 0), max_concurrent(records, 1)) > 9  # and they did share


def test_outside_usage_is_respected(machine) -> None:
    m: Machine = machine([24])
    m.outside([{"gpu": 0, "mem": 16, "pid": 1}])  # a colleague's process
    sched = m.scheduler()
    a = sched.submit(m.job(6, 0.8), mem="7G")
    b = sched.submit(m.job(6, 0.8), mem="7G")
    for job_id in (a, b):
        assert sched.wait(job_id, timeout=30) == 0
    records = m.read_records()
    assert max_concurrent(records, 0) <= 7 + 1e-9  # 16 + 7 + 7 > 24: one at a time


def test_status_explains_why_a_job_waits(machine) -> None:
    m: Machine = machine([24])
    sched = m.scheduler()
    blocker = sched.submit(m.job(20, 3), mem="20G")
    waiting = sched.submit(m.job(10, 0.2), mem="10G")
    wait_until(lambda: (j := sched.job(waiting)) is not None and "needs 10G" in j.reason)
    status = sched.status()
    assert [j.state for j in status.jobs] == [State.RUNNING, State.WAITING]
    assert status.gpus[0]["ours"] >= 20
    sched.cancel(blocker)
    assert sched.wait(waiting, timeout=30) == 0


def test_logs_of_detached_jobs(machine) -> None:
    m: Machine = machine([24])
    sched = m.scheduler()
    job_id = sched.submit([sys.executable, "-c", "print('hello from the job')"], mem="1G")
    assert sched.wait(job_id, timeout=30) == 0
    log = sched.ledger.log_path(job_id).read_text()
    assert "hello from the job" in log and f"job {job_id} finished: exit 0" in log


def test_infeasible_requests_are_rejected_at_submission(machine) -> None:
    m: Machine = machine([24, 24])
    sched = m.scheduler(margin=2.0)
    with pytest.raises(ValueError, match="can never fit"):
        sched.submit(m.job(1), mem="23G")
    with pytest.raises(ValueError, match="needs 3 GPUs"):
        sched.submit(m.job(1), mem="1G", gpus=3)
    with pytest.raises(ValueError, match="not available"):
        sched.submit(m.job(1), mem="1G", gpu_ids=[5])
    with pytest.raises(ValueError, match="can never fit"):
        m.scheduler(budget=8.0).submit(m.job(1), mem="9G")


def test_kill_9_of_a_waiting_supervisor_frees_its_place(machine) -> None:
    m: Machine = machine([24])
    sched = m.scheduler()
    blocker = sched.submit(m.job(20, 30), mem="20G")
    victim = sched.submit(m.job(10, 0.2), mem="10G")
    wait_until(lambda: sched.job(victim) is not None and sched.job(victim).reason != "")
    os.kill(sched.job(victim).supervisor.pid, signal.SIGKILL)
    wait_until(lambda: sched.refresh(force=True) and sched.job(victim) is None)
    assert "prune job" in (m.home / "events.log").read_text()
    sched.cancel(blocker)
    sched.wait(blocker, timeout=30)


def test_kill_9_of_a_running_supervisor_keeps_the_reservation_until_the_job_ends(machine) -> None:
    m: Machine = machine([24])
    sched = m.scheduler()
    job_id = sched.submit(m.job(5, 2.5), mem="8G")
    wait_until(lambda: (j := sched.job(job_id)) is not None and j.state is State.RUNNING and j.usage)
    job = sched.job(job_id)
    os.kill(job.supervisor.pid, signal.SIGKILL)
    time.sleep(0.5)
    sched.refresh(force=True)
    orphan = sched.job(job_id)
    assert orphan is not None and orphan.orphan
    assert sched.status().gpus[0]["ours"] >= 8  # still reserved
    wait_until(lambda: not procs.group_alive(job.pgid), timeout=20)
    sched.refresh(force=True)
    assert sched.job(job_id) is None
    record = sched.ledger.read_history()[-1]
    assert record["id"] == job_id and record["exit"] is None and record["peak"] == 5.0


def test_cancel_waiting_and_running_jobs(machine) -> None:
    m: Machine = machine([24])
    sched = m.scheduler()
    running = sched.submit(m.job(20, 60), mem="20G")
    waiting = sched.submit(m.job(10, 1), mem="10G")
    wait_until(lambda: sched.job(running) is not None and sched.job(running).state is State.RUNNING)
    assert "removed" in sched.cancel(waiting)
    assert sched.job(waiting) is None
    assert "SIGTERM" in sched.cancel(running)
    assert sched.wait(running, timeout=30) == 128 + signal.SIGTERM


def test_sigterm_to_a_blocking_run_stops_the_job_and_releases(machine) -> None:
    m: Machine = machine([24])
    sched = m.scheduler()
    proc = subprocess.Popen(
        [sys.executable, "-m", "aiseki", "--home", str(m.home), "run", "--mem", "4G", "--", *m.job(3, 60)],
        env={**os.environ, "AISEKI_POLL": "0.1", "AISEKI_MARGIN": "0"},
        stderr=subprocess.PIPE,
        text=True,
    )
    wait_until(lambda: any(j.state is State.RUNNING for j in sched.ledger.read().jobs.values()))
    started = time.monotonic()
    proc.send_signal(signal.SIGTERM)
    assert proc.wait(timeout=10) == 128 + signal.SIGTERM
    assert time.monotonic() - started < 3  # no sleep delays the release
    assert not sched.ledger.read().jobs


def test_kill_on_exceed(machine) -> None:
    m: Machine = machine([24])
    sched = m.scheduler()
    code = sched.run(m.job(2, 20, peak=9, peak_at=0.2), mem="4G", on_exceed="kill")
    assert code == 128 + signal.SIGTERM
    record = sched.ledger.read_history()[-1]
    assert record["killed"] and record["peak"] == 9.0


def test_block_on_exceed_stops_admissions_on_that_gpu(machine) -> None:
    m: Machine = machine([24])
    sched = m.scheduler()
    greedy = sched.submit(m.job(2, 3, peak=9, peak_at=0.1), mem="4G", on_exceed="block")
    wait_until(lambda: (j := sched.job(greedy)) is not None and bool(j.exceeded))
    small = sched.submit(m.job(1, 0.1), mem="1G")
    time.sleep(0.5)
    assert sched.job(small).state is State.WAITING and "over its reservation" in sched.job(small).reason
    assert sched.wait(greedy, timeout=30) == 0
    assert sched.wait(small, timeout=30) == 0


def test_leftover_processes_are_stopped_before_release(machine, tmp_path: Path) -> None:
    m: Machine = machine([24])
    sched = m.scheduler()
    pid_file = tmp_path / "child.pid"
    script = f"import subprocess, sys; p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); open({str(pid_file)!r}, 'w').write(str(p.pid))"
    assert sched.run([sys.executable, "-c", script], mem="1G") == 0
    assert not procs.pid_exists(int(pid_file.read_text())) or _is_zombie(int(pid_file.read_text()))


def _is_zombie(pid: int) -> bool:
    out = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True).stdout
    return out.strip().startswith("Z") or not out.strip()


def test_mem_auto_learns_the_peak(machine) -> None:
    m: Machine = machine([24])
    sched = m.scheduler()
    first = sched.submit(m.job(6, 0.8), mem="auto", name="learner")
    assert sched.job(first).mem is None  # first run: whole GPU
    assert sched.wait(first, timeout=30) == 0
    second = sched.submit(m.job(6, 0.3), mem="auto", name="learner")
    job = sched.job(second)
    assert job.mem == 8.0  # 6 * 1.1 + 1 = 7.6, rounded up to 0.5
    assert "peak 6G" in job.note
    sched.wait(second, timeout=30)
    third = sched.submit(m.job(1, 0.3), mem="auto:3G", name="new-name")
    assert sched.job(third).mem == 3.0
    sched.wait(third, timeout=30)


def test_container_without_visible_pids(machine) -> None:
    m: Machine = machine([24], hide_pids=True)
    m.outside([{"gpu": 0, "mem": 10}])
    sched = m.scheduler()
    a = sched.submit(m.job(6, 1.5), mem="6G")
    wait_until(lambda: (j := sched.job(a)) is not None and j.state is State.RUNNING)
    time.sleep(0.4)
    status = sched.status()
    gpu = status.gpus[0]
    assert gpu["processes"] == 0 and gpu["unexplained"] == pytest.approx(16)
    assert gpu["ours"] == 6 and gpu["outside"] == pytest.approx(10)
    assert any("no GPU processes are visible" in w for w in status.warnings)
    b = sched.submit(m.job(1, 0.1), mem="9G")  # 6 + 10 + 9 > 24: must wait
    time.sleep(0.4)
    assert sched.job(b).state is State.WAITING
    assert sched.wait(a, timeout=30) == 0 and sched.wait(b, timeout=30) == 0
    assert sched.ledger.read_history()[-2]["peak"] is None  # nothing to measure without PIDs


def test_in_process_reservation(machine) -> None:
    m: Machine = machine([24])
    sched = m.scheduler()
    with sched.reserve(mem="5G", name="engine") as seat:
        assert seat.gpus == [0] and seat.reserved == {0: 5.0}
        assert seat.env["CUDA_VISIBLE_DEVICES"] == "0"
        assert sched.job(seat.job_id).state is State.RUNNING
        with pytest.raises(RuntimeError, match="already holds"), sched.reserve(mem="1G"):
            pass
    assert not sched.ledger.read().jobs


def test_in_process_reservation_timeout(machine) -> None:
    m: Machine = machine([24])
    m.outside([{"gpu": 0, "mem": 20, "pid": 1}])
    sched = m.scheduler()
    with pytest.raises(TimeoutError, match="no room"), sched.reserve(mem="10G", timeout=0.5):
        pass
    assert not sched.ledger.read().jobs


def test_exclusive_job_runs_alone(machine) -> None:
    m: Machine = machine([24])
    sched = m.scheduler()
    ids = [sched.submit(m.job(3, 0.5), mem="4G") for _ in range(2)]
    ids.insert(1, sched.submit(m.job(3, 0.5), mem="4G", exclusive=True))
    for job_id in ids:
        assert sched.wait(job_id, timeout=30) == 0
    records = {int(r["job"]): r for r in m.read_records()}
    lone = records[ids[1]]
    for other in (records[ids[0]], records[ids[2]]):
        assert other["end"] <= lone["start"] or other["start"] >= lone["end"]
    history = {r["id"]: r for r in sched.ledger.read_history()}
    assert not history[ids[1]]["shared"]


@pytest.mark.parametrize("count", [int(os.environ.get("AISEKI_TEST_CONCURRENCY", "24"))])
def test_concurrent_submissions(machine, count: int) -> None:
    """Many processes submit at the same moment: unique ids, no lost jobs, capacity never exceeded."""
    m: Machine = machine([24, 24])
    env = {**os.environ, "AISEKI_POLL": "0.2", "AISEKI_MARGIN": "0"}
    submitters = [
        subprocess.Popen(
            [
                sys.executable,
                "-m",
                "aiseki",
                "--home",
                str(m.home),
                "run",
                "-d",
                "--mem",
                "5G",
                "--name",
                f"c{i}",
                "--",
                *m.job(5, 0.3),
            ],
            env=env,
            stdout=subprocess.PIPE,
            text=True,
        )
        for i in range(count)
    ]
    ids = [int(p.communicate(timeout=120)[0].strip()) for p in submitters]
    assert sorted(ids) == list(range(1, count + 1))
    sched = m.scheduler()
    for job_id in ids:
        assert sched.wait(job_id, timeout=300) == 0
    records = m.read_records()
    assert len(records) == count
    for gpu in (0, 1):
        assert max_concurrent(records, gpu) <= 20  # four 5 GiB jobs per 24 GiB GPU
    assert len(sched.ledger.read_history()) == count


@pytest.mark.parametrize("isolate", ["session", "group"])
def test_isolation_modes(machine, tmp_path: Path, isolate: str) -> None:
    """session: the job leads a new session; group: it leads a process group inside the caller's session."""
    m: Machine = machine([24])
    sched = m.scheduler(isolate=isolate)
    out = tmp_path / "ids.json"
    code = "import json, os, sys; json.dump([os.getpid(), os.getpgrp(), os.getsid(0)], open(sys.argv[1], 'w'))"
    assert sched.run([sys.executable, "-c", code, str(out)], mem="1G") == 0
    pid, pgid, sid = json.loads(out.read_text())
    assert pgid == pid
    assert sid == (pid if isolate == "session" else os.getsid(0))


@pytest.mark.parametrize("age", [1.0, 1000.0])
def test_aging_end_to_end(machine, age: float) -> None:
    """Small jobs keep a 24 GiB GPU busy; a 20 GiB job gets in only once it has aged (with real processes)."""
    m: Machine = machine([24])
    sched = m.scheduler(age=age)
    small = [sched.submit(m.job(7, 1.2), mem="8G", name="small") for _ in range(2)]
    big = sched.submit(m.job(19, 0.3), mem="20G", name="big")
    stream_end = time.time() + 6
    while time.time() < stream_end:
        small.append(sched.submit(m.job(7, 1.2), mem="8G", name="small"))
        time.sleep(0.4)
    for job_id in [*small, big]:
        assert sched.wait(job_id, timeout=120) == 0
    started = {int(r["job"]): r["start"] for r in m.read_records()}
    if age < 100:
        assert started[big] < stream_end - 2  # it did not wait for the stream to end
    else:
        assert started[big] > stream_end - 1.5  # backfill starved it while the stream lasted
    assert max_concurrent(m.read_records(), 0) <= 24


def test_job_environment_drops_the_tool_environment_of_uvx() -> None:
    from aiseki.supervisor import job_environment

    tool = "/cache/uv/archive-v0/abc"
    env = {"PATH": f"{tool}/bin:/home/me/.venv/bin:/usr/bin", "HOME": "/home/me"}
    assert job_environment(env, tool)["PATH"] == "/home/me/.venv/bin:/usr/bin"
    assert job_environment({**env, "VIRTUAL_ENV": tool}, tool)["PATH"] == env["PATH"]  # aiseki installed in the venv
    assert job_environment(env, "/elsewhere")["PATH"] == env["PATH"]


def test_detached_jobs_keep_the_submitters_environment_and_directory(machine, tmp_path: Path, monkeypatch) -> None:
    m: Machine = machine([24])
    sched = m.scheduler()
    workdir = tmp_path / "work"
    workdir.mkdir()
    monkeypatch.setenv("MY_SETTING", "42")
    monkeypatch.chdir(workdir)
    code = "import os; open('seen.txt', 'w').write(os.environ['MY_SETTING'])"
    job_id = sched.submit([sys.executable, "-c", code], mem="1G")
    assert sched.wait(job_id, timeout=30) == 0
    assert (workdir / "seen.txt").read_text() == "42"


def test_unique_submissions_are_idempotent(machine) -> None:
    m: Machine = machine([24])
    sched = m.scheduler()
    first = sched.submit(m.job(1, 1.5), mem="1G", name="nightly", unique=True)
    assert sched.submit(m.job(1, 1.5), mem="1G", name="nightly", unique=True) == first
    assert sched.run(m.job(1, 0.1), mem="1G", name="nightly", unique=True) == 0  # waits for the queued one
    assert len(m.read_records()) == 1
    assert sched.submit(m.job(1, 0.1), mem="1G", name="nightly", unique=True) != first  # it has finished
    sched.wait(first + 1, timeout=30)


def test_retry_queues_the_same_request(machine, tmp_path: Path, monkeypatch) -> None:
    m: Machine = machine([24])
    sched = m.scheduler()
    monkeypatch.chdir(tmp_path)
    first = sched.submit(m.job(1, 0.1, exit=3), mem="2G", name="flaky", priority=4)
    assert sched.wait(first, timeout=30) == 3
    again = sched.retry(first)
    job = sched.job(again)
    assert job is not None and job.name == "flaky" and job.priority == 4 and job.mem == 2.0
    assert job.cwd == str(tmp_path)
    assert sched.wait(again, timeout=30) == 3
    with pytest.raises(KeyError):
        sched.retry(999)


def test_wait_timeout(machine) -> None:
    m: Machine = machine([24])
    sched = m.scheduler()
    job_id = sched.submit(m.job(1, 30), mem="1G")
    with pytest.raises(TimeoutError, match=f"job {job_id}"):
        sched.wait(job_id, timeout=0.3)
    sched.cancel(job_id)
    assert sched.wait(job_id, timeout=30) == 128 + signal.SIGTERM


def test_a_stale_ledger_after_a_reboot_is_cleaned_up(machine) -> None:
    """Every process of the ledger is gone (or its PID now belongs to another process): all entries are dropped."""
    m: Machine = machine([24])
    sched = m.scheduler()
    from aiseki.jobs import Job

    ghost = procs.ProcRef(os.getpid(), "a start time from before the reboot")
    with sched.ledger.transaction() as state:
        for job_id, job_state in ((1, State.RUNNING), (2, State.WAITING)):
            state.jobs[job_id] = Job(
                job_id,
                "old",
                "old",
                "me",
                ["x"],
                "/",
                5.0,
                "5G",
                state=job_state,
                supervisor=ghost,
                root=ghost,
                assigned=[0],
                reserved={0: 5.0},
            )
        state.next_id = 3
    sched.refresh(force=True)
    assert sched.ledger.read().jobs == {}
    assert [r["id"] for r in sched.ledger.read_history()] == [1]  # the running one is recorded as lost
    assert sched.run(m.job(20, 0.1), mem="20G") == 0  # its memory is free again


def test_detached_jobs_survive_the_end_of_the_submitting_session(machine, tmp_path: Path) -> None:
    """Logging out of SSH hangs up the session: jobs queued from it must keep running."""
    m: Machine = machine([24])
    done = tmp_path / "done"
    script = (
        f"{sys.executable} -m aiseki --home {m.home} run -d --mem 1G -- "
        f"{sys.executable} -c \"import time; time.sleep(1.5); open('{done}', 'w').write('ok')\""
    )
    shell = subprocess.Popen(
        ["sh", "-c", f"{script}; sleep 30"], start_new_session=True, env={**os.environ, "AISEKI_POLL": "0.1"}
    )
    wait_until(lambda: (m.home / "ledger.json").exists() and bool(m.scheduler().ledger.read().jobs))
    os.killpg(shell.pid, signal.SIGHUP)
    shell.wait()
    wait_until(done.exists, timeout=30)
    assert done.read_text() == "ok"


def test_cuda_visible_devices_of_the_submitter_restricts_the_job(machine, tmp_path: Path) -> None:
    m: Machine = machine([24, 24])
    out = tmp_path / "cvd"
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "1", "AISEKI_POLL": "0.1"}
    code = f"import os; open({str(out)!r}, 'w').write(os.environ['CUDA_VISIBLE_DEVICES'])"
    run = subprocess.run(
        [
            sys.executable,
            "-m",
            "aiseki",
            "--home",
            str(m.home),
            "run",
            "--mem",
            "1G",
            "--",
            sys.executable,
            "-c",
            code,
        ],
        env=env,
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stderr
    assert out.read_text() == "1" and "on GPU 1" in run.stderr
    bad = subprocess.run(
        [sys.executable, "-m", "aiseki", "--home", str(m.home), "run", "--mem", "1G", "true"],
        env={**env, "CUDA_VISIBLE_DEVICES": "GPU-1234"},
        capture_output=True,
        text=True,
    )
    assert bad.returncode == 2 and "CUDA_VISIBLE_DEVICES='GPU-1234' is not a comma-separated list" in bad.stderr


def test_a_detached_job_survives_a_submitter_that_died_before_reading_its_id(machine, tmp_path: Path) -> None:
    """Ctrl-C or a dropped SSH session right after submitting: the reply pipe is broken, the job must still run."""
    from dataclasses import asdict

    from aiseki.spec import JobSpec

    m: Machine = machine([24])
    sched = m.scheduler()
    done = tmp_path / "done"
    spec = JobSpec(cmd=[sys.executable, "-c", f"open({str(done)!r}, 'w').write('ok')"], mem="1G")
    request = {"home": str(m.home), "settings": asdict(sched.settings), "spec": spec.to_dict(), "unique": False}
    supervisor = subprocess.Popen(
        [sys.executable, "-m", "aiseki.supervisor"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    )
    assert supervisor.stdin is not None and supervisor.stdout is not None
    supervisor.stdout.close()  # the submitter is gone before the reply
    supervisor.stdin.write(json.dumps(request))
    supervisor.stdin.close()
    supervisor.wait()
    wait_until(done.exists, timeout=30)
    wait_until(lambda: not sched.ledger.read().jobs)
    assert sched.ledger.read_history()[-1]["exit"] == 0


@pytest.mark.parametrize(("hold", "counted"), [(600.0, 20.0), (0.0, 5.0)])
def test_outside_processes_count_at_their_recent_peak(machine, hold: float, counted: float) -> None:
    """A colleague's job that freed memory between two phases keeps its peak reserved for ``hold`` seconds."""
    m: Machine = machine([24])
    sched = m.scheduler(hold=hold)
    m.outside([{"gpu": 0, "mem": 20, "pid": os.getpid()}])
    sched.refresh(force=True)
    m.outside([{"gpu": 0, "mem": 5, "pid": os.getpid()}])
    sched.refresh(force=True)
    gpu = sched.status(refresh=False).gpus[0]
    assert gpu["outside"] == counted and gpu["free"] == 24 - counted
    m.outside([])
    sched.refresh(force=True)
    assert sched.status(refresh=False).gpus[0]["outside"] == 0  # gone from the GPU: forgotten


def test_public_python_api_surface(tmp_path: Path) -> None:
    """Top-level exports, docstrings, and private supervisor methods stay clean."""
    import inspect

    import aiseki
    from aiseki import BackendError, Job, JobSpec, Scheduler, Seat, Settings, State, Status, limit_torch_memory

    assert set(aiseki.__all__) >= {
        "BackendError",
        "Job",
        "JobSpec",
        "Scheduler",
        "Seat",
        "Settings",
        "State",
        "Status",
        "limit_torch_memory",
    }
    for internal in ("register", "mark_started", "finish", "set_log", "remove_waiting"):
        assert not hasattr(Scheduler, internal)

    for obj in (BackendError, Job, JobSpec, Scheduler, Seat, Settings, State, Status, limit_torch_memory):
        assert inspect.getdoc(obj), f"{obj!r} is missing a docstring"
        if inspect.isclass(obj):
            for name, val in vars(obj).items():
                if name.startswith("_") and name != "__init__":
                    continue
                if name == "__init__" and not inspect.isfunction(val):
                    continue
                target = (
                    val.fget
                    if isinstance(val, property)
                    else (val.__func__ if isinstance(val, (classmethod, staticmethod)) else val)
                )
                if callable(target):
                    assert inspect.getdoc(target), f"{obj.__name__}.{name} is missing a docstring"

    bad = Scheduler(tmp_path / "home", backend=f"fake:{tmp_path / 'missing'}")
    with pytest.raises(BackendError, match="not found"):
        bad.submit(["true"], mem="1G")


def test_job_dependencies_after_and_after_any(machine) -> None:
    """--after waits for exit 0 and cascades cancellation on failure; --after-any runs regardless."""
    m: Machine = machine([24])
    sched = m.scheduler()

    # Chain on success: j1 -> j2
    j1 = sched.submit(m.job(4, 0.8), mem="4G", name="train")
    j2 = sched.submit(m.job(4, 0.3), mem="4G", name="eval", after=[j1])
    assert sched.job(j2) is not None and sched.job(j2).waiting_on_deps
    assert sched.wait(j1, timeout=30) == 0
    assert sched.wait(j2, timeout=30) == 0
    recs = {int(r["job"]): r for r in m.read_records()}
    assert recs[j2]["start"] >= recs[j1]["end"] - 0.1

    # Already-succeeded dependency starts immediately; unknown or failed dependency is rejected
    j_now = sched.submit(m.job(1, 0.1), mem="1G", after=[j1])
    assert sched.wait(j_now, timeout=30) == 0
    with pytest.raises(ValueError, match="not in the queue or history"):
        sched.submit(m.job(1, 0.1), mem="1G", after=[9999])

    # Failure cascades: fail -> dep_ok -> dep_chain are cancelled, while dep_any still runs
    fail = sched.submit(m.job(4, 0.6, exit=2), mem="4G", name="fail")
    dep_ok = sched.submit(m.job(4, 0.2), mem="4G", name="dep-ok", after=[fail])
    dep_chain = sched.submit(m.job(4, 0.2), mem="4G", name="dep-chain", after=[dep_ok])
    dep_any = sched.submit(m.job(4, 0.2), mem="4G", name="dep-any", after_any=[fail])
    assert sched.wait(fail, timeout=30) == 2
    assert sched.wait(dep_ok, timeout=30) is None
    assert sched.wait(dep_chain, timeout=30) is None
    assert sched.wait(dep_any, timeout=30) == 0
    assert sched.finished(dep_ok) is None and sched.finished(dep_chain) is None
    with pytest.raises(ValueError, match="already failed"):
        sched.submit(m.job(1, 0.1), mem="1G", after=[fail])


def test_job_dependency_on_cancelled_waiting_job(machine) -> None:
    """Cancelling a waiting job immediately cancels --after dependents and unblocks --after-any."""
    m: Machine = machine([24])
    sched = m.scheduler()
    blocker = sched.submit(m.job(20, 30), mem="20G")
    wait_until(lambda: (j := sched.job(blocker)) is not None and j.state is State.RUNNING)
    parent = sched.submit(m.job(10, 0.2), mem="10G", name="parent")
    dep_ok = sched.submit(m.job(1, 0.1), mem="1G", name="dep-ok", after=[parent])
    dep_any = sched.submit(m.job(1, 0.1), mem="1G", name="dep-any", after_any=[parent])
    sched.cancel(parent)
    assert sched.wait(dep_ok, timeout=30) is None
    assert sched.wait(dep_any, timeout=30) == 0  # fits right next to blocker (20 + 1 <= 24)
    sched.cancel(blocker)
    sched.wait(blocker, timeout=30)


def test_time_limit_stops_long_job_and_records_timeout(machine) -> None:
    """A job that runs past time_limit gets SIGTERM and is marked timed_out in history."""
    m: Machine = machine([24])
    sched = m.scheduler()
    code = sched.run(m.job(2, 30), mem="4G", name="too-long", time_limit="0.5s")
    assert code == 128 + signal.SIGTERM
    record = sched.ledger.read_history()[-1]
    assert record["timed_out"] is True and record["name"] == "too-long"
    with pytest.raises(ValueError, match="--time must be positive"):
        sched.submit(m.job(1, 0.1), mem="1G", time_limit="0s")
