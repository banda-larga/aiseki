"""Supervising one job: wait for admission, run the command, watch it, release on exit.

One small Python process per job does this (for ``run`` it is the ``aiseki`` process itself; ``submit`` starts it
detached with ``python -m aiseki.supervisor``). It sleeps in ``select`` on a signal wake-up pipe, so it reacts at
once to SIGTERM / SIGINT / SIGHUP and to the job's exit, and otherwise wakes every half second to read the ledger
(waiting) or every ``poll`` seconds to take its turn as the GPU poller (running).
"""

from __future__ import annotations

import json
import logging
import os
import select
import shlex
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager, suppress
from dataclasses import asdict
from types import FrameType
from typing import Any, TextIO

from aiseki import procs
from aiseki.backends import BackendError
from aiseki.jobs import Job, State
from aiseki.scheduler import WAIT_INTERVAL, DuplicateJob, Scheduler, Seat
from aiseki.settings import Settings
from aiseki.spec import JobSpec
from aiseki.units import fmt_duration, fmt_gib

logger = logging.getLogger("aiseki")

WAIT_REPORT_EVERY = 600.0
"""Seconds between repeated "still waiting" messages."""
STOP_SIGNALS = (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)
STALL_POLLS = 5
"""A waiting job that is not first in line polls the GPU only if no pass ran for this many ``poll`` periods."""


class Waker:
    """Sleep until a timeout, a stop signal or (if handled) a child exit; collects the stop signals received.

    Signal handling needs the main thread; elsewhere ``wait`` is a plain sleep and signals are not intercepted.
    """

    def __init__(self) -> None:
        self.pending: list[int] = []
        self._fd: int | None = None
        self._old: dict[int, Any] = {}
        self._old_fd = -1
        if threading.current_thread() is not threading.main_thread():
            return
        read_fd, write_fd = os.pipe()
        os.set_blocking(read_fd, False)
        os.set_blocking(write_fd, False)
        self._fd, self._write_fd = read_fd, write_fd
        self._old_fd = signal.set_wakeup_fd(write_fd)
        for sig in STOP_SIGNALS:
            self._old[sig] = signal.signal(sig, self._record)
        self._old[signal.SIGCHLD] = signal.signal(signal.SIGCHLD, self._ignore)

    def _record(self, signum: int, frame: FrameType | None) -> None:
        self.pending.append(signum)

    @staticmethod
    def _ignore(signum: int, frame: FrameType | None) -> None:
        """A Python-level handler, so that SIGCHLD reaches the wake-up pipe."""

    def wait(self, timeout: float) -> list[int]:
        if self._fd is None:
            time.sleep(timeout)
        else:
            if not self.pending:
                select.select([self._fd], [], [], max(0.0, timeout))
            try:
                while os.read(self._fd, 512):
                    pass
            except BlockingIOError:
                pass
        received, self.pending = self.pending, []
        return received

    def close(self) -> None:
        if self._fd is None:
            return
        signal.set_wakeup_fd(self._old_fd)
        for sig, handler in self._old.items():
            signal.signal(sig, handler)
        os.close(self._fd)
        os.close(self._write_fd)
        self._fd = None


def seat_env(sched: Scheduler, job: Job) -> dict[str, str]:
    """Environment for an admitted job: its GPUs and its reservation, as hints the job can pass on.

    ``AISEKI_MEM_FRACTION`` is the reservation over the GPU's total memory (smallest over the job's GPUs): vLLM's
    ``--gpu-memory-utilization`` takes this per-instance fraction; :func:`aiseki.limit_torch_memory` applies it
    to PyTorch's allocator.
    """
    totals = {int(g["index"]): float(g["total"]) for g in sched.ledger.read().view.get("gpus", [])}
    mem = min(job.reserved.values())
    fraction = min(job.reserved[g] / totals[g] for g in job.assigned if g in totals) if totals else 0.0
    return {
        "CUDA_VISIBLE_DEVICES": ",".join(map(str, job.assigned)),
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",  # CUDA numbers GPUs like nvidia-smi / NVML
        "AISEKI_JOB_ID": str(job.id),
        "AISEKI_JOB_NAME": job.name,
        "AISEKI_HOME": str(sched.home),
        "AISEKI_MEM_GIB": f"{mem:.2f}",
        "AISEKI_MEM_FRACTION": f"{int(fraction * 1000) / 1000:.3f}",
    }


def describe(job: Job) -> str:
    """One-line summary of a job's request."""
    mem = fmt_gib(job.mem) if job.mem is not None else "whole GPU"
    gpus = f" x {job.gpus} GPUs" if job.gpus > 1 else ""
    exclusive = " exclusive" if job.exclusive else ""
    only = f" on GPU {','.join(map(str, job.gpu_ids))}" if job.gpu_ids is not None else ""
    limit = f" time {fmt_duration(job.time_limit)}" if job.time_limit is not None else ""
    deps = []
    if job.after:
        deps.append(f"after {','.join(map(str, job.after))}")
    if job.after_any:
        deps.append(f"after-any {','.join(map(str, job.after_any))}")
    dep_str = f" ({'; '.join(deps)})" if deps else ""
    note = f" [{job.note}]" if job.note else ""
    return f"{job.name}: {mem}{gpus}{only}{exclusive}{limit}{dep_str}{note}"


def job_environment(environ: Mapping[str, str], prefix: str) -> dict[str, str]:
    """The submitter's environment for the job, minus aiseki's own tool environment.

    ``uvx`` and ``uv tool run`` put the tool's environment first on PATH, so ``python`` in a job would be aiseki's
    interpreter instead of the user's. That entry is dropped unless it is the user's active venv or conda env.
    """
    env = dict(environ)
    active = {os.path.realpath(env[k]) for k in ("VIRTUAL_ENV", "CONDA_PREFIX") if env.get(k)}
    if os.path.realpath(prefix) in active:
        return env
    tool_bin = os.path.realpath(os.path.join(prefix, "bin"))
    entries = env.get("PATH", "").split(os.pathsep)
    env["PATH"] = os.pathsep.join(e for e in entries if not e or os.path.realpath(e) != tool_bin)
    return env


class Supervisor:
    """Runs one registered job in the current process. ``out`` receives aiseki's own messages."""

    def __init__(self, sched: Scheduler, job: Job, out: TextIO | None = None) -> None:
        self.sched = sched
        self.job = job
        self.out = out or sys.stderr
        self._last_error = ""

    def say(self, message: str) -> None:
        print(f"[aiseki {time.strftime('%H:%M:%S')}] {message}", file=self.out, flush=True)

    def run(self) -> int:
        """Wait for admission, run the command; returns its exit code (128+N for signal N)."""
        self.say(f"job {self.job.id} queued ({describe(self.job)})")
        waker = Waker()
        try:
            admitted = self._wait(waker)
            if isinstance(admitted, int):
                return admitted
            return self._execute(admitted, waker)
        finally:
            waker.close()

    def _refresh(self, force: bool = False) -> None:
        try:
            self.sched.refresh(force=force)
        except (BackendError, OSError) as exc:  # e.g. a driver hiccup or a full disk: retry, never drop the job
            if str(exc) != self._last_error:  # report each distinct failure once, not every retry
                self.say(f"scheduling pass failed ({exc}); retrying")
            self._last_error = str(exc)
        else:
            self._last_error = ""

    def _wait(self, waker: Waker) -> Job | int:
        """Wait for admission. Returns the admitted job, or an exit code if cancelled."""
        job_id = self.job.id
        self._refresh(force=True)
        last_reason, last_report, holding = "", 0.0, False
        while True:
            state = self.sched.ledger.read()
            job = state.jobs.get(job_id)
            if job is None:
                self.say(f"job {job_id} was removed from the queue (cancelled) before it started")
                return 128 + signal.SIGTERM
            if job.state is State.ADMITTED:
                return job
            now = time.monotonic()
            if job.reason and (
                (job.reason != last_reason and now - last_report > 60) or now - last_report > WAIT_REPORT_EVERY
            ):
                self.say(f"job {job_id} waiting: {job.reason}")
                last_reason, last_report = job.reason, now
            if job.hold and not holding:
                self.say(
                    f"job {job_id} waited past the age limit: GPU {','.join(map(str, job.hold))} now drains for it"
                )
                holding = True
            for sig in waker.wait(WAIT_INTERVAL):
                self.sched._remove_waiting(job_id)
                self.say(f"job {job_id} cancelled ({signal.Signals(sig).name}) before it started")
                return 128 + sig
            # Running jobs poll anyway; among waiting ones only the first ready job does, unless polling has stalled.
            # The others never load NVML, which keeps a long queue light (about half the memory per waiting job).
            ready = [i for i, j in state.jobs.items() if j.state is State.WAITING and not j.waiting_on_deps]
            first = min(ready) if ready else min(i for i, j in state.jobs.items() if j.state is State.WAITING)
            if job_id == first or time.time() - state.pass_time > STALL_POLLS * self.sched.settings.poll:
                self._refresh()

    def _execute(self, job: Job, waker: Waker) -> int:
        env = {**job_environment(os.environ, sys.prefix), **seat_env(self.sched, job)}
        reserved = ", ".join(f"GPU{g} {fmt_gib(m)}" for g, m in job.reserved.items())
        self.say(f"job {job.id} starting on {reserved} after {time.time() - job.submitted:.1f}s")
        session = self.sched.settings.isolate == "session"
        try:
            child = subprocess.Popen(job.cmd, cwd=job.cwd, env=env, **_isolation(session))
        except OSError as exc:
            self.say(f"job {job.id} could not start: {exc}")
            self.sched._finish(job.id, 127)
            return 127
        command = procs.ref(child.pid) or procs.ProcRef(child.pid, "")  # "": it exited already
        self.sched._mark_started(job.id, command, session)
        code, timed_out = self._watch(job, child, waker)
        self.sched._finish(job.id, code, timed_out=timed_out)
        self.say(f"job {job.id} finished: exit {code}" + (" (timed out)" if timed_out else ""))
        return code

    def _watch(self, job: Job, child: subprocess.Popen[bytes], waker: Waker) -> tuple[int, bool]:
        """Wait for the command, forwarding stop signals and applying time/memory limits; then stop leftovers."""
        poll = self.sched.settings.poll
        grace = self.sched.settings.grace
        deadline_at = time.monotonic() + job.time_limit if job.time_limit is not None else None
        kill_at: float | None = None
        timed_out = False
        warned: list[int] = []
        while child.poll() is None:
            wait_for = poll
            if kill_at is None and deadline_at is not None:
                wait_for = min(wait_for, max(0.0, deadline_at - time.monotonic()))
            elif kill_at is not None and kill_at < float("inf"):
                wait_for = min(wait_for, max(0.0, kill_at - time.monotonic()))
            for sig in waker.wait(wait_for):
                self.say(f"job {job.id}: {signal.Signals(sig).name} received, stopping the job")
                _signal_group(child.pid, signal.SIGTERM if sig == signal.SIGHUP else sig)
                kill_at = kill_at or time.monotonic() + grace
            if child.poll() is not None:
                break
            if deadline_at is not None and kill_at is None and time.monotonic() >= deadline_at:
                assert job.time_limit is not None
                self.say(f"job {job.id} reached its time limit ({fmt_duration(job.time_limit)}): SIGTERM")
                _signal_group(child.pid, signal.SIGTERM)
                kill_at = time.monotonic() + grace
                timed_out = True
            if kill_at is not None and time.monotonic() >= kill_at:
                self.say(f"job {job.id} still running {grace:.0f}s after SIGTERM: SIGKILL")
                _signal_group(child.pid, signal.SIGKILL)
                kill_at = float("inf")
            self._refresh()
            current = self.sched.job(job.id)
            if current is None:
                continue
            if current.exceeded and current.exceeded != warned:
                detail = ", ".join(
                    f"GPU{g} {fmt_gib(current.usage.get(g))} > {fmt_gib(current.reserved.get(g, 0.0))}"
                    for g in current.exceeded
                )
                self.say(f"job {job.id} uses more than it reserved: {detail} (action: {current.on_exceed})")
                warned = current.exceeded
            if current.kill and kill_at is None:
                self.say(f"job {job.id} is over its reservation and on_exceed=kill: SIGTERM")
                _signal_group(child.pid, signal.SIGTERM)
                kill_at = time.monotonic() + grace
        code = child.returncode
        if procs.group_alive(child.pid):  # leftovers (workers, servers) still hold memory: stop them too
            _signal_group(child.pid, signal.SIGTERM)
            deadline = time.monotonic() + grace
            while procs.group_alive(child.pid) and time.monotonic() < deadline:
                waker.wait(0.2)
            if procs.group_alive(child.pid):
                _signal_group(child.pid, signal.SIGKILL)
        return (128 - code if code < 0 else code), timed_out


def _isolation(session: bool) -> dict[str, Any]:
    """Popen arguments that make the child the leader of a new session, or only of a new process group."""
    if session:
        return {"start_new_session": True}
    if sys.version_info >= (3, 11):
        return {"process_group": 0}
    return {"preexec_fn": os.setpgrp}  # Python 3.10: no process_group argument


def _signal_group(pgid: int, sig: int) -> None:
    with suppress(ProcessLookupError, PermissionError):
        os.killpg(pgid, sig)


# -- detached jobs ------------------------------------------------------------------------------------------------


def spawn_detached(sched: Scheduler, spec: JobSpec, unique: bool = False) -> int:
    """Start a background supervisor for ``spec``; returns the job id once it is registered."""
    request = {"home": str(sched.home), "settings": asdict(sched.settings), "spec": spec.to_dict(), "unique": unique}
    payload = json.dumps(request)
    proc = subprocess.Popen(
        [sys.executable, "-m", "aiseki.supervisor"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd=spec.cwd,
        text=True,
        **_isolation(sched.settings.isolate == "session"),
    )
    assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None
    proc.stdin.write(payload)
    proc.stdin.close()
    line = proc.stdout.readline()
    proc.stdout.close()
    try:
        reply = json.loads(line)
    except json.JSONDecodeError:
        proc.wait()
        raise RuntimeError(f"aiseki supervisor failed to start: {proc.stderr.read().strip() or line!r}") from None
    proc.stderr.close()
    proc.wait()  # the intermediate process exits at once; the supervisor runs on as its child
    if "error" in reply:
        kind = reply.get("type")
        if kind == "backend":
            raise BackendError(reply["error"])
        if kind == "os":
            raise OSError(reply["error"])
        raise ValueError(reply["error"])
    return int(reply["id"])


def _detached_main() -> int:
    """Entry point of ``python -m aiseki.supervisor``: register, report the id on stdout, then supervise.

    It forks once first, so the supervisor is not a child of the submitting process (no zombie there).
    """
    if os.fork() > 0:
        os._exit(0)
    request = json.loads(sys.stdin.read())
    sched = Scheduler(request["home"], settings=Settings().with_values(request["settings"]))
    spec = JobSpec(**request["spec"])
    try:
        job = sched._register(spec, procs.current(), unique=request["unique"])
    except DuplicateJob as duplicate:
        _reply({"id": duplicate.job_id})
        return 0
    except BackendError as exc:
        _reply({"error": str(exc), "type": "backend"})
        return 2
    except OSError as exc:
        _reply({"error": str(exc), "type": "os"})
        return 2
    except ValueError as exc:
        _reply({"error": str(exc), "type": "value"})
        return 2
    log = sched.ledger.log_path(job.id)
    sched._set_log(job.id, str(log))
    _reply({"id": job.id})
    fd = os.open(log, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    devnull = os.open(os.devnull, os.O_RDONLY)
    os.dup2(devnull, 0)
    os.dup2(fd, 1)
    os.dup2(fd, 2)
    os.close(fd)
    os.close(devnull)
    print(f"command: {shlex.join(job.cmd)}", flush=True)
    return Supervisor(sched, job, out=sys.stdout).run()


def _reply(message: dict[str, Any]) -> None:
    """Tell the submitter the outcome. It may be gone already (Ctrl-C, a dropped SSH session): the job goes on."""
    with suppress(BrokenPipeError):
        print(json.dumps(message), flush=True)


# -- in-process reservations --------------------------------------------------------------------------------------


@contextmanager
def hold_seat(sched: Scheduler, spec: JobSpec, timeout: float | None) -> Iterator[Seat]:
    """Register this process as a job, wait for admission, keep polling while held, release on exit."""
    me = procs.current()
    if any(j.root == me for j in sched.ledger.read().jobs.values()):
        raise RuntimeError("this process already holds a aiseki reservation; release it first")
    if (spec.on_exceed or sched.settings.on_exceed) == "kill":
        spec.on_exceed = "block"  # nobody supervises this process: it cannot be stopped on its behalf
    job = sched._register(spec, me, root=me)
    deadline = None if timeout is None else time.monotonic() + timeout
    try:
        sched.refresh(force=True)
        while True:
            current = sched.job(job.id)
            if current is None:
                raise RuntimeError(f"reservation {job.id} was cancelled")
            if current.state is State.ADMITTED:
                break
            if deadline is not None and time.monotonic() > deadline:
                raise TimeoutError(
                    f"no room for {fmt_gib(job.mem)} x {job.gpus} GPU within {timeout}s: {current.reason}"
                )
            time.sleep(WAIT_INTERVAL)
            sched.refresh()
    except BaseException:
        sched._remove_waiting(job.id)
        raise
    sched._mark_started(job.id)
    seat = Seat(current.id, current.assigned, current.reserved, seat_env(sched, current))
    stop = threading.Event()
    monitor = threading.Thread(target=_monitor_seat, args=(sched, job.id, stop), daemon=True, name="aiseki-monitor")
    monitor.start()
    try:
        yield seat
    finally:
        stop.set()
        monitor.join()
        sched._finish(job.id, 0)


def _monitor_seat(sched: Scheduler, job_id: int, stop: threading.Event) -> None:
    warned = False
    while not stop.wait(sched.settings.poll):
        try:
            sched.refresh()
        except BackendError:
            continue
        job = sched.job(job_id)
        if job is not None and job.exceeded and not warned:
            usage = ", ".join(f"GPU{g} {fmt_gib(job.usage.get(g))}" for g in job.exceeded)
            logger.warning("aiseki reservation %d uses more than it reserved: %s", job_id, usage)
            warned = True


if __name__ == "__main__":
    sys.exit(_detached_main())
