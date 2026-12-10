"""The scheduler: registration, scheduling passes, job completion, status, cancellation.

There is no daemon. Every aiseki process (a waiting or running job's supervisor, ``status``) may run a scheduling
pass; a non-blocking lock elects one poller at a time and a pass only runs when the last one is older than
``settings.poll`` seconds, so the GPU is queried about once per ``poll`` however many jobs wait. A pass holds the
ledger lock while it queries the GPU, prunes dead jobs, attributes GPU processes to jobs, plans
(:mod:`aiseki.policy`) and writes the result. Registrations and completions force a pass, so a job that fits
starts at once.
"""

from __future__ import annotations

import os
import signal
import sys
import time
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from aiseki import procs
from aiseki.backends import Backend, BackendError, Snapshot, open_backend
from aiseki.jobs import Job, State
from aiseki.ledger import Ledger, LedgerCorrupt, LedgerState
from aiseki.policy import INVISIBLE, OUTSIDE, Plan, plan
from aiseki.settings import Settings, default_home, load_settings
from aiseki.spec import JobSpec, record_peak, resolve_mem
from aiseki.units import fmt_gib

ANCESTRY_DEPTH = 64
WAIT_INTERVAL = 0.5
"""Seconds between ledger reads while waiting for a job (admission or completion)."""
BLIND_GIB = 1.0
"""Memory without any visible process above which a GPU is reported as blind (container)."""


@dataclass
class Status:
    """A point-in-time view: GPUs (``policy.GpuView`` dicts), active and waiting jobs, recently finished jobs."""

    gpus: list[dict[str, Any]]
    others: list[dict[str, Any]]
    """Visible GPU processes outside aiseki (gpu, pid, user, mem)."""
    jobs: list[Job]
    finished: list[dict[str, Any]]
    source: str
    time: float
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable dictionary of this status snapshot."""
        return {
            "time": self.time,
            "source": self.source,
            "gpus": self.gpus,
            "others": self.others,
            "jobs": [j.to_dict() for j in self.jobs],
            "finished": self.finished,
            "warnings": self.warnings,
        }


class Scheduler:
    """Entry point of the Python API.

    >>> sched = Scheduler()                                    # doctest: +SKIP
    >>> sched.run(["python", "train.py"], mem="30G")           # blocks; returns the exit code    # doctest: +SKIP
    >>> job_id = sched.submit(["python", "eval.py"], mem="auto", name="eval")                     # doctest: +SKIP
    >>> with sched.reserve(mem="20G") as seat:                  # in-process reservation          # doctest: +SKIP
    ...     seat.apply_env()                                    # CUDA_VISIBLE_DEVICES etc.
    """

    def __init__(
        self,
        home: str | os.PathLike[str] | None = None,
        *,
        settings: Settings | None = None,
        gpu_backend: Backend | None = None,
        **overrides: Any,
    ) -> None:
        """Open the queue at ``home`` (default ``$AISEKI_HOME`` or ``~/.local/state/aiseki``).

        Settings are loaded from defaults, ``<home>/config.json``, ``AISEKI_*`` environment variables, and
        ``**overrides`` (or from ``settings`` with ``**overrides`` applied). Raises :exc:`ValueError` on an unknown
        or invalid setting. Pass ``gpu_backend`` to use a custom :class:`aiseki.backends.Backend`.
        """
        self.home = Path(home).expanduser() if home is not None else default_home()
        self.ledger = Ledger(self.home)
        self.settings = settings.with_values(overrides) if settings else load_settings(self.home, overrides)
        self._backend = gpu_backend

    @property
    def backend(self) -> Backend:
        """The GPU backend, opened lazily on first use."""
        if self._backend is None:
            self._backend = open_backend(self.settings.backend)
        return self._backend

    # -- scheduling passes -----------------------------------------------------------------------------------------

    def refresh(self, force: bool = False) -> bool:
        """Run a scheduling pass if the last one is older than ``poll`` (always if ``force``). Returns True if one ran.

        Raises :exc:`aiseki.backends.BackendError` if the GPU query fails.
        """
        if not force and not self._stale():
            return False
        with self.ledger.lock("poll.lock", blocking=force) as acquired:
            if not acquired or (not force and not self._stale()):
                return False
            with self.ledger.transaction() as state:
                # Query inside the lock: a snapshot older than the ledger would show processes of jobs that
                # have just finished as someone else's.
                cancelled = self._pass(state, self.backend.snapshot())
            _signal_cancelled(cancelled)
        return True

    def _stale(self) -> bool:
        try:
            last = self.ledger.read().pass_time
        except LedgerCorrupt:
            return True
        return time.time() - last >= self.settings.poll

    def _pass(self, state: LedgerState, snapshot: Snapshot) -> list[procs.ProcRef]:
        now = time.time()
        self._prune(state, now)
        cancelled = self._resolve_dependencies(state, now)
        jobs = list(state.jobs.values())
        owners = self._owners(snapshot, [j for j in jobs if j.active])
        snapshot = self._hold_outside_peaks(state, snapshot, owners, now)
        result = plan(jobs, snapshot, owners, self.settings, now)
        state.pass_time = now
        state.view = {
            "source": snapshot.source,
            "time": snapshot.time,
            "gpus": [v.to_dict() for v in result.gpus.values()],
            "others": _others(snapshot, owners),
        }
        for job in jobs:
            if job.active:
                self._record_usage(job, result)
        for job_id, admission in result.admit.items():
            job = state.jobs[job_id]
            job.state = State.ADMITTED
            job.assigned = admission.gpus
            job.reserved = admission.reserved
            job.admitted_at = now
            job.hold = None
            job.reason = ""
            mem = ", ".join(f"GPU{g} {fmt_gib(m)}" for g, m in admission.reserved.items())
            self.ledger.event(f"admit job {job.id} {job.name}: {mem} after {now - job.submitted:.1f}s")
        for job_id, targets in result.hold.items():
            job = state.jobs[job_id]
            if job.hold != targets:
                self.ledger.event(f"hold job {job.id} {job.name}: GPU {targets} drains for it")
            job.hold = targets
        for job_id, reason in result.reasons.items():
            state.jobs[job_id].reason = reason
        return cancelled

    def _resolve_dependencies(self, state: LedgerState, now: float) -> list[procs.ProcRef]:
        """Update waiting jobs blocked on ``after`` / ``after_any``: unblock ready ones, cancel failed chains."""
        if not any(j.waiting_on_deps for j in state.jobs.values()):
            return []
        history = {int(r["id"]): r for r in self.ledger.read_history() if "id" in r}
        cancelled: list[procs.ProcRef] = []
        changed = True
        while changed:
            changed = False
            for job in list(state.jobs.values()):
                if not job.waiting_on_deps:
                    continue
                failed: tuple[int, str] | None = None
                for dep in job.after:
                    if dep not in state.jobs:
                        rec = history.get(dep)
                        if rec is None:
                            failed = (dep, "was cancelled")
                            break
                        if rec.get("exit") != 0:
                            code = "lost" if rec.get("exit") is None else f"exit {rec['exit']}"
                            failed = (dep, f"failed ({code})")
                            break
                if failed is not None:
                    del state.jobs[job.id]
                    dep_id, detail = failed
                    self.ledger.event(f"cancel job {job.id} {job.name}: dependency job {dep_id} {detail}")
                    if job.supervisor is not None and job.supervisor != job.root:
                        cancelled.append(job.supervisor)
                    changed = True
                    continue
                pending = [d for d in sorted(set(job.after) | set(job.after_any)) if d in state.jobs]
                if not pending:
                    job.ready_at = now
                    job.reason = ""
                else:
                    job.reason = f"waiting for job {', '.join(map(str, pending))}"
        return cancelled

    def _hold_outside_peaks(
        self, state: LedgerState, snapshot: Snapshot, owners: dict[int, int], now: float
    ) -> Snapshot:
        """Count each visible outside process at its peak of the last ``hold`` seconds instead of its current usage.

        The extra memory is added to the GPU's ``used`` as well, so the accounting stays consistent.
        """
        outside = [(p, p.mem) for p in snapshot.processes if owners.get(p.pid) == OUTSIDE and p.mem is not None]
        tokens = procs.start_tokens(sorted({p.pid for p, _ in outside}))
        held: dict[str, dict[str, Any]] = {}
        for proc, mem in outside:
            key, token = f"{proc.pid}:{proc.gpu}", tokens.get(proc.pid, "")
            entry = state.held.get(key)
            if (
                entry is None
                or entry["start"] != token
                or now - entry["time"] > self.settings.hold
                or mem >= entry["mem"]
            ):
                entry = {"start": token, "mem": mem, "time": now}
            held[key] = entry
        state.held = held  # processes that left the GPU are forgotten
        extra: dict[int, float] = defaultdict(float)
        processes = []
        for proc in snapshot.processes:
            entry = held.get(f"{proc.pid}:{proc.gpu}")
            if entry is not None and proc.mem is not None:
                extra[proc.gpu] += entry["mem"] - proc.mem
                processes.append(replace(proc, mem=entry["mem"]))
            else:
                processes.append(proc)
        gpus = tuple(replace(g, used=min(g.total, g.used + extra[g.index])) for g in snapshot.gpus)
        return replace(snapshot, gpus=gpus, processes=tuple(processes))

    def _record_usage(self, job: Job, result: Plan) -> None:
        job.usage = result.usage.get(job.id, {})
        for g, used in job.usage.items():
            job.peak[g] = max(job.peak.get(g, 0.0), used)
        job.measured = job.measured or job.id in result.seen
        job.shared = job.shared or job.id in result.shared
        over = result.exceeded.get(job.id, [])
        if over and over != job.exceeded:
            detail = ", ".join(f"GPU{g} {fmt_gib(job.usage[g])} > {fmt_gib(job.reserved.get(g, 0.0))}" for g in over)
            self.ledger.event(f"exceed job {job.id} {job.name}: {detail} (action {job.on_exceed})")
        job.exceeded = over
        job.kill = job.kill or job.id in result.kill

    def _prune(self, state: LedgerState, now: float) -> None:
        """Drop waiting jobs whose supervisor died, finish running jobs whose processes are all gone."""
        refs = [r for j in state.jobs.values() for r in (j.supervisor, j.root) if r is not None]
        living = procs.alive(refs)
        for job in list(state.jobs.values()):
            supervisor_alive = job.supervisor in living
            if job.state is not State.RUNNING:
                if not supervisor_alive:
                    del state.jobs[job.id]
                    self.ledger.event(f"prune job {job.id} {job.name}: its aiseki process is gone ({job.state.value})")
                continue
            if supervisor_alive or job.root in living or (job.pgid is not None and procs.group_alive(job.pgid)):
                job.orphan = not supervisor_alive
                continue
            self._finish_locked(state, job, None, now)
        self._sweep_tmp()

    def _sweep_tmp(self) -> None:
        """Remove temporary files left by writers killed mid-write."""
        for path in self.home.glob(".*.tmp"):
            pid = path.name.rsplit(".", 2)[-2]
            if pid.isdigit() and not procs.pid_exists(int(pid)):
                path.unlink(missing_ok=True)

    @staticmethod
    def _owners(snapshot: Snapshot, active: list[Job]) -> dict[int, int]:
        """Map each GPU process to a job id (process group, session or ancestry), ``OUTSIDE`` or ``INVISIBLE``."""
        by_pgid = {j.pgid: j.id for j in active if j.pgid is not None}
        by_sid = {j.sid: j.id for j in active if j.sid is not None}
        by_root = {j.root.pid: j.id for j in active if j.root is not None}
        owners: dict[int, int] = {}
        unresolved = []
        for pid in {p.pid for p in snapshot.processes}:
            pgid = procs.pgid_of(pid)
            if pgid is None:
                owners[pid] = INVISIBLE
            elif pgid in by_pgid:
                owners[pid] = by_pgid[pgid]
            elif by_sid and (sid := procs.sid_of(pid)) in by_sid:
                owners[pid] = by_sid[sid]
            elif pid in by_root:
                owners[pid] = by_root[pid]
            else:
                owners[pid] = OUTSIDE
                unresolved.append(pid)
        if by_root and unresolved:  # walk up the process tree (processes that left the job's group)
            chain = {pid: pid for pid in unresolved}
            for _ in range(ANCESTRY_DEPTH):
                parents = procs.parents(list(set(chain.values())))
                chain = {pid: parents[cur] for pid, cur in chain.items() if parents.get(cur, 0) > 1}
                for pid, cur in list(chain.items()):
                    if cur in by_root:
                        owners[pid] = by_root[cur]
                        del chain[pid]
                if not chain:
                    break
        return owners

    # -- job lifecycle (used by supervisors and reservations) -------------------------------------------------------

    def _register(
        self, spec: JobSpec, supervisor: procs.ProcRef, root: procs.ProcRef | None = None, unique: bool = False
    ) -> Job:
        """Add a waiting job. Raises ValueError if the request can never fit on this machine, and with ``unique``
        :class:`DuplicateJob` if a job with the same key (name, else command line) is already queued or running."""
        with self.ledger.transaction() as state:
            if unique and (same := [j.id for j in state.jobs.values() if j.key == spec.key]):
                raise DuplicateJob(same[0])
            pending = self._check_dependencies(spec, state)
            mem, note = self._resolve(spec)
            now = time.time()
            job = Job(
                id=state.next_id,
                name=spec.display_name,
                key=spec.key,
                user=procs.user_name(),
                cmd=list(spec.cmd),
                cwd=spec.cwd,
                mem=mem,
                mem_spec=spec.mem,
                gpus=spec.gpus,
                gpu_ids=spec.gpu_ids,
                exclusive=spec.exclusive,
                priority=spec.priority,
                on_exceed=spec.on_exceed or self.settings.on_exceed,
                after=list(spec.after),
                after_any=list(spec.after_any),
                time_limit=float(spec.time_limit) if spec.time_limit is not None else None,
                submitted=now,
                ready_at=None if pending else now,
                reason=f"waiting for job {', '.join(map(str, pending))}" if pending else "",
                supervisor=supervisor,
                root=root,
                note=note,
                request=spec.to_dict(),
            )
            state.next_id += 1
            state.jobs[job.id] = job
        size = fmt_gib(mem) if mem is not None else "whole GPU"
        self.ledger.event(f"submit job {job.id} {job.name}: {size} x {job.gpus}" + (f" ({note})" if note else ""))
        return job

    def validate(self, spec: JobSpec) -> float | None:
        """Check whether ``spec`` can fit on this machine; returns its GiB per GPU (None: whole GPUs).

        Raises :exc:`ValueError` if it can never fit (or references a missing/failed dependency), or
        :exc:`aiseki.backends.BackendError` if the GPU query fails.
        """
        if spec.after or spec.after_any:
            try:
                state = self.ledger.read()
            except LedgerCorrupt:
                state = LedgerState()
            self._check_dependencies(spec, state)
        return self._resolve(spec)[0]

    def _check_dependencies(self, spec: JobSpec, state: LedgerState) -> list[int]:
        """Validate ``spec.after`` / ``spec.after_any`` against queue and history; returns still-queued ids."""
        deps = sorted(set(spec.after) | set(spec.after_any))
        if not deps:
            return []
        missing = [d for d in deps if d not in state.jobs]
        history = {int(r["id"]): r for r in self.ledger.read_history() if "id" in r} if missing else {}
        for dep in missing:
            rec = history.get(dep)
            if rec is None:
                raise ValueError(f"dependency job {dep} is not in the queue or history")
            if dep in spec.after and rec.get("exit") != 0:
                code = "lost" if rec.get("exit") is None else f"exit {rec['exit']}"
                raise ValueError(f"dependency job {dep} already failed ({code})")
        return [d for d in deps if d in state.jobs]

    def _resolve(self, spec: JobSpec) -> tuple[float | None, str]:
        mem, note = resolve_mem(spec, self.ledger.read_peaks(), self.settings)
        self._check_feasible(spec, mem, self._gpu_totals())
        return mem, note

    def _gpu_totals(self) -> dict[int, float]:
        try:
            view = self.ledger.read().view
        except LedgerCorrupt:
            view = {}
        if view.get("gpus"):
            return {int(g["index"]): float(g["total"]) for g in view["gpus"]}
        return {g.index: g.total for g in self.backend.snapshot().gpus}

    def _check_feasible(self, spec: JobSpec, mem: float | None, totals: dict[int, float]) -> None:
        managed = {g: t for g, t in totals.items() if self.settings.gpus is None or g in self.settings.gpus}
        allowed = {g: t for g, t in managed.items() if spec.gpu_ids is None or g in spec.gpu_ids}
        if spec.gpu_ids is not None and (missing := sorted(set(spec.gpu_ids) - set(managed))):
            raise ValueError(f"GPU {missing} not available (managed GPUs: {sorted(managed)})")
        if len(allowed) < spec.gpus:
            raise ValueError(f"the job needs {spec.gpus} GPUs but only {len(allowed)} are available")
        if mem is None:
            return
        capacity = sorted((t - self.settings.margin for t in allowed.values()), reverse=True)[spec.gpus - 1]
        if self.settings.budget is not None:
            capacity = min(capacity, self.settings.budget)
        if mem > capacity:
            raise ValueError(
                f"{fmt_gib(mem)} per GPU can never fit: at most {fmt_gib(capacity)} can be reserved "
                f"(GPU size minus margin {fmt_gib(self.settings.margin)}"
                + (f", budget {fmt_gib(self.settings.budget)})" if self.settings.budget is not None else ")")
            )

    def _mark_started(self, job_id: int, command: procs.ProcRef | None = None, session: bool = False) -> None:
        """Mark a job running. ``command`` is the job's process, leader of its process group (and of its session
        with ``session``); an in-process reservation has none (it was registered with its root)."""
        with self.ledger.transaction() as state:
            job = state.jobs.get(job_id)
            if job is None:
                return
            job.state = State.RUNNING
            job.started_at = time.time()
            if command is not None:
                job.root = command
                job.pgid = command.pid
                job.sid = command.pid if session else None

    def _finish(self, job_id: int, exit_code: int | None, *, timed_out: bool = False) -> None:
        """Release a job's reservation, record its history and peak, and admit what now fits."""
        with self.ledger.transaction() as state:
            job = state.jobs.get(job_id)
            if job is not None:
                self._finish_locked(state, job, exit_code, time.time(), timed_out=timed_out)
        with suppress(BackendError):  # if the GPU query fails, the next poller admits the waiting jobs
            self.refresh(force=True)

    def _finish_locked(
        self, state: LedgerState, job: Job, exit_code: int | None, now: float, *, timed_out: bool = False
    ) -> None:
        del state.jobs[job.id]
        if job.state is not State.RUNNING:
            self.ledger.event(f"cancel job {job.id} {job.name} ({job.state.value})")
            return
        peak = max(job.peak.values(), default=None) if job.measured else None
        seconds = now - (job.started_at or now)
        self.ledger.append_history(_history_record(job, exit_code, peak, now, timed_out=timed_out))
        if peak is not None:
            peaks = self.ledger.read_peaks()
            run = {"peak": peak, "gpus": job.peak, "exit": exit_code, "seconds": seconds, "end": now}
            record_peak(peaks, job.key, run)
            self.ledger.write_peaks(peaks)
        code = "lost (processes gone)" if exit_code is None else f"exit {exit_code}"
        if timed_out:
            code += " (timed out)"
        self.ledger.event(f"finish job {job.id} {job.name}: {code} after {seconds:.0f}s, peak {fmt_gib(peak)}")

    def _set_log(self, job_id: int, log: str) -> None:
        """Record the path of a detached job's log file."""
        with self.ledger.transaction() as state:
            if job_id in state.jobs:
                state.jobs[job_id].log = log

    def _remove_waiting(self, job_id: int) -> bool:
        """Remove a job that has not started. False if it already runs (or is gone)."""
        now = time.time()
        with self.ledger.transaction() as state:
            job = state.jobs.get(job_id)
            if job is None or job.state is State.RUNNING:
                return False
            self._finish_locked(state, job, None, now)
            cancelled = self._resolve_dependencies(state, now)
            unblocked = any(j.state is State.WAITING and not j.waiting_on_deps for j in state.jobs.values())
        _signal_cancelled(cancelled)
        if unblocked:
            with suppress(BackendError):
                self.refresh(force=True)
        return True

    # -- user-facing operations ---------------------------------------------------------------------------------------

    def job(self, job_id: int) -> Job | None:
        """The job's current ledger record, or None once it left the ledger."""
        try:
            return self.ledger.read().jobs.get(job_id)
        except LedgerCorrupt:
            return None

    def status(self, refresh: bool = True, finished: int = 0) -> Status:
        """Current GPUs and jobs (plus the last ``finished`` history records).

        ``refresh`` runs a pass first if the last one is stale; backend errors are reported in ``status.warnings``.
        """
        warnings = []
        if refresh:
            try:
                self.refresh()
            except BackendError as exc:
                warnings.append(f"GPU query failed: {exc}")
        state = self.ledger.read()
        view = state.view
        for gpu in view.get("gpus", []):
            if gpu["processes"] and gpu["visible"] < gpu["processes"]:
                warnings.append(
                    f"GPU{gpu['index']}: {gpu['processes'] - gpu['visible']} of {gpu['processes']} GPU processes are not "
                    "visible here (container or other PID namespace); their memory is counted as outside usage"
                )
            elif not gpu["processes"] and gpu["unexplained"] > BLIND_GIB:
                warnings.append(
                    f"GPU{gpu['index']}: {fmt_gib(gpu['unexplained'])} used but no GPU processes are visible (container?): "
                    "memory beyond our reservations is counted as outside usage; per-job usage cannot be measured"
                )
        if view and time.time() - float(view.get("time", 0)) > max(60.0, 10 * self.settings.poll):
            warnings.append(f"GPU view is {time.time() - float(view['time']):.0f}s old")
        jobs = sorted(state.jobs.values(), key=lambda j: (j.state is State.WAITING, j.id))
        return Status(
            gpus=view.get("gpus", []),
            others=view.get("others", []),
            jobs=jobs,
            finished=self.ledger.read_history(finished) if finished else [],
            source=str(view.get("source", "")),
            time=float(view.get("time", 0.0)),
            warnings=warnings,
        )

    def cancel(self, job_id: int, kill: bool = False) -> str:
        """Cancel a job: drop it if it has not started, else stop it (SIGTERM via its supervisor, which escalates to
        SIGKILL after ``grace``; ``kill``: SIGKILL at once). Returns what was done.

        Raises :exc:`KeyError` if ``job_id`` is not in the queue, or :exc:`PermissionError` if owned by another user.
        """
        job = self.job(job_id)
        if job is None:
            raise KeyError(f"no job {job_id} in the queue")
        # An in-process reservation is its own supervisor: it is signalled as the job's process below.
        supervisor = job.supervisor if job.supervisor != job.root else None
        if supervisor is not None and supervisor not in procs.alive([supervisor]):
            supervisor = None
        if job.state is not State.RUNNING:
            if self._remove_waiting(job_id) and supervisor is not None:
                os.kill(supervisor.pid, signal.SIGTERM)
            return f"job {job_id} removed from the queue"
        if supervisor is not None and not kill:
            os.kill(supervisor.pid, signal.SIGTERM)
            return f"job {job_id}: SIGTERM sent (SIGKILL after {self.settings.grace:.0f}s)"
        sig = signal.SIGKILL if kill else signal.SIGTERM
        if job.pgid is not None and procs.group_alive(job.pgid):
            os.killpg(job.pgid, sig)
            return f"job {job_id}: {sig.name} sent to its process group"
        if job.root is not None and job.root in procs.alive([job.root]):
            os.kill(job.root.pid, sig)
            return f"job {job_id}: {sig.name} sent to process {job.root.pid}"
        return f"job {job_id}: no live process found; it will be pruned"

    def wait(self, job_id: int, timeout: float | None = None) -> int | None:
        """Wait until the job leaves the queue; returns its exit code (None if it was cancelled before starting or
        its processes vanished). Raises TimeoutError after ``timeout`` seconds."""
        deadline = None if timeout is None else time.monotonic() + timeout
        while self.job(job_id) is not None:
            if deadline is not None and time.monotonic() > deadline:
                raise TimeoutError(f"job {job_id} still in the queue after {timeout:g}s")
            with suppress(BackendError):
                self.refresh()
            time.sleep(WAIT_INTERVAL)
        record = self.finished(job_id)
        return None if record is None else record["exit"]

    def finished(self, job_id: int) -> dict[str, Any] | None:
        """The history record of a finished job (None if unknown)."""
        return next((r for r in reversed(self.ledger.read_history()) if r.get("id") == job_id), None)

    def peaks(self) -> dict[str, Any]:
        """Measured peaks per job key (``--mem auto``)."""
        return self.ledger.read_peaks()

    def forget(self, key: str) -> bool:
        """Delete the measured peaks of a job key; True if there were any."""
        with self.ledger.transaction():
            peaks = self.ledger.read_peaks()
            if key not in peaks:
                return False
            del peaks[key]
            self.ledger.write_peaks(peaks)
            return True

    # -- running jobs -------------------------------------------------------------------------------------------------

    def run(self, cmd: list[str], *, unique: bool = False, **spec: Any) -> int | None:
        """Run a command when it fits, in this process (blocking); returns its exit code (``128 + N`` on signal ``N``,
        ``127`` if ``cmd`` cannot start). See :class:`JobSpec`.

        With ``unique``, if the same job (name, else command line) is already queued, wait for it instead (returns
        ``None`` if that job was cancelled before starting or lost). Raises :exc:`ValueError` if the request is
        invalid or can never fit, or :exc:`aiseki.backends.BackendError` if the GPU query fails.
        """
        from aiseki.supervisor import Supervisor

        try:
            job = self._register(JobSpec(cmd=list(cmd), **spec), procs.current(), unique=unique)
        except DuplicateJob as duplicate:
            return self.wait(duplicate.job_id)
        return Supervisor(self, job).run()

    def submit(self, cmd: list[str], *, unique: bool = False, **spec: Any) -> int:
        """Queue a command in the background (a detached supervisor process); returns the job id. See :class:`JobSpec`.

        With ``unique``, if the same job (name, else command line) is already queued, returns its id instead: a
        retried submission does not queue the work twice. Raises :exc:`ValueError` if the request is invalid or can
        never fit, :exc:`aiseki.backends.BackendError` if the GPU query fails, or :exc:`RuntimeError` if the
        supervisor process fails to start.
        """
        from aiseki.supervisor import spawn_detached

        return spawn_detached(self, JobSpec(cmd=list(cmd), **spec), unique)

    def retry(self, job_id: int) -> int:
        """Queue a finished job again (same request; the current environment). Returns the new job id.

        Raises :exc:`KeyError` if ``job_id`` is not in history, :exc:`ValueError` if its request can no longer fit,
        or :exc:`aiseki.backends.BackendError` if the GPU query fails.
        """
        record = self.finished(job_id)
        if record is None or not record.get("request"):
            raise KeyError(f"no finished job {job_id} in the history")
        return self.submit(**record["request"])

    @contextmanager
    def reserve(self, *, timeout: float | None = None, **spec: Any) -> Iterator[Seat]:
        """Reserve GPU memory for this process (e.g. before starting vLLM in-process); released on exit.

        Processes started by this one count towards the reservation. ``on_exceed=kill`` acts as ``block`` here:
        nothing supervises this process. Without a ``name``, measured peaks are keyed by this program's command line.
        Raises :exc:`ValueError` if the request is invalid or can never fit, :exc:`aiseki.backends.BackendError` if
        the GPU query fails, :exc:`TimeoutError` after ``timeout`` seconds, or :exc:`RuntimeError` if this process
        already holds a reservation or the reservation is cancelled while waiting.
        """
        from aiseki.supervisor import hold_seat

        with hold_seat(self, JobSpec(cmd=[sys.executable, *sys.argv], **spec), timeout) as seat:
            yield seat


class DuplicateJob(Exception):
    """A ``unique`` submission matched a job that is already queued or running."""

    def __init__(self, job_id: int) -> None:
        super().__init__(f"the same job is already queued as job {job_id}")
        self.job_id = job_id


@dataclass
class Seat:
    """An admitted reservation: GPUs, GiB per GPU, and the environment a job should see."""

    job_id: int
    gpus: list[int]
    reserved: dict[int, float]
    env: dict[str, str]

    def apply_env(self) -> None:
        """Export the seat's environment (CUDA_VISIBLE_DEVICES, ...) into ``os.environ``; call before CUDA starts."""
        os.environ.update(self.env)


def _signal_cancelled(supervisors: list[procs.ProcRef]) -> None:
    """Wake waiting supervisors whose jobs were cancelled (e.g. by a failed dependency)."""
    me = os.getpid()
    for sup in procs.alive(supervisors):
        if sup.pid != me:
            with suppress(ProcessLookupError, PermissionError):
                os.kill(sup.pid, signal.SIGTERM)


def _history_record(
    job: Job, exit_code: int | None, peak: float | None, now: float, *, timed_out: bool = False
) -> dict[str, Any]:
    return {
        "id": job.id,
        "name": job.name,
        "key": job.key,
        "cmd": job.cmd,
        "mem_spec": job.mem_spec,
        "reserved": job.reserved,
        "gpus": job.assigned,
        "submitted": job.submitted,
        "started": job.started_at,
        "ended": now,
        "exit": exit_code,
        "peak": peak,
        "peak_per_gpu": job.peak if job.measured else None,
        "exceeded": bool(job.exceeded) or job.kill,
        "killed": job.kill,
        "timed_out": timed_out,
        "shared": job.shared,
        "log": job.log,
        "user": job.user,
        "request": job.request,
    }


def _others(snapshot: Snapshot, owners: dict[int, int]) -> list[dict[str, Any]]:
    """Visible GPU processes outside aiseki, largest first: who else uses the GPUs."""
    outside = [p for p in snapshot.processes if owners.get(p.pid) == OUTSIDE]
    users = procs.owners(sorted({p.pid for p in outside}))
    rows = [{"gpu": p.gpu, "pid": p.pid, "user": users.get(p.pid, "?"), "mem": p.mem} for p in outside]
    return sorted(rows, key=lambda r: (r["gpu"], -(r["mem"] or 0.0)))
