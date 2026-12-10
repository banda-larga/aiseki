"""The scheduling policy: a pure function from (jobs, GPU snapshot, process owners, settings, time) to a plan.

Accounting, per GPU ``g`` (GiB):

* ``use[j]``: memory of the processes attributed to our job ``j`` (visible to this machine);
* ``outside_vis``: memory of visible processes that belong to no job (colleagues, unregistered jobs);
* ``unexplained = used - sum(use) - outside_vis``: memory the driver reports without a visible owner (processes
  in another PID namespace, driver overhead, a process whose usage the driver does not report);
* ``ours = sum(max(reserved[j], use[j]))``: a job counts for its reservation, or for its usage when it is over;
* ``outside = outside_vis + max(0, unexplained - sum(max(0, reserved[j] - use[j])))``: unexplained memory is first
  assumed to be our own jobs' not-yet-visible usage, up to their reservations; the rest is someone else's;
* ``free = total - ours - outside - margin`` (and at most ``budget - ours``).

When every process is visible this is "reservations plus real outside usage". When none is (some containers), it
becomes ``max(sum of reservations, used)``: still safe, and ``status`` says so.

Queue order: jobs that waited longer than ``age`` first (oldest first), then by priority, then FIFO. Each job is
admitted if it fits now (best fit: the GPUs with the least free memory that still fit, to keep large holes for
large jobs). A job that does not fit and has aged *holds* its memory on fixed target GPUs: the jobs after it in
the queue see that memory as taken, so they cannot delay it any more and the GPUs drain for it. Before a job ages,
later jobs may backfill around it; ``age=0`` gives strict first-come-first-served with backfill only into gaps no
earlier job is waiting for.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import asdict, dataclass, field

from aiseki.backends import Snapshot
from aiseki.jobs import Job, State
from aiseki.settings import Settings
from aiseki.units import fmt_gib

INVISIBLE = -1
"""Owner value for a process this machine cannot see."""
OUTSIDE = 0
"""Owner value for a visible process that belongs to no job."""
MIN_WHOLE = 1.0
"""A ``--mem all`` job needs at least this much free memory (GiB) on each GPU."""


@dataclass
class GpuView:
    """One GPU's accounting in a pass (GiB)."""

    index: int
    name: str
    total: float
    used: float
    ours: float
    outside: float
    free: float
    processes: int
    visible: int
    unexplained: float
    """Memory without a visible owner (counted as outside beyond our reservations' slack)."""
    managed: bool
    blocked: str = ""
    """Why no new job may start here, if so."""

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass
class Admission:
    gpus: list[int]
    reserved: dict[int, float]


@dataclass
class Plan:
    gpus: dict[int, GpuView] = field(default_factory=dict)
    admit: dict[int, Admission] = field(default_factory=dict)
    hold: dict[int, list[int]] = field(default_factory=dict)
    reasons: dict[int, str] = field(default_factory=dict)
    usage: dict[int, dict[int, float]] = field(default_factory=dict)
    """Observed usage per active job and GPU."""
    seen: set[int] = field(default_factory=set)
    """Active jobs with at least one process visible on a GPU."""
    exceeded: dict[int, list[int]] = field(default_factory=dict)
    kill: set[int] = field(default_factory=set)
    shared: set[int] = field(default_factory=set)
    """Running jobs with another process on one of their GPUs."""


@dataclass
class _Observed:
    """What the snapshot's processes say, per GPU."""

    use: dict[int, dict[int, float]] = field(default_factory=lambda: defaultdict(lambda: defaultdict(float)))
    """GPU -> job -> GiB used by the job's processes."""
    present: dict[int, set[int]] = field(default_factory=lambda: defaultdict(set))
    """GPU -> jobs with a process there."""
    outside: dict[int, float] = field(default_factory=lambda: defaultdict(float))
    """GPU -> GiB of visible processes that belong to no job."""
    strangers: dict[int, int] = field(default_factory=lambda: defaultdict(int))
    """GPU -> number of visible processes that belong to no job."""
    processes: dict[int, int] = field(default_factory=lambda: defaultdict(int))
    visible: dict[int, int] = field(default_factory=lambda: defaultdict(int))


def is_aged(job: Job, settings: Settings, now: float) -> bool:
    since = job.ready_at if job.ready_at is not None else job.submitted
    return now - since >= settings.age


def queue_order(jobs: list[Job], settings: Settings, now: float) -> list[Job]:
    """Waiting jobs in scheduling order: aged jobs oldest first, then by priority (high first), then FIFO."""

    def key(job: Job) -> tuple[bool, int, float, int]:
        aged = is_aged(job, settings, now)
        since = job.ready_at if job.ready_at is not None else job.submitted
        return (not aged, 0 if aged else -job.priority, since, job.id)

    return sorted((j for j in jobs if j.state is State.WAITING and not j.waiting_on_deps), key=key)


def plan(jobs: list[Job], snapshot: Snapshot, owners: dict[int, int], settings: Settings, now: float) -> Plan:
    """Decide admissions, holds and limits for one scheduling pass.

    ``owners`` maps each PID in the snapshot to a job id, ``OUTSIDE`` or ``INVISIBLE``.
    """
    active = [j for j in jobs if j.active]
    seen = _observe(snapshot, owners, {j.id for j in active})
    result = Plan(seen={j for js in seen.present.values() for j in js})
    for job in active:
        result.usage[job.id] = {g: seen.use[g][job.id] for g, js in seen.present.items() if job.id in js}
    occupants = _account(snapshot, active, seen, settings, result)
    _apply_limits(active, seen, occupants, result, settings)
    _walk_queue(jobs, occupants, result, settings, now)
    return result


def _observe(snapshot: Snapshot, owners: dict[int, int], active: set[int]) -> _Observed:
    seen = _Observed()
    for proc in snapshot.processes:
        owner = owners.get(proc.pid, INVISIBLE)
        seen.processes[proc.gpu] += 1
        if owner == INVISIBLE:
            continue
        seen.visible[proc.gpu] += 1
        if owner in active:
            seen.present[proc.gpu].add(owner)
            seen.use[proc.gpu][owner] += proc.mem or 0.0
        else:
            seen.strangers[proc.gpu] += 1
            seen.outside[proc.gpu] += proc.mem or 0.0
    return seen


def _account(
    snapshot: Snapshot, active: list[Job], seen: _Observed, settings: Settings, result: Plan
) -> dict[int, set[int]]:
    """Fill ``result.gpus``; returns the active jobs reserving or using each GPU."""
    occupants: dict[int, set[int]] = defaultdict(set)
    for gpu in snapshot.gpus:
        g = gpu.index
        ours = slack = 0.0
        for job in active:
            reserved = job.reserved.get(g, 0.0)
            used = seen.use[g].get(job.id, 0.0)
            if reserved > 0 or job.id in seen.present[g]:
                occupants[g].add(job.id)
            ours += max(reserved, used)
            slack += max(0.0, reserved - used)
        unexplained = max(0.0, gpu.used - sum(seen.use[g].values()) - seen.outside[g])
        outside = seen.outside[g] + max(0.0, unexplained - slack)
        free = gpu.total - ours - outside - settings.margin
        if settings.budget is not None:
            free = min(free, settings.budget - ours)
        result.gpus[g] = GpuView(
            index=g,
            name=gpu.name,
            total=gpu.total,
            used=gpu.used,
            ours=ours,
            outside=outside,
            free=free,
            processes=seen.processes[g],
            visible=seen.visible[g],
            unexplained=unexplained,
            managed=settings.gpus is None or g in settings.gpus,
        )
    return occupants


def _apply_limits(
    active: list[Job], seen: _Observed, occupants: dict[int, set[int]], result: Plan, settings: Settings
) -> None:
    """Flag jobs over their reservation (and act on it), jobs sharing a GPU, and GPUs closed to new jobs."""
    for job in active:
        if job.exclusive_gpu:
            for g in job.assigned:
                if g in result.gpus:  # a GPU can vanish from the driver's list
                    result.gpus[g].blocked = f"exclusive job {job.id}"
        if job.state is not State.RUNNING:
            continue
        usage = result.usage[job.id]
        over = sorted(g for g, used in usage.items() if used > job.reserved.get(g, 0.0) + settings.tolerance)
        if over:
            result.exceeded[job.id] = over
            if job.on_exceed == "kill":
                result.kill.add(job.id)
            elif job.on_exceed == "block":
                for g in over:
                    result.gpus[g].blocked = f"job {job.id} is over its reservation"
        if any(len(occupants[g]) > 1 or seen.strangers[g] for g in job.assigned):
            result.shared.add(job.id)


def _walk_queue(jobs: list[Job], occupants: dict[int, set[int]], result: Plan, settings: Settings, now: float) -> None:
    """Admit what fits (in queue order), let aged jobs hold their memory, record why the others wait."""
    free = {g: v.free for g, v in result.gpus.items() if v.managed}
    blocked = {g: v.blocked for g, v in result.gpus.items() if v.managed and v.blocked}
    occupied = {g for g, js in occupants.items() if js}

    for job in queue_order(jobs, settings, now):
        allowed = [g for g in free if job.gpu_ids is None or g in job.gpu_ids]
        candidates = [g for g in allowed if g not in blocked and not (job.exclusive_gpu and g in occupied)]
        need = job.mem if job.mem is not None else MIN_WHOLE
        fits = [g for g in candidates if free[g] >= need]
        if len(fits) >= job.gpus:
            admission = _place(job, fits, free)
            result.admit[job.id] = admission
            for g, mem in admission.reserved.items():
                free[g] -= mem
                occupied.add(g)
                if job.exclusive_gpu:
                    blocked[g] = f"exclusive job {job.id}"
            continue
        reason = _reason(job, allowed, candidates, free, blocked)
        if is_aged(job, settings, now) and len(allowed) >= job.gpus:
            targets = _hold_targets(job, allowed, free, occupied)
            result.hold[job.id] = targets
            for g in targets:
                if job.exclusive_gpu:
                    blocked[g] = f"held by job {job.id}"
                else:
                    free[g] -= need
            reason = f"holding GPU {','.join(map(str, targets))} (waited past age); {reason}"
        result.reasons[job.id] = reason


def _place(job: Job, fits: list[int], free: dict[int, float]) -> Admission:
    """Best fit: the fullest GPUs that fit; whole-GPU jobs take the emptiest ones and all their free memory."""
    if job.mem is None:
        chosen = sorted(fits, key=lambda g: (-free[g], g))[: job.gpus]
        return Admission(sorted(chosen), {g: math.floor(free[g] * 4) / 4 for g in sorted(chosen)})
    mem = job.mem
    chosen = sorted(fits, key=lambda g: (free[g] - mem, g))[: job.gpus]
    return Admission(sorted(chosen), dict.fromkeys(sorted(chosen), mem))


def _hold_targets(job: Job, allowed: list[int], free: dict[int, float], occupied: set[int]) -> list[int]:
    """The GPUs an aged job drains: kept from earlier passes, else those that will fit it soonest."""
    if job.hold and len(job.hold) == job.gpus and set(job.hold) <= set(allowed):
        return job.hold
    soonest = sorted(allowed, key=lambda g: (job.exclusive_gpu and g in occupied, -free[g], g))
    return sorted(soonest[: job.gpus])


def _reason(
    job: Job, allowed: list[int], candidates: list[int], free: dict[int, float], blocked: dict[int, str]
) -> str:
    want = f"{job.gpus} GPUs" if job.gpus > 1 else "1 GPU"
    if len(allowed) < job.gpus:
        return f"needs {want} but only {len(allowed)} allowed"
    if len(candidates) < job.gpus:
        if job.exclusive_gpu and sum(g not in blocked for g in allowed) >= job.gpus:
            return f"needs {want} with no other aiseki job"
        return f"needs {want}; blocked: " + "; ".join(sorted({blocked[g] for g in allowed if g in blocked}))
    best = sorted(candidates, key=lambda g: -free[g])[: job.gpus]
    have = ", ".join(f"GPU{g} {fmt_gib(max(free[g], 0.0))}" for g in best)
    need = fmt_gib(job.mem) if job.mem is not None else "a whole GPU"
    return f"needs {need} on {want}; most free: {have}"
