"""No starvation: a discrete-event simulation of a saturated machine, driven by the real policy.

A steady stream of small jobs keeps every GPU busy. Without aging, greedy backfill starts a small job whenever one
finishes, so a large job never sees enough free memory. With aging, the large job waits at most ``age`` plus the
longest run of the jobs already started when it aged (they are never preempted). The capacity invariant (sum of
reservations <= GPU size - margin) is checked at every step.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import pytest

from aiseki.backends import Gpu, GpuProcess, Snapshot
from aiseki.jobs import Job, State
from aiseki.policy import plan
from aiseki.settings import Settings

STEP = 5.0
MAX_SMALL_RUN = 300.0


@dataclass
class Result:
    big_wait: float | None
    max_committed: dict[int, float]


def simulate(seed: int, age: float, gpus: int, big_gpus: int, horizon: float = 30_000.0) -> Result:
    rng = random.Random(seed)
    settings = Settings(margin=2.0, age=age)
    totals = [80.0] * gpus
    jobs: dict[int, Job] = {}
    ends: dict[int, float] = {}
    big_id, big_submit = 1, 100.0
    next_id, next_arrival = 2, 0.0
    big_start = None
    max_committed = dict.fromkeys(range(gpus), 0.0)
    t = 0.0
    while t < horizon and big_start is None:
        for job_id in [j for j, end in ends.items() if end <= t]:
            del jobs[job_id], ends[job_id]
        while next_arrival <= t:  # small jobs: 10-30 GiB, 60-300 s, about 2 per minute per GPU
            jobs[next_id] = Job(
                next_id, "small", "small", "me", ["x"], "/", rng.uniform(10, 30), "x", submitted=next_arrival
            )
            next_id += 1
            next_arrival += rng.expovariate(gpus / 30.0)
        if t >= big_submit and big_id not in jobs:
            jobs[big_id] = Job(big_id, "big", "big", "me", ["x"], "/", 75.0, "75G", gpus=big_gpus, submitted=big_submit)
        used = [0.0] * gpus
        procs = []
        for job in jobs.values():
            for g, mem in job.reserved.items():
                used[g] += mem
                procs.append(GpuProcess(10_000 + job.id, g, mem))
        snapshot = Snapshot(
            tuple(Gpu(i, str(i), "sim", totals[i], used[i]) for i in range(gpus)), tuple(procs), "sim", t
        )
        owners = {10_000 + j: j for j in jobs}
        result = plan(list(jobs.values()), snapshot, owners, settings, t)
        for job_id, admission in result.admit.items():
            job = jobs[job_id]
            job.state, job.assigned, job.reserved = State.RUNNING, admission.gpus, admission.reserved
            ends[job_id] = t + (100.0 if job_id == big_id else rng.uniform(60, MAX_SMALL_RUN))
            if job_id == big_id:
                big_start = t
        for job_id, targets in result.hold.items():
            jobs[job_id].hold = targets
        for g in range(gpus):
            committed = sum(j.reserved.get(g, 0.0) for j in jobs.values())
            max_committed[g] = max(max_committed[g], committed)
        t += STEP
    return Result(None if big_start is None else big_start - big_submit, max_committed)


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize(("gpus", "big_gpus"), [(1, 1), (2, 1), (4, 2)])
def test_aging_bounds_the_wait_of_a_large_job(seed: int, gpus: int, big_gpus: int) -> None:
    age = 600.0
    result = simulate(seed, age=age, gpus=gpus, big_gpus=big_gpus)
    assert result.big_wait is not None
    assert result.big_wait <= age + MAX_SMALL_RUN + 2 * STEP
    assert all(c <= 78.0 + 1e-9 for c in result.max_committed.values())


@pytest.mark.parametrize("seed", range(3))
def test_without_aging_the_large_job_starves(seed: int) -> None:
    """The control: the same load with aging disabled starves the large job, so the test above is meaningful."""
    result = simulate(seed, age=1e12, gpus=2, big_gpus=1, horizon=20_000.0)
    assert result.big_wait is None or result.big_wait > 5_000
