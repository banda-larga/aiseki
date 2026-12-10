"""The scheduling policy as a pure function: accounting, admission, placement, fairness, limits."""

from __future__ import annotations

import time
from typing import Any

import pytest

from aiseki.backends import Gpu, GpuProcess, Snapshot
from aiseki.jobs import Job, State
from aiseki.policy import INVISIBLE, OUTSIDE, plan, queue_order
from aiseki.settings import Settings

NOW = 1_000_000.0


def job(id: int, mem: float | None, state: State = State.WAITING, **kw: Any) -> Job:
    kw.setdefault("submitted", NOW - 1)
    return Job(
        id=id, name=f"j{id}", key=f"j{id}", user="me", cmd=["x"], cwd="/", mem=mem, mem_spec=str(mem), state=state, **kw
    )


def running(id: int, mem: float, gpus: list[int], **kw: Any) -> Job:
    return job(id, mem, State.RUNNING, assigned=gpus, reserved=dict.fromkeys(gpus, mem), **kw)


def snap(
    totals: list[float], procs: list[tuple[int, int, float | None]] = (), extra: dict[int, float] | None = None
) -> Snapshot:
    """GPUs of the given sizes; ``procs`` are (pid, gpu, GiB); ``extra`` adds driver-reported memory without a process."""
    used = [0.0] * len(totals)
    for _, gpu, mem in procs:
        used[gpu] += mem or 0.0
    for gpu, mem in (extra or {}).items():
        used[gpu] += mem
    gpus = tuple(Gpu(i, f"GPU-{i}", "Test", t, used[i]) for i, t in enumerate(totals))
    return Snapshot(gpus, tuple(GpuProcess(p, g, m) for p, g, m in procs), "test", NOW)


S = Settings(margin=0.0, age=600.0)


def test_admits_when_reservations_plus_outside_usage_fit() -> None:
    jobs = [running(1, 30, [0]), job(2, 40), job(3, 50)]
    result = plan(jobs, snap([80], [(100, 0, 10.0)]), {100: OUTSIDE}, S, NOW)
    assert result.gpus[0].ours == 30 and result.gpus[0].outside == 10
    assert set(result.admit) == {2}  # 30 + 10 + 40 = 80 fits; 50 more does not
    assert "needs 50G" in result.reasons[3]


def test_margin_and_budget_limit_admission() -> None:
    assert not plan([job(1, 79)], snap([80]), {}, Settings(margin=2.0), NOW).admit
    assert plan([job(1, 78)], snap([80]), {}, Settings(margin=2.0), NOW).admit
    capped = Settings(margin=0.0, budget=8.0)
    assert not plan([running(1, 5, [0]), job(2, 4)], snap([80]), {}, capped, NOW).admit
    assert plan([running(1, 5, [0]), job(2, 3)], snap([80]), {}, capped, NOW).admit


def test_job_over_its_reservation_counts_for_its_usage() -> None:
    jobs = [running(1, 20, [0]), job(2, 50)]
    result = plan(jobs, snap([80], [(101, 0, 34.0)]), {101: 1}, S, NOW)
    assert result.gpus[0].ours == 34
    assert not result.admit  # 34 + 50 > 80 although 20 + 50 fits
    assert result.exceeded == {1: [0]}


def test_unexplained_memory_fills_our_slack_first_then_counts_as_outside() -> None:
    # Job 1 reserved 30 but its process is invisible (container); the driver reports 50 used in total.
    result = plan([running(1, 30, [0])], snap([80], extra={0: 50.0}), {}, S, NOW)
    gpu = result.gpus[0]
    assert gpu.ours == 30 and gpu.outside == 20 and gpu.free == 30
    # Fully blind: committed = max(reservations, used).
    assert plan([running(1, 30, [0])], snap([80], extra={0: 10.0}), {}, S, NOW).gpus[0].free == 50


def test_invisible_processes_are_counted_through_used_memory() -> None:
    result = plan([job(1, 60)], snap([80], [(7, 0, 30.0)]), {7: INVISIBLE}, S, NOW)
    assert result.gpus[0].visible == 0 and result.gpus[0].processes == 1
    assert result.gpus[0].outside == 30
    assert not result.admit


def test_best_fit_keeps_a_whole_gpu_for_a_large_job() -> None:
    jobs = [job(1, 40, submitted=NOW - 3), job(2, 40, submitted=NOW - 2), job(3, 70, submitted=NOW - 1)]
    result = plan(jobs, snap([80, 80]), {}, S, NOW)
    assert result.admit[1].gpus == result.admit[2].gpus  # both small jobs packed on one GPU
    assert result.admit[3].gpus != result.admit[1].gpus


def test_best_fit_prefers_the_tightest_gpu() -> None:
    jobs = [running(1, 50, [0]), running(2, 10, [1]), job(3, 20)]
    assert plan(jobs, snap([80, 80]), {}, S, NOW).admit[3].gpus == [0]


def test_mixed_gpu_sizes() -> None:
    jobs = [job(1, 40, submitted=NOW - 2), job(2, 20, submitted=NOW - 1)]
    result = plan(jobs, snap([24, 80]), {}, S, NOW)
    assert result.admit[1].gpus == [1]  # only the large GPU fits it
    assert result.admit[2].gpus == [0]  # best fit: the small GPU, leaving 40 GiB free on the large one


def test_multi_gpu_job_needs_all_its_gpus_to_fit() -> None:
    jobs = [running(1, 60, [0]), job(2, 30, gpus=2)]
    result = plan(jobs, snap([80, 80, 80]), {}, S, NOW)
    assert result.admit[2].gpus == [1, 2]
    jobs = [running(1, 60, [0]), running(3, 60, [1]), job(2, 30, gpus=2)]
    result = plan(jobs, snap([80, 80, 80]), {}, S, NOW)
    assert not result.admit and "2 GPUs" in result.reasons[2]


def test_pinned_gpus() -> None:
    result = plan([job(1, 10, gpu_ids=[1])], snap([80, 80]), {}, S, NOW)
    assert result.admit[1].gpus == [1]
    result = plan([running(2, 75, [1]), job(1, 10, gpu_ids=[1])], snap([80, 80]), {}, S, NOW)
    assert not result.admit


def test_managed_gpus_setting() -> None:
    result = plan([job(1, 10)], snap([80, 80]), {}, Settings(margin=0.0, gpus=(1,)), NOW)
    assert result.admit[1].gpus == [1]
    assert not result.gpus[0].managed


def test_exclusive_waits_for_a_gpu_without_our_jobs_and_blocks_it() -> None:
    jobs = [running(1, 5, [0]), job(2, 10, exclusive=True, submitted=NOW - 2), job(3, 5, submitted=NOW - 1)]
    result = plan(jobs, snap([80, 80]), {}, S, NOW)
    assert result.admit[2].gpus == [1]
    assert result.admit[3].gpus == [0]  # the exclusive job's GPU is closed to others
    jobs = [running(1, 5, [0]), job(2, 10, exclusive=True)]
    result = plan(jobs, snap([80]), {}, S, NOW)
    assert not result.admit and "no other aiseki job" in result.reasons[2]


def test_running_exclusive_job_blocks_its_gpu() -> None:
    jobs = [running(1, 10, [0], exclusive=True), job(2, 5)]
    result = plan(jobs, snap([80]), {}, S, NOW)
    assert not result.admit and "exclusive job 1" in result.reasons[2]


def test_mem_all_takes_the_free_memory_of_a_whole_gpu() -> None:
    result = plan([job(1, None)], snap([80, 80], [(9, 1, 30.0)]), {9: OUTSIDE}, Settings(margin=2.0), NOW)
    assert result.admit[1].gpus == [0] and result.admit[1].reserved == {0: 78.0}


def test_priority_orders_jobs_that_have_not_aged() -> None:
    jobs = [job(1, 10, submitted=NOW - 5), job(2, 10, submitted=NOW - 4, priority=5), job(3, 10, submitted=NOW - 3)]
    assert [j.id for j in queue_order(jobs, S, NOW)] == [2, 1, 3]


def test_aged_jobs_come_first_whatever_the_priority() -> None:
    jobs = [job(1, 10, submitted=NOW - 700), job(2, 10, submitted=NOW - 4, priority=100)]
    assert [j.id for j in queue_order(jobs, S, NOW)] == [1, 2]


def test_backfill_before_the_head_job_ages() -> None:
    jobs = [running(1, 50, [0]), job(2, 60, submitted=NOW - 10), job(3, 20, submitted=NOW - 5)]
    result = plan(jobs, snap([80]), {}, S, NOW)
    assert set(result.admit) == {3}  # the small job backfills, the 60 GiB job keeps waiting
    assert not result.hold


def test_aged_job_holds_memory_so_later_jobs_cannot_delay_it() -> None:
    jobs = [running(1, 50, [0]), job(2, 60, submitted=NOW - 601), job(3, 20, submitted=NOW - 5)]
    result = plan(jobs, snap([80]), {}, S, NOW)
    assert not result.admit
    assert result.hold == {2: [0]}
    assert "holding GPU 0" in result.reasons[2]


def test_hold_only_drains_its_target_gpus() -> None:
    jobs = [running(1, 50, [0]), running(4, 60, [1]), job(2, 70, submitted=NOW - 601), job(3, 20, submitted=NOW - 5)]
    result = plan(jobs, snap([80, 80]), {}, S, NOW)
    assert result.hold == {2: [0]}  # GPU0 has more free memory: it drains first
    assert result.admit[3].gpus == [1]  # the other GPU still takes work


def test_hold_targets_stay_fixed_once_chosen() -> None:
    jobs = [running(1, 10, [0]), running(4, 60, [1]), job(2, 75, submitted=NOW - 601, hold=[1]), job(3, 20)]
    result = plan(jobs, snap([80, 80]), {}, S, NOW)
    assert result.hold == {2: [1]}
    assert result.admit[3].gpus == [0]


def test_aged_job_starts_elsewhere_if_it_fits_there() -> None:
    jobs = [running(1, 50, [0]), job(2, 60, submitted=NOW - 601, hold=[0])]
    assert plan(jobs, snap([80, 80]), {}, S, NOW).admit[2].gpus == [1]


def test_exceed_actions() -> None:
    usage = snap([80], [(101, 0, 25.0)])
    for action, blocked, killed in (("warn", False, False), ("block", True, False), ("kill", False, True)):
        jobs = [running(1, 20, [0], on_exceed=action), job(2, 5)]
        result = plan(jobs, usage, {101: 1}, S, NOW)
        assert result.exceeded == {1: [0]}
        assert bool(result.gpus[0].blocked) is blocked
        assert (1 in result.kill) is killed
        assert (2 in result.admit) is not blocked


def test_tolerance() -> None:
    jobs = [running(1, 20, [0])]
    assert not plan(jobs, snap([80], [(101, 0, 20.4)]), {101: 1}, S, NOW).exceeded
    assert plan(jobs, snap([80], [(101, 0, 20.6)]), {101: 1}, S, NOW).exceeded


def test_usage_on_an_unreserved_gpu_is_exceeding() -> None:
    jobs = [running(1, 20, [0])]
    result = plan(jobs, snap([80, 80], [(101, 1, 5.0)]), {101: 1}, S, NOW)
    assert result.exceeded == {1: [1]} and result.gpus[1].ours == 5


def test_shared_flag() -> None:
    alone = plan([running(1, 20, [0])], snap([80], [(101, 0, 10.0)]), {101: 1}, S, NOW)
    assert not alone.shared
    crowded = plan([running(1, 20, [0])], snap([80], [(101, 0, 10.0), (5, 0, 1.0)]), {101: 1, 5: OUTSIDE}, S, NOW)
    assert crowded.shared == {1}


@pytest.mark.parametrize("waiting", [1000])
def test_a_pass_is_fast_with_many_jobs(waiting: int) -> None:
    jobs = [running(i, 3, [i % 8]) for i in range(1, 9)]
    jobs += [job(100 + i, 10 + i % 50, submitted=NOW - i, gpus=1 + i % 3) for i in range(waiting)]
    procs = [(1000 + i, i % 8, 2.5) for i in range(1, 9)]
    owners = {1000 + i: i for i in range(1, 9)}
    start = time.perf_counter()
    plan(jobs, snap([80] * 8, procs), owners, S, NOW)
    assert time.perf_counter() - start < 0.5


def test_dependency_blocked_jobs_are_not_admitted_and_age_from_ready_at() -> None:
    blocked = job(1, 10, submitted=NOW - 1000, after=[99], ready_at=None)
    ready_recently = job(2, 60, submitted=NOW - 1000, after=[99], ready_at=NOW - 10)
    backfill = job(3, 20, submitted=NOW - 5)
    assert blocked.waiting_on_deps and not ready_recently.waiting_on_deps
    result = plan([running(4, 50, [0]), blocked, ready_recently, backfill], snap([80]), {}, S, NOW)
    assert set(result.admit) == {3}  # blocked skipped; ready_recently has not aged yet since ready_at=NOW-10
    assert not result.hold
