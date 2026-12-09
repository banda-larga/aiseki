"""Integration tests on a real NVIDIA GPU (PyTorch jobs, NVML accounting).

Opt in with ``AISEKI_GPU_TESTS=1``. They use at most ``AISEKI_TEST_BUDGET`` GiB (default 4) of GPU 0 through the
``budget`` setting, so they can run on a shared GPU next to other work, and need PyTorch with CUDA.
"""

from __future__ import annotations

import os
import signal
import sys
import time
from pathlib import Path

import pytest

from aiseki.backends import NvmlBackend, SmiBackend
from aiseki.jobs import State
from aiseki.scheduler import Scheduler

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(os.environ.get("AISEKI_GPU_TESTS") != "1", reason="set AISEKI_GPU_TESTS=1 to run on a GPU"),
]
BUDGET = float(os.environ.get("AISEKI_TEST_BUDGET", "4"))

HOLD = """
import os, sys, time, torch
import aiseki
if len(sys.argv) > 3 and sys.argv[3] == "limit":
    print("fraction", aiseki.limit_torch_memory(), flush=True)
assert torch.cuda.device_count() == 1, os.environ.get("CUDA_VISIBLE_DEVICES")
x = torch.empty(int(float(sys.argv[1]) * 2**30), dtype=torch.uint8, device="cuda")
print("allocated", sys.argv[1], flush=True)
time.sleep(float(sys.argv[2]))
"""


def hold(gib: float, seconds: float, limit: bool = False) -> list[str]:
    return [sys.executable, "-c", HOLD, str(gib), str(seconds), *(["limit"] if limit else [])]


@pytest.fixture
def sched(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Scheduler:
    for key in ("AISEKI_HOME", "AISEKI_BACKEND", "AISEKI_BUDGET", "AISEKI_MARGIN", "AISEKI_GPUS"):
        monkeypatch.delenv(key, raising=False)
    return Scheduler(tmp_path / "home", backend="nvml", budget=BUDGET, margin=0.5, poll=0.5, gpus="0", grace=5)


def test_nvml_and_nvidia_smi_agree() -> None:
    start = time.perf_counter()
    nvml = NvmlBackend().snapshot()
    nvml_seconds = time.perf_counter() - start
    smi = SmiBackend().snapshot()
    assert nvml.gpus and len(nvml.gpus) == len(smi.gpus)
    for a, b in zip(nvml.gpus, smi.gpus, strict=True):
        assert a.uuid == b.uuid and abs(a.total - b.total) < 0.01
        assert abs(a.used - b.used) < 1.0  # taken a moment apart on a busy GPU
    assert nvml_seconds < 1.0


def test_jobs_share_the_gpu_within_the_budget(sched: Scheduler) -> None:
    reserve = round(BUDGET * 0.4, 2)  # two jobs fit in the budget, three do not
    ids = [sched.submit(hold(0.75, 6), mem=f"{reserve}G", name=f"gpu-share-{i}") for i in range(3)]
    time.sleep(4)
    states = [sched.job(i).state if sched.job(i) else None for i in ids]
    assert states.count(State.RUNNING) == 2 and states[2] is State.WAITING
    for job_id in ids:
        assert sched.wait(job_id, timeout=120) == 0
    history = {r["id"]: r for r in sched.ledger.read_history()}
    for job_id in ids:
        peak = history[job_id]["peak"]
        assert peak is not None and 0.75 < peak < reserve, peak  # the tensor plus the CUDA context
    assert history[ids[2]]["started"] >= min(history[ids[0]]["ended"], history[ids[1]]["ended"]) - 0.5


def test_measured_peak_drives_mem_auto(sched: Scheduler) -> None:
    assert sched.run(hold(1.0, 3), mem="auto:2G", name="gpu-auto") == 0
    job_id = sched.submit(hold(1.0, 1), mem="auto", name="gpu-auto")
    job = sched.job(job_id)
    assert job is not None and job.mem is not None and 2.0 <= job.mem <= 3.5, job.mem
    assert sched.wait(job_id, timeout=120) == 0


def test_over_reservation_is_detected_and_killed(sched: Scheduler) -> None:
    code = sched.run(hold(2.5, 30), mem="1.5G", name="gpu-greedy", on_exceed="kill")
    assert code == 128 + signal.SIGTERM
    record = sched.ledger.read_history()[-1]
    assert record["killed"] and record["peak"] > 2.0


def test_limit_torch_memory_turns_overuse_into_an_oom_inside_the_job(sched: Scheduler, tmp_path: Path) -> None:
    code = sched.run(hold(2.5, 1, limit=True), mem="2G", name="gpu-limited", on_exceed="warn")
    assert code == 1  # torch.OutOfMemoryError
    record = sched.ledger.read_history()[-1]
    assert not record["exceeded"]


def test_outside_usage_is_what_the_driver_reports_beyond_our_jobs(sched: Scheduler) -> None:
    """Other people's processes count: a request larger than the memory really free waits, whatever the budget."""
    unbounded = Scheduler(sched.home, backend="nvml", margin=0.5, poll=0.5, gpus="0")
    gpu = unbounded.status().gpus[0]
    assert gpu["ours"] == 0 and gpu["outside"] == pytest.approx(gpu["used"], abs=0.01)
    assert gpu["free"] == pytest.approx(gpu["total"] - gpu["outside"] - 0.5, abs=0.01)
    too_big = round(gpu["free"] + 1.0, 1)  # fits the GPU, not next to what others use now
    job_id = unbounded.submit(["true"], mem=f"{too_big}G", name="gpu-too-big")
    time.sleep(2)
    job = unbounded.job(job_id)
    assert job is not None and job.state is State.WAITING and "most free: GPU0" in job.reason
    unbounded.cancel(job_id)


def test_nvidia_smi_backend_runs_and_measures_jobs(tmp_path: Path) -> None:
    smi = Scheduler(tmp_path / "smi-home", backend="nvidia-smi", budget=BUDGET, margin=0.5, poll=0.5, gpus="0")
    assert smi.run(hold(0.5, 3), mem="1.5G", name="gpu-smi") == 0
    record = smi.ledger.read_history()[-1]
    assert record["peak"] is not None and 0.5 < record["peak"] < 1.5


def test_kill_9_of_a_supervisor_keeps_the_reservation_until_the_job_ends(sched: Scheduler) -> None:
    job_id = sched.submit(hold(0.5, 8), mem="1.5G", name="gpu-orphan")
    deadline = time.monotonic() + 60
    while not ((job := sched.job(job_id)) and job.usage):
        assert time.monotonic() < deadline
        time.sleep(0.5)
    assert job.supervisor is not None and job.pgid is not None
    os.kill(job.supervisor.pid, signal.SIGKILL)
    time.sleep(1.5)
    sched.refresh(force=True)
    orphan = sched.job(job_id)
    assert orphan is not None and orphan.orphan and sched.status().gpus[0]["ours"] >= 1.5
    while sched.job(job_id) is not None:  # the job runs on; it leaves the ledger when its processes end
        assert time.monotonic() < deadline + 30
        sched.refresh(force=True)
        time.sleep(0.5)
    record = sched.ledger.read_history()[-1]
    assert record["id"] == job_id and record["exit"] is None and record["peak"] > 0.5


def test_exclusive_job_runs_alone_and_others_queue(sched: Scheduler) -> None:
    ids = [sched.submit(hold(0.3, 4), mem="1G", name="gpu-before")]
    ids.append(sched.submit(hold(0.3, 3), mem="1G", name="gpu-alone", exclusive=True))
    ids.append(sched.submit(hold(0.3, 2), mem="1G", name="gpu-after"))
    for job_id in ids:
        assert sched.wait(job_id, timeout=120) == 0
    runs = {r["name"]: r for r in sched.ledger.read_history()}
    alone = runs["gpu-alone"]
    for other in (runs["gpu-before"], runs["gpu-after"]):
        assert other["ended"] <= alone["started"] + 0.5 or other["started"] >= alone["ended"] - 0.5
    assert runs["gpu-after"]["started"] < alone["started"]  # backfilled while the exclusive job waited


def test_aging_lets_a_large_job_through_a_stream_of_small_ones(tmp_path: Path) -> None:
    aging = Scheduler(tmp_path / "age-home", backend="nvml", budget=BUDGET, margin=0.5, poll=0.5, gpus="0", age=2)
    small = [aging.submit(hold(0.3, 2), mem=f"{BUDGET / 2}G", name="gpu-small") for _ in range(2)]
    big = aging.submit(hold(0.5, 1), mem=f"{BUDGET}G", name="gpu-big")
    stream_end = time.time() + 20
    while time.time() < stream_end:
        small.append(aging.submit(hold(0.3, 2), mem=f"{BUDGET / 2}G", name="gpu-small"))
        time.sleep(1)
    for job_id in [*small, big]:
        assert aging.wait(job_id, timeout=300) == 0
    started = {r["id"]: r["started"] for r in aging.ledger.read_history()}
    assert started[big] < stream_end - 2
