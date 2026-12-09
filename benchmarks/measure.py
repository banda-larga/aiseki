"""Measure aiseki's own overhead on this machine: CLI start-up, GPU query time, admission latency, the memory and
CPU of supervisor processes. No GPU memory is used (jobs are ``sleep``); the GPU is only queried.

    python benchmarks/measure.py [--backend nvml] [--waiters 20]

Linux only (reads /proc). Prints one JSON object; the state directory it used is left in place (``home``).
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from aiseki.backends import open_backend
from aiseki.scheduler import Scheduler


def median_seconds(cmd: list[str], runs: int, env: dict[str, str]) -> float:
    times = []
    for _ in range(runs):
        start = time.perf_counter()
        subprocess.run(cmd, env=env, check=True, capture_output=True)
        times.append(time.perf_counter() - start)
    return statistics.median(times)


def proc_stat(pid: int) -> tuple[float, float]:
    """(RSS MiB, CPU seconds) of a process."""
    rss = 0.0
    for line in Path(f"/proc/{pid}/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            rss = int(line.split()[1]) / 1024
    fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    cpu = (int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK")
    return rss, cpu


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", default="auto")
    parser.add_argument("--waiters", type=int, default=20)
    parser.add_argument("--watch", type=float, default=30.0, help="seconds to watch the waiting supervisors")
    args = parser.parse_args()
    home = Path(tempfile.mkdtemp(prefix="aiseki-bench-"))
    env = {**os.environ, "AISEKI_HOME": str(home), "AISEKI_BACKEND": args.backend}
    aiseki = [sys.executable, "-m", "aiseki"]
    result: dict[str, object] = {"python": sys.version.split()[0]}

    backend = open_backend(args.backend)
    result["backend"] = backend.name
    query = []
    for _ in range(20):
        start = time.perf_counter()
        backend.snapshot()
        query.append(time.perf_counter() - start)
    result["gpu_query_ms_median"] = round(statistics.median(query) * 1000, 2)
    if backend.name != "nvidia-smi":
        smi = open_backend("nvidia-smi")
        start = time.perf_counter()
        for _ in range(5):
            smi.snapshot()
        result["nvidia_smi_query_ms_mean"] = round((time.perf_counter() - start) / 5 * 1000, 1)

    result["cli_version_ms_median"] = round(median_seconds([*aiseki, "--version"], 10, env) * 1000, 1)
    subprocess.run([*aiseki, "status"], env=env, check=True, capture_output=True)  # creates the ledger
    result["cli_status_fresh_ms_median"] = round(
        median_seconds([*aiseki, "status"], 10, {**env, "AISEKI_POLL": "3600"}) * 1000, 1
    )
    result["cli_status_with_gpu_query_ms_median"] = round(
        median_seconds([*aiseki, "status"], 10, {**env, "AISEKI_POLL": "0.001"}) * 1000, 1
    )

    # Admission latency of a job that fits at once, measured from the event log.
    start = time.perf_counter()
    subprocess.run([*aiseki, "run", "--mem", "0.5G", "--", "true"], env=env, check=True, capture_output=True)
    result["run_true_total_ms"] = round((time.perf_counter() - start) * 1000, 1)
    admit = [line for line in (home / "events.log").read_text().splitlines() if " admit job " in line][-1]
    result["admission_after_submit_s"] = float(admit.rsplit("after ", 1)[1].rstrip("s"))

    # Supervisors: one running job, N waiting ones (blocked by a 1 GiB budget).
    sched = Scheduler(home, backend=args.backend, budget=1.0, margin=0.0)
    running = sched.submit(["sleep", str(args.watch + 30)], mem="1G", name="bench-running")
    waiting = [sched.submit(["sleep", "1"], mem="1G", name=f"bench-wait-{i}") for i in range(args.waiters)]
    time.sleep(3)
    jobs = sched.ledger.read().jobs
    pids = {job_id: jobs[job_id].supervisor.pid for job_id in [running, *waiting]}  # type: ignore[union-attr]
    before = {j: proc_stat(p) for j, p in pids.items()}
    time.sleep(args.watch)
    after = {j: proc_stat(p) for j, p in pids.items()}
    result["supervisor_rss_mib_running"] = round(after[running][0], 1)
    result["supervisor_rss_mib_waiting_median"] = round(statistics.median(after[j][0] for j in waiting), 1)
    cpu = {j: after[j][1] - before[j][1] for j in pids}
    result["supervisor_cpu_percent_running"] = round(100 * cpu[running] / args.watch, 3)
    result["supervisor_cpu_percent_waiting_mean"] = round(
        100 * statistics.mean(cpu[j] for j in waiting) / args.watch, 3
    )
    result["waiters"] = args.waiters
    for job_id in [running, *waiting]:
        sched.cancel(job_id)
    for job_id in [running, *waiting]:
        sched.wait(job_id, timeout=60)
    result["home"] = str(home)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
