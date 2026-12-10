"""aiseki: queue GPU jobs on a shared machine and run as many at once as fit in GPU memory.

Python API (imports are lazy, so ``import aiseki`` is cheap)::

    from aiseki import Scheduler

    sched = Scheduler()
    code = sched.run(["python", "train.py"], mem="30G")          # blocks until done
    job_id = sched.submit(["python", "eval.py"], mem="auto", name="eval")
    with sched.reserve(mem="20G") as seat:                       # this process holds the memory
        seat.apply_env()
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any

__version__ = "0.1.0"
__all__ = [
    "BackendError",
    "Job",
    "JobSpec",
    "Scheduler",
    "Seat",
    "Settings",
    "State",
    "Status",
    "limit_torch_memory",
    "main",
]

if TYPE_CHECKING:
    from aiseki.backends import BackendError
    from aiseki.jobs import Job, State
    from aiseki.scheduler import Scheduler, Seat, Status
    from aiseki.settings import Settings
    from aiseki.spec import JobSpec

_LAZY = {
    "BackendError": "aiseki.backends",
    "Job": "aiseki.jobs",
    "JobSpec": "aiseki.spec",
    "Scheduler": "aiseki.scheduler",
    "Seat": "aiseki.scheduler",
    "Settings": "aiseki.settings",
    "State": "aiseki.jobs",
    "Status": "aiseki.scheduler",
}


def __getattr__(name: str) -> Any:
    if name in _LAZY:
        import importlib

        return getattr(importlib.import_module(_LAZY[name]), name)
    raise AttributeError(f"module 'aiseki' has no attribute {name!r}")


def main() -> None:
    """Console entry point."""
    from aiseki.cli import main as cli_main

    raise SystemExit(cli_main())


def limit_torch_memory(context_gib: float = 0.5) -> float | None:
    """Cap PyTorch's caching allocator on every visible GPU at this job's reservation minus ``context_gib``.

    Call it at the start of a job run by aiseki (it reads ``AISEKI_MEM_GIB``). Allocations beyond the cap raise
    ``torch.OutOfMemoryError`` inside the job instead of taking memory others were promised. The CUDA context and
    memory allocated outside PyTorch's allocator (NCCL buffers, other libraries) are not covered, hence
    ``context_gib``. Returns the fraction set (of the smallest GPU), or None outside aiseki.
    """
    mem = os.environ.get("AISEKI_MEM_GIB")
    if not mem:
        return None
    import torch

    smallest = None
    for device in range(torch.cuda.device_count()):
        total = torch.cuda.get_device_properties(device).total_memory / 1024**3
        fraction = min(1.0, max(0.0, (float(mem) - context_gib) / total))
        torch.cuda.set_per_process_memory_fraction(fraction, device)
        smallest = fraction if smallest is None else min(smallest, fraction)
    return smallest
