"""GPU backends: a snapshot of every GPU's memory and of the processes using it.

``nvml`` (nvidia-ml-py) is preferred; ``nvidia-smi`` is the fallback; ``fake:<dir>`` simulates GPUs from files for
tests and demos (see :mod:`aiseki.fake`). A backend is anything with a ``name`` and a ``snapshot()`` method, so a
native implementation can be swapped in without touching the scheduler.
"""

from __future__ import annotations

import contextlib
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

MIB = 1 / 1024  # GiB per MiB
BYTES = 1 / 1024**3  # GiB per byte


@dataclass(frozen=True)
class Gpu:
    """One GPU. ``used`` counts everything the driver reports as taken (total - free), in GiB."""

    index: int
    uuid: str
    name: str
    total: float
    used: float


@dataclass(frozen=True)
class GpuProcess:
    """A process holding memory on a GPU. ``mem`` is None when the driver does not report it."""

    pid: int
    gpu: int
    mem: float | None


@dataclass(frozen=True)
class Snapshot:
    """A point-in-time reading of every GPU's memory and the processes using it."""

    gpus: tuple[Gpu, ...]
    processes: tuple[GpuProcess, ...]
    source: str
    time: float = field(default_factory=time.time)


class Backend(Protocol):
    """Protocol for GPU backends: a ``name`` and a ``snapshot()`` method."""

    name: str

    def snapshot(self) -> Snapshot:
        """Query the GPUs and return a :class:`Snapshot`. Raise :class:`BackendError` on failure."""
        ...


class BackendError(RuntimeError):
    """No usable GPU backend, or a query failed."""


class NvmlBackend:
    """NVML through nvidia-ml-py (imported lazily: it is only needed by the process that polls)."""

    name = "nvml"

    def __init__(self) -> None:
        try:
            import pynvml
        except ImportError as exc:
            raise BackendError("nvidia-ml-py is not installed") from exc
        try:
            pynvml.nvmlInit()
        except pynvml.NVMLError as exc:
            raise BackendError(f"NVML initialisation failed: {exc}") from exc
        self._nvml: Any = pynvml
        try:
            handles = [pynvml.nvmlDeviceGetHandleByIndex(i) for i in range(pynvml.nvmlDeviceGetCount())]
            self._devices = [
                (h, _text(pynvml.nvmlDeviceGetUUID(h)), _text(pynvml.nvmlDeviceGetName(h))) for h in handles
            ]
        except pynvml.NVMLError as exc:
            raise BackendError(f"NVML device query failed: {exc}") from exc

    def snapshot(self) -> Snapshot:
        """Query every GPU via NVML and return a :class:`Snapshot`."""
        nvml = self._nvml
        gpus: list[Gpu] = []
        procs: dict[tuple[int, int], GpuProcess] = {}  # a process can be listed as compute and graphics
        try:
            for index, (handle, uuid, name) in enumerate(self._devices):
                info = nvml.nvmlDeviceGetMemoryInfo(handle)
                gpus.append(Gpu(index, uuid, name, info.total * BYTES, (info.total - info.free) * BYTES))
                running = list(nvml.nvmlDeviceGetComputeRunningProcesses(handle))
                with contextlib.suppress(nvml.NVMLError):
                    running += nvml.nvmlDeviceGetGraphicsRunningProcesses(handle)
                for proc in running:
                    # usedGpuMemory is None when the driver does not report it (pynvml maps "not available").
                    mem = None if proc.usedGpuMemory is None else proc.usedGpuMemory * BYTES
                    known = procs.get((proc.pid, index))
                    if known is None or known.mem is None:
                        procs[(proc.pid, index)] = GpuProcess(proc.pid, index, mem)
        except nvml.NVMLError as exc:
            raise BackendError(f"NVML query failed: {exc}") from exc
        return Snapshot(tuple(gpus), tuple(procs.values()), self.name)


class SmiBackend:
    """``nvidia-smi`` CSV queries (two process spawns per snapshot; slower than NVML)."""

    name = "nvidia-smi"

    def __init__(self) -> None:
        exe = shutil.which("nvidia-smi")
        if exe is None:
            raise BackendError("nvidia-smi not found on PATH")
        self._exe = exe

    def _query(self, *args: str) -> list[list[str]]:
        try:
            out = subprocess.run(
                [self._exe, *args, "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                check=True,
                timeout=30,
            ).stdout
        except (OSError, subprocess.SubprocessError) as exc:
            raise BackendError(f"nvidia-smi failed: {exc}") from exc
        return [[cell.strip() for cell in line.split(",")] for line in out.splitlines() if line.strip()]

    def snapshot(self) -> Snapshot:
        """Query every GPU via ``nvidia-smi`` and return a :class:`Snapshot`."""
        gpus = []
        by_uuid = {}
        for index, uuid, name, total, free in self._query("--query-gpu=index,uuid,name,memory.total,memory.free"):
            gpu = Gpu(int(index), uuid, name, float(total) * MIB, (float(total) - float(free)) * MIB)
            gpus.append(gpu)
            by_uuid[uuid] = gpu.index
        procs = []
        for uuid, pid, used in self._query("--query-compute-apps=gpu_uuid,pid,used_memory"):
            if uuid in by_uuid and pid.isdigit():
                mem = float(used) * MIB if used.replace(".", "", 1).isdigit() else None  # "[N/A]" in containers
                procs.append(GpuProcess(int(pid), by_uuid[uuid], mem))
        return Snapshot(tuple(gpus), tuple(procs), self.name)


def _text(value: str | bytes) -> str:
    return value.decode() if isinstance(value, bytes) else value


def open_backend(spec: str = "auto") -> Backend:
    """Open a backend by name: ``auto`` (NVML, then nvidia-smi), ``nvml``, ``nvidia-smi`` or ``fake:<dir>``."""
    if spec.startswith("fake:"):
        from aiseki.fake import FakeBackend

        return FakeBackend(spec[len("fake:") :])
    if spec == "nvml":
        return NvmlBackend()
    if spec in ("nvidia-smi", "smi"):
        return SmiBackend()
    if spec != "auto":
        raise BackendError(f"unknown backend {spec!r}: use auto, nvml, nvidia-smi or fake:<dir>")
    errors = []
    for cls in (NvmlBackend, SmiBackend):
        try:
            return cls()
        except BackendError as exc:
            errors.append(str(exc))
    raise BackendError("no GPU backend available (" + "; ".join(errors) + ")")
