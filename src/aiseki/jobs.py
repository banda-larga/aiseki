"""Job records as stored in the ledger."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from enum import Enum
from typing import Any

from aiseki.procs import ProcRef


class State(str, Enum):
    """Lifecycle state of a job in the queue."""

    WAITING = "waiting"
    """Registered, not admitted yet."""
    ADMITTED = "admitted"
    """Memory reserved; the supervisor is starting the command."""
    RUNNING = "running"
    """Command started and holding its reservation."""


@dataclass
class Job:
    """One job. Memory values are GiB per GPU; GPU keys in dicts are GPU indices."""

    id: int
    name: str
    key: str
    """Key of the measured-peak record (``--mem auto``): the name if given, else the command line."""
    user: str
    cmd: list[str]
    cwd: str
    mem: float | None
    """Requested GiB per GPU; None means all free memory of whole GPUs (implies exclusive)."""
    mem_spec: str
    gpus: int = 1
    gpu_ids: list[int] | None = None
    """GPUs the job may use (None: any)."""
    exclusive: bool = False
    priority: int = 0
    on_exceed: str = "block"
    after: list[int] = field(default_factory=list)
    """Job ids that must finish with exit code 0 before this job can start."""
    after_any: list[int] = field(default_factory=list)
    """Job ids that must finish (with any outcome) before this job can start."""
    time_limit: float | None = None
    """Maximum wall-clock runtime in seconds once started (None: unlimited)."""
    submitted: float = 0.0
    ready_at: float | None = None
    """When all dependencies were satisfied (None while blocked by ``after`` / ``after_any``)."""
    state: State = State.WAITING
    supervisor: ProcRef | None = None
    root: ProcRef | None = None
    """The job's command (or, for an in-process reservation, the reserving process)."""
    pgid: int | None = None
    sid: int | None = None
    log: str | None = None
    assigned: list[int] = field(default_factory=list)
    reserved: dict[int, float] = field(default_factory=dict)
    admitted_at: float | None = None
    started_at: float | None = None
    hold: list[int] | None = None
    """GPUs this aged job drains (no later job may take memory it needs there)."""
    reason: str = ""
    usage: dict[int, float] = field(default_factory=dict)
    peak: dict[int, float] = field(default_factory=dict)
    measured: bool = False
    """True once the job's own processes were seen on a GPU (its peak is meaningful)."""
    exceeded: list[int] = field(default_factory=list)
    kill: bool = False
    """Over its reservation with on_exceed=kill: its supervisor stops it."""
    orphan: bool = False
    """Its aiseki process died (kill -9) while the job runs on; the reservation stays until the job ends."""
    shared: bool = False
    """Another process (ours or not) was on one of its GPUs while it ran: step times are not clean."""
    note: str = ""
    """How the memory request was resolved (``--mem auto``)."""
    request: dict[str, Any] = field(default_factory=dict)
    """The :class:`aiseki.spec.JobSpec` as submitted, so that ``retry`` can submit it again."""

    @property
    def exclusive_gpu(self) -> bool:
        """The job wants its GPUs to itself (``--exclusive`` or ``--mem all``)."""
        return self.exclusive or self.mem is None

    @property
    def active(self) -> bool:
        """True while the job holds a reservation (``ADMITTED`` or ``RUNNING``)."""
        return self.state in (State.ADMITTED, State.RUNNING)

    @property
    def waiting_on_deps(self) -> bool:
        """True while the job is blocked by ``after`` or ``after_any`` dependencies."""
        return self.state is State.WAITING and bool(self.after or self.after_any) and self.ready_at is None

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready (JSON turns the integer GPU keys into strings; :meth:`from_dict` turns them back)."""
        return {**asdict(self), "state": self.state.value}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Job:
        """Reconstruct a :class:`Job` from a dictionary produced by :meth:`to_dict`."""
        known = {f.name for f in fields(cls)}
        values = {k: v for k, v in data.items() if k in known}
        values["state"] = State(values.get("state", "waiting"))
        values["supervisor"] = ProcRef.from_dict(values.get("supervisor"))
        values["root"] = ProcRef.from_dict(values.get("root"))
        for key in ("reserved", "usage", "peak"):
            values[key] = {int(k): float(v) for k, v in (values.get(key) or {}).items()}
        return cls(**values)
