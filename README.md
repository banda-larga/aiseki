# aiseki

*相席 (aiseki): sharing a table with strangers when the restaurant is full.* Your jobs share each GPU with each other
— and with other people's processes — each keeping its own space.

**Queue GPU jobs on one machine and run as many at once as fit in GPU memory.**
No daemon, no root, no config. Saturate your own card with concurrent jobs or share a box with colleagues — it counts
what every process on the GPU really uses.

```bash
uvx aiseki run --mem 30G -- python train.py --lr 1e-5    # waits until 30 GiB fit, runs, releases
uvx aiseki status                                        # GPUs, jobs, and why each waiting job waits
```

Install it to keep the `aiseki` command around (`uvx` needs no install):

```bash
uv tool install aiseki          # or: pip install aiseki
```

## 30-second tour

```bash
aiseki run --mem 30G -- python train.py                  # block until done; the exit code is the job's
aiseki run -d --mem 30G -- python train.py               # queue in the background, print the job id
aiseki run -d --gpus 2 --mem 40G -- torchrun --nproc-per-node 2 train.py
aiseki run -d --mem auto --name sft -- python train.py   # reserve the peak measured on earlier runs
aiseki run -d --exclusive --mem 20G -- python bench.py   # no other job of ours on its GPU: clean timings
aiseki run -d --after 12 --time 2h -- python eval.py     # run after job 12 exits 0; stop after 2h
aiseki submit jobs.txt                                   # many jobs, one per line: [options] command
aiseki status -w                                         # or: aiseki st (-w updates live)
aiseki logs -f 12  |  aiseki cancel 12  |  aiseki wait 12  |  aiseki history  |  aiseki peaks
```

```text
$ aiseki status
GPU  NAME            TOTAL  USED   OURS  OUTSIDE  FREE   PROCS  NOTE
0    A100 80GB PCIe  80G    57.5G  52G   9.1G     16.9G  4
1    A100 80GB PCIe  80G    21.3G  22G   1G       55G    2

ID  NAME  STATE    GPUS  MEM  USED   PEAK   TIME   NOTE
12  sft   running  0     30G  28.1G  29.4G  1h02m
13  eval  running  0,1   22G  20.3G  21G    12m
14  big   waiting  -     70G  -      -      21m    holding GPU 1 (waited past age); needs 70G on 1 GPU; most free: GPU1 55G
(nvml, 1s ago; MEM/USED/PEAK are GiB per GPU)
```

(The layout is real; the numbers are an illustration.)

## Recipes

**A sweep or train → eval pipeline before going home.** Queue it all; jobs pack as densely as memory allows, small
ones backfill around big ones, and no job waits more than `age` (20 min) plus the runs already going when it aged.
Chain stages with `--after ID[,ID]` (runs only if every parent exits 0; `--after-any` runs regardless) and guard
against hangs with `--time 4h`. Jobs keep running after you log out (on systemd machines with `KillUserProcesses=yes`,
run `loginctl enable-linger` once, as for tmux).

```bash
for lr in 1e-5 3e-5 1e-4; do for seed in 1 2 3; do
  id=$(aiseki run -d --mem 30G --time 4h --name "sft-lr$lr-s$seed" -- python train.py --lr $lr --seed $seed)
  aiseki run -d --mem 16G --after "$id" --name "eval-lr$lr-s$seed" -- python eval.py --lr $lr --seed $seed
done; done
aiseki status -w         # live view: what runs, what waits and why
aiseki history           # exit codes, peak memory, timeouts, runs that shared their GPU
aiseki retry 17 23       # queue failed runs again (same options, current environment)
```

**Training plus an inference server or eval next to it.** Give the server its reservation as its memory fraction
(vLLM's `--gpu-memory-utilization` is per instance):

```bash
aiseki run -d --mem 20G --name vllm -- sh -c 'vllm serve my-model --gpu-memory-utilization $AISEKI_MEM_FRACTION'
```

**A job whose memory you do not know.** `--mem auto` (the default) gives it a whole GPU the first time and records
its peak; later runs with the same `--name` reserve that peak plus a margin (`aiseki peaks` lists them). A job that
grows past its reservation is flagged in `status` and, by default, no new job starts on its GPU until it is back
under (`--on-exceed kill` stops it instead).

**A clean benchmark.** `aiseki run --exclusive --mem 20G -- python bench.py` waits for a GPU with no other aiseki
job and keeps others off it; `history` says whether any outside process shared the GPU during the run. Pin with
`--gpu-ids 1` (a `CUDA_VISIBLE_DEVICES=1` in your shell does the same).

**One 24 GB card you also use interactively.** Your notebook's memory counts as outside usage, so queued jobs only
start when they fit next to it; `aiseki config budget 16G` keeps 8 GB for you whatever the queue holds.

**From Python or a notebook.** See [Python API](#python-api). In a notebook prefer `submit` + `wait`: `run` blocks.

**Agents and CI.** `aiseki run -d --unique --name nightly-eval -- ...` prints the id of the job already queued
under that name instead of queueing it twice; `aiseki wait --timeout 2h ID` exits with the job's code (124 on
timeout); `aiseki status --json` and `aiseki history --json` are machine-readable. See [Exit codes](#exit-codes).

**A box shared by several people.** Point everyone's `AISEKI_HOME` to one group-writable directory on a local disk
(e.g. `mkdir -m 2775 /data/aiseki && chgrp ml /data/aiseki`): `status` then shows a USER column, and
`aiseki status -v` lists who else holds GPU memory outside aiseki. Without a shared home, each person's jobs still
see everyone else's as outside usage, so nobody is over-committed.

**Notifications.** Chain them: `aiseki wait 12; notify-send "job 12 done"`, or inside the job:
`aiseki run -d -- sh -c 'python train.py; curl -d "done: $?" https://ntfy.sh/my-topic'`.

## Why

A GPU box rarely needs one job per GPU: an 80 GB card fits a training run, two evals and a notebook at the same time.
Splitting it by hand means guessing reservations, polling `nvidia-smi`, and losing races when two people start at the
same moment. The established tools hand out whole GPUs, need a daemon or an admin, or count "slots" that know nothing
about memory; the few that do look at memory are young (see [Compared with](#compared-with)). aiseki does one thing: it admits a job when its memory fits next to what
is **really** in use, and keeps doing that fairly for many jobs on one machine.

## How it works

- **Ledger, no daemon.** Jobs register in a JSON ledger guarded by `flock` (`~/.local/state/aiseki/`). Writes are
  atomic (temporary file, fsync, rename); locks die with their holder, so `kill -9` never wedges the queue, and dead
  jobs are pruned (process identity includes the start time, so a reused PID is not mistaken for a live job).
- **One supervisor per job.** `aiseki run` itself (or, with `-d`, a small background process) waits for admission,
  starts the command in its own session, watches it, forwards SIGTERM / SIGINT / SIGHUP, stops leftover processes of
  the job when its main process exits, and releases the memory. It sleeps on a signal pipe: no busy loop, and a
  cancelled job is released at once.
- **One GPU poller.** Whoever finds the last GPU query older than `poll` (2 s) takes a non-blocking lock and runs a
  scheduling pass for *all* jobs: query NVML once, prune dead jobs, attribute GPU processes to jobs, admit what fits.
  Submissions and completions force a pass, so a job that fits starts at once. Waiting jobs read the ledger file and
  query the GPU only when it is their turn.
- **Admission against real usage**, per GPU: `ours + outside + margin + request <= total`. A job counts for its
  reservation, or for its actual usage if it uses more; *outside* is everything else the driver reports: other users,
  unregistered jobs, processes in other containers. A visible outside process counts at its peak of the last 10
  minutes, so a colleague's job that frees memory between two phases is not squeezed out when it grows back. Optionally capped by a `budget` for all aiseki jobs together.
- **Placement**: best fit (the fullest GPU that still fits), so small jobs pack together and large holes stay free for
  large jobs. `--gpus N` needs N GPUs that fit; `--gpu-ids 0,1` pins. The job gets `CUDA_VISIBLE_DEVICES`.
- **Fairness**: FIFO with backfill, ordered by priority. A job that has waited longer than `age` (20 min) *holds* its
  memory on fixed GPUs: nothing queued after it may take that memory, so those GPUs drain for it, while backfill
  continues elsewhere. Aged jobs come before any priority. A simulation test (`tests/test_fairness.py`) drives the real
  policy with a saturating stream of small jobs: with aging, a large job starts within `age` plus the longest running
  small job; without aging, it never starts.
- **Measured reservations**: each job's peak memory per GPU is recorded (NVML per-process usage, sampled every
  `poll`). `--mem auto` reserves the highest peak of the last 3 successful runs with the same `--name` (or the same
  command line when there is no name) × 1.1 + 1 GiB. The first run takes a whole GPU; `--mem auto:20G` sets a
  first-run size instead. `auto` is also what you get without `--mem`.

## Enforcement: what is and is not possible without root

Nothing outside the driver can stop a process from allocating GPU memory. aiseki does what a normal user can:

| | |
|---|---|
| **Accounted** | A job over its reservation counts for what it really uses, so nobody is admitted into memory it took. |
| **Detected** | Each pass compares the usage of the job's processes (its process group, session and descendants) with its reservation. |
| **Acted on** (`--on-exceed`) | `warn`: log it. `block` (default): no new job starts on that GPU while it is over. `kill`: SIGTERM the job, SIGKILL after `grace`. |
| **Inside the job** | `AISEKI_MEM_GIB` and `AISEKI_MEM_FRACTION` (reservation / GPU total) are exported. Pass the fraction to vLLM's `--gpu-memory-utilization` (a per-instance fraction of total memory). In PyTorch, `aiseki.limit_torch_memory()` caps the caching allocator, so overuse becomes an out-of-memory error in your job instead of in someone else's. |
| **Not enforceable** | A spike shorter than `poll`; memory allocated outside PyTorch's allocator (CUDA context, NCCL, other libraries); anything a job does before it reads the hints. Other users' processes are seen and counted, never touched. |

Hard limits need something below aiseki:

- **[HAMi-core](https://github.com/Project-HAMi/HAMi-core)** (`libvgpu.so`) enforces a per-process memory limit
  without root by intercepting CUDA driver calls through `LD_PRELOAD` (`CUDA_DEVICE_MEMORY_LIMIT`). It is not built
  into aiseki: there are no binary releases (you build it against your CUDA toolkit), its accounting has open issues
  with vLLM and CUDA graphs, it reports a smaller GPU to the job, and it writes to fixed paths under `/tmp`. To use
  it, wrap the job's command: set `LD_PRELOAD`, `CUDA_DEVICE_MEMORY_LIMIT` from `AISEKI_MEM_GIB`, and a
  `CUDA_DEVICE_MEMORY_SHARED_CACHE` file per job (jobs with different limits must not share one). This combination
  has not been tested with aiseki.
- **MPS** memory limits (`CUDA_MPS_PINNED_DEVICE_MEM_LIMIT`) are not a good fit for a shared box: only one user's MPS
  server can be active on a GPU at a time, NVML then attributes every client's memory to the MPS server (so per-job
  accounting stops working), and the hard limits of newer MPS versions need root.
- **MIG** partitions (root, data-center GPUs) and Slurm's shard memory limits (admin) are real isolation.

## Compared with

Checked against each project's README and code in December 2026. Queues for one machine:

| tool | admits by declared memory against real usage | other users' processes | several jobs per GPU | multi-GPU jobs | no starvation | daemon / root |
|---|---|---|---|---|---|---|
| **aiseki** | yes | counted (at their recent peak) | yes, best fit | yes | aging, with a tested bound | neither |
| [task-spooler](https://github.com/justanhduc/task-spooler) (GPU fork) | no: a GPU is free when >90% of its memory is free | through that threshold | no ([#11](https://github.com/justanhduc/task-spooler/issues/11#issuecomment-1232685582), [#59](https://github.com/justanhduc/task-spooler/issues/59)) | yes | FIFO | per-user server |
| [pueue](https://github.com/Nukesor/pueue) | no GPU notion (N parallel tasks per group) | no | by task count | no | groups, priorities | daemon |
| [simple_gpu_scheduler](https://github.com/ExpectationMax/simple_gpu_scheduler) | no: one job per listed GPU ([#7](https://github.com/ExpectationMax/simple_gpu_scheduler/issues/7) asks for memory) | no | no | no | FIFO | none |
| [gflow](https://github.com/AndPuQing/gflow) | `--shared --gpu-memory`: declared sums only | a GPU with any foreign process is not used | in shared mode | yes | priorities, fair share | user daemon |
| [gpusched](https://github.com/ceruleane/gpusched) | yes | counted at their observed peak (aiseki borrowed this) | yes | yes | "no aging policy": large jobs can starve | foreground process |
| [Skytlz/gpuq](https://github.com/Skytlz/gpuq) | yes | counted | yes | no (one GPU) | priorities, backfill | none |
| [Danesed/gpuq](https://github.com/Danesed/gpuq) | yes (free memory) | counted | yes | yes | anti-starvation barrier | systemd daemon (root) or a private background scheduler |

GPU *selection* helpers ([GPUtil](https://github.com/anderskm/gputil), [nvitop](https://github.com/XuehaiPan/nvitop)'s
`select_devices`) pick a free GPU at start-up but keep no queue or reservations, so two jobs starting together race.

Cluster schedulers and GPU sharing:

| tool | what it does about GPU memory | needs |
|---|---|---|
| [Slurm](https://slurm.schedmd.com/gres.html) `gres/shard` | shares a GPU by count; no memory fence by default (opt-in limit through cgroup v2 `dmem`) | admin |
| [Ray](https://docs.ray.io/en/latest/ray-core/scheduling/accelerators.html) / [SkyPilot](https://docs.skypilot.ai/en/latest/compute/gpus.html) fractional GPUs | logical fractions; the user must keep each task within its share | Ray runtime / API server |
| [ClearML agent](https://clear.ml/docs/latest/docs/clearml_agent/clearml_agent_fractional_gpus), dstack, Determined, W&B Launch, submitit | whole GPUs in the open-source versions | servers, Docker |
| [gpushare-scheduler-extender](https://github.com/AliyunContainerService/gpushare-scheduler-extender), [HAMi](https://github.com/Project-HAMi/HAMi), KAI, Volcano, Koordinator | schedule pods by GPU memory (only the pods they placed) | Kubernetes |
| [MIG](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/) | hardware partitions with real isolation | root; data-center GPUs |

**Verdict.** The idea is not new: tools that admit by memory next to other users' processes exist, mostly appeared in
2026 and are young (0-3 stars at the time of writing). The established queues either do not look at memory or refuse
GPUs that other people use. aiseki's combination: no daemon and no root, several GPUs, an aging guarantee that a
test checks, measured reservations, detection of jobs that outgrow their reservation, and a Python API that can
reserve memory for the calling process itself (for libraries that start an inference engine in-process).

## Python API

```python
from aiseki import Scheduler, State

sched = Scheduler()  # the same queue as the CLI

# Run a command when it fits (blocks; returns its exit code), or queue it in the background.
code = sched.run(["python", "train.py"], mem="30G")
job_id = sched.submit(["python", "eval.py"], mem="auto", name="eval", priority=5)
code = sched.wait(job_id, timeout=3600)

# Reserve memory for this process itself, e.g. before starting vLLM in-process.
with sched.reserve(mem="20G", name="vllm-eval", timeout=600) as seat:
    seat.apply_env()  # CUDA_VISIBLE_DEVICES and AISEKI_*, before CUDA starts
    ...

status = sched.status()  # GPUs, jobs (Job dataclasses), warnings; status.to_dict() for JSON
waiting = [j for j in status.jobs if j.state is State.WAITING]
```

Top-level exports (imported lazily, so `import aiseki` is cheap): `Scheduler`, `Job`, `State`, `JobSpec`, `Seat`,
`Status`, `Settings`, `BackendError`, and `limit_torch_memory`.

**Opening a queue.** `Scheduler(home=None, *, settings=None, gpu_backend=None, **overrides)` opens the queue at `home`
(default `$AISEKI_HOME` / `~/.local/state/aiseki`). `**overrides` accept any [setting](#settings) as a typed value or
string (e.g. `margin="3G"`, `age=600`), raising `ValueError` on an unknown or invalid value. The GPU backend is a
two-member protocol (`name: str`, `snapshot() -> Snapshot`, see `aiseki.backends`); pass `gpu_backend=` to use another
implementation.

**Job options (`JobSpec`).** `run`, `submit`, and `reserve` accept `JobSpec` keyword arguments: `mem="auto"` (`"30G"`,
`"auto"`, `"auto:20G"`, or `"all"`), `gpus=1`, `gpu_ids=None` (`list[int]`), `name=None`, `priority=0`,
`exclusive=False`, `on_exceed=None` (`"warn"`, `"block"`, or `"kill"`), `after=[]` (`list[int]`, wait for exit 0),
`after_any=[]` (`list[int]`, wait for any outcome), `time_limit=None` (`"2h"` or seconds; `run`/`submit` only), and
`cwd=os.getcwd()`. Bad arguments, an unknown/already-failed dependency, or a request that can never fit on the machine
(more memory than a GPU minus `margin` or `budget`, more GPUs than available, or an unmanaged GPU in `gpu_ids`) raise
`ValueError`.

**`Scheduler` methods:**

| method | returns | errors |
|---|---|---|
| `run(cmd, *, unique=False, **spec)` | `int \| None`: exit code (`128+N` on signal `N`, `127` if `cmd` cannot start). With `unique=True`, waits on an already-queued matching job instead (`None` if cancelled before starting or lost). | `ValueError` (bad or infeasible spec), `BackendError` |
| `submit(cmd, *, unique=False, **spec)` | `int`: job id of the detached background job (or the existing id with `unique=True`). | `ValueError`, `BackendError`, `RuntimeError` (supervisor failed to start) |
| `reserve(*, timeout=None, **spec)` | Context manager yielding a `Seat` for the calling process; released on exit. `on_exceed="kill"` acts as `"block"`. | `ValueError`, `BackendError`, `TimeoutError` (after `timeout` s), `RuntimeError` (already holds a reservation, or cancelled while waiting) |
| `wait(job_id, timeout=None)` | `int \| None`: exit code once the job leaves the queue (`None` if cancelled before starting, lost, or unknown). | `TimeoutError` (still queued after `timeout` s) |
| `cancel(job_id, kill=False)` | `str`: what was done (drops waiting jobs; stops running ones with `SIGTERM` → `SIGKILL` after `grace`, or `SIGKILL` immediately when `kill=True`). | `KeyError` (not in queue), `PermissionError` (another user's job) |
| `retry(job_id)` | `int`: new job id queued with the finished job's original request and the current environment. | `KeyError` (not in history), `ValueError` (no longer fits), `BackendError` |
| `status(refresh=True, finished=0)` | `Status`: GPUs, outside processes, active/waiting `Job`s, optionally the last `finished` history records, and warnings. When `refresh=True`, runs a pass if stale; GPU query failures go into `status.warnings`. | — |
| `job(job_id)` | `Job \| None`: current ledger record, or `None` once it left the queue. | — |
| `finished(job_id)` | `dict \| None`: history record of a finished job (`id`, `name`, `exit`, `gpus`, `reserved`, `peak`, `peak_per_gpu`, `started`, `ended`, `exceeded`, `killed`, `timed_out`, `shared`, `log`, `user`, `request`, …), or `None`. | — |
| `peaks()` / `forget(key)` | `dict` of measured peaks per key / `bool` (whether `key` had measurements to delete). | — |
| `validate(spec: JobSpec)` | `float \| None`: resolved GiB per GPU (`None` for whole GPUs) if `spec` can fit. | `ValueError` (can never fit), `BackendError` |
| `refresh(force=False)` | `bool`: whether a scheduling pass ran (skipped unless stale or `force=True`). | `BackendError` |

**Return types:**

- **`Job`** (in `status().jobs` and returned by `job()`): dataclass with request fields (`id`, `name`, `key`, `user`,
  `cmd`, `cwd`, `mem: float | None`, `mem_spec`, `gpus`, `gpu_ids`, `exclusive`, `priority`, `on_exceed`,
  `after: list[int]`, `after_any: list[int]`, `time_limit: float | None`, `submitted`, `ready_at`, `log`, `note`,
  `request`), live scheduling fields (`state: State`, `assigned: list[int]`, `reserved: dict[int, float]`,
  `admitted_at`, `started_at`, `hold: list[int] | None`, `reason: str`, `usage: dict[int, float]`,
  `peak: dict[int, float]`, `measured: bool`, `exceeded: list[int]`, `kill: bool`, `orphan: bool`, `shared: bool`),
  properties `active`, `exclusive_gpu`, and `waiting_on_deps`, and `to_dict()` / `Job.from_dict(data)`. Memory values
  are GiB per GPU; GPU dict keys are integer GPU indices. `State` is a `str` enum (`State.WAITING`, `State.ADMITTED`,
  `State.RUNNING`).
- **`Status`** (returned by `status()`): `gpus` (dicts with `index`, `name`, `total`, `used`, `ours`, `outside`,
  `free`, `processes`, `visible`, `unexplained`, `managed`, `blocked`), `others` (outside GPU processes: `gpu`, `pid`,
  `user`, `mem`), `jobs: list[Job]`, `finished: list[dict]`, `source`, `time`, `warnings: list[str]`, and `to_dict()`.
- **`Seat`** (yielded by `reserve()`): `job_id: int`, `gpus: list[int]`, `reserved: dict[int, float]`,
  `env: dict[str, str]`, and `apply_env()` to write `env` into `os.environ` before CUDA initialises.

**Inside a job.** `limit_torch_memory(context_gib=0.5) -> float | None` reads `AISEKI_MEM_GIB` and caps PyTorch's
caching allocator on every visible GPU at `reservation - context_gib`, returning the smallest fraction set (or `None`
outside aiseki).

## Queue files

```text
# jobs.txt: one job per line, options first; "--" before the command is optional
--name sft-a --mem 30G python train.py --config a.yaml
--name sft-b --mem 30G python train.py --config b.yaml
--name eval --mem auto:20G --priority 5 -- python eval.py --ckpt runs/a
```

`aiseki submit --gpus 1 jobs.txt`: options given on the command line are defaults for every line. Every line is
checked before any job is queued.

## Settings

Zero config is the default. Settings shared by everyone using a home live in `<home>/config.json`
(`aiseki config margin 3G`); `AISEKI_<NAME>` environment variables override them for one process.

| setting | default | meaning |
|---|---|---|
| `margin` | 2G | kept free on every GPU |
| `age` | 20m | a job waiting this long holds its memory (0: strict FIFO; very large: throughput first) |
| `poll` | 2s | seconds between GPU queries (one process queries for everyone) |
| `budget` | none | at most this much reserved by aiseki jobs per GPU |
| `gpus` | all | GPU indices aiseki may use, e.g. `0,1` |
| `on_exceed` | block | `warn`, `block` or `kill` |
| `hold` | 10m | a process outside aiseki counts at its highest usage of the last `hold` (0: current usage) |
| `tolerance` | 0.5G | usage this much over the reservation is not "over" |
| `grace` | 30s | SIGTERM to SIGKILL |
| `auto_margin`, `auto_extra` | 0.10, 1G | `--mem auto` = peak × (1 + auto_margin) + auto_extra |
| `isolate` | session | jobs start a new session; `group`: only a new process group, in the caller's session |
| `backend` | auto | NVML, then `nvidia-smi`; `fake:<dir>` simulates GPUs (tests, demos; see `aiseki.fake`) |

The home is `$AISEKI_HOME`, else `$XDG_STATE_HOME/aiseki`, else `~/.local/state/aiseki`: per user and independent of
how aiseki was installed, so `uvx`, `uv tool` and `pip` installs share one queue. A team can share a queue by pointing
`AISEKI_HOME` to a group-writable directory on a local disk.

Jobs see `CUDA_VISIBLE_DEVICES`, `CUDA_DEVICE_ORDER=PCI_BUS_ID` (so CUDA numbers GPUs like `nvidia-smi`),
`AISEKI_JOB_ID`, `AISEKI_JOB_NAME`, `AISEKI_MEM_GIB`, `AISEKI_MEM_FRACTION` and `AISEKI_HOME`.

## Exit codes

| command | exit code |
|---|---|
| `run` | the job's exit code; 128+N if it was stopped by signal N; 127 if the command was not found |
| `wait` | 0 if every job succeeded, else the first failure's code; 1 if a job was cancelled before it started; 124 on `--timeout` |
| `cancel` | 1 if a job id is unknown |
| any | 2 for a usage or configuration error (one line on stderr, no traceback) |

## Overhead

aiseki is pure Python with one small pure-Python dependency (`nvidia-ml-py`); nothing is compiled. Measured with
`benchmarks/measure.py` on a Linux server (A100 80GB, Python 3.12, NVML backend) and on a macOS laptop:

| measured | Linux server | macOS laptop |
|---|---|---|
| GPU query (NVML; `nvidia-smi` instead: 36 ms) | 0.1 ms | - |
| `aiseki --version` / `aiseki status` / `status` with a GPU query, start to exit | 58 / 60 / 113 ms | 40 / 40 / - ms (no GPU) |
| `aiseki run --mem 0.5G -- true`, start to exit; queueing to start | 119 ms; under 0.1 s | - |
| memory of a job's supervisor process, without / with NVML loaded | 17 / 39 MiB | 14 MiB |
| CPU of a supervisor while its job runs / while it waits (20 waiting) | 0.07% / 0.16-0.27% | - |
| `uvx` from a built wheel, cold cache / warm | - | 0.94 / 0.04 s |

Only running jobs and the first waiting job query the GPU, so the other waiting jobs never load NVML.

## Limits

- One machine. The home must be on a local filesystem (`flock` is unreliable over NFS).
- NVIDIA GPUs only (NVML or `nvidia-smi`).
- In containers that hide other PID namespaces, NVML reports memory without usable processes. aiseki then counts
  `max(our reservations, memory used)` per GPU, which is safe, but it cannot measure per-job usage there (no
  `--mem auto` learning, no exceed detection, no "shared GPU" flag), and `status` says so.
- Peaks are sampled every `poll` seconds; a spike between two samples is missed (hence the `auto` margin).
- Reservations are promises, not limits (see [Enforcement](#enforcement-what-is-and-is-not-possible-without-root)). A
  job that grows past its reservation is counted, flagged and, if you choose, stopped; its memory is taken until then.
- `kill -9` of a job's aiseki process leaves the job running; its reservation stays until the job ends (`status`
  marks it orphan; `aiseki cancel` signals the job's process group directly).
- When the main process of a job exits, the rest of its process group is stopped too (like Slurm ending a job step).
- Nesting double counts: a job running under aiseki that reserves again (`aiseki run` or `reserve()` inside it)
  holds both reservations. Reserve the memory in one place.
- Different Unix users sharing one home see and respect each other's reservations but cannot cancel each other's
  jobs. The file permissions of a shared home are tested; a run with several real accounts has not been.
- No per-user fairness or quotas yet: the queue is one FIFO with priorities and aging for everyone; `budget` caps
  all aiseki jobs together. No runtime estimates, so no "queue done at" prediction.
- MIG instances are not scheduled; GPU indices follow `nvidia-smi`, and a `CUDA_VISIBLE_DEVICES` given as UUIDs is
  refused (use `--gpu-ids`).
- Step times are comparable only when the GPU was not shared: `history` marks runs that had company on their GPU, and
  `--exclusive` keeps other aiseki jobs away (it cannot keep colleagues away).

## Development

```bash
uv sync
uv run pytest                                          # CPU only: real processes on a simulated GPU machine
uv run ruff check . && uv run ruff format --check . && uv run mypy
AISEKI_GPU_TESTS=1 uv run pytest tests/test_gpu.py    # on a GPU: at most 4 GiB of GPU 0; needs PyTorch
python benchmarks/measure.py                           # overhead on this machine (Linux)
```

## License

Apache-2.0
