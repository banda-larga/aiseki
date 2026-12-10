"""Command line interface: ``aiseki run | submit | status | cancel | logs | wait | history | peaks | config``."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import sys
import time
from dataclasses import fields
from pathlib import Path
from typing import Any

from aiseki import __version__
from aiseki.jobs import Job, State
from aiseki.scheduler import WAIT_INTERVAL, Scheduler, Status
from aiseki.settings import Settings, default_home, load_settings, save_setting
from aiseki.spec import JobSpec, resolve_mem
from aiseki.units import fmt_duration, fmt_gib, parse_duration

TIMEOUT_EXIT = 124
"""Exit code of ``wait --timeout`` when time runs out (as coreutils ``timeout``)."""

EPILOG = """\
examples:
  aiseki run --mem 30G -- python train.py --lr 1e-5    wait for 30 GiB on one GPU, run, release
  aiseki run -d --mem auto --name eval -- python eval.py   queue in the background; reserve the measured peak
  aiseki run --gpus 2 --mem 40G -- torchrun --nproc-per-node 2 train.py
  aiseki submit jobs.txt                               one job per line: [options] command
  aiseki status                                        GPUs, running and waiting jobs (and why they wait)
  aiseki logs -f 12 | aiseki cancel 12 | aiseki wait 12

memory sizes are GiB per GPU (30G, 512M); --mem all takes whole GPUs, --mem auto learns from earlier runs.
state lives in $AISEKI_HOME (default ~/.local/state/aiseki); settings: aiseki config.
"""


def _add_job_options(parser: argparse.ArgumentParser, defaults: bool = False) -> None:
    """Options shared by ``run`` and queue-file lines. With ``defaults``, nothing has a default (inherit)."""
    none = argparse.SUPPRESS if defaults else None
    parser.add_argument(
        "-m",
        "--mem",
        default=none if defaults else "auto",
        help="GiB per GPU: a size (30G), auto (measured peak of earlier runs with this name/command + margin; "
        "whole GPU the first time), auto:SIZE (SIZE the first time) or all (whole GPUs). Default: auto",
    )
    parser.add_argument("-g", "--gpus", type=int, default=none if defaults else 1, help="number of GPUs (default 1)")
    parser.add_argument("--gpu-ids", default=none, help="only these GPUs, e.g. 0,1")
    parser.add_argument("-n", "--name", default=none, help="job name (also the key of its measured peak)")
    parser.add_argument(
        "-p", "--priority", type=int, default=none if defaults else 0, help="higher runs first (default 0)"
    )
    parser.add_argument(
        "-x",
        "--exclusive",
        action="store_true",
        default=none if defaults else False,
        help="no other aiseki job on its GPUs (for clean timings)",
    )
    parser.add_argument(
        "--on-exceed", choices=["warn", "block", "kill"], default=none, help="when usage exceeds the reservation"
    )
    parser.add_argument("--after", default=none, help="wait for these job ids to exit 0, e.g. 12 or 12,13")
    parser.add_argument("--after-any", default=none, help="wait for these job ids to finish (any exit code)")
    parser.add_argument("--time", dest="time_limit", default=none, help="max runtime once started, e.g. 2h or 30m")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="aiseki",
        description="Queue GPU jobs on a shared machine; run as many at once as fit in GPU memory.",
        epilog=EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--home", help="state directory (default: $AISEKI_HOME or ~/.local/state/aiseki)")
    parser.add_argument("-V", "--version", action="store_true", help="print the version")
    sub = parser.add_subparsers(dest="command", metavar="COMMAND")

    run = sub.add_parser(
        "run",
        help="run a command when its GPU memory fits",
        epilog=EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    _add_job_options(run)
    run.add_argument("-d", "--detach", action="store_true", help="queue in the background and print the job id")
    run.add_argument(
        "-u",
        "--unique",
        action="store_true",
        help="if the same job (name, else command line) is already queued, use it instead of queueing another",
    )
    run.add_argument("cmd", nargs=argparse.REMAINDER, help="the command (after --)")

    submit = sub.add_parser(
        "submit",
        help="queue many jobs from a file (one per line: [options] command; # comments)",
        description="Queue the jobs of FILE ('-' for stdin) in the background. Each line is '[run options] command'; "
        "options given here are defaults for every line.",
    )
    _add_job_options(submit, defaults=True)
    submit.add_argument("file", help="queue file, or - for stdin")

    status = sub.add_parser("status", aliases=["st"], help="GPUs and jobs")
    status.add_argument("--json", action="store_true", help="machine-readable output")
    status.add_argument("-a", "--all", action="store_true", help="also show recently finished jobs")
    status.add_argument("-v", "--verbose", action="store_true", help="also list GPU processes outside aiseki")
    status.add_argument("-w", "--watch", action="store_true", help="keep updating every poll interval until Ctrl-C")

    cancel = sub.add_parser("cancel", help="cancel jobs (SIGTERM, SIGKILL after the grace period)")
    cancel.add_argument("ids", nargs="*", type=int)
    cancel.add_argument("--all", action="store_true", help="cancel every job in the queue")
    cancel.add_argument("--kill", action="store_true", help="SIGKILL at once")

    logs = sub.add_parser("logs", help="print a detached job's output")
    logs.add_argument("id", type=int)
    logs.add_argument("-f", "--follow", action="store_true", help="keep printing until the job ends")
    logs.add_argument("-t", "--tail", type=int, help="only the last N lines")

    wait = sub.add_parser("wait", help="wait until jobs finish; exit 0 if all succeeded, else the first failure's code")
    wait.add_argument("ids", nargs="+", type=int)
    wait.add_argument("-t", "--timeout", help="give up after this long (e.g. 2h): exit 124")

    retry = sub.add_parser("retry", help="queue finished jobs again (same options, current environment)")
    retry.add_argument("ids", nargs="+", type=int)

    history = sub.add_parser("history", help="finished jobs: exit code, peak memory, whether the GPU was shared")
    history.add_argument("-n", type=int, default=20, help="how many (default 20)")
    history.add_argument("--json", action="store_true")

    peaks = sub.add_parser("peaks", help="measured peak memory per job name (used by --mem auto)")
    peaks.add_argument("--forget", metavar="KEY", help="delete the measurements of KEY")
    peaks.add_argument("--json", action="store_true")

    config = sub.add_parser("config", help="show or set settings shared by all jobs in this home")
    config.add_argument("key", nargs="?")
    config.add_argument("value", nargs="?")
    config.add_argument("--unset", action="store_true", help="remove KEY from the config file")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.version:
        print(f"aiseki {__version__}")
        return 0
    if args.command is None:
        parser.print_help()
        return 2
    try:
        if args.command == "config":
            return _config(args)
        sched = Scheduler(args.home)
        handler = {
            "run": _run,
            "submit": _submit,
            "status": _status,
            "st": _status,
            "cancel": _cancel,
            "logs": _logs,
            "wait": _wait,
            "history": _history,
            "retry": _retry,
            "peaks": _peaks,
        }[args.command]
        return handler(sched, args)
    except (ValueError, KeyError, RuntimeError, OSError) as exc:  # BackendError is a RuntimeError
        message = exc.args[0] if isinstance(exc, KeyError) and exc.args else exc
        print(f"aiseki: error: {message}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130


def _job_kwargs(args: argparse.Namespace) -> dict[str, Any]:
    keys = ("mem", "gpus", "name", "priority", "exclusive", "on_exceed", "time_limit")
    kwargs = {k: getattr(args, k) for k in keys if getattr(args, k, None) is not None}
    if getattr(args, "gpu_ids", None):
        kwargs["gpu_ids"] = _int_list(args.gpu_ids, "--gpu-ids")
    if getattr(args, "after", None):
        kwargs["after"] = _int_list(args.after, "--after")
    if getattr(args, "after_any", None):
        kwargs["after_any"] = _int_list(args.after_any, "--after-any")
    return kwargs


def _int_list(text: str, origin: str) -> list[int]:
    try:
        items = [int(x) for x in text.split(",") if x.strip()]
    except ValueError:
        raise ValueError(f"{origin}={text!r} is not a comma-separated list of integers") from None
    if not items:
        raise ValueError(f"{origin}={text!r} is empty")
    return items


def _with_visible_devices(kwargs: dict[str, Any]) -> dict[str, Any]:
    """A job submitted with CUDA_VISIBLE_DEVICES set (and no --gpu-ids) may only use those GPUs.

    The indices are taken in nvidia-smi order (as with CUDA_DEVICE_ORDER=PCI_BUS_ID, and CUDA's default order when
    all GPUs are the same model). Empty means unset here.
    """
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if visible and "gpu_ids" not in kwargs:
        kwargs = {**kwargs, "gpu_ids": _int_list(visible, "CUDA_VISIBLE_DEVICES")}
    return kwargs


def _command(cmd: list[str]) -> list[str]:
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        raise ValueError("no command given: aiseki run [options] -- command [args]")
    return cmd


def _run(sched: Scheduler, args: argparse.Namespace) -> int:
    cmd = _command(args.cmd)
    kwargs = _with_visible_devices(_job_kwargs(args))
    if args.detach:
        print(sched.submit(cmd, unique=args.unique, **kwargs))
        return 0
    code = sched.run(cmd, unique=args.unique, **kwargs)
    return 1 if code is None else code


def _submit(sched: Scheduler, args: argparse.Namespace) -> int:
    if args.file == "-":
        text = sys.stdin.read()
    else:
        with open(args.file) as fh:
            text = fh.read()
    defaults = _job_kwargs(args)
    line_parser = argparse.ArgumentParser(prog="queue line", add_help=False, exit_on_error=False)
    _add_job_options(line_parser, defaults=True)
    line_parser.add_argument("cmd", nargs=argparse.REMAINDER)
    jobs = []
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        try:
            parsed = line_parser.parse_args(shlex.split(line, comments=True))
            cmd, kwargs = _command(parsed.cmd), _with_visible_devices({**defaults, **_job_kwargs(parsed)})
            sched.validate(JobSpec(cmd=cmd, **kwargs))  # check every line before queueing any
        except (argparse.ArgumentError, ValueError) as exc:
            raise ValueError(f"{args.file}:{number}: {exc}") from None
        jobs.append((cmd, kwargs))
    if not jobs:
        raise ValueError(f"{args.file}: no jobs")
    for cmd, kwargs in jobs:
        print(sched.submit(cmd, **kwargs), flush=True)
    return 0


def _status(sched: Scheduler, args: argparse.Namespace) -> int:
    if args.watch and args.json:
        raise ValueError("--watch cannot be used with --json")
    finished = 10 if args.all else 0
    if not args.watch:
        status = sched.status(finished=finished)
        print(json.dumps(status.to_dict(), indent=2) if args.json else format_status(status, args.verbose))
        return 0
    tty = sys.stdout.isatty()
    try:
        while True:
            text = format_status(sched.status(finished=finished), args.verbose)
            prefix = "\033[H\033[J" if tty else ""
            sys.stdout.write(prefix + text + "\n")
            sys.stdout.flush()
            time.sleep(sched.settings.poll)
    except KeyboardInterrupt:
        return 0


def format_status(status: Status, verbose: bool = False) -> str:
    """The text of ``aiseki status``: a GPU table, a job table, finished jobs, warnings."""
    now = time.time()
    lines = _table([GPU_HEADER, *(_gpu_row(g) for g in status.gpus)]) if status.gpus else ["no GPU information yet"]
    if verbose:
        lines += [
            f"  GPU{o['gpu']} outside: {o['user']} pid {o['pid']} {fmt_gib(o['mem'])}" for o in status.others
        ] or ["  no visible GPU processes outside aiseki"]
    lines.append("")
    if status.jobs:
        users = len({j.user for j in status.jobs}) > 1
        rows = [_job_row(j, now, users) for j in status.jobs]
        lines += _table([JOB_HEADER[:2] + ["USER"] * users + JOB_HEADER[2:], *rows])
    else:
        lines.append("no jobs")
    if status.finished:
        lines += ["", "recently finished:", *_history_rows(status.finished)]
    lines += [f"warning: {w}" for w in status.warnings]
    if status.time:
        lines.append(f"({status.source}, {fmt_duration(now - status.time)} ago; MEM/USED/PEAK are GiB per GPU)")
    return "\n".join(lines)


GPU_HEADER = ["GPU", "NAME", "TOTAL", "USED", "OURS", "OUTSIDE", "FREE", "PROCS", "NOTE"]
JOB_HEADER = ["ID", "NAME", "STATE", "GPUS", "MEM", "USED", "PEAK", "TIME", "NOTE"]
HISTORY_HEADER = ["ID", "NAME", "EXIT", "GPUS", "RESERVED", "PEAK", "RAN", "NOTE"]


def _gpu_row(g: dict[str, Any]) -> list[str]:
    procs = f"{g['visible']}/{g['processes']}" if g["visible"] < g["processes"] else str(g["processes"])
    return [
        str(g["index"]),
        g["name"].replace("NVIDIA ", ""),
        fmt_gib(g["total"]),
        fmt_gib(g["used"]),
        fmt_gib(g["ours"]),
        fmt_gib(g["outside"]),
        fmt_gib(max(g["free"], 0.0)),
        procs,
        g["blocked"] if g["managed"] else "not managed",
    ]


def _job_row(job: Job, now: float, with_user: bool) -> list[str]:
    head = [str(job.id), job.name, *([job.user] if with_user else [])]
    used = fmt_gib(max(job.usage.values())) if job.usage else "-"
    peak = fmt_gib(max(job.peak.values())) if job.peak else "-"
    if job.state is State.WAITING:
        mem = fmt_gib(job.mem) if job.mem is not None else "whole"
        return [*head, job.state.value, "-", mem, used, peak, fmt_duration(now - job.submitted), job.reason]
    flags = []
    if job.exceeded:
        flags.append("OVER " + ",".join(f"GPU{g} {fmt_gib(job.usage.get(g))}" for g in job.exceeded))
    if job.kill:
        flags.append("killed: over its reservation")
    if job.orphan:
        flags.append("orphan: its aiseki process is gone")
    if job.exclusive_gpu:
        flags.append("exclusive")
    if job.priority:
        flags.append(f"priority {job.priority}")
    if job.time_limit is not None:
        flags.append(f"limit {fmt_duration(job.time_limit)}")
    gpus = ",".join(map(str, job.assigned))
    mem = fmt_gib(max(job.reserved.values()))
    since = fmt_duration(now - (job.started_at or job.admitted_at or now))
    return [*head, job.state.value, gpus, mem, used, peak, since, "; ".join(flags)]


def _history_rows(records: list[dict[str, Any]]) -> list[str]:
    rows = [HISTORY_HEADER]
    for r in records:
        reserved = max((float(v) for v in (r.get("reserved") or {}).values()), default=0.0)
        notes = []
        if r.get("timed_out"):
            notes.append("timed out")
        if r.get("killed"):
            notes.append("killed: over reservation")
        elif r.get("exceeded"):
            notes.append("exceeded reservation")
        if r.get("shared"):
            notes.append("GPU shared (timings not clean)")
        ran = fmt_duration(float(r["ended"]) - float(r["started"])) if r.get("started") else "-"
        exit_code = "lost" if r.get("exit") is None else str(r["exit"])
        rows.append(
            [
                str(r["id"]),
                str(r["name"]),
                exit_code,
                ",".join(map(str, r.get("gpus") or [])),
                fmt_gib(reserved),
                fmt_gib(r.get("peak")),
                ran,
                "; ".join(notes),
            ]
        )
    return _table(rows)


def _table(rows: list[list[str]]) -> list[str]:
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    return ["  ".join(cell.ljust(w) for cell, w in zip(row, widths, strict=False)).rstrip() for row in rows]


def _cancel(sched: Scheduler, args: argparse.Namespace) -> int:
    ids = list(args.ids)
    if args.all:
        ids = sorted(sched.ledger.read().jobs)
    if not ids:
        raise ValueError("give job ids or --all")
    failed = 0
    for job_id in ids:
        try:
            print(sched.cancel(job_id, kill=args.kill))
        except KeyError as exc:
            print(f"aiseki: {exc.args[0]}", file=sys.stderr)
            failed = 1
    return failed


def _logs(sched: Scheduler, args: argparse.Namespace) -> int:
    path = sched.ledger.log_path(args.id)
    if not path.exists():
        job = sched.job(args.id)
        if job is not None:
            raise ValueError(f"job {args.id} has no log file: it runs attached to the terminal that started it")
        raise ValueError(f"no log for job {args.id}")
    with open(path, "rb") as fh:
        if args.tail:
            lines = fh.read().splitlines(keepends=True)[-args.tail :]
            sys.stdout.buffer.write(b"".join(lines))
        else:
            sys.stdout.buffer.write(fh.read())
        sys.stdout.flush()
        while args.follow:
            chunk = fh.read()
            if chunk:
                sys.stdout.buffer.write(chunk)
                sys.stdout.flush()
                continue
            if sched.job(args.id) is None:
                sys.stdout.buffer.write(fh.read())
                break
            time.sleep(WAIT_INTERVAL)
    return 0


def _wait(sched: Scheduler, args: argparse.Namespace) -> int:
    deadline = time.monotonic() + parse_duration(args.timeout) if args.timeout else None
    failure = 0
    for job_id in args.ids:
        left = None if deadline is None else max(0.0, deadline - time.monotonic())
        try:
            code = sched.wait(job_id, timeout=left)
        except TimeoutError as exc:
            print(f"aiseki: {exc}", file=sys.stderr)
            return TIMEOUT_EXIT
        failure = failure or (1 if code is None else code)
    return failure


def _retry(sched: Scheduler, args: argparse.Namespace) -> int:
    for job_id in args.ids:
        print(sched.retry(job_id))
    return 0


def _history(sched: Scheduler, args: argparse.Namespace) -> int:
    records = sched.ledger.read_history(args.n)
    if args.json:
        print(json.dumps(records, indent=2))
    elif records:
        print("\n".join(_history_rows(records)))
    else:
        print("no finished jobs yet")
    return 0


def _peaks(sched: Scheduler, args: argparse.Namespace) -> int:
    if args.forget:
        if not sched.forget(args.forget):
            raise ValueError(f"no measurements for {args.forget!r}")
        print(f"forgot {args.forget!r}")
        return 0
    peaks = sched.peaks()
    if args.json:
        print(json.dumps(peaks, indent=2))
        return 0
    if not peaks:
        print("no measurements yet (they are recorded when jobs finish)")
        return 0
    rows = [["KEY", "RUNS", "LAST PEAK", "AUTO RESERVES"]]
    for key, entry in sorted(peaks.items()):
        runs = entry.get("runs", [])
        mem, _ = resolve_mem(JobSpec(cmd=["-"], name=key), peaks, sched.settings)
        rows.append(
            [
                key,
                str(len(runs)),
                fmt_gib(runs[-1].get("peak")) if runs else "-",
                fmt_gib(mem) if mem is not None else "whole GPU",
            ]
        )
    print("\n".join(_table(rows)))
    return 0


def _config(args: argparse.Namespace) -> int:
    home = Path(args.home).expanduser() if args.home else default_home()
    if args.key and (args.value is not None or args.unset):
        save_setting(home, args.key, None if args.unset else args.value)
    settings = load_settings(home)
    names = [f.name for f in fields(Settings)]
    if args.key and args.key not in names:
        raise ValueError(f"unknown setting {args.key!r}; known: {', '.join(names)}")
    for name in [args.key] if args.key else names:
        value = getattr(settings, name)
        env = f"AISEKI_{name.upper()}"
        source = " (from $" + env + ")" if env in os.environ else ""
        print(f"{name} = {value}{source}")
    if not args.key:
        print(f"# file: {home / 'config.json'}; environment variables AISEKI_<NAME> override it")
    return 0
