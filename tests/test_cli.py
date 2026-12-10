"""The command line: queue files, status output, config."""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
from conftest import Machine

from aiseki.cli import main


def cli(m: Machine, *args: str, stdin: str | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "aiseki", "--home", str(m.home), *args],
        input=stdin,
        capture_output=True,
        text=True,
        timeout=120,
        env={**__import__("os").environ, "AISEKI_POLL": "0.1", "AISEKI_MARGIN": "0"},
    )


def test_run_status_wait_logs(machine) -> None:
    m: Machine = machine([24])
    out = cli(m, "run", "--mem", "2G", "--", sys.executable, "-c", "print('hi')")
    assert out.returncode == 0 and "hi" in out.stdout and "job 1" in out.stderr
    job = cli(m, "run", "-d", "-m", "2G", "-n", "bg", sys.executable, "-c", "print('bg')").stdout.strip()
    assert cli(m, "wait", job).returncode == 0
    assert "bg" in cli(m, "logs", job).stdout
    status = cli(m, "status", "-a")
    assert "GPU" in status.stdout and "recently finished" in status.stdout and " bg " in status.stdout
    data = json.loads(cli(m, "status", "--json").stdout)
    assert data["gpus"][0]["total"] == 24 and data["jobs"] == []
    assert "bg" in cli(m, "history").stdout


def test_submit_queue_file(machine, tmp_path: Path) -> None:
    m: Machine = machine([24])
    queue = tmp_path / "jobs.txt"
    queue.write_text(
        "# a comment\n"
        f"--name a {sys.executable} -c 'print(1)'\n"
        "\n"
        f"-n b --mem 3G -- {sys.executable} -c 'print(2)'  # trailing comment\n"
    )
    out = cli(m, "submit", "--mem", "1G", str(queue))
    assert out.returncode == 0, out.stderr
    ids = out.stdout.split()
    assert len(ids) == 2
    assert cli(m, "wait", *ids).returncode == 0
    history = {r["name"]: r for r in json.loads(cli(m, "history", "--json").stdout)}
    assert history["a"]["reserved"] == {"0": 1.0} and history["b"]["reserved"] == {"0": 3.0}


def test_submit_reports_the_bad_line(machine, tmp_path: Path) -> None:
    m: Machine = machine([24])
    queue = tmp_path / "jobs.txt"
    queue.write_text("--mem 1G echo ok\n--mem 99G echo too-big\n")
    out = cli(m, "submit", str(queue))
    assert out.returncode == 2 and "jobs.txt:2" in out.stderr and "never fit" in out.stderr
    assert out.stdout == ""  # nothing was queued
    assert json.loads(cli(m, "status", "--json").stdout)["jobs"] == []


def test_errors_are_one_line(machine) -> None:
    m: Machine = machine([24])
    out = cli(m, "run", "--mem", "lots", "--", "true")
    assert out.returncode == 2 and out.stderr.startswith("aiseki: error: invalid memory size")
    assert cli(m, "cancel", "42").returncode == 1
    assert "no command" in cli(m, "run", "--mem", "1G").stderr


def test_config(tmp_path: Path, capsys, monkeypatch) -> None:
    monkeypatch.delenv("AISEKI_AGE", raising=False)
    assert main(["--home", str(tmp_path), "config", "age", "5m"]) == 0
    assert "age = 300.0" in capsys.readouterr().out
    assert main(["--home", str(tmp_path), "config"]) == 0
    assert "margin = 2.0" in capsys.readouterr().out
    assert main(["--home", str(tmp_path), "config", "bogus", "1"]) == 2


def test_version_and_help(capsys) -> None:
    assert main(["--version"]) == 0
    assert capsys.readouterr().out.startswith("aiseki ")
    assert main([]) == 2


def test_a_machine_without_gpus(tmp_path: Path) -> None:
    """status explains the missing GPU; run fails with one clear line instead of a traceback."""
    env = {**__import__("os").environ, "PATH": str(tmp_path), "AISEKI_BACKEND": "nvidia-smi"}
    home = ["--home", str(tmp_path / "home")]
    status = subprocess.run([sys.executable, "-m", "aiseki", *home, "status"], capture_output=True, text=True, env=env)
    assert status.returncode == 0 and "GPU query failed: nvidia-smi not found on PATH" in status.stdout
    run = subprocess.run(
        [sys.executable, "-m", "aiseki", *home, "run", "--mem", "1G", "true"], capture_output=True, text=True, env=env
    )
    assert run.returncode == 2 and run.stderr == "aiseki: error: nvidia-smi not found on PATH\n"


def test_auto_backend_reports_every_reason(monkeypatch, tmp_path: Path) -> None:
    from aiseki.backends import BackendError, open_backend

    monkeypatch.setitem(sys.modules, "pynvml", None)  # as if nvidia-ml-py were not installed
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(BackendError) as exc:
        open_backend("auto")
    assert str(exc.value) == "no GPU backend available (nvidia-ml-py is not installed; nvidia-smi not found on PATH)"


def test_display_names() -> None:
    from aiseki.spec import JobSpec

    assert JobSpec(cmd=["python", "-u", "train.py", "--lr", "1"]).display_name == "train.py"
    assert JobSpec(cmd=["torchrun", "--nproc-per-node", "2", "/runs/sft.py"]).display_name == "sft.py"
    assert JobSpec(cmd=["python", "-m", "pkg.eval", "--x"]).display_name == "pkg.eval"
    assert JobSpec(cmd=["/usr/bin/vllm", "serve", "model"]).display_name == "vllm"
    assert JobSpec(cmd=["uv", "run", "eval.py"], name="eval").display_name == "eval"


def test_wait_timeout_and_retry(machine) -> None:
    m: Machine = machine([24])
    job = cli(m, "run", "-d", "-m", "1G", "--", sys.executable, "-c", "import time; time.sleep(30)").stdout.strip()
    out = cli(m, "wait", "--timeout", "0.3", job)
    assert out.returncode == 124 and f"job {job} still in the queue" in out.stderr
    cli(m, "cancel", job)
    assert cli(m, "wait", job).returncode == 143
    again = cli(m, "retry", job).stdout.strip()
    assert again == str(int(job) + 1)
    cli(m, "cancel", again)


def test_status_shows_users_and_outside_processes(machine) -> None:
    from aiseki.cli import format_status

    m: Machine = machine([24])
    m.outside([{"gpu": 0, "mem": 7, "pid": __import__("os").getpid()}])
    sched = m.scheduler()
    status = sched.status()
    assert status.others[0]["user"] == __import__("getpass").getuser() and status.others[0]["mem"] == 7
    text = format_status(status, verbose=True)
    assert f"GPU0 outside: {status.others[0]['user']} pid" in text and "7G" in text
    from aiseki.jobs import Job, State

    jobs = [
        Job(i, f"j{i}", f"j{i}", user, ["x"], "/", 1.0, "1G", state=State.WAITING)
        for i, user in ((1, "ann"), (2, "bob"))
    ]
    text = format_status(replace(status, jobs=jobs))
    assert "USER" in text and " ann " in text and " bob " in text
    assert "USER" not in format_status(replace(status, jobs=jobs[:1]))


def test_cli_after_time_and_status_watch(machine) -> None:
    m: Machine = machine([24])
    j1 = cli(m, "run", "-d", "-m", "1G", "--", sys.executable, "-c", "import time; time.sleep(0.3)").stdout.strip()
    j2 = cli(m, "run", "-d", "-m", "1G", "--after", j1, "--time", "10s", "--", sys.executable, "-c", "print('ok')")
    assert j2.returncode == 0, j2.stderr
    assert cli(m, "wait", j1, j2.stdout.strip()).returncode == 0
    timed = cli(m, "run", "-m", "1G", "--time", "0.4s", "--", sys.executable, "-c", "import time; time.sleep(30)")
    assert timed.returncode == 143
    assert "timed out" in cli(m, "history").stdout
    bad_watch = cli(m, "status", "--watch", "--json")
    assert bad_watch.returncode == 2 and "--watch cannot be used with --json" in bad_watch.stderr
    watch = subprocess.Popen(
        [sys.executable, "-m", "aiseki", "--home", str(m.home), "status", "-w"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env={**__import__("os").environ, "AISEKI_POLL": "0.1", "AISEKI_MARGIN": "0"},
    )
    assert watch.stdout is not None
    first_line = watch.stdout.readline()
    assert "GPU" in first_line
    watch.send_signal(__import__("signal").SIGINT)
    assert watch.wait(timeout=10) == 0
