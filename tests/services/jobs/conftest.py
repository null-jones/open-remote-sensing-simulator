"""Fixtures for the job runner tests: real worker processes, always cleaned up.

Every job a test starts is cancelled at the end; a worker that ignores that is killed by the
process ids the runner recorded (processes these tests started, nobody else's).
"""

import contextlib
import json
import os
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from orss.services.jobs import JobRunner, JobStatus, OperationRegistry

WAIT_S = 60.0
"""Upper bound for waiting on a worker; real jobs here take under a second."""


def poll(predicate: Callable[[], Any], timeout_s: float = WAIT_S, interval_s: float = 0.02) -> Any:
    """Call ``predicate`` until it returns something truthy; fail after ``timeout_s``."""
    deadline = time.monotonic() + timeout_s
    while True:
        value = predicate()
        if value:
            return value
        if time.monotonic() > deadline:
            pytest.fail(f"condition not met within {timeout_s} s")
        time.sleep(interval_s)


def _kill_recorded(runner: JobRunner, job_id: str) -> None:
    """SIGKILL the processes the runner recorded for ``job_id`` (processes these tests started)
    and nothing else: a recorded pid is used only while it still leads its own process group,
    which is how the runner starts them."""
    try:
        details = runner.inspect(job_id, log_lines=0)
    except Exception:
        return
    for pid in (details.worker_pid, details.supervisor_pid):
        if pid and pid > 1:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                if os.getpgid(pid) == pid:
                    os.killpg(pid, signal.SIGKILL)


def _live_ids(runner: JobRunner) -> list[str]:
    return [
        job.job_id
        for job in runner.list_jobs(states=["queued", "starting", "running"], limit=1000).jobs
    ]


def _stop_all(runner: JobRunner) -> None:
    """Cancel every job still queued, starting or running. A cooperative job ends within a
    fraction of a second; one that is still there after a short wait (it ignores cancel) is
    killed by its recorded pids at once, so teardown never waits for a grace period."""
    for _ in range(20):
        live = _live_ids(runner)
        if not live:
            return
        for job_id in live:
            with contextlib.suppress(Exception):
                runner.cancel(job_id)
        deadline = time.monotonic() + 0.5
        while time.monotonic() < deadline and _live_ids(runner):
            time.sleep(0.02)
        for job_id in _live_ids(runner):
            _kill_recorded(runner, job_id)
        time.sleep(0.05)


@pytest.fixture
def make_runner(tmp_path: Path) -> Iterator[Callable[..., JobRunner]]:
    """Factory for runners on ``tmp_path/jobs`` (same directory unless ``jobs_dir`` is given)."""
    runners: list[JobRunner] = []

    def make(**kwargs: Any) -> JobRunner:
        kwargs.setdefault("jobs_dir", tmp_path / "jobs")
        kwargs.setdefault("registry", OperationRegistry.with_builtins())
        runner = JobRunner(**kwargs)
        runners.append(runner)
        return runner

    yield make
    for runner in runners:
        with contextlib.suppress(Exception):
            _stop_all(runner)


@pytest.fixture
def runner(make_runner: Callable[..., JobRunner]) -> JobRunner:
    """A runner with a concurrency limit of 4 and a short default cancel grace."""
    return make_runner(max_concurrent=4, default_cancel_grace_s=30.0)


@pytest.fixture
def wait_for_step() -> Callable[[JobRunner, str, int], JobStatus]:
    """``wait_for_step(runner, job_id, n)``: block until the job reports at least step ``n``."""

    def wait(runner: JobRunner, job_id: str, step: int) -> JobStatus:
        def reached() -> JobStatus | None:
            status = runner.status(job_id)
            if status.is_terminal or status.progress.stage.startswith(f"step {step} "):
                return status
            if status.progress.stage.startswith("step "):
                done = int(status.progress.stage.split()[1])
                return status if done >= step else None
            return None

        status: JobStatus = poll(reached)
        return status

    return wait


@pytest.fixture
def run_python(clean_subprocess_env: dict[str, str]) -> Callable[[str, list[str]], str]:
    """Run a script in a fresh interpreter (``-P``), return its stdout; fail on a non-zero exit."""

    def run(script: str, args: list[str]) -> str:
        done = subprocess.run(
            [sys.executable, "-P", "-c", script, *args],
            capture_output=True,
            text=True,
            env=clean_subprocess_env,
            timeout=WAIT_S,
            check=False,
        )
        assert done.returncode == 0, done.stderr
        return done.stdout

    return run


@pytest.fixture
def read_json() -> Callable[[Path], Any]:
    def read(path: Path) -> Any:
        return json.loads(path.read_text(encoding="utf-8"))

    return read


def prepare_job(
    jobs_dir: Path,
    job_id: str,
    *,
    operation: str = "test.sleep_count",
    parameters: dict[str, Any] | None = None,
    state: str = "queued",
    output_dir: Path | None = None,
    project_root: Path | None = None,
    area: str | None = None,
    grace_s: float = 5.0,
    seq: int = 1,
    spec: Any = None,
    output_prepared: bool | None = None,
    project: str | None = None,
    project_id: str | None = None,
) -> Any:
    """Write a job directory by hand (no worker is started) and return its ``JobPaths``.

    ``output_prepared`` says whether the job's output directory counts as created by the worker
    (the marker file the partial-output marker needs); it defaults to true when there is an
    output directory."""
    from orss.services.jobs._layout import JobPaths, JobRecord, StateFile
    from orss.services.jobs._store import JobStore
    from orss.services.jobs.registry import BUILTIN_SPECS

    store = JobStore(jobs_dir)
    if spec is None:
        spec = next(s for s in BUILTIN_SPECS if s.name == operation)
    paths: JobPaths = store.paths(job_id)
    paths.directory.mkdir()
    record = JobRecord(
        job_id=job_id,
        seq=seq,
        operation=spec,
        parameters=parameters or {},
        output_dir=str(output_dir) if output_dir else None,
        project=project,
        project_id=project_id,
        project_root=str(project_root) if project_root else None,
        area=area,
        cancel_grace_s=grace_s,
        submitted_utc=datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC),
    )
    paths.record.write_text(record.model_dump_json(), encoding="utf-8")
    paths.state.write_text(StateFile(state=state).model_dump_json(), encoding="utf-8")  # type: ignore[arg-type]
    store.place_entry(record, state)
    if output_prepared if output_prepared is not None else output_dir is not None:
        paths.output_prepared.write_text("prepared", encoding="utf-8")
    return paths


@pytest.fixture
def prepare() -> Callable[..., Any]:
    """``prepare(jobs_dir, job_id, ...)``: write a job directory by hand, start no worker."""
    return prepare_job


@pytest.fixture(name="poll")
def poll_fixture() -> Callable[..., Any]:
    """``poll(predicate, timeout_s=60)``: call until truthy, return its value, else fail."""
    return poll


@pytest.fixture
def wait_for_start(poll: Callable[..., Any]) -> Callable[[JobRunner, str], JobStatus]:
    """``wait_for_start(runner, job_id)``: block until the operation has reported once."""

    def wait(runner: JobRunner, job_id: str) -> JobStatus:
        def started() -> JobStatus | None:
            status = runner.status(job_id)
            return status if status.is_terminal or status.progress.stage else None

        result: JobStatus = poll(started)
        return result

    return wait
