"""Built-in test operations: a sleep-and-count job that reports progress, and a job that fails.

They exist to test the runner and the interfaces over it. The real operations (material pack
build, render, simulation run) are registered by later packages.
"""

import os
import signal
import subprocess
import sys
import time
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from orss.services.jobs.context import JobContext
from orss.services.jobs.models import CostEstimate, JobInput

__all__ = [
    "EchoInputsParameters",
    "EchoInputsResult",
    "FailParameters",
    "FailResult",
    "SleepCountParameters",
    "SleepCountResult",
    "StressParameters",
    "StressResult",
    "echo_inputs",
    "estimate_sleep_count",
    "estimate_stress",
    "fail",
    "sleep_count",
    "stress",
]


class SleepCountParameters(BaseModel):
    """Parameters of ``test.sleep_count``."""

    model_config = ConfigDict(extra="forbid")

    steps: int = Field(default=5, ge=1, le=100_000, description="number of steps to count")
    step_interval_s: float = Field(
        default=0.1, ge=0, le=60, description="pause after each step, seconds"
    )
    cooperative: bool = Field(
        default=True, description="check for cancellation after every step; false ignores it"
    )
    ignore_sigterm: bool = Field(
        default=False, description="ignore SIGTERM, so that only SIGKILL can stop the process"
    )
    write_files: bool = Field(
        default=False, description="write one small file per step into the output directory"
    )


class SleepCountResult(BaseModel):
    """Result of ``test.sleep_count``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    steps_completed: int
    files_written: tuple[str, ...] = ()


def sleep_count(parameters: SleepCountParameters, context: JobContext) -> SleepCountResult:
    """Count ``steps`` steps, sleeping ``step_interval_s`` after each and reporting progress.

    Cancellation is checked before each step unless ``cooperative`` is false.
    """
    files: list[str] = []
    if parameters.ignore_sigterm:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
    context.progress.report(0.0, "started")
    for step in range(1, parameters.steps + 1):
        if parameters.cooperative:
            context.cancel.raise_if_cancelled()
        if parameters.write_files and context.output_dir is not None:
            name = f"step_{step:05d}.txt"
            fd = context.open_output(name)  # re-checks the directory, writes through the handle
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(f"step {step}\n")
            files.append(name)
        time.sleep(parameters.step_interval_s)
        context.progress.report(step / parameters.steps, f"step {step} of {parameters.steps}")
        context.progress.log(f"finished step {step}")
    return SleepCountResult(steps_completed=parameters.steps, files_written=tuple(files))


def estimate_sleep_count(parameters: SleepCountParameters) -> CostEstimate:
    """Cost of ``test.sleep_count``: ``steps * step_interval_s`` seconds plus start-up, and
    ``steps * 8`` bytes of files when ``write_files`` is set."""
    return CostEstimate(
        time_s=parameters.steps * parameters.step_interval_s + 0.5,
        disk_bytes=parameters.steps * 8 if parameters.write_files else 0,
        confidence="medium",
        basis="steps x step_interval_s plus about 0.5 s of process start-up",
    )


class FailParameters(BaseModel):
    """Parameters of ``test.fail``."""

    model_config = ConfigDict(extra="forbid")

    mode: Literal["raise", "exit", "kill_self"] = Field(
        default="raise",
        description="raise an exception; exit the process with exit_status; or SIGKILL itself",
    )
    message: str = Field(default="deliberate failure", description="exception message")
    exit_status: int = Field(default=3, ge=1, le=255, description="status for mode 'exit'")
    delay_s: float = Field(default=0.0, ge=0, le=60, description="wait before failing, seconds")


class FailResult(BaseModel):
    """Result type of ``test.fail`` (it never returns one)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    unreachable: bool = True


def fail(parameters: FailParameters, context: JobContext) -> FailResult:
    """Fail on purpose in the way ``mode`` says."""
    context.progress.report(0.0, "about to fail")
    time.sleep(parameters.delay_s)
    if parameters.mode == "exit":
        os._exit(parameters.exit_status)
    if parameters.mode == "kill_self":
        os.kill(os.getpid(), signal.SIGKILL)
        time.sleep(60)  # pragma: no cover - the signal ends the process first
    raise RuntimeError(parameters.message)


class StressParameters(BaseModel):
    """Parameters of ``test.stress``."""

    model_config = ConfigDict(extra="forbid")

    mode: Literal[
        "big_result",
        "nonfinite_result",
        "huge_int",
        "noisy",
        "control_error",
        "slow_log",
        "grandchild",
        "fork_holder",
        "subdir",
        "big_basis",
        "estimator_error",
    ] = Field(
        description=(
            "big_result: return size_bytes of text; nonfinite_result: return NaN; huge_int: "
            "return 2**70; noisy: print size_bytes to stdout then succeed; control_error: raise "
            "with control characters and a long message; slow_log: log size_bytes characters; "
            "grandchild: start a program that outlives the job for interval_s seconds with every "
            "descriptor open, return its pid in text; fork_holder: the same with a forked "
            "process, which inherits descriptors whatever their flags; subdir: write a file "
            "into the subdirectory named by note (default 'store.zarr') of the output "
            "directory; big_basis: succeed, but whose cost estimate has a basis of size_bytes "
            "characters; estimator_error: succeed, but whose cost estimator raises"
        )
    )
    size_bytes: int = Field(default=1000, ge=0, le=200_000_000, description="size of the output")
    interval_s: float = Field(
        default=0.0, ge=0, le=10, description="pause between 1 KiB chunks of noisy output"
    )
    delay_s: float = Field(default=0.0, ge=0, le=60, description="wait before acting, seconds")
    factor: float = Field(default=1.0, description="an unbounded number (tests of NaN and inf)")
    note: str = Field(default="", description="free text carried in the parameters")


class StressResult(BaseModel):
    """Result of ``test.stress``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    text: str = ""
    number: float = 0.0
    big: int = 0


def stress(parameters: StressParameters, context: JobContext) -> StressResult:
    """Produce awkward output on purpose (very large, non-finite, noisy or hostile text)."""
    mode = parameters.mode
    time.sleep(parameters.delay_s)
    if mode == "big_result":
        return StressResult(text="x" * parameters.size_bytes)
    if mode == "nonfinite_result":
        return StressResult(number=float("nan"))
    if mode == "huge_int":
        return StressResult(big=2**70)
    if mode == "noisy":
        chunk = "n" * 1023 + "\n"
        for _ in range(parameters.size_bytes // 1024):
            os.write(1, chunk.encode())
            if parameters.interval_s:
                time.sleep(parameters.interval_s)
        return StressResult(text="done")
    if mode == "slow_log":
        context.progress.log("l" * parameters.size_bytes)
        return StressResult(text="done")
    if mode == "grandchild":
        code = f"import time; time.sleep({parameters.interval_s})"
        child = subprocess.Popen(  # noqa: S603 - fixed command, a test operation
            [sys.executable, "-c", code], close_fds=False, start_new_session=True
        )
        return StressResult(text=str(child.pid))
    if mode == "fork_holder":
        pid = os.fork()
        if pid == 0:  # pragma: no cover - runs in the forked child
            os.setsid()
            time.sleep(parameters.interval_s)
            os._exit(0)
        return StressResult(text=str(pid))
    if mode == "subdir":
        name = parameters.note or "store.zarr"
        with context.output_subdir(name) as sub:
            fd = sub.open("chunk.0")
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write("data\n")
            sub.check()
        return StressResult(text=name)
    if mode in ("big_basis", "estimator_error"):
        return StressResult(text="done")
    raise RuntimeError("\x1b[31mred\x1b[0m \u202eevil" + "z" * 10_000)


def estimate_stress(parameters: StressParameters) -> CostEstimate:
    """Cost of ``test.stress``: one second; in mode ``big_basis`` the ``basis`` is
    ``size_bytes`` characters long, in mode ``estimator_error`` this raises (both test the
    runner's handling of an estimator)."""
    if parameters.mode == "estimator_error":
        raise RuntimeError("the estimator of test.stress is broken on purpose")
    basis = "b" * parameters.size_bytes if parameters.mode == "big_basis" else "fixed"
    return CostEstimate(time_s=1.0, confidence="low", basis=basis)


class EchoInputsParameters(BaseModel):
    """Parameters of ``test.echo_inputs`` (none)."""

    model_config = ConfigDict(extra="forbid")


class EchoInputsResult(BaseModel):
    """Result of ``test.echo_inputs``: what the operation was given."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    inputs: tuple[JobInput, ...]
    output_dir_name: str | None


def echo_inputs(parameters: EchoInputsParameters, context: JobContext) -> EchoInputsResult:
    """Return the job's pinned ``inputs`` and the name of its output directory."""
    name = None if context.output_dir is None else context.output_dir.name
    return EchoInputsResult(inputs=context.inputs, output_dir_name=name)
