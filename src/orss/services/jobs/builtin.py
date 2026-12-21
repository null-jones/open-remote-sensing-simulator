"""Built-in test operations: a sleep-and-count job that reports progress, and a job that fails.

They exist to test the runner and the interfaces over it. The real operations (material pack
build, render, simulation run) are registered by later packages.
"""

import os
import signal
import time
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from orss.services.jobs.context import JobContext
from orss.services.jobs.models import CostEstimate

__all__ = [
    "FailParameters",
    "FailResult",
    "SleepCountParameters",
    "SleepCountResult",
    "estimate_sleep_count",
    "fail",
    "sleep_count",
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
            (context.output_dir / name).write_text(f"step {step}\n", encoding="utf-8")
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
