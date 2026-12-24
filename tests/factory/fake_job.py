"""``dataset.build`` with the stand-in renderer, for the job, HTTP and MCP tests. The worker
process imports it by name. ``ORSS_FAKE_CHIP_S`` makes a chip take that long; ``ORSS_FAKE_FAIL``
names a render (from 1) that raises; ``ORSS_FAKE_NOISE`` is the renderer's noise;
the inputs count as measured unless ``ORSS_FAKE_LIMITED`` is set. With ``ORSS_FAKE_WAIT_FILE``
the job does not start to read until that file is there. With ``ORSS_FAKE_HOLD`` (``n:file``)
the render after the ``n``-th waits for the file; ``ORSS_FAKE_DISK_FULL_AFTER`` (``n``) makes it
fail as on a full disk; ``ORSS_FAKE_FILL`` names a file that the third render
writes before it fails; ``ORSS_FAKE_RENDERS`` names a file that gets a line per render."""

import errno
import os
import time
from pathlib import Path
from typing import Any

from tests.factory.fake_run import fake_render

from orss.services import datasets
from orss.services.dataset_jobs import (
    BuildDatasetParameters,
    BuildDatasetResult,
    PreviewParameters,
    PreviewResult,
    build_project_dataset,
    preview_project_dataset,
)
from orss.services.datasets import Rendered
from orss.services.jobs.context import JobContext

_rendered = 0


def _render(*args: Any, check_cancelled: Any = None, **kwargs: Any) -> Rendered:
    global _rendered
    if (full := os.environ.get("ORSS_FAKE_DISK_FULL_AFTER")) and _rendered >= int(full):
        raise OSError(errno.ENOSPC, "No space left on device")
    if hold := os.environ.get("ORSS_FAKE_HOLD"):
        after, _, release = hold.partition(":")
        while _rendered >= int(after) and not Path(release).exists():
            if check_cancelled is not None:
                check_cancelled()
            time.sleep(0.05)
    _rendered += 1
    if (fill := os.environ.get("ORSS_FAKE_FILL")) and _rendered == 3:
        Path(fill).touch()
        raise RuntimeError("no room for the run")
    if os.environ.get("ORSS_FAKE_FAIL") == str(_rendered):
        raise RuntimeError("the stand-in renderer fails here")
    if log := os.environ.get("ORSS_FAKE_RENDERS"):
        with Path(log).open("a") as out:
            out.write(f"{args[0].run['seed']}\n")
    until = time.monotonic() + float(os.environ.get("ORSS_FAKE_CHIP_S", "0"))
    while time.monotonic() < until:
        if check_cancelled is not None:
            check_cancelled()
        time.sleep(0.05)
    if noise := os.environ.get("ORSS_FAKE_NOISE"):
        kwargs["noise"] = float(noise)
    return fake_render(*args, **kwargs)


def build(parameters: BuildDatasetParameters, context: JobContext) -> BuildDatasetResult:
    if gate := os.environ.get("ORSS_FAKE_WAIT_FILE"):
        while not Path(gate).exists():
            context.cancel.raise_if_cancelled()
            time.sleep(0.05)
    found = datasets.input_warnings
    if not os.environ.get("ORSS_FAKE_LIMITED"):
        datasets.input_warnings = lambda: ()
    try:
        return build_project_dataset(parameters, context, render=_render)
    finally:
        datasets.input_warnings = found


def preview(parameters: PreviewParameters, context: JobContext) -> PreviewResult:
    found = datasets.input_warnings
    datasets.input_warnings = lambda: ()
    try:
        return preview_project_dataset(parameters, context, render=_render)
    finally:
        datasets.input_warnings = found
