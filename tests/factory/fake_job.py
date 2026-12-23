"""``dataset.build`` with the stand-in renderer, for the job, HTTP and MCP tests. The worker
process imports it by name. ``ORSS_FAKE_CHIP_S`` makes a chip take that long; ``ORSS_FAKE_FAIL``
names a dataset seed whose renders raise; ``ORSS_FAKE_NOISE`` is the renderer's noise;
the inputs count as measured unless ``ORSS_FAKE_LIMITED`` is set. With ``ORSS_FAKE_WAIT_FILE``
the job does not start to read until that file is there."""

import os
import time
from pathlib import Path
from typing import Any

from tests.factory.fake_run import fake_render

from orss.services import datasets
from orss.services.dataset_jobs import (
    BuildDatasetParameters,
    BuildDatasetResult,
    build_project_dataset,
)
from orss.services.datasets import Rendered
from orss.services.jobs.context import JobContext


def _render(*args: Any, check_cancelled: Any = None, **kwargs: Any) -> Rendered:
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
