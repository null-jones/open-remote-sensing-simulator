"""``dataset.build`` with the stand-in renderer, for the job, HTTP and MCP tests. The worker
process imports it by name. ``ORSS_FAKE_CHIP_S`` makes a chip take that long; ``ORSS_FAKE_FAIL``
names a dataset seed whose renders raise."""

import os
import time
from typing import Any

from tests.factory.fake_run import fake_render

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
    return fake_render(*args, **kwargs)


def build(parameters: BuildDatasetParameters, context: JobContext) -> BuildDatasetResult:
    return build_project_dataset(parameters, context, render=_render)
