"""Local job runner: long operations as jobs in worker processes, polled by status.

Interfaces (CLI, HTTP API, MCP server, Studio) submit a named operation with validated
parameters and poll for progress, so a language model or a web page is never blocked by a long
build or render. State is kept on disk, so jobs survive the submitting process. See
``docs/guides/jobs.md``.
"""

from orss.services.jobs._layout import PARTIAL_MARKER_NAME
from orss.services.jobs.context import (
    CancellationToken,
    JobContext,
    OutputDirectory,
    ProgressReporter,
)
from orss.services.jobs.models import (
    CostEstimate,
    FieldIssue,
    JobDetails,
    JobErrorInfo,
    JobInput,
    JobListing,
    JobLog,
    JobOutcome,
    JobProgress,
    JobState,
    JobStatus,
    OperationInfo,
    OperationSpec,
    Problem,
    PruneResult,
    WaitResult,
)
from orss.services.jobs.registry import (
    DEFAULT_REGISTRY,
    OperationRegistry,
    register_operation,
)
from orss.services.jobs.runner import JobRunner, delete_project

__all__ = [
    "DEFAULT_REGISTRY",
    "PARTIAL_MARKER_NAME",
    "CancellationToken",
    "CostEstimate",
    "FieldIssue",
    "JobContext",
    "JobDetails",
    "JobErrorInfo",
    "JobInput",
    "JobListing",
    "JobLog",
    "JobOutcome",
    "JobProgress",
    "JobRunner",
    "JobState",
    "JobStatus",
    "OperationInfo",
    "OperationRegistry",
    "OperationSpec",
    "OutputDirectory",
    "Problem",
    "ProgressReporter",
    "PruneResult",
    "WaitResult",
    "delete_project",
    "register_operation",
]
