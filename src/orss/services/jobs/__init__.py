"""Local job runner: long operations as jobs in worker processes, polled by status.

Interfaces (CLI, HTTP API, MCP server, Studio) submit a named operation with validated
parameters and poll for progress, so a language model or a web page is never blocked by a long
build or render. State is kept on disk, so jobs survive the submitting process. See
``docs/jobs.md``.
"""

from orss.services.jobs.context import (
    CancellationToken,
    JobContext,
    ProgressReporter,
)
from orss.services.jobs.models import (
    CostEstimate,
    FieldIssue,
    JobErrorInfo,
    JobInput,
    JobListing,
    JobOutcome,
    JobProblem,
    JobProgress,
    JobState,
    JobStatus,
    OperationInfo,
    OperationSpec,
    PruneResult,
    WaitResult,
    error_info,
)
from orss.services.jobs.registry import (
    DEFAULT_REGISTRY,
    OperationRegistry,
    register_operation,
)
from orss.services.jobs.runner import JobRunner

__all__ = [
    "DEFAULT_REGISTRY",
    "CancellationToken",
    "CostEstimate",
    "FieldIssue",
    "JobContext",
    "JobErrorInfo",
    "JobInput",
    "JobListing",
    "JobOutcome",
    "JobProblem",
    "JobProgress",
    "JobRunner",
    "JobState",
    "JobStatus",
    "OperationInfo",
    "OperationRegistry",
    "OperationSpec",
    "ProgressReporter",
    "PruneResult",
    "WaitResult",
    "error_info",
    "register_operation",
]
