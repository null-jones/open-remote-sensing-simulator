"""Services: the one service layer behind every interface.

Holds the typed operations on projects, scenes, sensors, atmospheres, runs and
results. The CLI, HTTP API, MCP server and Web Studio are thin adapters over
this package; behaviour lives here and nowhere else.

Job runner (long operations as polled jobs): :mod:`orss.services.jobs`.
"""

from orss.services.jobs import (
    CostEstimate,
    JobErrorInfo,
    JobListing,
    JobOutcome,
    JobRunner,
    JobStatus,
    OperationInfo,
    OperationSpec,
    WaitResult,
    register_operation,
)

__all__ = [
    "CostEstimate",
    "JobErrorInfo",
    "JobListing",
    "JobOutcome",
    "JobRunner",
    "JobStatus",
    "OperationInfo",
    "OperationSpec",
    "WaitResult",
    "register_operation",
]
