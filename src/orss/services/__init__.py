"""Services: the one service layer behind every interface.

Holds the typed operations on projects, scenes, sensors, atmospheres, runs and
results. The CLI, HTTP API, MCP server and Web Studio are thin adapters over
this package; behaviour lives here and nowhere else.

Importing this package imports nothing heavy (the CLI starts through it). The job runner
names below are loaded on first use; the job runner itself lives in :mod:`orss.services.jobs`.
"""

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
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


def __getattr__(name: str) -> Any:
    if name in __all__:
        from orss.services import jobs

        return getattr(jobs, name)
    raise AttributeError(f"module 'orss.services' has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted([*globals(), *__all__])
