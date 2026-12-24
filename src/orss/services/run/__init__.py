"""Run a simulation: from a run document to a spectral image, a picture and labels.

The names are loaded on first use, so that importing the package (the CLI does) stays cheap.
See :func:`run_simulation` and ``docs/guides/running.md``.
"""

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from orss.services.run.api import run_file, run_simulation
    from orss.services.run.execute import execute_run
    from orss.services.run.pipeline import RunReport
    from orss.services.run.plan import RunPlan, load_run, open_materials, plan_run

_MODULE_OF = {
    "run_file": "orss.services.run.api",
    "run_simulation": "orss.services.run.api",
    "RunReport": "orss.services.run.pipeline",
    "execute_run": "orss.services.run.execute",
    "RunPlan": "orss.services.run.plan",
    "load_run": "orss.services.run.plan",
    "open_materials": "orss.services.run.plan",
    "plan_run": "orss.services.run.plan",
}

__all__ = [
    "RunPlan",
    "RunReport",
    "execute_run",
    "load_run",
    "open_materials",
    "plan_run",
    "run_file",
    "run_simulation",
]


def __getattr__(name: str) -> Any:
    module = _MODULE_OF.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(module), name)
    globals()[name] = value
    return value
