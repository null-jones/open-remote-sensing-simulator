"""The operations a person's ORSS offers, registered in one place for `orss serve`,
`orss studio` and `orss mcp`."""

from __future__ import annotations

from orss.services.data_jobs import register_data_operation
from orss.services.dataset_jobs import register_dataset_operation
from orss.services.export_job import register_export_operation
from orss.services.jobs.registry import DEFAULT_REGISTRY, OperationRegistry
from orss.services.model_jobs import register_models_operation
from orss.services.place_job import register_place_operation
from orss.services.run.job import register_run_operation

__all__ = ["register_user_operations"]


def register_user_operations(registry: OperationRegistry = DEFAULT_REGISTRY) -> None:
    """Offer rendering, data, models, datasets (build, preview, get data), the scene of a
    place from a map file and the export of a product in ``registry``;
    safe to call twice."""
    register_run_operation(registry)
    register_data_operation(registry)
    register_models_operation(registry)
    register_dataset_operation(registry)
    register_place_operation(registry)
    register_export_operation(registry)
