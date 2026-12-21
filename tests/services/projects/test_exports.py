"""The project and job operations are exported from ``orss.services``."""

import importlib

import orss.services as services


def test_service_exports_resolve_to_the_project_and_job_modules() -> None:
    """Every name in ``orss.services.__all__`` is the object of the module it is mapped to, the
    map and ``__all__`` agree, and the project functions come from ``orss.services.projects``."""
    assert set(services.__all__) == set(services._MODULE_OF)
    for name, module in services._MODULE_OF.items():
        assert getattr(services, name) is getattr(importlib.import_module(module), name)
    assert services._MODULE_OF["create_project"] == "orss.services.projects"
    assert services._MODULE_OF["JobRunner"] == "orss.services.jobs"
