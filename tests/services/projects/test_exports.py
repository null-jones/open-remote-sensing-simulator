"""The project functions are exported from ``orss.services``."""

import orss.services as services
import orss.services.projects as projects


def test_service_exports_are_the_project_functions() -> None:
    assert services.__all__
    for name in services.__all__:
        assert getattr(services, name) is getattr(projects, name)
