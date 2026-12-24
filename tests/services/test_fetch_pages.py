"""WP-2.17i point 1: "one fetch at a time" looks at every page of the job list."""

from types import SimpleNamespace
from typing import Any

import pytest

from orss.services.data_jobs import DATA_OPERATION, running_fetch
from orss.services.model_jobs import MODELS_OPERATION, running_model_fetch


@pytest.mark.parametrize(
    ("operation", "look"),
    [(DATA_OPERATION, running_fetch), (MODELS_OPERATION, running_model_fetch)],
)
def test_wp217i_a_fetch_beyond_the_first_page_of_jobs_is_found(operation: str, look: Any) -> None:
    pages = {
        None: SimpleNamespace(jobs=[SimpleNamespace(operation="render.run")], next_cursor="more"),
        "more": SimpleNamespace(jobs=[SimpleNamespace(operation=operation)], next_cursor=None),
    }
    runner: Any = SimpleNamespace(list_jobs=lambda **asked: pages[asked.get("cursor")])
    assert look(runner).operation == operation
