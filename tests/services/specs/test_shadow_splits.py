"""``shadow_splits`` takes whole numbers only."""

import pytest
from pydantic import ValidationError

from orss.services.specs.run import RunSpec

DOCUMENT = {"schema_version": 1, "kind": "run", "id": "splits", "name": "Splits"}


def refused(value: object) -> bool:
    """Whether the run document's ``shadow_splits`` is what is wrong with it."""
    try:
        RunSpec.model_validate(DOCUMENT | {"shadow_splits": value})
    except ValidationError as error:  # other required fields are missing
        return any(issue["loc"] == ("shadow_splits",) for issue in error.errors())
    return False


@pytest.mark.parametrize("value", [True, 4.0, "4", 3])
def test_shadow_splits_refuses_what_is_not_an_allowed_whole_number(value: object) -> None:
    assert refused(value)


@pytest.mark.parametrize("value", [1, 2, 4, 8, 16])
def test_shadow_splits_accepts_the_allowed_numbers(value: int) -> None:
    assert not refused(value)
