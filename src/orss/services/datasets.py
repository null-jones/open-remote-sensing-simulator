"""Datasets: reading the dataset document (docs/guides/datasets.md)."""

from pydantic import ValidationError

from orss.errors import SpecValidationError
from orss.factory.spec import DatasetSpec
from orss.services.specs.serialization import parse_yaml
from orss.specs.issues import issues_from_validation_error

__all__ = ["load_dataset"]


def load_dataset(text: str | bytes) -> DatasetSpec:
    """Read a dataset document (YAML or JSON).

    Raises:
        SpecLoadError: the text cannot be read.
        SpecValidationError: naming each field that is wrong and what would be valid.
    """
    data = parse_yaml(text, document="dataset").data
    try:
        return DatasetSpec.model_validate(data)
    except ValidationError as exc:
        raise SpecValidationError(
            issues_from_validation_error(exc, DatasetSpec, "dataset")
        ) from None
