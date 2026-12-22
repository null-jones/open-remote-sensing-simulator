"""Scene documents written by a recipe (``car_park``, ``lawn``), for the CLI and MCP server.

The result is an ordinary scene document: it is validated like any other, and can be edited and
saved like any other.
"""

import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass

from pydantic import BaseModel

from orss.errors import InvalidRecipeParameterError
from orss.scene.recipes import CarParkParams, LawnParams, car_park, lawn
from orss.services.projects import IssueInfo, SaveResult, save_document
from orss.services.projects.documents import RevisionRef
from orss.services.specs.documents import check_text
from orss.services.specs.serialization import dump_yaml


@dataclass(frozen=True)
class Recipe:
    params: type[BaseModel]
    build: Callable[..., dict[str, object]]


RECIPES: dict[str, Recipe] = {
    "car_park": Recipe(CarParkParams, car_park),
    "lawn": Recipe(LawnParams, lawn),
}


@dataclass(frozen=True)
class RecipeText:
    """A generated scene document.

    Attributes:
        text: the canonical YAML.
        issues: what validation says about it; a recipe's document has no errors.
    """

    text: str
    issues: tuple[IssueInfo, ...]


def recipe_parameters(recipe: str) -> dict[str, str]:
    """The parameters of a recipe and what each is."""
    return {
        name: field.description or "" for name, field in _recipe(recipe).params.model_fields.items()
    }


def recipe_document(recipe: str, parameters: Mapping[str, object] | None = None) -> RecipeText:
    """The scene a recipe writes from ``parameters``.

    Raises:
        InvalidRecipeParameterError: an unknown recipe or parameter, or a value out of range.
    """
    text = dump_yaml(_recipe(recipe).build(**dict(parameters or {})))
    found = check_text(text, kind="scene").issues
    return RecipeText(text, tuple(IssueInfo.model_validate(i.to_dict()) for i in found))


def save_recipe(
    root: str | os.PathLike[str],
    name: str,
    recipe: str,
    parameters: Mapping[str, object] | None = None,
    *,
    base_revision: RevisionRef | None = None,
    author: str = "anonymous",
    message: str = "",
    dry_run: bool = False,
) -> SaveResult:
    """Write a recipe's scene into a project as the scene document ``name``.

    An existing document is replaced only with its ``base_revision``, as any other save.
    """
    built = recipe_document(recipe, parameters)
    return save_document(
        root,
        "scene",
        name,
        built.text,
        base_revision=base_revision,
        author=author,
        message=message or f"written by the {recipe} recipe",
        dry_run=dry_run,
    )


def _recipe(name: str) -> Recipe:
    if name not in RECIPES:
        raise InvalidRecipeParameterError("recipe", f"must be one of {', '.join(RECIPES)}")
    return RECIPES[name]
