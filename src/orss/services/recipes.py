"""Scene documents written by a recipe (``car_park``, ``lawn``,
``container_terminal``), for the CLI and MCP server.

The result is an ordinary scene document: it is validated like any other, and can be edited and
saved like any other.
"""

import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel

from orss.errors import AssetLibraryError, InvalidRecipeParameterError
from orss.scene.recipes import (
    CarParkParams,
    ContainerTerminalParams,
    LawnParams,
    car_park,
    container_terminal,
    lawn,
)
from orss.scene.recipes.assets import AssetLibrary, install_assets
from orss.services.projects import IssueInfo, SaveResult, open_project, save_document
from orss.services.projects.documents import RevisionRef
from orss.services.specs.documents import check_text
from orss.services.specs.serialization import dump_yaml


@dataclass(frozen=True)
class Recipe:
    params: type[BaseModel]
    build: Callable[..., dict[str, object]]


ASSET_LIBRARY_ENV = "ORSS_ASSET_LIBRARY"

RECIPES: dict[str, Recipe] = {
    "car_park": Recipe(CarParkParams, car_park),
    "container_terminal": Recipe(ContainerTerminalParams, container_terminal),
    "lawn": Recipe(LawnParams, lawn),
}


@dataclass(frozen=True)
class RecipeText:
    """A generated scene document.

    Attributes:
        text: the canonical YAML.
        issues: what validation says about it; a recipe's document has no errors.
        document: the same as data, for :func:`~orss.scene.recipes.assets.install_assets`.
    """

    text: str
    issues: tuple[IssueInfo, ...]
    document: Mapping[str, object]


def recipe_parameters(recipe: str) -> dict[str, str]:
    """The parameters of a recipe and what each is."""
    return {
        name: field.description or "" for name, field in _recipe(recipe).params.model_fields.items()
    }


def library_directories(
    directories: Sequence[str | os.PathLike[str]] | None = None,
) -> list[str]:
    """``directories``, or those of ``$ORSS_ASSET_LIBRARY`` when none are given."""
    chosen = [os.fspath(d) for d in directories or ()]
    if chosen:
        return chosen
    return [p for p in os.environ.get(ASSET_LIBRARY_ENV, "").split(os.pathsep) if p]


def asset_library(
    directories: Sequence[str | os.PathLike[str]] | None = None,
) -> AssetLibrary | None:
    """The library of ``directories``, or of ``$ORSS_ASSET_LIBRARY`` (directories joined by the
    path separator) when none are given; ``None`` when neither names one.

    Only the user configures this: a client of a server never passes a path.
    """
    chosen = library_directories(directories)
    return AssetLibrary.open(chosen) if chosen else None


def recipe_document(
    recipe: str,
    parameters: Mapping[str, object] | None = None,
    library: AssetLibrary | None = None,
) -> RecipeText:
    """The scene a recipe writes from ``parameters``.

    Raises:
        InvalidRecipeParameterError: an unknown recipe or parameter, or a value out of range.
    """
    values = dict(parameters or {})
    if "library" in values:
        raise InvalidRecipeParameterError("library", "is configured by the user, not passed")
    document = _recipe(recipe).build(library, **values)
    text = dump_yaml(document)
    found = check_text(text, kind="scene").issues
    issues = tuple(IssueInfo.model_validate(i.to_dict()) for i in found)
    return RecipeText(text, issues, document)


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
    library: AssetLibrary | None = None,
    sun: Mapping[str, object] | None = None,
) -> SaveResult:
    """Write a recipe's scene into a project as the scene document ``name``.

    An existing document is replaced only with its ``base_revision``, as any other save.

    With a library, everything about the save is checked first (project, name, revision,
    document), and only then are the mesh files copied into ``documents/scenes``.
    """
    built = recipe_document(recipe, parameters, library)
    if sun is not None:
        document = {**built.document, "sun": dict(sun)}
        built = RecipeText(dump_yaml(document), built.issues, document)

    def save(dry: bool) -> SaveResult:
        return save_document(
            root,
            "scene",
            name,
            built.text,
            base_revision=base_revision,
            author=author,
            message=message or f"written by the {recipe} recipe",
            dry_run=dry,
        )

    if library is None or dry_run:
        return save(dry_run)
    checked = save(True)
    if not checked.valid:
        return checked
    open_project(root)
    folder = Path(root)
    for part in ("documents", "scenes"):
        folder = folder / part
        if folder.is_symlink():
            raise AssetLibraryError(f"documents/scenes: {part!r} is a link; nothing is written")
    install_assets(built.document, library, folder)
    return save(False)


def _recipe(name: str) -> Recipe:
    if name not in RECIPES:
        raise InvalidRecipeParameterError("recipe", f"must be one of {', '.join(RECIPES)}")
    return RECIPES[name]
