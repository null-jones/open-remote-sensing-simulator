"""Scene documents written by a recipe (``car_park``, ``lawn``,
``container_terminal``), for the CLI and MCP server.

The result is an ordinary scene document: it is validated like any other, and can be edited and
saved like any other.
"""

import contextlib
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from pydantic import BaseModel

from orss import _os
from orss.errors import (
    AssetLibraryError,
    DataError,
    InvalidRecipeParameterError,
    MaterialError,
    OrssError,
)
from orss.scene.catalog import ClassNames, MaterialCatalog
from orss.scene.recipes import (
    CarParkParams,
    ContainerTerminalParams,
    LawnParams,
    PoolParams,
    car_park,
    container_terminal,
    lawn,
    pool,
)
from orss.scene.recipes.assets import AssetLibrary, install_assets, is_beside, used_assets
from orss.services.data import data_root
from orss.services.material_classes import class_catalog, pack_catalog
from orss.services.projects import IssueInfo, SaveResult, open_project, save_document
from orss.services.projects.documents import RevisionRef
from orss.services.specs.documents import check_text
from orss.services.specs.serialization import dump_yaml
from orss.specs.codes import IssueCode


@dataclass(frozen=True)
class Recipe:
    params: type[BaseModel]
    build: Callable[..., dict[str, object]]


ASSET_LIBRARY_ENV = "ORSS_ASSET_LIBRARY"
PUBLISHED_MODELS_ENV = "ORSS_PUBLISHED_MODELS"
PUBLISHED_BY_DEFAULT = False
"""Whether the recipes choose from the published models unasked. Off until the release
``models-v1`` is there and the Studio offers to fetch them (chosen, WP-2.14k)."""
SPECTRA_NOTE = (
    "some materials name measured spectra of the starter pack by id; without a material pack "
    "they are not looked up here, but when the scene is run"
)

RECIPES: dict[str, Recipe] = {
    "car_park": Recipe(CarParkParams, car_park),
    "container_terminal": Recipe(ContainerTerminalParams, container_terminal),
    "lawn": Recipe(LawnParams, lawn),
    "pool": Recipe(PoolParams, pool),
}


@dataclass(frozen=True)
class RecipeText:
    """A generated scene document.

    Attributes:
        text: the canonical YAML.
        issues: what validation says about it; a recipe's document has no errors.
        document: the same as data, for :func:`~orss.scene.recipes.assets.install_assets`.
        notes: what the user should know that is not a fault.
    """

    text: str
    issues: tuple[IssueInfo, ...]
    document: Mapping[str, object]
    notes: tuple[str, ...] = ()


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


def published_wanted() -> bool:
    """Whether the recipes choose from the published models: ``$ORSS_PUBLISHED_MODELS``
    (``on``, ``true`` or ``yes``; ``off``, ``false`` or ``no``), else
    :data:`PUBLISHED_BY_DEFAULT`.

    Raises:
        AssetLibraryError: the variable holds anything else.
    """
    value = os.environ.get(PUBLISHED_MODELS_ENV, "").strip().lower()
    if not value:
        return PUBLISHED_BY_DEFAULT
    if value in ("on", "true", "yes"):
        return True
    if value in ("off", "false", "no"):
        return False
    raise AssetLibraryError(
        f"{PUBLISHED_MODELS_ENV} is {value[:40]!r}; write on, off, true, false, yes or no"
    )


def without_local_paths(text: str) -> str:
    """``text`` for a client of a server, which is told no path of this computer: the asset
    library's folders, the data folder and the home directory are replaced by names."""
    found: list[tuple[str, str]] = []
    folders = [(d, "<asset library>") for d in library_directories()]
    with contextlib.suppress(DataError):
        folders.append((str(data_root(None)), "<data folder>"))
    with contextlib.suppress(RuntimeError):  # no home directory
        folders.append((str(Path.home()), "~"))
    for folder, name in folders:
        with contextlib.suppress(OSError, RuntimeError):
            found.append((str(Path(folder).resolve()), name))
        found.append((folder, name))
    # longest first, so that no path is left half replaced
    for path, name in sorted(found, key=lambda f: len(f[0]), reverse=True):
        if len(path) > 1:
            text = _os.replace_path(text, path, name)
    return text


def path_free(exc: OrssError) -> OrssError:
    """The same error, of the same class and code, without this computer's paths."""
    safe = type(exc).__new__(type(exc))  # the constructors differ
    Exception.__init__(safe, without_local_paths(str(exc)))
    safe.__dict__.update(exc.__dict__)
    return safe


def asset_library(
    directories: Sequence[str | os.PathLike[str]] | None = None,
    *,
    published: bool | None = None,
) -> AssetLibrary | None:
    """The library the recipes choose from; ``None`` when there is none.

    It holds the models of ``directories``, or of ``$ORSS_ASSET_LIBRARY`` (directories joined
    by the path separator) when none are given: any number of them, for example private ones;
    an id they give to two different models is refused. With ``published``
    (default :func:`published_wanted`) it also holds the published models that the user's
    folders do not have, whether they have been fetched or not, so that the same seed gives the
    same scene before and after fetching.

    Only the user configures the folders: a client of a server never passes a path.

    Raises:
        AssetLibraryError, DuplicateModelError: see :meth:`AssetLibrary.open`.
    """
    chosen = library_directories(directories)
    public = None
    if published_wanted() if published is None else published:
        from orss.services.models import published_assets

        public = published_assets()
    if public is None:
        return AssetLibrary.open(chosen) if chosen else None
    return AssetLibrary.open(chosen, required=False).over(public) if chosen else public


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
    catalog = class_catalog()
    _check_classes(values.get("classes"), catalog)
    document = _recipe(recipe).build(library, **values)
    text = dump_yaml(document)
    named = _named_spectra(document)
    pack = _pack_catalog() if named else None
    checked = catalog if pack is None else replace(catalog, spectrum_ids=pack.spectrum_ids)
    found = check_text(text, kind="scene", catalog=checked).issues
    issues = tuple(IssueInfo.model_validate(i.to_dict()) for i in found)
    if library is not None:
        issues += _slot_class_warnings(document, library, catalog)
    notes: tuple[str, ...] = ()
    if pack is None and named and named <= _starter_ids():
        issues, notes = _without_unverified(issues), (SPECTRA_NOTE,)
    return RecipeText(text, issues, document, notes)


def _named_spectra(document: Mapping[str, object]) -> set[str]:
    """The spectrum ids the materials of a document name."""
    materials = document.get("materials")
    found: set[str] = set()
    for material in materials.values() if isinstance(materials, Mapping) else ():
        reflectance = material.get("reflectance")
        if isinstance(reflectance, Mapping) and reflectance.get("type") == "library":
            found.update(reflectance["spectrum_ids"])
    return found


def _starter_ids() -> set[str]:
    from orss.materials.starter import load_starter_definition

    return {i for entry in load_starter_definition().classes.values() for i in entry.ids}


def _pack_catalog() -> MaterialCatalog | None:
    """What the configured material pack holds, or ``None`` when there is none to open."""
    from orss.services.run.plan import open_materials

    try:
        pack = open_materials(None)
    except (MaterialError, OSError):
        return None
    if pack is None:
        return None
    return pack_catalog(pack)


def _without_unverified(issues: tuple[IssueInfo, ...]) -> tuple[IssueInfo, ...]:
    return tuple(i for i in issues if i.code != IssueCode.UNVERIFIED_REFERENCE)


def _check_classes(classes: object, catalog: MaterialCatalog) -> None:
    """Refuse a role bound to a class that does not exist, whether the scene uses the role or
    not. Ids of spectra (with a ':') and anything that is not a class name are left to the
    recipe and the scene's own checks.

    Raises:
        InvalidRecipeParameterError: naming ``classes.<role>``.
    """
    if not isinstance(classes, Mapping):
        return
    names = ClassNames(catalog)
    for role, source in list(classes.items())[:200]:
        if not isinstance(source, str) or ":" in source or "." not in source:
            continue
        if message := names.unknown(source):
            raise InvalidRecipeParameterError(f"classes.{str(role)[:40]}", message)


def _slot_class_warnings(
    document: Mapping[str, object], library: AssetLibrary, catalog: MaterialCatalog
) -> tuple[IssueInfo, ...]:
    """Slots of the placed assets whose manifest names a class that does not exist: the recipe
    gives them bare metal. A branch such as ``metal`` is accepted."""
    names = ClassNames(catalog)
    found: list[IssueInfo] = []
    for asset in used_assets(document, library).values():
        for number, slot in enumerate(asset.slots):
            wanted = slot.material_class
            if not wanted or names.unknown(wanted) is None or names.unknown(f"{wanted}.*") is None:
                continue
            found.append(
                IssueInfo(
                    document="asset",
                    source=f"{asset.id}/asset.yaml",
                    path=f"/slots/{number}/material_class",
                    line=None,
                    severity="warning",
                    code=IssueCode.UNKNOWN_REFERENCE.value,
                    message=f"asset {asset.id!r}: {names.unknown(wanted)}",
                    value=wanted[:128],
                )
            )
    return tuple(dict.fromkeys(found))[:50]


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
        built = RecipeText(dump_yaml(document), built.issues, document, built.notes)

    named = _named_spectra(built.document)
    own = bool(named) and named <= _starter_ids()
    unknown_slots = tuple(i for i in built.issues if i.document == "asset")

    def save(dry: bool) -> SaveResult:
        saved = save_document(
            root,
            "scene",
            name,
            built.text,
            base_revision=base_revision,
            author=author,
            message=message or f"written by the {recipe} recipe",
            dry_run=dry,
        )
        if own:
            noted = f"{saved.message} Note: {SPECTRA_NOTE}." if built.notes else saved.message
            saved = saved.model_copy(
                update={
                    "warnings": _without_unverified(saved.warnings),
                    "issues": _without_unverified(saved.issues),
                    "message": noted,
                }
            )
        return saved.model_copy(update={"warnings": (*saved.warnings, *unknown_slots)})

    if library is None or dry_run:
        return save(dry_run)
    checked = save(True)
    if not checked.valid:
        return checked
    open_project(root)
    folder = Path(root)
    for part in ("documents", "scenes"):
        folder = folder / part
        if _os.is_link_path(folder):
            raise AssetLibraryError(f"documents/scenes: {part!r} is a link; nothing is written")
    install_assets(built.document, library, folder, skip_missing=True)
    saved = save(False)
    absent = _not_fetched(built.document, library, folder)
    if absent:
        saved = _say_once(saved, absent)
    return saved


def _not_fetched(
    document: Mapping[str, object], library: AssetLibrary, folder: Path
) -> dict[str, str]:
    """``{mesh path: id}`` of the published models that are not whole beside the document."""
    return {
        relative: asset.id
        for relative, asset in used_assets(document, library).items()
        if asset.published and not is_beside(document, folder, relative, asset)
    }


def _say_once(saved: SaveResult, absent: Mapping[str, str]) -> SaveResult:
    """``saved`` with one ``missing_models`` warning instead of a ``mesh_not_found`` for each
    object that draws a model still to be fetched."""
    ids = sorted(set(absent.values()))
    note = f"{len(ids)} published model(s) have to be fetched before this scene can be simulated"
    missing = IssueInfo(
        document="scene",
        source="",
        path="/objects",
        line=None,
        severity="warning",
        code=IssueCode.MISSING_MODELS.value,
        message=f"{note}: {', '.join(ids)}",
        value=len(ids),
    )

    def once(issues: tuple[IssueInfo, ...]) -> tuple[IssueInfo, ...]:
        kept = tuple(
            i
            for i in issues
            if not (i.code == IssueCode.MESH_NOT_FOUND.value and i.value in absent)
        )
        return (*kept, missing) if kept != issues else issues

    return saved.model_copy(
        update={
            "warnings": once(saved.warnings),
            "issues": once(saved.issues),
            "message": f"{saved.message} Note: {note}.",
        }
    )


def _recipe(name: str) -> Recipe:
    if name not in RECIPES:
        raise InvalidRecipeParameterError("recipe", f"must be one of {', '.join(RECIPES)}")
    return RECIPES[name]
