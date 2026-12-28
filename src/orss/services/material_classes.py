"""The material classes a document may name, when no material pack is being loaded for it.

The classes of the shipped taxonomy, and those of the configured material pack
(``ORSS_MATERIAL_PACK``): a pack built with class rules of one's own may hold more. The pack
is read only for a name the taxonomy does not have.
"""

import os
from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from orss.errors import OrssError
from orss.scene.catalog import MaterialCatalog
from orss.scene.spec.models import SceneSpec
from orss.specs.codes import IssueCode
from orss.specs.issues import Issue

if TYPE_CHECKING:
    from orss.materials.pack import MaterialPack

__all__ = [
    "CLASS_LIST",
    "class_catalog",
    "pack_catalog",
    "settled_by_pack",
    "with_configured_pack",
]

CLASS_LIST = (
    "The list is orss/materials/catalog/taxonomy.yaml, installed with ORSS; a material pack of "
    "your own may add classes (name it in ORSS_MATERIAL_PACK)."
)
"""Where to look, for error messages. No path of this machine: the text reaches clients."""


def _pack_classes() -> tuple[str, ...]:
    # Imported here: the run services load the renderer's modules.
    from orss.services.run.plan import pack_to_hand

    try:
        pack = pack_to_hand()
    except (OrssError, OSError):
        return ()  # the run says what is wrong with the pack
    return () if pack is None else pack.classes


def class_catalog() -> MaterialCatalog:
    """The catalog to check a document with; spectrum ids are not listed."""
    # Imported here: the materials package is heavy and most calls check no scene.
    from orss.materials.taxonomy import load_taxonomy

    return MaterialCatalog.of(
        classes=load_taxonomy().classes, more_classes=_pack_classes, where=CLASS_LIST
    )


def pack_catalog(pack: "MaterialPack") -> MaterialCatalog:
    """The catalog of a loaded pack, which also says what a missing data file takes away."""
    if not pack.absent_files:
        return MaterialCatalog.of(classes=pack.classes, spectrum_ids=pack.ids)
    from orss.materials.parts import absent_classes, absent_note

    return MaterialCatalog.of(
        classes=pack.classes,
        spectrum_ids=pack.ids,
        lost_classes=absent_classes(pack),
        absent=absent_note(pack),
    )


def with_configured_pack(issues: Sequence[Issue], spec: object) -> list[Issue]:
    """``issues`` of checking the scene ``spec`` with :func:`class_catalog`, with the warnings
    that spectrum ids "cannot be checked" settled by the material pack a run here would take:
    gone where it holds the ids, else naming those it lacks. Where there is no pack yet and none
    is named, the one a run gets is the starter pack, so its definition's ids settle them: a new
    example does not open with warnings about data that one button fetches. For another kind of
    document, or with a named pack that cannot be read, as they were. Nothing is built."""
    if not any(i.code is IssueCode.UNVERIFIED_REFERENCE for i in issues):
        return list(issues)
    if not isinstance(spec, SceneSpec):
        return list(issues)
    # Imported here: the run services load the renderer's modules.
    from orss.materials.starter import load_starter_definition
    from orss.services.run.plan import MATERIAL_PACK_VARIABLE, pack_to_hand

    try:
        pack = pack_to_hand()
    except (OrssError, OSError):
        pack = None  # the run says what is wrong with the pack
    if pack is not None:
        held, where = set(pack.ids), "the material pack used here"
    elif not os.environ.get(MATERIAL_PACK_VARIABLE):
        definition = load_starter_definition()
        held = {i for entry in definition.classes.values() for i in entry.ids}
        where = "the starter material pack"
    else:
        return list(issues)
    return _settled(issues, spec, held, where)


def settled_by_pack(issues: Sequence[Issue], spec: SceneSpec, pack: "MaterialPack") -> list[Issue]:
    """:func:`with_configured_pack` for a run that has its pack loaded: no id "cannot be
    checked" any more."""
    if not any(i.code is IssueCode.UNVERIFIED_REFERENCE for i in issues):
        return list(issues)
    return _settled(issues, spec, set(pack.ids), "the material pack of this run")


def _settled(issues: Sequence[Issue], spec: SceneSpec, held: set[str], where: str) -> list[Issue]:
    document = spec.model_dump(mode="json")
    out = []
    for issue in issues:
        if issue.code is not IssueCode.UNVERIFIED_REFERENCE:
            out.append(issue)
            continue
        found: Any = document
        for part in issue.path.split("/")[1:]:
            key = part.replace("~1", "/").replace("~0", "~")
            found = found[int(key)] if isinstance(found, list) else found[key]
        if lacked := [i for i in found if i not in held]:
            message = (
                f"not in {where}: {', '.join(lacked[:5])}; a run of this scene would be refused"
            )
            out.append(replace(issue, message=message))
    return out
