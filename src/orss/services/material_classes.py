"""The material classes a document may name, when no material pack is being loaded for it.

The classes of the shipped taxonomy, and those of the configured material pack
(``ORSS_MATERIAL_PACK``): a pack built with class rules of one's own may hold more. The pack
is read only for a name the taxonomy does not have.
"""

from typing import TYPE_CHECKING

from orss.errors import OrssError
from orss.scene.catalog import MaterialCatalog

if TYPE_CHECKING:
    from orss.materials.pack import MaterialPack

__all__ = ["CLASS_LIST", "class_catalog", "pack_catalog"]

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
