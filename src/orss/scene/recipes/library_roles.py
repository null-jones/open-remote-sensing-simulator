"""The categories a user's library marks as usable for a role, in its ``library.yaml``
(WP-2.14k2)::

    schema_version: 1
    categories:
      military_vehicles: {role: parked_vehicle, kind: truck}
      shelters: {role: building}
      bushes: {role: plant, kind: shrub}
      floodlights: {role: street_object, kind: street_lamp}

The categories of :data:`~orss.scene.recipes.assets.CATEGORIES` have their roles already and are
not marked. A library without the file is read as it always was.
"""

import re
import stat
from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path

import yaml

from orss.errors import AssetLibraryError

LIBRARY_FILE = "library.yaml"
_MAX_BYTES = 64 * 1024
_MAX_CATEGORIES = 32
_NAME = re.compile(r"[a-z0-9_]{1,64}")

VEHICLE_KINDS = (
    "hatchback", "saloon", "estate", "suv", "mpv", "van", "pickup", "coupe", "truck",
)  # fmt: skip
"""The kinds of the recipes' fleet mix (``_parking.VEHICLE_WORDS``)."""


@dataclass(frozen=True)
class Role:
    """What a recipe may use the assets of one category for.

    Attributes:
        plays: the built-in category whose place they can take.
        kind: among those, which: a kind of vehicle, ``tree``, ``conifer``, ``shrub``,
            ``street_lamp``, ``bench``, ``house``, or ``""`` (a building beside a car park).
    """

    plays: str
    kind: str


ROLES: dict[str, tuple[str, tuple[str, ...], bool]] = {
    # role: (built-in category, kinds, a kind is required)
    "parked_vehicle": ("vehicles", VEHICLE_KINDS, True),
    "building": ("buildings", ("house",), False),
    "plant": ("vegetation", ("tree", "conifer", "shrub"), True),
    "street_object": ("infrastructure", ("street_lamp", "bench"), True),
}


def read_roles(root: Path, built_in: Collection[str]) -> dict[str, Role]:
    """``{category: role}`` of the ``library.yaml`` in ``root``; empty without one.

    Raises:
        AssetLibraryError: the file cannot be read or says something that is not understood.
    """
    path = root / LIBRARY_FILE
    try:
        found = path.lstat()
    except OSError:
        return {}

    def refuse(where: str, problem: str) -> AssetLibraryError:
        return AssetLibraryError(f"{path}: {where} {problem}")

    if not stat.S_ISREG(found.st_mode) or found.st_size > _MAX_BYTES:
        raise refuse("the file", f"is a link or larger than {_MAX_BYTES} bytes")
    try:
        text = path.read_text(encoding="utf-8")
        if "&" in text:  # an alias can expand a small file without bound
            raise refuse("the file", "may not use YAML anchors")
        loaded = yaml.safe_load(text)
    except (OSError, UnicodeDecodeError, yaml.YAMLError, RecursionError) as exc:
        raise refuse("the file", f"cannot be read: {str(exc)[:200]}") from None
    if not isinstance(loaded, dict) or set(loaded) != {"schema_version", "categories"}:
        raise refuse("the file", "must have schema_version and categories, and nothing else")
    if loaded["schema_version"] != 1:
        raise refuse("schema_version", "must be 1")
    categories = loaded["categories"]
    if not isinstance(categories, dict) or len(categories) > _MAX_CATEGORIES:
        raise refuse("categories", f"must map at most {_MAX_CATEGORIES} folder names to roles")
    out = {}
    for category, entry in categories.items():
        where = f"categories.{str(category)[:64]}"
        if not isinstance(category, str) or not _NAME.fullmatch(category):
            raise refuse(where, "must be a folder name of a-z, 0-9 and '_'")
        if category in built_in:
            raise refuse(where, "has its role already; mark only further categories")
        if not (root / category).is_dir():
            raise refuse(where, "is not a folder of this library")
        if not isinstance(entry, dict) or not set(entry) <= {"role", "kind"}:
            raise refuse(where, "must have role and, for some roles, kind")
        role = entry.get("role")
        if not isinstance(role, str) or role not in ROLES:
            raise refuse(f"{where}.role", f"must be one of {', '.join(ROLES)}")
        plays, kinds, needed = ROLES[role]
        kind = entry.get("kind", "")
        if (kind or needed) and kind not in kinds:
            raise refuse(f"{where}.kind", f"must be one of {', '.join(kinds)}")
        out[category] = Role(plays, kind)
    return out
