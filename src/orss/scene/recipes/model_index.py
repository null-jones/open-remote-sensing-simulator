"""The index of the published models: what a recipe needs to choose a model before its files
are on this computer (WP-2.14k).

``scripts/build_models_release.py`` writes it from an asset library, together with the archives
of the release it names. A copy ships with ORSS (``models_index.json.gz``). Of geometry it holds
only what the recipes read of buildings' roofs (:class:`RoofInput`), and it holds no address:
where the archives are is a constant of the code that fetches them.
"""

import gzip
import io
import json
import re
from functools import cache
from importlib.resources import files
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from orss.errors import AssetLibraryError

RELEASE = "models-v1"
INDEX_NAME = "models_index.json.gz"
MAX_INDEX_BYTES = 8 * 1024 * 1024
"""The unpacked index is refused above this."""
MAX_MEMBERS = 200
"""Files in one archive."""
MAX_MEMBER_BYTES = 64 * 1024 * 1024
MAX_ARCHIVE_BYTES = 128 * 1024 * 1024
_NAME = re.compile(r"[a-z0-9_]{1,64}")
_PART = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9._-]{0,127}")


def safe_member(path: str) -> bool:
    """Whether ``path`` is a relative path of plain names, at most three deep."""
    parts = path.split("/")
    return len(parts) <= 3 and all(_PART.fullmatch(part) for part in parts)


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Member(_Model):
    """One file of an archive, its path relative to the model's folder."""

    path: str
    bytes: int = Field(gt=0, le=MAX_MEMBER_BYTES)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    @field_validator("path")
    @classmethod
    def _plain(cls, value: str) -> str:
        if not safe_member(value):
            raise ValueError(f"{value!r} is not a relative path of plain names")
        return value


class Archive(_Model):
    """One zip of the release."""

    file: str
    bytes: int = Field(gt=0, le=MAX_ARCHIVE_BYTES)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    members: tuple[Member, ...] = Field(min_length=1, max_length=MAX_MEMBERS)

    @field_validator("file")
    @classmethod
    def _plain(cls, value: str) -> str:
        if not re.fullmatch(r"[a-z0-9_]{1,64}\.(base|l1)\.zip", value):
            raise ValueError(f"{value!r} is not the name of a model archive")
        return value

    @field_validator("members")
    @classmethod
    def _once(cls, value: tuple[Member, ...]) -> tuple[Member, ...]:
        if len({m.path.casefold() for m in value}) != len(value):
            raise ValueError("a path occurs twice")
        return value


class RoofInput(_Model):
    """What the recipes read from a building's mesh to draw its roof's surfaces, for one level,
    so that they need not have the mesh (:mod:`orss.scene.recipes.roof_input`). Each value is
    zlib-compressed little-endian numbers in base64."""

    slots: tuple[str, ...]
    """The roof's material slots."""
    triangles: str
    """``float32`` corners, 9 for each triangle of the roof's slots, in the mesh's order."""
    triangle_slot: str
    """``uint8``: for each triangle its index in ``slots``."""
    above: str
    """``float64`` x, y, z of the other faces' centres that are higher than the lowest roof."""


class IndexedModel(_Model):
    """One model: its manifest and attribution as the library has them, and its archives."""

    id: str
    category: str
    name: str
    author: str
    licence: str
    source_url: str
    manifest: str
    attribution: str
    base: Archive
    """Manifest, attribution, the coarse level L0 and the maps."""
    l1: Archive | None = None
    """The finer level."""
    map_sides: dict[str, int] = Field(default_factory=dict)
    """The longer side of each map in pixels, by member path."""
    roofs: dict[str, RoofInput] = Field(default_factory=dict)
    """By level (``L0``, ``L1``), where it is small enough to carry."""

    @field_validator("id", "category")
    @classmethod
    def _plain(cls, value: str) -> str:
        if not _NAME.fullmatch(value):
            raise ValueError(f"{value!r} is not of a-z, 0-9 and '_'")
        return value

    def members(self) -> dict[str, Member]:
        """Every file of the model by its path."""
        return {m.path: m for archive in (self.base, self.l1) if archive for m in archive.members}


class ModelIndex(_Model):
    """All published models of one release."""

    schema_version: Literal["1.0.0"] = "1.0.0"
    release: str = Field(pattern=r"^models-v[1-9][0-9]*$")
    models: tuple[IndexedModel, ...] = Field(max_length=2000)

    @field_validator("models")
    @classmethod
    def _once(cls, value: tuple[IndexedModel, ...]) -> tuple[IndexedModel, ...]:
        if len({m.id for m in value}) != len(value):
            raise ValueError("a model id occurs twice")
        return value

    def get(self, model_id: str) -> IndexedModel | None:
        return next((m for m in self.models if m.id == model_id), None)

    def to_json(self) -> bytes:
        """The same index gives the same bytes."""
        data = self.model_dump(mode="json")
        text = json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        return text.encode() + b"\n"

    def to_gzip(self) -> bytes:
        return gzip.compress(self.to_json(), compresslevel=9, mtime=0)


@cache
def shipped_index() -> ModelIndex:
    """The index that ships with ORSS.

    Raises:
        AssetLibraryError: as :func:`read_index`; the installation is damaged.
    """
    return read_index((files("orss.scene.recipes") / INDEX_NAME).read_bytes())


def read_index(data: bytes) -> ModelIndex:
    """A gzipped index of the release this code fetches from.

    Raises:
        AssetLibraryError: it unpacks to more than :data:`MAX_INDEX_BYTES`, or is of another
            release than :data:`RELEASE`.
    """
    with gzip.GzipFile(fileobj=io.BytesIO(data)) as stream:
        text = stream.read(MAX_INDEX_BYTES + 1)
    if len(text) > MAX_INDEX_BYTES:
        raise AssetLibraryError(f"the model index is larger than {MAX_INDEX_BYTES} bytes")
    index = ModelIndex.model_validate_json(text)
    if index.release != RELEASE:
        raise AssetLibraryError(
            f"the model index is of the release {index.release[:40]!r} and ORSS fetches {RELEASE!r}"
        )
    return index
