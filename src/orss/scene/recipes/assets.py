"""A library of 3D assets for the recipes, and the copying of what a scene uses.

A library is one or more directories laid out as ``<category>/<id>/asset.yaml`` (the Open
Remote Sensing Assets repository). The user configures it; it is never named by a document or
by a client of the server. Several may be named, for example private ones; an id that two of
them give to different models is refused. The published models
(:mod:`orss.scene.recipes.published`) come last: the user's own model of an id wins.

A scene document refers to a mesh by a relative path beside itself,
so the recipes write ``assets/<category>/<id>/<level>.glb`` and :func:`install_assets` copies
those files there, each checked against the SHA-256 of its manifest, with the asset's
attribution.

A manifest's surface detail maps are written into the document's ``details`` (one set for each
model) and copied beside it in ``maps/``; with ``map_max_side`` a map is scaled down first and
named for it.
"""

import hashlib
import io
import math
import os
import re
import secrets
import stat
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path, PurePosixPath
from typing import Any, Protocol

import yaml

from orss import _os
from orss.errors import AssetLibraryError, DuplicateModelError, ModelsMissingError
from orss.scene.recipes.library_roles import read_roles

CATEGORIES = ("vehicles", "vegetation", "infrastructure", "buildings", "containers", "ships")
MAX_MANIFEST_BYTES = 256 * 1024
MAX_ASSET_FILE_BYTES = 64 * 1024 * 1024
MAX_ASSETS = 2000
MAX_MAP_BYTES = 16 * 1024 * 1024
MAX_MAP_SIDE = 4096
AIRBORNE_PIXEL_M = 0.15
"""Up to this ground pixel the finer level (L1) is used, above it L0 (chosen)."""
PREFIX = "assets"
MANIFEST_VERSION = 1
MAX_YAML_DEPTH = 20
MAX_SIZE_M = 1000.0
ACCEPTED_LICENCES = ("CC0-1.0", "CC-PDDC", "CC-PDM-1.0", "CC-BY-3.0", "CC-BY-4.0")
"""What the asset repository accepts for geometry (its ``licences.py``): public domain and
CC BY. Compared case-insensitively."""
PAINT_COLOURS = (
    "white", "black", "grey", "silver", "blue", "red", "green", "brown", "yellow",
)  # fmt: skip
"""The car paints the recipes have a spectrum for."""
_ID = re.compile(r"[a-z0-9_]{1,64}")
_SLOT = re.compile(r"[A-Za-z0-9_-]{1,64}")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_MAP_NAME = re.compile(r"[A-Za-z0-9_-]{1,128}\.png")
_SCALED = re.compile(r"(.+)\.([1-9][0-9]{1,3})\.png")
LEAF_CLASSES = "vegetation.leaf"
"""Leaves let light through and are never mapped."""
FINEST_SLACK = 0.75
"""A manifest's ``finest_pixel_m`` is a judgement, not a cliff: an asset is used down to this
share of it, and the document records that it was (chosen)."""


@dataclass(frozen=True)
class MapFile:
    """One greyscale map of the library."""

    path: Path
    sha256: str
    side: int = 0
    """The longer side in pixels where it is known without the file, else 0."""


@dataclass(frozen=True)
class SlotMaps:
    """A slot's maps: ``brightness`` with its limit, ``mix`` with its class, or both."""

    mix: MapFile | None = None
    mix_class: str = ""
    brightness: MapFile | None = None
    limit: float = 0.0


@dataclass(frozen=True)
class Slot:
    name: str
    material_class: str
    variants: tuple[str, ...]
    maps: SlotMaps | None = None


@dataclass(frozen=True)
class Level:
    path: Path
    sha256: str
    triangles: int = 0
    """The manifest's ``triangle_count``; 0 if it gives none."""
    bytes: int = 0
    """Size of the file."""


@dataclass(frozen=True)
class Asset:
    """One asset whose geometry is present."""

    id: str
    category: str
    length_m: float
    width_m: float
    height_m: float
    finest_pixel_m: float | None
    slots: tuple[Slot, ...]
    levels: Mapping[str, Level]
    attribution: bytes
    manifest: bytes
    author: str
    licence: str
    source_url: str
    finest_pixel_maps_m: float | None = None
    """The finest pixel when drawn with its maps, if the manifest says."""
    missing_maps: tuple[str, ...] = ()
    """Map files the manifest names that are not in the library."""
    published: bool = field(default=False, compare=False)
    """From the published index: its files may still have to be fetched."""
    roofs: Mapping[str, Any] = field(default_factory=dict, compare=False)
    """A published model's roof input by level (:class:`~.model_index.RoofInput`)."""
    plays: str = ""
    """The built-in category it stands in for, if its library marks its own category."""
    kind: str = ""
    """With ``plays``: which of those it is (:class:`~.library_roles.Role`)."""

    @property
    def draws_as(self) -> str:
        """The built-in category the recipes treat it as."""
        return self.plays or self.category

    def level_for(self, pixel_m: float) -> str:
        """``L1`` for airborne pixels, ``L0`` for coarse ones, whichever of them exists;
        vegetation is ``L1`` at every pixel."""
        # A plant's L0 keeps its leaf area but in fewer, larger leaves that overlap less, so
        # it covers more: on a grove, 6 % more pixels of tree, 2 to 4 % more shadow and red
        # 2 to 4 % darker than L1. It is in the means, so no pixel size averages it away
        # (docs/guides/recipes.md). L1 costs about a sixth more CPU time there.
        fine = self.draws_as == "vegetation" or pixel_m <= AIRBORNE_PIXEL_M
        order = ("L1", "L0") if fine else ("L0", "L1")
        return next(name for name in order if name in self.levels)

    def suits(self, pixel_m: float) -> bool:
        """Whether it may be used at this ground pixel: down to :data:`FINEST_SLACK` of the
        finest pixel its manifest gives."""
        finest = self.finest_pixel_m
        return finest is None or pixel_m >= FINEST_SLACK * finest - 1e-9

    def stretched(self, pixel_m: float) -> bool:
        """Whether the pixel is finer than the one its shape was judged to pass at."""
        return self.finest_pixel_m is not None and pixel_m < self.finest_pixel_m - 1e-9

    @property
    def tag(self) -> str:
        """Changes with the geometry, the manifest or the attribution (the manifest holds the
        levels' hashes), so that an updated asset lies beside the older copy, not over it."""
        return hashlib.sha256(self.manifest + b"\0" + self.attribution).hexdigest()[:10]

    def mesh_path(self, level: str) -> str:
        return f"{PREFIX}/{self.category}/{self.id}.{self.tag}/{level.lower()}.glb"

    def folder(self) -> str:
        return f"{PREFIX}/{self.category}/{self.id}.{self.tag}"

    def shrinks_maps(self, max_side: int | None) -> bool:
        """Whether ``max_side`` scales any of its maps down."""
        if max_side is None:
            return False
        return any(
            (chosen.side or _png_side(chosen.path)) > max_side
            for slot in self.slots
            if slot.maps
            for chosen in (slot.maps.mix, slot.maps.brightness)
            if chosen is not None
        )

    def map_file(self, name: str) -> tuple[bytes, str] | None:
        """``(bytes, document path)`` of the map called ``name`` in a document: a library map,
        or one scaled down to the side its name gives. ``None`` if the asset has no such map."""
        scaled = _SCALED.fullmatch(name)
        base, side = (f"{scaled[1]}.png", int(scaled[2])) if scaled else (name, None)
        for slot in self.slots:
            maps = slot.maps
            for chosen in (maps.mix, maps.brightness) if maps else ():
                if chosen is not None and chosen.path.name == base:
                    return self.map_bytes(chosen, side)
        return None

    def map_bytes(self, chosen: MapFile, max_side: int | None) -> tuple[bytes, str]:
        """The map's bytes and the path a document names it by; scaled down (box filter,
        which keeps the mean) if it is longer than ``max_side``."""
        try:
            if chosen.path.stat().st_size > MAX_MAP_BYTES:
                raise AssetLibraryError(f"asset {self.id!r}: map {chosen.path.name} is too large")
            data = chosen.path.read_bytes()
        except OSError as exc:
            raise AssetLibraryError(
                f"asset {self.id!r}: map {chosen.path.name} cannot be read ({exc.strerror})"
            ) from None
        if hashlib.sha256(data).hexdigest() != chosen.sha256:
            raise AssetLibraryError(
                f"asset {self.id!r}: map {chosen.path.name} does not match the SHA-256 of its "
                "manifest; fetch it again"
            )
        name = chosen.path.name
        if max_side is not None:
            data, name = _scaled(data, name, max_side)
        return data, f"{self.folder()}/maps/{name}"

    def map_reference(self, chosen: MapFile, max_side: int | None) -> tuple[str, str]:
        """``(SHA-256, document path)`` of a map. A published map that is not here yet is named
        by the index, unless it has to be scaled down.

        Raises:
            ModelsMissingError: it has to be scaled and is not here.
            AssetLibraryError: as :meth:`map_bytes`.
        """
        if self.published and not chosen.path.is_file():
            if max_side is None or chosen.side <= max_side:
                return chosen.sha256, f"{self.folder()}/maps/{chosen.path.name}"
            raise ModelsMissingError([self.id], "to scale its maps down (map_max_side)")
        data, path = self.map_bytes(chosen, max_side)
        return hashlib.sha256(data).hexdigest(), path

    def reference(self) -> str:
        """The attribution as one line of a document's references."""
        who = self.author or "made for Open Remote Sensing Assets"
        url = f", {self.source_url}" if self.source_url else ""
        return f"Asset {self.id}: {who}, {self.licence}{url}"


@dataclass(frozen=True)
class AssetLibrary:
    """The usable assets of the configured directories."""

    assets: Mapping[str, Asset]
    shadowed: Mapping[str, Asset] = field(default_factory=dict)
    """Published models under an id the user's own library has for another: no recipe draws
    them, but a scene written without that library still names their meshes."""

    @classmethod
    def open(
        cls, directories: Iterable[str | os.PathLike[str]], *, required: bool = True
    ) -> "AssetLibrary":
        """Read the manifests under each directory.

        ``required``: whether having no asset at all is an error.

        Raises:
            AssetLibraryError: a directory that does not exist, a manifest that cannot be read,
                or no asset with geometry anywhere.
            DuplicateModelError: two folders, or two categories, give one id to different
                models (the same manifest and attribution twice is one model).
        """
        found: dict[str, Asset] = {}
        where: dict[str, Path] = {}
        roots = [Path(d) for d in directories]
        for root in roots:
            if not root.is_dir():
                raise AssetLibraryError(f"the asset library {root} is not a directory")
            root = root.resolve()
            roles = read_roles(root, CATEGORIES)
            for category in (*CATEGORIES, *sorted(roles)):
                for manifest in sorted((root / category).glob("*/asset.yaml")):
                    asset = _read(root, manifest)
                    if asset is None:
                        continue
                    if role := roles.get(category):
                        asset = replace(asset, plays=role.plays, kind=role.kind)
                    if asset.id not in found:
                        found[asset.id], where[asset.id] = asset, manifest.parent
                        if len(found) > MAX_ASSETS:
                            raise AssetLibraryError(f"more than {MAX_ASSETS} assets")
                    elif asset.tag != found[asset.id].tag:
                        raise DuplicateModelError(asset.id, where[asset.id], manifest.parent)
        if not found and required:
            names = ", ".join(str(r) for r in roots)
            raise AssetLibraryError(
                f"no asset with its geometry under {names}; give the 'assets' directory of the "
                "asset library, with its third-party files fetched"
            )
        return cls(found)

    def over(self, published: "AssetLibrary") -> "AssetLibrary":
        """These assets, and those of ``published`` whose id they lack."""
        both = self.assets.keys() & published.assets.keys()
        return AssetLibrary(
            {**published.assets, **self.assets},
            {i: published.assets[i] for i in sorted(both)},
        )

    def drawn(self, maps: bool, map_max_side: int | None = None) -> "AssetLibrary":
        """The library for a scene drawn with the assets' maps or without them: with maps,
        an asset's ``finest_pixel_maps_m`` is the finest pixel it is judged by, unless
        ``map_max_side`` scales its maps down, which was not rated."""
        if not maps:
            return self
        return replace(
            self,
            assets={
                asset_id: replace(a, finest_pixel_m=a.finest_pixel_maps_m)
                if a.finest_pixel_maps_m is not None and not a.shrinks_maps(map_max_side)
                else a
                for asset_id, a in self.assets.items()
            },
        )

    def get(self, asset_id: str, pixel_m: float) -> Asset | None:
        asset = self.assets.get(asset_id)
        return asset if asset is not None and asset.suits(pixel_m) else None


def _png_side(path: Path) -> int:
    """The longer side of a PNG, from its header; 0 if it is no readable PNG (which reading
    the map itself refuses)."""
    try:
        with path.open("rb") as file:
            head = file.read(24)
    except OSError:
        return 0
    if head[:8] != b"\x89PNG\r\n\x1a\n" or head[12:16] != b"IHDR":
        return 0
    return max(int.from_bytes(head[16:20], "big"), int.from_bytes(head[20:24], "big"))


def _plain_file(root: Path, path: Path) -> bool:
    """Whether ``path`` is a regular file reached from ``root`` without any symbolic link."""
    current = root
    for part in path.relative_to(root).parts:
        if part == "..":
            return False
        current = current / part
        try:
            info = current.lstat()
        except OSError:
            return False
        if _os.is_link(info):
            return False
    return stat.S_ISREG(info.st_mode)


class _ManifestLoader(yaml.SafeLoader):
    """Safe YAML without aliases (so nothing expands) and with bounded nesting."""

    depth = 0

    def compose_node(self, parent: Any, index: Any) -> Any:
        if self.check_event(yaml.events.AliasEvent):
            raise yaml.YAMLError("YAML aliases are not accepted")
        self.depth += 1
        if self.depth > MAX_YAML_DEPTH:
            raise yaml.YAMLError(f"nested more than {MAX_YAML_DEPTH} deep")
        try:
            return super().compose_node(parent, index)
        finally:
            self.depth -= 1


def load_manifest(data: bytes) -> Any:
    """An untrusted asset manifest as data.

    Raises:
        yaml.YAMLError: not YAML, or with aliases or too deep a nesting.
    """
    return yaml.load(data, Loader=_ManifestLoader)  # noqa: S506 - a SafeLoader


class _FieldError(ValueError):
    def __init__(self, field: str, requirement: str) -> None:
        super().__init__(f"{field}: {requirement}")


def _mapping(value: object, field: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise _FieldError(field, "must be a mapping")
    return value


def _size(value: object, field: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, int | float)
        or not (math.isfinite(value) and 0 < value <= MAX_SIZE_M)
    ):
        raise _FieldError(field, f"must be a number above 0 and at most {MAX_SIZE_M:g} metres")
    return float(value)


def _line(value: object, limit: int) -> str:
    """One printable line of a text field; empty if it is not text."""
    text = value if isinstance(value, str) else ""
    return " ".join("".join(c if c.isprintable() else " " for c in text).split())[:limit]


def _scaled(data: bytes, name: str, side: int) -> tuple[bytes, str]:
    from PIL import Image

    try:
        with Image.open(io.BytesIO(data), formats=("PNG",)) as image:
            if image.mode != "L" or max(image.size) > MAX_MAP_SIDE:
                raise AssetLibraryError(f"{name}: not a greyscale map of at most {MAX_MAP_SIDE}")
            if max(image.size) <= side:
                return data, name
            factor = side / max(image.size)
            size = (max(1, round(image.width * factor)), max(1, round(image.height * factor)))
            out = io.BytesIO()
            image.resize(size, Image.Resampling.BOX).save(out, "PNG")
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise AssetLibraryError(f"{name}: cannot be read ({str(exc)[:100]})") from None
    return out.getvalue(), f"{name.removesuffix('.png')}.{side}.png"


class _Files(Protocol):
    """Where the files of an asset are looked up: on disk, or in the published index."""

    def has(self, path: Path) -> bool: ...

    def size(self, path: Path) -> int: ...

    def side(self, path: Path) -> int: ...

    def attribution(self, path: Path) -> bytes | None: ...


@dataclass(frozen=True)
class _Disk:
    root: Path

    def has(self, path: Path) -> bool:
        return _plain_file(self.root, path)

    def size(self, path: Path) -> int:
        return path.stat().st_size

    def side(self, path: Path) -> int:
        return 0

    def attribution(self, path: Path) -> bytes | None:
        if not self.has(path) or self.size(path) > MAX_MANIFEST_BYTES:
            return None
        return path.read_bytes()


def _map_file(
    files: _Files, directory: Path, value: object, field: str, missing: list[str]
) -> MapFile | None:
    """The one map of a ``maps`` list; ``None`` if it is not one map or its file is not there."""
    if not isinstance(value, list):
        raise _FieldError(field, "must be a list")
    if len(value) != 1:
        return None  # a scene has one map of a kind on a slot
    entry = _mapping(value[0], f"{field}.0")
    relative = PurePosixPath(str(entry.get("file", "")))
    digest = str(entry.get("sha256", ""))
    if _SHA256.fullmatch(digest) is None:
        raise _FieldError(f"{field}.0.sha256", "must be 64 hexadecimal digits")
    if relative.is_absolute() or _MAP_NAME.fullmatch(relative.name) is None:
        raise _FieldError(f"{field}.0.file", "must be a relative path to a .png")
    path = directory.joinpath(*relative.parts)
    if files.has(path):
        return MapFile(path, digest, files.side(path))
    missing.append(relative.as_posix())
    return None


def _limit(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not 0 < value <= 0.3:
        raise _FieldError(field, "must be a number above 0 and at most 0.3")
    return float(value)


def _slot_maps(
    files: _Files, directory: Path, value: object, where: str, missing: list[str]
) -> SlotMaps | None:
    detail = _mapping(value, where)
    kind = detail.get("kind")
    if kind == "brightness":
        found = _map_file(files, directory, detail.get("maps"), f"{where}.maps", missing)
        limit = _limit(detail.get("limit"), f"{where}.limit")
        return None if found is None else SlotMaps(brightness=found, limit=limit)
    if kind != "mix":
        raise _FieldError(f"{where}.kind", "must be 'brightness' or 'mix'")
    mix = _map_file(files, directory, detail.get("maps"), f"{where}.maps", missing)
    if mix is None:
        return None
    mix_class = str(detail.get("mix_class", ""))
    extra = detail.get("brightness")
    if extra is None:
        return SlotMaps(mix=mix, mix_class=mix_class)
    second = _mapping(extra, f"{where}.brightness")
    shade = _map_file(files, directory, second.get("maps"), f"{where}.brightness.maps", missing)
    limit = _limit(second.get("limit"), f"{where}.brightness.limit")
    return SlotMaps(mix, mix_class, shade, 0.0 if shade is None else limit)


def _slot(value: object, number: int, files: _Files, directory: Path, missing: list[str]) -> Slot:
    where = f"slots.{number}"
    entry = _mapping(value, where)
    name, material = str(entry.get("name", "")), str(entry.get("material_class", ""))
    if _SLOT.fullmatch(name) is None:
        raise _FieldError(f"{where}.name", "must be 1 to 64 letters, digits, '_' or '-'")
    if material.startswith("paint.automotive."):
        colour = material.removeprefix("paint.automotive.")
        if colour not in PAINT_COLOURS:
            raise _FieldError(
                f"{where}.material_class",
                f"unknown paint colour {colour[:40]!r}; known: {', '.join(PAINT_COLOURS)}",
            )
    variants = entry.get("allowed_variants") or []
    if not isinstance(variants, list):
        raise _FieldError(f"{where}.allowed_variants", "must be a list")
    detail = entry.get("detail")
    maps = None
    if detail is not None and not material.startswith(LEAF_CLASSES):
        maps = _slot_maps(files, directory, detail, f"{where}.detail", missing)
    return Slot(name, material, tuple(map(str, variants)), maps)


def _levels(files: _Files, directory: Path, value: object) -> dict[str, Level]:
    """The levels whose geometry is there."""
    out = {}
    for name, entry in _mapping(value, "levels").items():
        level = _mapping(entry, f"levels.{name}")
        relative = PurePosixPath(str(level.get("file", "")))
        digest = str(level.get("sha256", ""))
        if _SHA256.fullmatch(digest) is None:
            raise _FieldError(f"levels.{name}.sha256", "must be 64 hexadecimal digits")
        path = directory.joinpath(*relative.parts)
        if name in ("L0", "L1") and not relative.is_absolute() and files.has(path):
            count = level.get("triangle_count", 0)
            out[name] = Level(
                path, digest, count if type(count) is int and count > 0 else 0, files.size(path)
            )
    return out


def _asset(files: _Files, directory: Path, data: bytes) -> Asset | None:
    loaded = _mapping(load_manifest(data), "the manifest")
    version = loaded.get("schema_version")
    if type(version) is not int or version != MANIFEST_VERSION:
        raise _FieldError("schema_version", f"must be {MANIFEST_VERSION}")
    asset_id, category = str(loaded.get("id", "")), str(loaded.get("category", ""))
    if asset_id != directory.name or _ID.fullmatch(asset_id) is None:
        raise _FieldError("id", "must be the directory's name, of a-z, 0-9 and '_'")
    if category != directory.parent.name:
        raise _FieldError("category", "must be the name of the directory above the asset's")
    levels = _levels(files, directory, loaded.get("levels"))
    if not levels:
        return None
    size = _mapping(loaded.get("dimensions_m"), "dimensions_m")
    missing: list[str] = []
    finest = loaded.get("finest_pixel_m")
    fine = loaded.get("finest_pixel_maps_m")
    slots = loaded.get("slots")
    if not isinstance(slots, list) or not 1 <= len(slots) <= 256:
        raise _FieldError("slots", "must list 1 to 256 slots")
    source = _mapping(loaded.get("provenance"), "provenance")
    stated = _line(source.get("licence"), 80)
    licence = {x.casefold(): x for x in ACCEPTED_LICENCES}.get(stated.casefold())
    if licence is None:
        raise _FieldError(
            "provenance.licence",
            f"{stated!r} is not accepted; accepted: {', '.join(ACCEPTED_LICENCES)}",
        )
    author, url = _line(source.get("author"), 200), _line(source.get("source_url"), 500)
    # only a model made for the asset repository may go without an author
    if not author and (url or source.get("kind") != "generated"):
        raise _FieldError(
            "provenance.author",
            "is needed for a model from elsewhere; only kind 'generated' without a "
            "source_url may leave it empty",
        )
    attribution = files.attribution(directory / "ATTRIBUTION.md")
    if attribution is None:
        raise _FieldError(
            "ATTRIBUTION.md",
            f"must be a file (not a link) of at most {MAX_MANIFEST_BYTES} bytes beside asset.yaml",
        )
    return Asset(
        id=asset_id,
        category=category,
        length_m=_size(size.get("length_m"), "dimensions_m.length_m"),
        width_m=_size(size.get("width_m"), "dimensions_m.width_m"),
        height_m=_size(size.get("height_m"), "dimensions_m.height_m"),
        finest_pixel_m=None if finest is None else _size(finest, "finest_pixel_m"),
        finest_pixel_maps_m=None if fine is None else _size(fine, "finest_pixel_maps_m"),
        slots=tuple(_slot(entry, n, files, directory, missing) for n, entry in enumerate(slots)),
        levels=levels,
        attribution=attribution,
        manifest=data,
        missing_maps=tuple(missing),
        author=author,
        licence=licence,
        source_url=url,
    )


def _read(root: Path, manifest: Path) -> Asset | None:
    """The asset of one manifest, or ``None`` if none of its geometry is there."""
    name = f"asset {manifest.parent.name!r}"
    try:
        if not _plain_file(root, manifest) or manifest.stat().st_size > MAX_MANIFEST_BYTES:
            raise _FieldError("asset.yaml", f"is a link or larger than {MAX_MANIFEST_BYTES} bytes")
        return _asset(_Disk(root), manifest.parent, manifest.read_bytes())
    except _FieldError as exc:
        raise AssetLibraryError(f"{name}: {exc}") from None
    except OSError as exc:
        raise AssetLibraryError(f"{name}: cannot be read ({exc.strerror})") from None
    except (yaml.YAMLError, TypeError, ValueError) as exc:
        raise AssetLibraryError(f"{name}: asset.yaml cannot be read: {str(exc)[:200]}") from None


def placed_entries(document: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """What a scene document places with a shape: its objects and its scatters' choices."""
    objects = document.get("objects")
    found: list[object] = list(objects.values()) if isinstance(objects, Mapping) else []
    scatters = document.get("scatter")
    for scatter in scatters.values() if isinstance(scatters, Mapping) else ():
        choices = scatter.get("choices") if isinstance(scatter, Mapping) else None
        found += choices if isinstance(choices, list | tuple) else []
    return [e for e in found if isinstance(e, Mapping)]


def used_assets(document: Mapping[str, Any], library: AssetLibrary) -> dict[str, Asset]:
    """``{mesh path: asset}`` of the library's meshes that a scene document names."""
    out = {}
    for entry in placed_entries(document):
        geometry = entry.get("geometry") or {}
        path = str(geometry.get("path", ""))
        parts = path.split("/")
        if geometry.get("type") != "mesh" or len(parts) != 4 or parts[0] != PREFIX:
            continue
        model_id = parts[2].partition(".")[0]
        for asset in (library.assets.get(model_id), library.shadowed.get(model_id)):
            if asset is not None and path in (asset.mesh_path(n) for n in asset.levels):
                out[path] = asset
                break
    return dict(sorted(out.items()))


def is_beside(document: Mapping[str, Any], directory: Path, relative: str, asset: Asset) -> bool:
    """Whether the mesh ``relative`` of ``asset``, its manifest, its credit and the maps the
    document names of it are all under ``directory``. A model counts as there only then, so
    that no picture is made of one without its credit."""
    folder = PurePosixPath(relative).parent
    paths = [relative, str(folder / "asset.yaml"), str(folder / "ATTRIBUTION.md")]
    paths += [p for p in _map_paths(document) if p.startswith(f"{asset.folder()}/maps/")]
    return all((directory / p).is_file() for p in paths)


def _map_paths(document: Mapping[str, Any]) -> list[str]:
    """Every map path the document's ``details`` and inline ``detail`` entries name."""
    table = document.get("details")
    sets: list[object] = list(table.values()) if isinstance(table, Mapping) else []
    sets += [e.get("detail") for e in placed_entries(document)]
    paths = []
    for entry in sets:
        for slot in entry.values() if isinstance(entry, Mapping) else ():
            for key in ("mix", "brightness"):
                if isinstance(held := slot.get(key), Mapping):
                    paths.append(str((held.get("map") or {}).get("path", "")))
    return sorted(set(paths))


def _source(asset: Asset, level: str) -> bytes:
    chosen = asset.levels[level]
    try:
        if chosen.path.stat().st_size > MAX_ASSET_FILE_BYTES:
            raise AssetLibraryError(
                f"asset {asset.id!r}: level {level} is larger than {MAX_ASSET_FILE_BYTES} bytes"
            )
        data = chosen.path.read_bytes()
    except OSError as exc:
        raise AssetLibraryError(
            f"asset {asset.id!r}: level {level} cannot be read ({exc.strerror})"
        ) from None
    if hashlib.sha256(data).hexdigest() != chosen.sha256:
        raise AssetLibraryError(
            f"asset {asset.id!r}: level {level} does not match the SHA-256 of its manifest; "
            "fetch it again"
        )
    return data


def _differs(target: Path, data: bytes, name: str) -> bool:
    """Whether ``target`` still has to be written; refuses anything else than the same bytes."""
    if not os.path.lexists(target):
        return True
    if _os.is_link_path(target) or not target.is_file() or target.read_bytes() != data:
        raise AssetLibraryError(
            f"{name} exists and differs from the library's file; it is not overwritten"
        )
    return False


def _put(target: Path, data: bytes, name: str) -> bool:
    """Put ``data`` at ``target`` whole or not at all, without overwriting. ``False`` if the
    same file is already there (another run may have been quicker)."""
    part = target.parent / f".{target.name}.{secrets.token_hex(6)}.part"
    try:
        with part.open("xb") as stream:
            stream.write(data)
        try:
            os.link(part, target)  # atomic, and fails if the name is taken
        except FileExistsError:
            return _differs(target, data, name)
        except OSError:  # a file system without hard links
            if not _differs(target, data, name):
                return False
            _os.replace(part, target)
        return True
    finally:
        _os.remove_file(part, missing_ok=True)


def _sources(asset: Asset, level: str, paths: list[str]) -> list[Path] | None:
    """The files ``level`` and the maps at ``paths`` are read from, if any is not there."""
    needed = [asset.levels[level].path]
    for path in paths:
        name = path.rsplit("/", 1)[1]
        scaled = _SCALED.fullmatch(name)
        base = f"{scaled[1]}.png" if scaled else name
        needed += [
            chosen.path
            for slot in asset.slots
            if slot.maps
            for chosen in (slot.maps.mix, slot.maps.brightness)
            if chosen is not None and chosen.path.name == base
        ]
    return needed if any(not p.is_file() for p in needed) else None


def install_assets(
    document: Mapping[str, Any],
    library: AssetLibrary,
    directory: str | os.PathLike[str],
    *,
    skip_missing: bool = False,
    written: list[str] | None = None,
) -> list[str]:
    """Copy the meshes ``document`` names, their manifests and attributions, beside it.

    ``directory`` is the one the document will lie in. Every source is read and every target
    looked at before anything is written; a file that is there and differs, or a link on the
    way, is refused. Each file appears whole or not at all, so two runs may do this at once.

    A published model that has not been fetched is left out with ``skip_missing``, whole; a
    model whose files are all beside the document already needs none.

    Returns:
        The relative paths written (files already there with the same bytes are left alone).

    Raises:
        ModelsMissingError: a model has not been fetched and ``skip_missing`` is false.
        AssetLibraryError: see above, a source that does not match its manifest, or a target
            that cannot be written.
    """
    base = Path(directory)
    wanted: dict[str, bytes] = {}
    missing: list[str] = []
    for relative, asset in used_assets(document, library).items():
        level = PurePosixPath(relative).stem.upper()
        folder = PurePosixPath(relative).parent
        paths = [p for p in _map_paths(document) if p.startswith(f"{asset.folder()}/maps/")]
        if asset.published and _sources(asset, level, paths) is not None:
            if not is_beside(document, base, relative, asset):
                missing.append(asset.id)
            continue
        wanted[relative] = _source(asset, level)
        # a run reads title, author, licence and source from the manifest beside the mesh
        wanted[str(folder / "asset.yaml")] = asset.manifest
        wanted[str(folder / "ATTRIBUTION.md")] = asset.attribution
        for path in paths:
            if path not in wanted:
                found = asset.map_file(path.rsplit("/", 1)[1])
                if found is not None and found[1] == path:
                    wanted[path] = found[0]
                    side = re.search(r"\.(\d+)\.png$", path)
                    if side:
                        wanted[f"{asset.folder()}/maps/CHANGES.{side[1]}.txt"] = (
                            f"Maps named *.{side[1]}.png were scaled down to at most {side[1]} "
                            "pixels (box filter) from the asset library's by Open Remote "
                            "Sensing Simulator.\n"
                        ).encode()
    if missing and not skip_missing:
        raise ModelsMissingError(missing, "for this scene")
    written = [] if written is None else written  # the caller's, to know it if we fail
    try:
        to_write = []
        # the meshes last: when one appears, everything it is drawn with is there
        for relative, data in sorted(wanted.items(), key=lambda w: w[0].endswith(".glb")):
            current = base
            for part in relative.split("/"):
                current = current / part
                if _os.is_link_path(current):
                    raise AssetLibraryError(f"{relative}: there is a link in the way")
            if _differs(current, data, relative):
                to_write.append(relative)
        for relative in to_write:
            target = base.joinpath(*relative.split("/"))
            target.parent.mkdir(parents=True, exist_ok=True)
            if _put(target, wanted[relative], relative):
                written.append(relative)
    except OSError as exc:
        raise AssetLibraryError(f"the asset files cannot be written: {exc.strerror}") from None
    return written
