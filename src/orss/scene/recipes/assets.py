"""A library of 3D assets for the recipes, and the copying of what a scene uses.

A library is one or more directories laid out as ``<category>/<id>/asset.yaml`` (the Open
Remote Sensing Assets repository). The user configures it; it is never named by a document or
by a client of the server. A scene document refers to a mesh by a relative path beside itself,
so the recipes write ``assets/<category>/<id>/<level>.glb`` and :func:`install_assets` copies
those files there, each checked against the SHA-256 of its manifest, with the asset's
attribution.

The manifests' surface detail maps have no place in the scene format and are not used.
Buildings are not read: their windows are in such maps.
"""

import hashlib
import math
import os
import re
import secrets
import stat
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

import yaml

from orss.errors import AssetLibraryError

CATEGORIES = ("vehicles", "vegetation", "infrastructure", "buildings", "containers", "ships")
MAX_MANIFEST_BYTES = 256 * 1024
MAX_ASSET_FILE_BYTES = 64 * 1024 * 1024
MAX_ASSETS = 2000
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
FINEST_SLACK = 0.75
"""A manifest's ``finest_pixel_m`` is a judgement, not a cliff: an asset is used down to this
share of it, and the document records that it was (chosen)."""


@dataclass(frozen=True)
class Slot:
    name: str
    material_class: str
    variants: tuple[str, ...]


@dataclass(frozen=True)
class Level:
    path: Path
    sha256: str
    triangles: int = 0
    """The manifest's ``triangle_count``; 0 if it gives none."""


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

    def level_for(self, pixel_m: float) -> str:
        """``L1`` for airborne pixels, ``L0`` for coarse ones, whichever of them exists;
        vegetation is ``L1`` at every pixel."""
        # A plant's L0 keeps its leaf area but in fewer, larger leaves that overlap less, so
        # it covers more: on a grove, 6 % more pixels of tree, 2 to 4 % more shadow and red
        # 2 to 4 % darker than L1. It is in the means, so no pixel size averages it away
        # (docs/guides/recipes.md). L1 costs about a sixth more CPU time there.
        fine = self.category == "vegetation" or pixel_m <= AIRBORNE_PIXEL_M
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

    def reference(self) -> str:
        """The attribution as one line of a document's references."""
        who = self.author or "made for Open Remote Sensing Assets"
        url = f", {self.source_url}" if self.source_url else ""
        return f"Asset {self.id}: {who}, {self.licence}{url}"


@dataclass(frozen=True)
class AssetLibrary:
    """The usable assets of the configured directories; the first that has an id wins."""

    assets: Mapping[str, Asset]

    @classmethod
    def open(cls, directories: Iterable[str | os.PathLike[str]]) -> "AssetLibrary":
        """Read the manifests under each directory.

        Raises:
            AssetLibraryError: a directory that does not exist, a manifest that cannot be read,
                or no asset with geometry anywhere.
        """
        found: dict[str, Asset] = {}
        roots = [Path(d) for d in directories]
        for root in roots:
            if not root.is_dir():
                raise AssetLibraryError(f"the asset library {root} is not a directory")
            root = root.resolve()
            for category in CATEGORIES:
                for manifest in sorted((root / category).glob("*/asset.yaml")):
                    asset = _read(root, manifest)
                    if asset is not None and asset.id not in found:
                        found[asset.id] = asset
                        if len(found) > MAX_ASSETS:
                            raise AssetLibraryError(f"more than {MAX_ASSETS} assets")
        if not found:
            names = ", ".join(str(r) for r in roots)
            raise AssetLibraryError(
                f"no asset with its geometry under {names}; give the 'assets' directory of the "
                "asset library, with its third-party files fetched"
            )
        return cls(found)

    def get(self, asset_id: str, pixel_m: float) -> Asset | None:
        asset = self.assets.get(asset_id)
        return asset if asset is not None and asset.suits(pixel_m) else None


def _plain_file(root: Path, path: Path) -> bool:
    """Whether ``path`` is a regular file reached from ``root`` without any symbolic link."""
    current = root
    for part in path.relative_to(root).parts:
        if part == "..":
            return False
        current = current / part
        try:
            mode = current.lstat().st_mode
        except OSError:
            return False
        if stat.S_ISLNK(mode):
            return False
    return stat.S_ISREG(mode)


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


def _slot(value: object, number: int) -> Slot:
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
    return Slot(name, material, tuple(map(str, variants)))


def _levels(root: Path, directory: Path, value: object) -> dict[str, Level]:
    """The levels whose geometry is there."""
    out = {}
    for name, entry in _mapping(value, "levels").items():
        level = _mapping(entry, f"levels.{name}")
        relative = PurePosixPath(str(level.get("file", "")))
        digest = str(level.get("sha256", ""))
        if _SHA256.fullmatch(digest) is None:
            raise _FieldError(f"levels.{name}.sha256", "must be 64 hexadecimal digits")
        path = directory.joinpath(*relative.parts)
        if name in ("L0", "L1") and not relative.is_absolute() and _plain_file(root, path):
            count = level.get("triangle_count", 0)
            out[name] = Level(path, digest, count if type(count) is int and count > 0 else 0)
    return out


def _asset(root: Path, directory: Path, data: bytes) -> Asset | None:
    loaded = _mapping(load_manifest(data), "the manifest")
    version = loaded.get("schema_version")
    if type(version) is not int or version != MANIFEST_VERSION:
        raise _FieldError("schema_version", f"must be {MANIFEST_VERSION}")
    asset_id, category = str(loaded.get("id", "")), str(loaded.get("category", ""))
    if asset_id != directory.name or _ID.fullmatch(asset_id) is None:
        raise _FieldError("id", "must be the directory's name, of a-z, 0-9 and '_'")
    if category != directory.parent.name:
        raise _FieldError("category", "must be the name of the directory above the asset's")
    levels = _levels(root, directory, loaded.get("levels"))
    if not levels:
        return None
    size = _mapping(loaded.get("dimensions_m"), "dimensions_m")
    finest = loaded.get("finest_pixel_m")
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
    attribution = directory / "ATTRIBUTION.md"
    if not _plain_file(root, attribution) or attribution.stat().st_size > MAX_MANIFEST_BYTES:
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
        slots=tuple(_slot(entry, n) for n, entry in enumerate(slots)),
        levels=levels,
        attribution=attribution.read_bytes(),
        manifest=data,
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
        return _asset(root, manifest.parent, manifest.read_bytes())
    except _FieldError as exc:
        raise AssetLibraryError(f"{name}: {exc}") from None
    except OSError as exc:
        raise AssetLibraryError(f"{name}: cannot be read ({exc.strerror})") from None
    except (yaml.YAMLError, TypeError, ValueError) as exc:
        raise AssetLibraryError(f"{name}: asset.yaml cannot be read: {str(exc)[:200]}") from None


def used_assets(document: Mapping[str, Any], library: AssetLibrary) -> dict[str, Asset]:
    """``{mesh path: asset}`` of the library's meshes that a scene document names."""
    out = {}
    for entry in (document.get("objects") or {}).values():
        geometry = entry.get("geometry") or {}
        path = str(geometry.get("path", ""))
        parts = path.split("/")
        if geometry.get("type") != "mesh" or len(parts) != 4 or parts[0] != PREFIX:
            continue
        asset = library.assets.get(parts[2].partition(".")[0])
        if asset is not None and path in (asset.mesh_path(n) for n in asset.levels):
            out[path] = asset
    return dict(sorted(out.items()))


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
    if target.is_symlink() or not target.is_file() or target.read_bytes() != data:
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
            part.replace(target)
        return True
    finally:
        part.unlink(missing_ok=True)


def install_assets(
    document: Mapping[str, Any], library: AssetLibrary, directory: str | os.PathLike[str]
) -> list[str]:
    """Copy the meshes ``document`` names, their manifests and attributions, beside it.

    ``directory`` is the one the document will lie in. Every source is read and every target
    looked at before anything is written; a file that is there and differs, or a link on the
    way, is refused. Each file appears whole or not at all, so two runs may do this at once.

    Returns:
        The relative paths written (files already there with the same bytes are left alone).

    Raises:
        AssetLibraryError: see above, a source that does not match its manifest, or a target
            that cannot be written.
    """
    base = Path(directory)
    wanted: dict[str, bytes] = {}
    for relative, asset in used_assets(document, library).items():
        level = PurePosixPath(relative).stem.upper()
        folder = PurePosixPath(relative).parent
        wanted[relative] = _source(asset, level)
        # a run reads title, author, licence and source from the manifest beside the mesh
        wanted[str(folder / "asset.yaml")] = asset.manifest
        wanted[str(folder / "ATTRIBUTION.md")] = asset.attribution
    written = []
    try:
        to_write = []
        for relative, data in wanted.items():
            current = base
            for part in relative.split("/"):
                current = current / part
                if current.is_symlink():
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
