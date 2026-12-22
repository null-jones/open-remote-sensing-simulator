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
import os
import stat
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

import yaml

from orss.errors import AssetLibraryError

CATEGORIES = ("vehicles", "vegetation", "infrastructure")
MAX_MANIFEST_BYTES = 256 * 1024
MAX_ASSET_FILE_BYTES = 64 * 1024 * 1024
MAX_ASSETS = 2000
AIRBORNE_PIXEL_M = 0.15
"""Up to this ground pixel the finer level (L1) is used, above it L0 (chosen)."""
PREFIX = "assets"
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
    attribution: Path | None
    manifest: Path
    author: str
    licence: str
    source_url: str

    def level_for(self, pixel_m: float) -> str:
        """``L1`` for airborne pixels, ``L0`` for coarse ones, whichever of them exists."""
        order = ("L1", "L0") if pixel_m <= AIRBORNE_PIXEL_M else ("L0", "L1")
        return next(name for name in order if name in self.levels)

    def suits(self, pixel_m: float) -> bool:
        """Whether it may be used at this ground pixel: down to :data:`FINEST_SLACK` of the
        finest pixel its manifest gives."""
        finest = self.finest_pixel_m
        return finest is None or pixel_m >= FINEST_SLACK * finest - 1e-9

    def stretched(self, pixel_m: float) -> bool:
        """Whether the pixel is finer than the one its shape was judged to pass at."""
        return self.finest_pixel_m is not None and pixel_m < self.finest_pixel_m - 1e-9

    def mesh_path(self, level: str) -> str:
        return f"{PREFIX}/{self.category}/{self.id}/{level.lower()}.glb"

    def reference(self) -> str:
        """The attribution as one line of a document's references."""
        if not self.source_url:
            return f"Asset {self.id}: made for Open Remote Sensing Assets, {self.licence}."
        return f"Asset {self.id}: {self.author}, {self.licence}, {self.source_url}"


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


def _read(root: Path, manifest: Path) -> Asset | None:
    """The asset of one manifest, or ``None`` if none of its geometry is there."""
    if not _plain_file(root, manifest) or manifest.stat().st_size > MAX_MANIFEST_BYTES:
        raise AssetLibraryError(f"{manifest} is a link, not a file, or too large")
    try:
        data: Any = yaml.safe_load(manifest.read_bytes())
        directory = manifest.parent
        levels = {}
        for name, entry in (data.get("levels") or {}).items():
            relative = PurePosixPath(entry["file"])
            path = directory.joinpath(*relative.parts)
            if name in ("L0", "L1") and not relative.is_absolute() and _plain_file(root, path):
                levels[name] = Level(path, str(entry["sha256"]))
        asset_id, category = str(data["id"]), str(data["category"])
        if asset_id != directory.name or category != directory.parent.name:
            raise ValueError("id and category must name the directory")
        size = data["dimensions_m"]
        finest = data.get("finest_pixel_m")
        source = data.get("provenance") or {}
        attribution = directory / "ATTRIBUTION.md"
        asset = Asset(
            id=asset_id,
            category=category,
            length_m=float(size["length_m"]),
            width_m=float(size["width_m"]),
            height_m=float(size["height_m"]),
            finest_pixel_m=None if finest is None else float(finest),
            slots=tuple(
                Slot(
                    str(s["name"]),
                    str(s["material_class"]),
                    tuple(map(str, s.get("allowed_variants") or ())),
                )
                for s in data.get("slots") or ()
            ),
            levels=levels,
            attribution=attribution if _plain_file(root, attribution) else None,
            manifest=manifest,
            author=" ".join(str(source.get("author", "")).split())[:200],
            licence=" ".join(str(source.get("licence", "CC-BY-4.0")).split())[:80],
            source_url=" ".join(str(source.get("source_url", "")).split())[:500],
        )
    except (yaml.YAMLError, KeyError, TypeError, ValueError, AttributeError) as exc:
        raise AssetLibraryError(f"{manifest} cannot be read as an asset manifest: {exc}") from None
    return asset if levels else None


def used_assets(document: Mapping[str, Any], library: AssetLibrary) -> dict[str, Asset]:
    """``{mesh path: asset}`` of the library's meshes that a scene document names."""
    out = {}
    for entry in (document.get("objects") or {}).values():
        geometry = entry.get("geometry") or {}
        parts = str(geometry.get("path", "")).split("/")
        if geometry.get("type") != "mesh" or len(parts) != 4 or parts[0] != PREFIX:
            continue
        asset = library.assets.get(parts[2])
        if asset is not None:
            out["/".join(parts)] = asset
    return dict(sorted(out.items()))


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _source(asset: Asset, level: str) -> bytes:
    chosen = asset.levels[level]
    if chosen.path.stat().st_size > MAX_ASSET_FILE_BYTES:
        raise AssetLibraryError(f"{chosen.path} is larger than {MAX_ASSET_FILE_BYTES} bytes")
    data = chosen.path.read_bytes()
    if hashlib.sha256(data).hexdigest() != chosen.sha256:
        raise AssetLibraryError(
            f"{chosen.path} does not match the SHA-256 of its manifest; fetch it again"
        )
    return data


def install_assets(
    document: Mapping[str, Any], library: AssetLibrary, directory: str | os.PathLike[str]
) -> list[str]:
    """Copy the meshes ``document`` names, their manifests and attributions, beside it.

    ``directory`` is the one the document will lie in. Nothing is written unless everything can
    be: a file that is already there and differs, or a link on the way, is refused.

    Returns:
        The relative paths written (files already there with the same bytes are left alone).

    Raises:
        AssetLibraryError: see above, or a source file that does not match its manifest.
    """
    base = Path(directory)
    wanted: dict[str, bytes] = {}
    for relative, asset in used_assets(document, library).items():
        level = PurePosixPath(relative).stem.upper()
        if level not in asset.levels:
            raise AssetLibraryError(f"asset {asset.id} has no level {level}")
        wanted[relative] = _source(asset, level)
        folder = PurePosixPath(relative).parent
        # a run reads title, author, licence and source from the manifest beside the mesh
        wanted[str(folder / "asset.yaml")] = asset.manifest.read_bytes()[:MAX_MANIFEST_BYTES]
        if asset.attribution is not None:
            wanted[str(folder / "ATTRIBUTION.md")] = asset.attribution.read_bytes()[
                :MAX_MANIFEST_BYTES
            ]
    to_write: list[str] = []
    for relative, data in wanted.items():
        current = base
        for part in relative.split("/"):
            current = current / part
            if current.is_symlink():
                raise AssetLibraryError(
                    f"{current} is a symbolic link; assets are not written there"
                )
        if not current.exists():
            to_write.append(relative)
        elif not current.is_file() or _sha256(current) != hashlib.sha256(data).hexdigest():
            raise AssetLibraryError(
                f"{current} exists and differs from the library's file; it is not overwritten"
            )
    for relative in to_write:
        target = base.joinpath(*relative.split("/"))
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as stream:
            stream.write(wanted[relative])
    return to_write
