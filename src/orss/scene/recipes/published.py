"""The published models as a library a recipe can choose from, whether their files are on this
computer or not (WP-2.14k).

Each asset is read from the manifest and attribution of the index exactly as from a library
folder, so the recipe chooses and describes it the same way. Its paths point into ``cache``,
where :mod:`orss.services.models` puts what it fetches; a file that is not there yet is a model
still to be fetched.
"""

from dataclasses import dataclass, replace
from pathlib import Path

from orss.errors import AssetLibraryError
from orss.scene.recipes import assets
from orss.scene.recipes.model_index import IndexedModel, ModelIndex

__all__ = ["published_library"]


@dataclass(frozen=True)
class _Listed:
    """The files of one model, as the index lists them."""

    entry: IndexedModel
    directory: Path

    def has(self, path: Path) -> bool:
        return self._relative(path) in self.entry.members()

    def size(self, path: Path) -> int:
        return self.entry.members()[self._relative(path)].bytes

    def side(self, path: Path) -> int:
        return self.entry.map_sides.get(self._relative(path), 0)

    def attribution(self, path: Path) -> bytes | None:
        return self.entry.attribution.encode()

    def _relative(self, path: Path) -> str:
        return path.relative_to(self.directory).as_posix()


def published_library(index: ModelIndex, cache: Path) -> assets.AssetLibrary:
    """The models of ``index`` that recipes draw from, their files under ``cache``.

    Raises:
        AssetLibraryError: an entry of the index that cannot be read.
    """
    found: dict[str, assets.Asset] = {}
    for entry in index.models:
        if entry.category not in assets.CATEGORIES:
            continue
        directory = cache / entry.category / entry.id
        try:
            asset = assets._asset(_Listed(entry, directory), directory, entry.manifest.encode())
        except (ValueError, TypeError, KeyError) as exc:
            raise AssetLibraryError(
                f"the published index entry {entry.id!r} cannot be read: {str(exc)[:200]}"
            ) from None
        if asset is not None:
            found[asset.id] = replace(asset, published=True, roofs=entry.roofs)
    return assets.AssetLibrary(found)
