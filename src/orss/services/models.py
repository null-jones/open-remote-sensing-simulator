"""Models by need (WP-2.14k): which published models a scene still lacks, and fetching them.

The recipes can choose from the index that ships with ORSS (:func:`asset_library` in
:mod:`orss.services.recipes`); this module gets the archives of release ``models-v1`` when a
caller asks. The addresses are made here from the release's name and the file names of the
index, the sizes and SHA-256 sums are the index's, and hosts, redirects and resuming are those
of :mod:`orss.services.data`. Models lie in the data folder as an asset library,
``models/models-v1/<category>/<id>/``.

An archive is used only if it has the stated size and SHA-256 and holds exactly the listed
files: no other name, no link, no folder entry, and no file of another size or content. A
model appears whole or not at all; a cut-off download is kept in ``models/models-v1/.partial``.
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import shutil
import stat
import zipfile
import zlib
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from orss._folders import data_dir
from orss._fsutil import try_lock
from orss.errors import (
    AssetLibraryError,
    DataBusyError,
    DataError,
    DataSpaceError,
    DataVerificationError,
    ModelArchiveError,
    UnknownModelError,
)
from orss.scene.recipes.assets import AssetLibrary, install_assets, used_assets
from orss.scene.recipes.model_index import RELEASE, Archive, IndexedModel, ModelIndex, shipped_index
from orss.scene.recipes.published import published_library
from orss.services import data
from orss.services.data import (
    Cancelled,
    Catalogue,
    DataFile,
    DataProgress,
    Progress,
    load_catalogue,
)
from orss.services.projects import get_document, open_project

__all__ = [
    "BASE_URL",
    "NeededModel",
    "SceneModels",
    "fetch_models",
    "install_into_scene",
    "models_cache",
    "published_assets",
    "scene_models",
    "scene_requests",
]

BASE_URL = (
    f"https://github.com/null-jones/open-remote-sensing-simulator/releases/download/{RELEASE}/"
)
_PIECE_BYTES = 1 << 16
_FREE_MARGIN_BYTES = 100_000_000
_TIMEOUT_S = 60.0
_STAGING = ".partial"


@dataclass(frozen=True)
class NeededModel:
    """A published model a scene names whose files are not beside it.

    Attributes:
        fine: the finer level (L1) is among what the scene names.
        download_bytes: what fetching it downloads; 0 if it is on this computer already.
    """

    id: str
    name: str
    category: str
    fine: bool
    download_bytes: int
    author: str
    licence: str
    source_url: str


@dataclass(frozen=True)
class SceneModels:
    """What a scene still needs."""

    models: tuple[NeededModel, ...]

    @property
    def total_bytes(self) -> int:
        return sum(m.download_bytes for m in self.models)


def models_cache() -> Path | None:
    """Where fetched models go, or ``None`` if no data folder is known."""
    root = data_dir()
    return None if root is None else root / "models" / RELEASE


def published_assets() -> AssetLibrary | None:
    """The published models as a library, or ``None`` if there is nowhere to fetch them to."""
    cache = models_cache()
    return None if cache is None else published_library(shipped_index(), cache)


def _cache(cache: Path | None) -> Path:
    found = cache or models_cache()
    if found is None:
        raise DataError("no home directory is known, so there is no data folder for models")
    return found


def _have(folder: Path, archive: Archive) -> bool:
    """Whether every file of ``archive`` is in ``folder`` with its size."""
    for member in archive.members:
        path = folder.joinpath(*member.path.split("/"))
        try:
            found = path.lstat()
        except OSError:
            return False
        if not stat.S_ISREG(found.st_mode) or found.st_size != member.bytes:
            return False
    return True


def _wanted(entry: IndexedModel, fine: bool) -> list[Archive]:
    return [entry.base, *([entry.l1] if fine and entry.l1 else [])]


def _missing(entry: IndexedModel, fine: bool, cache: Path) -> list[Archive]:
    folder = cache / entry.category / entry.id
    return [a for a in _wanted(entry, fine) if not _have(folder, a)]


def _scene(
    root: str | os.PathLike[str], scene: str, revision: str | None = None
) -> Mapping[str, object]:
    found = get_document(root, "scene", scene, revision)
    if not isinstance(found.data, dict):
        raise AssetLibraryError(f"the scene {scene!r} does not validate; see its problems first")
    return found.data


def _lacking(
    document: Mapping[str, object], library: AssetLibrary, directory: Path
) -> dict[str, bool]:
    """``{id: whether its L1 is named}`` of the published models ``document`` names whose
    meshes are not under ``directory``."""
    lacking: dict[str, bool] = {}
    for relative, asset in used_assets(document, library).items():
        if not asset.published or (directory / relative).is_file():
            continue
        fine = PurePosixPath(relative).stem == "l1"
        lacking[asset.id] = lacking.get(asset.id, False) or fine
    return lacking


def scene_requests(
    root: str | os.PathLike[str],
    scene: str,
    library: AssetLibrary,
    *,
    revision: str | None = None,
) -> dict[str, bool]:
    """What to fetch for the project's scene ``scene``: ``{model id: with its L1}``. L1 is
    asked for where the scene names it: at ground pixels of 0.15 m or finer, and for plants,
    which the recipes draw with L1 at every pixel.

    Args:
        library: the published models with the user's own over them
            (:func:`orss.services.recipes.asset_library` with ``published=True``).

    Raises:
        DocumentNotFoundError: and the other errors of the project store.
    """
    open_project(root)
    document = _scene(root, scene, revision)
    return _lacking(document, library, Path(root) / "documents" / "scenes")


def scene_models(
    root: str | os.PathLike[str],
    scene: str,
    library: AssetLibrary,
    *,
    index: ModelIndex | None = None,
    cache: Path | None = None,
) -> SceneModels:
    """Which published models the scene ``scene`` still needs and what they download. Models
    of the user's own libraries are not listed. Nothing is written.

    Raises:
        as :func:`scene_requests`.
    """
    index, folder = index or shipped_index(), _cache(cache)
    found = []
    for model_id, fine in sorted(scene_requests(root, scene, library).items()):
        entry = index.get(model_id)
        if entry is None:
            continue
        size = sum(a.bytes for a in _missing(entry, fine, folder))
        found.append(
            NeededModel(
                model_id,
                entry.name,
                entry.category,
                fine,
                size,
                entry.author,
                entry.licence,
                entry.source_url,
            )
        )
    return SceneModels(tuple(found))


def install_into_scene(
    root: str | os.PathLike[str],
    scene: str,
    library: AssetLibrary,
    *,
    revision: str | None = None,
) -> list[str]:
    """Copy the files of the scene's models that are on this computer beside it.

    Raises:
        ModelsMissingError: a published model has not been fetched.
        AssetLibraryError: as :func:`~orss.scene.recipes.assets.install_assets`.
    """
    open_project(root)
    document = _scene(root, scene, revision)
    folder = Path(root)
    for part in ("documents", "scenes"):
        folder = folder / part
        if folder.is_symlink():
            raise AssetLibraryError(f"documents/scenes: {part!r} is a link; nothing is written")
    return install_assets(document, library, folder)


def fetch_models(
    requests: Mapping[str, bool],
    *,
    index: ModelIndex | None = None,
    cache: Path | None = None,
    catalogue: Catalogue | None = None,
    base_url: str | None = None,
    progress: Progress | None = None,
    cancelled: Cancelled | None = None,
    timeout_s: float = _TIMEOUT_S,
) -> tuple[str, ...]:
    """Download the models ``requests`` (``{id: with L1}``) that are not in the cache, the
    smallest first. The caller has asked the user. Returns the ids that were fetched.

    Raises:
        UnknownModelError: an id the index does not have; nothing is fetched then.
        DataDownloadError, DataVerificationError, DataSpaceError, DataBusyError,
        DataCancelledError: as :func:`orss.services.data.get_data`.
        ModelArchiveError: an archive holds something else than the index states.
        DataError: the data folder cannot be written.
    """
    index, folder = index or shipped_index(), _cache(cache)
    catalogue = catalogue or load_catalogue()
    base = BASE_URL if base_url is None else base_url
    entries = []
    for model_id, fine in requests.items():
        entry = index.get(model_id)
        if entry is None:
            raise UnknownModelError(f"no published model {model_id[:64]!r}")
        if archives := _missing(entry, fine, folder):
            entries.append((sum(a.bytes for a in archives), model_id, entry, archives))
    entries.sort(key=lambda e: e[:2])
    total = sum(e[0] for e in entries)
    if not entries:
        return ()
    # the archive and its unpacked files lie on the disk at once
    needed = total + max(sum(m.bytes for a in e[3] for m in a.members) for e in entries)
    needed += sum(m.bytes for e in entries for a in e[3] for m in a.members)
    done = 0
    try:
        folder.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(folder).free
        if free < needed + _FREE_MARGIN_BYTES:
            raise DataSpaceError(
                f"the models need {(needed + _FREE_MARGIN_BYTES) / 1e6:.0f} MB free in {folder}, "
                f"and there are {free / 1e6:.0f} MB; free some space and try again"
            )
        for size, model_id, entry, archives in entries:
            _stop(cancelled)

            def report(have: int, name: str = model_id, before: int = done) -> None:
                if progress is not None:
                    progress(DataProgress(name, name, before + have, total))

            _fetch_one(
                entry, archives, folder, catalogue, base,
                report=report, cancelled=cancelled, timeout_s=timeout_s,
            )  # fmt: skip
            done += size
            report(0, before=done)
    except OSError as exc:
        raise data._write_failed(exc, folder) from None
    return tuple(e[1] for e in entries)


def _stop(cancelled: Cancelled | None) -> None:
    data._stop_if(cancelled)


@contextlib.contextmanager
def _alone(staging: Path, model_id: str) -> Iterator[None]:
    """Be the only process that works on this model."""
    lock = try_lock(staging / f"{model_id}.lock")
    if lock is None:
        raise DataBusyError(f"another process is getting the model {model_id}")
    try:
        yield
    finally:
        os.close(lock)


def _fetch_one(
    entry: IndexedModel,
    archives: list[Archive],
    cache: Path,
    catalogue: Catalogue,
    base_url: str,
    *,
    report: Callable[[int], None],
    cancelled: Cancelled | None,
    timeout_s: float,
) -> None:
    folder = cache / entry.category / entry.id
    staging = cache / _STAGING
    for path in (cache, staging, folder.parent, folder, staging / entry.id):
        if path.is_symlink():
            raise DataError(f"{path} is a symbolic link; ORSS does not write through it")
    staging.mkdir(exist_ok=True)
    with _alone(staging, entry.id):
        work = staging / entry.id
        work.mkdir(exist_ok=True)
        unpacked = work / "files"
        shutil.rmtree(unpacked, ignore_errors=True)  # left by a process that was killed
        done = 0
        for archive in archives:
            part = work / f"{archive.file}.part"
            if part.is_symlink():
                raise DataError(f"{part} is a symbolic link; ORSS does not write through it")
            file = DataFile(
                file=archive.file,
                url=base_url + archive.file,
                bytes=archive.bytes,
                sha256=archive.sha256,
                licence=entry.licence,
                citation=entry.source_url,
            )

            def part_report(have: int, before: int = done) -> None:
                report(before + have)

            data._download(
                catalogue, file, part,
                report=part_report, cancelled=cancelled, timeout_s=timeout_s,
            )  # fmt: skip
            if data._sha256(part, cancelled) != archive.sha256:
                part.unlink()
                raise DataVerificationError(
                    f"{archive.file} has the wrong SHA-256 checksum (damaged or changed on the "
                    "way); it was deleted. Run again"
                )
            done += archive.bytes
        try:
            for archive in archives:
                _unpack(work / f"{archive.file}.part", entry, archive, unpacked, cancelled)
            _stop(cancelled)
            _place(unpacked, folder)
        except ModelArchiveError:
            for archive in archives:
                (work / f"{archive.file}.part").unlink(missing_ok=True)
            raise
        finally:
            shutil.rmtree(unpacked, ignore_errors=True)
        shutil.rmtree(work, ignore_errors=True)


def _unpack(
    path: Path,
    entry: IndexedModel,
    archive: Archive,
    target: Path,
    cancelled: Cancelled | None,
) -> None:
    """Unpack ``path`` into ``target``, only if it holds exactly the files of ``archive``."""

    def refuse(problem: str) -> ModelArchiveError:
        return ModelArchiveError(f"{archive.file} {problem}; nothing of it is used")

    expected = {f"{entry.category}/{entry.id}/{m.path}": m for m in archive.members}
    try:
        with zipfile.ZipFile(path) as zipped:
            listed = zipped.infolist()
            if sorted(i.filename for i in listed) != sorted(expected):
                raise refuse("does not hold the files the index lists")
            for info in listed:
                member = expected[info.filename]
                kind = stat.S_IFMT(info.external_attr >> 16)
                if kind not in (0, stat.S_IFREG) or info.is_dir():
                    raise refuse("holds a link or another thing than a file")
                if info.flag_bits & 0x1 or info.compress_type not in (
                    zipfile.ZIP_STORED,
                    zipfile.ZIP_DEFLATED,
                ):
                    raise refuse("is packed in a way ORSS does not read")
                if info.file_size != member.bytes:
                    raise refuse("holds a file of another size than the index states")
                out = target.joinpath(*member.path.split("/"))
                out.parent.mkdir(parents=True, exist_ok=True)
                digest, have = hashlib.sha256(), 0
                with zipped.open(info) as source, out.open("wb") as stream:
                    while piece := source.read(_PIECE_BYTES):
                        _stop(cancelled)
                        have += len(piece)
                        if have > member.bytes:
                            raise refuse("holds a file larger than the index states")
                        digest.update(piece)
                        stream.write(piece)
                if have != member.bytes or digest.hexdigest() != member.sha256:
                    raise refuse("holds a file with other content than the index states")
    except (zipfile.BadZipFile, zlib.error, NotImplementedError, EOFError) as exc:
        raise refuse(f"is not a readable zip ({type(exc).__name__})") from None


def _place(unpacked: Path, folder: Path) -> None:
    """Move the verified files to the model's folder."""
    folder.parent.mkdir(parents=True, exist_ok=True)
    if not folder.exists():
        unpacked.rename(folder)  # all at once
        return
    for source in sorted(p for p in unpacked.rglob("*") if p.is_file()):
        target = folder / source.relative_to(unpacked)
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.parent.is_symlink() or target.is_symlink():
            raise DataError(f"{target} is a symbolic link; ORSS does not write through it")
        source.replace(target)
