"""Writing a scene of a place into a project: everything, or nothing.

The documents go in under a record of what they were (:mod:`orss.services.projects.journal`),
the scene last: it is what makes the scene exist. A step that fails or is cancelled takes back
what this job wrote, and nothing else; after a killed process the record does the same at the
next attempt, or when the project is opened or checked.
"""

import contextlib
import os
import signal
import threading
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from orss.errors import OrssError, SpecValidationError, UnsafePathError
from orss.scene.recipes.assets import AssetLibrary, install_assets
from orss.services.place_map import keep_bytes, maps_directory, write_credit
from orss.services.place_request import AUTHOR, MESSAGE, SENSOR, check_free, head, left_over
from orss.services.projects import journal, save_document
from orss.services.projects.documents import save_run_before_scene
from orss.specs.codes import IssueCode

__all__ = ["Committed", "commit"]


class Committed:
    """What :func:`commit` did."""

    def __init__(self, replaced: bool, warnings: tuple[str, ...]) -> None:
        self.replaced = replaced
        self.warnings = warnings


@contextlib.contextmanager
def _uninterrupted() -> Iterator[None]:
    """Ignore a request to end while files are written: the job runner kills the process two
    seconds later, which is far longer than writing takes."""
    if threading.current_thread() is not threading.main_thread() or os.name == "nt":
        yield
        return
    before = signal.signal(signal.SIGTERM, signal.SIG_IGN)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, before)


def _said(kind: str, warnings: Sequence[Any]) -> list[str]:
    """One line for each sort of warning of a saved document: the first, and how many are like
    it. A model that is not fetched yet is counted by the result, not warned of, and copies that
    may overlap are meant to: the builder's woods have closed canopies."""
    sorts: dict[str, list[Any]] = {}
    for warning in warnings:
        meant = warning.code == IssueCode.OVERLAP_POSSIBLE and warning.path.startswith("/scatter/")
        if warning.code != IssueCode.MESH_NOT_FOUND and not meant:
            sorts.setdefault(warning.code, []).append(warning)
    return [
        f"{kind}: {first.path}: {first.message}" + (f" (and {len(rest)} more)" if rest else "")
        for first, *rest in sorts.values()
    ]


def _remove(files: list[Path], scenes: Path) -> None:
    """Remove the files this job wrote; a model file another saved scene names is left."""
    texts = ""
    for path in scenes.glob("*.yaml"):
        with contextlib.suppress(OSError):
            texts += path.read_text(encoding="utf-8", errors="replace")
    for path in files:
        folder = path.parent.relative_to(scenes).as_posix()
        if folder.startswith("assets/") and f"{folder}/" in texts:
            continue
        with contextlib.suppress(OSError):
            path.unlink()
    parents = {p for path in files for p in path.parents if scenes in p.parents}
    for folder_path in sorted(parents, key=lambda p: len(p.parts), reverse=True):
        with contextlib.suppress(OSError):
            folder_path.rmdir()


def _announce(root: str, kind: str, name: str) -> Callable[[str], None]:
    """Records the id of a revision in the journal before it is written."""
    return lambda revision_id: journal.made(root, kind, name, revision_id)


def commit(
    root: str,
    name: str,
    document: Mapping[str, Any],
    run: Mapping[str, object],
    sensor: str,
    data: bytes,
    kept_name: str,
    library: AssetLibrary | None,
    replace: bool,
    check: Callable[[], None],
) -> Committed:
    """Write the map, its credit, the models, the sensor if there is none, the run and the
    scene. ``check`` raises to give up."""
    scenes = Path(root) / "documents" / "scenes"
    with journal.locked(root, check), _uninterrupted():
        check()
        warnings = list(journal.undo(root))  # of a job that was killed
        check_free(root, name, replace)  # another job may have taken the name meanwhile
        maps = maps_directory(root, create=True)
        for part in (scenes, scenes / "assets"):
            if part.is_symlink():
                raise UnsafePathError(f"{part.name} is a link; nothing is written")
        previous = {kind: head(root, kind, name) for kind in ("run", "scene")}
        leftover = left_over(root, name)
        new_sensor = head(root, "sensor", SENSOR) is None
        planned: list[tuple[str, str, int | None]] = []
        if new_sensor:
            planned.append(("sensor", SENSOR, None))
        planned += [(kind, name, previous[kind]) for kind in ("run", "scene")]
        journal.start(root, planned, author=AUTHOR, message=MESSAGE)
        files: list[Path] = []
        models: list[str] = []
        try:
            if keep_bytes(maps, kept_name, data):
                files.append(maps / kept_name)
            if (credit := write_credit(maps)) is not None:
                files.append(credit)
            if library is not None:
                # published models that are not here yet are left out; a run says so
                install_assets(document, library, scenes, skip_missing=True, written=models)
            check()
            if new_sensor:
                save_document(
                    root, "sensor", SENSOR, sensor, author=AUTHOR, message=MESSAGE,
                    announce=_announce(root, "sensor", SENSOR),
                )  # fmt: skip
            for kind, content in (("run", run), ("scene", document)):  # the scene last
                if kind == "run":
                    result = save_run_before_scene(
                        root, name, content, name, document, base_revision=previous[kind],
                        author=AUTHOR, message=MESSAGE, announce=_announce(root, kind, name),
                    )  # fmt: skip
                else:
                    result = save_document(
                        root, kind, name, content, base_revision=previous[kind], author=AUTHOR,
                        message=MESSAGE, announce=_announce(root, kind, name),
                    )  # fmt: skip
                if not result.valid:
                    raise SpecValidationError(list(result.issues))  # type: ignore[arg-type]
                warnings += _said(kind, result.warnings)
            journal.finish(root)  # last: from here on nothing is undone
        except BaseException as exc:
            left = journal.undo(root)
            _remove(files + [scenes.joinpath(*m.split("/")) for m in models], scenes)
            if left and isinstance(exc, OrssError):
                exc.args = (" ".join([f"{exc}.", *left]), *exc.args[1:])
            raise
    replaced = previous["scene"] is not None or (previous["run"] is not None and not leftover)
    return Committed(replaced, tuple(warnings))
