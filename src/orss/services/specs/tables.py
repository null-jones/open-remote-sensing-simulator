"""Reading and writing the tables a scene names (``layout: {type: table, ...}``).

Tables come from strangers. :func:`read_tables` opens each one by the path rule of meshes (no
symbolic link below the document's folder), takes at most :data:`~orss.scene.tables.MAX_TABLE_BYTES`
of them for one scene, checks the SHA-256 the document names before reading a row, and then
reads it strictly (:mod:`orss.scene.tables`).

A table is never edited in place. :func:`import_table` writes it under a name that holds the
first 16 digits of its hash, and never over another file, so every old revision of a scene
still finds the table it names.
"""

import hashlib
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from orss import _os
from orss._fsutil import atomic_write, read_untrusted
from orss.errors import SpecValidationError, TargetExistsError, UnsafePathError
from orss.scene.spec.models import MAX_SCENE_OBJECTS, SceneSpec, TableLayout
from orss.scene.tables import (
    MAX_ROW_ID_CHARS,
    MAX_TABLE_BYTES,
    PlaceRow,
    check_places,
    read_places,
)
from orss.services._common import escape_text
from orss.services.specs.files import FileProblem, read_regular_file, read_relative_file
from orss.specs.base import ID_MAX_LENGTH
from orss.specs.codes import IssueCode
from orss.specs.issues import MAX_ISSUES, Issue, json_pointer

__all__ = ["TABLES_FOLDER", "ImportedTable", "import_table", "read_tables"]

TABLES_FOLDER = "tables"
"""The folder beside a scene document that :func:`import_table` writes to."""
_MAX_STEM_CHARS = 60
_HASH_CHARS = 16


def read_tables(
    scene: SceneSpec, base_dir: Path, scene_dir: str = ""
) -> tuple[dict[str, list[PlaceRow]], list[Issue]]:
    """The rows of every table entry of ``scene``, by scatter id, and what is wrong.

    Paths are relative to ``base_dir / scene_dir``, as for meshes, and are opened without
    following symbolic links below ``base_dir``. Each issue names the file, and for its content
    the row and column. A table with a problem is left out of the result.
    """
    found: dict[str, list[PlaceRow]] = {}
    issues: list[Issue] = []
    # Each file is read, hashed and parsed once, however many entries name it: the byte limit
    # then bounds the work too. ``None`` marks a file already reported as unusable.
    files: dict[str, tuple[bytes, str] | None] = {}
    parsed: dict[str, list[PlaceRow]] = {}
    names: dict[str, set[str]] = {}
    for entry in scene.scatter.values():
        if isinstance(entry.layout, TableLayout):
            names.setdefault(entry.layout.path, set()).update(
                c.name for c in entry.choices if c.name is not None
            )
    budget = MAX_TABLE_BYTES
    room = MAX_SCENE_OBJECTS - len(scene.objects)
    for name, entry in scene.scatter.items():
        layout = entry.layout
        if not isinstance(layout, TableLayout) or len(issues) >= MAX_ISSUES:
            continue
        pointer = json_pointer(["scatter", name, "layout", "path"])

        def wrong(
            code: IssueCode, message: str, at: str = pointer, value: str = layout.path
        ) -> None:
            issues.append(Issue("scene", at, code, message, value))

        if layout.path not in files:
            files[layout.path] = None
            relative = f"{scene_dir}/{layout.path}" if scene_dir else layout.path
            try:
                data = read_relative_file(base_dir, relative, budget + 1)
            except FileProblem as problem:
                wrong(problem.code, problem.message)
                continue
            if len(data) > budget:
                wrong(
                    IssueCode.TOO_MANY,
                    f"the tables of a scene may hold at most {MAX_TABLE_BYTES} bytes together; "
                    f"{layout.path!r} is too large",
                )
                continue
            budget -= len(data)
            files[layout.path] = data, hashlib.sha256(data).hexdigest()
        read = files[layout.path]
        if read is None:
            continue
        data, digest = read
        if digest != layout.sha256:
            wrong(
                IssueCode.INVALID_VALUE,
                f"{layout.path!r} has SHA-256 {digest}, not the {layout.sha256} of the "
                "document. A table is not edited in place: import the new one "
                "(`orss scene import-table`) and put its path and sha256 in the document",
                json_pointer(["scatter", name, "layout", "sha256"]),
            )
            continue
        if layout.path not in parsed:
            rows, problems = read_places(data, max_rows=max(room, 0), choices=names[layout.path])
            if problems:
                for problem_text in problems:
                    wrong(IssueCode.INVALID_VALUE, f"{layout.path} {problem_text}")
                files[layout.path] = None
                continue
            parsed[layout.path] = rows
        rows = parsed[layout.path]
        problems = check_places(
            rows,
            max_rows=max(room, 0),
            choices={c.name for c in entry.choices if c.name is not None},
            max_id_chars=min(MAX_ROW_ID_CHARS, ID_MAX_LENGTH - len(name) - 1),
        )
        for problem_text in problems:
            wrong(IssueCode.INVALID_VALUE, f"{layout.path} {problem_text}")
        if not problems:
            found[name] = rows
            room -= len(rows)
    return found, issues


@dataclass(frozen=True, slots=True)
class ImportedTable:
    """A table copied beside a scene document."""

    path: str
    """Relative to the scene document's folder, as ``layout.path`` wants it."""
    sha256: str
    rows: int
    choices: tuple[str, ...]
    """The names its ``choice`` column uses, sorted."""


def _stem(source: Path) -> str:
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", source.stem).strip("_-")[:_MAX_STEM_CHARS]
    return stem if stem and stem[0].isalnum() else "places"


def _issues(problems: Sequence[str], source: Path) -> list[Issue]:
    shown = escape_text(source.name, 120)
    return [Issue("scene", "", IssueCode.INVALID_VALUE, f"{shown} {p}") for p in problems]


def import_table(source: Path, folder: Path) -> ImportedTable:
    """Check the CSV file ``source`` and copy it, byte for byte, into ``folder/tables/``.

    ``folder`` is the folder of the scene document that will name the table. The file is
    written as ``tables/<name of source>.<first 16 digits of its SHA-256>.csv``; a file that
    exists is never overwritten, and the same table imported again is left as it is.

    Raises:
        SpecValidationError: ``source`` cannot be read or is not a good table of places
            (the choice names are checked when a scene that uses it is loaded).
        UnsafePathError: ``folder/tables`` is a symbolic link or not a folder.
        TargetExistsError: another file already has the table's name.
    """
    try:
        data = read_regular_file(source, MAX_TABLE_BYTES + 1)
    except FileProblem as problem:
        raise SpecValidationError(
            [Issue("scene", "", problem.code, problem.message, source=str(source))]
        ) from None
    rows, problems = read_places(data, max_rows=MAX_SCENE_OBJECTS)
    if problems:
        raise SpecValidationError(_issues(problems, source))
    digest = hashlib.sha256(data).hexdigest()
    name = f"{_stem(source)}.{digest[:_HASH_CHARS]}.csv"
    target = folder / TABLES_FOLDER
    if _os.is_link_path(target):
        raise UnsafePathError(f"{TABLES_FOLDER!r} beside the scene is a symbolic link")
    try:
        target.mkdir(exist_ok=True)
    except FileExistsError:
        raise UnsafePathError(f"{TABLES_FOLDER!r} beside the scene is not a folder") from None
    try:
        atomic_write(target, name, data, overwrite=False)
    except TargetExistsError:
        if read_untrusted(target / name, "table", MAX_TABLE_BYTES) != data:
            raise TargetExistsError(
                f"'{TABLES_FOLDER}/{name}' already exists with other content and is not "
                "overwritten; move it away first"
            ) from None
    return ImportedTable(
        f"{TABLES_FOLDER}/{name}", digest, len(rows), tuple(sorted({r.choice for r in rows}))
    )
