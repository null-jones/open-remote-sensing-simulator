"""A workspace: a configured directory that holds projects, addressed by name.

An HTTP API or MCP server must never accept a directory path from a client: a path is an
arbitrary place on the machine. Instead the operator configures one ``Workspace`` root, and
clients name projects by a **slug** (``[a-z0-9][a-z0-9_-]{0,63}``, lowercase ASCII, not a
Windows device name). Every operation goes through :meth:`Workspace.path`, which validates the
slug, refuses a project that is a symbolic link or missing, and returns the project's real
directory *inside the root*, ready to pass as ``root`` to the document functions
(:func:`~orss.services.projects.save_document` and the rest). Nothing a client can type reaches
outside the root.

The slug is the directory name inside the workspace; it is not the manifest's ``project_id``
(a random 32-hex-character identity written into ``project.yaml``).
"""

import os
import re
import secrets
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

from orss import _os
from orss._fsutil import check_path_arg
from orss.errors import (
    InvalidProductError,
    InvalidProjectError,
    OrssError,
    ProjectBusyError,
    ProjectIOError,
    ProjectNotEmptyError,
    ProjectNotFoundError,
    UnsafePathError,
)
from orss.services._common import DEFAULT_PAGE, check_flag
from orss.services.projects._guard import public
from orss.services.projects._paths import WINDOWS_DEVICE_NAMES
from orss.services.projects._store import Clock, Layout, open_layout, scan_documents
from orss.services.projects.lifecycle import (
    _count,
    create_project,
    describe_project,
    distinct_name,
    list_project_page,
    open_project,
    rename_project,
)
from orss.services.projects.models import (
    KIND_DIRECTORIES,
    DeleteResult,
    ProjectDescription,
    ProjectFootprint,
    ProjectList,
    ProjectSummary,
)

__all__ = ["SLUG_PATTERN", "Workspace", "check_slug"]

_OWN_ENTRIES = frozenset({"project.yaml", "documents", "revisions", "outputs", "cache"})


def _files_by_hand(layout: Layout) -> int:
    """How many files a project holds that are in none of its records: a document typed into
    ``documents/`` and never saved through ORSS, notes, a folder of the user's own. Hidden files
    (``.DS_Store``) do not count; links are counted, never followed."""
    saved = {
        Path("documents", directory, f"{name}.yaml")
        for kind, directory in KIND_DIRECTORIES.items()
        for name in scan_documents(layout, kind)[0]
    }
    found = 0
    for place, folders, files in os.walk(layout.root):
        here = Path(place).relative_to(layout.root)
        if here == Path():
            folders[:] = [f for f in folders if f == "documents" or f not in _OWN_ENTRIES]
            files = [f for f in files if f not in _OWN_ENTRIES]
        links = [f for f in folders if _os.is_link_path(Path(place, f))]
        folders[:] = [f for f in folders if not f.startswith(".")]
        found += sum(1 for f in (*files, *links) if not f.startswith(".") and here / f not in saved)
    return found


SLUG_PATTERN = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")
_SLUG_TEXT = (
    "use 1-64 characters from a-z 0-9 _ -, starting with a letter or digit (lowercase ASCII "
    "only), and not a Windows device name such as con, nul, com1"
)
_LISTED_IN_ERRORS = 30
_REMOVE_ATTEMPTS = 6


def _contents(directory: Path) -> tuple[int, int, int]:
    """Documents, entries of ``outputs/`` and entries of ``cache/``."""
    layout = open_layout(directory)
    documents = sum(len(scan_documents(layout, kind)[0]) for kind in KIND_DIRECTORIES)
    return documents, _count(directory / "outputs"), _count(directory / "cache")


def _refuse_unless_empty(slug: str, directory: Path) -> tuple[int, int, int]:
    documents, outputs, cache = _contents(directory)
    by_hand = _files_by_hand(open_layout(directory))
    if documents or outputs or cache or by_hand:
        others = f" and {by_hand} file(s) ORSS did not write" if by_hand else ""
        raise ProjectNotEmptyError(
            f"project {slug!r} holds {documents} document(s), {outputs} entr(ies) in "
            f"outputs/ and {cache} in cache/{others}; deleting it is permanent. "
            "Nothing was deleted. Pass force=True (after the user has agreed) to "
            "delete it anyway"
        )
    return documents, outputs, cache


def check_slug(slug: object) -> str:
    """Return ``slug`` if it is a valid project slug.

    Raises:
        InvalidProjectError: it is not; the message says what would be valid.
    """
    if not isinstance(slug, str):
        raise InvalidProjectError(
            f"project slug must be a string, got {type(slug).__name__}; {_SLUG_TEXT}"
        )
    if not SLUG_PATTERN.fullmatch(slug) or slug in WINDOWS_DEVICE_NAMES:
        hint = ""
        if slug and slug != slug.lower() and SLUG_PATTERN.fullmatch(slug.lower()):
            hint = f" (did you mean {slug.lower()!r}?)"
        shown = repr(slug) if len(slug) <= 80 else repr(slug[:79] + "\u2026")
        raise InvalidProjectError(f"invalid project slug {shown}{hint}; {_SLUG_TEXT}")
    return slug


class Workspace:
    """A directory of projects, each addressed by slug and confined to the directory.

    Create one per configured root; it holds no other state, so it is safe to share between
    threads. ``root`` is resolved once, here (the operator may configure it through a symbolic
    link); inside it, a project that is a symbolic link is refused.
    """

    def __init__(self, root: str | os.PathLike[str], *, create: bool = False) -> None:
        """Use the directory ``root`` as the workspace; with ``create`` make it if missing.

        Raises:
            InvalidProjectError: ``root`` is not a usable path, or is not a directory (and
                ``create`` is false or its parent does not exist).
        """
        check_flag(create, "create")
        try:
            text = check_path_arg(root, "workspace root")
        except InvalidProductError as exc:
            raise InvalidProjectError(str(exc)) from None
        path = Path(text).absolute()
        if create:
            try:
                path.mkdir(exist_ok=True)
            except OSError as exc:
                raise ProjectIOError(
                    f"cannot create the workspace directory {_os.shown(path)}: "
                    f"{exc.strerror or exc}"
                ) from exc
        try:
            resolved = path.resolve(strict=True)
        except OSError:
            raise InvalidProjectError(
                f"workspace root {_os.shown(path)} does not exist; create the folder, or use "
                "--create (create=True in Python)"
            ) from None
        if not resolved.is_dir():
            raise InvalidProjectError(f"workspace root {_os.shown(resolved)} is not a directory")
        self._root = resolved

    @property
    def root(self) -> Path:
        """The workspace directory (resolved)."""
        return self._root

    @contextmanager
    def _confined(self) -> Iterator[None]:
        """Keep the workspace directory out of every error message a client can see: an
        :class:`OrssError` whose text names it is re-worded in place (``<workspace>``)."""
        try:
            yield
        except OrssError as exc:
            shown = str(exc)
            if (hidden := _os.replace_path(shown, str(self._root), "<workspace>")) != shown:
                exc.args = (hidden,)
            raise

    def _slugs(self) -> list[str]:
        with os.scandir(self._root) as entries:
            return sorted(
                e.name
                for e in entries
                if SLUG_PATTERN.fullmatch(e.name) and e.is_dir(follow_symlinks=False)
            )

    @public
    def path(self, slug: str) -> Path:
        """The directory of project ``slug``: validated, inside the root, a real project.

        This is the only way an adapter turns a client-supplied name into a ``root`` for the
        document functions.

        Raises:
            InvalidProjectError: ``slug`` is not a valid slug.
            ProjectNotFoundError: the workspace has no such project (the message lists some).
            UnsafePathError: the project is a symbolic link.
        """
        check_slug(slug)
        candidate = self._root / slug
        try:
            info = os.lstat(candidate)
        except FileNotFoundError:
            have = ", ".join(repr(s) for s in self._slugs()[:_LISTED_IN_ERRORS]) or "none"
            raise ProjectNotFoundError(
                f"the workspace has no project {slug!r}; existing projects: {have}"
            ) from None
        if _os.is_link_path(candidate):
            raise UnsafePathError(
                f"project {slug!r} is a symbolic link; a workspace must not contain links"
            )
        if not (info.st_mode & 0o170000) == 0o040000:
            raise ProjectNotFoundError(f"{slug!r} in the workspace is not a project directory")
        return open_layout(candidate).root

    @public
    def create(
        self,
        slug: str,
        name: str,
        description: str = "",
        *,
        clock: Clock | None = None,
        id_factory: Callable[[], str] | None = None,
        distinct: bool = False,
    ) -> ProjectSummary:
        """Create the project ``slug`` (a new directory in the workspace). With ``distinct``,
        a name another project has gets a number (:meth:`distinct_name`).

        Raises:
            InvalidProjectError: the slug, name or description is invalid.
            ProjectExistsError: the slug is taken.
        """
        check_slug(slug)
        check_flag(distinct, "distinct")
        with self._confined():
            if distinct:
                name = self.distinct_name(name)
            summary = create_project(
                self._root / slug, name, description, clock=clock, id_factory=id_factory
            )
        return summary.model_copy(update={"slug": slug, "root": ""})

    def distinct_name(self, name: str, *, besides: str | None = None) -> str:
        """``name``, numbered where a project other than ``besides`` already has it."""
        taken: list[str] = []
        for slug in self._slugs():
            if slug == besides:
                continue
            try:
                taken.append(open_layout(self._root / slug).manifest.name)
            except OrssError:
                continue
        return distinct_name(name, taken)

    @public
    def rename(self, slug: str, name: str) -> ProjectSummary:
        """Give project ``slug`` another name (the slug stays). A name another project has
        gets a number.

        Raises:
            InvalidProjectError, ProjectNotFoundError, UnsafePathError.
        """
        directory = self.path(slug)
        with self._confined():
            found = rename_project(directory, self.distinct_name(name, besides=slug))
        return found.model_copy(update={"slug": slug, "root": ""})

    @public
    def footprint(self, slug: str) -> ProjectFootprint:
        """What :meth:`delete` would remove of project ``slug``. Links are counted as files of
        their own size and never followed.

        Raises:
            InvalidProjectError, ProjectNotFoundError, UnsafePathError.
        """
        directory = self.path(slug)
        with self._confined():
            layout = open_layout(directory)
            documents = sum(len(scan_documents(layout, kind)[0]) for kind in KIND_DIRECTORIES)
            files = size = 0
            stack = [directory]
            while stack:
                here = stack.pop()
                try:
                    with os.scandir(here) as entries:
                        for entry in entries:
                            try:
                                path = Path(entry.path)
                                if entry.is_dir(follow_symlinks=False) and not _os.is_link_path(
                                    path
                                ):
                                    stack.append(path)
                                else:
                                    files += 1
                                    size += entry.stat(follow_symlinks=False).st_size
                            except OSError:  # gone while being counted
                                continue
                except OSError:
                    continue
        return ProjectFootprint(
            name=layout.manifest.name,
            documents=documents,
            # a run's folder each; what was exported is no result of its own
            outputs=_count(directory / "outputs") - (directory / "outputs" / "exports").is_dir(),
            files=files,
            bytes=size,
        )

    @public
    def open(self, slug: str) -> ProjectSummary:
        """Open project ``slug`` and return its summary (``slug`` filled in, no server path)."""
        with self._confined():
            found = open_project(self.path(slug))
        return found.model_copy(update={"slug": slug, "root": ""})

    @public
    def describe(self, slug: str) -> ProjectDescription:
        """Describe project ``slug``: see :func:`~orss.services.projects.describe_project`. The
        result carries the ``slug`` and no server path."""
        with self._confined():
            found = describe_project(self.path(slug))
        return found.model_copy(update={"slug": slug, "root": ""})

    @public
    def list(self, *, limit: int = DEFAULT_PAGE, cursor: str | None = None) -> ProjectList:
        """A page of the workspace's projects, sorted by slug, each summary carrying its ``slug``.

        Only directories whose names are valid slugs are listed (a hidden ``.deleting-...``
        directory, or a directory such as ``My Project``, is not a project a client can
        address). See :func:`~orss.services.projects.list_projects` for the paging fields.
        """
        with self._confined():
            return list_project_page(
                self._root,
                limit=limit,
                cursor=cursor,
                name_filter=SLUG_PATTERN,
                scope="workspace",
                as_slugs=True,
            )

    @public
    def check_empty(self, slug: str) -> None:
        """Refuse, changing nothing, what :meth:`delete` without ``force`` would refuse.

        Raises:
            ProjectNotEmptyError: the project has content.
            InvalidProjectError, ProjectNotFoundError, UnsafePathError.
        """
        directory = self.path(slug)
        with self._confined():
            _refuse_unless_empty(slug, directory)

    @public
    def delete(
        self,
        slug: str,
        *,
        force: bool = False,
        busy: Callable[[str], bool] | None = None,
    ) -> DeleteResult:
        """Delete project ``slug`` and everything in it, but only if it is empty or ``force``.

        *Empty* means it holds no documents and nothing under ``outputs/`` or ``cache/``. A
        project with content is refused with :class:`ProjectNotEmptyError` (stating what it
        holds) unless ``force`` is ``True``, which a client should set only after the user has
        agreed; ``force`` must be exactly ``True`` or ``False`` (the string ``"false"`` is
        refused, not read as true). Deletion is permanent.

        The directory is first renamed out of sight (into a hidden ``.deleting-...`` sibling),
        and only then counted, so nothing can be added between the check and the removal: a
        save that returned before the rename is counted (the delete is refused and the project
        renamed back), and a save that did not return before it fails with
        :class:`ProjectNotFoundError` (the save checks, after writing, that the project is still
        where it was) instead of succeeding and vanishing. Symbolic links inside are removed,
        never followed.

        ``busy`` is a hook for the job runner: called with the slug after the rename and before
        the removal, it returns true when work is running in the project; the project is then
        renamed back and :class:`ProjectBusyError` raised (also with ``force``).

        Raises:
            InvalidProjectError: ``force`` is not a boolean, or the slug is invalid.
            ProjectNotEmptyError: the project has content and ``force`` is false.
            ProjectBusyError: ``busy`` reported work in the project.
            ProjectIOError: removal failed part way (the message names what is left).
        """
        check_flag(force, "force")
        directory = self.path(slug)
        trash = self._root / f".deleting-{slug}-{secrets.token_hex(4)}"
        with self._confined():
            _os.rename(directory, trash)
            try:
                documents, outputs, cache = (
                    _contents(trash) if force else _refuse_unless_empty(slug, trash)
                )
                if busy is not None and busy(slug):
                    raise ProjectBusyError(
                        f"project {slug!r} is in use (a job is running in it); nothing was "
                        "deleted. Wait for the job to finish or cancel it, then delete again"
                    )
            except BaseException:  # refused (not empty, busy) or failed: put it back
                self._restore(trash, directory, slug)
                raise
            try:
                self._remove_tree(trash)
            except OSError as exc:
                raise ProjectIOError(
                    f"project {slug!r} is no longer listed, but removing its files failed "
                    f"({exc.strerror or exc.errno}); the rest is in the hidden workspace "
                    f"directory {trash.name!r}: delete it by hand"
                ) from exc
        return DeleteResult(
            slug=slug,
            deleted=True,
            documents=documents,
            outputs_entries=outputs,
            cache_entries=cache,
            message=f"Deleted project {slug!r} ({documents} document(s)).",
        )

    @staticmethod
    def _remove_tree(trash: Path) -> None:
        """Remove ``trash``. A save that was already running when the project was renamed may
        still be writing into it (it will then fail its own still-present check), which makes
        a removal pass find a directory refilled; a few passes let it drain."""
        for attempt in range(_REMOVE_ATTEMPTS):
            try:
                _os.remove_tree(trash)
                return
            except OSError:
                if attempt == _REMOVE_ATTEMPTS - 1 or not trash.exists():
                    raise
                time.sleep(0.02 * (attempt + 1))

    def _restore(self, trash: Path, directory: Path, slug: str) -> None:
        """Rename a project back from the trash after a refused delete."""
        try:
            _os.rename(trash, directory)
        except OSError as exc:
            raise ProjectIOError(
                f"the delete of project {slug!r} was refused, but putting the project back "
                f"failed ({exc.strerror or exc.errno}); it is intact in the hidden workspace "
                f"directory {trash.name!r}: rename it to {slug!r} by hand"
            ) from exc
