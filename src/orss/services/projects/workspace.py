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
import shutil
from collections.abc import Callable
from pathlib import Path

from orss._fsutil import check_path_arg
from orss.errors import (
    InvalidProductError,
    InvalidProjectError,
    ProjectIOError,
    ProjectNotEmptyError,
    ProjectNotFoundError,
    UnsafePathError,
)
from orss.services.projects._guard import public
from orss.services.projects._paths import WINDOWS_DEVICE_NAMES
from orss.services.projects._store import Clock, open_layout, scan_documents
from orss.services.projects.lifecycle import (
    _count,
    create_project,
    describe_project,
    list_projects,
    open_project,
)
from orss.services.projects.models import (
    KIND_DIRECTORIES,
    DeleteResult,
    ProjectDescription,
    ProjectList,
    ProjectSummary,
)

__all__ = ["SLUG_PATTERN", "Workspace", "check_slug"]

SLUG_PATTERN = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")
_SLUG_TEXT = (
    "use 1-64 characters from a-z 0-9 _ -, starting with a letter or digit (lowercase ASCII "
    "only), and not a Windows device name such as con, nul, com1"
)
_LISTED_IN_ERRORS = 30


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
                    f"cannot create the workspace directory {str(path)!r}: {exc.strerror or exc}"
                ) from exc
        try:
            resolved = path.resolve(strict=True)
        except OSError:
            raise InvalidProjectError(
                f"workspace root {str(path)!r} does not exist; create it or pass create=True"
            ) from None
        if not resolved.is_dir():
            raise InvalidProjectError(f"workspace root {str(resolved)!r} is not a directory")
        self._root = resolved

    @property
    def root(self) -> Path:
        """The workspace directory (resolved)."""
        return self._root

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
        if candidate.is_symlink():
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
    ) -> ProjectSummary:
        """Create the project ``slug`` (a new directory in the workspace).

        Raises:
            InvalidProjectError: the slug, name or description is invalid.
            ProjectExistsError: the slug is taken.
        """
        check_slug(slug)
        summary = create_project(
            self._root / slug, name, description, clock=clock, id_factory=id_factory
        )
        return summary.model_copy(update={"slug": slug})

    @public
    def open(self, slug: str) -> ProjectSummary:
        """Open project ``slug`` and return its summary (``slug`` is filled in)."""
        return open_project(self.path(slug)).model_copy(update={"slug": slug})

    @public
    def describe(self, slug: str) -> ProjectDescription:
        """Describe project ``slug``: see :func:`~orss.services.projects.describe_project`."""
        return describe_project(self.path(slug))

    @public
    def list(self, *, limit: int | None = None, after: str | None = None) -> ProjectList:
        """The workspace's projects, a page at a time (see
        :func:`~orss.services.projects.list_projects`); each summary carries its ``slug``."""
        found = list_projects(self._root, limit=limit, after=after)
        return found.model_copy(
            update={
                "projects": tuple(
                    p.model_copy(update={"slug": Path(p.root).name}) for p in found.projects
                )
            }
        )

    @public
    def delete(self, slug: str, *, force: bool = False) -> DeleteResult:
        """Delete project ``slug`` and everything in it, but only if it is empty or ``force``.

        *Empty* means it holds no documents and nothing under ``outputs/`` or ``cache/``. A
        project with content is refused with :class:`ProjectNotEmptyError` (stating what it
        holds) unless ``force=True``, which a client should set only after the user has agreed.
        The directory is renamed out of sight first, so the project disappears atomically;
        symbolic links inside are removed, never followed. Deletion is permanent.

        Raises:
            ProjectNotEmptyError: the project has content and ``force`` is false.
            ProjectIOError: removal failed part way (the message names what is left).
        """
        directory = self.path(slug)
        layout = open_layout(directory)
        documents = sum(len(scan_documents(layout, kind)[0]) for kind in KIND_DIRECTORIES)
        outputs = _count(directory / "outputs")
        cache = _count(directory / "cache")
        if (documents or outputs or cache) and not force:
            raise ProjectNotEmptyError(
                f"project {slug!r} holds {documents} document(s), {outputs} entr(ies) in "
                f"outputs/ and {cache} in cache/; deleting it is permanent. Nothing was "
                "deleted. Pass force=True (after the user has agreed) to delete it anyway"
            )
        trash = self._root / f".deleting-{slug}-{secrets.token_hex(4)}"
        directory.rename(trash)
        try:
            shutil.rmtree(trash)
        except OSError as exc:
            raise ProjectIOError(
                f"project {slug!r} is no longer listed, but removing its files failed "
                f"({exc.strerror or exc}); the rest is in {str(trash)!r}: delete it by hand"
            ) from exc
        return DeleteResult(
            slug=slug,
            deleted=True,
            documents=documents,
            outputs_entries=outputs,
            cache_entries=cache,
            message=f"Deleted project {slug!r} ({documents} document(s)).",
        )
