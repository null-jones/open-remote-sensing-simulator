"""The one reader of the files a scene refers to: meshes, their buffers and their textures.

Every file is read once, under one path rule (relative to the scene document's directory, no
symbolic link, the spelling of the directory entry) and the size limits of the planning checks,
and the SHA-256 of the bytes that were used is recorded.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from orss.errors import RenderError
from orss.services.specs.crosscheck import MAX_MESH_BYTES, MAX_TOTAL_MESH_BYTES
from orss.services.specs.files import FileProblem, read_relative_file

__all__ = ["AssetFiles"]


class AssetFiles:
    """The files under one directory, as the renderer reads them.

    Attributes:
        digests: ``{relative POSIX path: SHA-256 hex}`` of every file read so far.
    """

    def __init__(self, directory: Path | None) -> None:
        self.directory = None if directory is None else Path(directory)
        self.digests: dict[str, str] = {}
        self._data: dict[str, bytes] = {}
        self._budget = MAX_TOTAL_MESH_BYTES

    def read(self, relative: str) -> bytes:
        """The bytes of ``relative``.

        Raises:
            RenderError: no directory, a path that leaves it, a missing file, a symbolic link,
                other letter case than the file's, or more than the size limits.
        """
        if relative in self._data:
            return self._data[relative]
        if self.directory is None:
            raise RenderError(f"pass assets_dir: the scene refers to the file {relative!r}")
        parts = relative.split("/")
        if any(p in ("", ".", "..") or "\\" in p or ":" in p or "\0" in p for p in parts):
            raise RenderError(f"{relative[:120]!r} is not a plain relative path")
        limit = min(MAX_MESH_BYTES, self._budget)
        try:
            data = read_relative_file(self.directory, relative, limit + 1)
        except FileProblem as problem:
            raise RenderError(problem.message) from problem
        if len(data) > limit:
            raise RenderError(
                f"{relative[:120]!r} is larger than can be read ({MAX_MESH_BYTES} bytes a "
                f"file, {MAX_TOTAL_MESH_BYTES} a scene)"
            )
        self._budget -= len(data)
        self.digests[relative] = hashlib.sha256(data).hexdigest()
        self._data[relative] = data
        return data
