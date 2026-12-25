"""A map file sent to a project in pieces (WP-2.10c7a).

A request to the server is small (:data:`orss.api.security.MAX_BODY_BYTES`), a map file may be
large, so it arrives in pieces of :data:`PIECE_BYTES`, in order. Until it is finished it is held
in a file that has no name (:func:`tempfile.TemporaryFile`, in the project's folder), which the
system removes when it is closed or the process ends: a refusal, a cancel, a broken connection or
a stopped server leaves nothing behind. An upload that hears nothing for :data:`IDLE_S` seconds
is closed. Only a finished file that reads as a map is kept (:func:`orss.services.place_map.
keep_data`). Nothing a client says is part of a file name.
"""

import contextlib
import os
import secrets
import tempfile
import threading
from collections.abc import Callable
from typing import IO

from pydantic import BaseModel, ConfigDict, Field

from orss.errors import UploadNotFoundError, UploadRefusedError, UploadStateError
from orss.osm import limits as osm_limits
from orss.services.place_map import KeptMap, keep_data, kept_maps, map_path
from orss.services.projects import open_project

__all__ = ["IDLE_S", "MAX_UPLOADS", "PIECE_BYTES", "MapUploads", "UploadStatus"]

PIECE_BYTES = 4 * 1024 * 1024
"""Every piece but the last is this long; written as text in a request it stays under the
server's limit of a body."""
MAX_UPLOADS = 3
"""Uploads under way at once, which bounds the disk they take."""
IDLE_S = 60.0
"""An upload with pieces still to come is closed after this long without one."""
COMPLETE_S = 600.0
"""How long a file whose bytes are all there waits to be finished, which may be behind another
map being read."""
_SHOWN = "the file"


class UploadStatus(BaseModel):
    """Where an upload is."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    upload_id: str
    size_bytes: int
    piece_bytes: int
    received_bytes: int
    next_piece: int = Field(description="Number of the piece that is wanted now, from 0.")


class _Upload:
    def __init__(self, root: str, size: int) -> None:
        self.root = root
        self.size = size
        self.received = 0
        self.pieces = 0
        self.file: IO[bytes] = tempfile.TemporaryFile(dir=root)  # noqa: SIM115 - closed below
        self.cancelled = False
        self.timer: threading.Timer | None = None


class MapUploads:
    """The uploads of one server, safe to call from several threads."""

    def __init__(
        self,
        *,
        piece_bytes: int = PIECE_BYTES,
        max_uploads: int = MAX_UPLOADS,
        idle_s: float = IDLE_S,
        complete_s: float = COMPLETE_S,
    ) -> None:
        self.piece_bytes = piece_bytes
        self.max_uploads = max_uploads
        self.idle_s = idle_s
        self.complete_s = complete_s
        self._finishing: dict[str, _Upload] = {}
        self._open: dict[str, _Upload] = {}
        self._lock = threading.RLock()

    def _status(self, upload_id: str, upload: _Upload) -> UploadStatus:
        return UploadStatus(
            upload_id=upload_id,
            size_bytes=upload.size,
            piece_bytes=self.piece_bytes,
            received_bytes=upload.received,
            next_piece=upload.pieces,
        )

    def _wait(self, upload_id: str, upload: _Upload) -> None:
        if upload.timer is not None:
            upload.timer.cancel()
        seconds = self.complete_s if upload.received == upload.size else self.idle_s
        upload.timer = threading.Timer(seconds, self._drop, (upload_id,))
        upload.timer.daemon = True
        upload.timer.start()

    def _drop(self, upload_id: str) -> None:
        with self._lock:
            upload = self._open.pop(upload_id, None)
        if upload is None:
            return
        if upload.timer is not None:
            upload.timer.cancel()
        with contextlib.suppress(OSError):
            upload.file.close()

    def _find(self, root: str, upload_id: str) -> _Upload:
        upload = self._open.get(upload_id)
        if upload is None or upload.root != root:
            raise UploadNotFoundError(
                "upload_id: there is no such upload (it was finished, cancelled, refused or left "
                "too long): start again"
            )
        return upload

    def start(self, root: str | os.PathLike[str], size_bytes: int) -> UploadStatus:
        """Begin an upload of ``size_bytes`` to the project at ``root``.

        Raises:
            UploadRefusedError: empty, or larger than the reader takes.
            UploadStateError: :attr:`max_uploads` are under way.
        """
        open_project(root)
        most = osm_limits.MAX_FILE_BYTES
        if size_bytes < 1:
            raise UploadRefusedError("size_bytes: the file is empty")
        if size_bytes > most:
            raise UploadRefusedError(
                f"size_bytes: the file is {size_bytes / 2**20:.0f} MB, more than the "
                f"{most // 2**20} MB that ORSS reads: cut out a smaller area first"
            )
        with self._lock:
            if len(self._open) >= self.max_uploads:
                raise UploadStateError(
                    f"{self.max_uploads} files are being sent already: wait for one to end"
                )
            upload_id = secrets.token_hex(16)
            upload = self._open[upload_id] = _Upload(os.path.realpath(root), size_bytes)
            self._wait(upload_id, upload)
            return self._status(upload_id, upload)

    def add(
        self, root: str | os.PathLike[str], upload_id: str, index: int, data: bytes
    ) -> UploadStatus:
        """Take piece number ``index`` (from 0).

        Raises:
            UploadNotFoundError: no such upload.
            UploadStateError: not the piece that is wanted now; the upload goes on.
            UploadRefusedError: not the length of that piece, or it cannot be written; the
                upload is removed.
        """
        with self._lock:
            upload = self._find(os.path.realpath(root), upload_id)
            if index != upload.pieces:
                raise UploadStateError(
                    f"index: piece {index} was sent, piece {upload.pieces} is wanted"
                )
            wanted = min(self.piece_bytes, upload.size - upload.received)
            if len(data) != wanted or not wanted:
                self._drop(upload_id)
                raise UploadRefusedError(
                    f"data: piece {index} has {len(data)} bytes, not the {wanted} that the size "
                    "of the file gives it: the upload was removed"
                )
            try:
                upload.file.write(data)
            except OSError as exc:
                self._drop(upload_id)
                raise UploadRefusedError(f"the file cannot be saved: {exc.strerror}") from None
            upload.received += len(data)
            upload.pieces += 1
            self._wait(upload_id, upload)
            return self._status(upload_id, upload)

    def finish(
        self,
        root: str | os.PathLike[str],
        upload_id: str,
        keep: Callable[[str | os.PathLike[str], bytes, str], KeptMap] = keep_data,
    ) -> KeptMap:
        """Read the file that arrived and keep it in the project. The upload ends either way.
        A :meth:`cancel` while it is being read takes the kept file away again, unless the
        project had that file already.

        Raises:
            UploadNotFoundError: no such upload.
            UploadRefusedError: pieces are missing.
            PlaceMapError, OsmError: it is not a map file ORSS reads.
        """
        with self._lock:
            upload = self._find(os.path.realpath(root), upload_id)
            del self._open[upload_id]
            self._finishing[upload_id] = upload
        try:
            had = set(kept_maps(root))
            kept = self._finish(root, upload, keep)
        finally:
            with self._lock:
                del self._finishing[upload_id]
        if upload.cancelled:
            if kept.name not in had:
                map_path(root, kept.name).unlink(missing_ok=True)
            raise UploadNotFoundError("upload_id: the upload was stopped")
        return kept

    def _finish(
        self,
        root: str | os.PathLike[str],
        upload: _Upload,
        keep: Callable[[str | os.PathLike[str], bytes, str], KeptMap],
    ) -> KeptMap:
        if upload.timer is not None:
            upload.timer.cancel()
        with upload.file:
            if upload.received != upload.size:
                raise UploadRefusedError(
                    f"{upload.received} of {upload.size} bytes arrived: the upload was removed"
                )
            upload.file.seek(0)
            data = upload.file.read()
        return keep(root, data, _SHOWN)

    def cancel(self, root: str | os.PathLike[str], upload_id: str) -> None:
        """Remove an upload; one that is not there is no error."""
        with self._lock:
            upload = self._open.get(upload_id) or self._finishing.get(upload_id)
            if upload is None or upload.root != os.path.realpath(root):
                return
            upload.cancelled = True
            self._drop(upload_id)

    def open_count(self) -> int:
        with self._lock:
            return len(self._open)

    def close(self) -> None:
        with self._lock:
            for upload_id in list(self._open):
                self._drop(upload_id)
