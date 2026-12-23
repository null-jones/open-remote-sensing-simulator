"""Read a saved extract, recognising PBF, OSM XML and Overpass JSON by how they start."""

from __future__ import annotations

import io
import os
import stat
from pathlib import Path
from typing import IO

from orss.errors import OsmFileError, OsmFormatError, OsmLimitError
from orss.osm import limits
from orss.osm._build import Builder
from orss.osm._json import parse_json
from orss.osm._pbf import looks_like_pbf, parse_pbf
from orss.osm._xml import parse_xml
from orss.osm.model import OsmExtract

__all__ = ["parse_osm", "read_osm"]

_SNIFF_BYTES = 4096


def _parse(stream: IO[bytes], name: str) -> OsmExtract:
    head = stream.read(_SNIFF_BYTES)
    stream.seek(0)
    if looks_like_pbf(head):
        builder = Builder(name)
        parse_pbf(stream, builder)
        return builder.finish()
    if head.startswith((b"\xff\xfe", b"\xfe\xff")) or b"\0" in head[:4]:
        raise OsmFormatError(f"{name}: the file is UTF-16 or UTF-32; use UTF-8")
    if head.startswith(b"\x1f\x8b") or head.startswith(b"BZh"):
        raise OsmFormatError(f"{name}: the file is compressed; decompress it first")
    first = head.removeprefix(b"\xef\xbb\xbf").lstrip()[:1]
    builder = Builder(name)
    if first == b"<":
        parse_xml(stream, builder)
    elif first == b"{":
        # Ask for the size there is: a read sized by the limit would allocate all of it.
        size = stream.seek(0, os.SEEK_END)
        stream.seek(0)
        data = stream.read(min(size, limits.MAX_FILE_BYTES) + 1)
        if len(data) > limits.MAX_FILE_BYTES:
            raise _too_big(name)
        parse_json(data, builder)
    else:
        found = "is empty" if not head else "is not PBF, OSM XML ('<') or Overpass JSON ('{')"
        raise OsmFormatError(f"{name}: the file {found}")
    return builder.finish()


def _too_big(name: str) -> OsmLimitError:
    return OsmLimitError(
        f"{name}: more than {limits.MAX_FILE_BYTES} bytes (orss.osm.limits.MAX_FILE_BYTES)"
    )


def parse_osm(data: bytes, *, name: str = "<bytes>") -> OsmExtract:
    """Read an extract held in memory. ``name`` is used in error messages.

    Raises:
        OsmFormatError: the data is not a well-formed PBF, OSM XML or Overpass JSON extract.
        OsmLimitError: it is beyond a limit of :mod:`orss.osm.limits`.
        OsmIncompleteError: it is an Overpass reply that reports a runtime error.
    """
    if len(data) > limits.MAX_FILE_BYTES:
        raise _too_big(name)
    return _parse(io.BytesIO(data), name)


def read_osm(path: str | os.PathLike[str]) -> OsmExtract:
    """Read a saved ``.osm.pbf``, ``.osm`` or Overpass ``.json`` file.

    Raises:
        OsmFileError: the file cannot be opened or read, or is not a regular file.
        OsmFormatError, OsmLimitError, OsmIncompleteError: as :func:`parse_osm`.
    """
    file = Path(path)
    name = repr(file.name[:120] or str(file)[:120])  # "." has no name
    try:
        # Non-blocking, so that a FIFO cannot stall the reader before it is refused.
        try:
            fd = os.open(
                file, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
            )
        except ValueError:  # a NUL in the path
            raise OsmFileError(f"{name}: not a usable file name") from None
        try:  # before open(), which would fail on a directory and leave fd open
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode):
                raise OsmFileError(f"{name}: not a regular file")
            if info.st_size > limits.MAX_FILE_BYTES:
                raise _too_big(name)
            stream = open(fd, "rb")  # noqa: PTH123, SIM115 - a descriptor, closed below
        except BaseException:
            os.close(fd)
            raise
        with stream:
            return _parse(stream, name)
    except OSError as exc:
        if file.is_dir():  # Windows refuses to open one at all
            raise OsmFileError(f"{name}: not a regular file") from None
        raise OsmFileError(f"{name}: cannot be read: {exc.strerror or exc}") from None
