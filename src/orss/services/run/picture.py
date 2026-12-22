"""The picture of a finished run job, sized for showing."""

from __future__ import annotations

import io
import os
import stat
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from orss.services.run.output import QUICKLOOK_NAME
from orss.services.specs.files import FileProblem, read_relative_file

__all__ = [
    "MAX_SIDE_PX",
    "VERSION_KEY",
    "cells",
    "job_picture",
    "picture_identity",
    "picture_version",
    "reduced_size",
]

_MAX_FILE_BYTES = 100 * 1024 * 1024
#: Rows of the picture made at a time.
_STRIP_ROWS = 64
#: Text chunk of a live picture that holds its number.
VERSION_KEY = "orss-version"
#: Longest side of a picture, pixels.
MAX_SIDE_PX = 1024


def reduced_size(rows: int, columns: int, side: int) -> tuple[int, int]:
    """``(rows, columns)`` with the longest side at most ``side``."""
    factor = max(1.0, max(rows, columns) / side)
    return max(1, round(rows / factor)), max(1, round(columns / factor))


def cells(size: int, source: int) -> NDArray[np.intp]:
    """For each of ``size`` cells the cell of ``source`` cells over the same length."""
    return ((np.arange(size) + 0.5) * source / size).astype(np.intp)


def job_picture(project: str | os.PathLike[str], output_path: str) -> bytes | None:
    """``quicklook.png`` of the job whose output is ``output_path`` (relative to the project),
    at most :data:`MAX_SIDE_PX` a side, as PNG; ``None`` if there is none. Links are not
    followed.

    Reduced as the live preview is (each image pixel into one cell, then the mean), so that
    going from the last live picture to this one does not move edges. Summed in strips: beyond
    the decoded image it needs little memory."""
    try:
        data = read_relative_file(Path(project), f"{output_path}/{QUICKLOOK_NAME}", _MAX_FILE_BYTES)
        with Image.open(io.BytesIO(data), formats=["PNG"]) as image:
            pixels = _reduced(image.convert("RGB"))
    except (FileProblem, OSError, ValueError, Image.DecompressionBombError):
        return None
    buffer = io.BytesIO()
    Image.fromarray(pixels, "RGB").save(buffer, "PNG")
    return buffer.getvalue()


def _reduced(image: Image.Image) -> NDArray[np.uint8]:
    rows, columns = reduced_size(image.height, image.width, MAX_SIDE_PX)
    # the first image pixel of each cell, and one past the last
    first_row = np.searchsorted(cells(image.height, rows), np.arange(rows + 1))
    first_column = np.searchsorted(cells(image.width, columns), np.arange(columns + 1))
    wide = np.diff(first_column)
    out = np.empty((rows, columns, 3), dtype=np.uint8)
    for top in range(0, rows, _STRIP_ROWS):
        edges = first_row[top : top + _STRIP_ROWS + 1]
        box = (0, int(edges[0]), image.width, int(edges[-1]))
        strip = np.asarray(image.crop(box), dtype=np.uint32)
        total = np.add.reduceat(strip, edges[:-1] - edges[0], axis=0)
        total = np.add.reduceat(total, first_column[:-1], axis=1)
        count = np.outer(np.diff(edges), wide)[..., None]
        out[top : top + len(edges) - 1] = (total + count // 2) // count
    return out


def picture_identity(project: str | os.PathLike[str], output_path: str) -> str | None:
    """Something that changes when :func:`job_picture` would, without reading the picture;
    ``None`` if there is none. Links are not followed."""
    root = Path(project)
    path = root / output_path / QUICKLOOK_NAME
    try:
        found = os.lstat(path)
        inside = path.resolve().is_relative_to(root.resolve())
    except (OSError, ValueError, RuntimeError):
        return None
    if not (stat.S_ISREG(found.st_mode) and inside and found.st_size <= _MAX_FILE_BYTES):
        return None
    return f"{found.st_size}:{found.st_mtime_ns}:{found.st_ino}"


def picture_version(png: bytes) -> str | None:
    """The number a live picture carries (:data:`VERSION_KEY`); ``None`` if it has none."""
    try:
        with Image.open(io.BytesIO(png), formats=["PNG"]) as image:
            found = image.info.get(VERSION_KEY)
    except (OSError, ValueError, Image.DecompressionBombError):
        return None
    return found if isinstance(found, str) and found.isdecimal() else None
