"""The picture of a finished run job, sized for showing."""

from __future__ import annotations

import io
import os
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from orss.services.run.output import QUICKLOOK_NAME
from orss.services.specs.files import FileProblem, read_relative_file

__all__ = ["MAX_SIDE_PX", "cells", "final_picture", "job_picture", "reduced_size"]

_MAX_FILE_BYTES = 100 * 1024 * 1024
#: Longest side of a picture, pixels.
MAX_SIDE_PX = 1024


def reduced_size(rows: int, columns: int, side: int) -> tuple[int, int]:
    """``(rows, columns)`` with the longest side at most ``side``."""
    factor = max(1.0, max(rows, columns) / side)
    return max(1, round(rows / factor)), max(1, round(columns / factor))


def cells(size: int, source: int) -> NDArray[np.intp]:
    """For each of ``size`` cells the cell of ``source`` cells over the same length."""
    return ((np.arange(size) + 0.5) * source / size).astype(np.intp)


def final_picture(project: str | os.PathLike[str], output_path: str) -> bytes | None:
    """:func:`job_picture`, reduced as the live preview is (each image pixel into one cell,
    then the mean), so that going from the last live picture to this one does not move edges."""
    try:
        data = read_relative_file(Path(project), f"{output_path}/{QUICKLOOK_NAME}", _MAX_FILE_BYTES)
        with Image.open(io.BytesIO(data), formats=["PNG"]) as image:
            full = np.asarray(image.convert("RGB"))
    except (FileProblem, OSError, ValueError, Image.DecompressionBombError):
        return None
    rows, columns = reduced_size(full.shape[0], full.shape[1], MAX_SIDE_PX)
    # the first image pixel of each cell; the cells of image pixels never go back
    first_row = np.searchsorted(cells(full.shape[0], rows), np.arange(rows))
    first_column = np.searchsorted(cells(full.shape[1], columns), np.arange(columns))
    total = np.add.reduceat(full.astype(np.float64), first_row, axis=0)
    total = np.add.reduceat(total, first_column, axis=1)
    count = np.outer(
        np.diff(first_row, append=full.shape[0]), np.diff(first_column, append=full.shape[1])
    )
    pixels = np.floor(total / count[..., None] + 0.5).astype(np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(pixels, "RGB").save(buffer, "PNG")
    return buffer.getvalue()


def job_picture(project: str | os.PathLike[str], output_path: str) -> bytes | None:
    """``quicklook.png`` of the job whose output is ``output_path`` (relative to the project),
    at most 1024 pixels a side, as PNG; ``None`` if there is none. Links are not followed."""
    try:
        data = read_relative_file(Path(project), f"{output_path}/{QUICKLOOK_NAME}", _MAX_FILE_BYTES)
        with Image.open(io.BytesIO(data), formats=["PNG"]) as image:
            image.thumbnail((MAX_SIDE_PX, MAX_SIDE_PX))
            buffer = io.BytesIO()
            image.save(buffer, "PNG")
    except (FileProblem, OSError, ValueError, Image.DecompressionBombError):
        return None
    return buffer.getvalue()
