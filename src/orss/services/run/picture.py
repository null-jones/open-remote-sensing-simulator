"""The picture of a finished run job, sized for showing."""

from __future__ import annotations

import io
import os
from pathlib import Path

from PIL import Image

from orss.services.run.output import QUICKLOOK_NAME
from orss.services.specs.files import FileProblem, read_relative_file

__all__ = ["job_picture"]

_MAX_FILE_BYTES = 100 * 1024 * 1024
_MAX_SIDE_PX = 1024


def job_picture(project: str | os.PathLike[str], output_path: str) -> bytes | None:
    """``quicklook.png`` of the job whose output is ``output_path`` (relative to the project),
    at most 1024 pixels a side, as PNG; ``None`` if there is none. Links are not followed."""
    try:
        data = read_relative_file(Path(project), f"{output_path}/{QUICKLOOK_NAME}", _MAX_FILE_BYTES)
        with Image.open(io.BytesIO(data), formats=["PNG"]) as image:
            image.thumbnail((_MAX_SIDE_PX, _MAX_SIDE_PX))
            buffer = io.BytesIO()
            image.save(buffer, "PNG")
    except (FileProblem, OSError, ValueError, Image.DecompressionBombError):
        return None
    return buffer.getvalue()
