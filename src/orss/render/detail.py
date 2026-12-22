"""The maps of mesh slots (``detail`` in a scene document): read, bounded and turned into
:class:`~orss.render.materials.Texture`.

A map is an 8-bit single-channel PNG sampled with the mesh's texture coordinates. It is untrusted
input: its declared size is checked before anything is decompressed, the compressed stream must
hold exactly the pixels declared, and the file must end where the PNG ends.

For the level ``v`` of a texel:

* ``mix``: the area fraction of the second material is ``v / 255``;
* ``brightness`` with limit ``b``: the reflectance is multiplied, at every wavelength, by
  ``min(1 + b (v - 128) / 127, 1 / max R)`` where ``R`` is the slot's spectrum, so that it never
  exceeds 1.

Look-ups are bilinear. Both uses are linear in the looked-up value, so a pixel's mean over its
camera samples converges to the area mean of the pattern without filtered copies of the map.
"""

from __future__ import annotations

import hashlib
import io
import zlib
from collections.abc import Iterable

import numpy as np
from numpy.typing import NDArray

from orss.errors import RenderError
from orss.render.assets import AssetFiles
from orss.render.materials import Texture

__all__ = ["MAX_MAP_SIDE", "MAX_SCENE_TEXELS", "MapFiles", "brightness_texture", "mix_texture"]

MAX_MAP_SIDE = 4096
MAX_SCENE_TEXELS = 256 * 2**20
"""Most texels the distinct maps of one scene may hold together (a byte each in memory)."""
MAX_UV = 1e4
"""Largest texture coordinate (in repeats of the image) a mapped slot may have."""
_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _grey_png(data: bytes) -> NDArray[np.uint8]:
    """The ``(height, width)`` levels of an 8-bit greyscale PNG, refusing anything else."""
    if data[:8] != _SIGNATURE or len(data) < 8 + 25 or data[8:16] != b"\0\0\0\rIHDR":
        raise RenderError("is not a PNG file")
    width = int.from_bytes(data[16:20], "big")
    height = int.from_bytes(data[20:24], "big")
    depth, colour, compression, filtering, interlace = data[24:29]
    if not (1 <= width <= MAX_MAP_SIDE and 1 <= height <= MAX_MAP_SIDE):
        raise RenderError(
            f"declares {width} x {height} pixels; a map has 1 to {MAX_MAP_SIDE} on a side"
        )
    if (depth, colour, compression, filtering, interlace) != (8, 0, 0, 0, 0):
        raise RenderError(
            "must be an 8-bit single-channel (greyscale, no alpha, not interlaced) PNG; save it "
            "as greyscale"
        )
    view = memoryview(data)
    at, compressed, ended = 8, [], False
    while at < len(data):
        length = int.from_bytes(view[at : at + 4], "big")
        stop = at + 12 + length
        if ended or stop > len(data):
            raise RenderError("is cut short, or has data after its end")
        kind = bytes(view[at + 4 : at + 8])
        if zlib.crc32(view[at + 4 : stop - 4]) != int.from_bytes(view[stop - 4 : stop], "big"):
            raise RenderError("is damaged: a chunk fails its checksum")
        if kind == b"IDAT":
            compressed.append(view[at + 8 : stop - 4])
        elif kind == b"IEND":
            ended = True
        elif kind == b"acTL" or (kind != b"IHDR" and not kind[0] & 0x20):
            raise RenderError("must be a single still greyscale picture")
        at = stop
    if not ended:
        raise RenderError("is cut short: it has no end")
    # one filter byte and the row, for each row: nothing more is ever unpacked
    expected = height * (width + 1)
    stream = zlib.decompressobj()
    try:
        unpacked = stream.decompress(b"".join(compressed), expected + 1)
    except zlib.error as exc:
        raise RenderError("is damaged: its pixels cannot be unpacked") from exc
    if len(unpacked) != expected or not stream.eof or stream.unused_data:
        raise RenderError("does not hold exactly the pixels it declares")
    del unpacked
    from PIL import Image

    try:
        with Image.open(io.BytesIO(data), formats=("PNG",)) as picture:
            return np.asarray(picture, np.uint8).copy()
    except Exception as exc:  # decoders of untrusted files fail in many ways
        raise RenderError(f"is not a readable PNG ({type(exc).__name__})") from exc


class MapFiles:
    """The maps a scene names, each decoded once however often it is used."""

    def __init__(self, assets: AssetFiles) -> None:
        self.assets = assets
        self._levels: dict[str, NDArray[np.uint8]] = {}
        self._texels = 0

    def levels(self, path: str, sha256: str) -> NDArray[np.uint8]:
        """The levels of the map at ``path``, whose SHA-256 must be ``sha256``."""
        data = self.assets.read(path)
        found = hashlib.sha256(data).hexdigest()
        if found != sha256:
            raise RenderError(
                f"{path[:120]!r} has SHA-256 {found}, not the {sha256} the document names; use "
                "that file, or put this file's hash in the document"
            )
        if sha256 not in self._levels:
            try:
                levels = _grey_png(data)
            except RenderError as exc:
                raise RenderError(f"{path[:120]!r} {exc}") from exc
            self._texels += levels.size
            if self._texels > MAX_SCENE_TEXELS:
                raise RenderError(
                    f"the scene's maps hold more than {MAX_SCENE_TEXELS} pixels together; use "
                    "smaller maps"
                )
            self._levels[sha256] = levels
        return self._levels[sha256]


def texel_problem(assets: AssetFiles, uses: Iterable[tuple[str, str, str]]) -> str | None:
    """What to say if the scene's maps hold more pixels than are taken, from their headers.

    ``uses`` is ``(model, path, sha256)`` for every map of every object. Each map counts once;
    the models that hold the most are named. A file that cannot be read or is no PNG counts
    nothing here: decoding reports it.
    """
    sizes: dict[str, int] = {}
    models: dict[str, set[str]] = {}
    objects: dict[str, int] = {}
    for model, path, sha256 in uses:
        if sha256 not in sizes:
            try:
                header = assets.read(path)[:24]
            except RenderError:
                header = b""
            if len(header) == 24 and header.startswith(b"\x89PNG\r\n\x1a\n"):
                width, height = int.from_bytes(header[16:20]), int.from_bytes(header[20:24])
                sizes[sha256] = min(width, MAX_MAP_SIDE) * min(height, MAX_MAP_SIDE)
            else:
                sizes[sha256] = 0
        models.setdefault(model, set()).add(sha256)
        objects[model] = objects.get(model, 0) + 1
    total = sum(sizes.values())
    if total <= MAX_SCENE_TEXELS:
        return None
    held = {model: sum(sizes[s] for s in found) for model, found in models.items()}
    most = sorted(held, key=lambda m: (-held[m], m))[:5]
    listed = "; ".join(f"{m} {held[m] / 1e6:.1f} million ({objects[m]} uses)" for m in most)
    return (
        f"the scene's maps hold {total / 1e6:.0f} million pixels together, more than the "
        f"{MAX_SCENE_TEXELS / 1e6:.0f} million taken. Most: {listed}. Give some objects "
        "'detail: none', the scene 'details: none', or write it again with smaller maps (the "
        "recipes' map_max_side)"
    )


_MIX_TABLE = (np.arange(256) / 255.0).astype(np.float32)


def mix_texture(levels: NDArray[np.uint8]) -> Texture:
    """The fraction of the second material, ``v / 255``."""
    return Texture(levels, _MIX_TABLE)


def brightness_factors(limit: float) -> NDArray[np.float64]:
    """``1 + limit (v - 128) / 127`` for the levels 0 to 255, before any cap."""
    return 1.0 + limit * (np.arange(256) - 128) / 127.0


def brightness_texture(levels: NDArray[np.uint8], limit: float, peak: float) -> Texture:
    """The factor on a spectrum whose largest reflectance is ``peak``, capped so that the
    product stays at or below 1."""
    cap = 1.0 / peak if peak > 0 else np.inf
    table = np.minimum(brightness_factors(limit), cap).astype(np.float32)
    return Texture(levels, table)


def covered(uvs: np.ndarray, shape: tuple[int, int]) -> NDArray[np.bool_]:
    """The texels of a ``shape`` = (height, width) map that triangles with the texture
    coordinates ``uvs`` ``(n, 3, 2)`` (v up) lie on, coordinates repeating."""
    from PIL import Image, ImageDraw

    height, width = shape
    canvas = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(canvas)
    triangles = np.stack([uvs[..., 0], 1.0 - uvs[..., 1]], axis=-1)
    triangles = (triangles - np.floor(triangles.min(axis=1, keepdims=True))) * (width, height)
    # many faces of a model lie on the same texels
    for corners in np.unique(triangles.round(3).reshape(-1, 6), axis=0):
        for dx in (0, -width):
            for dy in (0, -height):
                points = [(corners[i] + dx, corners[i + 1] + dy) for i in (0, 2, 4)]
                draw.polygon(points, fill=255, outline=255)
    return np.asarray(canvas) > 0
