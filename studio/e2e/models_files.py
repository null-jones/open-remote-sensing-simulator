"""A small made-up release of 3D models for the journeys, written into the folder given: the
backend's test library, its meshes boxes of each model's size."""

import importlib.util
import json
import struct
import sys
import tempfile
from collections.abc import Mapping
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tests.scene.recipes import published_fixtures as fixtures  # noqa: E402


def box(size_m: tuple[float, float, float], slots: list[str], extras: object) -> bytes:
    """A closed box standing on the ground, as a binary glTF (y up): its top takes the last
    slot, its sides the first."""
    length, width, height = size_m
    x, z = length / 2, width / 2
    corners = np.array(
        [[sx * x, sy * height, sz * z] for sy in (0, 1) for sz in (-1, 1) for sx in (-1, 1)],
        dtype="<f4",
    )
    sides = [int(i) for i in "013032045051237276026064157173"]
    top = [4, 6, 7, 4, 7, 5]
    parts = [sides + top] if len(slots) == 1 else [sides, top]
    binary = corners.tobytes()
    views = [{"buffer": 0, "byteOffset": 0, "byteLength": len(binary)}]
    accessors: list[Mapping[str, object]] = [
        {
            "bufferView": 0,
            "componentType": 5126,
            "count": len(corners),
            "type": "VEC3",
            "min": corners.min(axis=0).tolist(),
            "max": corners.max(axis=0).tolist(),
        }
    ]
    # Texture coordinates, for the slot with a map: the corners' own places.
    across = np.array([[(i >> 0) & 1, (i >> 1) & 1] for i in range(8)], dtype="<f4")
    views.append({"buffer": 0, "byteOffset": len(binary), "byteLength": len(across.tobytes())})
    binary += across.tobytes()
    accessors.append({"bufferView": 1, "componentType": 5126, "count": 8, "type": "VEC2"})
    primitives = []
    for slot, part in enumerate(parts):
        indices = np.array(part, dtype="<u4").tobytes()
        views.append({"buffer": 0, "byteOffset": len(binary), "byteLength": len(indices)})
        binary += indices
        accessors.append(
            {"bufferView": slot + 2, "componentType": 5125, "count": len(part), "type": "SCALAR"}
        )
        primitives.append(
            {"attributes": {"POSITION": 0, "TEXCOORD_0": 1}, "indices": slot + 2, "material": slot}
        )
    document = {
        "asset": {"version": "2.0"},
        "extras": extras,
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": primitives}],
        "materials": [{"name": name} for name in slots[: len(parts)]],
        "accessors": accessors,
        "bufferViews": views,
        "buffers": [{"byteLength": len(binary)}],
    }
    text = json.dumps(document).encode()
    text += b" " * (-len(text) % 4)
    chunks = struct.pack("<II", len(text), 0x4E4F534A) + text
    chunks += struct.pack("<II", len(binary), 0x004E4942) + binary
    return struct.pack("<4sII", b"glTF", 2, 12 + len(chunks)) + chunks


add_model = fixtures.add_model


def boxed(root, category, model_id, size, finest, slots, **options):  # type: ignore[no-untyped-def]
    names = [str(s["name"]) for s in slots]
    fixtures.glb = lambda extra=None, binary=b"": box(size, names, (extra or {}).get("extras"))
    return add_model(root, category, model_id, size, finest, slots, **options)


fixtures.add_model = boxed

spec = importlib.util.spec_from_file_location("release", ROOT / "scripts/build_models_release.py")
if not spec or not spec.loader:
    raise SystemExit("scripts/build_models_release.py cannot be loaded")
script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(script)

out = Path(sys.argv[1])
with tempfile.TemporaryDirectory() as library:
    _, refused = script.build(
        fixtures.publishable_library(Path(library)),
        out,
        index_out=out.parent / "index.json.gz",
        names=(),
    )
if refused:
    raise SystemExit(f"refused: {refused}")
