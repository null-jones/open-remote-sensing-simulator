"""A small library that may be published (real PNG and glTF files), for the release script and
the published models (WP-2.14k)."""

import hashlib
import io
import json
import struct
from collections.abc import Mapping
from pathlib import Path

import yaml
from PIL import Image, PngImagePlugin
from tests.scene.recipes.fake_library import OTHERS, PLANTS, VEHICLES

LICENCE_URL = "https://creativecommons.org/licenses/by/4.0/"
SOURCE = "https://x.test/m"


def glb(document: Mapping[str, object] | None = None, binary: bytes = b"") -> bytes:
    text = json.dumps({"asset": {"version": "2.0"}, **(document or {})}).encode()
    text += b" " * (-len(text) % 4)
    chunks = struct.pack("<II", len(text), 0x4E4F534A) + text
    if binary:
        binary += b"\0" * (-len(binary) % 4)
        chunks += struct.pack("<II", len(binary), 0x004E4942) + binary
    return struct.pack("<4sII", b"glTF", 2, 12 + len(chunks)) + chunks


def png(side: int = 16, comment: str | None = None) -> bytes:
    out = io.BytesIO()
    info = PngImagePlugin.PngInfo()
    if comment:
        info.add_text("Comment", comment)
    image = Image.new("L", (side, side), 128)
    image.save(out, "PNG", pnginfo=info)
    return out.getvalue()


def add_model(
    root: Path,
    category: str,
    model_id: str,
    size: tuple[float, float, float],
    finest: float | None,
    slots: list[dict[str, object]],
    *,
    mapped: bool = False,
    provenance: Mapping[str, object] | None = None,
) -> Path:
    folder = root / category / model_id
    (folder / "third_party").mkdir(parents=True)
    levels = {}
    for level in ("L0", "L1"):
        data = glb({"extras": {"made": f"{model_id} {level}"}})
        (folder / "third_party" / f"{level.lower()}.glb").write_bytes(data)
        levels[level] = {
            "file": f"third_party/{level.lower()}.glb",
            "sha256": hashlib.sha256(data).hexdigest(),
        }
    slots = [dict(s) for s in slots]
    if mapped:
        (folder / "maps").mkdir()
        data = png(64)
        (folder / "maps" / "shade.png").write_bytes(data)
        slots[0]["detail"] = {
            "kind": "brightness",
            "limit": 0.2,
            "maps": [{"file": "maps/shade.png", "sha256": hashlib.sha256(data).hexdigest()}],
        }
    source: dict[str, object] = {
        "author": "A. Maker",
        "licence": "CC-BY-4.0",
        "licence_url": LICENCE_URL,
        "source_url": SOURCE,
        "title": model_id,
        "kind": "third_party",
    }
    source.update(provenance or {})
    manifest = {
        "schema_version": 1,
        "id": model_id,
        "name": model_id.replace("_", " "),
        "category": category,
        "dimensions_m": dict(zip(("length_m", "width_m", "height_m"), size, strict=True)),
        "levels": levels,
        "slots": slots,
        "provenance": source,
    }
    if finest is not None:
        manifest["finest_pixel_m"] = finest
    (folder / "asset.yaml").write_text(yaml.safe_dump(manifest))
    (folder / "ATTRIBUTION.md").write_text(
        f'# Attribution\n\n"{model_id}" by A. Maker, {SOURCE}\n\n'
        f"Licence: CC-BY-4.0 ({LICENCE_URL})\n"
    )
    (folder / "preview.png").write_bytes(png(8, "preview"))
    return folder


def publishable_library(root: Path) -> Path:
    """The models of :func:`~tests.scene.recipes.fake_library.make_library`, and a building
    with a map."""
    body = {"name": "body", "material_class": "paint.automotive.white",
            "allowed_variants": ["paint.automotive.*"]}  # fmt: skip
    glass = {"name": "windscreen", "material_class": "glass.windscreen"}
    for model_id, (length, width, height, finest) in VEHICLES.items():
        add_model(root, "vehicles", model_id, (length, width, height), finest, [body, glass])
    leaves = [{"name": "leaves", "material_class": "vegetation.leaf_broadleaf"}]
    for model_id, size in PLANTS.items():
        add_model(root, "vegetation", model_id, size, 0.05, leaves)
    frame = [{"name": "frame", "material_class": "metal.galvanised_steel"}]
    for model_id, size in OTHERS.items():
        add_model(root, "infrastructure", model_id, size, None, frame)
    add_model(
        root, "buildings", "office_small", (12.0, 8.0, 6.0), None,
        [{"name": "roof", "material_class": "roof.metal_sheet"}], mapped=True,
    )  # fmt: skip
    return root
