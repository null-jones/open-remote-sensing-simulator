"""A small asset library with made-up files, so that no test needs the real one."""

import hashlib
from pathlib import Path

import yaml

VEHICLES = {
    "hatchback_compact": (4.1, 1.8, 1.45, 0.1),
    "hatchback_supermini": (4.0, 1.9, 1.5, 0.05),
    "saloon_compact": (4.6, 1.8, 1.55, None),
    "suv_compact": (4.3, 1.9, 1.5, 0.05),
    "van_full_size": (5.3, 2.4, 2.0, 0.05),
    "pickup_dual_rear_wheel": (5.8, 2.15, 1.8, 0.05),
}
PLANTS = {"broadleaf_tree_island": (4.7, 4.8, 5.0), "shrub_searsia": (1.8, 1.9, 2.3)}
OTHERS = {"street_lamp_post": (0.4, 0.4, 6.0), "bench_park": (1.8, 0.6, 0.8)}


def add_asset(
    root: Path,
    category: str,
    asset_id: str,
    size: tuple[float, float, float],
    finest: float | None,
    slots: list[dict[str, object]],
) -> None:
    folder = root / category / asset_id
    (folder / "third_party").mkdir(parents=True)
    levels = {}
    for level in ("L0", "L1"):
        data = f"{asset_id} {level} geometry".encode()
        (folder / "third_party" / f"{level.lower()}.glb").write_bytes(data)
        levels[level] = {
            "file": f"third_party/{level.lower()}.glb",
            "sha256": hashlib.sha256(data).hexdigest(),
        }
    manifest = {
        "schema_version": 1,
        "id": asset_id,
        "category": category,
        "dimensions_m": dict(zip(("length_m", "width_m", "height_m"), size, strict=True)),
        "levels": levels,
        "slots": slots,
        "provenance": {
            "author": "A. Maker",
            "licence": "CC-BY-4.0",
            "source_url": "https://x.test/m",
        },
    }
    if finest is not None:
        manifest["finest_pixel_m"] = finest
    (folder / "asset.yaml").write_text(yaml.safe_dump(manifest), newline="\n")
    (folder / "ATTRIBUTION.md").write_text(f"{asset_id} by A. Maker, CC-BY-4.0\n", newline="\n")


def make_library(root: Path) -> Path:
    body = {"name": "body", "material_class": "paint.automotive.white",
            "allowed_variants": ["paint.automotive.*"]}  # fmt: skip
    glass = {"name": "windscreen", "material_class": "glass.windscreen"}
    trim = {"name": "trim", "material_class": "paint.automotive.black"}
    side = {"name": "windows", "material_class": "glass.window"}
    for asset_id, (length, width, height, finest) in VEHICLES.items():
        add_asset(
            root, "vehicles", asset_id, (length, width, height), finest, [body, glass, side, trim]
        )
    leaves = [{"name": "leaves", "material_class": "vegetation.leaf_broadleaf"},
              {"name": "bark", "material_class": "vegetation.bark"}]  # fmt: skip
    for asset_id, size in PLANTS.items():
        add_asset(root, "vegetation", asset_id, size, 0.05, leaves)
    for asset_id, size in OTHERS.items():
        add_asset(root, "infrastructure", asset_id, size, None,
                  [{"name": "frame", "material_class": "metal.galvanised_steel"}])  # fmt: skip
    return root
