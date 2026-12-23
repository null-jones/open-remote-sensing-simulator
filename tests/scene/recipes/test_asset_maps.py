"""Library assets carry their surface maps into the scene's ``details``."""

import hashlib
import io
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from tests.scene.recipes.fake_library import add_asset, make_library
from tests.scene.recipes.helpers import spec_of

from orss.errors import AssetLibraryError, InvalidRecipeParameterError
from orss.scene.recipes import car_park
from orss.scene.recipes.assets import AssetLibrary, install_assets


def map_entry(root: Path, asset: str, name: str, side: int = 64) -> dict[str, str]:
    values = np.tile(np.arange(side, dtype=np.uint8) * (255 // side), (side, 1))
    out = io.BytesIO()
    Image.fromarray(values, "L").save(out, "PNG")
    folder = root / asset / "third_party" / "maps"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_bytes(out.getvalue())
    return {
        "file": f"third_party/maps/{name}",
        "sha256": hashlib.sha256(out.getvalue()).hexdigest(),
    }


@pytest.fixture
def library(tmp_path: Path) -> AssetLibrary:
    """The fake library and a building with a wall of two maps, a roof and a mapped leaf."""
    root = make_library(tmp_path / "lib")
    buildings = root / "buildings"
    add_asset(root, "buildings", "block_brick", (18.0, 12.0, 9.0), 0.1, [])
    manifest = buildings / "block_brick" / "asset.yaml"
    wall = {
        "name": "wall",
        "material_class": "wall.brick",
        "detail": {
            "kind": "mix",
            "mix_class": "glass.window",
            "maps": [map_entry(buildings, "block_brick", "wall.png")],
            "brightness": {
                "limit": 0.3,
                "maps": [map_entry(buildings, "block_brick", "wall_brightness.png")],
            },
        },
    }
    roof = {
        "name": "roof",
        "material_class": "roof.bitumen_membrane",
        "detail": {
            "kind": "brightness",
            "limit": 0.2,
            "maps": [map_entry(buildings, "block_brick", "roof.png")],
        },
    }
    leaf = {
        "name": "ivy",
        "material_class": "vegetation.leaf_broadleaf",
        "detail": {
            "kind": "brightness",
            "limit": 0.2,
            "maps": [map_entry(buildings, "block_brick", "ivy.png")],
        },
    }
    import yaml

    loaded = yaml.safe_load(manifest.read_text())
    loaded["slots"] = [wall, roof, leaf]
    manifest.write_text(yaml.safe_dump(loaded))
    return AssetLibrary.open([root])


def test_one_set_for_each_model_and_the_building_names_it(library: AssetLibrary) -> None:
    document = car_park(library, bays=20, seed=1)
    building = document["objects"]["building"]
    assert building["detail"] == "block_brick"
    assert not [name for name in document["objects"] if name.startswith("roof_unit")]
    found = document["details"]["block_brick"]
    assert sorted(found) == ["roof", "wall"]  # leaves are never mapped
    assert found["wall"]["mix"]["material"] == "illustrative_glass"
    assert found["wall"]["brightness"]["max_change"] == 0.3
    assert found["wall"]["brightness"]["map"]["path"].endswith("/maps/wall_brightness.png")
    assert found["roof"] == {
        "brightness": {"max_change": 0.2, "map": found["roof"]["brightness"]["map"]}
    }
    spec_of(document)


@pytest.mark.parametrize("side", [None, 16])
def test_the_maps_are_copied_as_the_document_names_them(
    library: AssetLibrary, tmp_path: Path, side: int | None
) -> None:
    document = car_park(library, bays=20, seed=1, map_max_side=side)
    written = install_assets(document, library, tmp_path / "out")
    for entry in document["details"]["block_brick"].values():
        for key in ("mix", "brightness"):
            if key not in entry:
                continue
            path = entry[key]["map"]["path"]
            assert path in written
            data = (tmp_path / "out" / path).read_bytes()
            assert hashlib.sha256(data).hexdigest() == entry[key]["map"]["sha256"]
            with Image.open(io.BytesIO(data)) as image:
                assert image.size == ((64, 64) if side is None else (16, 16))
            assert path.endswith(".16.png") == (side == 16)
    assert not [p for p in written if p.endswith("ivy.png")]


def test_maps_and_the_library_building_can_be_left_out(library: AssetLibrary) -> None:
    plain = car_park(library, bays=20, seed=1, maps=False)
    assert "details" not in plain
    assert "detail" not in plain["objects"]["building"]
    box = car_park(library, bays=20, seed=1, building="box")
    assert box["objects"]["building"]["geometry"]["type"] == "box"
    with pytest.raises(InvalidRecipeParameterError, match="building"):
        car_park(library, bays=20, building="hatchback_compact")


def test_a_map_that_changed_since_the_manifest_is_refused(
    library: AssetLibrary, tmp_path: Path
) -> None:
    (
        tmp_path / "lib" / "buildings" / "block_brick" / "third_party" / "maps" / "roof.png"
    ).write_bytes(b"changed")
    with pytest.raises(AssetLibraryError, match="does not match the SHA-256"):
        car_park(library, bays=20, seed=1)


def test_the_finest_pixel_with_maps_counts_only_when_the_maps_are_drawn(
    library: AssetLibrary,
) -> None:
    building = library.assets["block_brick"]
    manifest = library.drawn(False).assets["block_brick"]
    assert manifest is building
    fine = AssetLibrary({"block_brick": replace(building, finest_pixel_m=0.3)})
    assert fine.drawn(True).get("block_brick", 0.1) is None
    fine = AssetLibrary(
        {"block_brick": replace(building, finest_pixel_m=0.3, finest_pixel_maps_m=0.1)}
    )
    assert fine.drawn(True).get("block_brick", 0.1) is not None
    assert fine.drawn(False).get("block_brick", 0.1) is None
    document = car_park(fine, bays=20, seed=1, pixel_m=0.1, building="block_brick")
    assert "block_brick" in document["objects"]["building"]["detail"]
    with pytest.raises(InvalidRecipeParameterError):
        car_park(fine, bays=20, seed=1, pixel_m=0.1, building="block_brick", maps=False)


def test_the_manifest_gives_the_finest_pixel_with_maps(tmp_path: Path) -> None:
    root = make_library(tmp_path / "lib")
    add_asset(
        root,
        "buildings",
        "hut",
        (6.0, 4.0, 3.0),
        0.3,
        [{"name": "w", "material_class": "wall.brick"}],
    )
    manifest = root / "buildings" / "hut" / "asset.yaml"
    manifest.write_text(manifest.read_text() + "finest_pixel_maps_m: 0.1\n")
    assert AssetLibrary.open([root]).assets["hut"].finest_pixel_maps_m == 0.1


def test_a_missing_map_file_is_refused_and_not_silently_left_out(library: AssetLibrary) -> None:
    block = library.assets["block_brick"]
    broken = AssetLibrary({"block_brick": replace(block, missing_maps=("third_party/maps/w.png",))})
    with pytest.raises(InvalidRecipeParameterError, match=r"w\.png.*orss-assets import"):
        car_park(broken, bays=20, seed=1, building="block_brick")
    car_park(broken, bays=20, seed=1, building="block_brick", maps=False)


def test_the_library_notes_the_map_files_that_are_not_there(tmp_path: Path) -> None:
    root = make_library(tmp_path / "lib")
    add_asset(root, "buildings", "hut", (6.0, 4.0, 3.0), 0.3, [{
        "name": "w", "material_class": "wall.brick",
        "detail": {"kind": "brightness", "limit": 0.2,
                   "maps": [{"file": "third_party/maps/gone.png", "sha256": "0" * 64}]},
    }])  # fmt: skip
    hut = AssetLibrary.open([root]).assets["hut"]
    assert hut.missing_maps == ("third_party/maps/gone.png",)


def test_a_map_scaled_down_keeps_its_mean(library: AssetLibrary) -> None:
    block = library.assets["block_brick"]
    wall = next(s for s in block.slots if s.name == "wall")
    assert wall.maps is not None
    assert wall.maps.mix is not None
    # every fourth column is white: taking the nearest texel would give 0 or 255 alone
    values = np.zeros((64, 64), np.uint8)
    values[:, ::4] = 252
    out = io.BytesIO()
    Image.fromarray(values, "L").save(out, "PNG")
    wall.maps.mix.path.write_bytes(out.getvalue())
    chosen = replace(wall.maps.mix, sha256=hashlib.sha256(out.getvalue()).hexdigest())
    data, name = block.map_bytes(chosen, 16)
    assert name.endswith(".16.png")
    scaled = np.asarray(Image.open(io.BytesIO(data)), float)
    assert scaled.shape == (16, 16)
    assert scaled.mean() == pytest.approx(63.0, abs=0.6)


def test_maps_scaled_down_are_not_judged_by_the_rating_of_the_full_maps(
    library: AssetLibrary,
) -> None:
    """The maps are 64 pixels: at 64 nothing changes, at 32 the shape's own limit holds."""
    building = library.assets["block_brick"]
    rated = AssetLibrary(
        {"block_brick": replace(building, finest_pixel_m=0.3, finest_pixel_maps_m=0.1)}
    )
    assert rated.drawn(True, 64).assets["block_brick"].finest_pixel_m == 0.1
    assert rated.drawn(True, 32).assets["block_brick"].finest_pixel_m == 0.3


def test_with_glossy_the_windows_a_map_draws_stay_matte(library: AssetLibrary) -> None:
    """A map cannot mix in glass, so ``glossy`` must not make a mapped building unrenderable."""
    document = car_park(library, bays=20, seed=1, glossy=True)
    material = document["details"]["block_brick"]["wall"]["mix"]["material"]
    assert "reflectance" in document["materials"][material]
    spec_of(document)
