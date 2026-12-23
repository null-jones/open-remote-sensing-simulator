"""What the review of the asset recipes found, each with the mistake it guards against."""

import functools
import importlib
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest
import yaml
from tests.scene.recipes.fake_library import add_asset, make_library
from typer.testing import CliRunner

from orss.cli.main import build_app
from orss.errors import AssetLibraryError, OrssError
from orss.scene.recipes import assets as asset_module
from orss.scene.recipes import car_park, lawn
from orss.scene.recipes.assets import AssetLibrary, install_assets
from orss.services.projects import create_project
from orss.services.recipes import recipe_document, save_recipe

PARKING = importlib.import_module("orss.scene.recipes._parking")
SLOT = [{"name": "body", "material_class": "metal"}]


@pytest.fixture
def root(tmp_path: Path) -> Path:
    return make_library(tmp_path / "lib")


@pytest.fixture
def library(root: Path) -> AssetLibrary:
    return AssetLibrary.open([root])


def asset_of(entry: dict[str, Any]) -> str:
    return str(entry["geometry"]["path"].split("/")[2].partition(".")[0])


def of(document: dict[str, Any], label: str) -> list[dict[str, Any]]:
    return [o for o in document["objects"].values() if o["semantic_class"] == label]


def edit(root: Path, asset: str, change: dict[str, Any], category: str = "vehicles") -> None:
    path = root / category / asset / "asset.yaml"
    manifest = yaml.safe_load(path.read_text())
    manifest.update(change)
    path.write_text(yaml.safe_dump(manifest))


def test_names_match_whole_words_of_the_right_category(library: AssetLibrary) -> None:
    for document in (car_park(library, bays=60), lawn(library)):
        assert {asset_of(o) for o in of(document, "tree")} == {"broadleaf_tree_island"}
    assert {asset_of(o) for o in of(car_park(library, bays=60), "pole")} == {"street_lamp_post"}


@pytest.mark.parametrize("recipe", [car_park, lawn])
def test_same_seed_same_document_with_a_library(library: AssetLibrary, recipe: Any) -> None:
    assert recipe(library, seed=4) == recipe(library, seed=4)
    assert recipe(library, seed=4) != recipe(library, seed=5)


def test_placement_of_models(library: AssetLibrary) -> None:
    document = car_park(library, bays=80, seed=3)
    for car in of(document, "vehicle"):
        heading = car["transform"]["rotation_deg"][2]
        assert min(abs((heading - axis + 180) % 360 - 180) for axis in (90, 270)) <= 4.001
        assert car["transform"]["translation_m"][2] == 0.0
    plants = of(document, "tree") + of(document, "shrub")
    assert any(p["transform"].get("scale", [1.0])[0] < 0.99 for p in plants)
    assert {o["transform"]["translation_m"][2] for o in of(document, "shrub")} == {0.12}
    windows = {car["slots"]["windows"] for car in of(document, "vehicle")}
    assert windows == {"illustrative_glass"}


def test_crowns_stay_out_of_the_building_and_each_other(library: AssetLibrary) -> None:
    radius_m = 0.5 * (4.7**2 + 4.8**2) ** 0.5
    for seed in range(40):
        document = car_park(library, bays=40, seed=seed)
        building = document["objects"]["building"]
        x0, y0 = (
            building["transform"]["translation_m"][i] - building["geometry"]["size_m"][i] / 2
            for i in (0, 1)
        )
        x1 = x0 + building["geometry"]["size_m"][0]
        for tree in of(document, "tree"):
            x, y, _ = tree["transform"]["translation_m"]
            crown = radius_m * tree["transform"].get("scale", [1.0])[0]
            y1 = y0 + building["geometry"]["size_m"][1]
            apart = ((x - min(max(x, x0), x1)) ** 2 + (y - min(max(y, y0), y1)) ** 2) ** 0.5
            assert apart > crown - 0.01, (seed, x, y)
        crowns = [
            (*t["transform"]["translation_m"][:2], radius_m * t["transform"].get("scale", [1])[0])
            for t in of(lawn(library, seed=seed), "tree")
        ]
        for i, (x, y, r) in enumerate(crowns):
            assert y + r <= 15.01
            assert all((x - a) ** 2 + (y - b) ** 2 > (r + q) ** 2 for a, b, q in crowns[:i])


def test_each_standard_has_its_own_mix_and_paints(
    library: AssetLibrary, monkeypatch: pytest.MonkeyPatch
) -> None:
    rare = dict.fromkeys(PARKING.VEHICLE_WORDS, 0.001)
    mixes = {
        "uk": {**rare, "hatchback": 0.9, "suv": 0.1},
        "us": {**rare, "hatchback": 0.1, "suv": 0.9},
    }
    # in place: the recipes hold the same tables
    for standard, paint in (("uk", "car_red"), ("us", "car_blue")):
        monkeypatch.setitem(PARKING.FLEET_MIX, standard, mixes[standard])
        monkeypatch.setitem(PARKING.FLEET_PAINTS, standard, ((paint, 1.0),))
    monkeypatch.setattr(PARKING, "MODEL_CAP", 1.0)
    for standard, paint, most, least in (
        ("uk", "red", "hatchback", "suv"),
        ("us", "blue", "suv", "hatchback"),
    ):
        cars = of(car_park(library, bays=100, standard=standard), "vehicle")
        assert {c["slots"]["body"] for c in cars} == {f"illustrative_car_{paint}"}
        ids = [asset_of(c) for c in cars]
        assert sum(most in i for i in ids) > 3 * sum(least in i for i in ids)


def test_the_published_shares_add_up() -> None:
    for paints in PARKING.FLEET_PAINTS.values():
        assert sum(share for _, share in paints) == pytest.approx(1.0)
    assert dict(PARKING.FLEET_PAINTS["us"])["car_grey"] == 0.21


def test_the_description_says_when_the_mix_cannot_be_met(library: AssetLibrary) -> None:
    few = car_park(library, pixel_m=0.04, standard="us")["metadata"]["description"]
    assert "cannot give the stated mix of kinds" in few


def test_pixel_limits(library: AssetLibrary) -> None:
    compact = library.assets["hatchback_compact"]  # finest 0.1 m
    assert compact.suits(0.075)
    assert not compact.suits(0.074)
    assert compact.level_for(0.15) == "L1"
    assert compact.level_for(0.16) == "L0"
    plants = [a for a in library.assets.values() if a.category == "vegetation"]
    assert plants
    assert all(a.level_for(px) == "L1" for a in plants for px in (0.05, 0.3, 10))
    fine = car_park(library, pixel_m=0.03)
    assert all(o["geometry"]["type"] != "mesh" for o in of(fine, "tree"))  # plants: 0.05 m


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"provenance": {"author": "A"}}, "provenance.licence"),
        ({"provenance": {"licence": "CC-BY-NC-ND-4.0"}}, "not accepted"),
        ({"provenance": {"licence": "All rights reserved"}}, "not accepted"),
        ({"provenance": None}, "provenance"),
        ({"schema_version": 99}, "schema_version"),
        ({"dimensions_m": {"length_m": 0, "width_m": 1, "height_m": 1}}, "dimensions_m.length_m"),
        ({"dimensions_m": {"length_m": 4, "width_m": -1, "height_m": 1}}, "dimensions_m.width_m"),
        ({"dimensions_m": {"length_m": 4, "width_m": 1, "height_m": float("nan")}}, "height_m"),
        ({"finest_pixel_m": float("nan")}, "finest_pixel_m"),
        ({"slots": []}, "slots"),
        ({"slots": [{"name": "../x", "material_class": "metal"}]}, "slots.0.name"),
        ({"slots": [{"name": "a", "material_class": "paint.automotive.orange"}]}, "orange"),
        ({"slots": [{"name": "a", "material_class": "m", "allowed_variants": 3}]}, "variants"),
        ({"levels": ["a"]}, "levels"),
        ({"levels": {"L0": {"file": "x", "sha256": "1"}}}, "sha256"),
        ({"id": "other"}, "id"),
        ({"category": "vegetation"}, "category"),
    ],
)
def test_a_wrong_manifest_names_the_asset_and_field(
    root: Path, change: dict[str, Any], message: str
) -> None:
    edit(root, "saloon_compact", change)
    with pytest.raises(AssetLibraryError, match=f"saloon_compact.*{message}"):
        AssetLibrary.open([root])


@pytest.mark.parametrize(
    "text",
    ["a: " + "[" * 100_000, "a: &x [1]\nb: *x\n", "a: [", "- 1\n", "#" * 300_000],
)
def test_hostile_yaml_is_refused(root: Path, text: str) -> None:
    (root / "vehicles" / "saloon_compact" / "asset.yaml").write_text(text)
    with pytest.raises(AssetLibraryError, match="saloon_compact"):
        AssetLibrary.open([root])


def test_attribution_and_credit(root: Path) -> None:
    edit(root, "saloon_compact", {"provenance": {"author": "Jane", "licence": "cc0-1.0"}})
    reference = AssetLibrary.open([root]).assets["saloon_compact"].reference()
    assert reference == "Asset saloon_compact: Jane, CC0-1.0"
    (root / "vehicles" / "saloon_compact" / "ATTRIBUTION.md").unlink()
    with pytest.raises(AssetLibraryError, match=r"saloon_compact.*ATTRIBUTION\.md"):
        AssetLibrary.open([root])


def test_links_and_dots_in_the_library_are_not_followed(tmp_path: Path) -> None:
    root = tmp_path / "lib"
    add_asset(root, "vehicles", "one", (4, 1.8, 1.5), None, SLOT)
    manifest = root / "vehicles" / "one" / "asset.yaml"
    loaded = yaml.safe_load(manifest.read_text())
    add_asset(root, "vehicles", "two", (4, 1.8, 1.5), None, SLOT)
    for level in loaded["levels"].values():
        level["file"] = "../two/" + level["file"]
    manifest.write_text(yaml.safe_dump(loaded))
    assert set(AssetLibrary.open([root]).assets) == {"two"}
    kept = tmp_path / "kept.yaml"
    manifest.replace(kept)
    manifest.symlink_to(kept)
    with pytest.raises(AssetLibraryError, match="link"):
        AssetLibrary.open([root])


def test_the_file_size_limit(
    library: AssetLibrary, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    built = recipe_document("car_park", {"bays": 8}, library)
    monkeypatch.setattr(asset_module, "MAX_ASSET_FILE_BYTES", 4)
    with pytest.raises(AssetLibraryError, match="larger than"):
        install_assets(built.document, library, tmp_path / "scene")


def test_two_installs_at_once_both_succeed(library: AssetLibrary, tmp_path: Path) -> None:
    built = recipe_document("car_park", {"bays": 30}, library)
    for turn in range(5):
        target = tmp_path / f"scene{turn}"
        install = functools.partial(install_assets, built.document, library, target)
        with ThreadPoolExecutor(4) as pool:
            jobs = [pool.submit(install) for _ in range(4)]
            done = [name for job in jobs for name in job.result()]
        files = [p for p in target.rglob("*") if p.is_file()]
        assert sorted(done) == sorted(p.relative_to(target).as_posix() for p in files)


@pytest.mark.parametrize("links", [True, False])
def test_a_failed_write_leaves_nothing_behind(
    library: AssetLibrary, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, links: bool
) -> None:
    built = recipe_document("car_park", {"bays": 8}, library)

    def full(*_: object) -> None:
        raise OSError(28, "No space left on device")

    def no_links(*_: object) -> None:
        raise OSError(95, "not supported")

    monkeypatch.setattr("os.link", full if links else no_links)
    if links:  # without hard links the file is renamed into place, and that fails too
        monkeypatch.setattr("orss._os.replace", full)
        with pytest.raises(AssetLibraryError, match="No space"):
            install_assets(built.document, library, tmp_path / "scene")
        assert not [p for p in (tmp_path / "scene").rglob("*") if p.is_file()]
    else:
        assert install_assets(built.document, library, tmp_path / "scene")


def test_an_updated_library_works_beside_the_older_files(root: Path, tmp_path: Path) -> None:
    project = tmp_path / "p"
    create_project(project, "P")
    save_recipe(project, "one", "lawn", library=AssetLibrary.open([root]))
    for folder in root.glob("*/*"):
        (folder / "ATTRIBUTION.md").write_text("a new attribution")
    save_recipe(project, "two", "lawn", library=AssetLibrary.open([root]))
    assert len(list(project.rglob("assets/vegetation/*"))) == 2


@pytest.mark.parametrize(
    "call",
    [
        {"name": "main", "parameters": {"seed": 3}},  # exists: no base revision
        {"name": "../x", "parameters": {}},
        {"name": "main", "parameters": {"seed": 3}, "base_revision": 99},
        {"name": "new", "parameters": {}, "dry_run": True},
    ],
)
def test_nothing_is_copied_for_a_save_that_does_not_happen(
    library: AssetLibrary, tmp_path: Path, call: dict[str, Any]
) -> None:
    project = tmp_path / "p"
    create_project(project, "P")
    save_recipe(project, "main", "lawn")
    try:
        saved = save_recipe(
            project,
            call["name"],
            "lawn",
            call["parameters"],
            base_revision=call.get("base_revision"),
            dry_run=call.get("dry_run", False),
            library=library,
        )
        assert not saved.created
    except OrssError:
        pass
    assert not list(tmp_path.rglob("*.glb")) or list(tmp_path.rglob("*.glb")) == list(
        (tmp_path / "lib").rglob("*.glb")
    )
    assert not list(project.rglob("*.glb"))


def test_a_linked_scenes_folder_is_not_written_through(
    library: AssetLibrary, tmp_path: Path
) -> None:
    project = tmp_path / "p"
    create_project(project, "P")
    outside = tmp_path / "outside"
    outside.mkdir()
    scenes = project / "documents" / "scenes"
    if scenes.exists():
        shutil.rmtree(scenes)
    scenes.parent.mkdir(exist_ok=True)
    scenes.symlink_to(outside)
    with pytest.raises(OrssError):
        save_recipe(project, "main", "lawn", library=library)
    assert not list(outside.rglob("*.glb"))


def test_cli_uses_the_named_library_and_copies(root: Path, tmp_path: Path) -> None:
    out = tmp_path / "not" / "there" / "park.yaml"
    args = ["scene", "new", "car-park", "--bays", "8", "--assets", str(root), "--out", str(out)]
    done = CliRunner().invoke(build_app(), args)
    assert done.exit_code == 0, done.output
    assert "path: assets/vehicles/" in out.read_text()
    assert list(out.parent.glob("assets/vehicles/*/*.glb"))
    plain = tmp_path / "also" / "missing" / "park.yaml"
    again = CliRunner().invoke(build_app(), ["scene", "new", "car-park", "--out", str(plain)])
    assert again.exit_code == 0, again.output
    (out.parent / "blocked").write_text("a file")
    blocked = out.parent / "blocked" / "park.yaml"
    failed = CliRunner().invoke(build_app(), [*args[:-1], str(blocked)])
    assert failed.exit_code == 2
    assert "choose another --out" not in failed.output


@pytest.mark.parametrize(
    ("provenance", "accepted"),
    [
        ({"author": "", "source_url": "https://x.test/m"}, False),
        ({"author": "", "source_url": "https://x.test/m", "kind": "generated"}, False),
        ({"kind": "third_party"}, False),
        ({}, False),
        ({"author": "  ", "kind": "third_party"}, False),
        ({"kind": "generated"}, True),
    ],
)
def test_only_our_own_models_may_have_no_author(
    root: Path, provenance: dict[str, str], accepted: bool
) -> None:
    edit(root, "saloon_compact", {"provenance": {"licence": "CC-BY-4.0", **provenance}})
    if accepted:
        reference = AssetLibrary.open([root]).assets["saloon_compact"].reference()
        assert "made for Open Remote Sensing Assets" in reference
    else:
        with pytest.raises(AssetLibraryError, match=r"saloon_compact.*provenance\.author"):
            AssetLibrary.open([root])
