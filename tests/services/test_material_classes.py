"""WP-2.13i: a material class that does not exist is an error, with a pack or without one."""

import re
from pathlib import Path

import numpy as np
import pytest
from tests.materials.viewkit import Spec, make_pack
from tests.scene.recipes.fake_library import make_library
from typer.testing import CliRunner

from orss.cli.main import app
from orss.core import SpectralGrid
from orss.errors import InvalidRecipeParameterError, SpecValidationError
from orss.materials.taxonomy import load_taxonomy
from orss.scene.catalog import MaterialCatalog
from orss.services.material_classes import class_catalog
from orss.services.recipes import asset_library, recipe_document
from orss.services.run.plan import load_run
from orss.services.specs.documents import check_data

REPO = Path(__file__).parents[2]
FLAT_SITE = (REPO / "examples" / "scenes" / "flat_site.yaml").read_text("utf-8")
RUN = (REPO / "examples" / "flat_site_sentinel2.run.yaml").read_text("utf-8")
GRASS = re.compile(r"  grass:\n.*?(?=  grey_05:)", re.DOTALL)
NEAR = "pavement.asphalt_agd"
CUSTOM = "custom.crushed_shell"


@pytest.fixture(autouse=True)
def no_pack(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("ORSS_MATERIAL_PACK", "ORSS_OPENSPECLIB_DIR", "ORSS_ASSET_LIBRARY"):
        monkeypatch.setenv(name, "")  # none, whatever lies beside this checkout


def scene(material: str) -> str:
    return GRASS.sub(f"  grass:\n{material}\n", FLAT_SITE)


def of_class(name: str) -> str:
    return f'    reflectance: {{type: class, class: "{name}"}}'


def write(folder: Path, scene_text: str, run_text: str = RUN) -> Path:
    (folder / "scenes").mkdir(exist_ok=True)
    (folder / "scenes" / "flat_site.yaml").write_text(scene_text, encoding="utf-8")
    (folder / "run.yaml").write_text(run_text, encoding="utf-8")
    return folder / "run.yaml"


def custom_pack(folder: Path) -> Path:
    grid = SpectralGrid(np.arange(350.0, 2601.0, 5.0))
    values = np.full(grid.size, 0.2)
    return make_pack(grid, [Spec(values, class_name=CUSTOM)]).save(folder / "own.parquet")


def check(run: Path) -> tuple[int, str]:
    result = CliRunner().invoke(app, ["check", str(run)])
    return result.exit_code, result.output


def test_check_names_the_field_the_near_names_and_the_list(tmp_path: Path) -> None:
    code, output = check(write(tmp_path, scene(of_class(NEAR))))
    assert code == 1
    assert "/materials/grass/reflectance/class" in output
    assert f"there is no material class '{NEAR}'; did you mean 'pavement.asphalt_aged'" in output
    assert "The list is orss/materials/catalog/taxonomy.yaml" in output
    assert "ORSS_MATERIAL_PACK" in output


def errors(run: Path) -> dict[str, str]:
    with pytest.raises(SpecValidationError) as raised:
        load_run(run)
    return {i.path: i.message for i in raised.value.issues if i.is_error}


@pytest.mark.parametrize(
    ("mistake", "material", "path"),
    [
        ("misspelt", of_class("roof.clay_tiles"), "/materials/grass/reflectance/class"),
        ("wrong branch", of_class("road.asphalt_aged"), "/materials/grass/reflectance/class"),
        ("empty pool", of_class("paint.boat.*"), "/materials/grass/reflectance/class"),
        (
            "layered base",
            "    type: layered\n    base: {class: soil.dry.lom}",
            "/materials/grass/base/class",
        ),
        (
            "blend part",
            "    type: layered\n    base: {blend: [{class: soil.dry.loam, share: 0.5},"
            " {class: soil.dry.lom, share: 0.5}]}",
            "/materials/grass/base/blend/1/class",
        ),
        (
            "layer",
            "    type: layered\n    base: {material: grey_30}\n    layers:\n"
            "      - {type: patches, class: soil.dry.lom, coverage: 0.2, size_m: [1, 1]}",
            "/materials/grass/layers/0/class",
        ),
    ],
)
def test_every_place_in_a_scene_is_checked(
    tmp_path: Path, mistake: str, material: str, path: str
) -> None:
    found = errors(write(tmp_path, scene(material)))
    assert path in found, (mistake, found)
    assert "there is no material class" in found[path]


def test_dirt_of_objects_and_scatter_choices_is_checked(tmp_path: Path) -> None:
    dirt = "{class: soil.dry.lom, amount: 0.3}"
    text = scene(of_class("soil.dry.loam")).replace(
        "    material: grey_05\n", f"    material: grey_05\n    dirt: {dirt}\n"
    )
    text = text.replace(
        "materials:\n",
        "scatter:\n  stones:\n    region: {type: rectangle, size_m: [10, 10]}\n    count: 2\n"
        "    choices:\n      - geometry: {type: box, size_m: [1, 1, 1]}\n"
        "        material: grey_30\n        semantic_class: stone\n"
        "        dirt: {class: soil.dry.lom, amount: [0.2, 0.3]}\n"
        "materials:\n",
    )
    found = errors(write(tmp_path, text))
    assert "/objects/panel_dark/dirt/class" in found
    assert "/scatter/stones/choices/0/dirt/class" in found


def test_the_surroundings_of_a_run_are_checked(tmp_path: Path) -> None:
    run = RUN + "surroundings: {reflectance: {type: class, class: soil.dry.lom}}\n"
    found = errors(write(tmp_path, FLAT_SITE, run))
    assert "/surroundings/reflectance/class" in found
    code, output = check(tmp_path / "run.yaml")
    assert code == 1
    assert "/surroundings/reflectance/class" in output


@pytest.mark.parametrize("name", ["soil.dry.loam", "soil.dry.*", "paint.automotive.*"])
def test_classes_and_pools_of_the_taxonomy_pass(tmp_path: Path, name: str) -> None:
    code, output = check(write(tmp_path, scene(of_class(name))))
    assert code == 0, output


def test_a_class_of_the_users_own_pack_is_no_false_alarm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert CUSTOM not in load_taxonomy().classes
    run = write(tmp_path, scene(of_class(CUSTOM)))
    assert check(run)[0] == 1
    monkeypatch.setenv("ORSS_MATERIAL_PACK", str(custom_pack(tmp_path)))
    for name in (CUSTOM, "custom.*"):
        code, output = check(write(tmp_path, scene(of_class(name))))
        assert code == 0, output
    code, output = check(write(tmp_path, scene(of_class("custom.crushed_shel"))))
    assert code == 1
    assert f"did you mean '{CUSTOM}'" in output


def test_a_pack_that_cannot_be_read_leaves_the_taxonomy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ORSS_MATERIAL_PACK", str(tmp_path / "none.parquet"))
    code, output = check(write(tmp_path, scene(of_class(NEAR))))
    assert code == 1
    assert "there is no material class" in output


def test_the_catalog_reads_the_pack_only_for_a_name_the_taxonomy_lacks() -> None:
    catalog = class_catalog()
    read: list[int] = []

    def more() -> tuple[str, ...]:
        read.append(1)
        return ()

    catalog = MaterialCatalog.of(classes=catalog.classes, more_classes=more)
    document = {
        "kind": "scene",
        "schema_version": 0,
        "ground": {"material": "m"},
        "sun": {"type": "angles", "solar_zenith_deg": 30, "solar_azimuth_deg": 0},
        "materials": {"m": {"reflectance": {"type": "class", "class": "soil.dry.loam"}}},
    }
    assert check_data(document, "scene", catalog=catalog).ok
    assert not read


def test_a_recipe_refuses_a_role_bound_to_a_class_that_does_not_exist() -> None:
    with pytest.raises(InvalidRecipeParameterError) as raised:
        recipe_document("car_park", {"spectra": "measured", "classes": {"concrete": NEAR}})
    assert "classes.concrete" in str(raised.value)
    assert "did you mean 'pavement.asphalt_aged'" in str(raised.value)


def test_a_recipe_takes_a_class_of_the_users_own_pack(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ORSS_MATERIAL_PACK", str(custom_pack(tmp_path)))
    built = recipe_document("car_park", {"spectra": "measured", "classes": {"concrete": CUSTOM}})
    materials = built.document["materials"]
    assert isinstance(materials, dict)
    assert CUSTOM in {m.get("reflectance", {}).get("class") for m in materials.values()}
    # The class is known. What the pack lacks is said at once, not only when the run starts:
    # every spectrum the recipe names by id: the asphalts and the soil
    named = {
        (f"/materials/{name}/reflectance/spectrum_ids/0", m["reflectance"]["spectrum_ids"][0])
        for name, m in materials.items()
        if m.get("reflectance", {}).get("type") == "library"
    }
    assert {name.split("/")[2] for name, _ in named} >= {"asphalt", "asphalt_polished"}
    errors = {(i.path, i.value) for i in built.issues if i.severity == "error"}
    assert errors == named


def test_the_command_refuses_it_too(tmp_path: Path) -> None:
    out = tmp_path / "s.yaml"
    args = ["scene", "new", "car-park", "--spectra", "measured", "--out", str(out)]
    result = CliRunner().invoke(app, [*args, "--set", f"classes={{concrete: {NEAR}}}"])
    assert result.exit_code == 1
    assert "classes.concrete" in result.stderr
    assert not out.exists()


def test_an_asset_slot_of_an_unknown_class_is_a_warning(tmp_path: Path) -> None:
    root = make_library(tmp_path / "library")
    for manifest in root.glob("*/*/asset.yaml"):
        text = manifest.read_text("utf-8")
        manifest.write_text(text.replace("glass.windscreen", "glass.windscren"), "utf-8")
    built = recipe_document("car_park", {}, asset_library([root]))
    warnings = [i for i in built.issues if i.document == "asset"]
    assert warnings
    assert all(i.severity == "warning" for i in warnings)
    assert all(re.fullmatch(r"/slots/\d+/material_class", i.path) for i in warnings)
    assert "did you mean 'glass.windscreen'" in warnings[0].message
    assert not [i for i in built.issues if i.severity == "error"]


def test_check_takes_the_pack_as_run_does(tmp_path: Path) -> None:
    run = write(tmp_path, scene(of_class(CUSTOM)))
    pack = custom_pack(tmp_path)
    assert check(run)[0] == 1
    result = CliRunner().invoke(app, ["check", str(run), "--pack", str(pack)])
    assert result.exit_code == 0, result.output
    run = write(tmp_path, scene(of_class("custom.crushed_shel")))
    result = CliRunner().invoke(app, ["check", str(run), "--pack", str(pack)])
    assert result.exit_code == 1
    assert f"did you mean '{CUSTOM}'" in result.output


def test_check_says_a_pack_cannot_be_read(tmp_path: Path) -> None:
    run = write(tmp_path, scene(of_class(CUSTOM)))
    result = CliRunner().invoke(app, ["check", str(run), "--pack", str(tmp_path / "no.parquet")])
    assert result.exit_code == 2
    assert result.stderr.startswith("error: ")
    assert "no.parquet" in result.stderr
