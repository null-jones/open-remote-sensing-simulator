"""The run summary by hand, the plan's content, the project route and the command line."""

import dataclasses
import io
import json
import math
import shutil
from pathlib import Path

import numpy as np
import pytest
from helpers import at, box, check, scene, sensor
from PIL import Image, ImageDraw
from typer.testing import CliRunner

from orss.cli.main import app
from orss.scene.spec.models import SceneSpec
from orss.services import create_project, save_document
from orss.services.geometry import check_project_run, check_run_file, render_check
from orss.services.geometry.camera import Camera
from orss.services.geometry.instances import instances_of
from orss.services.geometry.plan import draw_plan, ground_shapes
from orss.services.specs.acquisition import effective_acquisition

EXAMPLES = Path(__file__).parents[3] / "examples"
BOXES = Path(__file__).parents[2] / "fixtures" / "car_park"


def test_summary_of_the_uav_run_by_hand() -> None:
    summary = check_run_file(EXAMPLES / "vehicles_uav.run.yaml").summary
    gsd = 120 * 3.75e-6 / 5.5e-3
    assert summary.pixel.nadir_gsd_m == pytest.approx(gsd, abs=1e-4)
    assert summary.camera.position_m == (0, 0, 120)
    assert (summary.image.columns, summary.image.rows) == (1280, 960)
    assert summary.image.top_points_to_azimuth_deg == 0
    assert summary.image.right_points_to_azimuth_deg == 90
    footprint = summary.footprint
    assert footprint is not None
    assert footprint.top_left_m == pytest.approx((-640 * gsd, 480 * gsd), abs=1e-3)
    assert footprint.east_range_m == pytest.approx((-640 * gsd, 640 * gsd), abs=1e-3)
    assert summary.bands.count == 5
    assert [b.id for b in summary.bands.bands] == ["blue", "green", "red", "red_edge", "nir"]
    assert summary.spectral_grid.count == 601
    assert summary.transfer_grid.count == 121
    assert summary.sun is not None
    assert summary.sun.shadow_azimuth_deg == 40
    assert summary.sun.shadow_length_m_per_m_height == pytest.approx(
        math.tan(math.radians(50)), abs=1e-3
    )
    assert summary.camera_rays == 1280 * 960 * 128
    assert summary.cost_estimate is None


def test_summary_off_nadir_with_a_timed_sun_and_many_bands(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # a pack of one's own that is not there: the scene's spectrum ids stay unchecked
    monkeypatch.setenv("ORSS_MATERIAL_PACK", "a-pack-of-my-own")
    result = check_run_file(EXAMPLES / "field_spectrometer.run.yaml")
    summary = result.summary
    assert summary.camera.position_m[0] == pytest.approx(
        2000 * math.tan(math.radians(10)), abs=0.01
    )
    size = summary.pixel.at_centre
    assert size is not None
    cos = math.cos(math.radians(10))
    assert size.horizontal_m == pytest.approx(1 / cos**2, abs=1e-3)
    assert size.vertical_m == pytest.approx(1 / cos, abs=1e-3)
    assert summary.pixel.smallest is not None
    assert summary.pixel.largest is not None
    assert (
        summary.pixel.smallest.horizontal_m < size.horizontal_m < summary.pixel.largest.horizontal_m
    )
    assert len(summary.bands.bands) == 6
    assert summary.sun is not None
    assert summary.sun.solar_zenith_deg == pytest.approx(15.21, abs=0.05)
    text = render_check(result)
    assert "421" in text
    assert "Document warnings (1)" in text


def test_text_says_when_the_horizon_is_in_view_and_the_sun_unknown() -> None:
    result = check_run_file(EXAMPLES / "vehicles_uav.run.yaml")
    footless = result.summary.model_copy(update={"footprint": None, "sun": None})
    text = render_check(dataclasses.replace(result, summary=footless, warnings=()))
    assert "footprint: unbounded" in text
    assert "sun: unknown" in text


def plan_of(objects: dict[str, tuple[dict[str, object], dict[str, object], str]]) -> Image.Image:
    built, camera = scene(objects), sensor()
    report = check(objects)
    acquisition = effective_acquisition(None, built, camera)
    png = draw_plan(instances_of(built, {}), Camera.of(camera, acquisition), (40.0, 90.0), report)
    return Image.open(io.BytesIO(png)).convert("RGB")


def red_pixels(image: Image.Image) -> int:
    area = image.crop((0, 0, 800, 800))
    return sum(1 for p in area.get_flattened_data() if p == (204, 0, 0))


def test_the_plan_shows_objects_where_they_are_and_marks_problems_in_red() -> None:
    good = plan_of({"car": (box(20, 20, 2), at(20, 10, 1), "vehicle")})
    assert good.size == (1140, 800)
    # The footprint is 100 m square and fills 800 / 112 pixels a metre about the middle.
    scale = 800 / 112
    assert good.getpixel((int(400 + 20 * scale), int(400 - 10 * scale))) == (0, 114, 178)
    assert red_pixels(good) == 0
    bad = plan_of({"car": (box(20, 20, 2), at(20, 10, 8), "vehicle")})
    assert red_pixels(bad) > 100


def test_the_plan_is_deterministic_and_copes_with_the_extremes() -> None:
    result = check_run_file(BOXES / "car_park.run.yaml")
    assert result.plan_png() == result.plan_png()
    plan_of({})
    built = scene({"far": (box(1, 1, 1), at(9000, 0, 0.5), "a")})
    horizon = sensor(view_zenith_deg=85)
    camera = Camera.of(horizon, effective_acquisition(None, built, horizon))
    from orss.services.geometry import check_geometry

    report = check_geometry(built, sensor=horizon)
    assert draw_plan(instances_of(built, {}), camera, None, report)
    wide = sensor()
    camera = Camera.of(wide, effective_acquisition(None, built, wide))
    assert draw_plan(
        instances_of(built, {}), camera, (95.0, 0.0), check_geometry(built, sensor=wide)
    )


def test_a_saved_project_run_gives_the_same_result(tmp_path: Path) -> None:
    root = tmp_path / "project"
    create_project(root, "Vehicles")
    for kind, name, source in (
        ("scene", "vehicles", "scenes/vehicles.yaml"),
        ("sensor", "uav", "sensors/uav_multispectral.yaml"),
        ("atmosphere", "hazy", "atmospheres/hazy_urban.yaml"),
    ):
        save_document(root, kind, name, (EXAMPLES / source).read_text(), message="add")
    run = (EXAMPLES / "vehicles_uav.run.yaml").read_text()
    run = run.replace("uav_multispectral", "uav").replace("hazy_urban", "hazy")
    save_document(root, "run", "r", run, message="add")
    meshes = root / "documents" / "scenes" / "meshes"
    meshes.mkdir(parents=True, exist_ok=True)
    shutil.copy(EXAMPLES / "scenes" / "meshes" / "shed.obj", meshes / "shed.obj")
    result = check_project_run(root, "r")
    assert result.summary == check_run_file(EXAMPLES / "vehicles_uav.run.yaml").summary
    assert result.geometry.counts.total == 5


def test_orss_check_prints_writes_a_plan_and_gives_json(tmp_path: Path) -> None:
    runner = CliRunner()
    path = str(EXAMPLES / "vehicles_uav.run.yaml")
    plan = tmp_path / "plan.png"
    done = runner.invoke(app, ["check", path, "--plan", str(plan)])
    assert done.exit_code == 0, done.output
    assert "No geometry problems." in done.output
    assert "Objects: 5 (5 in view" in done.output
    with Image.open(plan) as written:
        assert written.size == (1140, 800)
    done = runner.invoke(app, ["check", path, "--json"])
    assert json.loads(done.stdout)["geometry"]["counts"]["total"] == 5
    done = runner.invoke(app, ["check", path, "--plan", str(tmp_path / "no" / "plan.png")])
    assert done.exit_code == 2
    done = runner.invoke(app, ["check", str(tmp_path / "absent.yaml")])
    assert done.exit_code == 1


def test_orss_check_shows_warnings_and_still_succeeds(tmp_path: Path) -> None:
    shutil.copytree(EXAMPLES, tmp_path / "e")
    path = tmp_path / "e" / "scenes" / "vehicles.yaml"
    path.write_text(path.read_text().replace("[10, 5, 0.75]", "[10, 5, 0]"))
    done = CliRunner().invoke(app, ["check", str(tmp_path / "e" / "vehicles_uav.run.yaml")])
    assert done.exit_code == 0
    assert "[partly_below_ground]" in done.output


def test_the_plan_fills_the_areas_and_lines_of_the_ground_in_class_colours() -> None:
    def ring(x: float, y: float, side: float) -> list[list[float]]:
        return [[x, y], [x + side, y], [x + side, y + side], [x, y + side]]

    def layer(cls: str, **mask: object) -> dict[str, object]:
        masks = [{"type": "inside_areas", **mask}]
        return {
            "type": "noise",
            "material": "m",
            "coverage": 1,
            "semantic_class": cls,
            "masks": masks,
        }

    document = {
        "kind": "scene",
        "schema_version": 0,
        "sun": {"type": "angles", "solar_zenith_deg": 40, "solar_azimuth_deg": 150},
        "ground": {"material": "land", "semantic_class": "soil"},
        "materials": {
            "m": {"reflectance": 0.2},
            "land": {
                "type": "layered",
                "base": {"material": "m"},
                "layers": [
                    layer("grass", areas=[{"outer_m": ring(-30, -30, 60),
                                           "holes_m": [ring(-10, -10, 20)]}]),
                    layer("road", lines=[{"points_m": [[-40, 20], [40, 20]], "width_m": 6}]),
                ],
            },
        },
    }  # fmt: skip
    built, camera = SceneSpec.model_validate(document), sensor()
    acquisition = effective_acquisition(None, built, camera)
    png = draw_plan(
        instances_of(built, {}),
        Camera.of(camera, acquisition),
        None,
        check({}),
        "soil",
        ground_shapes(built),
    )
    image = Image.open(io.BytesIO(png)).convert("RGB")

    def at_m(x: float, y: float) -> object:
        return image.getpixel((int(400 + x * 800 / 112), int(400 - y * 800 / 112)))

    grass, road, soil = at_m(-20, -20), at_m(25, 20), at_m(45, -45)
    assert len({grass, road, soil}) == 3
    assert at_m(5, -5) == soil  # the hole
    assert at_m(-40, 22) == road  # inside the width, at the line's round end
    assert at_m(0, 27) == grass


def test_the_plan_multiplies_masks_and_names_what_it_cannot_draw(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def ring(x: float, y: float, side: float) -> list[list[float]]:
        return [[x, y], [x + side, y], [x + side, y + side], [x, y + side]]

    def layer(cls: str, *masks: dict[str, object], coverage: float = 1) -> dict[str, object]:
        return {
            "type": "noise",
            "material": "m",
            "coverage": coverage,
            "semantic_class": cls,
            "masks": list(masks),
        }

    area = {"type": "inside_areas", "areas": [{"outer_m": ring(-30, -30, 60)}]}
    right = {"type": "inside_polygon", "polygon_m": ring(0, -40, 80)}
    hole = {"type": "inside_areas", "areas": [{"outer_m": ring(10, 10, 10)}], "invert": True}
    near = {"type": "near_polyline", "polylines_m": [[[0, 0], [1, 1]]], "distance_m": 1}
    layers = [layer("grass", area, right, hole), layer("moss", near), layer("dust", coverage=0.1)]
    layers += [layer(f"class_{k}", area) for k in range(9)]
    layers.insert(0, layers.pop(0))
    document = {
        "kind": "scene",
        "schema_version": 0,
        "sun": {"type": "angles", "solar_zenith_deg": 40, "solar_azimuth_deg": 150},
        "ground": {"material": "land", "semantic_class": "soil"},
        "materials": {
            "m": {"reflectance": 0.2},
            "land": {"type": "layered", "base": {"material": "m"}, "layers": layers[:3]},
        },
    }
    built, camera = SceneSpec.model_validate(document), sensor()
    where = Camera.of(camera, effective_acquisition(None, built, camera))

    def plan(scene: SceneSpec) -> Image.Image:
        png = draw_plan(
            instances_of(scene, {}), where, None, check({}), "soil", ground_shapes(scene)
        )
        return Image.open(io.BytesIO(png)).convert("RGB")

    words: list[str] = []
    real = ImageDraw.ImageDraw.text

    def noted(
        self: ImageDraw.ImageDraw, at: object, text: str, *args: object, **kw: object
    ) -> None:
        words.append(text)
        real(self, at, text, *args, **kw)  # type: ignore[arg-type]

    monkeypatch.setattr(ImageDraw.ImageDraw, "text", noted)
    image = plan(built)
    footprint = where.footprint()
    assert footprint is not None
    span = max(float(np.ptp([p[0] for p in footprint])), 80.0) * 1.12

    def at_m(x: float, y: float) -> object:
        return image.getpixel((int(400 + x * 800 / span), int(400 - y * 800 / span)))

    grass, soil = at_m(5, -5), at_m(-10, -5)
    assert grass != soil  # in the area and the polygon
    assert at_m(15, 15) == soil  # cut out by the inverted mask
    assert "  moss: not drawn" in words
    assert "  dust: not drawn" in words

    document["materials"]["land"]["layers"] = layers[3:]  # type: ignore[index]
    words.clear()
    plan(SceneSpec.model_validate(document))
    assert "  class_7" in words
    assert "  and 1 more classes" in words
