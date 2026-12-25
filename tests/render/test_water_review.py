"""WP-8.3 review: beside the water, memory and what the renderer says of water."""

from typing import Any

import numpy as np
import pytest
import yaml

from orss.errors import RenderError
from orss.render.camera import Camera
from orss.render.renderer import Renderer, RenderSettings, estimate_render, scene_rays
from orss.render.scene import RenderScene, compile_scene
from orss.render.water_trace import water_tile_bytes
from orss.render.water_truth import water_depths
from orss.services.specs.documents import check_text

WAVELENGTH_NM = np.array([450.0, 650.0])


def ring(x0: float, y0: float, x1: float, y1: float) -> list[list[float]]:
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def document(water: dict[str, Any] | None, **extra: Any) -> dict[str, Any]:
    out: dict[str, Any] = {
        "kind": "scene",
        "schema_version": 0,
        "sun": {"type": "angles", "solar_zenith_deg": 30.0, "solar_azimuth_deg": 180.0},
        "ground": {"material": "m"},
        "materials": {"m": {"reflectance": 0.3}, "s": {"reflectance": 0.5}},
        **extra,
    }
    if water is not None:
        out["water"] = water
    return out


def shelf(past_m: float = 0.0) -> dict[str, Any]:
    """Water 6 m square, 1 m deep west of x = 0 and 3 m east of it; the shelf's zone reaches
    ``past_m`` beyond the outline."""
    area = ring(-3 - past_m, -3 - past_m, 0, 3 + past_m)
    return {
        "outline": {"areas": [{"outer_m": ring(-3, -3, 3, 3)}]},
        "bottom": {
            "depth": 3.0,
            "material": "s",
            "zones": [{"depth_m": 1.0, "areas": [{"outer_m": area}]}],
        },
    }


def compiled(doc: dict[str, Any]) -> RenderScene:
    checked = check_text(yaml.safe_dump(doc), kind="scene")
    assert checked.spec is not None, checked.issues
    return compile_scene(checked.spec)


def look(doc: dict[str, Any], view_deg: float = 40.0) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """``(radiance, depth, notes)`` of 40 x 40 pixels of 0.2 m seen from the east."""
    camera = Camera(40, 40, 0.2, view_zenith_deg=view_deg, view_azimuth_deg=90.0,
                    projection="orthographic")  # fmt: skip
    found = Renderer(compiled(doc), camera, 30.0, 180.0,
                     settings=RenderSettings(samples_per_pixel=16, workers=1))  # fmt: skip
    light = next(iter(found.tiles())).transfer(WAVELENGTH_NM).k_dir
    return light, water_depths(found, (0, 0, 40, 40))[0], list(found.issues)


@pytest.mark.parametrize("past_m", [0.0, 1.0])
def test_wp89a_beside_an_outline_stands_its_wall(past_m: float) -> None:
    light, depth, _ = look(document(shelf(past_m)))
    row = depth[20]
    west = np.flatnonzero(np.isfinite(row))[:6]
    # the shelf's west edge, seen from the east at 40 degrees: the wall, 0 at the edge and
    # deeper eastwards until the shelf's 1 m, 0.55 m (tan of the refracted angle) on
    assert row[west[0]] < 0.4
    assert np.all(np.diff(row[west[:3]]) > 0)
    assert np.nanmax(row) <= 3.0 + 1e-5
    assert row[west[4]] == pytest.approx(1.0, abs=1e-5)
    # and the zone drawn past the outline is the same picture as the one that ends at it
    ended = look(document(shelf(0.0)))
    np.testing.assert_array_equal(light, ended[0])
    np.testing.assert_array_equal(depth, ended[1])


def test_review_m3_water_counts_in_the_estimate_and_in_the_tiles_at_once() -> None:
    """A tile of water holds its table of water spectra beside what a dry one holds, and its
    records among its histories."""
    wet, dry = compiled(document(shelf())), compiled(document(None))
    camera = Camera(960, 1280, 0.02)
    settings = RenderSettings(tile_size=128, workers=4, history_budget_bytes=1)
    found = [Renderer(s, camera, 30.0, 180.0, settings=settings) for s in (wet, dry)]
    with_water, without = (r.tile_figures(95) for r in found)
    table = water_tile_bytes(1, 95, scatters=True)
    # the table, and a little for the sampler's points: nothing for each record
    assert with_water.fixed_bytes - without.fixed_bytes == pytest.approx(table, rel=0.1, abs=0)
    rays = [scene_rays(r.scene, waiting=True) for r in found]
    assert rays[0].per_pixel > 0 == rays[1].per_pixel
    assert rays[0].terms > rays[1].terms
    one = estimate_render(wet, camera, settings, 1, 95)
    assert one.tiles_in_flight == with_water.in_flight
    assert one.peak_bytes > with_water.total_bytes


def test_review_m5_a_camera_under_the_water_is_said_to_be_so() -> None:
    doc = document({"level_m": 40.0, "bottom": {"depth": 2.0}})
    camera = Camera(8, 8, 0.5, 30.0)
    with pytest.raises(RenderError, match=r"/water/level_m.*not above the water"):
        Renderer(compiled(doc), camera, 30.0, 180.0)


@pytest.mark.parametrize(("bottom_m", "noted"), [(-0.003, False), (-0.05, True)])
def test_review_l2_millimetres_below_the_water_are_not_called_under_it(
    bottom_m: float, noted: bool
) -> None:
    box = {
        "geometry": {"type": "box", "size_m": [1.0, 1.0, 0.5]},
        "transform": {"translation_m": [0.0, 0.0, 0.25 + bottom_m]},
        "material": "m",
        "semantic_class": "thing",
        "instance_id": 1,
    }
    _, _, notes = look(document(shelf(), objects={"b": box}))
    assert any("below the water are not seen" in n for n in notes) is noted


def test_review_l7_pure_water_says_what_is_not_there() -> None:
    from orss.scene.spec.water import WaterBody

    said = WaterBody.model_fields["preset"].description
    assert said is not None
    assert all(part in said for part in ("real, pure", "scatters", "turbidity", "illustrative"))
