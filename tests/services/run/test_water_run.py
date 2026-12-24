"""WP-8.3a: a run of a scene with water: truth, labels, notes and credits (ADR-0009)."""

from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from tests.services.run.conftest import RunWriter, band_list, plate_scene, sensor_document

from orss.io import read_zarr
from orss.render.water_column import WaterOptics
from orss.render.water_phase import FournierForandPhase
from orss.services.material_classes import class_catalog
from orss.services.run import estimate, run_file
from orss.services.run.water import BLACK_SHARE, light_from_below
from orss.services.specs.crosscheck import load_run_bundle

BANDS = [(450.0, 20.0), (650.0, 20.0), (850.0, 20.0)]
INDEX = 1.34  # of water at these wavelengths, to a hundredth; used only for the oracle below
LAYERS = ["radiance", "class_mask", "water_depth", "water_depth_below"]


def _name(names: Any, number: Any) -> str:
    """The class of a value of the class mask."""
    return str(names[str(int(number))])


def square(x0: float, y0: float, x1: float, y1: float) -> list[dict[str, Any]]:
    return [{"outer_m": [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]}]


def pool(*, east_m: float = 10.0) -> dict[str, Any]:
    """Water 4 m square: 1 m deep west of x = 0 and ``east_m`` deep east of it."""
    scene = plate_scene(0.4)
    scene["water"] = {
        "outline": {"areas": square(-2.0, -2.0, 2.0, 2.0)},
        "bottom": {
            "depth": east_m,
            "zones": [{"depth_m": 1.0, "areas": square(-2.0, -2.0, 0.0, 2.0)}],
        },
    }
    return scene


def sensor(**view: float) -> dict[str, Any]:
    document = sensor_document(pixels=64, gsd_m=0.1, **view)  # 6.4 m: the pool and a margin
    document["bands"] = band_list(BANDS)
    return document


def run(write_run: RunWriter, scene: dict[str, Any], out: Path, **view: float) -> Any:
    run_file(write_run(scene, sensor(**view), outputs=LAYERS), out, overwrite=True)
    return read_zarr(out / "product.zarr")


#: the short notes of the run in each folder
BRIEF: dict[Path, tuple[str, ...]] = {}


@pytest.fixture(scope="module")
def nadir(tmp_path_factory: pytest.TempPathFactory) -> tuple[Any, Path]:
    import yaml

    folder = tmp_path_factory.mktemp("water")
    (folder / "scene.yaml").write_text(yaml.safe_dump(pool()))
    (folder / "sensor.yaml").write_text(yaml.safe_dump(sensor()))
    (folder / "atmosphere.yaml").write_text(
        "kind: atmosphere\nschema_version: 0\nmodel: {type: none}\n"
    )
    (folder / "case.run.yaml").write_text(
        "kind: run\nschema_version: 0\nscene: {path: scene.yaml}\n"
        "sensor: {path: sensor.yaml}\natmosphere: {path: atmosphere.yaml}\n"
        f"seed: 11\nsamples_per_pixel: 32\noutputs: {LAYERS}\n"
    )
    out = folder / "out"
    BRIEF[out] = run_file(folder / "case.run.yaml", out).brief
    return read_zarr(out / "product.zarr"), out


def at(x_m: float) -> int:
    """The column of a pixel whose centre is near ``x_m``: 64 pixels of 0.1 m about 0."""
    return int(np.floor(x_m / 0.1)) + 32


def test_depth_is_the_zones_depth_in_water_and_nan_outside(nadir: tuple[Any, Path]) -> None:
    product, _ = nadir
    for name in ("water_depth", "water_depth_below"):
        depth = product[name][:, :]
        assert product[name].unit == "m"
        # the middle of each zone, away from the outline and the step
        assert depth[32, at(-1.0)] == pytest.approx(1.0, abs=1e-3)
        assert depth[32, at(1.0)] == pytest.approx(10.0, abs=1e-3)
        assert np.isnan(depth[32, at(-2.7)])
        assert np.isnan(depth[3, at(1.0)])


def test_pixels_of_water_have_the_class_water(nadir: tuple[Any, Path]) -> None:
    product, _ = nadir
    mask = product["class_mask"][:, :]
    names = product.provenance.to_dict()["extra"]["labels"]["class_mask"]
    assert _name(names, mask[32, at(1.0)]) == "water"
    assert _name(names, mask[32, at(-2.7)]) != "water"


def test_red_fades_with_depth_and_near_infrared_is_black(nadir: tuple[Any, Path]) -> None:
    product, _ = nadir
    radiance = np.moveaxis(product["radiance"][:, :, :], -1, 0)
    assert radiance.shape[0] == 3
    shallow, deep, dry = (radiance[:, 24:40, at(x) - 2 : at(x) + 2].mean(axis=(1, 2))
                          for x in (-1.0, 1.0, -2.7))  # fmt: skip
    # two-way absorption alone: exp(-2 a d) with a = 0.34 /m at 650 nm gives 0.51 at 1 m and
    # 0.001 at 10 m; 10 times leaves a wide margin for the internal reflections
    assert shallow[1] / dry[1] < 0.6
    assert deep[1] < 0.1 * shallow[1]
    # blue loses little in the first metre
    assert shallow[0] / dry[0] > shallow[1] / dry[1]
    # a is over 4 /m at 850 nm: exp(-8) = 3e-4, and there is no sky to reflect
    assert shallow[2] < 0.01 * dry[2]


def test_the_run_says_what_water_cannot_do_and_credits_its_constants(
    nadir: tuple[Any, Path],
) -> None:
    product, out = nadir
    credits = (out / "ATTRIBUTION.md").read_text(encoding="utf-8")
    assert "Segelstein" in credits
    assert "illustrative" in credits
    extra = product.provenance.to_dict()["extra"]
    assert extra["water_body"]["preset"] == "pure_water"
    summary = (out / "summary.json").read_text(encoding="utf-8")
    assert "scatters it a little" in summary
    assert "Water is black from 850 nm on (1 of 3 bands)" in summary


def test_seen_at_an_angle_the_two_depths_differ_beside_a_step(
    write_run: RunWriter, tmp_path: Path
) -> None:
    product = run(write_run, pool(), tmp_path / "out", view_zenith_deg=30.0, view_azimuth_deg=90.0)
    depth = product["water_depth"][:, :][32]
    below = product["water_depth_below"][:, :][32]
    # Seen from the east: a ray that meets the surface just east of the step goes west under
    # water and ends on the 1 m shelf. Snell: it moves 1 m * tan(asin(sin 30 / n)) = 0.40 m,
    # which is 0.40 / (0.1 / cos 30) = 3.5 pixels of the tilted view.
    moved = np.tan(np.arcsin(np.sin(np.radians(30.0)) / INDEX))
    expected = moved / (0.1 / np.cos(np.radians(30.0)))
    # to the millimetre: further east the ray stops on the wall of the step, a little deeper
    split = (np.abs(depth - 1.0) < 1e-3) & (np.abs(below - 10.0) < 0.5)
    assert abs(int(split.sum()) - expected) <= 1.5


def test_depth_layers_need_water(write_run: RunWriter, tmp_path: Path) -> None:
    from orss.errors import OrssError

    with pytest.raises(OrssError, match="water"):
        run(write_run, plate_scene(), tmp_path / "out")


def test_an_object_wholly_under_water_is_refused(write_run: RunWriter, tmp_path: Path) -> None:
    from orss.errors import OrssError

    scene = pool()
    scene["objects"] = {
        "sunk": {
            "geometry": {"type": "box", "size_m": [0.5, 0.5, 0.5]},
            "transform": {"translation_m": [1.0, 0.0, -1.0]},
            "material": "grey",
            "semantic_class": "debris",
            "instance_id": 1,
        }
    }
    with pytest.raises(OrssError, match="under"):
        run(write_run, scene, tmp_path / "out")


def test_water_pixels_can_be_picked(nadir: tuple[Any, Path]) -> None:
    # water has no surface_reflectance (NaN): the picks must go by radiance
    from orss.services.picks import _search

    product, _ = nadir
    picked = _search(product)
    assert "water" in {p.name for p in picked.picks}, picked


def test_a_grid_below_what_the_water_is_known_at_is_refused_before_the_render(
    write_run: RunWriter, tmp_path: Path
) -> None:
    from orss.errors import OrssError

    path = write_run(
        pool(), sensor(), spectral_grid={"start_nm": 300.0, "stop_nm": 900.0, "step_nm": 2.0}
    )
    with pytest.raises(OrssError, match="/spectral_grid/start_nm"):
        run_file(path, tmp_path / "out")


def test_the_renderer_still_knows_the_optics_are_illustrative(nadir: tuple[Any, Path]) -> None:
    _, out = nadir
    summary = (out / "summary.json").read_text(encoding="utf-8")
    assert "water: its absorption below 700 nm is illustrative, not measured" in summary


def test_the_short_caveats_say_what_water_leaves_out_once(nadir: tuple[Any, Path]) -> None:
    """WP-8.3b: one short line on water, none of the renderer's repeated beside it."""
    brief = BRIEF[nadir[1]]
    assert sum(line.startswith("Water: flat") for line in brief) == 1
    assert sum("does not spread sideways" in line for line in brief) == 1
    assert not any("water: flat" in line for line in brief)
    assert not any("water: polarisation" in line for line in brief)


def test_the_estimate_knows_the_share_of_water() -> None:
    """WP-8.3b: the pool covers about 144 of the 26 x 20 m the drone camera sees."""
    pool_run = Path(__file__).parents[3] / "examples" / "pool.run.yaml"
    bundle = load_run_bundle(pool_run, catalog=class_catalog())
    share = estimate._water_share(bundle, estimate.run_camera(bundle, preview=False))
    assert share == pytest.approx(144 / (26.18 * 19.64), abs=0.02)
    dry = replace(bundle, scene=bundle.scene.model_copy(update={"water": None}))
    wet_s = estimate.estimate_run(bundle).time_s
    assert wet_s > estimate.estimate_run(dry).time_s * 1.05


# -- the review of WP-8.3 -------------------------------------------------------------------


def box(x_m: float, z_m: float) -> dict[str, Any]:
    return {
        "geometry": {"type": "box", "size_m": [0.5, 0.5, 0.5]},
        "transform": {"translation_m": [x_m, 0.0, z_m]},
        "material": "grey",
        "semantic_class": "debris",
        "instance_id": 1,
    }


def test_review_h2_an_object_is_judged_at_the_water_level(
    write_run: RunWriter, tmp_path: Path
) -> None:
    from orss.errors import OrssError

    scene = plate_scene(0.4)
    scene["water"] = {"level_m": -5.0, "bottom": {"depth": 2.0}}
    scene["objects"] = {"b": box(0.0, -2.0)}  # below z = 0, 3 m above the water
    run(write_run, scene, tmp_path / "above")
    scene["water"]["level_m"] = 2.0
    scene["objects"] = {"b": box(0.0, 1.0)}  # above z = 0, under the water
    with pytest.raises(OrssError, match="wholly under the water"):
        run(write_run, scene, tmp_path / "under")


def test_review_h2_what_is_buried_beside_the_water_is_no_concern_of_it(
    write_run: RunWriter, tmp_path: Path
) -> None:
    scene = pool()
    scene["objects"] = {"b": box(3.0, -1.0)}
    run(write_run, scene, tmp_path / "out")


def test_review_m2_an_object_over_the_water_by_its_footprint_alone_is_refused(
    write_run: RunWriter, tmp_path: Path
) -> None:
    from orss.errors import OrssError

    scene = pool()
    slab = box(30.0, -1.0)  # its middle and corners are beside the water, its west end not
    slab["geometry"]["size_m"] = [60.0, 40.0, 0.5]
    scene["objects"] = {"slab": slab}
    with pytest.raises(OrssError, match="wholly under the water"):
        run(write_run, scene, tmp_path / "out")


def test_review_m2_a_sunk_ring_round_the_water_is_not_over_it(
    write_run: RunWriter, tmp_path: Path
) -> None:
    scene = pool()
    scene["objects"] = {
        "kerb": {
            "geometry": {
                "type": "extruded_polygon",
                "outer_m": [[-3, -3], [3, -3], [3, 3], [-3, 3]],
                "holes_m": [[[-2, -2], [2, -2], [2, 2], [-2, 2]]],
                "base_m": -0.3,
                "top_m": 0.0,
            },
            "transform": {"translation_m": [0.0, 0.0, 0.0]},
            "material": "grey",
            "semantic_class": "kerb",
            "instance_id": 1,
        }
    }
    run(write_run, scene, tmp_path / "out")


def test_review_m5_a_level_above_the_sensor_is_refused_at_its_field(
    write_run: RunWriter, tmp_path: Path
) -> None:
    from orss.errors import OrssError

    scene = plate_scene(0.4)
    scene["water"] = {"level_m": 600.0, "bottom": {"depth": 2.0}}  # the sensor is 500 m up
    with pytest.raises(OrssError, match="/water/level_m") as caught:
        run(write_run, scene, tmp_path / "out")
    assert "fault in the simulator" not in str(caught.value)


def test_review_h2_the_suns_mirror_in_water_is_kept_from_the_surroundings(
    write_run: RunWriter, tmp_path: Path
) -> None:
    import json

    scene = plate_scene(0.4)
    scene["water"] = {"bottom": {"depth": 2.0}}
    # the sun is 40 degrees from the zenith towards 150: seen from 330 at 40 it is mirrored
    run(write_run, scene, tmp_path / "out", view_zenith_deg=40.0, view_azimuth_deg=330.0)
    glint = json.loads((tmp_path / "out" / "summary.json").read_text(encoding="utf-8"))["glint"]
    assert glint["pixels"] > 0


def test_review_h2_only_surface_reflectance_of_a_whole_water_pixel_may_be_missing() -> None:
    from types import SimpleNamespace

    from orss.services.run.pipeline import _finite

    wet = SimpleNamespace(scene=SimpleNamespace(water=object()))
    values = np.ones((2, 2, 3))
    values[0, 0] = np.nan
    assert _finite(wet, "surface_reflectance", values)  # type: ignore[arg-type]
    assert not _finite(wet, "radiance", values)  # type: ignore[arg-type]
    values[1, 1, 0] = np.nan  # one band of a pixel: a fault
    assert not _finite(wet, "surface_reflectance", values)  # type: ignore[arg-type]


def test_review_h2_water_has_no_surface_reflectance_and_says_why_it_is_nan(
    write_run: RunWriter, tmp_path: Path
) -> None:
    path = write_run(pool(), sensor(), outputs=["radiance", "surface_reflectance"])
    run_file(path, tmp_path / "out")
    layer = read_zarr(tmp_path / "out" / "product.zarr")["surface_reflectance"]
    assert layer.nodata is not None
    assert np.isnan(layer.nodata)
    values = layer[:, :, :]
    assert np.all(np.isnan(values[32, at(1.0)]))
    assert np.all(np.isfinite(values[32, at(-2.7)]))


def test_review_h2_the_products_say_that_the_absorption_is_not_measured(
    nadir: tuple[Any, Path],
) -> None:
    _, out = nadir
    summary = (out / "summary.json").read_text(encoding="utf-8")
    assert "Its absorption below 700 nm is illustrative, not measured; from 700 nm" in summary


def test_review81b_m5_a_band_is_black_only_if_the_water_shows_nothing_either() -> None:
    """With scattering, water that hides its bottom still sends light of its own back."""
    grid = np.array([400.0, 900.0])
    a, b = np.full(2, 2.0), np.full(2, 20.0)
    absorbing = WaterOptics(grid, a, np.full(2, INDEX), np.zeros(2))
    turbid = absorbing.with_scatterer(b, FournierForandPhase())
    at = np.array([550.0])
    # 20 m: exp(-2 * 2 * 20) of the bottom is left; the water's own glow is 0.33 b_b / (a + b_b)
    assert light_from_below(absorbing, at, 20.0)[0] < BLACK_SHARE
    backward = 20.0 * FournierForandPhase().backscatter_fraction()
    glow = 0.33 * backward / (2.0 + backward)
    assert light_from_below(turbid, at, 20.0)[0] == pytest.approx(glow, rel=1e-6, abs=0)
    assert glow > BLACK_SHARE


def test_review81b_m5_the_estimate_knows_scattering() -> None:
    """The run's estimate counts the column's solve and the records of scattering water."""
    pool_run = Path(__file__).parents[3] / "examples" / "pool.run.yaml"
    bundle = load_run_bundle(pool_run, catalog=class_catalog())
    dry = replace(bundle, scene=bundle.scene.model_copy(update={"water": None}))
    wet, none = estimate.estimate_run(bundle), estimate.estimate_run(dry)
    assert wet.memory_bytes > none.memory_bytes + estimate._WATER_SOLVER_BYTES
