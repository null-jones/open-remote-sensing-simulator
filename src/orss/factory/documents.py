"""The four documents of a drawn scene: ordinary scene, sensor, atmosphere and run documents."""

import importlib
import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, cast

import numpy as np

from orss.errors import AssetLibraryError
from orss.factory.draws import SceneDraw
from orss.factory.site import SiteModel
from orss.factory.spec import DatasetSpec
from orss.instrument.spec.models import GsdCamera, SensorSpec
from orss.render.camera import Camera
from orss.scene.recipes import CarParkParams, car_park, container_terminal, lawn
from orss.scene.recipes._place import road_label
from orss.scene.recipes.assets import AssetLibrary
from orss.scene.recipes.terminal_plan import terminal_plan
from orss.scene.spec.models import GeodeticOrigin, SceneSpec, SunFromTime

__all__ = [
    "Bounds",
    "SceneDocuments",
    "SiteScene",
    "blur_reach_px",
    "check_held_out",
    "library_for",
    "scene_documents",
]

Bounds = tuple[float, float, float, float]
"""West, south, east and north in metres."""

# the package's ``car_park`` is the function; the module has the layout and the models
_CAR_PARK = importlib.import_module("orss.scene.recipes.car_park")
_TERMINAL = importlib.import_module("orss.scene.recipes.terminal")

OUTPUTS = (
    "radiance",
    "dn",
    "toa_reflectance",
    "surface_reflectance",
    "abundance",
    "shadow_fraction",
    "height",
    "instance_mask",
    "class_mask",
    "material_id",
)


@dataclass(frozen=True)
class SiteScene:
    """A chip's scene of a saved site, already validated: no scene file is written."""

    scene: SceneSpec
    """With this chip's seeds and sun, its scatter not expanded."""
    expanded: SceneSpec
    folder: Path
    """Where the scene's meshes and tables are."""


@dataclass(frozen=True)
class SceneDocuments:
    """Plain data of each document; the run refers to the others as ``scene.yaml``,
    ``sensor.yaml`` and ``atmosphere.yaml`` beside it."""

    scene: dict[str, Any]
    sensor: dict[str, Any]
    atmosphere: dict[str, Any]
    run: dict[str, Any]
    extent: tuple[Bounds, ...] | None = None
    """The ground the scene describes (:func:`~orss.scene.recipes.terminal.scene_bounds`);
    ground seen outside is no part of it and carries no label. ``None``: all of it."""
    site: SiteScene | None = None
    """For a site dataset; ``scene`` is then empty."""
    named_sensor: bool = False
    """The set names a sensor: the chip then records more about its bands."""


def check_held_out(spec: DatasetSpec, library: AssetLibrary) -> None:
    """Refuse held-out models that are not the recipe's vehicles in the library, or that leave
    a kind of vehicle without a model for the training splits.

    Raises:
        AssetLibraryError: naming ``held_out_assets`` and what would be valid.
    """
    held = set(spec.held_out_assets)
    present = {
        kind: [i for i in ids if i in library.assets]
        + sorted(
            i
            for i, a in library.assets.items()
            if a.plays == "vehicles" and a.kind == kind and i not in ids
        )
        for kind, ids in _CAR_PARK.VEHICLE_KINDS.items()
    }
    known = sorted(i for ids in present.values() for i in ids)
    if unknown := sorted(held - set(known)):
        raise AssetLibraryError(
            f"held_out_assets: {unknown[0]!r} is not a vehicle model the car park parks and the "
            f"library has; those are {', '.join(known)}"
        )
    for kind, ids in present.items():
        if ids and held.issuperset(ids):
            raise AssetLibraryError(
                f"held_out_assets: holds out every {kind} ({', '.join(ids)}); leave one for the "
                "training splits"
            )


def library_for(spec: DatasetSpec, split: str, library: AssetLibrary) -> AssetLibrary:
    """The assets a scene of ``split`` may use: the held-out vehicles are the only vehicles of
    ``test_assets`` and absent from every other split. Other assets are shared."""
    held = set(spec.held_out_assets)
    wanted = split == "test_assets"
    return replace(
        library,
        assets={
            name: asset
            for name, asset in library.assets.items()
            if asset.draws_as != "vehicles" or (name in held) == wanted
        },
    )


def _extent_m(draw: SceneDraw) -> tuple[float, float]:
    """Width and depth of what the image should stay on."""
    p = draw.parameters
    if draw.recipe == "terminal":
        return _TERMINAL.WIDTH_M, _TERMINAL.FENCE_NORTH_M - _TERMINAL.WATER_SOUTH_M
    if draw.recipe == "lawn":
        return float(p["width_m"]), float(p["depth_m"])  # type: ignore[arg-type]
    if p.get("layout") == "large":
        return float(p["lot_width_m"]), float(p["lot_depth_m"])  # type: ignore[arg-type]
    plan = _CAR_PARK.layout(
        CarParkParams.model_validate({"bays": p["bays"], "standard": p["standard"]})
    )
    return plan.width_m, plan.depth_m


def _label_by_asset(document: dict[str, Any]) -> None:
    """A road vehicle's class by its model, whatever recipe placed it: the same truck is a
    ``truck`` in a car park and in a terminal."""
    for entry in document["objects"].values():
        path = entry["geometry"].get("path")
        if path and entry["semantic_class"] in ("vehicle", "truck"):
            entry["semantic_class"] = road_label(path.split("/")[-2].rsplit(".", 1)[0])


def _footprint(
    spec: DatasetSpec, draw: SceneDraw, centre: tuple[float, float]
) -> list[tuple[float, float]]:
    """Where the corners of the picture meet the ground."""
    size = spec.sensor.chip_px
    camera = Camera(
        size,
        size,
        draw.view.gsd_m,
        spec.altitude_m(),
        draw.view.off_nadir_deg,
        draw.view.view_azimuth_deg,
        heading_deg=draw.view.image_top_azimuth_deg,
        target_m=(*centre, 0.0),
    )
    corners = np.array([[0.0, 0.0], [size, 0.0], [size, size], [0.0, size]])
    origin, direction = camera.rays(corners[:, 0], corners[:, 1])
    ground = origin - direction * (origin[:, 2] / direction[:, 2])[:, None]
    return [(float(x), float(y)) for x, y, _ in ground]


def _sea_m(params: Mapping[str, Any], corners: list[tuple[float, float]]) -> float:
    """How much further the water must reach for the picture to see water, not plain ground,
    beyond the usual sea. Rounded up to 10 m, so that it does not depend on the last bit."""
    far = float(params["surroundings_m"])
    south = -152.0 - far
    wide = _TERMINAL.WIDTH_M / 2 + 8.0 + far
    lowest = min(y for _, y in corners)
    need = max(south - lowest, 0.0)
    if lowest < _TERMINAL.QUAY_EDGE_M:
        need = max(need, max(abs(x) for x, _ in corners) - wide)
    return 0.0 if need <= 0 else 10.0 * math.ceil(need / 10.0) + 10.0


def _centre(
    spec: DatasetSpec, draw: SceneDraw, library: AssetLibrary | None
) -> tuple[float, float]:
    """Where the picture's centre ray meets the ground."""
    east, north = draw.view.offset_share
    if draw.view.at_quay:
        params = _TERMINAL.ContainerTerminalParams.model_validate(dict(draw.parameters))
        plan = terminal_plan(params.seed, params.site, None if library is None else library.assets)
        image = draw.view.gsd_m * spec.sensor.chip_px
        return (
            round(plan.ship_x_m + east * image, 3),
            round(_TERMINAL.QUAY_EDGE_M + north * image, 3),
        )
    width, depth = _extent_m(draw)
    return (round(east * width, 3), round(north * depth, 3))


def _scene(
    spec: DatasetSpec,
    draw: SceneDraw,
    library: AssetLibrary | None,
    parameters: Mapping[str, Any],
) -> dict[str, Any]:
    recipe = {"lawn": lawn, "terminal": container_terminal, "car_park": car_park}[draw.recipe]
    chosen = None if library is None else library_for(spec, draw.split, library)
    # recipes go to 10 m; beyond it the level of detail no longer changes
    document = dict(recipe(chosen, **parameters, pixel_m=min(draw.view.gsd_m, 10.0)))
    _label_by_asset(document)
    document["origin"] = {
        "latitude_deg": draw.sun.latitude_deg,
        "longitude_deg": 0.0,
        "height_m": 0.0,
    }
    document["sun"] = {"type": "time", "time_utc": draw.sun.time_utc}
    return document


def _named_sensor(named: SensorSpec, chip_px: int, gsd_m: float) -> dict[str, Any]:
    """The named sensor's document with its picture ``chip_px`` pixels of ``gsd_m`` square."""
    document = named.model_dump(mode="json", exclude_defaults=True)
    document |= {"kind": "sensor", "schema_version": 0}
    camera = named.camera
    if isinstance(camera, GsdCamera):
        document["camera"] = {
            "type": "gsd",
            "gsd_m": gsd_m,
            "swath_m": round(chip_px * gsd_m, 9),
        }
        return document
    focal_mm = round(named.platform.altitude_m * camera.pixel_pitch_um * 1e-3 / gsd_m, 6)
    document["camera"] |= {"focal_length_mm": focal_mm, "columns": chip_px, "rows": chip_px}
    if (aperture := named.optics.aperture_diameter_mm) is not None:
        f_number = camera.focal_length_mm / aperture
        document["optics"]["aperture_diameter_mm"] = round(focal_mm / f_number, 6)
    return document


def _sensor(spec: DatasetSpec, gsd_m: float) -> dict[str, Any]:
    if (named := spec.named_sensor()) is not None:
        return _named_sensor(named, spec.sensor.chip_px, gsd_m)
    sensor = spec.sensor
    focal_mm = round(sensor.altitude_m * sensor.pixel_pitch_um * 1e-3 / gsd_m, 6)
    return {
        "kind": "sensor",
        "schema_version": 0,
        "bands": sensor.bands.model_dump(mode="json", exclude_defaults=True) | {"type": "list"},
        "camera": {
            "type": "framing",
            "focal_length_mm": focal_mm,
            "pixel_pitch_um": sensor.pixel_pitch_um,
            "columns": sensor.chip_px,
            "rows": sensor.chip_px,
        },
        "platform": {"altitude_m": sensor.altitude_m},
        "detector": sensor.detector.model_dump(mode="json", exclude_defaults=True),
        "optics": {
            "aperture_diameter_mm": round(focal_mm / sensor.f_number, 6),
            "transmission": sensor.transmission,
            **(
                {}
                if sensor.blur is None
                else {"blur": sensor.blur.model_dump(mode="json", exclude_defaults=True)}
            ),
        },
    }


def blur_reach_px(spec: DatasetSpec) -> int:
    """Image pixels beyond a chip's sides that its camera's blur takes light from, at either
    end of ``view.gsd_m``."""
    from orss.instrument.sensor_blur import blur_from_sensor

    reach = 0
    gsd = spec.gsd_range()
    for gsd_m in (gsd.min, gsd.max):
        sensor = SensorSpec.model_validate(_sensor(spec, gsd_m))
        blur = blur_from_sensor(
            sensor, image_gsd_m=gsd_m, full_gsd_m=gsd_m, altitude_m=spec.altitude_m()
        )
        reach = max(reach, blur.margin(spec.sensor.chip_px, spec.sensor.chip_px))
    return reach


def _atmosphere(draw: SceneDraw) -> dict[str, Any]:
    air = draw.air
    return {
        "kind": "atmosphere",
        "schema_version": 0,
        "model": {
            "type": "standard_profile",
            "profile": air.profile,
            "aerosol_type": air.aerosol_type,
            "aod_550nm": air.aod_550nm,
            "water_vapour_cm": air.water_vapour_cm,
            "surface_elevation_m": 0.0,
        },
    }


def _outputs(spec: DatasetSpec) -> list[str]:
    """Without digital numbers for a named sensor that states neither noise nor aperture."""
    named = spec.named_sensor()
    if named is None or named.has_digital_numbers:
        return list(OUTPUTS)
    return [o for o in OUTPUTS if o != "dn"]


def _run(spec: DatasetSpec, draw: SceneDraw, centre: tuple[float, float]) -> dict[str, Any]:
    return {
        "kind": "run",
        "schema_version": 0,
        "scene": {"path": "scene.yaml"},
        "sensor": {"path": "sensor.yaml"},
        "atmosphere": {"path": "atmosphere.yaml"},
        "seed": draw.render_seed,
        "noise_independent": True,  # the noise layers then measure, for the release rule
        "samples_per_pixel": draw.samples_per_pixel,
        "acquisition": {
            "view_zenith_deg": draw.view.off_nadir_deg,
            "view_azimuth_deg": draw.view.view_azimuth_deg,
            "image_top_azimuth_deg": draw.view.image_top_azimuth_deg,
            "scene_centre_offset_m": list(centre),
        },
        "outputs": _outputs(spec),
    }


def _site_documents(spec: DatasetSpec, draw: SceneDraw, site: SiteModel) -> SceneDocuments:
    plan = spec.site
    assert plan is not None  # noqa: S101 - a site draw
    seeds: Mapping[str, int] = draw.parameters["scatter_seeds"]  # type: ignore[assignment]
    scene, expanded = site.with_seeds(seeds)
    if plan.vary_sun:
        # in the scene, not as the run's override, which the run would warn of
        origin = scene.origin or GeodeticOrigin(
            latitude_deg=draw.sun.latitude_deg, longitude_deg=0.0
        )
        sun = SunFromTime.model_validate({"type": "time", "time_utc": draw.sun.time_utc})
        scene = scene.model_copy(update={"origin": origin, "sun": sun})
        expanded = expanded.model_copy(update={"origin": origin, "sun": sun})
    x, y = cast("tuple[float, float]", draw.parameters["centre_m"])
    return SceneDocuments(
        scene={},
        sensor=_sensor(spec, draw.view.gsd_m),
        atmosphere=_atmosphere(draw),
        run=_run(spec, draw, (x, y)),
        named_sensor=spec.named_sensor() is not None,
        site=SiteScene(scene, expanded, site.folder),
    )


def scene_documents(
    spec: DatasetSpec,
    draw: SceneDraw,
    library: AssetLibrary | None = None,
    site: SiteModel | None = None,
) -> SceneDocuments:
    """The documents of one drawn scene. Without a library, vehicles and trees are simple
    shapes (and ``test_assets`` means nothing).

    Raises:
        AssetLibraryError: ``held_out_assets`` does not fit the library
            (:func:`check_held_out`).
    """
    if spec.recipe == "site":
        assert site is not None  # noqa: S101 - a site draw needs its site
        return _site_documents(spec, draw, site)
    if library is not None:
        check_held_out(spec, library)
    centre = _centre(spec, draw, library)
    parameters: dict[str, Any] = dict(draw.parameters)
    extent = None
    if draw.recipe == "terminal":
        if more := _sea_m(parameters, _footprint(spec, draw, centre)):
            parameters["sea_m"] = more
        model = _TERMINAL.ContainerTerminalParams.model_validate(parameters)
        extent = tuple(_TERMINAL.scene_bounds(model))
    return SceneDocuments(
        extent=extent,
        scene=_scene(spec, draw, library, parameters),
        sensor=_sensor(spec, draw.view.gsd_m),
        atmosphere=_atmosphere(draw),
        run=_run(spec, draw, centre),
        named_sensor=spec.named_sensor() is not None,
    )
