"""The four documents of a drawn scene: ordinary scene, sensor, atmosphere and run documents."""

import importlib
from dataclasses import dataclass
from typing import Any

from orss.errors import AssetLibraryError
from orss.factory.draws import SceneDraw
from orss.factory.spec import DatasetSpec
from orss.scene.recipes import CarParkParams, car_park, container_terminal, lawn
from orss.scene.recipes.assets import AssetLibrary

__all__ = ["SceneDocuments", "check_held_out", "library_for", "scene_documents"]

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
class SceneDocuments:
    """Plain data of each document; the run refers to the others as ``scene.yaml``,
    ``sensor.yaml`` and ``atmosphere.yaml`` beside it."""

    scene: dict[str, Any]
    sensor: dict[str, Any]
    atmosphere: dict[str, Any]
    run: dict[str, Any]


def check_held_out(spec: DatasetSpec, library: AssetLibrary) -> None:
    """Refuse held-out models that are not the recipe's vehicles in the library, or that leave
    a kind of vehicle without a model for the training splits.

    Raises:
        AssetLibraryError: naming ``held_out_assets`` and what would be valid.
    """
    held = set(spec.held_out_assets)
    present = {
        kind: [i for i in ids if i in library.assets]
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
    return AssetLibrary(
        {
            name: asset
            for name, asset in library.assets.items()
            if asset.category != "vehicles" or (name in held) == wanted
        }
    )


def _extent_m(draw: SceneDraw) -> tuple[float, float]:
    """Width and depth of what the image should stay on."""
    p = draw.parameters
    if draw.recipe == "terminal":
        return _TERMINAL.WIDTH_M, _TERMINAL.FENCE_NORTH_M - _TERMINAL.WATER_SOUTH_M
    if draw.recipe == "lawn":
        return float(p["width_m"]), float(p["depth_m"])  # type: ignore[arg-type]
    plan = _CAR_PARK.layout(
        CarParkParams.model_validate({"bays": p["bays"], "standard": p["standard"]})
    )
    return plan.width_m, plan.depth_m


def _scene(spec: DatasetSpec, draw: SceneDraw, library: AssetLibrary | None) -> dict[str, Any]:
    recipe = {"lawn": lawn, "terminal": container_terminal, "car_park": car_park}[draw.recipe]
    chosen = None if library is None else library_for(spec, draw.split, library)
    document = dict(recipe(chosen, **draw.parameters, pixel_m=draw.view.gsd_m))
    document["origin"] = {
        "latitude_deg": draw.sun.latitude_deg,
        "longitude_deg": 0.0,
        "height_m": 0.0,
    }
    document["sun"] = {"type": "time", "time_utc": draw.sun.time_utc}
    return document


def _sensor(spec: DatasetSpec, draw: SceneDraw) -> dict[str, Any]:
    sensor = spec.sensor
    focal_mm = round(sensor.altitude_m * sensor.pixel_pitch_um * 1e-3 / draw.view.gsd_m, 6)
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


def scene_documents(
    spec: DatasetSpec, draw: SceneDraw, library: AssetLibrary | None = None
) -> SceneDocuments:
    """The documents of one drawn scene. Without a library, vehicles and trees are simple
    shapes (and ``test_assets`` means nothing).

    Raises:
        AssetLibraryError: ``held_out_assets`` does not fit the library
            (:func:`check_held_out`).
    """
    if library is not None:
        check_held_out(spec, library)
    width, depth = _extent_m(draw)
    east, north = draw.view.offset_share
    air = draw.air
    return SceneDocuments(
        scene=_scene(spec, draw, library),
        sensor=_sensor(spec, draw),
        atmosphere={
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
        },
        run={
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
                "scene_centre_offset_m": [round(east * width, 3), round(north * depth, 3)],
            },
            "outputs": list(OUTPUTS),
        },
    )
