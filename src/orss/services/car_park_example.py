"""The first example a new user makes: a car park written by the ``car_park`` recipe.

It is written here, not shipped as a file, because its scene depends on the server: with an
asset library the recipe parks real vehicle models and plants real trees, whose mesh files
are copied beside the scene; without one it parks fewer simple cars and plants nothing.
"""

import os
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from orss.atmosphere.sun import solar_position
from orss.errors import AssetLibraryError
from orss.scene.recipes.assets import AssetLibrary
from orss.services.catalog import get_example
from orss.services.projects import save_document
from orss.services.recipes import asset_library, recipe_document, save_recipe
from orss.services.settling import wait_for_data

__all__ = ["CarParkExample", "save_car_park_example"]

NAME = "car_park"
"""The name of the example's scene and run."""
SENSOR = "uav_multispectral"
_SIMPLE_OCCUPANCY = 0.35
"""Share of bays with a car when the cars are simple shapes: enough to show what a car park
is, few enough that the shapes do not fill the picture. It plants no ball-shaped trees either."""

_TIME_UTC = "2024-06-21T10:30:00Z"
_LATITUDE_DEG = 51.5
_LONGITUDE_DEG = -0.1

_RUN = f"""\
kind: run
schema_version: 0
metadata:
  name: Car park example, UAV view
scene: {{path: scenes/{NAME}.yaml}}
sensor: {{path: sensors/{SENSOR}.yaml}}
atmosphere: {{preset: midlatitude_summer_clear}}
acquisition:
  time_utc: "{_TIME_UTC}"
  place: {{latitude_deg: {_LATITUDE_DEG}, longitude_deg: {_LONGITUDE_DEG}}}
  view_zenith_deg: 10
  view_azimuth_deg: 90
  sensor_altitude_m: 90
  scene_centre_offset_m: [0, 0]
seed: 11
outputs: [radiance, toa_reflectance, surface_reflectance, abundance, shadow_fraction, height, instance_id, material_id, class_mask]
"""  # noqa: E501


@dataclass(frozen=True)
class CarParkExample:
    """What was written."""

    run: str
    vehicle_models: bool
    """Real vehicle models from the asset library, rather than simple shapes."""


def save_car_park_example(
    root: str | os.PathLike[str], *, author: str, scene_only: bool = False
) -> CarParkExample:
    """Write the sensor, scene and run of the car park example into the project ``root``; with
    ``scene_only`` just the scene, for a project that has a sensor and a run of its own.

    The asset library is that of ``$ORSS_ASSET_LIBRARY``, if any. One that cannot be read,
    whole or in one of the files the scene needs, is treated as none: the example must still
    open, and the library's own commands say what is wrong with it. A library without vehicle
    models gives the simple cars, and as few of them.

    Raises:
        RevisionConflictError: the project already holds one of the documents.
    """
    wait_for_data()  # for the server's look at the asset library
    message = "From the car park example"
    sensor = get_example("sensor", SENSOR).text
    if not scene_only:
        # everything that could refuse is asked first, so that nothing is left half written
        save_document(root, "sensor", SENSOR, sensor, author=author, dry_run=True)
        save_document(root, "run", NAME, _RUN, author=author, dry_run=True)

    def scene(library: AssetLibrary | None) -> bool:
        """Save the scene; whether its cars are the library's models."""
        models = _has_vehicle_models(recipe_document("car_park", {}, library).document)
        parameters: dict[str, object] = {}
        if not models:
            parameters = {"occupancy": _SIMPLE_OCCUPANCY, "ball_trees": False}
        save_recipe(root, NAME, "car_park", parameters, author=author, library=library,
                    message=message, sun=_sun())  # fmt: skip
        return models

    try:
        library = asset_library()
        models = scene(library)
    except AssetLibraryError:
        models = scene(None)
    if not scene_only:
        save_document(root, "sensor", SENSOR, sensor, author=author, message=message)
        save_document(root, "run", NAME, _RUN, author=author, message=message)
    return CarParkExample(NAME, models)


def _has_vehicle_models(scene: Mapping[str, Any]) -> bool:
    return any(
        o.get("semantic_class") == "vehicle" and o["geometry"]["type"] == "mesh"
        for o in scene["objects"].values()
        if "geometry" in o
    )


def _sun() -> dict[str, object]:
    """The sun of the run's time and place, so that the scene and its run say the same."""
    position = solar_position(datetime.fromisoformat(_TIME_UTC), _LATITUDE_DEG, _LONGITUDE_DEG, 0.0)
    return {
        "type": "angles",
        "solar_zenith_deg": round(float(position.solar_zenith_deg), 2),
        "solar_azimuth_deg": round(float(position.solar_azimuth_deg), 2),
    }
