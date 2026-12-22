"""The first example a new user makes: a car park written by the ``car_park`` recipe.

It is written here, not shipped as a file, because its scene depends on the server: with an
asset library the recipe parks real vehicle models and plants real trees, whose mesh files
are copied beside the scene; without one it parks fewer simple cars and plants nothing.
"""

import os
from dataclasses import dataclass

from orss.errors import AssetLibraryError
from orss.services.catalog import get_example
from orss.services.projects import save_document
from orss.services.recipes import asset_library, save_recipe

__all__ = ["CarParkExample", "save_car_park_example"]

NAME = "car_park"
"""The name of the example's scene and run."""
SENSOR = "uav_multispectral"
_SIMPLE_OCCUPANCY = 0.35
"""Share of bays with a car when the cars are simple shapes: enough to show what a car park
is, few enough that the shapes do not fill the picture. It plants no ball-shaped trees either."""

_RUN = f"""\
kind: run
schema_version: 0
metadata:
  name: Car park example, UAV view
scene: {{path: scenes/{NAME}.yaml}}
sensor: {{path: sensors/{SENSOR}.yaml}}
atmosphere: {{preset: midlatitude_summer_clear}}
acquisition:
  time_utc: "2024-06-21T10:30:00Z"
  place: {{latitude_deg: 51.5, longitude_deg: -0.1}}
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


def save_car_park_example(root: str | os.PathLike[str], *, author: str) -> CarParkExample:
    """Write the sensor, scene and run of the car park example into the project ``root``.

    The asset library is that of ``$ORSS_ASSET_LIBRARY``, if any. One that cannot be read is
    treated as none: the example must still open, and the library's own commands say what is
    wrong with it.

    Raises:
        RevisionConflictError: the project already holds one of the documents.
    """
    try:
        library = asset_library()
    except AssetLibraryError:
        library = None
    message = "From the car park example"
    sensor = get_example("sensor", SENSOR).text
    save_document(root, "sensor", SENSOR, sensor, author=author, message=message)
    parameters: dict[str, object] = {}
    if library is None:
        parameters = {"occupancy": _SIMPLE_OCCUPANCY, "ball_trees": False}
    save_recipe(root, NAME, "car_park", parameters, author=author, library=library,
                message=message)  # fmt: skip
    save_document(root, "run", NAME, _RUN, author=author, message=message)
    return CarParkExample(NAME, library is not None)
