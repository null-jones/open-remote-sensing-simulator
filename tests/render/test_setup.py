"""The example scenes render, and the sun of a run."""

from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest
from tests.example_models import needs_models

from orss.errors import RenderError
from orss.render.camera import Camera
from orss.render.materials import Curve
from orss.render.renderer import Renderer, RenderSettings
from orss.render.scene import compile_scene
from orss.render.setup import sun_angles_deg
from orss.scene.spec import GeodeticOrigin
from orss.services.specs.acquisition import EffectiveAcquisition
from orss.services.specs.crosscheck import load_run_bundle

pytest.importorskip("embreex", reason="the 'render' extra is not installed")

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"


class Grey:
    """Every library and class spectrum is flat."""

    def draw(self, class_id, rng):
        return Curve(class_id, None, np.array([0.3]))

    def spectrum(self, spectrum_id):
        return Curve(spectrum_id, None, np.array([0.3]))


@pytest.mark.parametrize(
    "path",
    sorted(p for p in EXAMPLES.glob("*.run.yaml") if not needs_models(p.name)),
    ids=lambda p: p.name,
)
def test_every_example_scene_renders(path):
    bundle = load_run_bundle(path)
    scene = compile_scene(
        bundle.expanded_scene,
        resolver=Grey(),
        assets_dir=(path.parent / bundle.run.scene.path).parent,
    )
    settings = RenderSettings(samples_per_pixel=1, tile_size=16, max_depth=4)
    renderer = Renderer(scene, Camera(16, 16, 1.0), 30.0, 150.0, settings=settings)
    tile = renderer.trace_tile(renderer.blocks()[0])
    block = tile.transfer([450.0, 850.0])
    assert np.isfinite(block.k_dir[~tile.missed]).all()


def acquisition(**values) -> EffectiveAcquisition:
    nothing = dict.fromkeys(
        ("time_utc", "solar_zenith_deg", "solar_azimuth_deg", "earth_sun_distance_au", "place")
    )
    return EffectiveAcquisition(
        **(nothing | values),
        view_zenith_deg=0.0,
        view_azimuth_deg=0.0,
        sensor_altitude_m=100.0,
        scene_centre_offset_m=(0.0, 0.0),
    )


def test_the_sun_from_angles_or_from_time_and_place():
    given = acquisition(solar_zenith_deg=20.0, solar_azimuth_deg=10.0)
    assert sun_angles_deg(given) == (20.0, 10.0)
    place = GeodeticOrigin(latitude_deg=0.0, longitude_deg=0.0, height_m=0.0)
    # at the equator, noon at the March equinox, the sun is all but overhead
    zenith, _ = sun_angles_deg(
        acquisition(time_utc=datetime(2026, 3, 20, 12, 7, tzinfo=UTC), place=place)
    )
    assert zenith < 1.5
    with pytest.raises(RenderError, match="neither"):
        sun_angles_deg(acquisition())
