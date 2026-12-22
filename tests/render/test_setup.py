"""The example runs become renderers."""

from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest

from orss.errors import RenderError
from orss.render.materials import Curve
from orss.render.renderer import RenderSettings
from orss.render.setup import renderer_for_run, sun_angles_deg
from orss.scene.spec import GeodeticOrigin
from orss.services.specs.acquisition import EffectiveAcquisition
from orss.services.specs.crosscheck import load_run_bundle

pytest.importorskip("embreex", reason="the 'render' extra is not installed")

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"


class Grey:
    """Every library and class spectrum is flat; records what it is bound to."""

    bound = False
    needed_nm: tuple[float, float] | None = None

    def bind(self, needed_nm):
        self.bound, self.needed_nm = True, needed_nm

    def draw(self, class_id, rng):
        return Curve(class_id, None, np.array([0.3]))

    def spectrum(self, spectrum_id):
        return Curve(spectrum_id, None, np.array([0.3]))


@pytest.mark.parametrize("path", sorted(EXAMPLES.glob("*.run.yaml")), ids=lambda p: p.name)
def test_every_example_run_renders(path):
    bundle = load_run_bundle(path)
    resolver = Grey()
    renderer = renderer_for_run(
        bundle,
        assets_dir=(path.parent / bundle.run.scene.path).parent,
        resolver=resolver,
        settings=RenderSettings(samples_per_pixel=1, tile_size=16, max_depth=4),
    )
    low, high = resolver.needed_nm
    assert renderer.required_nm == (low, high)
    assert 300 < low < high < 2600
    assert renderer.settings.seed == bundle.run.seed
    tile = renderer.trace_tile(renderer.blocks()[0])
    block = tile.transfer([low, high])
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
