"""From a run's documents to a :class:`~orss.render.renderer.Renderer`.

    bundle = load_run_bundle(path)
    renderer = renderer_for_run(bundle, assets_dir=scene_directory, sky_bases=tables.sky_bases)

The sun, view and altitude are the run's effective ones
(:class:`~orss.services.specs.acquisition.EffectiveAcquisition`).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

from orss.atmosphere.model import SkyBasis
from orss.atmosphere.sun import solar_position
from orss.errors import RenderError
from orss.instrument.spec.models import CORE_SUPPORT_LOG2
from orss.render.camera import camera_from_sensor
from orss.render.renderer import Renderer, RenderSettings
from orss.render.scene import SpectrumResolver, compile_scene

if TYPE_CHECKING:
    from orss.services.specs.acquisition import EffectiveAcquisition
    from orss.services.specs.crosscheck import RunBundle

__all__ = ["renderer_for_run", "sun_angles_deg"]


def sun_angles_deg(acquisition: EffectiveAcquisition) -> tuple[float, float]:
    """(zenith, azimuth) of the sun, computed from time and place when the run gives a time."""
    if acquisition.solar_zenith_deg is not None and acquisition.solar_azimuth_deg is not None:
        return acquisition.solar_zenith_deg, acquisition.solar_azimuth_deg
    time, place = acquisition.time_utc, acquisition.place
    if time is None or place is None:
        raise RenderError("the run gives neither sun angles nor a time and place")
    position = solar_position(time, place.latitude_deg, place.longitude_deg, place.height_m)
    return float(position.solar_zenith_deg), float(position.solar_azimuth_deg)


def renderer_for_run(
    bundle: RunBundle,
    *,
    assets_dir: Path | None = None,
    sky_bases: Sequence[SkyBasis] | None = None,
    resolver: SpectrumResolver | None = None,
    settings: RenderSettings | None = None,
) -> Renderer:
    """A renderer of the run's expanded scene.

    ``assets_dir`` is the directory of the scene document (for mesh files); ``sky_bases`` the
    atmosphere tables' bases; ``resolver`` supplies ``class`` and ``library`` spectra. The
    run's seed replaces ``settings.seed`` and also draws the spectra. A resolver that does
    not yet know the run's wavelengths is bound to what the sensor's bands need; a spectrum
    missing there is an error, one missing elsewhere is listed in ``renderer.issues``.
    """
    acquisition = bundle.acquisition
    zenith, azimuth = sun_angles_deg(acquisition)
    if not zenith < 90:
        raise RenderError(f"the sun is below the horizon (zenith {zenith:.1f} degrees)")
    camera = camera_from_sensor(
        bundle.sensor,
        view_zenith_deg=acquisition.view_zenith_deg,
        view_azimuth_deg=acquisition.view_azimuth_deg,
        altitude_m=acquisition.sensor_altitude_m,
        scene_centre_offset_m=acquisition.scene_centre_offset_m,
    )
    bands = bundle.sensor.band_table()
    required = (
        float(min(b.support_nm(CORE_SUPPORT_LOG2)[0] for b in bands)),
        float(max(b.support_nm(CORE_SUPPORT_LOG2)[1] for b in bands)),
    )
    if not getattr(resolver, "bound", True):
        resolver.bind(required)  # type: ignore[union-attr]
    scene = compile_scene(
        bundle.expanded_scene, seed=bundle.run.seed, resolver=resolver, assets_dir=assets_dir
    )
    settings = replace(settings or RenderSettings(), seed=bundle.run.seed)
    return Renderer(scene, camera, zenith, azimuth, sky_bases, settings, required_nm=required)
