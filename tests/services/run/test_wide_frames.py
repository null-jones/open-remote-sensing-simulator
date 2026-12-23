"""WP-1.14d: runs whose frame is too wide for one view."""

from __future__ import annotations

import dataclasses
import hashlib
import math
import platform
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray
from tests.services.run.conftest import RunWriter, sensor_document

from orss.errors import SpecValidationError
from orss.instrument import band_radiance
from orss.io import Provenance, read_zarr
from orss.render.assembly import ReflectanceBackground, assemble_block, environment_from
from orss.render.transfer import TransferBlock
from orss.render.view_geometry import control_directions, pixel_geometry
from orss.services.atmosphere import AtmosphereSetup
from orss.services.run import load_run, run_file
from orss.services.run import plan as plan_module
from orss.services.run import renderer as renderer_module
from orss.services.run import views as views_module

REFLECTANCE = 0.2
#: sha256 of the radiance bytes of the narrow run below as main 2346c56 wrote them
NARROW_ON_MAIN = "e08781411f22c28dc857353791edcec3e2bfd48a8c21a4c519410648f1982eff"


def _scene(sun_azimuth_deg: float = 90.0) -> dict[str, Any]:
    return {
        "kind": "scene",
        "schema_version": 0,
        "sun": {"type": "angles", "solar_zenith_deg": 45.0, "solar_azimuth_deg": sun_azimuth_deg},
        "ground": {"material": "soil"},
        "objects": {},
        "materials": {"soil": {"reflectance": REFLECTANCE}},
    }


def _run(
    write_run: RunWriter, out: Path, sensor: dict[str, Any], **options: Any
) -> tuple[NDArray[np.float64], Provenance, list[str], Path]:
    options.setdefault("atmosphere", "midlatitude_summer_clear")
    options.setdefault("samples_per_pixel", 4)
    run = write_run(_scene(), sensor, name=f"{out.name}-run", **options)
    report = run_file(run, out, preview=False)
    with read_zarr(report.output_dir / report.product) as product:
        radiance = np.asarray(product["radiance"][...])
        provenance = product.provenance
    assert provenance is not None
    return radiance, provenance, list(report.warnings), run


def _narrow() -> dict[str, Any]:
    return sensor_document(pixels=16, gsd_m=0.5, altitude_m=2000.0)


@pytest.mark.skipif(
    (sys.platform, platform.machine()) != ("darwin", "arm64"),
    reason="the last bit of a rendered value differs between platforms",
)
def test_a_narrow_frame_keeps_the_bytes_it_had(write_run: RunWriter, tmp_path: Path) -> None:
    radiance, _, _, _ = _run(write_run, tmp_path / "out", _narrow(), atmosphere="none")
    assert hashlib.sha256(radiance.tobytes()).hexdigest() == NARROW_ON_MAIN


def test_a_narrow_frame_never_asks_for_view_tables(
    write_run: RunWriter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(*_: object) -> None:
        raise AssertionError("a narrow frame takes one view")

    monkeypatch.setattr(AtmosphereSetup, "compute_view_tables", refuse)
    _, provenance, _, _ = _run(write_run, tmp_path / "out", _narrow())
    assert provenance.extra["view_geometry"]["atmosphere_path"] == "one view for the whole frame"
    assert "taken_at_the_centre_view" not in provenance.extra["view_geometry"]


def _against_each_pixels_own_view(
    radiance: NDArray[np.float64],
    run: Path,
    pixels: list[tuple[int, int]],
    rtol: float,
) -> None:
    """Uniform ground with surroundings like it, against a solution of the atmosphere at each
    pixel's own angles."""
    bundle, _ = load_run(run)
    plan = plan_module.plan_run(bundle, run.parent)
    camera = renderer_module.render_camera(plan.camera)
    setup = plan.atmosphere
    nm = plan.grid.wavelength_nm
    for row, col in pixels:
        seen = pixel_geometry(camera, slice(row, row + 1), 0.0, 45.0, 90.0)
        geometry = dataclasses.replace(
            setup.geometry,
            view_zenith_deg=float(seen.view_zenith_deg[0, col]),
            view_azimuth_deg=float(seen.view_azimuth_deg[0, col]),
        )
        view = dataclasses.replace(setup, geometry=geometry)
        tables = view.compute_tables()
        factors = [basis.horizontal_irradiance_factor for basis in tables.sky_bases]
        direct = REFLECTANCE * math.cos(math.radians(45.0)) / math.pi
        block = TransferBlock(
            wavelength_nm=nm,
            k_dir=np.full((1, 1, nm.size), direct),
            k_sky=np.stack([np.full((1, 1, nm.size), REFLECTANCE * f / math.pi) for f in factors]),
        )
        background = ReflectanceBackground(
            name="same", wavelength_nm=nm, reflectance=np.full(nm.size, REFLECTANCE)
        )
        environment = environment_from(tables, background, image_shape=(1, 1))
        spectrum = assemble_block(block, tables, environment).radiance_w_m2_sr_nm[0, 0]
        means = band_radiance(spectrum, plan.grid, plan.band_set).mean_radiance_w_m2_sr_nm
        np.testing.assert_allclose(radiance[row, col], means, rtol=rtol, atol=0)


def _drone(pixels: int, gsd_m: float) -> dict[str, Any]:
    """35 degrees off nadir from 120 m."""
    return sensor_document(
        pixels=pixels, gsd_m=gsd_m, altitude_m=120.0, view_zenith_deg=35.0, view_azimuth_deg=270.0
    )


def test_each_pixel_of_a_wide_run_has_its_own_view(write_run: RunWriter, tmp_path: Path) -> None:
    """1 percent: the renderer's sky light at 512 samples is within 0.3 percent (standard
    error), the views differ by several."""
    around = {"name": "same", "reflectance": REFLECTANCE}
    radiance, provenance, _, run = _run(
        write_run, tmp_path / "out", _drone(8, 12.0), samples_per_pixel=512, surroundings=around
    )
    assert provenance.extra["view_geometry"]["atmosphere_path"].startswith("each pixel")
    assert list(provenance.extra["view_geometry"]["taken_at_the_centre_view"]) == [
        "the sampling-noise layers",
        "the light of the surroundings",
    ]
    _against_each_pixels_own_view(radiance, run, [(0, 0), (0, 7), (7, 0), (7, 7), (4, 4)], 1e-2)


def test_a_wide_blurred_run_takes_the_views_over_its_margin(
    write_run: RunWriter, tmp_path: Path
) -> None:
    """The margin traced for the blur moves the pixels of the frame: control points laid over
    the frame alone would give each the view of a pixel a margin away, several degrees off.
    5 percent off here. 1 percent: the blur of so smooth an image changes it by 0.25 percent."""
    sensor = _drone(8, 250.0)
    sensor["platform"]["altitude_m"] = 3000.0  # above enough air for the view to matter
    sensor["optics"]["blur"] = {"type": "parts", "gaussian_px": 0.8}
    around = {"name": "same", "reflectance": REFLECTANCE}
    radiance, provenance, _, run = _run(
        write_run, tmp_path / "out", sensor, samples_per_pixel=512, surroundings=around
    )
    assert provenance.extra["blur"]
    _against_each_pixels_own_view(radiance, run, [(0, 0), (0, 7), (7, 0), (7, 7), (4, 4)], 1e-2)


def test_a_blur_margin_beyond_70_degrees_does_not_cost_the_frame_its_views(
    write_run: RunWriter, tmp_path: Path
) -> None:
    """The frame's corners are at 67 degrees, those of the margin traced for the blur at 77;
    the margin takes the view at 70. 1 percent as for the other wide runs."""
    sensor = _drone(8, 7.0)
    sensor["platform"]["view_zenith_deg"] = 55.0
    sensor["optics"]["blur"] = {"type": "parts", "gaussian_px": 0.8}
    around = {"name": "same", "reflectance": REFLECTANCE}
    radiance, provenance, warnings, run = _run(
        write_run, tmp_path / "out", sensor, samples_per_pixel=512, surroundings=around
    )
    assert provenance.extra["view_geometry"]["atmosphere_path"].startswith("each pixel")
    assert not any("one view is used" in text for text in warnings)
    bundle, _ = load_run(run)
    traced = renderer_module.render_camera(plan_module.plan_run(bundle, run.parent).traced_camera)
    assert control_directions(traced)[2].max() > 70.0  # the margin really is beyond
    _against_each_pixels_own_view(radiance, run, [(0, 0), (0, 7), (7, 0), (7, 7), (4, 4)], 1e-2)


def test_a_frame_seen_beyond_70_degrees_is_refused(write_run: RunWriter, tmp_path: Path) -> None:
    """The centre is at 65 degrees, the far corners at 83."""
    sensor = sensor_document(pixels=16, gsd_m=20.0, altitude_m=500.0, view_zenith_deg=65.0)
    with pytest.raises(SpecValidationError, match="up to 70 degrees"):
        _run(write_run, tmp_path / "out", sensor)


def test_a_wide_frame_without_views_takes_one_and_says_why(
    write_run: RunWriter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(views_module, "MAX_VIEW_ASYMMETRY", 0.0)
    sensor = sensor_document(pixels=16, gsd_m=12.0, altitude_m=120.0)
    _, provenance, warnings, _ = _run(write_run, tmp_path / "out", sensor)
    assert provenance.extra["view_geometry"]["atmosphere_path"] == "one view for the whole frame"
    assert any("one view is used" in text and "asymmetry" in text for text in warnings)


@pytest.mark.parametrize(("gsd_m", "warns"), [(3000.0, True), (100.0, False)])
def test_a_frame_over_which_the_sun_turns_says_so(
    write_run: RunWriter, tmp_path: Path, gsd_m: float, warns: bool
) -> None:
    """16 pixels of 3 km are 48 km, 0.43 degrees of the Earth; of 100 m, 0.014 degrees."""
    sensor = sensor_document(pixels=16, gsd_m=gsd_m, altitude_m=600_000.0)
    _, _, warnings, _ = _run(write_run, tmp_path / "out", sensor, atmosphere="none")
    assert any(text.startswith("sun: its zenith angle differs") for text in warnings) == warns


def test_a_wide_frame_says_when_its_views_are_in_the_cache(
    write_run: RunWriter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WP-1.14d: a wide frame keeps one entry for each lattice view, not the frame's own."""
    monkeypatch.setenv("ORSS_TABLE_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("ORSS_ATMOSPHERE_WORKERS", "1")
    sensor = sensor_document(pixels=8, gsd_m=2.0, altitude_m=20.0)
    run = write_run(_scene(), sensor, atmosphere="midlatitude_summer_clear", samples_per_pixel=2)
    said: list[str] = []
    for name in ("first", "second"):
        run_file(
            run,
            tmp_path / name,
            progress=lambda _, stage: said.append(stage) if "atmosphere" in stage else None,
        )
    assert said[0].startswith("computing the atmosphere")
    assert said[-1] == "reading the atmosphere from the cache"
