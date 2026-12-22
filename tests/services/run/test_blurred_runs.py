"""WP-1.7d: blur and coarser bands through whole runs.

Oracles: the block structure of a coarse band; a uniform scene (which no blur changes); the
unblurred run of the same scene, whose pixel grid the traced margin must not move; and the same
run in other strips and tile orders.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from orss.errors import SpecValidationError
from orss.instrument import measure_edge_mtf
from orss.io import read_zarr
from orss.services.geometry import check_run_file
from orss.services.run import pipeline, run_file, run_simulation
from orss.services.run.api import load_run_bundle
from orss.services.run.estimate import estimate_run

from .conftest import RunWriter, files_of, plate_scene, sensor_document

OUTPUTS = ["radiance", "toa_reflectance", "surface_reflectance", "dn", "class_mask"]
#: not square, and neither side a multiple of the 2 pixel blocks
ROWS, COLS = 21, 25


def _scene() -> dict[str, Any]:
    scene = plate_scene(0.1)
    scene["materials"]["white"] = {"reflectance": 0.8}
    scene["objects"] = {
        "slab": {
            "geometry": {"type": "box", "size_m": [1.4, 1.4, 0.05]},
            "material": "white",
            "semantic_class": "building",
            "instance_id": 1,
        }
    }
    return scene


def _sensor(blur: dict[str, Any] | None, native: float | None = None) -> dict[str, Any]:
    sensor = sensor_document(gsd_m=0.25, detector={"integration_time_s": 0.00002})
    sensor["camera"] = {  # 0.25 m at 500 m: 10 um / 20 mm
        "type": "framing",
        "focal_length_mm": 20.0,
        "pixel_pitch_um": 10.0,
        "columns": COLS,
        "rows": ROWS,
    }
    if blur is not None:
        sensor["optics"]["blur"] = blur
    if native is not None:
        sensor["bands"]["items"][2]["native_gsd_m"] = native
    return sensor


def _run(
    write_run: RunWriter,
    tmp_path: Path,
    name: str,
    sensor: dict[str, Any],
    scene: dict[str, Any] | None = None,
    **options: Any,
) -> Path:
    path = write_run(
        scene or _scene(),
        sensor,
        name=f"case-{name}",
        samples_per_pixel=8,
        outputs=OUTPUTS,
    )
    out = tmp_path / name
    if options:
        run_simulation(load_run_bundle(path), path.parent, out, **options)
    else:
        run_file(path, out)
    return out


def _read(out: Path, name: str) -> Any:
    return np.asarray(read_zarr(out / "product.zarr")[name].read_block(slice(None), slice(None)))


def _summary(out: Path) -> dict[str, Any]:
    return dict(json.loads((out / "summary.json").read_text()))


BLUR = {"type": "parts", "gaussian_px": 0.8}


def test_a_blurred_coarse_run(write_run: RunWriter, tmp_path: Path) -> None:
    sharp = _run(write_run, tmp_path, "sharp", _sensor(None))
    soft = _run(write_run, tmp_path, "soft", _sensor(BLUR, native=0.5))
    for name in [*OUTPUTS, "radiance_noise_560nm"]:
        assert _read(soft, name).shape[:2] == (ROWS, COLS), name

    before = np.asarray(_read(sharp, "radiance"), np.float64)
    after = np.asarray(_read(soft, "radiance"), np.float64)
    # the step at the slab's side is spread: the largest step between neighbours falls
    for band in (0, 1):
        assert (
            np.abs(np.diff(after[10, :, band])).max()
            < 0.7 * np.abs(np.diff(before[10, :, band])).max()
        )
    # nothing moved: each edge of the slab stays where it was (half way up the step)
    for profiles in (
        [i[10, :, 0] for i in (before, after)],
        [i[:, 12, 0] for i in (before, after)],
    ):
        middle = [
            np.average(np.arange(p.size - 1) + 1, weights=np.abs(np.diff(p))) for p in profiles
        ]
        assert middle[1] == pytest.approx(middle[0], abs=0.15)
    # DN are those of the blurred light, and the noise estimate is that of the blurred image
    steps = [np.abs(np.diff(_read(o, "dn")[10, :, 0].astype(float))).max() for o in (sharp, soft)]
    assert steps[1] < 0.7 * steps[0]
    noise = [_read(o, "radiance_noise_560nm").astype(float).mean() for o in (sharp, soft)]
    assert noise[1] < 0.8 * noise[0]
    # truth is geometric: the same classes but for the random camera samples of edge pixels
    assert (_read(soft, "class_mask") == _read(sharp, "class_mask")).mean() > 0.97

    # the coarse band: whole blocks from the top left, radiance, DN and flags alike
    for name in ("radiance", "toa_reflectance", "dn", "saturated"):
        band = _read(soft, name)[:, :, 2]
        blocks = np.repeat(np.repeat(band[::2, ::2], 2, 0), 2, 1)[:ROWS, :COLS]
        np.testing.assert_array_equal(band, blocks, err_msg=name)
    fine = _read(soft, "surface_reflectance")[:, :, 2]
    assert not np.array_equal(fine[:, 1:-1:2], fine[:, 2::2])  # labels keep the image grid

    said = _summary(soft)["blur_mtf"]
    assert said
    assert all(t.startswith("MTF at Nyquist, stated ") for t in said)
    product = read_zarr(soft / "product.zarr")
    assert product["radiance"].bands.native_gsd_m == (0.25, 0.25, 0.5)  # type: ignore[union-attr]
    assert "blur" in product["radiance"].description
    record = product.provenance.extra["blur"]
    assert list(record["block_px"]) == [1, 1, 2]
    assert record["margin_px"] >= record["kernel_half_width_px"] + 1
    # MTF at the band's own Nyquist: exp(-2 (pi sigma f)^2) |sinc(f B)|, sigma = 0.8 B pixels
    for block, stated in zip([1, 1, 2], record["mtf_at_native_nyquist"], strict=True):
        f = 0.5 / block
        expected = np.exp(-2 * (np.pi * 0.8 * block * f) ** 2) * np.sinc(f * block)
        assert stated == pytest.approx([expected, expected], rel=1e-9, abs=0)
    assert not _summary(soft)["warnings"] or "optics.blur" not in str(_summary(soft)["warnings"])


def test_a_uniform_scene_is_unchanged(write_run: RunWriter, tmp_path: Path) -> None:
    """Without an atmosphere every pixel of a flat grey ground has the same radiance."""
    sharp = _run(write_run, tmp_path, "sharp", _sensor(None), plate_scene(0.3))
    soft = _run(write_run, tmp_path, "soft", _sensor(BLUR, native=0.5), plate_scene(0.3))
    np.testing.assert_allclose(_read(soft, "radiance"), _read(sharp, "radiance"), rtol=1e-6)


def test_the_products_do_not_depend_on_strips_or_tile_order(
    write_run: RunWriter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """(The tile *size* is part of the renderer's random numbers, blurred or not.)"""

    def backwards(windows: Sequence[Any]) -> list[Any]:
        return list(reversed(windows))

    sensor = _sensor(BLUR, native=0.5)
    whole = _run(write_run, tmp_path, "whole", sensor)
    monkeypatch.setattr(pipeline, "STRIP_BYTES", 1)  # one row at a time
    pieces = _run(write_run, tmp_path, "pieces", sensor, tile_order=backwards)
    for name in [*OUTPUTS, "saturated", "radiance_noise_560nm", "radiance_noise_840nm"]:
        np.testing.assert_array_equal(_read(pieces, name), _read(whole, name), err_msg=name)


def test_without_a_statement_the_product_is_as_before_and_the_run_says_so(
    write_run: RunWriter, tmp_path: Path
) -> None:
    """A blur of nothing states what a silent document does not: the same arrays, and only the
    silent one warns, in the summary and not in the product."""
    silent = _run(write_run, tmp_path, "silent", _sensor(None))
    stated = _run(write_run, tmp_path, "stated", _sensor({"type": "parts"}))
    for name in OUTPUTS:
        np.testing.assert_array_equal(_read(silent, name), _read(stated, name), err_msg=name)
    said = [w for w in _summary(silent)["warnings"] if "optics.blur" in w]
    assert len(said) == 1
    assert any(n.startswith("Sharpness:") for n in _summary(silent)["key_warnings"])
    product = read_zarr(silent / "product.zarr")
    assert "blur" not in product.provenance.extra
    assert "optics.blur" not in json.dumps(product.provenance.to_dict())
    assert product["radiance"].bands.native_gsd_m is None  # type: ignore[union-attr]
    assert files_of(silent / "product.zarr").keys() == files_of(stated / "product.zarr").keys()


def test_a_slanted_edge_through_a_run_has_the_stated_mtf(
    write_run: RunWriter, tmp_path: Path
) -> None:
    """Oracle: the closed form, Gaussian times the pixel's sinc along the edge's normal. The
    edge is a large plate turned 5 degrees; 64 samples on a jittered grid. Within 0.02 at and
    below Nyquist (render noise; non-negative taps follow a blur this wide within 0.002)."""
    scene = plate_scene(0.1)
    scene["materials"]["white"] = {"reflectance": 0.6}
    scene["objects"] = {
        "plate": {
            "geometry": {"type": "plane", "size_m": [40, 80]},
            "transform": {"translation_m": [-20.0, 0, 0.001], "rotation_deg": [0, 0, 5]},
            "material": "white",
            "semantic_class": "building",
            "instance_id": 1,
        }
    }
    path = write_run(
        scene,
        sensor_document(pixels=64, gsd_m=0.25)
        | {"optics": {"blur": {"type": "parts", "gaussian_px": 1.0}}},
        samples_per_pixel=64,
        outputs=["radiance"],
    )
    run_file(path, tmp_path / "out")
    edge = measure_edge_mtf(_read(tmp_path / "out", "radiance")[:, :, 1])
    assert edge.angle_deg == pytest.approx(5.0, abs=0.1)
    f = np.array([0.125, 0.25, 0.375, 0.5])
    a = np.radians(edge.angle_deg)
    pixel = np.sinc(f * np.cos(a)) * np.sinc(f * np.sin(a))
    np.testing.assert_allclose(edge.mtf(f), pixel * np.exp(-2 * (np.pi * 1.0 * f) ** 2), atol=0.02)


def test_check_says_what_the_stated_blur_reaches(write_run: RunWriter) -> None:
    stated = {"type": "mtf_at_nyquist", "across_track": 0.25, "along_track": 0.25}
    path = write_run(_scene(), _sensor(stated | {"mtf_tolerance": 0.02}))
    (warning,) = [w for w in check_run_file(path).warnings if w.path == "/optics/blur"]
    assert warning.message.startswith("Every band is sharper than stated")
    assert "mtf_tolerance 0.02" in warning.message
    default = write_run(_scene(), _sensor(stated), name="default")
    assert not [w for w in check_run_file(default).warnings if w.path == "/optics/blur"]
    wide = write_run(_scene(), _sensor({"type": "parts", "gaussian_px": 1.0}), name="wide")
    assert not [w for w in check_run_file(wide).warnings if w.path == "/optics/blur"]


def test_a_blur_too_narrow_for_the_pixels_is_said_by_the_run_and_recorded(
    write_run: RunWriter, tmp_path: Path
) -> None:
    """Also: an input hash that a blur changes, more scratch for a margin, and progress from
    the blurring through which a run can be stopped."""
    stated = {"type": "mtf_at_nyquist", "across_track": 0.25, "along_track": 0.25}
    narrow = _sensor(stated | {"mtf_tolerance": 0.02})
    out = _run(write_run, tmp_path, "narrow", narrow)
    assert [w for w in _summary(out)["warnings"] if "sharper than stated" in w]
    record = read_zarr(out / "product.zarr").provenance.extra["blur"]
    stated_at = np.array(record["mtf_at_native_nyquist"])
    assert (np.array(record["kernel_mtf_at_native_nyquist"]) > stated_at + 0.02).all()

    plain = _run(write_run, tmp_path, "plain", _sensor(None))
    hashes = [read_zarr(o / "product.zarr").provenance.input_documents_hash for o in (plain, out)]
    assert hashes[0] != hashes[1]

    wide = _sensor({"type": "parts", "gaussian_px": 2.0})
    paths = [
        write_run(_scene(), s, name=n, outputs=OUTPUTS)
        for n, s in (("a", _sensor(None)), ("b", wide))
    ]
    before, after = (estimate_run(load_run_bundle(p)) for p in paths)
    margin = 4  # at least: 2 sigma of 2 pixels
    grown = (ROWS + 2 * margin) * (COLS + 2 * margin) / (ROWS * COLS)
    assert after.scratch_bytes > grown * before.scratch_bytes
    assert after.time_s > before.time_s

    class StopError(Exception):
        pass

    def stop(fraction: float, stage: str) -> None:
        if "blur" in stage:
            raise StopError(stage)

    with pytest.raises(StopError, match="sensor's blur"):
        run_simulation(load_run_bundle(paths[1]), paths[1].parent, tmp_path / "s", progress=stop)


def test_what_cannot_be_simulated_is_reported_at_its_field(write_run: RunWriter) -> None:
    for sensor, path in [
        (_sensor(None, native=0.3), "/bands/items/2/native_gsd_m"),
        (_sensor({"type": "parts", "gaussian_px": 12.0}), "/optics/blur"),
    ]:
        written = write_run(_scene(), sensor, name=path.replace("/", "_"))
        bundle = load_run_bundle(written)
        with pytest.raises(SpecValidationError) as caught:
            estimate_run(bundle)
        assert [i.path for i in caught.value.issues] == [path]
