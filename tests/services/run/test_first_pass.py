"""WP-1.17 step 5: a streamed run that states no surroundings takes them from a first pass,
and says how far off that can have left the radiance."""

from __future__ import annotations

import dataclasses
import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from orss.io import read_zarr, zarr_io
from orss.services.run import estimate as estimate_module
from orss.services.run import first_pass, streamed
from orss.services.run import renderer as run_renderer
from orss.services.run.api import run_file, run_simulation
from orss.services.run.estimate import estimate_run, first_pass_size
from orss.services.specs.crosscheck import load_run_bundle

from .conftest import RunWriter, plate_scene, sensor_document
from .test_glint_run import _glazed, _mirrored_scene


def test_the_size_of_the_first_pass() -> None:
    # 2 % of the samples of a large run, at most 4 million, at 16 per pixel
    rows, columns, spp = first_pass_size(4000, 4000, 64, glint=False)
    assert spp == 16
    assert rows * columns * spp == pytest.approx(4_000_000, rel=0.01, abs=0)
    rows, columns, spp = first_pass_size(1000, 2000, 32, glint=False)
    assert rows * columns * spp == pytest.approx(1_280_000, rel=0.01, abs=0)
    assert columns == pytest.approx(2 * rows, abs=2)
    # never more pixels than the frame, never more samples than the run
    assert first_pass_size(20, 30, 4, glint=False) == (20, 30, 4)
    # glass or metal: the frame itself, at 4 samples
    assert first_pass_size(4000, 4000, 64, glint=True) == (4000, 4000, 4)
    assert first_pass_size(40, 50, 2, glint=True) == (40, 50, 2)


def _contrasted() -> dict[str, Any]:
    """Dark ground with a snow-like slab: surroundings unlike most of the pixels."""
    scene = plate_scene(0.05)
    scene["materials"]["white"] = {"reflectance": 0.85}
    scene["objects"] = {
        "slab": {
            "geometry": {"type": "box", "size_m": [60.0, 40.0, 2.0]},
            "material": "white",
            "semantic_class": "building",
            "instance_id": 1,
        }
    }
    return scene


def _radiance(out: Path) -> np.ndarray[Any, Any]:
    with read_zarr(out / "product.zarr") as product:
        layer = product["radiance"]
        return np.asarray(layer.read_block(slice(None), slice(None)), np.float64)


def _compare(tmp_path: Path, path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Run whole and streamed; assert the criteria; return the streamed summary."""
    run_file(path, tmp_path / "whole")
    monkeypatch.setattr(estimate_module, "STREAM_ABOVE_BYTES", 0)
    run_file(path, tmp_path / "blocks")
    whole, blocks = _radiance(tmp_path / "whole"), _radiance(tmp_path / "blocks")
    error = np.abs(blocks - whole)
    assert (error / whole).max() < 1e-3
    summary: dict[str, Any] = json.loads((tmp_path / "blocks" / "summary.json").read_text())
    record = summary["surroundings_first_pass"]
    bound = np.array(record["radiance_error_bound_w_m2_sr_nm"])
    # never below what is observed, in any pixel and band; 1e-6 for the float32 layers
    assert (error.max(axis=(0, 1)) <= bound + 1e-6 * whole.max(axis=(0, 1))).all()
    share = bound / blocks.mean(axis=(0, 1))
    assert record["of_band_mean_radiance"] == pytest.approx(share, rel=1e-6, abs=0)
    assert record["largest_of_band_mean_radiance"] == pytest.approx(share.max(), rel=1e-6, abs=0)
    # and as a share of a dark pixel, the 1st percentile of each band, from at most 65 536
    # pixels taken regularly; rel 1e-6 for numpy interpolating in float32 or float64
    every = math.ceil(math.sqrt(blocks.shape[0] * blocks.shape[1] / 65_536))
    dark = np.percentile(blocks[::every, ::every].reshape(-1, blocks.shape[-1]), 1.0, axis=0)
    assert record["dark_pixel_radiance_w_m2_sr_nm"] == pytest.approx(dark, rel=1e-6, abs=0)
    assert record["of_dark_pixel_radiance"] == pytest.approx(bound / dark, rel=1e-6, abs=0)
    assert record["largest_of_dark_pixel_radiance"] == pytest.approx(
        (bound / dark).max(), rel=1e-6, abs=0
    )
    with read_zarr(tmp_path / "blocks" / "product.zarr") as product:
        extra = product.provenance.extra
    stored = extra["surroundings_first_pass"]
    assert {k: list(v) if isinstance(v, tuple) else v for k, v in stored.items()} == record
    assert "first pass" in extra["assembly"]["environment"]
    return summary


@pytest.mark.parametrize("view_zenith_deg", [0.0, 20.0])
def test_radiance_with_a_first_pass_is_within_one_in_a_thousand(
    write_run: RunWriter,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    view_zenith_deg: float,
) -> None:
    # fewer samples than a real first pass gets: 40 000, so that it is visibly smaller
    monkeypatch.setattr(estimate_module, "_FIRST_PASS_SAMPLES", (40_000, 40_000))
    path = write_run(
        _contrasted(),
        sensor_document(pixels=300, view_zenith_deg=view_zenith_deg),
        atmosphere="midlatitude_summer_clear",
        samples_per_pixel=16,
        outputs=["radiance"],
        noise_estimate=False,
    )
    summary = _compare(tmp_path, path, monkeypatch)
    record = summary["surroundings_first_pass"]
    assert record["rows"] * record["columns"] < 300 * 300 / 4
    assert record["largest_of_band_mean_radiance"] > 0  # the two means do differ
    assert not any("first pass" in w for w in summary["warnings"])


def test_with_glass_the_first_pass_is_made_at_full_size(
    write_run: RunWriter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(run_renderer, "compile_scene", _glazed)
    path = write_run(
        _mirrored_scene(),
        sensor_document(pixels=96),
        atmosphere="midlatitude_summer_clear",
        samples_per_pixel=16,
        outputs=["radiance"],
        noise_estimate=False,
    )
    summary = _compare(tmp_path, path, monkeypatch)
    record = summary["surroundings_first_pass"]
    assert (record["rows"], record["columns"], record["samples_per_pixel"]) == (96, 96, 4)
    assert summary["glint"]["pixels"] > 0


def test_a_first_pass_that_is_far_off_is_said(
    write_run: RunWriter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(estimate_module, "STREAM_ABOVE_BYTES", 0)
    monkeypatch.setattr(estimate_module, "_FIRST_PASS_SAMPLES", (16, 16))  # one pixel
    monkeypatch.setattr(estimate_module, "_FIRST_PASS_SHARE", 0.0)
    path = write_run(
        _contrasted(),
        sensor_document(pixels=96),
        atmosphere="midlatitude_summer_clear",
        outputs=["radiance"],
        noise_estimate=False,
    )
    run_file(path, tmp_path / "out")
    summary = json.loads((tmp_path / "out" / "summary.json").read_text())
    assert summary["surroundings_first_pass"]["largest_of_band_mean_radiance"] > 1e-3
    for said in (summary["warnings"], summary["key_warnings"]):
        assert any("first pass" in note for note in said)


def test_the_same_bytes_for_any_order_with_a_first_pass(
    write_run: RunWriter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(estimate_module, "STREAM_ABOVE_BYTES", 0)
    path = write_run(
        _contrasted(),
        sensor_document(pixels=200),
        atmosphere="midlatitude_summer_clear",
        samples_per_pixel=4,
        outputs=["radiance", "dn"],
        noise_estimate=False,
    )

    def backwards(windows: Sequence[Any]) -> list[Any]:
        return list(windows)[::-1]

    def files(out: str, **options: Any) -> dict[str, bytes]:
        run_simulation(load_run_bundle(path), path.parent, tmp_path / out, **options)
        store = tmp_path / out / "product.zarr"
        return {str(p.relative_to(store)): p.read_bytes() for p in store.rglob("*") if p.is_file()}

    assert files("a") == files("b", tile_order=backwards)


def test_the_warning_goes_by_the_dark_pixel_and_the_record_says_what_dn_are(
    write_run: RunWriter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(estimate_module, "STREAM_ABOVE_BYTES", 0)
    monkeypatch.setattr(estimate_module, "_FIRST_PASS_SAMPLES", (400, 400))
    path = write_run(
        _contrasted(),
        sensor_document(pixels=200),
        atmosphere="midlatitude_summer_clear",
        samples_per_pixel=4,
        outputs=["radiance", "dn"],
        noise_estimate=False,
    )

    def summary(out: str) -> dict[str, Any]:
        run_file(path, tmp_path / out)
        found: dict[str, Any] = json.loads((tmp_path / out / "summary.json").read_text())
        return found

    record = summary("a")["surroundings_first_pass"]
    mean, dark = record["largest_of_band_mean_radiance"], record["largest_of_dark_pixel_radiance"]
    assert dark > 1.2 * mean > 0  # dark ground beside a bright slab
    assert "the same statistics, not the same numbers" in record["digital_numbers"]
    # a threshold between the two: the dark pixel is what counts
    monkeypatch.setattr(streamed, "_SURROUNDINGS_WARNING", (mean + dark) / 2)
    warned = summary("b")
    for said in (warned["warnings"], warned["key_warnings"]):
        assert any("of its own value" in note for note in said)


def test_the_dark_pixel_of_a_large_frame_is_taken_from_a_regular_sample(
    write_run: RunWriter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(estimate_module, "STREAM_ABOVE_BYTES", 0)
    monkeypatch.setattr(streamed, "DARK_SAMPLE_PIXELS", 1000)  # every 10th of 300 each way
    # chunks of 32 pixels a side, which 10 does not divide
    monkeypatch.setattr(zarr_io, "MAX_DEFAULT_CHUNK_BYTES", 32 * 32 * 3 * 4)
    path = write_run(
        _contrasted(),
        sensor_document(pixels=300),
        atmosphere="midlatitude_summer_clear",
        samples_per_pixel=2,
        outputs=["radiance"],
        noise_estimate=False,
    )
    run_file(path, tmp_path / "out")
    summary = json.loads((tmp_path / "out" / "summary.json").read_text())
    record = summary["surroundings_first_pass"]
    assert "every pixel step of 10" in record["dark_pixel"]
    sample = _radiance(tmp_path / "out")[::10, ::10].reshape(-1, 3)
    dark = np.percentile(sample, 1.0, axis=0)
    assert record["dark_pixel_radiance_w_m2_sr_nm"] == pytest.approx(dark, rel=1e-6, abs=0)


def test_the_full_size_pass_for_glass_is_in_the_estimate(
    write_run: RunWriter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(estimate_module, "STREAM_ABOVE_BYTES", 0)

    def seconds(material: dict[str, Any], name: str) -> float:
        scene = _contrasted()
        scene["materials"]["white"] = material
        path = write_run(scene, sensor_document(pixels=600), name=name, samples_per_pixel=16)
        return estimate_run(load_run_bundle(path)).typical_s

    matt, glass = seconds({"reflectance": 0.8}, "matt"), seconds({"type": "glass"}, "glass")
    reduced = math.prod(first_pass_size(600, 600, 16, False))
    full = math.prod(first_pass_size(600, 600, 16, True))
    assert full == 600 * 600 * 4
    # 5e5 camera samples a second (estimate._SAMPLES_PER_S)
    assert glass - matt == pytest.approx((full - reduced) / 5e5, rel=1e-6, abs=0)


def test_progress_is_told_during_the_first_pass(
    write_run: RunWriter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(estimate_module, "STREAM_ABOVE_BYTES", 0)
    monkeypatch.setattr(run_renderer, "compile_scene", _glazed)
    path = write_run(_mirrored_scene(), sensor_document(pixels=300), samples_per_pixel=8)
    told: list[tuple[float, str]] = []
    run_simulation(
        load_run_bundle(path),
        path.parent,
        tmp_path / "out",
        progress=lambda fraction, stage: told.append((fraction, stage)),
    )
    during = [fraction for fraction, stage in told if stage.startswith("first pass")]
    assert len(during) > 1
    fractions = [fraction for fraction, _ in told]
    assert fractions == sorted(fractions)
    # 4 of the 4 + 8 samples are the pass's
    assert max(during) < 0.1 + 0.85 / 3
    assert min(f for f, stage in told if stage.startswith("rendering")) == pytest.approx(
        0.1 + 0.85 / 3, rel=1e-6, abs=0
    )


def test_c5_the_first_pass_draws_from_a_seed_of_its_own(
    write_run: RunWriter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WP-1.16h (fault s06 of the review of WP-1.16g)."""
    seeds: list[int] = []
    inner = run_renderer._PathHistories.variant

    def spy(self: Any, camera: Any, spp: int, seed: int, wavelength_nm: Any) -> Any:
        seeds.append(seed)
        return inner(self, camera, spp, seed, wavelength_nm)

    monkeypatch.setattr(run_renderer._PathHistories, "variant", spy)
    monkeypatch.setattr(estimate_module, "STREAM_ABOVE_BYTES", 0)
    path = write_run(_contrasted(), sensor_document(pixels=32), seed=5)
    run_file(path, tmp_path / "out")
    wanted = np.random.SeedSequence([5, first_pass.SEED_TAG]).generate_state(1, np.uint64)
    assert seeds == [int(wanted[0])]


def test_c5_the_error_bound_is_taken_at_the_largest_sky_transfer(
    write_run: RunWriter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WP-1.16h (fault s03). No plain scene returns more isotropic sky than it gets, so every
    tile's is tripled here."""
    largest: list[float] = []
    taken: list[float] = []
    render = run_renderer._PathHistories.render
    bound = streamed.error_bound

    def brighter(self: Any, window: Any) -> Any:
        tile = render(self, window)
        k_sky = tile.transfer.k_sky * 3.0
        largest.append(float(np.nanmax(k_sky[0])))
        return dataclasses.replace(tile, transfer=dataclasses.replace(tile.transfer, k_sky=k_sky))

    def spy(*args: Any) -> Any:
        taken.append(args[-1])
        return bound(*args)

    monkeypatch.setattr(run_renderer._PathHistories, "render", brighter)
    monkeypatch.setattr(streamed, "error_bound", spy)
    monkeypatch.setattr(estimate_module, "STREAM_ABOVE_BYTES", 0)
    path = write_run(_contrasted(), sensor_document(pixels=32))
    run_file(path, tmp_path / "out")
    assert max(largest) > 1.5
    assert taken == [pytest.approx(max(largest), rel=1e-12, abs=0)]
