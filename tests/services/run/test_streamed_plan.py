"""WP-1.17: what a streamed run is planned to take: its memory is never below what runs of
that shape have peaked at, and unfinished chunks are counted only where there are some."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from orss.services.run import estimate as estimate_module
from orss.services.run.estimate import estimate_run
from orss.services.run.plan import plan_run
from orss.services.specs.crosscheck import load_run_bundle

from .conftest import RunWriter, band_list, plate_scene, sensor_document


def _bands(count: int) -> dict[str, Any]:
    if count > 9:
        return {
            "type": "regular",
            "start_nm": 400.0,
            "stop_nm": 400.0 + 5.0 * (count - 1),
            "step_nm": 5.0,
            "fwhm_nm": 6.0,
        }
    return band_list([(450.0 + 90 * i, 20.0) for i in range(count)])


def _document(
    write_run: RunWriter, rows: int, columns: int, bands: int, name: str = "case", **run: Any
) -> Path:
    sensor = sensor_document()
    sensor["bands"] = _bands(bands)
    sensor["camera"] = {
        "type": "gsd",
        "gsd_m": 0.5,
        "swath_m": 0.5 * columns,
        "along_track_m": 0.5 * rows,
    }
    return write_run(plate_scene(), sensor, atmosphere="midlatitude_summer_clear", name=name, **run)


@pytest.mark.parametrize(
    ("rows", "columns", "bands", "samples", "outputs", "noise", "peak_bytes"),
    [  # macOS peak memory footprint of streamed runs of this shape (WP-1.17 review)
        (1500, 2048, 5, 8, ["radiance", "dn", "height"], True, 1.95e9),
        (256, 2048, 421, 2, ["radiance", "dn"], True, 2.91e9),
        (1024, 2048, 5, 4, ["radiance", "dn"], False, 2.03e9),
        (4096, 2048, 3, 8, ["radiance"], True, 2.0e9),
    ],
)
def test_the_planned_memory_is_not_below_the_measured_peak(
    write_run: RunWriter,
    monkeypatch: pytest.MonkeyPatch,
    rows: int,
    columns: int,
    bands: int,
    samples: int,
    outputs: list[str],
    noise: bool,
    peak_bytes: float,
) -> None:
    monkeypatch.setattr(estimate_module, "STREAM_ABOVE_BYTES", 0)
    monkeypatch.setattr("os.cpu_count", lambda: 8)  # as where the peaks were measured
    path = _document(
        write_run,
        rows,
        columns,
        bands,
        samples_per_pixel=samples,
        outputs=outputs,
        noise_estimate=noise,
    )
    assert estimate_run(load_run_bundle(path)).memory_bytes >= peak_bytes


def test_chunks_are_counted_only_where_a_block_leaves_them_unfinished() -> None:
    unfinished = estimate_module._unfinished_chunk_bytes
    cube, noise = ((421,), 4), ((), 4)
    # 421 bands: chunks of 64 pixels a side; a block of 128 rows finishes them
    assert unfinished([cube], 2000, 2000, 128) == 0
    # one value a pixel: chunks of 256, which a block of 128 rows does not finish
    assert unfinished([noise], 2000, 2000, 128) == 256 * 2000 * 4
    # tiles of 90 rows finish neither
    assert unfinished([cube], 2000, 2000, 90) == 64 * 2000 * 421 * 4
    # a blurred run writes rows in runs of any length
    assert unfinished([cube, noise], 2000, 2000, None) == 2000 * 4 * (64 * 421 + 256)
    # one block holds the whole height
    assert unfinished([noise], 100, 2000, 100) == 0


def test_a_cube_of_many_bands_is_not_refused_for_chunks_it_never_holds(
    write_run: RunWriter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(estimate_module, "STREAM_ABOVE_BYTES", 0)
    outputs = ["radiance", "dn", "toa_reflectance", "surface_reflectance"]
    path = _document(write_run, 2000, 2000, 421, outputs=outputs, samples_per_pixel=8)
    # 7.7 GB when a row of 256-pixel chunks of every layer was counted
    assert estimate_run(load_run_bundle(path)).memory_bytes < 5.5e9


def test_the_plan_of_a_streamed_run_counts_what_it_holds(
    write_run: RunWriter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(estimate_module, "STREAM_ABOVE_BYTES", 0)
    path = write_run(plate_scene(), sensor_document(pixels=600), outputs=["radiance", "dn"])
    bundle = load_run_bundle(path)
    plan = plan_run(bundle, path.parent)
    beside = estimate_run(bundle).beside_bytes
    assert plan.estimate.beside_bytes == beside
    traced = plan.backend.memory_bytes(
        plan.scene,
        plan.traced_camera,
        plan.samples_per_pixel,
        estimate_module.SKY_BASES,
        plan.transfer_nm.size,
        (560.0, 650.0),
        shadow_splits=bundle.run.shadow_splits,
    )
    assert plan.estimate.memory_bytes >= traced + beside - 50_000_000
