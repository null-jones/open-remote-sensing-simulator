"""WP-1.17 step 4: a large run with stated surroundings is assembled and written by blocks,
and is the run that holds the whole image in scratch files."""

from __future__ import annotations

import io
import itertools
import json
import os
import time
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from PIL import Image

from orss.io import read_zarr
from orss.services.run import estimate as estimate_module
from orss.services.run import live, pipeline, streamed
from orss.services.run import renderer as run_renderer
from orss.services.run.api import run_file, run_simulation
from orss.services.run.estimate import estimate_run
from orss.services.specs.crosscheck import load_run_bundle

from .conftest import RunWriter, plate_scene, sensor_document
from .test_glint_run import _glazed, _mirrored_scene
from .test_live import Sink
from .test_terrain_run import _dem, _plane
from .test_terrain_run import _scene as _terrain

#: wider than a column group and than two tiles, neither side a multiple of either
ROWS, COLS = 150, 300
OUTPUTS = [
    "radiance",
    "dn",
    "toa_reflectance",
    "surface_reflectance",
    "material_id",
    "class_mask",
    "instance_id",
    "abundance",
    "shadow_fraction",
    "height",
    "view_zenith_deg",
    "slant_range_m",
    "gsd_across_m",
]


def _case(write_run: RunWriter, *, name: str, **run: Any) -> Path:
    scene = plate_scene(0.2)
    scene["materials"]["white"] = {"reflectance": 0.7}
    scene["objects"] = {
        "slab": {
            "geometry": {"type": "box", "size_m": [20.0, 14.0, 3.0]},
            "material": "white",
            "semantic_class": "building",
            "instance_id": 1,
        }
    }
    sensor = sensor_document(gsd_m=0.5)
    sensor["camera"] = {"type": "gsd", "gsd_m": 0.5, "swath_m": 0.5 * COLS}
    sensor["camera"]["along_track_m"] = 0.5 * ROWS
    return write_run(
        scene,
        sensor,
        atmosphere="midlatitude_summer_clear",
        name=name,
        samples_per_pixel=16,
        surroundings={"reflectance": {"type": "constant", "value": 0.3}},
        **{"outputs": OUTPUTS, **run},
    )


def _layers(out: Path) -> dict[str, np.ndarray[Any, Any]]:
    with read_zarr(out / "product.zarr") as product:
        return {n: np.array(product[n].read_block(slice(None), slice(None))) for n in product.names}


def _files(out: Path) -> dict[str, bytes]:
    store = out / "product.zarr"
    found = {str(p.relative_to(store)): p.read_bytes() for p in store.rglob("*") if p.is_file()}
    return found | {"quicklook.png": (out / "quicklook.png").read_bytes()}


def _same_products(whole_out: Path, blocks_out: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Every layer, the picture and the summary; returns the two summaries."""
    whole, blocks = _layers(whole_out), _layers(blocks_out)
    assert list(blocks) == list(whole)
    for name, expected in whole.items():
        found = blocks[name]
        assert found.dtype == expected.dtype, name
        if expected.dtype.kind == "f":
            np.testing.assert_allclose(found, expected, rtol=1e-6, atol=0, err_msg=name)
        else:  # digital numbers among them: the same radiance gives the same noise
            np.testing.assert_array_equal(found, expected, err_msg=name)
    a, b = (json.loads((d / "summary.json").read_text()) for d in (whole_out, blocks_out))
    for key in ("layers", "labels", "warnings", "quicklook_stretch", "files", "key_warnings"):
        assert b[key] == a[key], key
    assert (blocks_out / "quicklook.png").read_bytes() == (whole_out / "quicklook.png").read_bytes()
    return a, b


def test_a_streamed_run_is_the_run_held_in_scratch_files(
    write_run: RunWriter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _case(write_run, name="case")
    run_file(path, tmp_path / "whole")
    assert not estimate_run(load_run_bundle(path)).streamed

    monkeypatch.setattr(estimate_module, "STREAM_ABOVE_BYTES", 0)
    estimate = estimate_run(load_run_bundle(path))
    assert estimate.streamed
    assert estimate.scratch_bytes == 0

    def no_scratch(*args: Any) -> None:
        raise AssertionError("a streamed run made a scratch file")

    monkeypatch.setattr(pipeline, "_memmap", no_scratch)
    # a block is assembled a few rows at a time, and the picture read back the same way
    monkeypatch.setattr(streamed, "STRIP_BYTES", 2_000_000)
    run_file(path, tmp_path / "blocks")

    a, b = _same_products(tmp_path / "whole", tmp_path / "blocks")
    for group in ("sunlit", "shadowed"):
        then, now = a["sampling_noise"][group], b["sampling_noise"][group]
        assert now["pixels"] == then["pixels"]
        assert now["median"] == pytest.approx(then["median"], rel=1e-6, abs=0)
        assert now["rms"] == pytest.approx(then["rms"], rel=1e-6, abs=0)
    assert a["sampling_noise"]["shadowed"]["pixels"] > 0  # both groups are compared
    # the frame is wide enough that every pixel has its own view
    with read_zarr(tmp_path / "blocks" / "product.zarr") as product:
        assert product.provenance.extra["view_geometry"]["atmosphere_path"].startswith("each")


def test_glints_are_counted_as_for_the_whole_image(
    write_run: RunWriter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(run_renderer, "compile_scene", _glazed)
    path = write_run(
        _mirrored_scene(),
        sensor_document(pixels=270),
        surroundings={"reflectance": {"type": "constant", "value": 0.2}},
        samples_per_pixel=2,
        outputs=["radiance", "dn"],
    )
    run_file(path, tmp_path / "whole")
    monkeypatch.setattr(estimate_module, "STREAM_ABOVE_BYTES", 0)
    run_file(path, tmp_path / "blocks")
    a, b = _same_products(tmp_path / "whole", tmp_path / "blocks")
    assert b["glint"] == a["glint"]
    assert a["glint"]["pixels"] > 0


def test_terrain_and_view_layers_are_those_of_the_whole_image(
    write_run: RunWriter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sha = _dem(tmp_path / "case", _plane(3.0))
    path = write_run(
        _terrain(sha),
        sensor_document(pixels=300),
        name="case",
        samples_per_pixel=2,
        noise_estimate=False,
        surroundings={"reflectance": {"type": "constant", "value": 0.2}},
        outputs=["radiance", "height", "view_zenith_deg", "sun_zenith_deg", "slant_range_m"],
    )
    run_file(path, tmp_path / "whole")
    monkeypatch.setattr(estimate_module, "STREAM_ABOVE_BYTES", 0)
    run_file(path, tmp_path / "blocks")
    _same_products(tmp_path / "whole", tmp_path / "blocks")
    with read_zarr(tmp_path / "blocks" / "product.zarr") as product:
        assert "ground_elevation" in product.names


def test_the_same_bytes_for_any_order_and_number_of_workers(
    write_run: RunWriter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(estimate_module, "STREAM_ABOVE_BYTES", 0)
    path = _case(write_run, name="case", outputs=["radiance", "dn", "height"])

    def backwards(windows: Sequence[Any]) -> list[Any]:
        return list(windows)[::-1]

    def run(out: str, cpus: int, **options: Any) -> dict[str, bytes]:
        monkeypatch.setattr(os, "cpu_count", lambda: cpus)
        bundle = load_run_bundle(path)
        run_simulation(bundle, path.parent, tmp_path / out, **options)
        return _files(tmp_path / out)

    first = run("one", 1)
    assert run("two", 2) == first
    assert run("reversed", 2, tile_order=backwards) == first


def test_cancelling_a_streamed_run_leaves_nothing(
    write_run: RunWriter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(estimate_module, "STREAM_ABOVE_BYTES", 0)
    path = _case(write_run, name="case")

    class StopError(Exception):
        pass

    def stop(fraction: float, stage: str) -> None:
        if "rendering and writing tile 3 " in stage or fraction > 0.5:
            raise StopError

    with pytest.raises(StopError):
        run_simulation(load_run_bundle(path), path.parent, tmp_path / "out", progress=stop)
    assert not (tmp_path / "out").exists()
    assert not list(tmp_path.glob(".out.partial-*"))


def test_only_large_runs_without_blur_and_with_radiance_are_streamed(
    write_run: RunWriter,
) -> None:
    assert estimate_module.STREAM_ABOVE_BYTES == 8_000_000_000
    path = _case(write_run, name="case")
    assert not estimate_run(load_run_bundle(path)).streamed  # small
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(estimate_module, "STREAM_ABOVE_BYTES", 0)
        assert estimate_run(load_run_bundle(path)).streamed
        without = _case(write_run, name="without", outputs=["dn"])
        assert not estimate_run(load_run_bundle(without)).streamed
        mean = write_run(plate_scene(), sensor_document(), name="mean")
        assert estimate_run(load_run_bundle(mean)).streamed


def test_the_last_live_picture_is_the_same_whole_or_streamed_and_does_not_follow_the_clock(
    write_run: RunWriter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """How often a picture is published, and how far the coarse one is refined beside the
    tiles, go by the clock; the picture once every tile is finished does not. Its PNG holds
    its version number, so it is compared by its pixels."""
    monkeypatch.setattr(live, "COARSE_SHARE", 100.0)
    monkeypatch.setattr(live, "EXTRA_SHARE", 1000.0)  # as much refinement as there is time for
    path = _case(write_run, name="case", outputs=["radiance", "dn"])

    def pictures(out: str, seconds_a_look: float) -> Sink:
        ticks = itertools.count()
        clock = SimpleNamespace(
            monotonic=lambda: next(ticks) * seconds_a_look, thread_time=time.thread_time
        )
        monkeypatch.setattr(live, "time", clock)
        sink = Sink()
        run_simulation(load_run_bundle(path), path.parent, tmp_path / out, live=sink)
        return sink

    def last(sink: Sink) -> np.ndarray[Any, Any]:
        picture, state = sink.pictures[-1]
        assert state.tiles_done == state.tiles_total
        return np.asarray(Image.open(io.BytesIO(picture)))

    stopped, racing = pictures("stopped", 0.0), pictures("racing", 1000.0)
    monkeypatch.setattr(estimate_module, "STREAM_ABOVE_BYTES", 0)
    blocks = pictures("blocks", 0.0)
    # with the clock stopped nothing is due: one window at most beyond the coarse pass
    for sink in (stopped, blocks):
        first, final = sink.pictures[0][1], sink.pictures[-1][1]
        assert final.preview_samples - first.preview_samples <= 64 * 64 * 16
    np.testing.assert_array_equal(last(racing), last(stopped))
    np.testing.assert_array_equal(last(blocks), last(stopped))
