"""WP-1.17 step 4: a large run with stated surroundings is assembled and written by blocks,
and is the run that holds the whole image in scratch files."""

from __future__ import annotations

import errno
import io
import itertools
import json
import os
import subprocess
import sys
import threading
import time
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from PIL import Image
from zarr.storage import LocalStore

from orss.errors import ProductWriteError, RenderError
from orss.io import ZarrWriter, read_zarr, zarr_io
from orss.services.run import estimate as estimate_module
from orss.services.run import live, pipeline, streamed
from orss.services.run import renderer as run_renderer
from orss.services.run.api import run_file, run_simulation
from orss.services.run.estimate import estimate_run
from orss.services.run.execute import execute_run
from orss.services.run.plan import plan_run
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


#: An exposure that saturates almost nothing, so that equal digital numbers say something (the
#: default one saturates nearly every pixel), with every fixed-pattern figure of the detector.
_DETECTOR = {
    "integration_time_s": 5e-6,
    "prnu_relative_std": 0.01,
    "drnu_relative_std": 0.1,
    "offset_nonuniformity_electrons": 20.0,
}


def _digital_numbers_tell(out: Path) -> None:
    """Few pixels saturate and the numbers vary: comparing them compares something."""
    layers = _layers(out)
    assert layers["saturated"].mean() < 0.01
    assert len(np.unique(layers["dn"])) > 100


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
    sensor = sensor_document(gsd_m=0.5, detector=_DETECTOR)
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

    _digital_numbers_tell(tmp_path / "whole")
    a, b = _same_products(tmp_path / "whole", tmp_path / "blocks")
    assert b["streamed"] is True
    assert "streamed" not in a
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
        sensor_document(pixels=270, detector=_DETECTOR),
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
    _digital_numbers_tell(tmp_path / "one")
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


@pytest.mark.parametrize("bands", [3, 41])
def test_the_store_is_read_back_by_whole_chunks(
    write_run: RunWriter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bands: int
) -> None:
    """A read that follows the chunks decodes each once a pass, however many bands there are."""
    monkeypatch.setattr(estimate_module, "STREAM_ABOVE_BYTES", 0)
    # chunks of 32 pixels a side at 3 bands, of 16 at 41
    monkeypatch.setattr(zarr_io, "MAX_DEFAULT_CHUNK_BYTES", 32 * 32 * 3 * 4)
    sensor = sensor_document(pixels=90, detector=_DETECTOR)
    if bands == 41:
        sensor["bands"] = {
            "type": "regular",
            "start_nm": 420.0,
            "stop_nm": 620.0,
            "step_nm": 5.0,
            "fwhm_nm": 6.0,
        }
    path = write_run(plate_scene(), sensor, samples_per_pixel=16, outputs=["radiance", "dn"])
    reads: list[tuple[str, int, slice, slice]] = []
    read_block = ZarrWriter.read_block

    def spy(
        writer: ZarrWriter,
        name: str,
        rows: slice,
        cols: slice = slice(None),
        bands: Any = slice(None),
    ) -> Any:
        reads.append((name, writer.chunks(name)[0], rows, cols))
        return read_block(writer, name, rows, cols, bands)

    monkeypatch.setattr(ZarrWriter, "read_block", spy)
    run_file(path, tmp_path / "out")

    assert {name for name, *_ in reads} >= {"radiance", "radiance_noise_560nm"}
    for name, side, rows, cols in reads:
        assert rows.start % side == 0, name
        assert rows.stop in (rows.start + side, 90), (name, rows, side)
        if cols != slice(None):
            assert cols.start % side == 0, name
            assert cols.stop in (cols.start + side, 90), name


@pytest.mark.parametrize("surroundings", [True, False], ids=["stated", "first pass"])
def test_cancelling_is_polled_while_tiles_are_traced(
    write_run: RunWriter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, surroundings: bool
) -> None:
    monkeypatch.setattr(estimate_module, "STREAM_ABOVE_BYTES", 0)
    stated = {"surroundings": {"reflectance": {"type": "constant", "value": 0.3}}}
    path = write_run(plate_scene(), sensor_document(), **(stated if surroundings else {}))
    tracing, asked = threading.Event(), threading.Event()
    asked_while_tracing: list[bool] = []
    render = run_renderer._PathHistories.render

    def held(renderer: Any, window: Any) -> Any:
        """A tile that does not finish until cancelling has been asked about."""
        tracing.set()
        asked_while_tracing.append(asked.wait(20))
        return render(renderer, window)

    class StopError(Exception):
        pass

    def check() -> None:
        if tracing.is_set():
            asked.set()
            raise StopError

    monkeypatch.setattr(run_renderer._PathHistories, "render", held)
    with pytest.raises(StopError):
        run_simulation(load_run_bundle(path), path.parent, tmp_path / "out", check_cancelled=check)
    assert asked_while_tracing
    assert all(asked_while_tracing)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("where", ["a chunk", "the picture", "the summary"])
def test_a_full_disk_is_the_products_own_error(
    write_run: RunWriter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, where: str
) -> None:
    monkeypatch.setattr(estimate_module, "STREAM_ABOVE_BYTES", 0)
    path = write_run(plate_scene(), sensor_document())

    def full() -> OSError:
        return OSError(errno.ENOSPC, "No space left on device")

    if where == "a chunk":
        put = LocalStore.set

        async def set_or_fail(store: LocalStore, key: str, value: Any) -> None:
            if key.startswith("radiance/c/"):
                raise full()
            await put(store, key, value)

        monkeypatch.setattr(LocalStore, "set", set_or_fail)
    elif where == "the picture":

        def save(*args: Any, **kwargs: Any) -> None:
            raise full()

        monkeypatch.setattr(Image.Image, "save", save)
    else:
        write_text = Path.write_text

        def write(target: Path, *args: Any, **kwargs: Any) -> int:
            if target.name == "summary.json":
                raise full()
            return write_text(target, *args, **kwargs)

        monkeypatch.setattr(Path, "write_text", write)
    with pytest.raises(ProductWriteError, match="No space left on device"):
        run_file(path, tmp_path / "out")
    assert not (tmp_path / "out").exists()
    assert not list(tmp_path.glob(".out.partial-*"))


def test_a_run_that_cannot_be_streamed_is_refused(write_run: RunWriter, tmp_path: Path) -> None:
    path = write_run(plate_scene(), sensor_document(), outputs=["dn"])
    plan = plan_run(load_run_bundle(path), path.parent)
    assert not plan.estimate.streamed
    forced = replace(plan, estimate=replace(plan.estimate, streamed=True))
    with pytest.raises(RenderError, match="does not write radiance"):
        execute_run(forced, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_the_streamed_path_is_not_imported_by_what_it_is_built_from() -> None:
    """Each in a fresh interpreter: the pieces both ways share load without the streamed path,
    which only the module that chooses the way imports."""
    for module in ("pipeline", "tiles"):
        code = (
            f"import sys, orss.services.run.{module}; "
            "assert 'orss.services.run.streamed' not in sys.modules"
        )
        subprocess.run([sys.executable, "-c", code], check=True)


def test_the_band_mean_of_a_strip_is_computed_once(
    write_run: RunWriter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[int] = []
    band_mean = pipeline._band_mean

    def counted(spectrum: Any, plan: Any) -> Any:
        calls.append(len(spectrum))
        return band_mean(spectrum, plan)

    monkeypatch.setattr(pipeline, "_band_mean", counted)
    path = write_run(plate_scene(), sensor_document(), outputs=["radiance", "toa_reflectance"])
    run_file(path, tmp_path / "out")
    # 32 rows are one strip: radiance and apparent reflectance are made from one mean
    assert calls == [32]
