"""WP-2.4b: pictures of a run while it works.

Criteria 2 (measured time) and 4 (cost) are measured by hand on the car park demo; the tests
here hold what makes them: the coarse picture comes before any tile, and the extra samples and
the picture size are bounded.
"""

from __future__ import annotations

import io
import json
import queue
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from PIL import Image
from tests.services.run.conftest import RunWriter, files_of, plate_scene, sensor_document

from orss.atmosphere.model import AtmosphereTables
from orss.errors import JobCancelledError
from orss.instrument import band_radiance
from orss.render.assembly import (
    MeanTransfer,
    ReflectanceBackground,
    assemble_block,
    environment_from,
)
from orss.render.transfer import TransferBlock
from orss.services.jobs import JobRunner, OperationRegistry
from orss.services.jobs.context import JobContext, ProgressReporter
from orss.services.run import live, live_canvas, picture
from orss.services.run.colour import MISSING
from orss.services.run.execute import execute_run
from orss.services.run.job import RenderRunFileParameters, register_run_operation, render_run
from orss.services.run.pipeline import RunReport
from orss.services.run.plan import RunPlan, load_run, plan_run
from orss.services.run.preview import LiveState
from orss.services.run.renderer import Window

pytestmark = pytest.mark.filterwarnings("error::pytest.PytestUnhandledThreadExceptionWarning")

ROOT = Path(__file__).parents[3]


def varied_scene() -> dict[str, Any]:
    """Ground with panels of several brightnesses, so that stretch and surroundings matter."""
    scene = plate_scene(0.12)
    objects = {}
    for i, (name, value) in enumerate([("dark", 0.04), ("mid", 0.35), ("bright", 0.7)]):
        scene["materials"][name] = {"reflectance": value}
        objects[name] = {
            "geometry": {"type": "plane", "size_m": [30, 40]},
            "transform": {"translation_m": [-45 + 45 * i, 10 * i - 10, 0.5]},
            "material": name,
            "semantic_class": "panel",
            "instance_id": i + 1,
        }
    scene["objects"] = objects
    return scene


@pytest.fixture(autouse=True)
def pictures_for_small_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    """The scenes here are so small that a run would get no pictures (:data:`live.COARSE_SHARE`);
    the job test, whose worker is another process, uses enough samples instead."""
    monkeypatch.setattr(live, "COARSE_SHARE", 100.0)


class Sink:
    def __init__(self) -> None:
        self.pictures: list[tuple[bytes, LiveState]] = []
        self.lines: list[str] = []
        self.withdrawn = 0
        #: seconds since somebody asked for the picture; 0 is being watched
        self.asked_age_s: float | None = 0.0

    def preview_asked_age_s(self) -> float | None:
        return self.asked_age_s

    def withdraw_preview(self) -> None:
        self.withdrawn += 1

    def publish_preview(self, image: bytes, state: str) -> None:
        self.pictures.append((image, LiveState.model_validate_json(state)))

    def log(self, message: str) -> None:
        self.lines.append(message)


@pytest.fixture
def run_path(write_run: RunWriter) -> Path:
    """300 x 300 pixels (nine tiles), with an atmosphere, a detector and a noise estimate."""
    return write_run(
        varied_scene(),
        sensor_document(pixels=300),
        atmosphere="midlatitude_summer_clear",
        samples_per_pixel=8,
        outputs=["radiance", "toa_reflectance", "surface_reflectance", "dn", "shadow_fraction"],
        noise_estimate=True,
    )


@pytest.fixture
def small_path(write_run: RunWriter) -> Path:
    """140 x 140 pixels (four tiles) without atmosphere: for what is not about the picture."""
    return write_run(varied_scene(), sensor_document(pixels=140), name="small", samples_per_pixel=4)


@pytest.fixture
def ample_path(write_run: RunWriter) -> Path:
    """Enough samples that a picture is made without patching anything."""
    return write_run(
        varied_scene(), sensor_document(pixels=140), name="ample", samples_per_pixel=64
    )


def _plan(path: Path) -> RunPlan:
    bundle, pack = load_run(path, None)
    return plan_run(bundle, path.parent, pack=pack)


def _execute(path: Path, out: Path, sink: Sink | None, **kwargs: Any) -> RunReport:
    return execute_run(_plan(path), out, live=sink, **kwargs)


def _array(png: bytes) -> np.ndarray[Any, Any]:
    return np.asarray(Image.open(io.BytesIO(png)).convert("RGB"), dtype=np.int16)


def test_c1_the_product_is_the_same_bytes_with_the_preview_on_and_off(
    run_path: Path, tmp_path: Path
) -> None:
    orders: list[list[Any]] = []

    def order(windows: Any) -> Any:
        orders.append(list(windows))
        return windows

    sink = Sink()
    _execute(run_path, tmp_path / "off", None, tile_order=order)
    _execute(run_path, tmp_path / "on", sink, tile_order=order)
    assert sink.pictures
    assert not sink.lines
    assert sink.pictures[-1][1].preview_samples > 0
    off, on = files_of(tmp_path / "off"), files_of(tmp_path / "on")
    assert {"summary.json", "quicklook.png"} <= set(off)
    assert any(name.startswith("product.zarr/") for name in off)
    assert on == off
    assert orders[0] == orders[1]


def test_a_blurred_run_has_the_same_products_with_the_preview_and_says_it_is_without_blur(
    write_run: RunWriter, tmp_path: Path
) -> None:
    """With blur the renderer traces a margin: the pictures get the frame's part of each tile."""
    sensor = sensor_document()
    sensor["optics"]["blur"] = {"type": "parts", "gaussian_px": 0.8}
    path = write_run(varied_scene(), sensor, samples_per_pixel=16)
    sink = Sink()
    _execute(path, tmp_path / "off", None)
    _execute(path, tmp_path / "on", sink)
    assert not sink.lines
    last = sink.pictures[-1][1]
    assert last.without_blur
    assert set(last.tiles) == {"finished"}
    assert last.samples_done == last.samples_total
    assert files_of(tmp_path / "on") == files_of(tmp_path / "off")


def layered_scene() -> dict[str, Any]:
    """Worn surfaces: two materials and a painted line on the ground, a blend on a panel."""
    scene = varied_scene()
    scene["materials"]["stain"] = {"reflectance": 0.55}
    scene["materials"]["worn_ground"] = {
        "type": "layered",
        "base": {"material": "grey", "brightness": {"cv": 0.1}},
        "layers": [
            {"type": "noise", "material": "stain", "coverage": 0.3, "scales_m": [8, 2]},
            {
                "type": "markings",
                "material": "bright",
                "strokes": [
                    {"type": "segment", "start_m": [-60, 25], "end_m": [60, 25], "width_m": 4}
                ],
            },
        ],
    }
    scene["materials"]["worn_panel"] = {
        "type": "layered",
        "base": {"material": "mid"},
        "layers": [{"type": "noise", "material": "dark", "coverage": 0.4, "scales_m": [10, 3]}],
    }
    scene["ground"]["material"] = "worn_ground"
    scene["objects"]["mid"]["material"] = "worn_panel"
    return scene


def test_c3_a_scene_with_worn_surfaces(write_run: RunWriter, tmp_path: Path) -> None:
    """Layered surfaces are mixed by the renderer's own shading, which the coarse pass and the
    finished tiles use: the same bounds as for plain ones, and the product unchanged."""
    path = write_run(
        layered_scene(),
        sensor_document(pixels=300),
        samples_per_pixel=8,
        outputs=["radiance", "surface_reflectance", "abundance"],
    )
    sink = Sink()
    _execute(path, tmp_path / "off", None)
    _execute(path, tmp_path / "on", sink)
    assert not sink.lines
    assert files_of(tmp_path / "on") == files_of(tmp_path / "off")
    difference = _served_difference(tmp_path / "on", sink.pictures[-1][0])
    assert difference.mean() < 1.0
    assert np.percentile(difference, 99) <= 4
    assert difference.max() <= 4
    # The coarse picture has the wear too. It has 256 pixels for 300, so pixel by pixel the
    # texture's edges differ (mean 8 levels); over blocks of 10 x 10 pixels, 1.8 levels.
    first, last = (_array(sink.pictures[i][0]).reshape(30, 10, 30, 10, 3) for i in (0, -1))
    assert sink.pictures[0][1].stage == "coarse"
    assert np.abs(first.mean((1, 3)) - last.mean((1, 3))).mean() < 3.0
    assert np.abs(first.mean((0, 1, 2, 3)) - last.mean((0, 1, 2, 3))).max() < 1.0


def test_c1_a_job_writes_the_same_products_whatever_live_preview_says(
    ample_path: Path, tmp_path: Path
) -> None:
    registry = OperationRegistry()
    register_run_operation(registry, run_files=True)
    runner = JobRunner(tmp_path / "jobs", registry=registry)
    outputs = []
    for on in (True, False):
        out = tmp_path / f"job-{on}"
        job = runner.submit(
            "render.run", {"run_path": str(ample_path), "live_preview": on}, output_dir=out
        )
        while (waited := runner.wait(job.job_id, 60.0)).timed_out:
            pass
        assert waited.status.state == "succeeded"
        assert runner.preview_files(job.job_id) is None, "removed when the job ended"
        assert not list((tmp_path / "jobs" / job.job_id).glob("*preview*"))
        outputs.append(files_of(out))
    assert outputs[0] == outputs[1]
    assert not any("preview." in name for name in outputs[0]), "never part of the product"


def test_c2_the_coarse_picture_comes_before_any_tile_and_says_so(
    run_path: Path, tmp_path: Path
) -> None:
    sink = Sink()
    _execute(run_path, tmp_path / "out", sink)
    first, last = sink.pictures[0][1], sink.pictures[-1][1]
    assert first.stage == "coarse"
    assert first.tiles == ("coarse",) * 9
    assert (first.tile_columns, first.tile_rows, first.tile_px) == (3, 3, 128)
    assert (first.width, first.height) == (300, 300)
    assert last.tiles == ("finished",) * 9
    assert (last.tiles_done, last.tiles_total) == (9, 9)
    assert last.stage == "finishing"
    assert last.seconds_left is None
    assert (last.samples_done, last.samples_total) == (300 * 300 * 8,) * 2
    assert [s.version for _, s in sink.pictures] == list(range(1, len(sink.pictures) + 1))
    assert last.noise is not None
    assert 0 < last.noise.relative_standard_error < 1


def _served_difference(out: Path, png: bytes) -> np.ndarray[Any, Any]:
    """Last live picture against the final one as the preview endpoint serves it, levels."""
    final = picture.job_picture(out.parent, out.name)
    assert final is not None
    return np.abs(_array(png) - _array(final))


@pytest.mark.parametrize("max_side", [1024, 128])
def test_c3_the_last_preview_is_close_to_the_quicklook(
    run_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, max_side: int
) -> None:
    """In 8-bit levels of 255. At the image's own size only the surroundings (the coarse pass's
    mean) and the white level are estimates; reduced to 128 pixels, also the mean is taken
    before the gamma in one and after it in the other, which shows at edges. Mean difference
    below 1 level and 99 % of values within 4; at full size none above 4."""
    monkeypatch.setattr(live_canvas, "MAX_SIDE_PX", max_side)
    monkeypatch.setattr(picture, "MAX_SIDE_PX", max_side)
    sink = Sink()
    _execute(run_path, tmp_path / "out", sink)
    png, state = sink.pictures[-1]
    difference = _served_difference(tmp_path / "out", png)
    assert max(state.width, state.height) == min(max_side, 300)
    summary = json.loads((tmp_path / "out" / "summary.json").read_text())
    assert state.white == pytest.approx(summary["quicklook_stretch"]["white"], rel=0.02, abs=0)
    assert difference.mean() < 1.0
    assert np.percentile(difference, 99) <= 4
    if max_side >= 300:
        assert difference.max() <= 4


@pytest.mark.external
@pytest.mark.slow
def test_c3_on_the_demo_scenes(tmp_path: Path) -> None:
    """The car park demo (1280 x 960, shown at 1024 x 768) at 16 samples; needs a material
    pack. Same bounds as for a reduced picture."""
    path = ROOT / "examples" / "car_park_demo.run.yaml"
    bundle, pack = load_run(path, None)
    bundle = replace(bundle, run=bundle.run.model_copy(update={"samples_per_pixel": 16}))
    sink = Sink()
    execute_run(plan_run(bundle, path.parent, pack=pack), tmp_path / "out", live=sink)
    difference = _served_difference(tmp_path / "out", sink.pictures[-1][0])
    assert difference.mean() < 1.0
    assert np.percentile(difference, 99) <= 4


def test_c3_band_radiance_from_the_weights_is_that_of_the_assembly(run_path: Path) -> None:
    """Linear in the transfer for given surroundings, the coupling terms included: the weights
    against ``assemble_block`` itself on a random transfer, at the preview's own subset of
    transfer wavelengths. Rounding only: relative 1e-5 (the transfer is used as float64)."""
    plan = _plan(run_path)
    tables: AtmosphereTables = plan.atmosphere.compute_tables()
    assert tables.spherical_albedo.max() > 0.01
    assert tables.transmittance_up_diffuse.max() > 0.01
    rng = np.random.default_rng(3)
    nodes, bases = plan.transfer_nm.size, len(tables.sky_bases)
    around = MeanTransfer(
        wavelength_nm=plan.transfer_nm,
        k_dir=rng.random(nodes) * 0.2,
        k_sky=rng.random((bases, nodes)) * 0.5,
        label="random",
    )
    environment = environment_from(tables, around, image_shape=(4, 5))
    block = TransferBlock(
        wavelength_nm=plan.transfer_nm,
        k_dir=rng.random((4, 5, nodes)) * 0.3,
        k_sky=rng.random((bases, 4, 5, nodes)),
    )
    bands = [2, 1, 0]
    radiance = assemble_block(block, tables, environment).radiance_w_m2_sr_nm
    expected = band_radiance(radiance, plan.grid, plan.band_set).mean_radiance_w_m2_sr_nm
    subset = live._needed_nodes(plan, bands, ())
    assert subset.size < nodes
    weights, offset = live.band_weights(tables, environment, plan.transfer_nm[subset], bands, plan)
    k = np.concatenate([block.k_dir[None, ..., subset], block.k_sky[..., subset]])
    found = np.einsum("crxn,bcn->rxb", k, weights) + offset
    assert found == pytest.approx(expected[..., bands], rel=1e-5, abs=0)


def test_c4_extra_samples_and_picture_size_are_bounded(
    run_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(live, "_REFINE_OVER_S", 1e-3)
    monkeypatch.setattr(live, "EXTRA_SHARE", 0.5)
    sink = Sink()
    _execute(run_path, tmp_path / "out", sink)
    first_pass = 256 * 256 * live.SAMPLES
    assert sink.pictures[-1][1].preview_samples <= max(first_pass, 0.5 * 300 * 300 * 8)
    monkeypatch.undo()
    monkeypatch.setattr(live, "COARSE_SHARE", 100.0)
    sink = Sink()
    _execute(run_path, tmp_path / "out2", sink)
    # a run this small has no room for refinement: the first pass alone is over the share
    assert {s.preview_samples for _, s in sink.pictures} == {first_pass}
    assert all(max(s.width, s.height) <= picture.MAX_SIDE_PX for _, s in sink.pictures)


def _around_tiles(
    plan: RunPlan, monkeypatch: pytest.MonkeyPatch, before: Callable[[], None]
) -> None:
    """Call ``before`` ahead of each full-resolution tile of ``plan``, and of no coarse one."""
    prepare = plan.backend.prepare

    def prepared(scene: Any, request: Any) -> Any:
        renderer = prepare(scene, request)
        plain, variant = renderer.render, renderer.variant

        def render(window: Any) -> Any:
            before()
            return plain(window)

        def untouched(*args: Any) -> Any:
            other = variant(*args)  # a copy, with the two functions set below
            del other.render, other.variant
            return other

        renderer.render, renderer.variant = render, untouched
        return renderer

    monkeypatch.setattr(plan.backend, "prepare", prepared, raising=False)


def test_c4_refinement_changes_the_coarse_picture(
    run_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The coarse area is refined while tiles are traced: with a large share every coarse
    window is traced several times, at both sizes."""
    monkeypatch.setattr(live, "EXTRA_SHARE", 10.0)
    monkeypatch.setattr(live, "_REFINE_OVER_S", 1e-3)
    monkeypatch.setattr(live, "MIN_INTERVAL_S", 0.0)
    plan = _plan(run_path)
    _around_tiles(plan, monkeypatch, lambda: time.sleep(1.0))
    sink = Sink()
    execute_run(plan, tmp_path / "out", live=sink)
    spent = [s.preview_samples for _, s in sink.pictures if s.tiles_done == 0]
    assert spent[-1] > spent[0]


class _Failing(Sink):
    def publish_preview(self, image: bytes, state: str) -> None:
        raise OSError(28, "No space left on device")


def _boom(*args: Any, **kwargs: Any) -> Any:
    raise ValueError("boom")


@pytest.mark.parametrize(
    "break_it",
    [
        lambda m: None,  # the sink: disk full
        lambda m: m.setattr(live.Image, "fromarray", _boom),  # encoding
        lambda m: m.setattr(live, "band_weights", _boom),  # preparing
        lambda m: m.setattr(live._Shading, "reflectance", _boom),  # shading a tile
    ],
    ids=["disk-full", "encoding", "preparing", "tile"],
)
def test_c7_a_failing_preview_changes_nothing_and_says_so_once(
    small_path: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    break_it: Callable[[pytest.MonkeyPatch], None],
    request: pytest.FixtureRequest,
) -> None:
    _execute(small_path, tmp_path / "off", None)
    sink: Sink = _Failing()
    with monkeypatch.context() as patch:
        # preparing and shading must be broken for the preview only; encoding too, so the
        # quicklook is saved through the unpatched module
        if request.node.callspec.id == "encoding":
            patch.setattr(live, "Image", type("Broken", (), {"fromarray": staticmethod(_boom)}))
        else:
            break_it(patch)
        _execute(small_path, tmp_path / "on", sink)
    assert files_of(tmp_path / "on") == files_of(tmp_path / "off")
    assert len(sink.lines) == 1
    assert "live preview stopped" in sink.lines[0]
    assert sink.withdrawn == 1, "figures that no longer move are taken back"


def test_c6_cancelling_during_the_coarse_pass_stops_the_run(
    small_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    started: list[bool] = []
    prepare = live.LivePreview._prepare

    def starting(self: live.LivePreview, *args: Any) -> None:
        started.append(True)
        prepare(self, *args)

    def check() -> None:
        if started:
            raise JobCancelledError("stop")

    monkeypatch.setattr(live.LivePreview, "_prepare", starting)
    sink = Sink()
    with pytest.raises(JobCancelledError):
        _execute(small_path, tmp_path / "out", sink, check_cancelled=check)
    assert started
    assert not sink.lines, "a cancelled job is not a fault of the preview"
    assert not (tmp_path / "out").exists()


def test_a_quick_run_has_pictures_and_the_same_product(
    run_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A preview run too: a coarse picture before any tile, at most 3 % extra camera samples,
    and the product files are those of the run without pictures."""
    monkeypatch.setattr(live, "COARSE_SHARE", 0.1)  # as shipped; it is not what a quick run uses
    bundle, pack = load_run(run_path, None)
    plan = plan_run(bundle, run_path.parent, pack=pack, preview=True)
    sink = Sink()
    execute_run(plan, tmp_path / "with", live=sink)
    execute_run(plan, tmp_path / "without", live=None)
    first = sink.pictures[0][1]
    assert first.stage == "coarse"
    assert first.tiles_done == 0
    total = plan.camera.rows * plan.camera.columns * plan.samples_per_pixel
    assert 0 < sink.pictures[-1][1].preview_samples <= live.QUICK_SHARE * total
    assert sink.pictures[-1][1].preview_samples == first.preview_samples, "no refinement"
    assert not sink.lines
    assert files_of(tmp_path / "with") == files_of(tmp_path / "without")


def test_a_quick_run_too_small_to_show_gets_no_pictures(
    small_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(live, "QUICK_SHARE", 0.01)
    bundle, pack = load_run(small_path, None)
    plan = plan_run(bundle, small_path.parent, pack=pack, preview=True)
    sink = Sink()
    # 140 pixels at 4 samples: 1 % of it is a picture under 32 pixels a side
    execute_run(plan, tmp_path / "quick", live=sink)
    assert not sink.pictures
    assert not sink.lines


def test_orss_run_makes_no_live_preview(
    small_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from typer.testing import CliRunner

    from orss.cli.main import app

    monkeypatch.setattr(live, "LivePreview", _boom)
    result = CliRunner().invoke(app, ["run", str(small_path), "-o", str(tmp_path / "out")])
    assert result.exit_code == 0, result.output


def test_a_report_from_another_thread_counts_as_a_change(tmp_path: Path) -> None:
    progress = ProgressReporter(tmp_path / "progress.json", tmp_path / "log.txt")
    progress.report(0.4, "rendering")
    progress.publish_preview(b"png", '{"a": 1}')
    record = json.loads((tmp_path / "progress.json").read_text())
    assert (record["sequence"], record["fraction"], record["stage"]) == (2, 0.4, "rendering")
    assert (tmp_path / "preview.png").read_bytes() == b"png"
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "preview.json",
        "preview.png",
        "progress.json",
    ]


def test_c2_a_run_too_small_for_it_gets_no_pictures(
    small_path: Path, ample_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The first pass takes at most the run's samples per pixel, and there is none when it
    would cost more than a tenth of the run."""
    monkeypatch.setattr(live, "COARSE_SHARE", 0.1)
    sink = Sink()
    _execute(small_path, tmp_path / "out-small", sink)  # 4 of 4 samples: all of the run
    assert not sink.pictures
    assert not sink.lines
    _execute(ample_path, tmp_path / "out-ample", sink)  # 4 of 64: a sixteenth
    assert sink.pictures
    monkeypatch.setattr(live, "COARSE_SHARE", 100.0)
    monkeypatch.setattr(live, "SAMPLES", 1000)
    sink = Sink()
    _execute(small_path, tmp_path / "again", sink)
    assert sink.pictures[0][1].preview_samples == 140 * 140 * 4


def _hold_tiles(plan: RunPlan, monkeypatch: pytest.MonkeyPatch, sink: Sink) -> None:
    """Let one full-resolution tile of ``plan`` finish, and hold the others until a later
    picture has more coarse samples: an event, so that no load on the machine matters."""
    first = threading.Lock()

    def refined() -> bool:
        samples = [s.preview_samples for _, s in list(sink.pictures) if s.tiles_done]
        return bool(samples) and samples[-1] > samples[0]

    def hold() -> None:
        if not first.acquire(blocking=False):
            stop = time.monotonic() + 120.0
            while not refined() and time.monotonic() < stop:
                time.sleep(0.01)

    _around_tiles(plan, monkeypatch, hold)


def test_c1_refinement_beside_the_tiles_leaves_the_product_alone(
    run_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _execute(run_path, tmp_path / "off", None)
    monkeypatch.setattr(live, "EXTRA_SHARE", 10.0)
    monkeypatch.setattr(live, "_REFINE_OVER_S", 1e-3)
    plan = _plan(run_path)
    sink = Sink()
    _hold_tiles(plan, monkeypatch, sink)
    execute_run(plan, tmp_path / "on", live=sink, check_cancelled=lambda: None)
    during = [s.preview_samples for _, s in sink.pictures if 0 < s.tiles_done < s.tiles_total]
    assert during[-1] > during[0], "coarse windows were traced while tiles were"
    assert files_of(tmp_path / "on") == files_of(tmp_path / "off")


def _finished(run_path: Path, out: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    """The pictures' maker after a run, as it was before its first tile."""
    made: list[live.LivePreview] = []
    close = live.LivePreview.close

    def keeping(self: live.LivePreview, *, abort: bool) -> None:
        made.append(self)
        close(self, abort=abort)

    with monkeypatch.context() as patch:
        patch.setattr(live.LivePreview, "close", keeping)
        _execute(run_path, out, Sink())
    found = made[0]
    found.sink = Sink()
    found._tiles = ["coarse"] * 9
    found._pixels_done = 0
    found._noise_sum = found._noise_pixels = 0.0
    found._stage = "coarse"
    found._canvas = live_canvas.Canvas((300, 300))
    found._abort.clear()
    return found


def _tile_of(row: int, column: int, noise: float) -> Any:
    rows, columns = min(128, 300 - row), min(128, 300 - column)
    reflectance = np.full((rows, columns, 3), 0.2, dtype=np.float32)
    return live._Tile(Window(row, column, rows, columns), reflectance, noise)


def test_c5_the_noise_figure_and_the_time_left(
    run_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The noise is the tiles' figures weighted by their pixels; the time left is that of the
    pixels so far for those to come (plus a little for finishing), from a tenth of the tiles."""
    found = _finished(run_path, tmp_path / "out", monkeypatch)
    sink = found.sink
    found._publish()
    assert sink.pictures[-1][1].seconds_left is None
    found._add(_tile_of(0, 0, 0.02))
    found._add(_tile_of(256, 256, 0.2))
    found._started = time.monotonic() - 100.0
    found._publish()
    state = sink.pictures[-1][1]
    done = 128 * 128 + 44 * 44
    assert state.noise is not None
    assert state.noise.relative_standard_error == pytest.approx(
        (0.02 * 128 * 128 + 0.2 * 44 * 44) / done, rel=1e-9, abs=0
    )
    # the finishing (assembly, blur, noise, writing) is still to come after the last pixel
    grid = found.plan.grid.wavelength_nm.size
    finishing = 90000 * grid / live.FINISH_POINTS_PER_S
    assert finishing > 1.0
    assert state.seconds_left == pytest.approx(
        100.0 * (90000 - done) / done + finishing, abs=0.5, rel=0
    )
    assert state.samples_done == done * 8, "of the finished pixels only"
    assert state.samples_total == 90000 * 8
    assert state.quick is False
    found._tiles += ["coarse"] * 12  # 2 of 21: less than a tenth
    found._publish()
    assert sink.pictures[-1][1].seconds_left is None


def test_c2_coarse_passes_are_averaged(
    run_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    found = _finished(run_path, tmp_path / "out", monkeypatch)
    level = live_canvas.Level.empty(found.plan.camera)
    window = Window(0, 0, 8, 8)
    for value in (0.2, 0.6):
        found._shading = SimpleNamespace(
            reflectance=lambda block, nodes, value=value: np.full((8, 8, 3), value, np.float32)
        )
        found._add_coarse(level, window, SimpleNamespace(transfer=None))  # type: ignore[arg-type]
    mean = level.total[:8, :8] / level.samples[:8, :8, None]
    assert mean == pytest.approx(0.4, rel=1e-6, abs=0)


def test_c3_missing_pixels(monkeypatch: pytest.MonkeyPatch) -> None:
    """A picture pixel is the mean of the image pixels that have a value; with most of them
    missing it shows as missing."""
    monkeypatch.setattr(live_canvas, "MAX_SIDE_PX", 2)
    canvas = live_canvas.Canvas((4, 4))
    values = np.full((4, 4, 3), 0.2, np.float32)
    values[:2, :2] = 0.05  # sets the levels apart from the next cell
    values[0, 0:2] = values[1, 0] = np.nan  # three of four missing
    values[0, 2] = np.nan  # one of four
    canvas.finished(Window(0, 0, 4, 4), values)
    pixels, _ = canvas.picture()
    assert tuple(pixels[0, 0]) == MISSING
    assert tuple(pixels[0, 1]) == tuple(pixels[1, 0]) == tuple(pixels[1, 1])


def test_c2_the_last_tiles_are_shown_and_pictures_are_paced(
    run_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    found = _finished(run_path, tmp_path / "out", monkeypatch)
    sink = found.sink
    monkeypatch.setattr(live, "MIN_INTERVAL_S", 1e9)
    for abort, expected in ((False, 2), (True, 1)):
        found.sink = sink = Sink()
        found._tiles = ["coarse"] * 9
        found._queue = queue.Queue()
        found._refinement = iter(())
        found._abort.clear()
        found._thread = threading.Thread(target=found._loop)
        found._thread.start()
        while not sink.pictures:
            time.sleep(0.01)
        for column in (0, 128):
            found._queue.put(_tile_of(0, column, 0.02))
        time.sleep(0.5)
        assert len(sink.pictures) == 1, "not before the interval is over"
        if abort:
            found._abort.set()
        found.close(abort=abort)
        assert len(sink.pictures) == expected
    assert not found.failed


@pytest.mark.parametrize("age_s", [None, live.WATCHED_S + 1.0])
def test_a_picture_nobody_asks_for_is_made_rarely_and_not_refined(
    run_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, age_s: float | None
) -> None:
    found = _finished(run_path, tmp_path / "out", monkeypatch)
    monkeypatch.setattr(live, "MIN_INTERVAL_S", 0.0)
    monkeypatch.setattr(live, "_COST_MULTIPLE", 0.0)
    monkeypatch.setattr(live, "IDLE_INTERVAL_S", 1e9)
    monkeypatch.setattr(live, "_REFINE_OVER_S", 0.01)
    refined: list[None] = []

    def steps() -> Iterator[None]:
        while True:
            refined.append(None)
            yield None

    found.sink = sink = Sink()
    sink.asked_age_s = age_s
    found._tiles = ["coarse"] * 9
    found._queue = queue.Queue()
    found._refinement = steps()
    found._extra_budget = 1.0
    found._abort.clear()
    found._thread = threading.Thread(target=found._loop)
    found._thread.start()
    while not sink.pictures:
        time.sleep(0.01)
    found._queue.put(_tile_of(0, 0, 0.02))
    time.sleep(0.5)
    assert len(sink.pictures) == 1
    assert not refined
    sink.asked_age_s = 0.0  # somebody opens the page
    deadline = time.monotonic() + 30.0
    while not (len(sink.pictures) > 1 and refined):
        assert time.monotonic() < deadline
        time.sleep(0.01)
    found.close(abort=True)
    assert not found.failed


def test_c3_given_surroundings_are_used(
    write_run: RunWriter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = write_run(
        varied_scene(),
        sensor_document(pixels=140),
        atmosphere="midlatitude_summer_clear",
        samples_per_pixel=4,
        surroundings={"reflectance": {"type": "constant", "value": 0.8}},
    )
    seen: list[Any] = []

    def recording(tables: Any, source: Any, **kwargs: Any) -> Any:
        seen.append(source)
        return environment_from(tables, source, **kwargs)

    monkeypatch.setattr(live, "environment_from", recording)
    sink = Sink()
    _execute(path, tmp_path / "out", sink)
    assert not sink.lines
    (source,) = seen
    assert isinstance(source, ReflectanceBackground)
    assert np.all(source.reflectance == 0.8)


def test_c1_the_variant_shares_nothing_the_run_reports(
    ample_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    made: list[Any] = []
    prepare = live.LivePreview._prepare

    def keeping(self: live.LivePreview, renderer: Any, tables: Any) -> bool:
        made.append((renderer, self.plan))
        return prepare(self, renderer, tables)

    monkeypatch.setattr(live.LivePreview, "_prepare", keeping)
    _execute(ample_path, tmp_path / "out", Sink())
    renderer, plan = made[0]
    traced = dict(renderer.renderer._truncated)
    record = json.dumps(renderer.provenance(), sort_keys=True, default=str)
    other = renderer.variant(plan.camera, 1, 5, plan.transfer_nm)
    # whatever a renderer collects into, now or later, the preview has its own
    collected = {
        k: v for k, v in vars(renderer.renderer).items() if isinstance(v, dict | list | set)
    }
    assert collected
    assert [k for k, v in collected.items() if vars(other.renderer)[k] is v] == []
    for window in other.windows():
        other.render(window)
    other.renderer._notes.append("only the preview's")
    assert renderer.renderer._truncated == traced
    assert "only the preview's" not in renderer.renderer.issues
    assert json.dumps(renderer.provenance(), sort_keys=True, default=str) == record


@pytest.mark.parametrize("error", [JobCancelledError("stop"), RuntimeError("stop")])
def test_c6_a_check_that_raises_once_in_the_coarse_pass_is_not_swallowed(
    small_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    started: list[bool] = []
    raised: list[bool] = []
    prepare = live.LivePreview._prepare

    def starting(self: live.LivePreview, *args: Any) -> bool:
        started.append(True)
        return prepare(self, *args)

    def check() -> None:
        in_tracer = threading.current_thread() is not threading.main_thread()
        if started and not raised and not in_tracer:
            raised.append(True)
            raise error

    monkeypatch.setattr(live.LivePreview, "_prepare", starting)
    sink = Sink()
    with pytest.raises(type(error)):
        _execute(small_path, tmp_path / "out", sink, check_cancelled=check)
    assert not sink.lines


def test_c6_cancelling_stops_the_tiles_being_traced(
    run_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Not only between tiles: the check is called inside them, from the tracing threads."""
    plan = _plan(run_path)
    traced: list[Any] = []
    stop = threading.Event()

    def check() -> None:
        if threading.current_thread() is not threading.main_thread():
            stop.set()
        if stop.is_set():
            raise JobCancelledError("stop")

    prepare = plan.backend.prepare

    def counting(scene: Any, request: Any) -> Any:
        renderer = prepare(scene, request)
        plain = renderer.render

        def rendered(window: Any) -> Any:
            found = plain(window)
            traced.append(window)
            return found

        renderer.render = rendered  # type: ignore[method-assign]
        return renderer

    monkeypatch.setattr(plan.backend, "prepare", counting, raising=False)
    with pytest.raises(JobCancelledError):
        execute_run(plan, tmp_path / "out", check_cancelled=check)
    assert not traced, "no tile was traced to its end"


def test_c6_live_preview_off_makes_no_picture(ample_path: Path, tmp_path: Path) -> None:
    class Progress:
        def __init__(self) -> None:
            self.pictures = 0

        def report(self, fraction: float, stage: str) -> None: ...

        def log(self, message: str) -> None: ...

        def raise_if_cancelled(self) -> None: ...

        def publish_preview(self, image: bytes, state: str) -> None:
            self.pictures += 1

        def preview_asked_age_s(self) -> float | None:
            return None

    for on in (False, True):
        progress, out = Progress(), tmp_path / f"out-{on}"
        out.mkdir()
        context = JobContext("job-1", out, progress, progress, ())  # type: ignore[arg-type]
        render_run(RenderRunFileParameters(run_path=str(ample_path), live_preview=on), context)
        assert (progress.pictures > 0) is on
