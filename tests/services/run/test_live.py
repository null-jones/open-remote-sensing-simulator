"""WP-2.4b: pictures of a run while it works.

Criteria 2 (measured time) and 4 (cost) are measured by hand on the car park demo; the tests
here hold what makes them: the coarse picture comes before any tile, and the extra samples and
the picture size are bounded.
"""

from __future__ import annotations

import io
import json
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image
from tests.services.run.conftest import RunWriter, files_of, plate_scene, sensor_document

from orss.atmosphere.model import AtmosphereTables
from orss.errors import JobCancelledError
from orss.instrument import band_radiance
from orss.render.assembly import MeanTransfer, assemble_block, environment_from
from orss.render.transfer import TransferBlock
from orss.services.jobs import JobRunner, OperationRegistry
from orss.services.jobs.context import ProgressReporter
from orss.services.run import live, picture
from orss.services.run.job import register_run_operation
from orss.services.run.pipeline import RunReport, execute_run
from orss.services.run.plan import RunPlan, load_run, plan_run
from orss.services.run.preview import LiveState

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


class Sink:
    def __init__(self) -> None:
        self.pictures: list[tuple[bytes, LiveState]] = []
        self.lines: list[str] = []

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
    small_path: Path, tmp_path: Path
) -> None:
    registry = OperationRegistry()
    register_run_operation(registry, run_files=True)
    runner = JobRunner(tmp_path / "jobs", registry=registry)
    outputs = []
    for on in (True, False):
        out = tmp_path / f"job-{on}"
        job = runner.submit(
            "render.run", {"run_path": str(small_path), "live_preview": on}, output_dir=out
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
    assert last.stage == "assembling"
    assert (last.samples_done, last.samples_total) == (300 * 300 * 8,) * 2
    assert [s.version for _, s in sink.pictures] == list(range(1, len(sink.pictures) + 1))
    assert last.noise is not None
    assert 0 < last.noise.relative_standard_error < 1


def _served_difference(out: Path, png: bytes) -> np.ndarray[Any, Any]:
    """Last live picture against the final one as the preview endpoint serves it, levels."""
    final = picture.final_picture(out.parent, out.name)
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
    monkeypatch.setattr(live, "MAX_SIDE_PX", max_side)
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
    sink = Sink()
    _execute(run_path, tmp_path / "out2", sink)
    # a run this small has no room for refinement: the first pass alone is over the share
    assert {s.preview_samples for _, s in sink.pictures} == {first_pass}
    assert all(max(s.width, s.height) <= live.MAX_SIDE_PX for _, s in sink.pictures)


def test_c4_refinement_changes_the_coarse_picture(
    run_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The coarse area is refined while tiles are traced: with a large share every coarse
    window is traced several times, at both sizes."""
    monkeypatch.setattr(live, "EXTRA_SHARE", 10.0)
    monkeypatch.setattr(live, "_REFINE_OVER_S", 1e-3)
    monkeypatch.setattr(live, "MIN_INTERVAL_S", 0.0)
    plan = _plan(run_path)
    render = plan.backend.prepare

    def slow_prepare(scene: Any, request: Any) -> Any:
        renderer = render(scene, request)
        plain = renderer.render

        def waiting(window: Any) -> Any:
            import time

            time.sleep(1.0)
            return plain(window)

        renderer.render = waiting  # type: ignore[method-assign]
        return renderer

    monkeypatch.setattr(plan.backend, "prepare", slow_prepare, raising=False)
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


def test_a_quick_preview_run_makes_no_pictures(small_path: Path, tmp_path: Path) -> None:
    bundle, pack = load_run(small_path, None)
    sink = Sink()
    plan = plan_run(bundle, small_path.parent, pack=pack, preview=True)
    execute_run(plan, tmp_path / "quick", live=sink)
    assert not sink.pictures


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
