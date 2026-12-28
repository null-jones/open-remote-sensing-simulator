"""WP-1.16h: a tile's memory is bounded by counting. A tile whose path histories pass a fixed
limit is traced as quarters, to the same picture on every machine."""

from __future__ import annotations

import re
import sys
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from tests.render.render_helpers import WL, curve, settings
from tests.render.test_layer_average import compiled, with_lobes

from orss import rust_core
from orss.atmosphere.model import IsotropicSky
from orss.atmosphere.sky import TabulatedSky
from orss.errors import RenderError
from orss.render import renderer as renderer_module
from orss.render import rust_loop
from orss.render.camera import Camera
from orss.render.geometry import box_mesh, plane_mesh, transform_matrix
from orss.render.histories import Histories
from orss.render.ledger import LEDGER, Share
from orss.render.materials import BiLambertian, Lambertian, Mixture
from orss.render.renderer import (
    Rays,
    Renderer,
    estimate_render,
    history_budget,
    history_bytes,
    tile_bytes,
)
from orss.render.scene import RenderScene

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import tile_memory

GRADED = TabulatedSky(0.0, [[1 + np.cos(np.radians(10 * k + 5)) for k in range(36)]] * 13)
LOOPS = ["python", "rust"]
#: a limit at which the tiles of :func:`_renderer` split once or twice
SMALL = 80_000
#: the same for the glass scene, whose tables are far larger: four parts, not 1600
GLASS_SMALL = 24_000_000


def _loop(loop: str, monkeypatch: pytest.MonkeyPatch) -> None:
    if loop == "rust" and rust_core.module() is None:
        pytest.skip("the Rust core is not built")
    monkeypatch.setenv("ORSS_CORE", loop)


def _leaves() -> RenderScene:
    from tests.render.render_helpers import parts_scene

    rng = np.random.default_rng(4)
    placed = [
        (
            plane_mesh(),
            transform_matrix(
                tuple(rng.uniform([-4, -4, 0.2], [4, 4, 2])),
                tuple(rng.uniform(0, 180, 3)),
                (1.2, 1.2, 1),
            ),
            [i % 3],
        )
        for i in range(120)
    ]
    placed.append((box_mesh(), transform_matrix((0, 1, 0.5), (0, 0, 0), (1, 1, 1)), [3]))
    leaves = [
        BiLambertian(curve(f"r{i}", 0.4, 0.3, 0.2 + 0.1 * i), curve(f"t{i}", 0.3, 0.4, 0.3))
        for i in range(3)
    ]
    materials = [*leaves, Lambertian(curve("b", 0.5, 0.5, 0.5))]
    return parts_scene(placed, materials, Lambertian(curve("g", 0.2, 0.3, 0.4)))


def _layered() -> RenderScene:
    return with_lobes(compiled(wall=True))


def _renderer(scene: RenderScene, rows: int = 48, cols: int = 56, **kw: Any) -> Renderer:
    given: dict[str, Any] = {
        "seed": 9,
        "samples_per_pixel": 16,
        "shadow_splits": 4,
        "tile_size": 48,
        "workers": 1,
        "noise_wavelength_nm": (550.0,),
        "surface_reflectance": True,
    }
    return Renderer(
        scene,
        Camera(rows, cols, 0.15, view_zenith_deg=15.0, view_azimuth_deg=180.0),
        40.0,
        150.0,
        sky_bases=[IsotropicSky(), GRADED],
        settings=settings(**{**given, **kw}),
    )


def _image(renderer: Renderer, shaded: bool = True, backwards: bool = False) -> dict[str, Any]:
    """Every output of the frame, as bytes can be compared."""
    shape = renderer.image_shape
    out = {
        "dir": np.zeros((*shape, 3), np.float32),
        "sky": np.zeros((2, *shape, 3), np.float32),
        "surface": np.zeros((*shape, 3), np.float32),
        "noise_dir": np.zeros((4, *shape, 1), np.float32),
        "noise_sky": np.zeros((4, 2, *shape, 1), np.float32),
        "shadow": np.zeros(shape, np.float32),
        "material": np.zeros(shape, np.int32),
        "instance": np.zeros(shape, np.int32),
    }
    blocks = renderer.blocks()[:: -1 if backwards else 1]
    for block_ in blocks:
        tile = renderer.trace_tile(block_, WL if shaded else None)
        block, truth = tile.transfer(WL), tile.truth
        r, c = block.row_offset, block.col_offset
        h, w = block.shape
        at = (slice(r, r + h), slice(c, c + w))
        out["dir"][at] = block.k_dir
        out["sky"][(slice(None), *at)] = block.k_sky
        out["surface"][at] = tile.surface_reflectance(WL)
        assert tile.noise is not None
        out["noise_dir"][(slice(None), *at)] = tile.noise.k_dir
        out["noise_sky"][(slice(None), slice(None), *at)] = tile.noise.k_sky
        out["shadow"][at] = truth.shadow_fraction
        out["material"][at] = truth.material_id
        out["instance"][at] = truth.instance_id
    return out


def _bytes(image: dict[str, Any]) -> dict[str, bytes]:
    return {name: values.tobytes() for name, values in image.items()}


def _leaf_count(renderer: Renderer) -> int:
    return len(renderer.trace_tile(renderer.blocks()[0]).parts)


@pytest.mark.parametrize(
    ("scene", "loop"),
    # glass is traced in Python whichever is asked for, so it is run once
    [(s, loop) for s in ("leaves", "ramp", "mixed") for loop in LOOPS] + [("glass", "python")],
)
def test_c2_tile_sizes_splits_and_workers_give_the_same_bytes(
    scene: str, loop: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every output, to the last bit: a history's spectra are multiplied in the order of their
    symbols, whichever path met them first. Ramp is a layered ground with a gloss, a leaf and
    a mixture."""
    _loop(loop, monkeypatch)
    built = {"leaves": _leaves, "ramp": _layered, "mixed": _mixed_ground, "glass": _glass}[scene]()
    whole = _renderer(built)
    assert _leaf_count(whole) == 1
    one = _bytes(_image(whole))
    tiled = _renderer(built, tile_size=16, workers=3)
    assert len(tiled.blocks()) > 1
    assert _bytes(_image(tiled, backwards=True)) == one
    # glass is slow to trace: a higher limit, which still splits it in four
    limit = GLASS_SMALL if scene == "glass" else SMALL
    monkeypatch.setattr(renderer_module, "TABLE_LIMIT_BYTES", limit)
    split = _renderer(built, workers=8)
    assert _leaf_count(split) >= 4
    assert split.tracer_name == ("python" if split.unsupported else loop)
    assert _bytes(_image(split)) == one


def _pairs(parts: Any, block: tuple[int, int, int, int]) -> dict[str, np.ndarray]:
    """Every (pixel, history) pair of a tile's parts with its weights, sorted."""
    pixel = np.concatenate([renderer_module._places(part, block)[h.pixel] for part, h in parts])
    key = np.concatenate([h.pair_key for _, h in parts])
    weight = np.concatenate([h.weight for _, h in parts])
    order = np.lexsort((key, pixel))
    return {"pixel": pixel[order], "key": key[order], "weight": weight[order]}


@pytest.mark.parametrize("loop", LOOPS)
def test_c2_a_split_follows_the_same_paths_and_uses_no_number_twice(
    loop: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pair by pair, the parts hold what the whole tile holds, with the same weights to the
    bit: each path is traced once, with its own numbers."""
    _loop(loop, monkeypatch)
    block = (0, 0, 48, 48)
    whole = _renderer(_leaves()).trace_tile(block)
    monkeypatch.setattr(renderer_module, "TABLE_LIMIT_BYTES", SMALL)
    split = _renderer(_leaves()).trace_tile(block)
    assert len(split.parts) >= 4
    assert sum(h.n_records for _, h in split.parts) == whole.histories.n_records
    one, other = _pairs(whole.parts, block), _pairs(split.parts, block)
    for name, values in one.items():
        assert np.array_equal(values, other[name]), name


def _pretend(monkeypatch: pytest.MonkeyPatch, gib: int) -> None:
    pages = gib * 2**30 // 4096
    monkeypatch.setattr(
        renderer_module.os, "sysconf", lambda name: {"SC_PHYS_PAGES": pages}.get(name, 4096)
    )


@pytest.mark.parametrize("loop", LOOPS)
def test_c2_the_bytes_are_the_same_on_every_machine_for_any_workers_and_order(
    loop: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """2, 6 and 64 GiB pretended, 1, 3 and 8 workers, tiles backwards: a split render's bytes."""
    _loop(loop, monkeypatch)
    monkeypatch.setattr(renderer_module, "TABLE_LIMIT_BYTES", SMALL)
    scene = _leaves()
    first = None
    for gib, workers, backwards in ((2, 1, False), (6, 3, True), (64, 8, False)):
        _pretend(monkeypatch, gib)
        made = _renderer(scene, tile_size=32, workers=workers)
        assert any(len(made.trace_tile(b).parts) > 1 for b in made.blocks())
        image = _bytes(_image(made, backwards=backwards))
        first = first or image
        assert image == first
    # and as the tiles in flight trace them
    made = _renderer(scene, tile_size=32, workers=3)
    for tile in made.tiles(WL):
        r, c = tile.row_offset, tile.col_offset
        found = np.frombuffer(first["dir"], np.float32).reshape(48, 56, 3)
        h, w = tile.missed.shape
        assert tile.transfer(WL).k_dir.astype(np.float32).tobytes() == (
            found[r : r + h, c : c + w].tobytes()
        )


@pytest.mark.parametrize("loop", LOOPS)
def test_c1_no_block_holds_more_histories_than_the_limit(
    loop: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """By the tracers' own counts; and a tile shaded as it is traced keeps none of them."""
    _loop(loop, monkeypatch)
    monkeypatch.setattr(renderer_module, "TABLE_LIMIT_BYTES", SMALL)
    made = _renderer(_leaves())
    held: list[int] = []
    inner = Renderer._leaves

    def spy(self: Renderer, block: Any, *args: Any) -> Any:
        for part, result in inner(self, block, *args):
            held.append(result.histories.table_bytes)
            yield part, result

    monkeypatch.setattr(Renderer, "_leaves", spy)
    tile = made.trace_tile((0, 0, 48, 48), WL)
    assert len(held) >= 4
    assert 0 < max(held) <= SMALL
    assert sum(held) > SMALL  # it did not fit whole
    assert tile.parts == ()
    with pytest.raises(RenderError, match="shaded as it was traced"):
        tile.transfer(WL[:2])


@pytest.mark.parametrize("loop", LOOPS)
def test_a_pixel_alone_over_the_limit_is_traced_and_said(
    loop: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    _loop(loop, monkeypatch)
    block = (20, 20, 3, 4)
    whole = _renderer(_leaves()).trace_tile(block).transfer(WL)
    monkeypatch.setattr(renderer_module, "TABLE_LIMIT_BYTES", 5)
    made = _renderer(_leaves())
    tile = made.trace_tile(block)
    assert len(tile.parts) == 12
    np.testing.assert_allclose(tile.transfer(WL).k_dir, whole.k_dir, rtol=5e-7, atol=0)
    assert any("light paths of 12 pixels alone" in note for note in made.issues)


@pytest.mark.parametrize("loop", LOOPS)
def test_c4_a_split_tile_is_checked_before_every_bounce_and_can_be_stopped(
    loop: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``check`` is called as often as the camera and bounce rays are intersected, in the
    stopped blocks and in their quarters, and raising late in the retracing stops the tile."""
    _loop(loop, monkeypatch)
    monkeypatch.setattr(renderer_module, "TABLE_LIMIT_BYTES", SMALL)
    made = _renderer(_leaves())
    calls = {"check": 0, "intersect": 0, "stop": 0}
    intersect = made.intersector.intersect

    def counted(*args: Any) -> Any:
        calls["intersect"] += 1
        return intersect(*args)

    def check() -> None:
        calls["check"] += 1
        if calls["check"] == calls["stop"]:
            raise KeyboardInterrupt

    monkeypatch.setattr(made.intersector, "intersect", counted)
    made.check = check
    assert len(made.trace_tile((0, 0, 48, 48)).parts) >= 4
    assert calls["check"] == calls["intersect"]
    calls.update(stop=calls["check"] - 2, check=0, intersect=0)
    with pytest.raises(KeyboardInterrupt):
        made.trace_tile((0, 0, 48, 48))
    assert calls["intersect"] == calls["stop"] - 1


def test_c1_the_planned_tile_is_the_fixed_parts_and_the_histories(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Nothing of it is measured or piloted: the noise groups enter as their sums and the
    estimates made of them, the histories as the limit of a table and its working copies."""
    plain = settings(samples_per_pixel=64, tile_size=32)
    noisy = settings(samples_per_pixel=64, tile_size=32, noise_wavelength_nm=(450.0, 550.0))
    without = tile_bytes(plain, 32, 32, 2, 10)
    assert tile_bytes(noisy, 32, 32, 2, 10) - without == 32 * 32 * 2 * 8 * 4 * 3 * 2
    most = history_bytes(plain, 32 * 32, 2, Rays())
    monkeypatch.setattr(renderer_module, "TABLE_LIMIT_BYTES", 1000)
    # records and the two tables of a merge are alive together here, not the shading too
    copies = renderer_module._HISTORY_COPIES - 1
    assert history_bytes(plain, 32 * 32, 2, Rays()) == most - copies * (288 * 2**20 - 1000)
    monkeypatch.undo()
    # a small tile cannot have more histories than its samples make
    few = settings(samples_per_pixel=1, tile_size=8, max_depth=2)
    assert history_bytes(few, 8 * 8, 2, Rays()) < 16 * 2**20
    made = _renderer(_leaves(), workers=8)
    estimate = estimate_render(made.scene, made.camera, made.settings, 2, 100)
    figures = made.tile_figures(100)
    assert estimate.tiles_in_flight == figures.in_flight == 2  # the image has two tiles
    # every tile in flight may take the most, up to the budget for all of them
    assert figures.history_bytes == max(
        figures.most_bytes, min(history_budget(made.settings), 2 * figures.most_bytes)
    )
    assert estimate.peak_bytes > figures.total_bytes
    assert made.provenance()["table_limit_bytes"] == made.table_limit_bytes


@pytest.mark.parametrize(("loop", "copies"), [("python", 7), ("rust", 4)])
def test_c3_tiles_split_sooner_only_at_many_samples(
    loop: str, copies: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A tile of an example scene (tables up to 261 MiB at 64 samples) is whole in either loop."""
    _loop(loop, monkeypatch)
    assert _renderer(_leaves(), samples_per_pixel=255).table_limit_bytes == 288 * 2**20
    many = _renderer(_leaves(), samples_per_pixel=256)
    assert many.table_limit_bytes == 288 * 2**20 * 3 // copies


def test_c1_a_process_that_keeps_freed_blocks_is_planned_with_them(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On macOS without ``MallocLargeCache=0``: 0.6 more of the histories; the ledger and the
    split are the same, so the bytes of the output are too."""
    made = _renderer(_leaves())
    returned, one = made.tile_figures(10), made.tile_memory((0, 0, 48, 48), 10)
    total = returned.total_bytes
    assert returned.kept_bytes == 0
    monkeypatch.setattr(renderer_module._os, "large_blocks_are_kept", lambda: True)
    kept = made.tile_figures(10)
    assert (kept.history_bytes, kept.most_bytes) == (returned.history_bytes, returned.most_bytes)
    assert (kept.total_bytes, kept.kept_bytes) == (total, int(0.6 * returned.history_bytes))
    assert made.tile_memory((0, 0, 48, 48), 10) - one == int(0.6 * returned.most_bytes)


@pytest.mark.parametrize(
    ("platform", "value", "kept"),
    [("darwin", None, True), ("darwin", "0", False), ("linux", None, False)],
)
def test_c1_freed_blocks_are_kept_on_macos_alone(
    platform: str, value: str | None, kept: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(renderer_module._os.sys, "platform", platform)
    monkeypatch.delenv("MallocLargeCache", raising=False)
    if value is not None:
        monkeypatch.setenv("MallocLargeCache", value)
    assert renderer_module._os.large_blocks_are_kept() is kept


def test_c1_a_program_is_started_again_once_and_only_where_it_may(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Never for library use, under pytest or a debugger, or where the user has set the
    allocator; after the restart the setting it made keeps it from another."""
    system = renderer_module._os
    started: list[list[str]] = []
    monkeypatch.setattr(system.os, "execv", lambda path, argv: started.append(argv))
    monkeypatch.setattr(system.sys, "platform", "darwin")
    monkeypatch.setattr(system.sys, "gettrace", lambda: None)  # coverage traces
    for name in ("MallocLargeCache", "ORSS_THRIFTY"):
        monkeypatch.setenv(name, "1")  # so that what the restart sets is taken back
        monkeypatch.delenv(name)
    monkeypatch.setattr(system, "_may_restart", [True])
    assert not system.can_be_thrifty()  # pytest is imported
    monkeypatch.delitem(sys.modules, "pytest")
    monkeypatch.setattr(system, "_may_restart", [])
    system.restart_thrifty()
    monkeypatch.setattr(system, "_may_restart", [True])
    monkeypatch.setattr(system.sys, "gettrace", lambda: print)
    system.restart_thrifty()
    monkeypatch.setattr(system.sys, "gettrace", lambda: None)
    monkeypatch.setenv("MallocLargeCache", "1")
    system.restart_thrifty()
    assert not started
    monkeypatch.delenv("MallocLargeCache")
    assert not system.is_thrifty()
    system.restart_thrifty()
    system.restart_thrifty()
    assert started == [sys.orig_argv]
    assert system.is_thrifty()


def test_c3_the_tiles_in_flight_do_not_count_their_histories_at_their_worst() -> None:
    """Eight tiles of little: eight at once, as without histories."""
    made = _renderer(_leaves(), rows=384, cols=48, workers=8, memory_budget_bytes=2**30)
    assert made.tiles_in_flight(100) == 8


@pytest.mark.parametrize("workers", [1, 2, 8])
@pytest.mark.parametrize("loop", LOOPS)
def test_c1_the_histories_of_all_tiles_stay_within_the_budget(
    loop: str, workers: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A budget of little more than one tile: tiles wait, and the bytes are the same."""
    _loop(loop, monkeypatch)
    monkeypatch.setattr(renderer_module, "TABLE_LIMIT_BYTES", SMALL)
    monkeypatch.setattr(renderer_module, "_RECORD_BYTES", 1)
    free = _renderer(_leaves(), rows=96, tile_size=24, workers=1)
    wanted = _bytes(_image(free))
    most = free.tile_figures(WL.size).most_bytes
    budget = most + 100_000
    made = _renderer(_leaves(), rows=96, tile_size=24, workers=workers, history_budget_bytes=budget)
    assert made.tiles_in_flight(WL.size) == min(workers, 12)
    monkeypatch.setattr(LEDGER, "peak_bytes", 0)
    waited: list[int] = []
    wait = LEDGER._changed.wait
    monkeypatch.setattr(LEDGER._changed, "wait", lambda t: waited.append(1) or wait(t))
    found = np.zeros((96, 56, 3), np.float32)
    for tile in made.tiles(WL):
        h, w = tile.missed.shape
        at = (slice(tile.row_offset, tile.row_offset + h), slice(tile.col_offset, None))
        found[at[0], tile.col_offset : tile.col_offset + w] = tile.transfer(WL).k_dir
    assert found.tobytes() == wanted["dir"]
    assert 0 < LEDGER.peak_bytes <= max(made.tile_figures(WL.size).history_bytes, most)
    assert LEDGER.total_bytes == 0
    if workers == 8:
        assert waited


@pytest.mark.parametrize("loop", LOOPS)
def test_c4_a_tile_that_raises_leaves_nothing_counted(
    loop: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    _loop(loop, monkeypatch)
    made = _renderer(_leaves())
    calls: list[int] = []

    def check() -> None:
        calls.append(1)
        if len(calls) == 4:
            raise KeyboardInterrupt

    made.check = check
    with pytest.raises(KeyboardInterrupt):
        made.trace_tile((0, 0, 48, 48), WL)
    assert LEDGER.total_bytes == 0
    assert not LEDGER._shares


@pytest.mark.parametrize("loop", LOOPS)
def test_c1_a_count_past_the_plan_is_cut_and_said(
    loop: str, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A tile split many times counts within its plan and says nothing; a plan too low by force
    is kept to, with both numbers in the log."""
    _loop(loop, monkeypatch)
    monkeypatch.setattr(renderer_module, "TABLE_LIMIT_BYTES", SMALL)
    renderer = _renderer(_leaves(), noise_wavelength_nm=())
    assert _leaf_count(renderer) >= 4
    assert "more than the" not in caplog.text
    with LEDGER.share(10**9, 1000) as share:
        renderer._traced((0, 0, 8, 8), None, None, share)
        assert 0 < share.held_bytes <= 1000
    assert re.search(r"holds \d+ bytes of path histories, more than the 1000 planned", caplog.text)


def test_c3_a_tile_of_a_plain_scene_is_traced_whole() -> None:
    """At the limit as it is, so a common run loses nothing to stopped tiles."""
    made = _renderer(_leaves(), tile_size=48, samples_per_pixel=64)
    tile = made.trace_tile((0, 0, 48, 48))
    assert len(tile.parts) == 1
    assert tile.histories.table_bytes < renderer_module.TABLE_LIMIT_BYTES / 2


def _check(name: str) -> None:
    """The planned figure of one tile is above its measured peak."""
    found = tile_memory.measured(name)
    assert found["planned"] >= found["peak"], found


@pytest.mark.parametrize("name", ["small_colours", "small_leaves", "small_splits"])
def test_c1_the_planned_figure_is_above_the_measured_peak(name: str) -> None:
    _check(name)


#: the cases of the review of WP-1.16g, above all those its estimate failed: a dense part in
#: an empty image (``uneven``) and many samples in a small tile
REVIEW = [
    "glass",
    "stacks70",
    "materials500",
    "layers30",
    "metal_leaves",
    "plain421",
    "uneven",
    "uneven256",
    "samples1024",
]


@pytest.mark.slow
@pytest.mark.parametrize("loop", LOOPS)
@pytest.mark.parametrize("name", [*REVIEW, "colours400", "leaves64", "leaves256", "splits16"])
def test_c1_the_planned_figure_holds_for_hostile_tiles(
    name: str, loop: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    _loop(loop, monkeypatch)
    _check(name)


@pytest.mark.slow
@pytest.mark.parametrize("loop", LOOPS)
@pytest.mark.parametrize("workers", [1, 2, 8])
@pytest.mark.parametrize(
    ("name", "tile"),
    [("uneven", 128), ("samples1024", 16), ("splits16", 64), ("leaves64", 32)],
)
def test_c1_the_planned_figure_holds_for_the_sum_over_all_tiles(
    name: str, tile: int, workers: int, loop: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A budget for the histories of 512 MiB and one tile."""
    _loop(loop, monkeypatch)
    found = tile_memory.measured(name, workers, tile)
    assert found["planned"] >= found["peak"], found
    assert 0 < found["counted"] <= found["budget"], found


@pytest.mark.slow
@pytest.mark.parametrize("loop", LOOPS)
def test_c1_tiles_of_many_samples_split_wait_and_keep_to_the_budget(
    loop: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Four dense tiles of 160 samples with 8 workers, about 6 minutes in the Python tracer: they
    are split, have to wait for one another, and their sum stays within the budget."""
    _loop(loop, monkeypatch)
    found = tile_memory.measured("dense160", 8, 64)
    assert found["planned"] >= found["peak"], found
    assert 0 < found["counted"] <= found["budget"], found
    assert found["split"] > 0, found
    assert found["waited"] > 0, found


@pytest.mark.parametrize("loop", LOOPS)
def test_the_estimate_counts_the_cores_copy_of_the_scene(
    loop: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the Rust loop chosen the estimate is larger by :func:`rust_loop.scene_copy_bytes`."""
    if rust_core.module() is None:
        pytest.skip("the Rust core is not built")
    # the histories as the Python loop's without its records, so that the loops differ only by
    # the copy (tests of their own have what each counts beside the table)
    monkeypatch.setattr(renderer_module, "_RECORD_BYTES", 0)
    counted = renderer_module.history_bytes
    monkeypatch.setattr(
        renderer_module,
        "history_bytes",
        lambda given, pixels, bases, rays: counted(
            given, pixels, bases, replace(rays, waiting=True)
        ),
    )
    scene, camera = _leaves(), Camera(32, 32, 0.2)
    monkeypatch.setenv("ORSS_CORE", "python")
    without = estimate_render(scene, camera, settings(), 1, 3).peak_bytes
    monkeypatch.setenv("ORSS_CORE", loop)
    found = estimate_render(scene, camera, settings(), 1, 3).peak_bytes
    copy = rust_loop.scene_copy_bytes(scene.geometry(np.zeros(3)), scene.materials.textures)
    assert copy > 0
    assert found - without == (copy if loop == "rust" else 0)


def _mixed_ground() -> RenderScene:
    from tests.render.render_helpers import parts_scene

    both = Mixture(curve("a", 0.3, 0.4, 0.5), curve("b", 0.6, 0.5, 0.4), 0.5)
    return parts_scene([], [], both)


def _glass() -> RenderScene:
    case = tile_memory.CASES["glass"]
    return tile_memory.build(case, tile_memory.settings_of(case)).scene


def _wet() -> RenderScene:
    from tests.render import test_water_review as review

    return review.compiled(review.document(review.shelf()))


def _walled() -> RenderScene:
    """A turbid pool with walls, a step and a sloping bed: the most a bounce can write."""
    from tests.render import test_water_bed as bed

    outline = bed.rectangle(-2, -2, 2, 2)
    zones = [(1.0, 0, bed.rectangle(-2, -2, -0.5, 2)), (10.0, 0, None)]
    scene = bed.pool(zones, [bed.grey(0.5)], outline=outline, optics=bed.turbid())
    assert scene.water is not None
    slope = bed.Slope((0.0, 0.0), 15.0, 90.0)
    water = bed.Water(scene.water.bottom, bed.turbid(), outline, slope=slope)
    return bed.with_water(scene, water)


@pytest.mark.parametrize("loop", LOOPS)
@pytest.mark.parametrize("build", [_leaves, _layered, _mixed_ground, _glass, _wet, _walled])
def test_c1_no_tile_counts_more_than_its_rays_can_give(
    build: Callable[[], RenderScene], loop: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """What a tile holds of the shared budget is bounded by its rays where that is below the
    limit, and no tile counts more. A tile of camera hits alone on a mixed ground comes near
    it: two histories a sample of the five allowed."""
    _loop(loop, monkeypatch)
    near = build is _mixed_ground
    renderer = _renderer(
        build(),
        8,
        8,
        samples_per_pixel=1 if near else 4,
        shadow_splits=1,
        max_depth=1 if near else 3,
        noise_wavelength_nm=(),
        surface_reflectance=False,
    )
    rays = renderer_module.scene_rays(renderer.scene, waiting=renderer._compiled is None)
    bound = history_bytes(renderer.settings, 64, len(renderer.sky_bases), rays)
    assert bound < 3 * renderer_module.TABLE_LIMIT_BYTES
    assert renderer.tile_figures(WL.size).history_bytes == bound
    seen: list[int] = []
    monkeypatch.setattr(Share, "hold", lambda self, n_bytes: seen.append(n_bytes))
    huge = 10**10  # so that nothing is cut to the reservation before it is compared with it
    renderer.history_figures = replace(
        renderer.tile_figures(WL.size), history_bytes=huge, most_bytes=huge
    )
    renderer.trace_tile((0, 0, 8, 8), WL)
    assert 0 < max(seen) <= bound, (max(seen), bound)
    if near:
        assert max(seen) > bound / 6, (max(seen), bound)


def test_c5_the_count_of_a_table_has_its_pairs_and_its_histories() -> None:
    """3 pixels, 4 channels, two histories of which the longer has 3 spectra: 3 pairs of
    24 + 8 * 4 bytes and 2 histories of 12 + 2 * 3."""
    table = Histories(3, 4)
    pixel = np.array([0, 0, 1])
    key = np.array([7, 7, 9], np.uint64)
    symbols = np.array([[1, 0, 0], [1, 0, 0], [1, 2, 3]], np.uint16)
    table.add(pixel, key, symbols, np.array([1, 1, 3]), 0, np.ones(3, np.float32))
    table.add(np.array([2]), key[:1], symbols[:1], np.array([1]), 0, np.ones(1, np.float32))
    table.compact()
    assert table.table_bytes == 3 * (24 + 8 * 4) + 2 * (12 + 2 * 3)


_SURFACES: dict[str, dict[str, Any]] = {
    "dry": {"glass_or_metal": False, "gloss": False, "two_spectra": False},
    "split": {"glass_or_metal": False, "gloss": True, "spectra_per_hit": 3},
    "water": {
        "glass_or_metal": False,
        "gloss": False,
        "water_spectra": 2,
        "scatters": True,
        "bed_spectra": 2,
    },
    "glass": {"glass_or_metal": True, "gloss": False},
    "ramp": {"glass_or_metal": False, "gloss": True},
}


@pytest.mark.parametrize(
    ("name", "rays", "pairs", "one"),
    [
        # 200 camera samples by 4 ways, 4 vertices: terms a vertex, the leaving, the split
        ("dry", Rays(1, 0, 0, 1), 800 * 5, 36 + 8 * 3 + 2 * 4),
        ("split", Rays(4, 3, 0, 1), 800 * 20, 36 + 8 * 3 + 2 * 4),
        # 6 + 5 x 2 + 2 terms under water; (2 + 6 x 2) x 16 x 2 + 2 + 4 x 20 records, twice
        ("water", Rays(18, 0, 2 * 530, 3), 800 * 73 + 100 * 1060, 36 + 8 * 3 + 2 * 12),
        ("glass", Rays(9, 0, 0, 3), 800 * 37, 36 + 8 * 3 + 2 * 12),
        ("ramp", Rays(4, 0, 0, 1), 800 * 17, 36 + 8 * 3 + 2 * 4),
    ],
)
def test_c1_the_bound_of_a_tile_counted_by_hand(
    name: str, rays: Rays, pairs: int, one: int
) -> None:
    """100 pixels of 2 samples, 4 shadow splits, depth 3, two sky bases; three copies of the
    table while it is shaded, or two while it is merged with 270 B a waiting record (Python) or
    one batch's answer of 48 B a ray (Rust), whichever is more."""
    given = settings(samples_per_pixel=2, shadow_splits=4, max_depth=3)
    assert Rays.of(**_SURFACES[name]) == rays
    table = pairs * one
    assert history_bytes(given, 100, 2, rays) == max(3 * table, 2 * table + 270 * 2 * pairs)
    core = replace(rays, waiting=False)
    assert history_bytes(given, 100, 2, core) == max(3 * table, 2 * table + 48 * 800)


def test_c1_the_answer_that_is_coming_is_counted(monkeypatch: pytest.MonkeyPatch) -> None:
    """The Rust loop: before a batch is answered, what its answer may add to the table, 8 x 8
    pixels x 16 samples x (24 + 8 x 3 channels) B."""
    _loop("rust", monkeypatch)
    coming: list[int] = []
    trace = rust_loop.trace_block

    def spy(*args: Any, **kw: Any) -> Any:
        hold = kw["hold"]

        def seen(table_bytes: int, records: int, more: int = 0) -> None:
            coming.append(more)
            hold(table_bytes, records, more)

        return trace(*args, **{**kw, "hold": seen})

    monkeypatch.setattr(rust_loop, "trace_block", spy)
    renderer = _renderer(_leaves(), 8, 8, shadow_splits=1, noise_wavelength_nm=())
    assert renderer.tracer_name == "rust"
    renderer.trace_tile((0, 0, 8, 8))
    assert max(coming) == 8 * 8 * 16 * 48


def test_c1_a_merge_is_counted() -> None:
    held: list[tuple[int, int]] = []
    merged = Histories(2, 1, hold=lambda table, records: held.append((table, records)))
    merged.add(
        np.array([0, 1]),
        np.array([5, 5], np.uint64),
        np.array([[1], [1]], np.uint16),
        np.array([1, 1], np.int32),
        0,
        np.ones(2),
    )
    merged.compact()
    # two pairs of 32 B and one history of one symbol, 14 B
    assert held == [(0, 2), (2 * 32 + 14, 0)]


@pytest.mark.parametrize("loop", LOOPS)
def test_c1_memory_given_up_is_counted_as_free(
    loop: str, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A tile's share goes to nothing after each block stopped and after each part is done."""
    _loop(loop, monkeypatch)
    monkeypatch.setattr(renderer_module, "TABLE_LIMIT_BYTES", SMALL)
    asked: list[int] = []
    hold = Share.hold

    def spy(share: Share, n_bytes: int) -> None:
        if sys._getframe(1).f_code.co_name in ("_leaves", "trace_tile"):  # not a loop's
            asked.append(n_bytes)
        hold(share, n_bytes)

    monkeypatch.setattr(Share, "hold", spy)
    renderer = _renderer(_leaves())
    with caplog.at_level("DEBUG", logger="orss.render.renderer"):
        parts = len(renderer.trace_tile((0, 0, 48, 48)).parts)
    stopped = caplog.text.count("splitting the block")
    assert parts >= 4
    assert asked.count(0) == parts + stopped


def test_c1_the_shared_budget_is_within_its_bounds(monkeypatch: pytest.MonkeyPatch) -> None:
    """A sixth of the machine, at least 2 GiB or a quarter of a small one, at most 4 GiB; for
    one tile at least, and for every tile in flight where it can."""
    for gib, expected in ((2, 0.5), (6, 1.5), (18, 3.0), (64, 4.0)):
        _pretend(monkeypatch, gib)
        assert history_budget(settings()) == int(expected * 2**30)
    for budget, shares in ((1, 1), (2**40, 2)):
        made = _renderer(_leaves(), workers=2, history_budget_bytes=budget)
        figures = made.tile_figures()
        assert figures.in_flight == 2
        assert figures.history_bytes == shares * figures.most_bytes
