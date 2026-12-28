"""WP-1.10a, the review's findings: each test fails if the fault it names is put back."""

from __future__ import annotations

import dataclasses
import hashlib
import inspect
import io
import json
import math
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import yaml
from PIL import Image
from tests.materials.viewkit import Spec, make_pack
from tests.services.run.conftest import RunWriter, files_of, plate_scene, sensor_document
from tests.services.run.test_chain import DETECTOR, EVERYTHING, busy_scene, labels_of, layers
from typer.testing import CliRunner

from orss import _os
from orss.atmosphere.solar_irradiance import synthetic_solar_irradiance
from orss.cli.main import app
from orss.core import SpectralGrid
from orss.errors import (
    InvalidJobRequestError,
    MaterialPackFormatError,
    RunOutputError,
    SpecValidationError,
)
from orss.instrument.spec import SensorSpec
from orss.io import read_zarr
from orss.render import rust_loop
from orss.render.camera import Camera as RenderCamera
from orss.render.renderer import Renderer as PathRenderer
from orss.services.atmosphere import resolve_atmosphere
from orss.services.jobs import JobRunner, OperationRegistry
from orss.services.jobs.models import JobInput
from orss.services.projects import Workspace, save_document, snapshot_run
from orss.services.run import load_run, pipeline, plan, run_file
from orss.services.run import renderer as renderer_module
from orss.services.run.accuracy import dark_radiance, view_angle_error, view_angle_errors
from orss.services.run.estimate import estimate_run
from orss.services.run.job import register_run_operation
from orss.services.run.materials import RunSpectra
from orss.services.run.output import staging_directory, sweep_dead_runs
from orss.services.run.project import load_project_bundle
from orss.services.specs.crosscheck import load_run_bundle


def _small(write_run: RunWriter, scene: dict[str, Any] | None = None, **run: Any) -> Path:
    return write_run(scene or plate_scene(), sensor_document(pixels=16), **run)


def _summary(out: Path) -> dict[str, Any]:
    return dict(json.loads((out / "summary.json").read_text()))


def _nothing_left(parent: Path) -> list[str]:
    return [p.name for p in parent.iterdir() if p.name.startswith(".")]


def _never(*args: Any, **kwargs: Any) -> None:
    raise AssertionError("the pack was loaded")


# --------------------------------------------------------------------------- 1: overwrite


@pytest.mark.parametrize("intruder", ["notes.txt", "analysis/fig.csv", "product.zarr/mine.txt"])
def test_overwrite_refuses_what_the_run_did_not_write(
    write_run: RunWriter, tmp_path: Path, intruder: str
) -> None:
    run = _small(write_run)
    out = tmp_path / "out"
    run_file(run, out)
    (out / intruder).parent.mkdir(exist_ok=True)
    (out / intruder).write_text("mine")
    before = files_of(out)
    with pytest.raises(RunOutputError, match=intruder.split("/")[0]):
        run_file(run, out, overwrite=True)
    assert files_of(out) == before


def test_overwrite_tolerates_a_file_browser_and_replaces(
    write_run: RunWriter, tmp_path: Path
) -> None:
    run = _small(write_run)
    out = tmp_path / "out"
    run_file(run, out)
    listed = _summary(out)["files"]
    assert sorted(listed) == sorted(files_of(out))
    (out / ".DS_Store").write_text("x")
    run_file(run, out, overwrite=True)
    assert sorted(files_of(out)) == sorted(listed)
    assert not _nothing_left(tmp_path)


def test_a_file_added_while_the_run_works_is_kept(write_run: RunWriter, tmp_path: Path) -> None:
    run = _small(write_run)
    out = tmp_path / "out"
    run_file(run, out)

    def meddle(fraction: float, stage: str) -> None:
        if stage == "writing":
            (out / "late.txt").write_text("mine")

    with pytest.raises(RunOutputError, match=r"late\.txt"):
        run_file(run, out, overwrite=True, progress=meddle)
    assert (out / "late.txt").read_text() == "mine"


# --------------------------------------------------------------------------- 2 and 8: the hash


def _mesh_scene() -> dict[str, Any]:
    scene = plate_scene()
    scene["objects"] = {
        "tri": {
            "geometry": {"type": "mesh", "path": "tri.obj"},
            "transform": {"translation_m": [0, 0, 1]},
            "material": "grey",
            "semantic_class": "thing",
            "instance_id": 1,
        }
    }
    return scene


def _mesh(path: Path, size: float) -> None:
    path.write_text(f"v 0 0 0\nv {size} 0 0\nv 0 {size} 0\nf 1 2 3\n")


def _hash(run: Path, out: Path, **kwargs: Any) -> str:
    run_file(run, out, **kwargs)
    return str(_summary(out)["input_documents_hash"])


def test_mesh_contents_are_in_the_hash(write_run: RunWriter, tmp_path: Path) -> None:
    run = _small(write_run, _mesh_scene(), samples_per_pixel=2)
    _mesh(run.parent / "tri.obj", 2.0)
    first = _hash(run, tmp_path / "a")
    _mesh(run.parent / "tri.obj", 3.0)
    assert _hash(run, tmp_path / "b") != first


def test_a_mesh_edited_while_rendering_keeps_the_hash_of_what_was_rendered(
    write_run: RunWriter, tmp_path: Path
) -> None:
    run = _small(write_run, _mesh_scene(), samples_per_pixel=2)
    _mesh(run.parent / "tri.obj", 2.0)
    first = _hash(run, tmp_path / "a")

    def meddle(fraction: float, stage: str) -> None:
        if stage.startswith("rendering"):
            _mesh(run.parent / "tri.obj", 9.0)

    assert _hash(run, tmp_path / "b", progress=meddle) == first


def test_a_bad_mesh_is_refused_before_rendering_and_names_the_object(
    write_run: RunWriter, tmp_path: Path
) -> None:
    run = _small(write_run, _mesh_scene())
    (run.parent / "tri.obj").write_text("v 0 0 0\nf 1 2 3\n")
    with pytest.raises(SpecValidationError) as caught:
        run_file(run, tmp_path / "out")
    assert any(i.path.startswith("/objects/tri") for i in caught.value.issues)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("fault", ["link", "letter case"])
def test_a_mesh_that_cannot_be_hashed_is_refused_before_rendering(
    write_run: RunWriter, tmp_path: Path, fault: str
) -> None:
    run = _small(write_run, _mesh_scene(), samples_per_pixel=2)
    if fault == "link":
        _mesh(run.parent / "real.obj", 2.0)
        (run.parent / "tri.obj").symlink_to(run.parent / "real.obj")
    else:
        _mesh(run.parent / "Tri.obj", 2.0)
    stages: list[str] = []
    with pytest.raises(SpecValidationError):
        run_file(run, tmp_path / "out", progress=lambda _, stage: stages.append(stage))
    assert not any(stage.startswith("rendering") for stage in stages)


def test_pack_contents_are_in_the_hash(write_run: RunWriter, tmp_path: Path) -> None:
    scene = plate_scene()
    scene["materials"]["grey"]["reflectance"] = {"type": "class", "class": "soil.dry.loam"}
    run = _small(write_run, scene, samples_per_pixel=2)
    grid = SpectralGrid(np.arange(400.0, 1001.0, 5.0))
    hashes = [
        _hash(
            run,
            tmp_path / f"o{level}",
            materials=make_pack(
                grid, [Spec(np.full(grid.size, level), class_name="soil.dry.loam")]
            ),
        )
        for level in (0.2, 0.3)
    ]
    assert hashes[0] != hashes[1]


# --------------------------------------------------------------------------- 3 and 4: resources


def test_the_disk_estimate_matches_what_is_written(
    write_run: RunWriter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = write_run(
        busy_scene(),
        sensor_document(pixels=64, detector=DETECTOR),
        atmosphere="midlatitude_summer_clear",
        outputs=EVERYTHING,
        samples_per_pixel=2,
    )
    measured: dict[str, int] = {}
    write = pipeline._write

    def measure(*args: Any) -> Any:
        staging = args[2]
        measured["scratch"] = sum(f.stat().st_size for f in (staging / "scratch").iterdir())
        report = write(*args)
        measured["output"] = sum(
            f.stat().st_size for f in staging.rglob("*") if f.is_file() and "scratch" not in f.parts
        )
        return report

    monkeypatch.setattr(pipeline, "_write", measure)
    run_file(run, tmp_path / "out")
    estimate = estimate_run(load_run_bundle(run))
    # scratch is raw arrays (plus a 128-byte header each); the output is compressed, so it is
    # below the raw estimate apart from the store's metadata
    assert 0.9 * estimate.scratch_bytes < measured["scratch"] <= estimate.scratch_bytes + 4096
    assert measured["output"] <= estimate.output_bytes


@pytest.mark.parametrize("short_of", ["disk", "memory"])
def test_a_run_that_does_not_fit_is_refused_before_anything_slow(
    write_run: RunWriter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, short_of: str
) -> None:
    run = _small(write_run)
    if short_of == "disk":
        monkeypatch.setattr(shutil, "disk_usage", lambda _: SimpleNamespace(free=10))
    else:
        monkeypatch.setenv("ORSS_MEMORY_BUDGET_GB", "0.01")
    monkeypatch.setattr("orss.services.run.api.load_run", _never)
    with pytest.raises(RunOutputError, match=short_of):
        run_file(run, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_the_command_states_what_to_expect(write_run: RunWriter, tmp_path: Path) -> None:
    result = CliRunner().invoke(app, ["run", str(_small(write_run)), "-o", str(tmp_path / "o")])
    assert result.exit_code == 0, result.output
    assert "Expect: 16 x 16 pixels" in result.output
    assert "GB of memory" in result.output


# --------------------------------------------------------------------------- 5: stopping


# Windows has no request to stop from outside: SIGTERM ends the process there
_STOPS = [signal.SIGTERM, *([signal.SIGKILL] if sys.platform != "win32" else [])]


@pytest.mark.parametrize("how", _STOPS)
def test_a_stopped_run_leaves_no_partial_files(
    write_run: RunWriter, tmp_path: Path, how: signal.Signals
) -> None:
    run = write_run(plate_scene(), sensor_document(pixels=256), samples_per_pixel=4096)
    place = tmp_path / "place"
    place.mkdir()
    out = place / "out"
    process = subprocess.Popen(
        [str(Path(sys.executable).with_name("orss")), "run", str(run), "-o", str(out)],
        stderr=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        text=True,
    )
    with process:
        assert process.stderr is not None
        for line in process.stderr:
            if "rendering" in line:
                break
        assert _nothing_left(place)
        asked = time.monotonic()
        process.send_signal(how)
        process.wait(30)
        if sys.platform == "win32":
            assert process.returncode != 0
        else:
            assert process.returncode == (143 if how == signal.SIGTERM else -signal.SIGKILL)
        if how == signal.SIGTERM:
            # far less than the minutes the run has left, with room for a loaded machine
            assert time.monotonic() - asked < 20.0
    while _nothing_left(place) and time.monotonic() - asked < 20.0:
        time.sleep(0.1)
    assert not _nothing_left(place)
    assert not out.exists()


def test_leftovers_of_dead_runs_are_swept_and_live_ones_are_not(tmp_path: Path) -> None:
    dead = tmp_path / ".out.partial-dead"
    dead.mkdir()
    (dead / ".lock").touch()
    with staging_directory(tmp_path / ".out.partial-live") as live:
        sweep_dead_runs(tmp_path, "out")
        assert live.is_dir()
        assert not dead.exists()
    assert not list(tmp_path.iterdir())


def test_a_slow_step_is_interrupted_within_two_seconds() -> None:
    class _StopError(Exception):
        pass

    def check() -> None:
        raise _StopError

    started = time.monotonic()
    with pytest.raises(_StopError):
        pipeline._interruptible(lambda: time.sleep(20), check)
    assert time.monotonic() - started < 2.0


# --------------------------------------------------------------------------- 6: refused early


def test_an_existing_output_is_refused_before_the_pack_is_loaded(
    write_run: RunWriter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = _small(write_run)
    run_file(run, tmp_path / "out")
    monkeypatch.setattr("orss.services.run.api.load_run", _never)
    with pytest.raises(RunOutputError, match="--overwrite"):
        run_file(run, tmp_path / "out")


@pytest.fixture
def yard(write_run: RunWriter, tmp_path: Path) -> Workspace:
    run = _small(write_run)
    workspace = Workspace(tmp_path / "ws", create=True)
    workspace.create("yard", "Yard")
    for kind in ("scene", "sensor", "atmosphere"):
        document = yaml.safe_load((run.parent / f"{kind}.yaml").read_text())
        save_document(workspace.path("yard"), kind, "main", document)
    document = yaml.safe_load(run.read_text())
    for kind in ("scene", "sensor", "atmosphere"):
        document[kind] = {"path": f"{kind}s/main.yaml"}
    save_document(workspace.path("yard"), "run", "main", document)
    return workspace


def _runner(workspace: Workspace) -> JobRunner:
    registry = OperationRegistry()
    register_run_operation(registry)
    return JobRunner.for_workspace(workspace, registry=registry)


def test_a_job_without_a_run_is_refused_at_submit(yard: Workspace) -> None:
    with pytest.raises(InvalidJobRequestError, match="run_name"):
        _runner(yard).submit("render.run", {}, project="yard")


def test_a_project_jobs_estimate_is_its_runs_own(yard: Workspace) -> None:
    runner = _runner(yard)
    job = runner.submit("render.run", {}, project="yard", run_name="main")
    assert job.cost_estimate is not None
    assert job.cost_estimate.time_s is not None
    assert job.cost_estimate.time_s < 60
    assert job.cost_estimate.disk_bytes
    runner.wait(job.job_id, 60.0)


def test_inputs_with_only_a_run_are_refused_by_name(yard: Workspace) -> None:
    pinned = snapshot_run(yard.path("yard"), "main").run
    only = JobInput(kind="run", name="main", revision_id=pinned.revision_id)
    with pytest.raises(SpecValidationError, match="scene 'main'"):
        load_project_bundle(yard.path("yard"), [only])


# --------------------------------------------------------------------------- 8: planted faults


def test_geometry_problems_are_in_the_warnings(write_run: RunWriter, tmp_path: Path) -> None:
    scene = busy_scene()
    scene["objects"]["box0"]["transform"]["translation_m"] = [0, 0, -5]
    report = run_file(_small(write_run, scene, samples_per_pixel=2), tmp_path / "out")
    assert any(text.startswith("geometry: below_ground") for text in report.warnings), (
        report.warnings
    )


def test_renderer_issues_are_in_the_warnings(write_run: RunWriter, tmp_path: Path) -> None:
    run = _small(write_run, _mesh_scene(), samples_per_pixel=2)
    _mesh(run.parent / "tri.obj", 2.0e6)
    report = run_file(run, tmp_path / "out")
    assert any(
        text.startswith("renderer: ") and "check the mesh's units" in text
        for text in report.warnings
    ), report.warnings


def test_each_class_id_has_its_own_name(write_run: RunWriter, tmp_path: Path) -> None:
    run = write_run(busy_scene(), outputs=["radiance", "class_mask"], samples_per_pixel=4)
    run_file(run, tmp_path / "out")
    mask = layers(tmp_path / "out")["class_mask"]
    names = labels_of(tmp_path / "out")["class_mask"]
    # the image centre is box1, a corner is bare ground
    assert names[str(mask[16, 16])] == "thing"
    assert names[str(mask[0, 31])] == "ground"


def test_detector_noise_differs_from_strip_to_strip(
    write_run: RunWriter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(pipeline, "STRIP_BYTES", 1)  # one row a strip
    run = write_run(plate_scene(), sensor_document(detector=DETECTOR), outputs=["dn"])
    run_file(run, tmp_path / "out")
    dn = layers(tmp_path / "out")["dn"]
    assert len({row.tobytes() for row in dn}) == dn.shape[0]


def test_a_preview_sees_the_same_ground(write_run: RunWriter) -> None:
    run = write_run(plate_scene(), sensor_document(pixels=640))
    bundle, pack = load_run(run)
    full = plan.plan_run(bundle, run.parent, pack=pack)
    quick = plan.plan_run(bundle, run.parent, pack=pack, preview=True)
    assert quick.camera.columns == 320

    def width_m(camera: Any) -> float:
        return float(camera.columns * camera.nadir_gsd_m)

    assert width_m(quick.camera) == pytest.approx(width_m(full.camera), rel=1e-9, abs=0)


def test_a_job_moves_the_summary_last(
    write_run: RunWriter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = _small(write_run)
    moved: list[str] = []
    replace = _os.replace

    def record(source: Path, target: Path) -> None:
        if Path(target).parent == tmp_path / "job" and not Path(target).name.startswith("."):
            moved.append(Path(target).name)
        replace(source, target)

    monkeypatch.setattr(_os, "replace", record)
    (tmp_path / "job").mkdir()
    run_file(run, tmp_path / "job", into_existing=True)
    assert moved == ["product.zarr", "quicklook.png", "summary.json"]


def test_the_number_of_tiles_in_flight_does_not_change_the_files(
    write_run: RunWriter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = write_run(busy_scene(), outputs=EVERYTHING, samples_per_pixel=4096)
    for count in (1, 4):
        monkeypatch.setattr(PathRenderer, "tiles_in_flight", lambda self, n=0, c=count: c)
        run_file(run, tmp_path / f"w{count}")
    assert files_of(tmp_path / "w1") == files_of(tmp_path / "w4")


# --------------------------------------------------------------------------- leaves

GROUND_WHITE = 0.9


def _leaf_scene(ground: float) -> dict[str, Any]:
    """A flat sheet of leaf half a metre over a ground, both far wider than the image."""
    scene = plate_scene(ground)
    scene["materials"]["leaf"] = {"reflectance": {"type": "library", "spectrum_ids": ["c1:s0000"]}}
    scene["objects"] = {
        "canopy": {
            "geometry": {"type": "plane", "size_m": [500, 500]},
            "transform": {"translation_m": [0, 0, 0.5]},
            "material": "leaf",
            "semantic_class": "leaf",
            "instance_id": 1,
        }
    }
    return scene


def _leaf_packs(tmp_path: Path, measured: float) -> tuple[Path, Path]:
    grid = SpectralGrid(np.arange(400.0, 1001.0, 5.0))

    def save(name: str, levels: list[float]) -> Path:
        specs = [Spec(np.full(grid.size, level), class_name="leaf") for level in levels]
        make_pack(grid, specs).save(tmp_path / f"{name}.parquet")
        return tmp_path / f"{name}.parquet"

    # the reflectance is c1:s0000 and its transmittance c1:s0001
    return save("pack", [0.3]), save("leaves", [0.0, measured])


@pytest.fixture
def paired(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ORSS_LEAF_PACK", raising=False)
    monkeypatch.delenv("ORSS_OPENSPECLIB_DIR", raising=False)
    monkeypatch.setattr(
        "orss.materials.starter.load_starter_definition",
        lambda: SimpleNamespace(leaf_pairs=lambda: {"c1:s0000": "c1:s0001"}),
    )


@pytest.mark.usefixtures("paired")
@pytest.mark.parametrize("ground", [0.0, GROUND_WHITE])
@pytest.mark.parametrize(
    ("measured", "used"),
    [(0.4, 0.4), (0.0, 0.0), (0.9, 0.7)],
    ids=["measured", "zero", "sum-above-one"],
)
def test_orss_run_leaves_transmit(
    write_run: RunWriter, tmp_path: Path, ground: float, measured: float, used: float
) -> None:
    """A thin sheet (R, T) over a Lambertian ground G, lit and seen from above, reflects
    R + T^2 G / (1 - R G). An opaque leaf would give R."""
    pack, leaves = _leaf_packs(tmp_path, measured)
    run = write_run(
        _leaf_scene(ground),
        sensor_document(pixels=16),
        outputs=["toa_reflectance"],
        samples_per_pixel=256,
    )
    out = tmp_path / "out"
    args = ["run", str(run), "-o", str(out), "--pack", str(pack), "--leaf-pack", str(leaves)]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    exact = 0.3 + used**2 * ground / (1 - 0.3 * ground)
    seen = layers(out)["toa_reflectance"].astype(float).reshape(-1, 3)
    # the pixels are independent estimates of one number; 1e-6 is float32 rounding
    error = seen.std(axis=0) / np.sqrt(seen.shape[0])
    assert np.all(np.abs(seen.mean(axis=0) - exact) < 5 * error + 1e-6), (seen.mean(0), exact)
    assert seen.mean(axis=0) == pytest.approx(exact, rel=0.01, abs=0)
    if ground and used:
        assert exact > 0.3 * 1.3  # far from the opaque answer
    lowered = "lowered to 1 - reflectance" in " ".join(_summary(out)["warnings"])
    assert lowered == (measured == 0.9)
    assert ("lowered to 1 - reflectance" in result.output) == lowered
    provenance = read_zarr(out / "product.zarr").provenance
    assert provenance is not None
    assert len(provenance.to_dict()["spectra"]) == 2


def test_a_pack_cannot_hold_a_negative_transmittance(tmp_path: Path) -> None:
    with pytest.raises(MaterialPackFormatError, match=r"\[0, 1\]"):
        _leaf_packs(tmp_path, -0.01)


@pytest.mark.usefixtures("paired")
def test_leaves_without_a_transmittance_pack_are_refused(
    write_run: RunWriter, tmp_path: Path
) -> None:
    pack, _ = _leaf_packs(tmp_path, 0.4)
    run = write_run(_leaf_scene(0.0), sensor_document(pixels=16))
    with pytest.raises(SpecValidationError, match="leaf transmittance"):
        run_file(run, tmp_path / "out", materials=pack)
    assert not (tmp_path / "out").exists()


# --------------------------------------------------------------------------- renderer inputs

#: Renderer settings a run leaves as the renderer has them; all are recorded in provenance.
KEPT = {
    "max_depth",
    "roulette_from",
    "roulette_survival",
    "stratify_pixels",
    "caustic_roughening",  # biased but on: what it replaces is noise a run cannot average away
    "sky_sampling",
    "samples_per_batch",
    "buffer_limit",
    "backend",
    "workers",
    "memory_budget_bytes",
    "history_budget_bytes",  # like the memory budget, the machine's: it changes no byte of output
}


def test_no_renderer_input_is_left_to_a_default_unnoticed(
    write_run: RunWriter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every defaulted parameter of the renderer's entry points is either passed by the run or
    listed in KEPT: a new one fails here until someone decides."""
    missing: dict[str, set[str]] = {}

    def watch(name: str) -> None:
        real = getattr(renderer_module, name)
        signature = inspect.signature(real)

        def called(*args: Any, **kwargs: Any) -> Any:
            passed = set(signature.bind(*args, **kwargs).arguments)
            defaulted = {p for p, v in signature.parameters.items() if v.default is not v.empty}
            missing.setdefault(name, set()).update(defaulted - passed)
            return real(*args, **kwargs)

        monkeypatch.setattr(renderer_module, name, called)

    for name in ("compile_scene", "RenderCamera", "RenderSettings", "PathRenderer"):
        watch(name)
    run_file(_small(write_run, samples_per_pixel=2), tmp_path / "out")
    assert missing == {
        "compile_scene": set(),
        "RenderCamera": set(),
        "RenderSettings": KEPT,
        # a compiled scene brings the terrain it was seated on
        "PathRenderer": {"terrain"},
    }


def test_the_resolver_a_run_gives_has_what_the_renderer_would_skip() -> None:
    resolver = RunSpectra(np.array([400.0, 500.0]), None, [], lambda: None)
    assert callable(resolver.transmittance)
    assert resolver.issues == {}


@pytest.mark.parametrize(
    ("semantic_class", "height_m", "listed"),
    [("tree", 2.0, True), ("vegetation", 0.0, False), ("car", 2.0, False)],
    ids=["raised foliage", "ground cover", "not foliage"],
)
def test_typed_in_leaves_are_said_to_be_opaque(
    write_run: RunWriter, tmp_path: Path, semantic_class: str, height_m: float, listed: bool
) -> None:
    scene = _leaf_scene(0.3)
    scene["materials"]["leaf"] = {"reflectance": 0.4}
    scene["objects"]["canopy"]["semantic_class"] = semantic_class
    scene["objects"]["canopy"]["transform"]["translation_m"] = [0, 0, height_m]
    report = run_file(_small(write_run, scene, samples_per_pixel=2), tmp_path / "out")
    for texts in (report.warnings, report.notes):
        assert any("Check leaf:" in t for t in texts) == listed


# --------------------------------------------------------------------------- scientific review


def _view(write_run: RunWriter, out: Path, pixels: int, atmosphere: str) -> dict[str, Any]:
    run = write_run(
        plate_scene(0.05),
        sensor_document(pixels=pixels, gsd_m=0.5 * 1024 / pixels, altitude_m=600.0),
        atmosphere=atmosphere,
        name=f"{out.name}-run",
        samples_per_pixel=4,
    )
    run_file(run, out)
    return _summary(out)


def test_only_a_frame_with_one_view_reports_the_one_view_angle(
    write_run: RunWriter, tmp_path: Path
) -> None:
    """512 m seen from 600 m reaches 30 degrees off the centre line in the corners: each pixel
    has its own view and there is no one-view error to report; 8 m from 500 m has one view."""
    wide = _view(write_run, tmp_path / "wide", 64, "midlatitude_summer_hazy")
    assert wide["view_angle_error"] is None
    assert not any("one view" in t.lower() for t in wide["warnings"])
    narrow = write_run(
        plate_scene(0.05),
        sensor_document(pixels=16),
        atmosphere="midlatitude_summer_hazy",
        name="narrow",
    )
    run_file(narrow, tmp_path / "out")
    summary = _summary(tmp_path / "out")
    assert abs(summary["view_angle_error"]["error"]) < 0.001
    assert not any("one view angle" in t.lower() for t in summary["warnings"])


def test_the_view_angle_bound_is_the_change_of_dark_radiance(write_run: RunWriter) -> None:
    """Oracle: the bound at a corner equals the two atmospheres computed directly."""
    run = write_run(
        plate_scene(0.05),
        sensor_document(pixels=64, gsd_m=8.0, altitude_m=600.0),
        atmosphere="midlatitude_summer_hazy",
    )
    bundle, _ = load_run(run)
    solar = synthetic_solar_irradiance()
    camera = renderer_module.render_camera(plan.plan_run(bundle, run.parent).camera)
    found = view_angle_error(bundle, solar, camera, [450.0, 550.0])
    assert found is not None
    half = math.degrees(math.atan(math.hypot(256.0, 256.0) / 600.0))
    assert found.view_zenith_deg == pytest.approx(half, abs=0.01)
    grid = SpectralGrid(np.array([450.0, 451.0]))
    values = []
    for zenith in (0.0, found.view_zenith_deg):
        acquisition = dataclasses.replace(bundle.acquisition, view_zenith_deg=zenith)
        tables = resolve_atmosphere(
            bundle.atmosphere, acquisition=acquisition, solar_1au=solar, grid=grid
        ).compute_tables()
        values.append(float(dark_radiance(tables, 0.05)[0]))
    # the azimuth of the corner matters a little, hence 1 %
    assert 1 + found.error == pytest.approx(values[0] / values[1], rel=0.01, abs=0)


def test_surface_reflectance_says_what_it_is(write_run: RunWriter, tmp_path: Path) -> None:
    run = _small(write_run, outputs=["radiance", "surface_reflectance"], samples_per_pixel=2)
    run_file(run, tmp_path / "out")
    summary = _summary(tmp_path / "out")
    text = summary["layer_notes"]["surface_reflectance"]
    assert "albedo" in text
    assert "shadow" in text
    assert text in summary["key_warnings"]
    provenance = read_zarr(tmp_path / "out" / "product.zarr").provenance
    assert provenance is not None
    assert provenance.to_dict()["extra"]["layer_notes"]["surface_reflectance"] == text


#: The scientific review's independent coupled solution (2026-12): the change of the true
#: radiance of a 0.05 target at 450 nm from the frame centre to its edges, per cent, largest
#: over two sun azimuths. us_standard_1976, continental aerosol, sun 40 degrees from the zenith,
#: camera 10 degrees off nadir from the east.
REVIEW = [
    ("airborne", 0.1, -2.2, 3.9),
    ("drone", 0.1, None, 1.7),
    ("drone", 0.4, None, 2.7),
]
_CAMERAS = {
    "airborne": RenderCamera(640, 640, 1.0, 2000.0, 10.0, 90.0),
    "drone": RenderCamera(960, 1280, 180 * 3.75 / 5500, 180.0, 10.0, 90.0),
}


@pytest.mark.parametrize(("case", "aod", "lowest", "highest"), REVIEW)
def test_the_view_angle_bound_agrees_with_an_independent_solution(
    write_run: RunWriter, case: str, aod: float, lowest: float | None, highest: float
) -> None:
    """Tolerance 0.3 percentage points: the review's figures are quoted to 0.1, from another
    solver with another approximation of the aerosol's scattering."""
    camera = _CAMERAS[case]
    run = write_run(plate_scene(), atmosphere="midlatitude_summer_clear")
    bundle, _ = load_run(run)
    model = bundle.atmosphere.model.model_copy(
        update={
            "profile": "us_standard_1976",
            "aerosol_type": "continental",
            "aod_550nm": aod,
            "water_vapour_cm": None,
        }
    )
    found: list[float] = []
    for sun_azimuth_deg in (90.0, 150.0):
        acquisition = dataclasses.replace(
            bundle.acquisition,
            time_utc=None,
            solar_zenith_deg=40.0,
            solar_azimuth_deg=sun_azimuth_deg,
            earth_sun_distance_au=1.0,
            view_zenith_deg=10.0,
            view_azimuth_deg=90.0,
            sensor_altitude_m=camera.altitude_m,
        )
        changed = dataclasses.replace(
            bundle,
            atmosphere=bundle.atmosphere.model_copy(update={"model": model}),
            acquisition=acquisition,
        )
        errors = view_angle_errors(changed, synthetic_solar_irradiance(), camera, 450.0)
        # the run's error is one-angle over true; the review gives true over one-angle
        found += [100 * (1 / (1 + error) - 1) for _, _, error in errors]
    assert max(found) == pytest.approx(highest, abs=0.3)
    if lowest is not None:
        assert min(found) == pytest.approx(lowest, abs=0.3)


def test_the_memory_estimate_counts_the_pixels_of_the_maps(
    tmp_path: Path, write_run: RunWriter
) -> None:
    case = tmp_path / "case"
    case.mkdir()
    corners = "v -2 -2 1\nv 2 -2 1\nv 2 2 1\nv -2 2 1\nvt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\n"
    (case / "quad.obj").write_text(corners + "usemtl face\nf 1/1 2/2 3/3 4/4\n")
    picture = io.BytesIO()
    Image.new("L", (64, 32), 40).save(picture, "PNG")
    (case / "map.png").write_bytes(picture.getvalue())
    sha256 = hashlib.sha256(picture.getvalue()).hexdigest()
    scene = plate_scene()
    material = next(iter(scene["materials"]))
    scene.setdefault("objects", {})["mapped"] = {
        "geometry": {"type": "mesh", "path": "quad.obj"},
        "slots": {"face": material},
        "detail": {
            "face": {
                "brightness": {"max_change": 0.2, "map": {"path": "map.png", "sha256": sha256}}
            }
        },
        "semantic_class": "building",
        "instance_id": 7,
    }
    bundle = load_run_bundle(_small(write_run, scene))
    assert bundle.map_pixels == 64 * 32
    without = replace(bundle, map_pixels=0)
    # the Rust loop holds a copy of the images beside Python's
    held = 2 if rust_loop.chosen() else 1
    difference = estimate_run(bundle).memory_bytes - estimate_run(without).memory_bytes
    assert difference == held * 64 * 32


def test_a_bundle_with_a_thermal_band_is_refused_when_planned(write_run: RunWriter) -> None:
    """WP-6.0b: at the start too, for a bundle that was not loaded through the checks."""
    path = write_run(plate_scene())
    bundle = load_run_bundle(path)
    bands = {"type": "list", "items": [{"id": "lwir", "center_nm": 10_900, "fwhm_nm": 590}]}
    document = {**bundle.sensor.model_dump(mode="json"), "bands": bands}
    hot = dataclasses.replace(bundle, sensor=SensorSpec.model_validate(document))
    with pytest.raises(SpecValidationError, match="thermal emission"):
        plan.plan_run(hot, path.parent)
