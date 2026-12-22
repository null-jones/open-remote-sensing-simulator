"""Runs whose repeated meshes are stored once (WP-1.18): what is recorded, and the memory of
large meshes, which every check before a run counts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from tests.services.run.conftest import RunWriter, plate_scene, sensor_document

from orss.errors import RunResourceError
from orss.render import embree_c, intersect
from orss.services.geometry.run import check_run_file, run_qualities
from orss.services.run import estimate, run_file
from orss.services.run.job import RenderRunFileParameters, estimate_render_run, render_run
from orss.services.specs.crosscheck import load_run_bundle

pytest.importorskip("embreex", reason="the 'render' extra is not installed")

_PYRAMID = """v -1 -1 0
v 1 -1 0
v 0 1 0
v 0 0 1
f 1 3 2
f 1 2 4
f 2 3 4
f 3 1 4
"""


@pytest.fixture
def run_path(write_run: RunWriter) -> Path:
    scene: dict[str, Any] = plate_scene()
    scene["objects"] = {
        f"thing{i}": {
            "geometry": {"type": "mesh", "path": "pyramid.obj"},
            "transform": {"translation_m": [3 * i - 2, 0, 0]},
            "material": "grey",
            "semantic_class": "thing",
            "instance_id": i + 1,
        }
        for i in range(2)
    }
    path = write_run(scene, sensor_document(pixels=16))
    (path.parent / "pyramid.obj").write_text(_PYRAMID)
    return path


@pytest.fixture
def instance_everything(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(intersect, "FLAT_TRIANGLES", 0)
    monkeypatch.setattr(intersect, "MIN_SAVED_TRIANGLES", 0)


def _summary(run_path: Path, out: Path) -> dict[str, Any]:
    run_file(run_path, out)
    return dict(json.loads((out / "summary.json").read_text()))


def test_the_summary_names_the_instanced_route_only(
    run_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert "intersector" not in _summary(run_path, tmp_path / "flat")
    monkeypatch.setattr(intersect, "FLAT_TRIANGLES", 0)
    monkeypatch.setattr(intersect, "MIN_SAVED_TRIANGLES", 0)
    assert _summary(run_path, tmp_path / "shared")["intersector"] == "embree-instanced"


def test_the_summary_says_when_every_copy_was_written_out(
    run_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, instance_everything: None
) -> None:
    monkeypatch.setattr(embree_c, "_problem", ["not here"])
    warnings = _summary(run_path, tmp_path / "out")["warnings"]
    assert any("could not be stored once (not here)" in str(w) for w in warnings)


def test_every_check_before_a_run_counts_large_meshes(
    run_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each pyramid file byte as 100 MB: over any limit, so that whoever counts it refuses."""
    plain = estimate.estimate_run(load_run_bundle(run_path)).memory_bytes
    monkeypatch.setattr(estimate, "_BYTES_PER_MESH_BYTE", 10**8)
    monkeypatch.setenv("ORSS_MEMORY_BUDGET_GB", "4")
    extra = len(_PYRAMID) * 10**8
    counted = estimate.estimate_run(load_run_bundle(run_path), scene_dir=run_path.parent)
    assert counted.memory_bytes == plain + extra

    def not_loaded(*_: object, **__: object) -> None:
        raise AssertionError("refused too late: the meshes were being loaded")

    monkeypatch.setattr("orss.services.run.api.load_run", not_loaded)
    monkeypatch.setattr("orss.services.run.plan.load_run", not_loaded)
    with pytest.raises(RunResourceError, match="of memory"):
        run_file(run_path, tmp_path / "a")
    parameters = RenderRunFileParameters(run_path=str(run_path))
    with pytest.raises(RunResourceError, match="of memory"):
        render_run(parameters, _context(tmp_path / "b"))
    stated = estimate_render_run(parameters, None, ())
    assert f"{(plain + extra) / 1e9:.1f} GB of memory" in stated.basis
    qualities = run_qualities(check_run_file(run_path), tmp_path / "c")
    assert not qualities.full.can_run
    assert "of memory" in str(qualities.full.reason)


def _context(output: Path) -> Any:
    from orss.services.jobs.context import JobContext

    class Events:
        def report(self, *_: object) -> None: ...

        def log(self, *_: object) -> None: ...

        def raise_if_cancelled(self) -> None: ...

    output.mkdir(parents=True)
    return JobContext("job-1", output, Events(), Events(), ())  # type: ignore[arg-type]


def test_each_quality_says_its_size_and_time_where_it_can_run(
    write_run: RunWriter, tmp_path: Path
) -> None:
    path = write_run(plate_scene(), samples_per_pixel=64)
    check = check_run_file(path)
    qualities = run_qualities(check, tmp_path / "out")
    for preview, quality in ((True, qualities.preview), (False, qualities.full)):
        modelled = estimate.estimate_run(check.bundle, preview=preview, scene_dir=check.scene_dir)
        assert (quality.columns, quality.rows) == (modelled.columns, modelled.rows)
        assert quality.time_s == pytest.approx(modelled.time_s)
        assert quality.time_max_s == pytest.approx(modelled.time_max_s)
