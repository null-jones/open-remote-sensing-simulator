"""Run spec v0 (WP-1.2 AC5, AC6)."""

import copy
from typing import Any

import pytest

from orss.services.specs.codes import IssueCode
from orss.services.specs.documents import check_data
from orss.services.specs.run import MAX_GRID_POINTS, MAX_SEED, OUTPUT_NAMES, RegularGrid, RunSpec

BASE: dict[str, Any] = {
    "kind": "run",
    "schema_version": 0,
    "scene": {"path": "scene.yaml"},
    "sensor": {"preset": "sentinel2a_msi"},
    "atmosphere": {"path": "atmospheres/clear.yaml"},
    "spectral_grid": {"type": "regular", "start_nm": 400, "stop_nm": 2500, "step_nm": 1},
    "seed": 42,
}


def run(**changes: Any) -> dict[str, Any]:
    doc = copy.deepcopy(BASE)
    doc.update(copy.deepcopy(changes))
    return doc


def found(doc: dict[str, Any]) -> list[tuple[str, IssueCode]]:
    result = check_data(doc, "run")
    assert result.spec is None
    return [(i.path, i.code) for i in result.issues]


def test_run_content_and_defaults() -> None:
    """WP-1.2 AC5: references, spectral grid, samples per pixel, seed and outputs."""
    spec = RunSpec.model_validate(BASE)
    assert spec.scene.path == "scene.yaml"
    assert spec.sensor.preset == "sentinel2a_msi"
    assert spec.sensor.path is None
    assert spec.atmosphere.path == "atmospheres/clear.yaml"
    assert spec.samples_per_pixel == 64
    assert spec.seed == 42
    assert spec.outputs == ("radiance",)
    spec = RunSpec.model_validate(
        run(outputs=list(OUTPUT_NAMES), samples_per_pixel=1, seed=MAX_SEED)
    )
    assert spec.outputs == OUTPUT_NAMES


def test_grid_wavelengths() -> None:
    """WP-1.2 AC5: the grid includes both ends and rounds accumulated float error."""
    grid = RegularGrid(type="regular", start_nm=400, stop_nm=2500, step_nm=1)
    assert grid.count() == 2101
    assert grid.wavelengths_nm()[0] == 400
    assert grid.wavelengths_nm()[-1] == 2500
    grid = RegularGrid(type="regular", start_nm=400, stop_nm=401, step_nm=0.1)
    assert grid.wavelengths_nm() == (
        400.0,
        400.1,
        400.2,
        400.3,
        400.4,
        400.5,
        400.6,
        400.7,
        400.8,
        400.9,
        401.0,
    )


@pytest.mark.parametrize(
    ("changes", "path", "code"),
    [
        ({"seed": -1}, "/seed", IssueCode.OUT_OF_RANGE),
        ({"seed": MAX_SEED + 1}, "/seed", IssueCode.OUT_OF_RANGE),
        ({"seed": 1.0}, "/seed", IssueCode.WRONG_TYPE),
        ({"seed": "42"}, "/seed", IssueCode.WRONG_TYPE),
        ({"samples_per_pixel": 0}, "/samples_per_pixel", IssueCode.OUT_OF_RANGE),
        ({"samples_per_pixel": 65537}, "/samples_per_pixel", IssueCode.OUT_OF_RANGE),
        ({"outputs": []}, "/outputs", IssueCode.WRONG_LENGTH),
        ({"outputs": ["rgb"]}, "/outputs/0", IssueCode.INVALID_CHOICE),
        ({"scene": {"path": "../scene.yaml"}}, "/scene/path", IssueCode.PATH_TRAVERSAL),
        ({"scene": {}}, "/scene/path", IssueCode.REQUIRED),
        ({"sensor": {"preset": "Sentinel-2"}}, "/sensor/preset", IssueCode.INVALID_ID),
        ({"sensor": {"path": "/abs/sensor.yaml"}}, "/sensor/path", IssueCode.ABSOLUTE_PATH),
        (
            {"atmosphere": {"path": "https://x/y.yaml"}},
            "/atmosphere/path",
            IssueCode.URL_NOT_ALLOWED,
        ),
        (
            {"spectral_grid": {"type": "regular", "start_nm": 50, "stop_nm": 2500, "step_nm": 1}},
            "/spectral_grid/start_nm",
            IssueCode.OUT_OF_RANGE,
        ),
        (
            {"spectral_grid": {"type": "regular", "start_nm": 400, "stop_nm": 2500, "step_nm": 0}},
            "/spectral_grid/step_nm",
            IssueCode.OUT_OF_RANGE,
        ),
        (
            {"spectral_grid": {"type": "irregular", "start_nm": 400, "stop_nm": 500, "step_nm": 1}},
            "/spectral_grid/type",
            IssueCode.INVALID_CHOICE,
        ),
        (
            {"spectral_grid": {"start_nm": 400, "stop_nm": 2500, "step_nm": 1}},
            "/spectral_grid/type",
            IssueCode.REQUIRED,
        ),
    ],
)
def test_single_field_errors(changes: dict[str, Any], path: str, code: IssueCode) -> None:
    """WP-1.2 AC5, AC6: seed, samples, outputs, references and grid are each validated."""
    assert found(run(**changes)) == [(path, code)]


def test_scene_reference_is_a_path_only() -> None:
    """WP-1.2 AC5: scenes have no presets; a scene reference is a path."""
    assert found(run(scene={"preset": "x"})) == [
        ("/scene/path", IssueCode.REQUIRED),
        ("/scene/preset", IssueCode.UNKNOWN_FIELD),
    ]


def test_seed_is_required() -> None:
    """WP-1.2 AC5: the seed is always explicit."""
    doc = run()
    del doc["seed"]
    assert found(doc) == [("/seed", IssueCode.REQUIRED)]


@pytest.mark.parametrize(
    ("ref", "path", "code"),
    [
        ({}, "/sensor", IssueCode.REQUIRED),
        ({"path": "s.yaml", "preset": "s"}, "/sensor/preset", IssueCode.CONFLICTING_FIELDS),
        ({"path": None, "preset": None}, "/sensor", IssueCode.REQUIRED),
    ],
)
def test_reference_exactly_one(ref: dict[str, Any], path: str, code: IssueCode) -> None:
    """WP-1.2 AC5, AC6: a sensor or atmosphere reference is a path or a preset, exactly one."""
    assert found(run(sensor=ref)) == [(path, code)]


@pytest.mark.parametrize(
    ("grid", "path", "code"),
    [
        (
            {"start_nm": 400, "stop_nm": 400, "step_nm": 1},
            "/spectral_grid/stop_nm",
            IssueCode.INVALID_RANGE,
        ),
        (
            {"start_nm": 500, "stop_nm": 400, "step_nm": 1},
            "/spectral_grid/stop_nm",
            IssueCode.INVALID_RANGE,
        ),
        (
            {"start_nm": 400, "stop_nm": 2500.5, "step_nm": 1},
            "/spectral_grid/stop_nm",
            IssueCode.INVALID_RANGE,
        ),
        (
            {"start_nm": 400, "stop_nm": 2500, "step_nm": 8},
            "/spectral_grid/stop_nm",
            IssueCode.INVALID_RANGE,
        ),
        (
            {"start_nm": 100, "stop_nm": 100_000, "step_nm": 0.5},
            "/spectral_grid/step_nm",
            IssueCode.TOO_MANY,
        ),
    ],
)
def test_grid_cross_field(grid: dict[str, Any], path: str, code: IssueCode) -> None:
    """WP-1.2 AC6: grid start < stop, a whole number of steps, at most MAX_GRID_POINTS points."""
    assert found(run(spectral_grid={"type": "regular", **grid})) == [(path, code)]


def test_grid_divisibility_message_suggests_stop() -> None:
    """WP-1.2 AC6: the message names the nearest valid stop."""
    result = check_data(
        run(spectral_grid={"type": "regular", "start_nm": 400, "stop_nm": 2500.5, "step_nm": 1})
    )
    assert "nearest valid: 2500 nm" in result.issues[0].message
    # Float division error within tolerance is accepted: 0.1 steps from 400 to 2500.
    RunSpec.model_validate(
        run(spectral_grid={"type": "regular", "start_nm": 400, "stop_nm": 2500, "step_nm": 0.1})
    )


def test_grid_point_limit_is_exact() -> None:
    """WP-1.2: exactly MAX_GRID_POINTS wavelengths are accepted, one more is too_many."""
    stop = 100 + (MAX_GRID_POINTS - 1) * 0.5
    spec = RunSpec.model_validate(
        run(spectral_grid={"type": "regular", "start_nm": 100, "stop_nm": stop, "step_nm": 0.5})
    )
    assert spec.spectral_grid.count() == MAX_GRID_POINTS
    assert found(
        run(
            spectral_grid={
                "type": "regular",
                "start_nm": 100,
                "stop_nm": stop + 0.5,
                "step_nm": 0.5,
            }
        )
    ) == [("/spectral_grid/step_nm", IssueCode.TOO_MANY)]


def test_duplicate_outputs() -> None:
    """WP-1.2 AC6: each output at most once, naming the first occurrence."""
    result = check_data(run(outputs=["radiance", "dn", "radiance"]))
    assert [(i.path, i.code) for i in result.issues] == [("/outputs/2", IssueCode.DUPLICATE_VALUE)]
    assert "already used at /outputs/0" in result.issues[0].message
