"""Run spec v0 (WP-1.2 AC5, AC6)."""

import copy
from typing import Any

import pytest

from orss.services.specs.documents import check_data
from orss.services.specs.run import MAX_GRID_POINTS, MAX_SEED, OUTPUT_NAMES, RegularGrid, RunSpec
from orss.specs.codes import IssueCode

BASE: dict[str, Any] = {
    "kind": "run",
    "schema_version": 0,
    "scene": {"path": "scene.yaml"},
    "sensor": {"preset": "sentinel2a_msi"},
    "atmosphere": {"path": "atmospheres/clear.yaml"},
    "seed": 42,
}
GRID = {"type": "regular", "start_nm": 400, "stop_nm": 2500, "step_nm": 1}


def run(**changes: Any) -> dict[str, Any]:
    doc = copy.deepcopy(BASE)
    doc.update(copy.deepcopy(changes))
    return doc


def found(doc: dict[str, Any]) -> list[tuple[str, IssueCode]]:
    result = check_data(doc, "run")
    assert result.spec is None
    return [(i.path, i.code) for i in result.issues]


def test_run_content_and_defaults() -> None:
    """WP-1.2 AC5: references, optional spectral grid, transfer step, samples, seed, outputs."""
    spec = RunSpec.model_validate(BASE)
    assert spec.scene.path == "scene.yaml"
    assert (spec.sensor.preset, spec.sensor.path) == ("sentinel2a_msi", None)
    assert spec.atmosphere.path == "atmospheres/clear.yaml"
    assert spec.spectral_grid is None
    assert (spec.transfer_step_nm, spec.samples_per_pixel, spec.seed, spec.outputs) == (
        5.0,
        64,
        42,
        ("radiance",),
    )
    spec = RunSpec.model_validate(
        run(outputs=list(OUTPUT_NAMES), samples_per_pixel=1, seed=MAX_SEED, spectral_grid=GRID)
    )
    assert spec.outputs == OUTPUT_NAMES
    assert spec.spectral_grid is not None


def test_grid_type_defaults_and_wavelengths() -> None:
    """WP-1.2 AC5: the grid's type may be omitted; both ends are included."""
    grid = RegularGrid(start_nm=400, stop_nm=2500, step_nm=1)
    assert (grid.type, grid.count(), grid.wavelengths_nm()[0], grid.wavelengths_nm()[-1]) == (
        "regular",
        2101,
        400,
        2500,
    )
    grid = RegularGrid(start_nm=400, stop_nm=401, step_nm=0.1)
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


def test_grid_count_survives_rounding() -> None:
    """WP-1.2: (411.2 - 400) / 0.1 is 111.99999999999989; the grid has 113 points."""
    grid = RegularGrid(start_nm=400, stop_nm=411.2, step_nm=0.1)
    assert grid.count() == 113
    assert grid.wavelengths_nm()[-1] == 411.2


@pytest.mark.parametrize(
    ("changes", "path", "code"),
    [
        ({"seed": -1}, "/seed", IssueCode.OUT_OF_RANGE),
        ({"seed": MAX_SEED + 1}, "/seed", IssueCode.OUT_OF_RANGE),
        ({"seed": 1.0}, "/seed", IssueCode.WRONG_TYPE),
        ({"seed": "42"}, "/seed", IssueCode.WRONG_TYPE),
        ({"samples_per_pixel": 0}, "/samples_per_pixel", IssueCode.OUT_OF_RANGE),
        ({"samples_per_pixel": 65537}, "/samples_per_pixel", IssueCode.OUT_OF_RANGE),
        ({"transfer_step_nm": 0}, "/transfer_step_nm", IssueCode.OUT_OF_RANGE),
        ({"transfer_step_nm": 101}, "/transfer_step_nm", IssueCode.OUT_OF_RANGE),
        ({"outputs": []}, "/outputs", IssueCode.WRONG_LENGTH),
        ({"outputs": ["rgb"]}, "/outputs/0", IssueCode.INVALID_CHOICE),
        ({"scene": {"path": "../scene.yaml"}}, "/scene/path", IssueCode.PATH_TRAVERSAL),
        ({"scene": {}}, "/scene/path", IssueCode.REQUIRED),
        ({"sensor": {"preset": "Sentinel-2"}}, "/sensor/preset", IssueCode.INVALID_ID),
        ({"sensor": {"preset": "sentinel3_olci"}}, "/sensor/preset", IssueCode.REFERENCE_NOT_FOUND),
        (
            {"atmosphere": {"preset": "sentinel2a_msi"}},
            "/atmosphere/preset",
            IssueCode.REFERENCE_NOT_FOUND,
        ),
        ({"sensor": {"path": "/abs/sensor.yaml"}}, "/sensor/path", IssueCode.ABSOLUTE_PATH),
        (
            {"atmosphere": {"path": "https://x/y.yaml"}},
            "/atmosphere/path",
            IssueCode.URL_NOT_ALLOWED,
        ),
        (
            {"spectral_grid": {**GRID, "start_nm": 50}},
            "/spectral_grid/start_nm",
            IssueCode.OUT_OF_RANGE,
        ),
        (
            {"spectral_grid": {**GRID, "step_nm": 0}},
            "/spectral_grid/step_nm",
            IssueCode.OUT_OF_RANGE,
        ),
        (
            {"spectral_grid": {**GRID, "step_nm": 5e-324}},
            "/spectral_grid/step_nm",
            IssueCode.OUT_OF_RANGE,
        ),
        (
            {"spectral_grid": {**GRID, "step_nm": 1e-300}},
            "/spectral_grid/step_nm",
            IssueCode.OUT_OF_RANGE,
        ),
        (
            {"spectral_grid": {**GRID, "type": "irregular"}},
            "/spectral_grid/type",
            IssueCode.INVALID_CHOICE,
        ),
    ],
)
def test_single_field_errors(changes: dict[str, Any], path: str, code: IssueCode) -> None:
    """WP-1.2 AC5, AC6: seed, samples, outputs, references, presets and grid are each validated."""
    assert found(run(**changes)) == [(path, code)]


def test_preset_messages_list_the_presets() -> None:
    """WP-1.2: unknown or malformed preset ids list the available presets of that kind."""
    for preset in ("sentinel3_olci", "Sentinel-2"):
        (issue,) = check_data(run(sensor={"preset": preset})).issues
        assert "'landsat8_oli'" in issue.message
        assert "'none'" not in issue.message
    (issue,) = check_data(run(sensor={"preset": "sentinel2_msi"})).issues
    assert "did you mean" in issue.message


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
        (
            {"path": "s.yaml", "preset": "landsat8_oli"},
            "/sensor/preset",
            IssueCode.CONFLICTING_FIELDS,
        ),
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
            {"start_nm": 400, "stop_nm": 2501, "step_nm": 2},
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
    assert found(run(spectral_grid=grid)) == [(path, code)]


def test_grid_divisibility_message_suggests_stop() -> None:
    """WP-1.2 AC6: the message names the nearest valid stop."""
    result = check_data(run(spectral_grid={**GRID, "stop_nm": 2500.5}))
    assert "nearest valid: 2500 nm" in result.issues[0].message
    RunSpec.model_validate(run(spectral_grid={**GRID, "step_nm": 0.1}))


def test_grid_point_limit_is_exact() -> None:
    """WP-1.2: exactly MAX_GRID_POINTS wavelengths are accepted, one more is too_many."""
    stop = 100 + (MAX_GRID_POINTS - 1) * 0.5
    spec = RunSpec.model_validate(
        run(spectral_grid={"start_nm": 100, "stop_nm": stop, "step_nm": 0.5})
    )
    assert spec.spectral_grid is not None
    assert spec.spectral_grid.count() == MAX_GRID_POINTS
    assert found(run(spectral_grid={"start_nm": 100, "stop_nm": stop + 0.5, "step_nm": 0.5})) == [
        ("/spectral_grid/step_nm", IssueCode.TOO_MANY)
    ]


def test_transfer_step_at_least_grid_step() -> None:
    """WP-1.2 AC5: the transfer grid (ADR-0001) is not finer than the spectral grid."""
    RunSpec.model_validate(run(spectral_grid={**GRID, "step_nm": 5}, transfer_step_nm=5))
    assert found(run(spectral_grid={**GRID, "step_nm": 5}, transfer_step_nm=2)) == [
        ("/transfer_step_nm", IssueCode.INVALID_RANGE)
    ]


def test_duplicate_outputs_reported_with_field_errors() -> None:
    """WP-1.2 AC6: each output at most once, naming the first; reported alongside a bad seed."""
    result = check_data(run(outputs=["radiance", "dn", "radiance"], seed=-5))
    assert [(i.path, i.code) for i in result.issues] == [
        ("/outputs/2", IssueCode.DUPLICATE_VALUE),
        ("/seed", IssueCode.OUT_OF_RANGE),
    ]
    assert "already used at /outputs/0" in result.issues[0].message
