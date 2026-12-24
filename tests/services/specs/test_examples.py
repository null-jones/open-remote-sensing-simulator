"""Example documents and invalid fixtures (WP-1.2 AC9).

Every file in ``examples/`` must validate, and every run there must load with everything it
references. Every file in ``fixtures/invalid/`` must fail with exactly the issues it declares:
YAML fixtures declare them in ``# expect: <document> <path> <code>`` comment lines (an empty
document is written as nothing, the root path as ``/``); JSON fixtures, which cannot hold
comments, are listed in ``JSON_EXPECTATIONS``.
"""

from collections import Counter
from pathlib import Path

import pytest
from tests.example_models import needs_models

from orss.instrument import blur_from_sensor
from orss.instrument.spec import SensorSpec
from orss.services.specs.crosscheck import load_run_bundle
from orss.services.specs.documents import check_text, format_for_path, kind_of, load_file
from orss.specs.codes import IssueCode

REPO = Path(__file__).resolve().parents[3]
EXAMPLES = REPO / "examples"
INVALID = Path(__file__).resolve().parent / "fixtures" / "invalid"

EXAMPLE_FILES = sorted(p for p in EXAMPLES.rglob("*") if p.suffix in (".yaml", ".yml", ".json"))
RUN_FILES = sorted(p for p in EXAMPLES.glob("*.run.yaml") if not needs_models(p.name))
INVALID_FILES = sorted(INVALID.iterdir())

JSON_EXPECTATIONS: dict[str, list[tuple[str, str, IssueCode]]] = {
    "run_backslash_path.json": [("run", "/scene/path", IssueCode.INVALID_PATH)],
    "run_json_nan_start.json": [("run", "/spectral_grid/start_nm", IssueCode.NOT_FINITE)],
    "run_json_duplicate_key.json": [("", "/seed", IssueCode.DUPLICATE_KEY)],
    "scene_json_surrogate_key.json": [("", "/\\ud800x", IssueCode.INVALID_UNICODE)],
}


def expectations(path: Path) -> list[tuple[str, str, IssueCode]]:
    if path.suffix == ".json":
        return JSON_EXPECTATIONS[path.name]
    expected = []
    for line in path.read_text("utf-8").splitlines():
        if line.startswith("# expect: "):
            document, pointer, code = line.removeprefix("# expect: ").rsplit(" ", 2)
            expected.append((document.strip(), "" if pointer == "/" else pointer, IssueCode(code)))
    assert expected, f"{path.name} declares no expected issues"
    return expected


def test_at_least_three_examples_per_kind() -> None:
    """WP-1.2 AC9: at least three valid example documents per spec."""
    kinds = Counter(kind_of(load_file(path)) for path in EXAMPLE_FILES)
    assert set(kinds) == {"scene", "sensor", "atmosphere", "run"}
    assert min(kinds.values()) >= 3, kinds


@pytest.mark.parametrize("path", EXAMPLE_FILES, ids=lambda p: str(p.relative_to(EXAMPLES)))
def test_example_is_valid(path: Path) -> None:
    """WP-1.2 AC9: each example document loads and validates."""
    result = check_text(path.read_bytes(), text_format=format_for_path(path))
    assert result.ok, [str(i) for i in result.issues]


@pytest.mark.parametrize("path", RUN_FILES, ids=lambda p: p.name)
def test_example_runs_are_coherent(path: Path) -> None:
    """WP-1.2 AC9, AC6: each example run loads with its scene, sensor and atmosphere and passes
    every cross-document check."""
    bundle = load_run_bundle(path)
    assert bundle.run.seed >= 0
    # Library ids cannot be checked without a material pack; nothing else may warn.
    assert {w.code for w in bundle.warnings} <= {IssueCode.UNVERIFIED_REFERENCE}


def test_at_least_ten_invalid_fixtures() -> None:
    """WP-1.2 AC9: at least ten invalid fixtures."""
    assert len(INVALID_FILES) >= 40
    assert {p.name for p in INVALID_FILES if p.suffix == ".json"} == set(JSON_EXPECTATIONS)


@pytest.mark.parametrize("path", INVALID_FILES, ids=lambda p: p.name)
def test_invalid_fixture_reports_exact_issues(path: Path) -> None:
    """WP-1.2 AC9: each invalid fixture fails with exactly the declared paths and codes."""
    result = check_text(path.read_bytes(), text_format=format_for_path(path))
    assert result.spec is None
    assert [(i.document, i.path, i.code) for i in result.issues] == expectations(path)
    assert all(issue.message and issue.is_error for issue in result.issues)


def test_documentation_examples_are_valid() -> None:
    """WP-1.2: the first YAML example under each document heading in docs/guides/specs.md
    validates."""
    text = (REPO / "docs" / "guides" / "specs.md").read_text("utf-8")
    checked = 0
    for heading in ("## Scene", "## Sensor", "## Atmosphere", "## Run"):
        section = text.split(f"\n{heading}\n", 1)[1]
        block = section.split("```yaml\n", 1)[1].split("```", 1)[0]
        result = check_text(block)
        assert result.ok, (heading, [str(i) for i in result.issues])
        checked += 1
    assert checked == 4


def test_documented_issue_output_is_current() -> None:
    """WP-1.2 AC6: the issue JSON shown in docs/guides/specs.md is what ORSS produces for its
    example."""
    import json

    text = (REPO / "docs" / "guides" / "specs.md").read_text("utf-8")
    section = text.split("A scene with four mistakes:\n\n```yaml\n", 1)[1]
    document, rest = section.split("```", 1)
    shown = rest.split("```json\n", 1)[1].split("```", 1)[0].strip().splitlines()
    produced = [
        json.dumps(i.to_dict(), ensure_ascii=False)
        for i in check_text(document, source="scene.yaml").issues
    ]
    assert shown == produced


@pytest.mark.parametrize(
    "path", sorted((EXAMPLES / "sensors").glob("*.yaml")), ids=lambda p: p.stem
)
def test_every_example_sensor_states_a_blur_that_its_pixels_carry(path: Path) -> None:
    """So that no example produces a remark about sharpness, in `check` or in a run."""
    sensor = SensorSpec.model_validate(load_file(path))
    camera, altitude_m = sensor.camera, sensor.platform.altitude_m
    if camera.type == "gsd":
        gsd = camera.gsd_m
    else:
        gsd = altitude_m * camera.pixel_pitch_um / camera.focal_length_mm / 1000
    blur = blur_from_sensor(sensor, image_gsd_m=gsd, full_gsd_m=gsd, altitude_m=altitude_m)
    assert blur.notes([band.id for band in sensor.band_table()]) == ()
