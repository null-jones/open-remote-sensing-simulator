"""WP-2.11b2: an edit writes canonical YAML no more often than it has to."""

import itertools
from pathlib import Path
from typing import Any

import pytest
from tests.services.projects.test_read_once import WHITE, project  # noqa: F401

from orss.services.projects import content, patch_document
from orss.services.specs.documents import check_data, dump_text


def _scene(x: object, order: bool = False) -> Any:
    materials = [("a", {"reflectance": 0.1}), ("b", {"reflectance": x})]
    spec = check_data(
        {
            "kind": "scene",
            "schema_version": 0,
            "metadata": {"name": "n"},
            "sun": {"type": "angles", "solar_zenith_deg": 40.0, "solar_azimuth_deg": 160.0},
            "ground": {"material": "a"},
            "materials": dict(materials[::-1] if order else materials),
        },
        "scene",
    ).spec
    assert spec is not None
    return spec


def test_equal_forms_are_exactly_the_equal_canonical_texts() -> None:
    specs = [_scene(value, order) for value in (0, 0.0, -0.0, 0.5, 1, 1.0) for order in (0, 1)]
    for first, second in itertools.product(specs, repeat=2):
        same_form = content.canonical_form(first) == content.canonical_form(second)
        assert same_form == (dump_text(first) == dump_text(second))


def test_a_patch_writes_canonical_yaml_once(
    project: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    written: list[object] = []

    def counted(spec: Any, text_format: Any = "yaml") -> str:
        written.append(spec)
        return dump_text(spec, text_format)

    monkeypatch.setattr(content, "dump_text", counted)
    assert patch_document(project, "scene", "main", WHITE).saved
    assert len(written) == 1
