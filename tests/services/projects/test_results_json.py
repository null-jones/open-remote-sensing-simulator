"""WP-1.8 AC5: every result is a frozen model that round-trips through JSON; errors are typed."""

import json
from pathlib import Path

import pytest
from pydantic import BaseModel, ValidationError

from orss.errors import (
    OrssError,
    ProjectError,
    RevisionConflictError,
    SpecValidationError,
)
from orss.services.projects import (
    create_project,
    describe_project,
    diff_documents,
    document_history,
    get_document,
    list_documents,
    list_projects,
    open_project,
    patch_document,
    restore_revision,
    save_document,
    verify_project,
)


def _round_trips(result: BaseModel) -> None:
    text = result.model_dump_json()
    json.loads(text)  # strict JSON
    assert type(result).model_validate_json(text) == result


def test_every_result_round_trips_through_json(
    root: Path, run_text: str, scene_text: str, tmp_path: Path
) -> None:
    save_document(root, "scene", "flat_site", scene_text)
    results: list[BaseModel] = [
        open_project(root),
        create_project(tmp_path / "other", "Other"),
        list_projects(tmp_path),
        save_document(root, "run", "main", run_text),
        save_document(root, "run", "main", run_text, base_revision=1),  # no-op
        get_document(root, "run", "main"),
        list_documents(root),
        patch_document(root, "run", "main", [{"op": "replace", "path": "/seed", "value": 8}]),
        patch_document(root, "run", "main", [{"op": "replace", "path": "/seed", "value": -8}]),
        patch_document(
            root, "run", "main", [{"op": "replace", "path": "/seed", "value": 9}], dry_run=True
        ),
        document_history(root, "run", "main"),
        diff_documents(root, "run", "main", 1),
        restore_revision(root, "run", "main", 1),
        describe_project(root),
        verify_project(root),
    ]
    for result in results:
        _round_trips(result)
    assert len(results) == 15


def test_results_are_frozen_and_reject_unknown_fields(root: Path, scene_text: str) -> None:
    result = save_document(root, "scene", "flat", scene_text)
    with pytest.raises(ValidationError):
        result.created = False  # type: ignore[misc]
    with pytest.raises(ValidationError):
        type(result).model_validate({**result.model_dump(), "extra": 1})


def test_issue_info_has_the_specs_issue_format(root: Path, run_text: str, scene_text: str) -> None:
    save_document(root, "scene", "flat_site", scene_text)
    save_document(root, "run", "main", run_text)
    result = patch_document(root, "run", "main", [{"op": "replace", "path": "/seed", "value": -1}])
    from orss.specs.issues import Issue

    issue_keys = set(
        Issue("run", "/seed", "out_of_range", "m").to_dict()  # type: ignore[arg-type]
    )
    assert set(result.issues[0].model_dump()) == issue_keys


def test_errors_are_specific_orss_errors(root: Path, scene_text: str) -> None:
    save_document(root, "scene", "flat", scene_text)
    with pytest.raises(RevisionConflictError) as info:
        save_document(root, "scene", "flat", scene_text.replace("Flat", "Other"))
    assert isinstance(info.value, ProjectError)
    assert isinstance(info.value, OrssError)
    with pytest.raises(SpecValidationError) as spec_info:
        save_document(root, "scene", "bad", "kind: scene\n")
    payload = [i.to_dict() for i in spec_info.value.issues]
    json.dumps(payload, allow_nan=False)  # a serialisable error payload for adapters
    assert payload[0]["path"]
    assert payload[0]["message"]
