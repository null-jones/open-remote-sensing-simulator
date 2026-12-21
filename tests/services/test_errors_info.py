"""WP-1.8c item 9: every error class has a unique, documented, stable code and converts to
``ServiceErrorInfo``."""

import inspect
import json
import re
from pathlib import Path
from typing import Any

import pytest

import orss.errors as errors
from orss.errors import (
    CollectionFormatError,
    InvalidBuildRequestError,
    JobError,
    MixedScaleError,
    OrssError,
    PackIntegrityError,
    PackLicenceError,
    PackLimitError,
    PackVersionError,
    PatchPathError,
    RevisionConflictError,
    SpecValidationError,
    UnsupportedProjectVersionError,
)
from orss.services import projects
from orss.services.errors_info import ServiceErrorInfo, error_info
from orss.specs.codes import IssueCode
from orss.specs.issues import Issue

REPO = Path(__file__).resolve().parents[2]
CODE = re.compile(r"[a-z][a-z0-9]*(_[a-z0-9]+)*")

_ISSUE = Issue("scene", "/seed", IssueCode.OUT_OF_RANGE, "must be positive", 0)
_CONSTRUCTORS: dict[type[OrssError], Any] = {
    errors.SpecError: lambda c: c([_ISSUE]),
    errors.SpecLoadError: lambda c: c([_ISSUE]),
    errors.SpecValidationError: lambda c: c([_ISSUE]),
    CollectionFormatError: lambda c: c("bad", rule="F3", path="x.csv"),
    errors.UnsupportedFormatVersionError: lambda c: c("v2", rule="F1", path="x.csv"),
    PackIntegrityError: lambda c: c("hash", expected="a", found="b"),
    InvalidBuildRequestError: lambda c: c("bad", issues=("a: x", "b: y")),
    PackVersionError: lambda c: c("v", file_version="2", reader_version="1"),
    PackLimitError: lambda c: c("big", limit="max_rows", value=5, bound=3),
    PackLicenceError: lambda c: c("licence", spectrum_id="s1"),
    MixedScaleError: lambda c: c("mixed", class_name="soil", scales={"sample": 2, "canopy": 1}),
    UnsupportedProjectVersionError: lambda c: c("new", found=3, supported=1),
}


def _all_classes() -> list[type[OrssError]]:
    return [getattr(errors, name) for name in errors.__all__]


def _make(cls: type[OrssError]) -> OrssError:
    for known, build in _CONSTRUCTORS.items():
        if cls is known:
            return build(cls)  # type: ignore[no-any-return]
    return cls(f"an example {cls.__name__}")


def test_all_exports_are_orss_errors() -> None:
    classes = _all_classes()
    assert len(classes) > 90
    assert all(inspect.isclass(c) and issubclass(c, OrssError) for c in classes)


def test_every_class_has_its_own_snake_case_code_and_they_are_unique() -> None:
    codes: dict[str, str] = {}
    for cls in _all_classes():
        assert "code" in vars(cls), f"{cls.__name__} inherits its code; give it its own"
        assert CODE.fullmatch(cls.code), f"{cls.__name__}: {cls.code!r} is not snake_case"
        assert cls.code not in codes, f"{cls.__name__} and {codes[cls.code]} share {cls.code!r}"
        codes[cls.code] = cls.__name__
    assert len(codes) == len(_all_classes())


def test_job_error_codes_are_unchanged() -> None:
    """The runner's codes are stored in job state files and shown by clients: they are stable."""
    assert {
        c.__name__: c.code for c in _all_classes() if issubclass(c, JobError) and c is not JobError
    } == {
        "UnknownOperationError": "unknown_operation",
        "InvalidJobParametersError": "invalid_parameters",
        "InvalidJobRequestError": "invalid_request",
        "UnknownJobError": "unknown_job",
        "JobNotFinishedError": "job_not_finished",
        "CorruptJobStateError": "corrupt_job_state",
        "OperationRegistrationError": "invalid_operation_registration",
        "InvalidProgressError": "invalid_progress",
        "JobCancelledError": "cancelled",
        "JobStorageError": "job_storage_error",
        "IdempotencyConflictError": "idempotency_conflict",
        "UnsafeJobOutputError": "unsafe_job_output",
    }
    assert JobError.code == "job_error"


@pytest.mark.parametrize("cls", _all_classes(), ids=lambda c: c.__name__)
def test_every_class_converts_to_service_error_info(cls: type[OrssError]) -> None:
    info = error_info(_make(cls))
    assert info.code == cls.code
    assert info.error_type == cls.__name__
    assert info.message
    again = ServiceErrorInfo.model_validate_json(info.model_dump_json())
    assert again == info
    json.loads(info.model_dump_json(), parse_constant=lambda c: pytest.fail(c))  # strict JSON


def test_every_code_is_documented() -> None:
    text = (REPO / "docs" / "projects.md").read_text("utf-8")
    missing = [c.code for c in _all_classes() if f"| `{c.code}` |" not in text]
    assert not missing, f"docs/projects.md does not list the codes {missing}"
    # A regex backreference left unexpanded once filled ten rows with a literal \2.
    leftovers = [line for line in text.splitlines() if "\\2" in line or ":mod:" in line]
    assert not leftovers, leftovers


def test_error_info_refuses_a_non_orss_exception() -> None:
    with pytest.raises(TypeError, match="OrssError"):
        error_info(ValueError("x"))  # type: ignore[arg-type]


# ---------------------------------------------------------------------- details


def test_a_conflict_carries_the_revision_to_retry_with(tmp_path: Path) -> None:
    projects.create_project(tmp_path / "p", "P")
    example = (REPO / "examples" / "atmospheres" / "clear_continental.yaml").read_text("utf-8")
    projects.save_document(tmp_path / "p", "atmosphere", "a", example)
    with pytest.raises(RevisionConflictError) as caught:
        projects.save_document(tmp_path / "p", "atmosphere", "a", example)
    info = error_info(caught.value)
    assert info.code == "revision_conflict"
    assert info.details["current_number"] == 1
    head = projects.get_document(tmp_path / "p", "atmosphere", "a").revision
    assert info.details["current_revision_id"] == head.revision_id
    assert head.revision_id in info.message


def test_a_patch_path_error_carries_the_operation_the_path_and_what_exists(
    tmp_path: Path,
) -> None:
    projects.create_project(tmp_path / "p", "P")
    example = (REPO / "examples" / "atmospheres" / "clear_continental.yaml").read_text("utf-8")
    projects.save_document(tmp_path / "p", "atmosphere", "a", example)
    with pytest.raises(PatchPathError) as caught:
        projects.patch_document(
            tmp_path / "p",
            "atmosphere",
            "a",
            [
                {"op": "test", "path": "/kind", "value": "atmosphere"},
                {"op": "replace", "path": "/metdata/name", "value": "x"},
            ],
        )
    info = error_info(caught.value)
    assert info.code == "patch_path"
    assert info.details["op_index"] == 1
    assert info.details["op"] == "replace"
    assert info.details["path"] == "/metdata/name"
    existing = info.details["existing"]
    assert isinstance(existing, list)
    assert "metadata" in existing
    assert "kind" in existing


def test_patch_test_failures_and_invalid_patches_carry_their_operation() -> None:
    from orss.services.projects import apply_json_patch

    with pytest.raises(errors.PatchTestFailedError) as test_failed:
        apply_json_patch({"a": 1}, [{"op": "test", "path": "/a", "value": 2}])
    details = error_info(test_failed.value).details
    assert details == {"op_index": 0, "op": "test", "path": "/a"}
    with pytest.raises(errors.InvalidPatchError) as invalid:
        apply_json_patch({}, [{"op": "bogus", "path": "/a"}])
    assert error_info(invalid.value).details == {}


def test_a_spec_error_lists_its_issues_in_the_issue_format() -> None:
    info = error_info(SpecValidationError([_ISSUE]))
    assert info.code == "spec_validation"
    assert len(info.issues) == 1
    issue = info.issues[0]
    assert (issue.path, issue.code, issue.severity, issue.value) == (
        "/seed",
        "out_of_range",
        "error",
        0,
    )


def test_job_errors_carry_field_errors_and_valid_names() -> None:
    from orss.errors import InvalidJobParametersError, UnknownOperationError

    info = error_info(
        InvalidJobParametersError("bad", field_errors=[("parameters.steps", "must be > 0")])
    )
    assert [(f.path, f.message) for f in info.field_errors] == [("parameters.steps", "must be > 0")]
    unknown = error_info(UnknownOperationError("none", valid=["a", "b"]))
    assert unknown.valid == ("a", "b")
    assert unknown.code == "unknown_operation"


def test_other_families_carry_their_structured_data() -> None:
    assert error_info(_make(UnsupportedProjectVersionError)).details == {
        "found": 3,
        "supported": 1,
    }
    assert error_info(_make(PackLimitError)).details == {
        "limit": "max_rows",
        "value": 5,
        "bound": 3,
    }
    assert error_info(_make(CollectionFormatError)).details == {"rule": "F3", "path": "x.csv"}
    assert error_info(_make(InvalidBuildRequestError)).details == {"problems": ["a: x", "b: y"]}
    assert error_info(_make(MixedScaleError)).details["scales"] == {"sample": 2, "canopy": 1}


def test_details_that_are_not_json_are_made_into_text() -> None:
    class OddError(OrssError):
        code = "odd"

        @property
        def details(self) -> dict[str, object]:
            return {"set": {1}, "nan": float("nan"), "obj": object(), "deep": {"a": [(1, 2)]}}

    info = error_info(OddError("odd"))
    assert info.details["set"] == [1]
    assert info.details["nan"] == "nan"
    assert isinstance(info.details["obj"], str)
    assert info.details["deep"] == {"a": [[1, 2]]}
