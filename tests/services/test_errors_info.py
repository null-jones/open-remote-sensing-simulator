"""WP-1.8c item 9: every error class has a unique, documented, stable code and converts to
``ServiceErrorInfo``."""

import contextlib
import importlib.util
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
    errors.InvalidSurfaceParameterError: lambda c: c("coverage", "must be 0 to 1"),
    errors.AssetLibraryError: lambda c: c("no such directory"),
    errors.DuplicateModelError: lambda c: c("van", "a/van", "b/van"),
    errors.ModelsMissingError: lambda c: c(["van"], "for this scene"),
    errors.InvalidRecipeParameterError: lambda c: c("bays", "must be at most 400"),
    MixedScaleError: lambda c: c("mixed", class_name="soil", scales={"sample": 2, "canopy": 1}),
    UnsupportedProjectVersionError: lambda c: c("new", found=3, supported=1),
}


def _all_classes() -> list[type[OrssError]]:
    # ``CacheStoreWarning`` is a warning category, never raised as an error.
    exported = [getattr(errors, name) for name in errors.__all__]
    return [cls for cls in exported if not issubclass(cls, Warning)]


def _make(cls: type[OrssError]) -> OrssError:
    for known, build in _CONSTRUCTORS.items():
        if cls is known:
            return build(cls)  # type: ignore[no-any-return]
    if issubclass(cls, errors.GeoError):
        return cls("latitude_deg", "must be from -90 to 90")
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
        "NothingMadeError": "nothing_made",
        "CorruptJobStateError": "corrupt_job_state",
        "OperationRegistrationError": "invalid_operation_registration",
        "InvalidProgressError": "invalid_progress",
        "JobCancelledError": "cancelled",
        "JobStorageError": "job_storage_error",
        "IdempotencyConflictError": "idempotency_conflict",
        "UnsafeJobOutputError": "unsafe_job_output",
        "PreviewNotAvailableError": "preview_not_available",
        # also a project error: every listing raises it
        "InvalidCursorError": "invalid_cursor",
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


def _error_codes_script() -> Any:
    spec = importlib.util.spec_from_file_location("error_codes", REPO / "scripts/error_codes.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_every_code_is_documented() -> None:
    import pkgutil

    import orss

    for module in pkgutil.walk_packages(orss.__path__, "orss."):
        if module.name.endswith("__main__"):  # running it is another test's business
            continue
        with contextlib.suppress(ImportError):  # optional components
            importlib.import_module(module.name)

    def below(cls: type[OrssError]) -> list[type[OrssError]]:
        return [c for sub in cls.__subclasses__() for c in (sub, *below(sub))]

    ours = [c for c in (OrssError, *below(OrssError)) if c.__module__.startswith("orss.")]
    codes = {c.code for c in ours if "code" in vars(c) and not issubclass(c, Warning)}
    text = (REPO / "docs" / "guides" / "error-codes.md").read_text("utf-8")
    missing = sorted(c for c in codes if f"| `{c}` |" not in text)
    assert not missing, f"docs/guides/error-codes.md does not list the codes {missing}"
    listed = text[text.index("\n## ") :]  # after the table of fields
    rows = [line for line in listed.splitlines() if line.startswith("| `")]
    assert len(rows) == len(codes)
    # no reStructuredText left in the page
    leftovers = [line for line in rows if ":class:" in line or ":" + "mod:" in line or "``" in line]
    assert not leftovers, leftovers


def test_the_error_code_page_is_not_stale(tmp_path: Path, capsys: Any) -> None:
    script = _error_codes_script()
    page = REPO / "docs" / "guides" / "error-codes.md"
    assert script.main(["--check"]) == 0, "run: uv run python scripts/error_codes.py"
    stale = tmp_path / "error-codes.md"
    stale.write_text(page.read_text("utf-8").replace("revision_conflict", "old_code"), "utf-8")
    assert script.main(["--check", "--page", str(stale)]) == 1
    assert "stale" in capsys.readouterr().err
    assert script.main(["--page", str(stale)]) == 0
    assert stale.read_bytes() == page.read_bytes()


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


# ---------------------------------------------------------------------- WP-1.8f item 4

HOSTILE = "\x1b[31mred\u202e\u200b\ufeff\U000e0041\u2028" + "x" * 6000


def _all_strings(value: object) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [s for k, v in value.items() for s in (*_all_strings(k), *_all_strings(v))]
    if isinstance(value, list):
        return [s for v in value for s in _all_strings(v)]
    return []


def _assert_clean(info: ServiceErrorInfo) -> None:
    from orss.services._common import has_invisible_characters

    dumped = json.loads(info.model_dump_json(), parse_constant=lambda c: pytest.fail(c))
    for text in _all_strings(dumped):
        assert has_invisible_characters(text, keep_newlines=True) is None, repr(text[:60])
        assert len(text) <= 2200


def test_service_error_info_escapes_and_bounds_messages() -> None:
    from orss.errors import InvalidJobParametersError

    issue = Issue("scene", "/a\x1b", IssueCode.OUT_OF_RANGE, HOSTILE, HOSTILE)
    info = error_info(SpecValidationError([issue]))
    assert info.issues[0].message.startswith("\\x1b[31mred\\u202e")
    assert "[truncated]" in info.issues[0].message
    assert info.issues[0].path == "/a\\x1b"
    assert isinstance(info.issues[0].value, str)
    assert len(info.issues[0].value) <= 500
    _assert_clean(info)
    job = error_info(
        InvalidJobParametersError(
            HOSTILE, field_errors=[(HOSTILE, HOSTILE)], valid=[HOSTILE], details={"k": HOSTILE}
        )
    )
    assert len(job.message) <= 2000
    assert "\x1b" not in job.message
    assert len(job.field_errors[0].path) <= 500
    assert len(job.field_errors[0].message) <= 500
    assert len(job.valid[0]) <= 500
    assert isinstance(job.details["k"], str)
    assert len(job.details["k"]) <= 500
    _assert_clean(job)
    plain = error_info(RevisionConflictError("a\nb\tc"))
    assert plain.message == "a\nb\tc"  # newlines and tabs stay in a message


def test_service_error_info_details_are_js_safe() -> None:
    from orss.errors import UnknownOperationError

    safe = 2**53 - 1
    exc = UnknownOperationError(
        "x",
        details={
            "big": 2**60,
            "neg": -(2**53),
            "edge": safe,
            "neg_edge": -safe,
            "nested": {"x": [2**70, 5]},
            "huge": 10**40,
            "flag": True,
            "nan": float("nan"),
        },
    )
    details = error_info(exc).details
    assert details["big"] == str(2**60)
    assert details["neg"] == str(-(2**53))
    assert details["edge"] == safe
    assert details["neg_edge"] == -safe
    assert details["nested"] == {"x": [str(2**70), 5]}
    assert details["huge"] == str(10**40)
    assert details["flag"] is True
    assert details["nan"] == "nan"
    issue = Issue("scene", "/n", IssueCode.OUT_OF_RANGE, "big", 2**60)
    assert error_info(SpecValidationError([issue])).issues[0].value == str(2**60)


def test_details_deeper_than_the_bound_become_text() -> None:
    from orss.errors import UnknownOperationError
    from orss.services.errors_info import MAX_DETAIL_DEPTH

    deep: object = "leaf"
    for _ in range(MAX_DETAIL_DEPTH + 4):
        deep = {"d": deep}
    out: object = error_info(UnknownOperationError("x", details={"root": deep})).details["root"]
    levels = 0
    while isinstance(out, dict):
        out = out["d"]
        levels += 1
    assert levels == MAX_DETAIL_DEPTH
    assert isinstance(out, str)
    assert "leaf" in out


def test_details_are_cut_to_a_bounded_number_of_entries() -> None:
    from orss.errors import UnknownOperationError
    from orss.services.errors_info import MAX_DETAIL_ITEMS

    exc = UnknownOperationError(
        "x", valid=[str(i) for i in range(1000)], details={"items": list(range(1000))}
    )
    info = error_info(exc)
    assert len(info.valid) == MAX_DETAIL_ITEMS
    assert isinstance(info.details["items"], list)
    assert len(info.details["items"]) == MAX_DETAIL_ITEMS


def _hostile(cls: type[OrssError]) -> OrssError:
    """Build ``cls`` giving every required argument a hostile string."""
    params = inspect.signature(cls.__init__).parameters.values()
    args = [
        HOSTILE
        for p in params
        if p.name != "self"
        and p.default is p.empty
        and p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
    ]
    kwargs = {p.name: HOSTILE for p in params if p.default is p.empty and p.kind == p.KEYWORD_ONLY}
    return cls(*args, **kwargs)


@pytest.mark.parametrize("cls", _all_classes(), ids=lambda c: c.__name__)
def test_every_class_converts_when_built_with_hostile_arguments(cls: type[OrssError]) -> None:
    info = error_info(_hostile(cls))
    assert info.code == cls.code
    _assert_clean(info)
    assert ServiceErrorInfo.model_validate_json(info.model_dump_json()) == info


def test_a_spec_error_built_with_a_string_does_not_raise() -> None:
    info = error_info(errors.SpecError("not a list of issues"))  # type: ignore[arg-type]
    assert info.code == "spec_error"
    assert info.issues
    assert all(i.code == "unknown" for i in info.issues)


def test_error_info_survives_malformed_subclass_fields() -> None:
    class BrokenError(JobError):
        code = "broken"

        def __init__(self) -> None:
            super().__init__("broken")
            self.field_errors = ("just a string", ("a",), (1, 2, 3), 5)  # type: ignore[assignment]
            self.valid = (1, None)  # type: ignore[assignment]

        @property
        def details(self) -> dict[str, object]:
            raise RuntimeError("no details for you")

        def __str__(self) -> str:
            raise RuntimeError("no text for you")

    info = error_info(BrokenError())
    assert info.code == "broken"
    assert info.details == {}
    assert len(info.field_errors) == 4
    assert info.valid == ("1", "None")
    assert "BrokenError" in info.message


def test_a_hostile_container_in_details_is_shown_as_its_type() -> None:
    class Bad(dict):  # type: ignore[type-arg]
        def items(self):  # type: ignore[no-untyped-def]
            raise RuntimeError("iteration fails")

    class OddDetailsError(OrssError):
        code = "odd"

        @property
        def details(self) -> dict[str, object]:
            return {"bad": Bad(a=1), "set": {"b", "a"}}

    details = error_info(OddDetailsError("x")).details
    assert details["bad"] == "<Bad>"
    assert details["set"] == ["a", "b"]


def test_every_error_class_is_exported() -> None:
    """A class left out of ``__all__`` is one no loop over it checks."""
    defined = {
        name
        for name, value in vars(errors).items()
        if inspect.isclass(value)
        and issubclass(value, BaseException)
        and value.__module__ == errors.__name__
    }
    assert defined - set(errors.__all__) == set()
    assert list(errors.__all__) == sorted(set(errors.__all__))
