"""Load, validate and dump any spec document by its ``kind``.

These are the service functions behind every interface. Two styles:

- ``check_*`` functions never raise for a bad document; they return a
  :class:`CheckResult` with the model (or ``None``) and every issue found.
  This is what the MCP server and the Studio use.
- ``load_*`` and :func:`validate_data` return the model or raise
  :class:`~orss.errors.SpecLoadError` / :class:`~orss.errors.SpecValidationError`.

The document's ``kind`` field selects the model. When the caller expects a
particular kind, a document of another kind is reported as ``wrong_kind``.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Literal, get_args

from pydantic import ValidationError

from orss.atmosphere.spec.models import AtmosphereSpec
from orss.errors import SpecLoadError, SpecValidationError
from orss.instrument.spec.models import SensorSpec
from orss.scene.spec.models import SceneSpec
from orss.services.specs.codes import IssueCode
from orss.services.specs.issues import (
    Issue,
    issues_from_validation_error,
    sort_issues,
    summarize_value,
)
from orss.services.specs.run import RunSpec
from orss.services.specs.serialization import (
    MAX_DOCUMENT_BYTES,
    ParsedText,
    check_structure,
    dump_json,
    dump_yaml,
    parse_json,
    parse_yaml,
    to_plain,
)

__all__ = [
    "SPEC_MODELS",
    "AnySpec",
    "CheckResult",
    "DocumentKind",
    "TextFormat",
    "check_data",
    "check_text",
    "dump_text",
    "format_for_path",
    "kind_of",
    "load_file",
    "load_text",
    "read_bounded",
    "validate_data",
]

type AnySpec = SceneSpec | SensorSpec | AtmosphereSpec | RunSpec
DocumentKind = Literal["scene", "sensor", "atmosphere", "run"]
TextFormat = Literal["yaml", "json"]

SPEC_MODELS: Mapping[str, type[AnySpec]] = {
    "scene": SceneSpec,
    "sensor": SensorSpec,
    "atmosphere": AtmosphereSpec,
    "run": RunSpec,
}
"""The model for each document kind."""

_KIND_OF_MODEL: Mapping[type[AnySpec], str] = {model: kind for kind, model in SPEC_MODELS.items()}
_KINDS = ", ".join(repr(k) for k in get_args(DocumentKind))


@dataclass(frozen=True, slots=True)
class CheckResult:
    """Outcome of checking a document: the model if valid, and every issue found."""

    spec: AnySpec | None
    issues: tuple[Issue, ...] = field(default_factory=tuple)

    @property
    def ok(self) -> bool:
        """True when the document is valid."""
        return self.spec is not None and not self.issues


def kind_of(spec: AnySpec) -> DocumentKind:
    """The ``kind`` of a spec model."""
    return spec.kind


def _with_lines(issues: list[Issue], lines: Mapping[str, int]) -> list[Issue]:
    if not lines:
        return issues
    result = []
    for issue in issues:
        pointer = issue.path
        while pointer not in lines and pointer:
            pointer = pointer.rsplit("/", 1)[0]
        line = lines.get(pointer)
        result.append(replace(issue, line=line) if line and issue.line is None else issue)
    return result


def _select_model(
    data: object, expected: DocumentKind | None
) -> tuple[type[AnySpec] | None, list[Issue]]:
    document = expected or ""
    if not isinstance(data, dict):
        return None, [
            Issue(
                document,
                "",
                IssueCode.NOT_A_DOCUMENT,
                f"a document must be a mapping with a 'kind' field; got {type(data).__name__}",
            )
        ]
    kind = data.get("kind")
    if isinstance(kind, str) and kind in SPEC_MODELS:
        if expected is not None and kind != expected:
            return None, [
                Issue(
                    expected,
                    "/kind",
                    IssueCode.WRONG_KIND,
                    f"expected a {expected!r} document here; got kind {kind!r}",
                    kind,
                )
            ]
        return SPEC_MODELS[kind], []
    if expected is not None:
        return SPEC_MODELS[expected], []  # the model reports the bad or missing kind
    message = (
        f"is required and must be one of {_KINDS}"
        if "kind" not in data
        else f"must be one of {_KINDS}; got {summarize_value(kind)!r}"
    )
    return None, [Issue("", "/kind", IssueCode.UNKNOWN_KIND, message, summarize_value(kind))]


def check_data(
    data: object, kind: DocumentKind | None = None, *, lines: Mapping[str, int] | None = None
) -> CheckResult:
    """Validate plain data (for example parsed JSON) as a spec document.

    ``kind`` is the expected document kind, or ``None`` to accept any kind.
    ``lines`` maps JSON pointers to source lines for the issues (from YAML).
    """
    structural = check_structure(data, document=kind or "")
    if structural:
        return CheckResult(None, tuple(structural))
    model, issues = _select_model(data, kind)
    if model is None:
        return CheckResult(None, tuple(_with_lines(issues, lines or {})))
    document = _KIND_OF_MODEL[model]
    try:
        spec = model.model_validate(data)
    except ValidationError as exc:
        found = issues_from_validation_error(exc, model, document)
        return CheckResult(None, tuple(sort_issues(_with_lines(found, lines or {}))))
    return CheckResult(spec)


def _parse(source: str | bytes, text_format: TextFormat, kind: DocumentKind | None) -> ParsedText:
    if text_format == "yaml":
        return parse_yaml(source, document=kind or "")
    if text_format == "json":
        return parse_json(source, document=kind or "")
    raise ValueError(f"text_format must be 'yaml' or 'json'; got {text_format!r}")


def check_text(
    source: str | bytes, *, text_format: TextFormat = "yaml", kind: DocumentKind | None = None
) -> CheckResult:
    """Read and validate document text; never raises for a bad document."""
    try:
        parsed = _parse(source, text_format, kind)
    except SpecLoadError as exc:
        return CheckResult(None, exc.issues)
    return check_data(parsed.data, kind, lines=parsed.lines)


def _raise_if_invalid(result: CheckResult) -> AnySpec:
    if result.spec is None:
        raise SpecValidationError(result.issues)
    return result.spec


def validate_data(data: object, kind: DocumentKind | None = None) -> AnySpec:
    """Validate plain data as a spec document, or raise :class:`SpecValidationError`."""
    return _raise_if_invalid(check_data(data, kind))


def load_text(
    source: str | bytes, *, text_format: TextFormat = "yaml", kind: DocumentKind | None = None
) -> AnySpec:
    """Read and validate document text.

    Raises :class:`SpecLoadError` or :class:`SpecValidationError`.
    """
    parsed = _parse(source, text_format, kind)
    return _raise_if_invalid(check_data(parsed.data, kind, lines=parsed.lines))


def format_for_path(path: Path) -> TextFormat:
    """``"json"`` for ``.json`` files, ``"yaml"`` for ``.yaml`` and ``.yml``; otherwise raise."""
    suffix = path.suffix.lower()
    if suffix == ".json":
        return "json"
    if suffix in (".yaml", ".yml"):
        return "yaml"
    raise SpecLoadError(
        [
            Issue(
                "",
                "",
                IssueCode.UNSUPPORTED_FILE_TYPE,
                f"spec files must end in .yaml, .yml or .json; got {path.name!r}",
            )
        ]
    )


def read_bounded(path: Path, document: str = "") -> bytes:
    """Read at most :data:`MAX_DOCUMENT_BYTES` (+1, to detect excess) from ``path``."""
    try:
        with path.open("rb") as handle:
            data = handle.read(MAX_DOCUMENT_BYTES + 1)
    except OSError as exc:
        raise SpecLoadError(
            [
                Issue(
                    document,
                    "",
                    IssueCode.REFERENCE_NOT_FOUND,
                    f"cannot read {path.name!r}: {exc.strerror or type(exc).__name__}",
                )
            ]
        ) from None
    return data


def load_file(path: Path, kind: DocumentKind | None = None) -> AnySpec:
    """Read and validate a ``.yaml``, ``.yml`` or ``.json`` spec file."""
    text_format = format_for_path(path)
    return load_text(read_bounded(path, kind or ""), text_format=text_format, kind=kind)


def dump_text(spec: AnySpec, text_format: TextFormat = "yaml") -> str:
    """Write a spec in canonical YAML or JSON (see :mod:`.serialization`)."""
    plain = to_plain(spec)
    if text_format == "yaml":
        return dump_yaml(plain)
    if text_format == "json":
        return dump_json(plain)
    raise ValueError(f"text_format must be 'yaml' or 'json'; got {text_format!r}")
