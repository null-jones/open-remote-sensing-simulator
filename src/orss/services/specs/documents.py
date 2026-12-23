"""Load, validate and dump any spec document by its ``kind``.

These are the service functions behind every interface. Two styles:

- ``check_*`` functions never raise for a bad document; they return a
  :class:`CheckResult` with the model (or ``None``) and every issue found,
  errors and warnings. This is what the MCP server and the Studio use.
- ``load_*`` and :func:`validate_data` return the model (warnings are dropped)
  or raise :class:`~orss.errors.SpecLoadError` / :class:`~orss.errors.SpecValidationError`.

Validation order: structure limits (for data not read from text), migration of
older schema versions, ``kind`` selection, the model's field rules, and the
document's cross-field rules. Cross-field rules also run on the raw data when
fields are invalid, so a bad angle does not hide an unknown material. Warnings
are computed for valid documents. At most :data:`~orss.specs.issues.MAX_ISSUES`
issues are returned.

A scene text given to :func:`check_text` is validated once per process: :mod:`.scene_cache`
keeps what was found, and each call gets its own copy. So it is for what is built on
:func:`check_text`, such as loading a run and its documents. :func:`load_text`,
:func:`load_file` and :func:`check_data` validate on every call.
"""

import contextlib
import importlib
import pickle
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Literal, get_args

import yaml
from pydantic import ValidationError

from orss.atmosphere.spec.models import AtmosphereSpec
from orss.errors import SpecLoadError, SpecValidationError
from orss.instrument.spec.models import SensorSpec
from orss.scene.catalog import MaterialCatalog, catalog_problems, surroundings_problems
from orss.scene.scatter import scatter_problems
from orss.scene.spec.models import SceneSpec
from orss.services.specs import scene_cache, serialization
from orss.services.specs.entry_marks import Marks, entry_marks
from orss.services.specs.files import FileProblem, read_regular_file
from orss.services.specs.migrations import migrate
from orss.services.specs.run import RunSpec
from orss.services.specs.serialization import (
    MAX_DOCUMENT_BYTES,
    ParsedText,
    check_structure,
    dump_json,
    dump_yaml,
    dump_yaml_by_entry,
    parse_json,
    parse_yaml,
    to_plain,
)
from orss.specs.codes import IssueCode
from orss.specs.issues import (
    MAX_ISSUES,
    Issue,
    IssueSink,
    add_validation_issues,
    cap_issues,
    issues_from_problems,
    json_pointer,
    sort_issues,
    summarize_value,
)
from orss.specs.limits import sanitize

if TYPE_CHECKING:
    from orss.factory.spec import DatasetSpec

__all__ = [
    "SPEC_MODELS",
    "AnySpec",
    "CheckResult",
    "DocumentKind",
    "MaterialCatalog",
    "TextFormat",
    "check_data",
    "check_file",
    "check_text",
    "dump_text",
    "format_for_path",
    "kind_of",
    "load_file",
    "load_text",
    "parse_text",
    "read_bounded",
    "validate_data",
    "with_source",
]

type AnySpec = SceneSpec | SensorSpec | AtmosphereSpec | RunSpec | DatasetSpec
DocumentKind = Literal["scene", "sensor", "atmosphere", "run", "dataset"]
TextFormat = Literal["yaml", "json"]

_MODEL_PLACES = {
    "scene": ("orss.scene.spec.models", "SceneSpec"),
    "sensor": ("orss.instrument.spec.models", "SensorSpec"),
    "atmosphere": ("orss.atmosphere.spec.models", "AtmosphereSpec"),
    "run": ("orss.services.specs.run", "RunSpec"),
    "dataset": ("orss.factory.spec", "DatasetSpec"),
}


class _Models(Mapping[str, type[AnySpec]]):
    """Imports a model when it is asked for: the dataset's needs NumPy, and opening any other
    document must not pay for that."""

    def __getitem__(self, kind: str) -> type[AnySpec]:
        module, name = _MODEL_PLACES[kind]
        model: type[AnySpec] = getattr(importlib.import_module(module), name)
        return model

    def __contains__(self, kind: object) -> bool:
        return kind in _MODEL_PLACES

    def __iter__(self) -> Iterator[str]:
        return iter(_MODEL_PLACES)

    def __len__(self) -> int:
        return len(_MODEL_PLACES)


SPEC_MODELS: Mapping[str, type[AnySpec]] = _Models()
"""The model for each document kind."""

_KINDS = ", ".join(repr(k) for k in get_args(DocumentKind))


@dataclass(frozen=True, slots=True)
class CheckResult:
    """Outcome of checking a document: the model if valid, and every issue found."""

    spec: AnySpec | None
    issues: tuple[Issue, ...] = field(default_factory=tuple)

    @property
    def ok(self) -> bool:
        """True when the document is valid: it may have warnings but no errors."""
        return self.spec is not None and not any(i.is_error for i in self.issues)

    @property
    def errors(self) -> tuple[Issue, ...]:
        """The error-severity issues."""
        return tuple(i for i in self.issues if i.is_error)

    @property
    def warnings(self) -> tuple[Issue, ...]:
        """The warning-severity issues."""
        return tuple(i for i in self.issues if not i.is_error)


def kind_of(spec: AnySpec) -> DocumentKind:
    """The ``kind`` of a spec model."""
    return spec.kind


def with_source(issues: Iterable[Issue], source: str) -> list[Issue]:
    """The issues with ``source`` filled in where it is empty."""
    return [replace(i, source=source) if source and not i.source else i for i in issues]


def _with_lines(issues: Iterable[Issue], lines: Mapping[str, int]) -> list[Issue]:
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


def _check_kind(kind: object) -> None:
    """A wrong ``kind`` argument is a caller's mistake, not a problem with the document."""
    if kind is not None and not (isinstance(kind, str) and kind in SPEC_MODELS):
        got = repr(kind)[:60] if isinstance(kind, str) else f"a {type(kind).__name__}"
        raise ValueError(
            f"kind must be one of {_KINDS} (the expected document kind) or None; got {got}"
        )


def _finish(
    spec: AnySpec | None, issues: Iterable[Issue], lines: Mapping[str, int], source: str
) -> CheckResult:
    found = cap_issues(sort_issues(with_source(_with_lines(issues, lines), source)))
    return CheckResult(spec, tuple(found))


def _finish_sink(
    spec: AnySpec | None, sink: IssueSink, lines: Mapping[str, int], source: str
) -> CheckResult:
    """Like :func:`_finish` for issues already sorted and capped by ``sink``."""
    found = with_source(_with_lines(sink.result(), lines), source)
    return CheckResult(spec, tuple(found))


@dataclass(frozen=True, slots=True)
class _ValidScene:
    """What validating a scene found, apart from what depends on the caller."""

    spec: SceneSpec
    data: Mapping[str, object]
    lines: Mapping[str, int]
    warnings: list[Issue]
    scatter: list[Issue]


def check_data(
    data: object,
    kind: DocumentKind | None = None,
    *,
    lines: Mapping[str, int] | None = None,
    source: str = "",
    catalog: MaterialCatalog | None = None,
    _from_text: bool = False,
) -> CheckResult:
    """Validate plain data (for example parsed JSON) as a spec document.

    ``kind`` is the expected kind, or ``None`` to accept any. ``lines`` maps JSON
    pointers to source lines (from YAML); ``source`` names where the document came
    from (a path or ``preset:<id>``) and is copied into every issue.

    ``catalog`` (from a taxonomy or material pack) makes unknown material classes and
    spectrum ids errors. A scene's scatter entries are placed, so a region that is too
    full is reported here.
    """
    _check_kind(kind)
    lines = lines or {}
    if not _from_text:
        structural = check_structure(data, document=kind or "")
        if structural:
            return _finish(None, structural, lines, source)
    return _check_read(data, kind, lines, source, catalog)


def _finish_scene(
    valid: _ValidScene, sink: IssueSink, catalog: MaterialCatalog | None, source: str
) -> CheckResult:
    """The result for a scene that validated: what depends on the caller added."""
    for issue in valid.warnings:
        sink.add(issue)
    for issue in issues_from_problems(catalog_problems(valid.data, catalog), "scene"):
        sink.add(issue)
    for issue in valid.scatter:
        sink.add(issue)
    return _finish_sink(valid.spec, sink, valid.lines, source)


def _check_read(
    data: object,
    kind: DocumentKind | None,
    lines: Mapping[str, int],
    source: str,
    catalog: MaterialCatalog | None,
    keep: list[_ValidScene] | None = None,
) -> CheckResult:
    """:func:`check_data` for data whose structure is already checked. A scene whose model
    could be built is also put into ``keep``."""
    data = migrate(data)
    model, issues = _select_model(data, kind)
    if model is None:
        return _finish(None, issues, lines, source)
    document: str = get_args(model.model_fields["kind"].annotation)[0]
    sink = IssueSink(MAX_ISSUES)
    # Collections over their limit are reported here and never validated; keys too long to be
    # valid anywhere are abbreviated (see orss.specs.limits).
    data, oversize = sanitize(model, data)
    for item in oversize:
        sink.add(
            Issue(
                document,
                json_pointer(item.path),
                IssueCode.WRONG_LENGTH,
                f"must have at most {item.limit} items; got {item.length}",
                item.length,
            )
        )
    try:
        spec: AnySpec | None = model.model_validate(data)
    except ValidationError as exc:
        add_validation_issues(
            exc,
            model,
            document,
            sink,
            ignore_missing={json_pointer(item.path) for item in oversize},
        )
        spec = None
    if spec is None:
        if isinstance(data, Mapping) and not sink.full:
            taken = {issue.path for issue in sink.issues}
            raw = model.raw_problems(data, MAX_ISSUES)
            if len(raw) > MAX_ISSUES:
                sink.partial = True
            for problem in raw:
                if not sink.full and json_pointer([*problem.path]) in taken:
                    continue
                for issue in issues_from_problems([problem], document):
                    sink.add(issue)
            if model is SceneSpec and catalog is not None:
                for issue in issues_from_problems(catalog_problems(data, catalog), document):
                    sink.add(issue)
        return _finish_sink(None, sink, lines, source)
    if oversize:
        return _finish_sink(None, sink, lines, source)
    warnings = issues_from_problems(spec.spec_warnings(), document)
    if isinstance(spec, SceneSpec) and isinstance(data, Mapping):
        valid = _ValidScene(
            spec, data, lines, warnings, issues_from_problems(scatter_problems(spec), document)
        )
        if keep is not None:
            keep.append(valid)
        return _finish_scene(valid, sink, catalog, source)
    for issue in warnings:
        sink.add(issue)
    if isinstance(data, Mapping) and document == "run":
        found = surroundings_problems(data, catalog)
        for issue in issues_from_problems(found, document):
            sink.add(issue)
        if found:
            spec = None
    return _finish_sink(spec, sink, lines, source)


def parse_text(
    source: str | bytes, text_format: TextFormat, kind: DocumentKind | None = None
) -> ParsedText:
    """Read text into plain data without validating it. Raises :class:`SpecLoadError`."""
    if text_format == "yaml":
        return parse_yaml(source, document=kind or "")
    if text_format == "json":
        return parse_json(source, document=kind or "")
    raise ValueError(f"text_format must be 'yaml' or 'json'; got {text_format!r}")


def check_text(
    text: str | bytes,
    *,
    text_format: TextFormat = "yaml",
    kind: DocumentKind | None = None,
    source: str = "",
    catalog: MaterialCatalog | None = None,
) -> CheckResult:
    """Read and validate document text; never raises for a bad document.

    A valid scene is remembered by its text (:mod:`.scene_cache`): the same text is not
    validated again, and the result is the same, a new copy each time.
    """
    _check_kind(kind)
    limit = scene_cache.limit_bytes()
    if limit == 0 or kind not in (None, "scene"):
        return _read_and_check(text, text_format, kind, source, catalog)
    key = _scene_key(text, text_format)
    cache = scene_cache.SCENES
    with cache.working_on(key):
        found = cache.get(key)
        if found is None:
            keep: list[_ValidScene] = []
            marks: list[Marks] = []
            result = _read_and_check(text, text_format, kind, source, catalog, keep, marks)
            if keep:
                # Without the memory to keep it, the result is still the caller's.
                with contextlib.suppress(MemoryError):
                    cache.put(key, pickle.dumps(keep[0], pickle.HIGHEST_PROTOCOL), limit)
                    # Marks count characters of the text as read, which a BOM would shift.
                    if marks and isinstance(text, str):
                        remember_marks(text, marks[0])
            return result
    # Only bytes this process pickled from validated objects are ever unpickled here.
    valid = pickle.loads(found)  # noqa: S301
    return _finish_scene(valid, IssueSink(MAX_ISSUES), catalog, source)


def _scene_key(text: str | bytes, text_format: str) -> scene_cache.Key:
    limits = (serialization.MAX_DOCUMENT_BYTES, serialization.MAX_DEPTH, serialization.MAX_NODES)
    return scene_cache.text_key(text, text_format, limits)


def remember_marks(text: str, marks: Marks) -> None:
    """Keep where the entries of the scene ``text`` stand in it."""
    limit = scene_cache.limit_bytes()
    if limit:
        key = scene_cache.text_key(text, "marks", ())
        scene_cache.SCENES.put(key, pickle.dumps(marks, pickle.HIGHEST_PROTOCOL), limit)


@dataclass(frozen=True, slots=True)
class KnownScene:
    """A valid scene already read from a text: a copy of its own for each caller."""

    spec: SceneSpec
    data: Mapping[str, object]
    lines: Mapping[str, int]
    marks: Marks


def known_scene(text: str) -> KnownScene | None:
    """What is remembered of the YAML scene ``text``, if both its reading and its marks are."""
    if scene_cache.limit_bytes() == 0:
        return None
    found = scene_cache.SCENES.get(_scene_key(text, "yaml"))
    marks = scene_cache.SCENES.get(scene_cache.text_key(text, "marks", ()))
    if found is None or marks is None:
        return None
    # Only bytes this process pickled from validated objects are ever unpickled here.
    valid = pickle.loads(found)  # noqa: S301
    return KnownScene(valid.spec, valid.data, valid.lines, pickle.loads(marks))  # noqa: S301


def check_known_data(
    text: str, data: Mapping[str, object], lines: Mapping[str, int], marks: Marks
) -> SceneSpec | None:
    """Validate ``data`` as the scene that ``text`` says, which the caller has established,
    and remember it under that text. ``None``, and nothing kept, if it has any error."""
    limit = scene_cache.limit_bytes()
    if limit == 0 or check_structure(data, document="scene"):
        return None
    keep: list[_ValidScene] = []
    result = _check_read(data, "scene", lines, "", None, keep)
    if not keep or not result.ok:
        return None
    scene_cache.SCENES.put(
        _scene_key(text, "yaml"), pickle.dumps(keep[0], pickle.HIGHEST_PROTOCOL), limit
    )
    remember_marks(text, marks)
    return keep[0].spec


def _read_and_check(
    text: str | bytes,
    text_format: TextFormat,
    kind: DocumentKind | None,
    source: str,
    catalog: MaterialCatalog | None,
    keep: list[_ValidScene] | None = None,
    marks: list[Marks] | None = None,
) -> CheckResult:
    def composed(read: str, root: yaml.Node) -> None:
        found = entry_marks(read, root)
        if found is not None and marks is not None:
            marks.append(found)

    try:
        if text_format == "yaml" and marks is not None:
            parsed = parse_yaml(text, document=kind or "", composed=composed)
        else:
            parsed = parse_text(text, text_format, kind)
    except SpecLoadError as exc:
        return CheckResult(None, tuple(with_source(exc.issues, source)))
    return _check_read(parsed.data, kind, parsed.lines, source, catalog, keep)


def _raise_if_invalid(result: CheckResult) -> AnySpec:
    if not result.ok or result.spec is None:
        raise SpecValidationError(result.errors)
    return result.spec


def validate_data(data: object, kind: DocumentKind | None = None) -> AnySpec:
    """Validate plain data as a spec document, or raise :class:`SpecValidationError`."""
    return _raise_if_invalid(check_data(data, kind))


def load_text(
    text: str | bytes,
    *,
    text_format: TextFormat = "yaml",
    kind: DocumentKind | None = None,
    source: str = "",
) -> AnySpec:
    """Read and validate document text.

    Raises :class:`SpecLoadError` or :class:`SpecValidationError`.
    """
    _check_kind(kind)
    try:
        parsed = parse_text(text, text_format, kind)
    except SpecLoadError as exc:
        raise SpecLoadError(with_source(exc.issues, source)) from None
    return _raise_if_invalid(_check_read(parsed.data, kind, parsed.lines, source, None))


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
                f"spec files must end in .yaml, .yml or .json; got {path.name[:120]!r}",
                source=str(path),
            )
        ]
    )


def read_bounded(path: Path, document: str = "") -> bytes:
    """Read at most :data:`MAX_DOCUMENT_BYTES` + 1 bytes of a regular file.

    A missing file, a directory, a FIFO or a device raises :class:`SpecLoadError`.
    """
    try:
        return read_regular_file(path, MAX_DOCUMENT_BYTES + 1)
    except FileProblem as problem:
        raise SpecLoadError(
            [Issue(document, "", problem.code, problem.message, source=str(path))]
        ) from None


def check_file(
    path: Path, kind: DocumentKind | None = None, *, catalog: MaterialCatalog | None = None
) -> CheckResult:
    """Read and validate a ``.yaml``, ``.yml`` or ``.json`` spec file; never raises."""
    _check_kind(kind)
    try:
        text_format = format_for_path(path)
        data = read_bounded(path, kind or "")
    except SpecLoadError as exc:
        return CheckResult(None, exc.issues)
    return check_text(data, text_format=text_format, kind=kind, source=str(path), catalog=catalog)


def load_file(path: Path, kind: DocumentKind | None = None) -> AnySpec:
    """Read and validate a ``.yaml``, ``.yml`` or ``.json`` spec file, or raise."""
    _check_kind(kind)
    text_format = format_for_path(path)
    return load_text(
        read_bounded(path, kind or ""), text_format=text_format, kind=kind, source=str(path)
    )


def dump_text(spec: AnySpec, text_format: TextFormat = "yaml") -> str:
    """Write a spec in canonical YAML or JSON (see :mod:`.serialization`)."""
    plain = to_plain(spec)
    if text_format == "yaml":
        if isinstance(spec, SceneSpec) and scene_cache.limit_bytes():
            return dump_yaml_by_entry(
                plain,
                ("materials", "objects", "scatter"),
                scene_cache.written_entry,
                scene_cache.keep_entry,
            )
        return dump_yaml(plain)
    if text_format == "json":
        return dump_json(plain)
    raise ValueError(f"text_format must be 'yaml' or 'json'; got {text_format!r}")
