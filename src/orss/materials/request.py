"""The build request: a pack's selection, processing options, class rules and licence policy as
one JSON-serialisable pydantic model, for services that build packs from JSON (WP-1.8: HTTP API,
MCP server, web app).

``BuildRequest.model_validate(json)`` (or :func:`parse_build_request`, which also turns a pydantic
error into the package's) checks every field; a failure is an
:class:`~orss.errors.InvalidBuildRequestError` whose ``issues`` name each field path and say what
would be valid. :meth:`BuildRequest.to_arguments` converts to the internal dataclasses
(:class:`~orss.materials.Selection`, :class:`~orss.materials.ProcessingOptions`,
:class:`~orss.materials.ClassRule`, a :class:`~orss.materials.LicencePolicy`) that
:func:`orss.materials.build_pack` uses; those stay the internal form and the single place where a
value is checked in depth (the model repeats only the type, the vocabulary and the obvious
bounds, so that the JSON Schema says them).

The request does not hold the collection files or the grid: a service supplies those.
``licence_policy`` is a *name* (``"commercial_redistributable"`` or ``"any_stated"``); a custom
policy is built in Python with :class:`~orss.materials.LicencePolicy`.

:func:`build_request_json_schema` is the JSON Schema (draft 2020-12) in the style of
``orss schema export`` (``orss.services.specs.schema_export``), which writes it as
``material_pack_build_request.schema.json`` with the other schemas.
"""

from __future__ import annotations

import contextlib
import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Annotated, Any, Final, Literal

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    ValidationError,
    field_validator,
    model_validator,
)

from orss.errors import InvalidBuildRequestError, InvalidSelectionError
from orss.materials import _spec
from orss.materials.licence import ANY_STATED, COMMERCIAL_REDISTRIBUTABLE, LicencePolicy
from orss.materials.selection import (
    COLLECTION_ID,
    DEFAULT_GEOMETRIES,
    SELECTABLE_QUANTITIES,
    ClassRule,
    ProcessingOptions,
    RuleCriteria,
    Selection,
)
from orss.materials.tiers import SCALES
from orss.specs.base import field_title

__all__ = [
    "BUILD_REQUEST_KIND",
    "BUILD_REQUEST_SCHEMA_VERSION",
    "LICENCE_POLICIES",
    "BuildArguments",
    "BuildRequest",
    "ClassCriteriaRequest",
    "ClassRuleRequest",
    "ProcessingRequest",
    "SelectionRequest",
    "build_request_json_schema",
    "parse_build_request",
]

BUILD_REQUEST_SCHEMA_VERSION: Final = "1.0.0"
JSON_SCHEMA_DIALECT: Final = "https://json-schema.org/draft/2020-12/schema"
#: The document kind of the schema file ``material_pack_build_request.schema.json``.
BUILD_REQUEST_KIND: Final = "material_pack_build_request"
SCHEMA_ID: Final = (
    "https://github.com/null-jones/open-remote-sensing-simulator/schemas/"
    f"{BUILD_REQUEST_KIND}.schema.json"
)

#: The licence policies a request can name.
LICENCE_POLICIES: Final[Mapping[str, LicencePolicy]] = {
    COMMERCIAL_REDISTRIBUTABLE.name: COMMERCIAL_REDISTRIBUTABLE,
    ANY_STATED.name: ANY_STATED,
}


def _checker(vocabulary: frozenset[str], what: str) -> Callable[[str], str]:
    def check(value: str) -> str:
        if value not in vocabulary:
            raise ValueError(f"{what} must be one of {sorted(vocabulary)}, got {value!r}")
        return value

    return check


Geometry = Annotated[
    str,
    AfterValidator(_checker(_spec.GEOMETRIES, "a geometry")),
    Field(json_schema_extra={"enum": sorted(_spec.GEOMETRIES)}),
]
Category = Annotated[
    str,
    AfterValidator(_checker(_spec.MATERIAL_CATEGORIES, "a material category")),
    Field(json_schema_extra={"enum": sorted(_spec.MATERIAL_CATEGORIES)}),
]
Quantity = Annotated[
    str,
    AfterValidator(_checker(SELECTABLE_QUANTITIES, "quantity")),
    Field(json_schema_extra={"enum": sorted(SELECTABLE_QUANTITIES)}),
]


class _Model(BaseModel):
    """Frozen, unknown fields refused, NaN and infinity refused."""

    model_config = ConfigDict(
        extra="forbid", frozen=True, allow_inf_nan=False, field_title_generator=field_title
    )


class SelectionRequest(_Model):
    """Which spectra enter the pack (see :class:`orss.materials.Selection`)."""

    quantity: Quantity = Field(
        default="reflectance",
        description="Physical quantity of the spectra: a fraction from 0 to 1.",
    )
    geometries: list[Geometry] | None = Field(
        default=None,
        description="Allowed measurement geometries (OpenSpecLib vocabulary). null: the "
        f"default list {sorted(DEFAULT_GEOMETRIES)}; 'unknown' is excluded unless listed.",
    )
    coverage_nm: Annotated[list[float], Field(min_length=2, max_length=2)] | None = Field(
        default=None,
        description="[start_nm, stop_nm] that the first to last finite sample of every "
        "spectrum must cover (wavelengths in nanometres); null: no such requirement.",
    )
    categories: list[Category] | None = Field(
        default=None, description="Allowed material_category values; null: all."
    )
    name_patterns: list[str] | None = Field(
        default=None,
        description="Glob patterns (* ? [...]) matched case-insensitively against the whole "
        "material_name; a spectrum is kept if any matches; null: all.",
    )
    include_simulated: StrictBool = Field(
        default=False, description="Keep spectra flagged as simulated (modelled, not measured)."
    )
    assume_laboratory_geometry: StrictBool = Field(
        default=True,
        description="Admit measured laboratory spectra whose geometry is 'unknown' as "
        "reflectance factors, flagged geometry_assumed in the pack (a run can leave them out: "
        "include_geometry_assumed=false). Field, airborne and simulated spectra of unknown "
        "geometry stay excluded. No effect if 'unknown' is listed in geometries.",
    )

    def to_selection(self) -> Selection:
        """The internal :class:`~orss.materials.Selection`."""
        return Selection(
            quantity=self.quantity,
            geometries=(
                DEFAULT_GEOMETRIES if self.geometries is None else frozenset(self.geometries)
            ),
            coverage_nm=None
            if self.coverage_nm is None
            else (self.coverage_nm[0], self.coverage_nm[1]),
            categories=None if self.categories is None else frozenset(self.categories),
            name_patterns=None if self.name_patterns is None else tuple(self.name_patterns),
            include_simulated=self.include_simulated,
            assume_laboratory_geometry=self.assume_laboratory_geometry,
        )


_DEFAULT_PROCESSING: Final = ProcessingOptions()


class ProcessingRequest(_Model):
    """Thresholds of the processing rules (see :class:`orss.materials.ProcessingOptions`; the
    defaults are justified in docs/science/physics/materials.md section 4)."""

    max_gap_nm: float = Field(
        default=10.0,
        ge=0,
        description="Widest filled gap, nm (also the widest "
        "step of a source axis that is not a hole).",
    )
    max_fill_error: float = Field(
        default=0.0025, ge=0, description="Curvature guard of a fill, reflectance."
    )
    clip_tolerance: float = Field(
        default=0.02,
        ge=0,
        lt=0.5,
        description="Values within this of 0 or 1 "
        "are clipped and recorded; beyond it they are marked missing.",
    )
    max_out_of_range_fraction: float = Field(
        default=0.05,
        ge=0,
        le=1,
        description="Share of out-of-range samples above which a spectrum is excluded.",
    )
    noise_threshold: float = Field(
        default=0.002,
        gt=0,
        description="Noise level (reflectance) above which a 50 nm window is marked noisy.",
    )
    noise_max_step_nm: float = Field(
        default=2.0, gt=0, description="Largest sample step, nm, at which noise is estimated."
    )
    min_measured_fraction: float = Field(
        default=_DEFAULT_PROCESSING.min_measured_fraction,
        gt=0,
        le=1,
        description="Share of the pack range, by nanometres, that must be measured.",
    )
    required_ranges_nm: list[Annotated[list[float], Field(min_length=2, max_length=2)]] = Field(
        default_factory=list,
        description="[low_nm, high_nm] ranges that must be fully measured (nanometres).",
    )
    min_source_samples: int = Field(
        default=10, ge=2, description="Fewest valid source samples inside the pack range."
    )
    scale_median_limit: float = Field(
        default=1.5,
        gt=1,
        description="Median value above which a spectrum is refused as percent or scaled integers.",
    )
    sunlit_water_bands_nm: list[Annotated[list[float], Field(min_length=2, max_length=2)]] = Field(
        default_factory=lambda: [list(b) for b in _DEFAULT_PROCESSING.sunlit_water_bands_nm],
        description="[low_nm, high_nm] water-vapour bands marked missing in spectra measured "
        "under sunlight (a convention; see docs/science/physics/materials.md). [] turns the rule "
        "off.",
    )
    bridge_max_residual: float = Field(
        default=_DEFAULT_PROCESSING.bridge_max_residual,
        ge=0,
        description="Largest departure (reflectance) from a straight line for a run of samples "
        "to count as drawn in by the provider. 0 turns the rule off.",
    )
    bridge_min_width_nm: float = Field(
        default=_DEFAULT_PROCESSING.bridge_min_width_nm,
        ge=0,
        description="Narrowest straight run, nm, that counts as drawn in by the provider.",
    )
    noise_relative_threshold: float = Field(
        default=_DEFAULT_PROCESSING.noise_relative_threshold,
        ge=0,
        description="Noise must also exceed this fraction of the local reflectance for a window "
        "to be marked noisy.",
    )
    coarse_noise_lag_nm: float = Field(
        default=_DEFAULT_PROCESSING.coarse_noise_lag_nm,
        ge=0,
        description="Lag, nm, of the noise screen for coarse or resampled data. 0 turns it off.",
    )
    spike_sigma: float = Field(
        default=_DEFAULT_PROCESSING.spike_sigma,
        gt=0,
        description="Robust standard deviations by which an isolated sample must depart to be a "
        "spike.",
    )
    spike_min_amplitude: float = Field(
        default=_DEFAULT_PROCESSING.spike_min_amplitude,
        ge=0,
        description="Smallest departure (reflectance) of a spike.",
    )
    zero_pair_min_median: float = Field(
        default=_DEFAULT_PROCESSING.zero_pair_min_median,
        ge=0,
        description="Median of a spectrum's non-zero values above which two consecutive exact "
        "zeros are a zero run.",
    )

    def to_options(self) -> ProcessingOptions:
        """The internal :class:`~orss.materials.ProcessingOptions`."""
        return ProcessingOptions(
            **{
                **self.model_dump(),
                "required_ranges_nm": tuple((r[0], r[1]) for r in self.required_ranges_nm),
                "sunlit_water_bands_nm": tuple((r[0], r[1]) for r in self.sunlit_water_bands_nm),
            }
        )


Scale = Annotated[
    str,
    AfterValidator(_checker(frozenset(SCALES), "a measurement scale")),
    Field(json_schema_extra={"enum": sorted(SCALES)}),
]


class ClassCriteriaRequest(_Model):
    """The criteria of a class rule (see :class:`orss.materials.RuleCriteria`). A spectrum
    matches when **every** criterion that is set matches; a spectrum without the field a
    criterion tests does not match it. At least one criterion is required."""

    categories: list[Category] | None = Field(
        default=None, description="material_category values the rule matches."
    )
    name_patterns: list[str] | None = Field(
        default=None,
        description="Glob patterns (* ? [...]) on the whole material_name, case-insensitive; "
        "any may match. Use *text* for 'contains'.",
    )
    subcategories: list[str] | None = Field(
        default=None,
        description="material_subcategory values (exact, case-insensitive), for example "
        "'Road asphalt' (SLUM) or 'Paving Concrete' (ECOSTRESS).",
    )
    collections: list[str] | None = Field(
        default=None,
        description="Collection ids the rule matches: lower case, for example 'slum' or "
        "'usgs_splib07'.",
    )
    description_patterns: list[str] | None = Field(
        default=None,
        description="Glob patterns on the whole sample_description (free text of the sample, "
        "for example SLUM 'Status: Weathered' or ECOSTRESS 'weathered'), case-insensitive; "
        "use *Status: New* for 'contains'. A spectrum with no description does not match.",
    )
    full_name_patterns: list[str] | None = Field(
        default=None,
        description="Glob patterns on the whole name of the spectrum (not material_name): "
        "GHISA writes the sensor and growth stage there, 'Corn, critical stage (EO-1 Hyperion, "
        "...)'. Case-insensitive.",
    )
    extra: dict[str, list[str]] | None = Field(
        default=None,
        description="Collection-specific metadata (the row's extra object): a mapping of an "
        "extra key to glob patterns on that key's value as text; every key must be present "
        "and match one of its patterns. Example: {'aqueous_state': ['Submerged', 'Floating']} "
        "(MADLib), {'growth_stage': ['Harvest']} (GHISA). A missing key does not match.",
    )
    foreoptics: list[str] | None = Field(
        default=None,
        description="measurement_foreoptic values (exact, case-insensitive), for example "
        "'integrating sphere', 'leaf clip', 'contact probe'.",
    )
    scales: list[Scale] | None = Field(
        default=None,
        description="Measurement scales the pack records: sample (laboratory sample), canopy "
        "(field plot or image pixel) or unknown.",
    )

    @field_validator("collections")
    @classmethod
    def _collection_ids(cls, value: list[str] | None) -> list[str] | None:
        bad = [v for v in value or () if not COLLECTION_ID.fullmatch(v)]
        if bad:
            raise ValueError(
                f"{bad} are not collection ids; a collection id is lower case (a-z, 0-9, '_', "
                "'.', '-'), such as 'slum' or 'usgs_splib07'"
            )
        return value

    def _arguments(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for key in ("categories", "subcategories", "collections", "foreoptics", "scales"):
            value = getattr(self, key)
            if value is not None:
                out[key] = frozenset(value)
        for key in ("name_patterns", "description_patterns", "full_name_patterns"):
            value = getattr(self, key)
            if value is not None:
                out[key] = tuple(value)
        if self.extra is not None:
            out["extra"] = {key: tuple(patterns) for key, patterns in self.extra.items()}
        return out

    @model_validator(mode="after")
    def _needs_a_criterion(self) -> ClassCriteriaRequest:
        if not self._arguments():
            raise ValueError(
                "needs at least one criterion of categories, name_patterns, subcategories, "
                "collections, description_patterns, full_name_patterns, extra, foreoptics, "
                "scales"
            )
        return self

    def to_criteria(self) -> RuleCriteria:
        """The internal :class:`~orss.materials.RuleCriteria`."""
        return RuleCriteria(**self._arguments())


class ClassRuleRequest(ClassCriteriaRequest):
    """One rule assigning a material class (see :class:`orss.materials.ClassRule`): the criteria
    above, which must all match, and optionally ``unless``: criteria of the same kind that take
    a spectrum **out** of the rule when all of them match. At least one criterion outside
    ``unless`` is required."""

    class_name: str = Field(
        description="Class name: [A-Za-z0-9][A-Za-z0-9_.-]*, at most 128 characters."
    )
    unless: list[ClassCriteriaRequest] | None = Field(
        default=None,
        min_length=1,
        description="Spectra to leave out of this rule: a list of criteria blocks, ANY one of "
        "which leaves a spectrum out (it falls to the next rule); a block matches only when ALL "
        "its criteria do, so give alternatives as separate blocks. For dry HDPE that covers the "
        "whole field of view: rule {'extra': {'polymer_type': ['HDPE'], 'aqueous_state': "
        "['Dry']}, 'unless': [{'extra': {'aqueous_state': ['Submerged', 'Floating', 'Wet']}}, "
        "{'extra': {'pixel_coverage_percent': ['?', '??', '0.*']}}]} (HDPE of MADLib). A "
        "spectrum that lacks the field a criterion tests does not match that block.",
    )

    @field_validator("unless", mode="before")
    @classmethod
    def _unless_is_a_list(cls, value: object) -> object:
        if isinstance(value, Mapping | BaseModel):
            raise ValueError(
                "unless must be a list of criteria blocks, such as "
                "[{'scales': ['canopy']}]; got a single object (wrap it in a list)"
            )
        return value

    def to_rule(self) -> ClassRule:
        """The internal :class:`~orss.materials.ClassRule`."""
        return ClassRule(
            self.class_name,
            unless=None if self.unless is None else [b.to_criteria() for b in self.unless],
            **self._arguments(),
        )


@dataclass(frozen=True)
class BuildArguments:
    """A request in the internal form: the keyword arguments of ``build_pack``."""

    selection: Selection
    policy: LicencePolicy
    processing: ProcessingOptions
    class_rules: tuple[ClassRule, ...]
    created: str | None


class BuildRequest(_Model):
    """Everything :func:`orss.materials.build_pack` takes except the files and the grid."""

    schema_version: Literal["1.0.0"] = Field(
        BUILD_REQUEST_SCHEMA_VERSION, description="Version of this request format."
    )
    selection: SelectionRequest = Field(
        default_factory=lambda: SelectionRequest(), description="Which spectra enter the pack."
    )
    processing: ProcessingRequest = Field(
        default_factory=lambda: ProcessingRequest(),
        description="Thresholds of the processing rules.",
    )
    class_rules: list[ClassRuleRequest] = Field(
        default_factory=list,
        description="Ordered rules assigning material classes; the first match wins; a "
        "spectrum no rule matches takes its material_category as its class.",
    )
    licence_policy: Literal["commercial_redistributable", "any_stated"] = Field(
        default="commercial_redistributable",
        description="Licence policy by name: 'commercial_redistributable' admits licences "
        "that allow commercial redistribution; 'any_stated' admits every stated licence "
        "(research only: the pack is not redistributable).",
    )
    created: str | None = Field(
        default=None,
        description="RFC 3339 date-time to record in the pack; null: none (reproducible).",
    )

    def to_arguments(self) -> BuildArguments:
        """Convert to the internal dataclasses.

        Raises:
            InvalidBuildRequestError: a value the dataclasses refuse (their message names the
                field), with the section of the request in front.
        """
        parts: dict[str, Any] = {}
        for section, make in (
            ("selection", self.selection.to_selection),
            ("processing", self.processing.to_options),
        ):
            try:
                parts[section] = make()
            except InvalidSelectionError as exc:
                raise InvalidBuildRequestError(
                    f"{section}: {exc}", issues=(f"{section}: {exc}",)
                ) from exc
        rules: list[ClassRule] = []
        for index, rule in enumerate(self.class_rules):
            try:
                rules.append(rule.to_rule())
            except InvalidSelectionError as exc:
                where = f"class_rules[{index}]"
                raise InvalidBuildRequestError(
                    f"{where}: {exc}", issues=(f"{where}: {exc}",)
                ) from exc
        return BuildArguments(
            selection=parts["selection"],
            policy=LICENCE_POLICIES[self.licence_policy],
            processing=parts["processing"],
            class_rules=tuple(rules),
            created=self.created,
        )


def _path(location: tuple[int | str, ...]) -> str:
    out = ""
    for part in location:
        out += f"[{part}]" if isinstance(part, int) else (f".{part}" if out else str(part))
    return out or "(request)"


def _model_in(annotation: Any) -> type[BaseModel] | None:
    """The model class inside ``Model``, ``Model | None``, ``list[Model] | None`` and so on."""
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return annotation
    for arg in getattr(annotation, "__args__", ()):
        found = _model_in(arg)
        if found is not None:
            return found
    return None


def _valid_fields(model: type[BaseModel], location: tuple[int | str, ...]) -> list[str] | None:
    current: type[BaseModel] = model
    for part in location:
        if isinstance(part, int):
            continue
        field = current.model_fields.get(part)
        inner = None if field is None else _model_in(field.annotation)
        if inner is None:
            return None
        current = inner
    return list(current.model_fields)


def _issue(error: Any) -> str:
    location = tuple(error["loc"])
    path = _path(location)
    kind = error["type"]
    message = str(error["msg"])
    if kind == "extra_forbidden":
        valid = _valid_fields(BuildRequest, location[:-1])
        hint = f"; valid fields: {valid}" if valid else ""
        if location[:1] == ("class_rules",):
            hint += (
                "; for collection-specific metadata use extra, such as "
                "extra: {'aqueous_state': ['Dry']}"
            )
        return f"{path}: unknown field{hint}"
    if kind == "missing":
        return f"{path}: required field is missing"
    if message.startswith("Value error, "):
        message = message[len("Value error, ") :]
    return f"{path}: {message}"


def _no_repeated_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    keys = [key for key, _ in pairs]
    repeated = sorted({key for key in keys if keys.count(key) > 1})
    if repeated:
        raise InvalidBuildRequestError(
            f"invalid build request: the key {repeated} is given more than once in one object; "
            "give each key once (for extra, with all its patterns in one list)",
            issues=(f"(request): repeated keys {repeated}",),
        )
    return dict(pairs)


def parse_build_request(data: object) -> BuildRequest:
    """Validate a build request from JSON-like data (a mapping, a JSON string or bytes, or a
    :class:`BuildRequest`).

    Raises:
        InvalidBuildRequestError: it does not parse or a field is invalid; ``issues`` has one
            entry per problem, each starting with the field path.
    """
    if isinstance(data, BuildRequest):
        return data
    try:
        if isinstance(data, str | bytes):
            # JSON parsers keep the last of two equal keys without a word. A syntax error is
            # left to the model's own parser to report.
            with contextlib.suppress(json.JSONDecodeError):
                json.loads(data, object_pairs_hook=_no_repeated_keys)
            return BuildRequest.model_validate_json(data)
        if not isinstance(data, Mapping):
            raise InvalidBuildRequestError(
                f"a build request must be an object (a JSON mapping), got {type(data).__name__}",
                issues=("(request): must be an object",),
            )
        return BuildRequest.model_validate(dict(data))
    except ValidationError as exc:
        issues = tuple(_issue(e) for e in exc.errors(include_url=False))
        shown = "; ".join(issues[:8]) + (f"; and {len(issues) - 8} more" if len(issues) > 8 else "")
        raise InvalidBuildRequestError(f"invalid build request: {shown}", issues=issues) from None


def _add_titles(schema: dict[str, Any]) -> None:
    for definition in [schema, *schema.get("$defs", {}).values()]:
        for name, prop in definition.get("properties", {}).items():
            prop.setdefault("title", field_title(name))


def build_request_json_schema() -> dict[str, Any]:
    """The JSON Schema (draft 2020-12) of :class:`BuildRequest`, in validation mode, with a title
    for every property, the descriptions, enums, bounds and defaults."""
    schema = BuildRequest.model_json_schema(mode="validation")
    _add_titles(schema)
    return {"$schema": JSON_SCHEMA_DIALECT, "$id": SCHEMA_ID, **schema}


def render_build_request_schema() -> str:
    """:func:`build_request_json_schema` as deterministic text (two-space indent, final
    newline), as ``orss schema export`` writes its files."""
    return json.dumps(build_request_json_schema(), indent=2, ensure_ascii=False) + "\n"
