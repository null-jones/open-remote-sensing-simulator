"""WP-1.2b: validating any document under the size limit takes bounded time and memory.

These tests run the real entry points, :func:`check_text` and :func:`check_data`, on hostile
documents (the earlier bounded-work tests exercised only the parsers, which is how a 2.5 GB case
slipped through). Each case asserts the wall time, the peak memory (``tracemalloc``), the number
of issues and the size of the serialised issue list.

Bounds. Every limit below is at least 5 times what was measured on the development machine
(an Apple-silicon laptop, Python 3.12, libyaml present) and the measured value is stated next to
it, so a slow CI machine or coverage does not make the test flaky; they exist to catch a return
to gigabytes or minutes. Time and memory are measured in separate runs (tracing allocations
slows Python several fold).
"""

import copy
import importlib.util
import json
import time
import tracemalloc
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

import pytest
import yaml

from orss.scene.spec import models as scene_models
from orss.services.specs import documents, serialization
from orss.services.specs.documents import CheckResult, check_data, check_text
from orss.specs.codes import IssueCode
from orss.specs.issues import MAX_ISSUES, Issue


@pytest.fixture(autouse=True)
def _issues_always_serialise() -> None:
    """Override the folder's per-issue encoding check: it would distort the measurements."""


MAX_SERIALISED_BYTES = 2_500_000
"""Bound on the JSON of a whole issue list: 1000 issues of at most about 2.4 KB each."""
MAX_ISSUE_BYTES = 4_000
"""Bound on the JSON of one issue (message 1000 + path 1024 + value 120 + fields)."""

BASE_YAML = (
    "kind: scene\nschema_version: 0\n"
    "sun: {type: angles, solar_zenith_deg: 30, solar_azimuth_deg: 0}\nground: {material: x}\n"
)
MATERIAL = {"reflectance": {"type": "constant", "value": 0.1}}


def scene(materials: dict[str, Any] | None = None, objects: dict[str, Any] | None = None) -> Any:
    return {
        "kind": "scene",
        "schema_version": 0,
        "sun": {"type": "angles", "solar_zenith_deg": 30, "solar_azimuth_deg": 0},
        "ground": {"material": "x"},
        "materials": {"x": copy.deepcopy(MATERIAL)} if materials is None else materials,
        "objects": {} if objects is None else objects,
    }


def full_object(index: int, material: str) -> dict[str, Any]:
    """A valid object (apart from, perhaps, an unknown material)."""
    return {
        "geometry": {"type": "sphere", "radius_m": 1},
        "material": material,
        "semantic_class": "thing",
        "instance_id": index + 1,
    }


def as_json(data: Any) -> tuple[str, str]:
    return json.dumps(data), "json"


def yaml_scene(
    objects: str, materials: str = "  x: {reflectance: {type: constant, value: 0.1}}\n"
) -> tuple[str, str]:
    return BASE_YAML + "materials:\n" + materials + "objects:\n" + objects, "yaml"


# --------------------------------------------------------------------------- hostile documents


def blocker_long_material_keys() -> tuple[str, str]:
    """Reviewer blocker (a): 20 materials with 10 000-character keys, 4 000 unknown references."""
    materials = {"k" * 10_000 + str(i): MATERIAL for i in range(20)}
    return as_json(scene(materials, {f"o{i}": full_object(i, "x") for i in range(4000)}))


def blocker_long_object_key_json() -> tuple[str, str]:
    """Reviewer blocker (b): one object key of 400 000 characters with 2 000 unknown fields."""
    return as_json(scene(objects={"k" * 400_000: {f"u{i}": 1 for i in range(2000)}}))


def blocker_long_object_key_yaml() -> tuple[str, str]:
    """The same through YAML's explicit key syntax (``? key``), 100 000 characters."""
    fields = ", ".join(f"u{i}: 1" for i in range(2000))
    return yaml_scene(f"  ? {'k' * 100_000}\n  : {{{fields}}}\n")


def unknown_fields_18000_by_10() -> tuple[str, str]:
    """18 000 objects (more than the 5 000 allowed) each with 10 unknown fields (1.8 MB JSON)."""
    return as_json(scene(objects={f"o{i}": {f"u{j}": 1 for j in range(10)} for i in range(18000)}))


def bad_fields_45000_by_3_yaml() -> tuple[str, str]:
    """45 000 objects, each with an unknown field and a bad instance id (2.3 MB of YAML)."""
    return yaml_scene(
        "".join(f"  o{i}: {{material: x, bogus: 1, instance_id: -1}}\n" for i in range(45000))
    )


def unknown_materials_40000_yaml() -> tuple[str, str]:
    """40 000 objects each referring to a different unknown material (1.4 MB)."""
    return yaml_scene("".join(f"  o{i}: {{material: unknown{i}}}\n" for i in range(40000)))


def many_unknown_field_names() -> tuple[str, str]:
    """One mapping with 60 000 distinct unknown field names."""
    data = scene()
    data.update({f"unknown_field_{i}": i for i in range(60_000)})
    return as_json(data)


def many_unknown_references() -> tuple[str, str]:
    """The most objects allowed (5 000), each referring to its own unknown material."""
    return as_json(scene(objects={f"o{i}": full_object(i, f"unknown{i}") for i in range(5000)}))


def objects_at_limit_all_invalid() -> tuple[str, str]:
    """5 000 objects, the most allowed, with every field of every object invalid."""
    bad = {"geometry": {"type": "cube"}, "material": 1, "semantic_class": "BAD", "instance_id": 0}
    return as_json(scene(objects={f"o{i}": bad for i in range(5000)}))


def materials_at_limit_all_invalid() -> tuple[str, str]:
    """1 000 materials, the most allowed, each invalid."""
    return as_json(
        scene(
            materials={
                f"m{i}": {"reflectance": {"type": "constant", "value": 7}} for i in range(1000)
            }
        )
    )


def bands_at_limit_all_invalid() -> tuple[str, str]:
    """4 096 listed bands, the most allowed, each invalid and sharing one id."""
    items = [{"id": "Bad", "center_nm": -1, "fwhm_nm": 0} for _ in range(4096)]
    return as_json(
        {
            "kind": "sensor",
            "schema_version": 0,
            "bands": {"type": "list", "items": items},
            "camera": {"type": "gsd", "gsd_m": 1, "swath_m": 10},
            "platform": {"altitude_m": 100},
        }
    )


def spectrum_at_limit_all_invalid() -> tuple[str, str]:
    """A tabulated spectrum with 10 000 wavelengths, all of the wrong type."""
    spectrum = {"type": "tabulated", "wavelength_nm": ["x"] * 10_000, "values": ["y"] * 10_000}
    return as_json(scene(materials={"x": {"reflectance": spectrum}}))


def many_distinct_bad_values_yaml() -> tuple[str, str]:
    """20 000 objects over the limit in YAML written compactly (the pre-check removes them)."""
    return yaml_scene("".join(f"  o{i}: {{material: x}}\n" for i in range(20000)))


@dataclass(frozen=True)
class Bound:
    """The limits for one case, with what was measured."""

    seconds: float
    megabytes: float
    note: str


CASES: list[Any] = [
    pytest.param(
        blocker_long_material_keys,
        Bound(2.0, 150, "0.10 s, 8 MB"),
        id="blocker-a-long-material-keys",
        marks=pytest.mark.exhaustive,
    ),
    pytest.param(
        blocker_long_object_key_json, Bound(2.0, 150, "0.04 s, 3 MB"), id="blocker-b-long-key-json"
    ),
    pytest.param(
        blocker_long_object_key_yaml, Bound(2.0, 150, "0.05 s, 3 MB"), id="blocker-b-long-key-yaml"
    ),
    pytest.param(
        unknown_fields_18000_by_10,
        Bound(5.0, 100, "0.22 s, 9 MB"),
        id="unknown-fields-18000x10",
        marks=pytest.mark.exhaustive,
    ),
    pytest.param(
        many_unknown_field_names,
        Bound(5.0, 250, "0.24 s, 44 MB"),
        id="many-unknown-field-names",
        marks=pytest.mark.exhaustive,
    ),
    pytest.param(
        many_unknown_references,
        Bound(5.0, 100, "0.13 s, 12 MB"),
        id="many-unknown-references",
        marks=pytest.mark.exhaustive,
    ),
    pytest.param(
        objects_at_limit_all_invalid,
        Bound(5.0, 150, "0.14 s, 23 MB"),
        id="objects-at-limit-invalid",
        marks=pytest.mark.exhaustive,
    ),
    pytest.param(
        materials_at_limit_all_invalid,
        Bound(5.0, 100, "0.04 s, 2 MB"),
        id="materials-at-limit-invalid",
    ),
    pytest.param(
        bands_at_limit_all_invalid,
        Bound(5.0, 100, "0.07 s, 15 MB"),
        id="bands-at-limit-invalid",
        marks=pytest.mark.exhaustive,
    ),
    pytest.param(
        spectrum_at_limit_all_invalid,
        Bound(5.0, 100, "0.08 s, 14 MB"),
        id="spectrum-at-limit-invalid",
        marks=pytest.mark.exhaustive,
    ),
    pytest.param(
        many_distinct_bad_values_yaml,
        Bound(10.0, 250, "0.42 s, 37 MB"),
        id="objects-over-limit-yaml",
        marks=pytest.mark.exhaustive,
    ),
    pytest.param(
        bad_fields_45000_by_3_yaml,
        Bound(15.0, 800, "2.06 s, 159 MB"),
        id="bad-fields-45000x3-yaml",
        marks=pytest.mark.slow,
    ),
    pytest.param(
        unknown_materials_40000_yaml,
        Bound(10.0, 500, "0.63 s, 76 MB"),
        id="unknown-materials-40000-yaml",
        marks=pytest.mark.slow,
    ),
]


def measure(function: Callable[[], CheckResult]) -> tuple[float, float, CheckResult]:
    """Wall seconds, peak megabytes (separate run) and the result."""
    start = time.perf_counter()
    result = function()
    seconds = time.perf_counter() - start
    tracemalloc.start()
    try:
        function()
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return seconds, peak / 1e6, result


def assert_bounded_issues(result: CheckResult) -> None:
    """No more than MAX_ISSUES issues, each small, and the whole list within the stated bound."""
    assert len(result.issues) <= MAX_ISSUES
    sizes = [len(json.dumps(issue.to_dict())) for issue in result.issues]
    assert max(sizes, default=0) <= MAX_ISSUE_BYTES
    assert sum(sizes) <= MAX_SERIALISED_BYTES


@pytest.mark.parametrize(("build", "bound"), CASES)
def test_check_text_is_bounded_in_time_memory_and_issue_size(
    build: Callable[[], tuple[str, str]], bound: Bound
) -> None:
    """WP-1.2b: check_text on a hostile document is bounded in time, memory and issue size."""
    text, text_format = build()
    assert len(text.encode()) <= serialization.MAX_DOCUMENT_BYTES
    seconds, megabytes, result = measure(lambda: check_text(text, text_format=text_format))
    assert not result.ok
    assert seconds < bound.seconds, f"{seconds:.2f} s (measured before: {bound.note})"
    assert megabytes < bound.megabytes, f"{megabytes:.0f} MB (measured before: {bound.note})"
    assert_bounded_issues(result)


JSON_CASES = [case for case in CASES if "yaml" not in case.id]


@pytest.mark.parametrize(("build", "bound"), JSON_CASES)
def test_check_data_is_bounded_for_python_data(
    build: Callable[[], tuple[str, str]], bound: Bound
) -> None:
    """WP-1.2b: check_data (the Python-data path, with its structure check) is bounded too."""
    text, _ = build()
    data = json.loads(text)
    seconds, megabytes, result = measure(lambda: check_data(data))
    assert not result.ok
    assert seconds < bound.seconds, f"{seconds:.2f} s (measured before: {bound.note})"
    assert megabytes < bound.megabytes, f"{megabytes:.0f} MB (measured before: {bound.note})"
    assert_bounded_issues(result)


def test_blocker_documents_report_what_is_wrong() -> None:
    """WP-1.2b: the blocker documents are refused for the right reasons, with short paths."""
    text, fmt = blocker_long_material_keys()
    result = check_text(text, text_format=fmt)
    assert {i.code for i in result.issues} >= {IssueCode.UNKNOWN_REFERENCE, IssueCode.INVALID_ID}
    unknown = [i for i in result.issues if i.code is IssueCode.UNKNOWN_REFERENCE]
    assert unknown
    assert all(len(i.message) <= 1000 for i in unknown)
    assert any("defined materials are" in i.message for i in unknown)
    text, fmt = blocker_long_object_key_json()
    result = check_text(text, text_format=fmt)
    assert result.issues[-1].code is IssueCode.TOO_MANY_ISSUES
    assert all(len(i.path) <= 200 for i in result.issues)
    assert any("400000 chars" in i.path for i in result.issues)


def test_over_long_collections_are_reported_and_not_validated() -> None:
    """WP-1.2b: 18 000 objects give one wrong_length issue, not 180 000 field issues."""
    text, fmt = unknown_fields_18000_by_10()
    result = check_text(text, text_format=fmt)
    assert [(i.path, i.code, i.value) for i in result.issues] == [
        ("/objects", IssueCode.WRONG_LENGTH, 18000)
    ]
    text, fmt = unknown_materials_40000_yaml()
    result = check_text(text, text_format=fmt)
    assert [(i.path, i.code) for i in result.issues] == [("/objects", IssueCode.WRONG_LENGTH)]
    assert result.issues[0].line == 7  # the line of the "objects" key


def test_other_problems_are_still_reported_beside_an_over_long_collection() -> None:
    """WP-1.2b: removing an over-long collection hides nothing else, and no false 'required'."""
    data = scene(objects={f"o{i}": {} for i in range(5001)})
    data["sun"]["solar_zenith_deg"] = 123
    data["materials"] = {f"m{i}": MATERIAL for i in range(1001)}
    result = check_data(data)
    assert sorted((i.path, i.code.value) for i in result.issues) == [
        ("/materials", "wrong_length"),
        ("/objects", "wrong_length"),
        ("/sun/solar_zenith_deg", "out_of_range"),
    ]


# --------------------------------------------------------------------------- every level


def test_built_documents_do_not_share_the_material_constant() -> None:
    """WP-0.5 item 1: tests add huge keys to built documents, so a build must copy ``MATERIAL``.

    When it did not, later tests in the same process failed, depending on test order.
    """
    for data in (scene(), full_scene_doc()):
        data["materials"]["x"]["extra"] = 1
        assert "extra" not in MATERIAL


def sensor_doc() -> dict[str, Any]:
    return {
        "kind": "sensor",
        "schema_version": 0,
        "metadata": {"name": "n", "description": "d", "references": ["r"]},
        "bands": {
            "type": "list",
            "shape": {"type": "gaussian"},
            "items": [
                {
                    "id": "a",
                    "center_nm": 500,
                    "fwhm_nm": 20,
                    "name": "A",
                    "shape": {"type": "super_gaussian", "order": 8},
                }
            ],
        },
        "camera": {"type": "gsd", "gsd_m": 1, "swath_m": 10},
        "platform": {"altitude_m": 100},
        "detector": {"bit_depth": 12},
        "optics": {"transmission": 0.9},
    }


def full_scene_doc() -> dict[str, Any]:
    data = scene(
        {
            "x": copy.deepcopy(MATERIAL),
            "t": {
                "reflectance": {
                    "type": "tabulated",
                    "wavelength_nm": [400, 900],
                    "values": [0.1, 0.2],
                }
            },
            "l": {"reflectance": {"type": "library", "spectrum_ids": ["lib:a"]}},
        },
        {
            "o": {
                "geometry": {"type": "mesh", "path": "m.obj"},
                "transform": {"scale": [1, 1, 1]},
                "material": "x",
                "semantic_class": "c",
                "instance_id": 1,
            }
        },
    )
    data["metadata"] = {"name": "n", "description": "d", "references": ["r"]}
    data["origin"] = {"latitude_deg": 1, "longitude_deg": 2}
    return data


BASE_DOCUMENTS: dict[str, Callable[[], dict[str, Any]]] = {
    "scene": full_scene_doc,
    "sensor": sensor_doc,
    "atmosphere": lambda: {
        "kind": "atmosphere",
        "schema_version": 0,
        "metadata": {"name": "n"},
        "model": {"type": "standard_profile", "profile": "tropical"},
    },
    "run": lambda: {
        "kind": "run",
        "schema_version": 0,
        "metadata": {"name": "n"},
        "scene": {"path": "s.yaml"},
        "sensor": {"preset": "x"},
        "atmosphere": {"path": "a.yaml"},
        "spectral_grid": {"start_nm": 400, "stop_nm": 900, "step_nm": 1},
        "seed": 1,
    },
}


def containers(node: Any, path: tuple[Any, ...] = ()) -> Iterator[tuple[tuple[Any, ...], Any]]:
    """Every mapping in a document with its path."""
    if isinstance(node, dict):
        yield path, node
        for key, value in node.items():
            yield from containers(value, (*path, key))
    elif isinstance(node, list):
        for index, value in enumerate(node):
            yield from containers(value, (*path, index))


def long_key_cases() -> list[Any]:
    cases = []
    for kind, build in BASE_DOCUMENTS.items():
        for path, _ in containers(build()):
            cases.append(pytest.param(kind, path, id=f"{kind}:/{'/'.join(map(str, path))}"))
    return cases


@pytest.mark.parametrize(("kind", "path"), long_key_cases())
def test_a_very_long_key_at_every_nesting_level(kind: str, path: tuple[Any, ...]) -> None:
    """WP-1.2b: a 300 000-character unknown key at any level of any document kind is bounded."""
    data = BASE_DOCUMENTS[kind]()
    node: Any = data
    for part in path:
        node = node[part]
    node["k" * 300_000] = 1
    text = json.dumps(data)
    seconds, megabytes, result = measure(lambda: check_text(text, text_format="json", kind=kind))
    # Measured at most 0.03 s and 1 MB at every level of every kind.
    assert seconds < 2.0
    assert megabytes < 100
    assert any(i.code is IssueCode.UNKNOWN_FIELD for i in result.issues) or any(
        i.code is IssueCode.INVALID_ID for i in result.issues
    )
    assert_bounded_issues(result)


def long_key_names_cases() -> list[Any]:
    return [
        pytest.param("scene", ("materials",), id="material-name"),
        pytest.param("scene", ("objects",), id="object-name"),
    ]


@pytest.mark.parametrize(("kind", "path"), long_key_names_cases())
def test_a_very_long_name_in_an_id_keyed_table(kind: str, path: tuple[str, ...]) -> None:
    """WP-1.2b: a 300 000-character id in the materials or objects table gives short issues."""
    data = full_scene_doc()
    data[path[0]]["k" * 300_000] = copy.deepcopy(next(iter(data[path[0]].values())))
    result = check_text(json.dumps(data), text_format="json", kind=kind)
    assert [i.code for i in result.issues if i.code is IssueCode.INVALID_ID]
    assert_bounded_issues(result)
    assert all(len(i.path) < 200 for i in result.issues)


def longify(node: Any, long: str) -> Any:
    """``node`` with every string replaced by ``long``, except ``kind`` and ``type`` values."""
    if isinstance(node, dict):
        return {k: (v if k in ("kind", "type") else longify(v, long)) for k, v in node.items()}
    if isinstance(node, list):
        return [longify(v, long) for v in node]
    return long if isinstance(node, str) else node


@pytest.mark.parametrize("kind", list(BASE_DOCUMENTS))
def test_a_very_long_string_in_every_text_field(kind: Any) -> None:
    """WP-1.2b: 100 000-character values in every string field give bounded issues, quickly."""
    text = json.dumps(longify(BASE_DOCUMENTS[kind](), "s" * 100_000))
    seconds, megabytes, result = measure(lambda: check_text(text, text_format="json", kind=kind))
    # Measured at most 0.04 s and 1.4 MB.
    assert seconds < 2.0
    assert megabytes < 100
    assert not result.ok
    assert_bounded_issues(result)


# --------------------------------------------------------------------------- pure-Python YAML


@pytest.fixture
def pure_python_yaml(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Make ``check_text`` read YAML with PyYAML's pure-Python parser (libyaml absent).

    Reuses the way the existing parity test selects it: execute a fresh copy of the
    serialisation module with ``CSafeLoader`` removed, and route the document reader to it.
    """
    if not hasattr(yaml, "CSafeLoader"):  # pragma: no cover - libyaml is normally present
        pytest.skip("libyaml is not available, so the pure-Python parser is already in use")
    with monkeypatch.context() as patch:
        patch.delattr(yaml, "CSafeLoader")
        spec = importlib.util.spec_from_file_location(
            "_orss_pure_serialization_work", serialization.__file__
        )
        assert spec is not None
        assert spec.loader is not None
        pure = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(pure)
    assert pure._CoreLoader.__mro__[1] is yaml.SafeLoader
    monkeypatch.setattr(documents, "parse_yaml", pure.parse_yaml)
    return pure


def test_pure_python_yaml_long_explicit_key_is_bounded(pure_python_yaml: Any) -> None:
    """WP-1.2b: with the pure-Python YAML parser the 100 000-character key case stays bounded."""
    text, fmt = blocker_long_object_key_yaml()
    seconds, megabytes, result = measure(lambda: check_text(text, text_format=fmt))
    # Measured 0.24 s and 3 MB (the pure-Python parser is several times slower than libyaml).
    assert seconds < 5.0
    assert megabytes < 50
    assert result.issues[-1].code is IssueCode.TOO_MANY_ISSUES
    assert_bounded_issues(result)


@pytest.mark.exhaustive
def test_pure_python_yaml_over_long_collection_is_bounded(pure_python_yaml: Any) -> None:
    """WP-1.2b: with the pure-Python parser 6 000 objects give one wrong_length issue."""
    text, fmt = yaml_scene("".join(f"  o{i}: {{material: unknown{i}}}\n" for i in range(6000)))
    seconds, megabytes, result = measure(lambda: check_text(text, text_format=fmt))
    # Measured 1.2 s and 17 MB.
    assert seconds < 10.0
    assert megabytes < 100
    assert [(i.path, i.code) for i in result.issues] == [("/objects", IssueCode.WRONG_LENGTH)]


def test_pure_python_fixture_really_uses_the_pure_parser(pure_python_yaml: Any) -> None:
    """WP-1.2b: the fixture routes check_text to a parser built on the pure-Python loader."""
    assert documents.parse_yaml is pure_python_yaml.parse_yaml
    assert documents.parse_yaml is not serialization.parse_yaml
    assert check_text("kind: [", text_format="yaml").issues[0].code is IssueCode.SYNTAX_ERROR


# --------------------------------------------------------------------------- suggestion work


def count_close_matches(monkeypatch: pytest.MonkeyPatch) -> dict[str, int]:
    """Count calls of difflib.get_close_matches (one patch: both modules share difflib)."""
    calls = {"n": 0}
    original = scene_models.difflib.get_close_matches

    def counted(*args: Any, **kwargs: Any) -> Any:
        calls["n"] += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(scene_models.difflib, "get_close_matches", counted)
    return calls


def test_material_suggestion_work_is_capped(monkeypatch: pytest.MonkeyPatch) -> None:
    """WP-1.2b: 5 000 distinct unknown materials cost at most MAX_SUGGESTIONS matching runs."""
    calls = count_close_matches(monkeypatch)
    data = scene(objects={f"o{i}": full_object(i, f"unknown{i}") for i in range(5000)})
    result = check_data(data)
    # The validator and the tolerant re-check each have their own cap, so allow two of them
    # (measured 50 to 52); one run per name would be 5 000.
    assert 0 < calls["n"] <= 2 * scene_models.MAX_SUGGESTIONS
    assert len(result.issues) == MAX_ISSUES


def test_field_suggestion_work_is_capped_by_the_issue_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    """WP-1.2b: 60 000 distinct unknown field names cost at most MAX_ISSUES matching runs."""
    calls = count_close_matches(monkeypatch)
    text, fmt = many_unknown_field_names()
    start = time.perf_counter()
    check_text(text, text_format=fmt)
    assert time.perf_counter() - start < 5.0  # measured 0.25 s
    assert 0 < calls["n"] <= MAX_ISSUES


def test_issue_type_is_a_dataclass_of_bounded_fields() -> None:
    """WP-1.2b: a directly built Issue is bounded even if its creator forgot to shorten."""
    issue = Issue("scene", "/" + "p" * 10_000, IssueCode.REQUIRED, "m" * 10_000, "v" * 10_000)
    assert len(json.dumps(issue.to_dict())) < MAX_ISSUE_BYTES
