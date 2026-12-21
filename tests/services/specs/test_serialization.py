"""Safe YAML and JSON reading and canonical dumping (WP-1.2 AC7).

Covers the YAML 1.2 core schema (no implicit-type surprises), the hostile inputs the loaders
must refuse with a specific code (anchors and aliases, tags, duplicate keys, depth, size,
huge integers), and canonical output (no anchors, quoting of type-ambiguous strings).
"""

import contextlib
import json

import pytest

from orss.errors import SpecLoadError
from orss.services.specs import serialization
from orss.services.specs.serialization import (
    MAX_DEPTH,
    MAX_DOCUMENT_BYTES,
    MAX_INT_DIGITS,
    MAX_NODES,
    check_structure,
    dump_json,
    dump_yaml,
    parse_json,
    parse_yaml,
)
from orss.specs.codes import IssueCode


def load_error(text: str | bytes, fmt: str = "yaml") -> tuple[str, IssueCode, int | None]:
    with pytest.raises(SpecLoadError) as caught:
        (parse_yaml if fmt == "yaml" else parse_json)(text)
    (issue,) = caught.value.issues
    return issue.path, issue.code, issue.line


# --------------------------------------------------------------------------- YAML core schema


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("no", "no"),
        ("yes", "yes"),
        ("on", "on"),
        ("off", "off"),
        ("y", "y"),
        ("NO", "NO"),
        ("true", True),
        ("False", False),
        ("TRUE", True),
        ("null", None),
        ("~", None),
        ("", None),
        ("1e3", 1000.0),
        ("1E-3", 0.001),
        ("-1.5e+2", -150.0),
        ("1.0e+17", 1e17),
        (".5", 0.5),
        ("5.", 5.0),
        ("012", 12),
        ("+7", 7),
        ("-0", 0),
        ("0x1F", "0x1F"),
        ("0o17", "0o17"),
        ("1_000", "1_000"),
        ("1:30", "1:30"),
        ("2024-06-21", "2024-06-21"),
        ("2024-06-21T10:30:00Z", "2024-06-21T10:30:00Z"),
        (".inf", float("inf")),
        ("-.Inf", float("-inf")),
        ("+.INF", float("inf")),
        ('"1e3"', "1e3"),
        ("'true'", "true"),
        ("!!str 12", "12"),
        ("<<", "<<"),
    ],
)
def test_yaml_core_schema_scalars(text: str, expected: object) -> None:
    """WP-1.2 AC7: YAML 1.2 core types only; no YAML 1.1 booleans, octals or timestamps."""
    data = parse_yaml(f"v: {text}\n").data
    assert isinstance(data, dict)
    value = data["v"]
    assert value == expected
    assert type(value) is type(expected)


def test_yaml_nan_reads_as_float_nan() -> None:
    """WP-1.2: .nan is read as a float so that the model reports not_finite at its path."""
    data = parse_yaml("v: .nan\n").data
    assert isinstance(data, dict)
    assert data["v"] != data["v"]


def test_keys_are_literal_text() -> None:
    """WP-1.2: keys are always strings, exactly as written (null, true and 1 included)."""
    data = parse_yaml("null: 1\ntrue: 2\n1: 3\n~: 4\n").data
    assert data == {"null": 1, "true": 2, "1": 3, "~": 4}


def test_merge_key_is_not_special() -> None:
    """WP-1.2: '<<' merge keys are plain keys (then rejected by the models as unknown fields)."""
    assert parse_yaml("<<: {a: 1}\nb: 2\n").data == {"<<": {"a": 1}, "b": 2}


def test_yaml_lines_recorded_for_paths() -> None:
    """WP-1.2: each path's source line is kept so issues can point at it."""
    parsed = parse_yaml("a:\n  b:\n    - 1\n    - {c: 2}\n")
    assert parsed.lines["/a"] == 1
    assert parsed.lines["/a/b"] == 2
    assert parsed.lines["/a/b/1"] == 4
    assert parsed.lines["/a/b/1/c"] == 4


def test_bom_and_bytes_are_accepted() -> None:
    """WP-1.2: UTF-8 bytes with or without a BOM are read."""
    assert parse_yaml("\ufeffa: 1\n".encode()).data == {"a": 1}
    assert parse_json(b'\xef\xbb\xbf{"a": 1}').data == {"a": 1}


# --------------------------------------------------------------------------- hostile YAML


@pytest.mark.parametrize(
    ("text", "code", "line"),
    [
        ("a: &x 1\nb: *x\n", IssueCode.ALIAS_NOT_ALLOWED, 1),
        ("a: &x [1, 2]\n", IssueCode.ALIAS_NOT_ALLOWED, 1),
        ("a: 1\nb: *x\n", IssueCode.ALIAS_NOT_ALLOWED, 2),
        ("a: !!python/object/apply:os.system ['echo hi']\n", IssueCode.TAG_NOT_ALLOWED, 1),
        ("a: !!binary aGVsbG8=\n", IssueCode.TAG_NOT_ALLOWED, 1),
        ("a: !!timestamp 2024-01-01\n", IssueCode.TAG_NOT_ALLOWED, 1),
        ("a: !!set {x, y}\n", IssueCode.TAG_NOT_ALLOWED, 1),
        ("a: !!int '0x10'\n", IssueCode.TAG_NOT_ALLOWED, 1),
        ("a: !custom 1\n", IssueCode.TAG_NOT_ALLOWED, 1),
        ("a: ! 1\n", IssueCode.TAG_NOT_ALLOWED, 1),
        ("a: !!str [1]\n", IssueCode.TAG_NOT_ALLOWED, 1),
        ("a: [1, 2\n", IssueCode.SYNTAX_ERROR, 2),
        ("a: b: c\n", IssueCode.SYNTAX_ERROR, 1),
        ("a: 1\n---\nb: 2\n", IssueCode.NOT_A_DOCUMENT, 2),
        ("", IssueCode.NOT_A_DOCUMENT, None),
        ("# only a comment\n", IssueCode.NOT_A_DOCUMENT, None),
        ("? [1, 2]\n: x\n", IssueCode.INVALID_KEY, 1),
        ("? {a: 1}\n: x\n", IssueCode.INVALID_KEY, 1),
        ("\t- a\n", IssueCode.SYNTAX_ERROR, 1),
    ],
)
def test_hostile_yaml_rejected(text: str, code: IssueCode, line: int | None) -> None:
    """WP-1.2: anchors, aliases, tags, bad syntax, many documents and complex keys are refused."""
    assert load_error(text)[1:] == (code, line)


def test_duplicate_yaml_key_names_both_lines() -> None:
    """WP-1.2: a duplicate key is an error that names its path and both occurrences."""
    text = "materials:\n  grass: 1\n  soil: 2\n  grass: 3\n"
    with pytest.raises(SpecLoadError) as caught:
        parse_yaml(text)
    (issue,) = caught.value.issues
    assert (issue.path, issue.code, issue.line) == ("/materials/grass", IssueCode.DUPLICATE_KEY, 4)
    assert "lines 2 and 4" in issue.message


def test_duplicate_yaml_key_pointer_escaping() -> None:
    """WP-1.2: a duplicate under a key with '/' or '~' gets an escaped pointer."""
    assert load_error("x/y:\n  k~: 1\n  k~: 2\n")[:2] == ("/x~1y/k~0", IssueCode.DUPLICATE_KEY)


def test_duplicate_yaml_key_in_flow_mapping() -> None:
    """WP-1.2: duplicates in flow mappings are caught too."""
    assert load_error("a: {x: 1, x: 2}\n")[:2] == ("/a/x", IssueCode.DUPLICATE_KEY)


def test_yaml_depth_limit_is_exact() -> None:
    """WP-1.2: nesting up to MAX_DEPTH is accepted; one more level is too_deep."""
    ok = "[" * (MAX_DEPTH - 1) + "1" + "]" * (MAX_DEPTH - 1)
    parse_yaml(f"a: {ok}\n")
    deep = "[" * MAX_DEPTH + "1" + "]" * MAX_DEPTH
    assert load_error(f"a: {deep}\n")[1] == IssueCode.TOO_DEEP


def test_yaml_very_deep_nesting_does_not_recurse() -> None:
    """WP-1.2: 100 000 levels fail fast with too_deep, not RecursionError."""
    assert load_error("[" * 100_000)[1] == IssueCode.TOO_DEEP
    block = "".join("  " * i + "a:\n" for i in range(200))
    assert load_error(block)[1] == IssueCode.TOO_DEEP


def test_size_limit_is_exact(monkeypatch: pytest.MonkeyPatch) -> None:
    """WP-1.2: documents above MAX_DOCUMENT_BYTES are refused before parsing."""
    monkeypatch.setattr(serialization, "MAX_DOCUMENT_BYTES", 20)
    parse_yaml("a: 12345678901234\n")  # 18 bytes
    assert load_error("a: 1234567890123456789\n")[1] == IssueCode.TOO_LARGE
    assert load_error("{" + '"a": 1' + "}" * 20, "json")[1] == IssueCode.TOO_LARGE
    assert (
        load_error("a: '\u00e9\u00e9\u00e9\u00e9\u00e9\u00e9\u00e9\u00e9'\n")[1]
        == IssueCode.TOO_LARGE
    )


def test_default_size_limit_is_exact() -> None:
    """WP-1.2: a document of exactly 4 MiB is read; one byte more is too_large."""
    assert MAX_DOCUMENT_BYTES == 4 * 1024 * 1024
    exact = "a: '" + "x" * (MAX_DOCUMENT_BYTES - 6) + "'\n"
    assert len(exact.encode()) == MAX_DOCUMENT_BYTES
    data = parse_yaml(exact).data
    assert isinstance(data, dict)
    assert len(data["a"]) == MAX_DOCUMENT_BYTES - 6
    exact_json = '{"a": "' + "x" * (MAX_DOCUMENT_BYTES - 9) + '"}'
    assert len(exact_json) == MAX_DOCUMENT_BYTES
    parse_json(exact_json)
    assert load_error(exact + " ")[1] == IssueCode.TOO_LARGE
    assert load_error(exact_json + " ", "json")[1] == IssueCode.TOO_LARGE


def test_literal_31_digit_integer_rejected() -> None:
    """WP-1.2: 30 digits are read; the 31-digit literal 1000000000000000000000000000000 is not."""
    assert parse_yaml("a: 999999999999999999999999999999\n").data == {"a": 10**30 - 1}
    assert load_error("a: 1000000000000000000000000000000\n")[1] == IssueCode.NUMBER_TOO_LONG
    assert (
        load_error('{"a": 1000000000000000000000000000000}', "json")[1] == IssueCode.NUMBER_TOO_LONG
    )
    (issue,) = check_structure({"a": 10**30})
    assert (issue.path, issue.code) == ("/a", IssueCode.NUMBER_TOO_LONG)
    (issue,) = check_structure({"seed": 10**5000})
    assert (issue.path, issue.code) == ("/seed", IssueCode.NUMBER_TOO_LONG)


@pytest.mark.parametrize("fmt", ["yaml", "json"])
def test_integer_digit_limit(fmt: str) -> None:
    """WP-1.2: integers longer than MAX_INT_DIGITS are refused (no 4300-digit ValueError)."""
    ok = "9" * MAX_INT_DIGITS
    long = "9" * (MAX_INT_DIGITS + 1)
    huge = "9" * 10_000
    if fmt == "yaml":
        assert parse_yaml(f"a: -{ok}\n").data == {"a": -int(ok)}
        assert load_error(f"a: {long}\n")[:2] == ("/a", IssueCode.NUMBER_TOO_LONG)
        assert load_error(f"a: {huge}\n")[1] == IssueCode.NUMBER_TOO_LONG
    else:
        assert parse_json(f'{{"a": {ok}}}').data == {"a": int(ok)}
        assert load_error(f'{{"a": {long}}}', "json")[1] == IssueCode.NUMBER_TOO_LONG
        assert load_error(f'{{"a": {huge}}}', "json")[1] == IssueCode.NUMBER_TOO_LONG


def test_invalid_utf8_rejected() -> None:
    """WP-1.2: bytes that are not UTF-8 are a syntax_error, not a crash."""
    assert load_error(b"a: \xff\xfe\n")[1] == IssueCode.SYNTAX_ERROR
    assert load_error(b'{"a": "\xff"}', "json")[1] == IssueCode.SYNTAX_ERROR


# --------------------------------------------------------------------------- JSON


def test_json_nan_and_infinity_read_as_floats() -> None:
    """WP-1.2: NaN and Infinity are read so that the models reject them at their path."""
    data = parse_json('{"a": NaN, "b": Infinity, "c": -Infinity}').data
    assert isinstance(data, dict)
    assert data["a"] != data["a"]
    assert data["b"] == float("inf")
    assert data["c"] == float("-inf")


@pytest.mark.parametrize(
    ("text", "path"),
    [
        ('{"a": 1, "a": 2}', "/a"),
        ('{"a": 1, "a": 2, "b": 1, "b": 2}', "/a"),
        ('{"x/y": {"k~": 1, "k~": 2}}', "/x~1y/k~0"),
        ('{"x": {"b": 1, "b": 2}}', "/x/b"),
        ('{"x": [{"k": 1}, {"k": 1, "k": 2}]}', "/x/1/k"),
    ],
)
def test_duplicate_json_key(text: str, path: str) -> None:
    """WP-1.2: JSON duplicate keys are rejected with the path of the repeated key."""
    assert load_error(text, "json")[:2] == (path, IssueCode.DUPLICATE_KEY)


def test_json_syntax_and_depth() -> None:
    """WP-1.2: JSON syntax errors carry a line; depth is bounded before parsing."""
    assert load_error('{"a": 1,\n}', "json")[1:] == (IssueCode.SYNTAX_ERROR, 2)
    assert load_error("[" * 100_000, "json")[1] == IssueCode.TOO_DEEP
    ok = "[" * MAX_DEPTH + "]" * MAX_DEPTH
    parse_json(ok)
    assert load_error("[" + ok + "]", "json")[1] == IssueCode.TOO_DEEP
    # Brackets inside strings do not count.
    parse_json(json.dumps({"a": "[" * 1000 + '\\"{'}))


# --------------------------------------------------------------------------- Python data


def test_check_structure() -> None:
    """WP-1.2: data handed over directly is checked for depth and key types without recursion."""
    assert check_structure({"a": [1, {"b": None}]}) == []
    nested: object = 1
    for _ in range(MAX_DEPTH):
        nested = [nested]
    assert check_structure(nested) == []
    deep: object = 1
    for _ in range(50_000):
        deep = [deep]
    (issue,) = check_structure(deep)
    assert issue.code == IssueCode.TOO_DEEP
    (issue,) = check_structure({"a": {1: "x"}})
    assert (issue.path, issue.code) == ("/a", IssueCode.INVALID_KEY)


def test_node_limit_is_exact() -> None:
    """WP-1.2: MAX_NODES values are accepted in YAML, JSON and Python data; one more is not."""
    assert MAX_NODES == 200_000
    # The top-level mapping and its list are 2 values, so MAX_NODES - 2 scalars fit exactly.
    fits = MAX_NODES - 2
    yaml_ok = "a: [" + ",".join(["1"] * fits) + "]\n"
    json_ok = '{"a": [' + ",".join(["1"] * fits) + "]}"
    assert len(parse_yaml(yaml_ok).data["a"]) == fits  # type: ignore[index]
    assert len(parse_json(json_ok).data["a"]) == fits  # type: ignore[index]
    assert check_structure({"a": [1] * fits}) == []
    yaml_over = yaml_ok.replace("[", "[1,", 1)
    json_over = json_ok.replace("[", "[1,", 1)
    assert load_error(yaml_over)[1] == IssueCode.TOO_LARGE
    assert load_error(json_over, "json")[1] == IssueCode.TOO_LARGE
    (issue,) = check_structure({"a": [1] * (fits + 1)})
    assert issue.code == IssueCode.TOO_LARGE


# --------------------------------------------------------------------------- dumping


@pytest.mark.parametrize(
    "text",
    [
        "yes",
        "no",
        "on",
        "1e3",
        "12",
        "0x1F",
        "null",
        "~",
        "",
        "true",
        "2024-06-21",
        "1.5",
        ".inf",
        "-",
    ],
)
def test_dumped_strings_keep_their_type(text: str) -> None:
    """WP-1.2 AC7: strings that a YAML 1.1 or 1.2 reader would retype are quoted."""
    dumped = dump_yaml({"v": text})
    assert parse_yaml(dumped).data == {"v": text}


def test_dump_has_no_anchors_for_shared_objects() -> None:
    """WP-1.2 AC7: the same object twice is written out twice, never as an alias."""
    shared = {"x": 1}
    dumped = dump_yaml({"a": shared, "b": shared, "c": [shared, shared]})
    assert "&" not in dumped
    assert "*" not in dumped


def test_dump_floats_round_trip_exactly() -> None:
    """WP-1.2 AC7: floats are written with repr and read back bit for bit."""
    values = [0.1, 1e-300, 5e-324, 1e17, 123456789.123456789, -0.0, 2.5e-05, 1.7976931348623157e308]
    for dumper, parser in ((dump_yaml, parse_yaml), (dump_json, parse_json)):
        data = parser(dumper({"v": values})).data
        assert isinstance(data, dict)
        assert [v.hex() for v in data["v"]] == [v.hex() for v in values]


def test_dump_layout() -> None:
    """WP-1.2 AC7: scalar lists use flow style, key order is kept, unicode is not escaped."""
    dumped = dump_yaml({"z": [1.0, 2.0], "a": {"name": "bl\u00e9"}, "l": [{"k": 1}]})
    assert dumped == "z: [1.0, 2.0]\na:\n  name: bl\u00e9\nl:\n- k: 1\n"
    assert dump_json({"b": 1, "a": "\u00e9"}) == '{\n  "b": 1,\n  "a": "\u00e9"\n}\n'


# --------------------------------------------------------------------------- parser backends

BACKEND_CASES = [
    "a: 1\nb: [1.5, no, ~, '1e3', 012]\nc: {d: true}\n",
    "a: &x 1\nb: *x\n",
    "a: !!binary aGVsbG8=\n",
    "a: 1\na: 2\n",
    "a: [1, 2\n",
    "[" * 100_000,
    "[" * (MAX_DEPTH + 1) + "]" * (MAX_DEPTH + 1),
    "a: 1\n---\nb: 2\n",
    "",
    "? [1]\n: x\n",
    f"a: {'9' * 40}\n",
]


def test_pure_python_parser_matches_libyaml(monkeypatch: pytest.MonkeyPatch) -> None:
    """WP-1.2: without libyaml, the pure-Python parser gives the same data and issue codes."""
    import importlib.util

    import yaml

    if not hasattr(yaml, "CSafeLoader"):  # pragma: no cover - libyaml is normally present
        pytest.skip("libyaml is not available, so only the pure-Python parser exists")
    monkeypatch.delattr(yaml, "CSafeLoader")
    spec = importlib.util.spec_from_file_location(
        "_orss_pure_serialization", serialization.__file__
    )
    assert spec is not None
    assert spec.loader is not None
    pure = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pure)
    assert pure._CoreLoader.__mro__[1] is yaml.SafeLoader
    for text in BACKEND_CASES:
        outcomes = []
        for module in (serialization, pure):
            try:
                outcomes.append(("ok", module.parse_yaml(text).data))
            except SpecLoadError as exc:
                outcomes.append(("error", [(i.path, i.code) for i in exc.issues]))
        assert outcomes[0] == outcomes[1], text[:40]


# --------------------------------------------------------------------------- unicode


@pytest.mark.parametrize(
    ("text", "fmt", "path"),
    [
        ('{"kind": "scene", "\\ud800x": 1}', "json", "/\\ud800x"),
        ('{"a": ["ok", "\\udfff"]}', "json", "/a/1"),
        ('a: "\\ud800"\n', "yaml", None),
        ('"\\udc00k": 1\n', "yaml", None),
        ("a: x\ud800\n", "yaml", ""),
        ('{"a": "x\ud800"}', "json", ""),
    ],
)
def test_unpaired_surrogates_rejected(text: str, fmt: str, path: str | None) -> None:
    """WP-1.2: unpaired surrogates (escaped or raw) are invalid_unicode in YAML and JSON.

    ``path`` is the expected pointer (escaped surrogates print as backslash escapes), or None
    where the parser stops before it knows the path.
    """
    with pytest.raises(SpecLoadError) as caught:
        (parse_yaml if fmt == "yaml" else parse_json)(text)
    (issue,) = caught.value.issues
    assert issue.code == IssueCode.INVALID_UNICODE
    if path is not None:
        assert issue.path == path
    json.dumps(issue.to_dict(), ensure_ascii=False).encode("utf-8")


def test_surrogate_pairs_are_fine() -> None:
    """WP-1.2: a properly paired escape (an emoji) is ordinary text."""
    assert parse_json('{"a": "\\ud83d\\ude00"}').data == {"a": "\U0001f600"}
    assert parse_yaml('a: "\\U0001F600"\n').data == {"a": "\U0001f600"}


# --------------------------------------------------------------------------- bounded work


def _bounded(function: object, *args: object, seconds: float, megabytes: float) -> None:
    """Assert ``function(*args)`` finishes within ``seconds`` and peaks below ``megabytes``.

    Time and memory are measured in separate runs, because tracing allocations slows Python
    code several fold. The bounds are generous (the suite also runs under coverage); they exist
    to catch quadratic or unbounded behaviour, which takes minutes or gigabytes here.
    """
    import time
    import tracemalloc

    start = time.perf_counter()
    with contextlib.suppress(SpecLoadError):
        function(*args)  # type: ignore[operator]
    elapsed = time.perf_counter() - start
    assert elapsed < seconds, f"took {elapsed:.2f} s"
    tracemalloc.start()
    try:
        with contextlib.suppress(SpecLoadError):
            function(*args)  # type: ignore[operator]
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < megabytes * 1e6, f"peaked at {peak / 1e6:.0f} MB"


@pytest.mark.parametrize(
    "text",
    [
        '"' + '\\"' * 200_000,
        '["' + 'a\\"' * 1_000_000,
        '{"a": "' + "x" * (MAX_DOCUMENT_BYTES - 9) + '"}',
        '"' + "\\" * 3_000_000,
        "[" * 2_000_000,
        "[" + "1," * 1_500_000 + "1]",
        pytest.param("[" + '"",' * 1_000_000 + '""]', marks=pytest.mark.exhaustive),
    ],
    ids=[
        "escaped-quotes",
        "unterminated-string",
        "4mb-string",
        "backslashes",
        "deep",
        "many-ints",
        "many-strings",
    ],
)
def test_json_reading_is_time_and_memory_bounded(text: str) -> None:
    """WP-1.2: hostile JSON up to 4 MiB is refused or read in under 5 s and 200 MB."""
    _bounded(parse_json, text, seconds=5.0, megabytes=200.0)


@pytest.mark.parametrize(
    "text",
    [
        # The value-count limit stops these at 200 000 values; reaching it costs a few seconds
        # under coverage, so they run with the slow tests (`-m slow`).
        pytest.param("a: [" + "1," * 1_500_000 + "1]", marks=pytest.mark.slow),
        "a: '" + "x" * (MAX_DOCUMENT_BYTES - 6) + "'",
        pytest.param("".join(f"k{i}: {i}\n" for i in range(250_000)), marks=pytest.mark.slow),
        "[" * 2_000_000,
    ],
    ids=["many-scalars", "4mb-string", "many-keys", "deep"],
)
def test_yaml_reading_is_time_and_memory_bounded(text: str) -> None:
    """WP-1.2: hostile YAML up to 4 MiB is refused or read in under 15 s and 300 MB."""
    _bounded(parse_yaml, text, seconds=15.0, megabytes=300.0)


# --------------------------------------------------------------------------- canonical dumping


GOLDEN = (
    "kind: scene\n"
    "wavelength_nm: [400.0, 410.0, 420.0, 430.0, 440.0, 450.0, 460.0, 470.0, 480.0, 490.0, 500.0, "
    "510.0, 520.0,\n"
    "  530.0, 540.0, 550.0]\n"
    "text: A long description that goes on and on past the hundred character line width so that "
    "the dumper\n"
    "  has to fold it.\n"
    "nested:\n"
    "- a: 1\n"
    "  b: [true, null, 'yes', '1e3']\n"
)


def test_golden_dump_with_long_lines() -> None:
    """WP-1.2 AC7: canonical YAML is pinned byte for byte, including wrapped long lines."""
    plain = {
        "kind": "scene",
        "wavelength_nm": [400.0 + 10 * i for i in range(16)],
        "text": "A long description that goes on and on past the hundred character line width so "
        "that the dumper has to fold it.",
        "nested": [{"a": 1, "b": [True, None, "yes", "1e3"]}],
    }
    assert dump_yaml(plain) == GOLDEN
    assert parse_yaml(GOLDEN).data == plain


def test_pure_python_dumper_matches_libyaml(monkeypatch: pytest.MonkeyPatch) -> None:
    """WP-1.2: without libyaml, the pure-Python dumper writes the same canonical text."""
    import importlib.util

    import yaml

    if not hasattr(yaml, "CSafeDumper"):  # pragma: no cover - libyaml is normally present
        pytest.skip("libyaml is not available")
    monkeypatch.delattr(yaml, "CSafeDumper")
    spec = importlib.util.spec_from_file_location("_orss_pure_dumper", serialization.__file__)
    assert spec is not None
    assert spec.loader is not None
    pure = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pure)
    assert pure._CanonicalDumper.__mro__[1] is yaml.SafeDumper
    plain = parse_yaml(GOLDEN).data
    assert pure.dump_yaml(plain) == dump_yaml(plain) == GOLDEN


def test_json_prescan_depth_limit_is_exact() -> None:
    """WP-1.2: the pre-scan itself (before parsing) stops at MAX_DEPTH + 1 levels."""
    serialization._json_prescan("[" * MAX_DEPTH + "]" * MAX_DEPTH, "")
    with pytest.raises(SpecLoadError) as caught:
        serialization._json_prescan("[" * (MAX_DEPTH + 1), "")
    assert caught.value.issues[0].code == IssueCode.TOO_DEEP
    # Brackets inside strings, including after escaped quotes, are not counted.
    serialization._json_prescan('["' + '\\\\\\"[' * 100 + '"]', "")
