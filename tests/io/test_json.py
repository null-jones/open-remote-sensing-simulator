"""Canonical JSON helpers (WP-1.7 AC2)."""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from orss.errors import InvalidProductError
from orss.io._json import (
    DOCUMENT_ENVELOPE_DEPTH,
    MAX_JSON_DEPTH,
    MAX_JSON_INT,
    canonical_dumps,
    check_text,
    freeze_json,
    strict_loads,
    thaw_json,
)

PROFILE = settings(
    derandomize=True,
    database=None,
    max_examples=100,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)


def nested(depth: int) -> Any:
    value: Any = 1
    for _ in range(depth):
        value = [value]
    return value


def nested_map(depth: int) -> Any:
    value: Any = 1
    for _ in range(depth):
        value = {"k": value}
    return value


@pytest.mark.parametrize(
    "value",
    [0.1, 1e-300, 1.7976931348623157e308, 5e-324, -0.0, 1e22, 123456789.123456789, 2.0, 1e-5],
)
def test_floats_round_trip_exactly(value: float) -> None:
    """WP-1.7 AC2: a float survives dump and load bit-for-bit (repr is shortest round-trip)."""
    text = canonical_dumps({"x": value})
    back = strict_loads(text, "t")["x"]
    assert isinstance(back, float)
    assert np.float64(back).tobytes() == np.float64(value).tobytes()  # also distinguishes -0.0
    assert canonical_dumps({"x": back}) == text


def test_integral_floats_stay_floats_and_ints_stay_ints() -> None:
    """WP-1.7 AC2: 400.0 is written `400.0` and 400 as `400`: the types do not mix."""
    assert canonical_dumps([400.0, 400, True, None]) == "[400.0,400,true,null]"
    loaded = strict_loads("[400.0,400]", "t")
    assert isinstance(loaded[0], float)
    assert isinstance(loaded[1], int)


def test_keys_sorted_compact_and_ascii() -> None:
    """WP-1.7 AC2: sorted keys, no whitespace; non-ASCII is escaped (rule: ASCII-only output)."""
    text = canonical_dumps({"b": 1, "a": {"z": 1, "y": 2}, "é": "ü€😀"})
    assert text == '{"a":{"y":2,"z":1},"b":1,"\\u00e9":"\\u00fc\\u20ac\\ud83d\\ude00"}'
    assert text.isascii()
    assert strict_loads(text, "t")["é"] == "ü€😀"


def test_dump_is_independent_of_insertion_order() -> None:
    """WP-1.7 AC2: equal mappings give identical text regardless of key order."""
    a = {"x": 1, "y": {"p": 1, "q": 2}, "z": [1, {"b": 1, "a": 2}]}
    b = {"z": [1, {"a": 2, "b": 1}], "y": {"q": 2, "p": 1}, "x": 1}
    assert canonical_dumps(a) == canonical_dumps(b)


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_non_finite_floats_rejected_not_written(value: float) -> None:
    """WP-1.7 AC2, WP-1.7g item 7: NaN and infinity are refused with the package's own error
    rather than written as bare NaN/Infinity."""
    with pytest.raises(InvalidProductError, match="not JSON compliant"):
        canonical_dumps({"x": value})
    with pytest.raises(InvalidProductError, match="not valid JSON"):
        freeze_json({"x": value}, "p")
    with pytest.raises(InvalidProductError, match="not valid JSON"):
        freeze_json([np.float64(value).item()], "p")


@pytest.mark.parametrize("text", ["NaN", "Infinity", "-Infinity", '{"a": NaN}', "[Infinity]"])
def test_loader_rejects_non_finite_constants(text: str) -> None:
    """WP-1.7 AC2: bare NaN/Infinity on load raise InvalidProductError."""
    with pytest.raises(InvalidProductError, match="not valid JSON"):
        strict_loads(text, "doc")


def test_loader_rejects_duplicate_keys() -> None:
    """WP-1.7 AC2: duplicate keys on load are refused (also nested)."""
    with pytest.raises(InvalidProductError, match="duplicate JSON key 'a'"):
        strict_loads('{"a":1,"a":2}', "doc")
    with pytest.raises(InvalidProductError, match="duplicate"):
        strict_loads('{"x":{"a":1,"b":1,"a":2}}', "doc")


@pytest.mark.parametrize("text", ["", "{", '{"a":}', "[1,]", "nope", "{'a':1}", '"\\ud800"x'])
def test_loader_rejects_malformed(text: str) -> None:
    """WP-1.7 AC2: malformed JSON gives InvalidProductError naming the document."""
    with pytest.raises(InvalidProductError, match="doc"):
        strict_loads(text, "doc")


def test_loader_bytes_must_be_utf8() -> None:
    """WP-1.7 AC2: bytes input must be UTF-8."""
    assert strict_loads('{"é":1}'.encode(), "doc") == {"é": 1}
    with pytest.raises(InvalidProductError, match="not valid UTF-8"):
        strict_loads(b'{"a":"\xff"}', "doc")
    with pytest.raises(InvalidProductError, match="not valid UTF-8"):
        strict_loads(b"\xff\xfe{}", "doc")


def test_loader_deep_nesting_bounded() -> None:
    """WP-1.7 AC2: pathological nesting on load is an InvalidProductError, not a crash."""
    with pytest.raises(InvalidProductError, match="nested too deeply"):
        strict_loads("[" * 100_000 + "]" * 100_000, "doc")
    with pytest.raises(InvalidProductError, match="nested too deeply"):
        strict_loads('{"a":' * 100_000 + "1" + "}" * 100_000, "doc")


def test_loader_huge_integer_rejected() -> None:
    """WP-1.7 AC2: a 100k-digit integer hits Python's conversion limit and is an
    InvalidProductError."""
    with pytest.raises(InvalidProductError):
        strict_loads("1" * 100_000, "doc")


def test_freeze_depth_boundary() -> None:
    """WP-1.7 AC2: nesting of exactly MAX_JSON_DEPTH is accepted; one deeper is rejected."""
    freeze_json(nested(MAX_JSON_DEPTH), "p")
    freeze_json(nested_map(MAX_JSON_DEPTH), "p")
    with pytest.raises(InvalidProductError, match="nesting deeper"):
        freeze_json(nested(MAX_JSON_DEPTH + 1), "p")
    with pytest.raises(InvalidProductError, match="nesting deeper"):
        freeze_json(nested_map(MAX_JSON_DEPTH + 1), "p")


def test_freeze_integer_boundary() -> None:
    """WP-1.7g finding 6: |x| = 2**53 - 1 (the largest exactly representable by a double in
    every integer) is accepted, one more is rejected (both signs), with a message that
    suggests a string."""
    assert MAX_JSON_INT == 2**53 - 1
    assert freeze_json(MAX_JSON_INT, "p") == MAX_JSON_INT
    assert freeze_json(-MAX_JSON_INT, "p") == -MAX_JSON_INT
    for bad in (MAX_JSON_INT + 1, -MAX_JSON_INT - 1):
        with pytest.raises(InvalidProductError, match="decimal strings"):
            freeze_json(bad, "p")


class StrSub(str):
    pass


@pytest.mark.parametrize(
    "value",
    [
        {1, 2},
        b"bytes",
        bytearray(b"x"),
        np.int64(3),
        np.bool_(True),
        np.array([1]),
        complex(1, 2),
        object(),
        range(3),
        {"a": {1, 2}},
        [b"x"],
        {1: "a"},
        {("a",): 1},
        float,
        lambda: 1,
    ],
)
def test_freeze_rejects_non_json_values(value: Any) -> None:
    """WP-1.7 AC2: sets, bytes, numpy scalars/arrays, complex, objects and non-str keys are
    rejected with InvalidProductError (no silent conversion)."""
    with pytest.raises(InvalidProductError):
        freeze_json(value, "p")


def test_numpy_float64_is_converted_to_plain_float() -> None:
    """WP-1.7 AC2: np.float64 is a float subclass and is converted to a plain float (the one
    documented numpy conversion); other numpy scalars are rejected."""
    frozen: Any = freeze_json([np.float64(0.1)], "p")
    assert type(frozen[0]) is float
    assert frozen[0] == 0.1


def test_freeze_error_names_the_path() -> None:
    """WP-1.7 AC2: the error message names the path of the bad element."""
    with pytest.raises(InvalidProductError, match=r"p\.a\[1\]\.b"):
        freeze_json({"a": [1, {"b": {1}}]}, "p")


def test_freeze_makes_immutable_copy() -> None:
    """WP-1.7 AC2: the frozen value is read-only and independent of the input."""
    source: dict[str, Any] = {"b": [1, 2], "a": {"x": 1}}
    frozen: Any = freeze_json(source, "p")
    source["b"].append(3)
    source["a"]["x"] = 99
    assert frozen["b"] == (1, 2)
    assert frozen["a"]["x"] == 1
    assert list(frozen) == ["a", "b"]
    with pytest.raises(TypeError):
        frozen["c"] = 1
    with pytest.raises(TypeError):
        frozen["a"]["x"] = 2
    assert thaw_json(frozen) == {"a": {"x": 1}, "b": [1, 2]}
    assert isinstance(thaw_json(frozen)["b"], list)


def test_freeze_preserves_bool_int_float_types() -> None:
    """WP-1.7 AC2: True stays bool, 1 stays int, 1.0 stays float."""
    frozen: Any = freeze_json([True, 1, 1.0, None], "p")
    assert [type(v) for v in frozen] == [bool, int, float, type(None)]


def test_str_subclass_and_int_subclass_become_plain() -> None:
    """WP-1.7 AC2: subclasses of str/int are normalised to the builtin type."""

    class MyInt(int):
        pass

    frozen: Any = freeze_json([MyInt(3), StrSub("a")], "p")
    assert type(frozen[0]) is int


@pytest.mark.parametrize("text", ["\ud800", "a\udfffb", "\udc00\ud800"])
def test_lone_surrogates_rejected(text: str) -> None:
    """WP-1.7 AC2: lone surrogates are rejected, so output always encodes to UTF-8."""
    with pytest.raises(InvalidProductError, match="lone surrogate"):
        check_text(text, "f", max_length=10)
    with pytest.raises(InvalidProductError, match="lone surrogate"):
        freeze_json({"k": text}, "p")
    with pytest.raises(InvalidProductError, match="lone surrogate"):
        freeze_json({text: 1}, "p")


def test_valid_surrogate_pair_text_accepted() -> None:
    """WP-1.7 AC2: a real astral character (valid pair in UTF-16) is fine and round-trips."""
    frozen: Any = freeze_json({"k": "😀 é"}, "p")
    text = canonical_dumps(thaw_json(frozen))
    text.encode("ascii")
    assert strict_loads(text, "t") == {"k": "😀 é"}


def test_check_text_rules() -> None:
    """WP-1.7 AC2: check_text enforces type, emptiness, length boundary and printability."""
    assert check_text("abc", "f", max_length=3) == "abc"
    with pytest.raises(InvalidProductError, match="at most 3"):
        check_text("abcd", "f", max_length=3)
    with pytest.raises(InvalidProductError, match="must not be empty"):
        check_text("", "f", max_length=3)
    assert check_text("", "f", max_length=3, allow_empty=True) == ""
    for bad in ("a\nb", "a\tb", "a\x00b", "a\x7fb"):
        with pytest.raises(InvalidProductError, match="printable"):
            check_text(bad, "f", max_length=10)
    assert check_text("a\nb", "f", max_length=10, printable=False) == "a\nb"
    for bad in ("a\x1b[2Jb", "a\u202eb", "a\u2066b", "a\u200bb", "a\u2028b"):
        with pytest.raises(InvalidProductError, match="printable"):
            check_text(bad, "f", max_length=10)
    for wrong in (None, 3, b"x"):
        with pytest.raises(InvalidProductError, match="must be a string"):
            check_text(wrong, "f", max_length=10)


def test_string_and_key_length_boundaries() -> None:
    """WP-1.7 AC2: string values are bounded at 2**20 characters, keys at 256."""
    freeze_json({"k" * 256: "x" * (1 << 20)}, "p")
    with pytest.raises(InvalidProductError):
        freeze_json({"k" * 257: 1}, "p")
    with pytest.raises(InvalidProductError):
        freeze_json({"k": "x" * ((1 << 20) + 1)}, "p")
    with pytest.raises(InvalidProductError):
        freeze_json({"": 1}, "p")
    with pytest.raises(InvalidProductError):
        freeze_json({"a\nb": 1}, "p")


def test_large_document_round_trips() -> None:
    """WP-1.7 AC2: a wide document (10 000 entries) round-trips byte-identically."""
    big = {f"key{i:05d}": [i, float(i) / 7.0, str(i)] for i in range(10_000)}
    frozen = freeze_json(big, "p")
    text = canonical_dumps(thaw_json(frozen))
    assert canonical_dumps(strict_loads(text, "t")) == text


leaf = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(-MAX_JSON_INT, MAX_JSON_INT),
    st.floats(allow_nan=False, allow_infinity=False),
    st.text(st.characters(codec="utf-8", exclude_categories=["C", "Z"]), max_size=20),
)
keys = st.text(st.characters(codec="utf-8", categories=["L", "N"]), min_size=1, max_size=8)
values = st.recursive(
    leaf,
    lambda c: st.one_of(st.lists(c, max_size=4), st.dictionaries(keys, c, max_size=4)),
    max_leaves=15,
)


@PROFILE
@given(values)
def test_property_canonical_round_trip(value: Any) -> None:
    """WP-1.7 AC2: for any JSON value, freeze/dump/load/dump is byte-identical and ASCII."""
    text = canonical_dumps(thaw_json(freeze_json(value, "p")))
    assert text.isascii()
    again = canonical_dumps(strict_loads(text, "t"))
    assert again == text
    assert json.loads(text) == json.loads(again)


def test_depth_counts_containers_so_an_empty_innermost_one_is_level_33() -> None:
    """WP-1.7g finding 6: the documented limit is 32 levels with the outermost container as
    level 1. 32 nested lists ending in an empty list are accepted; 33 are refused (the old
    check looked at leaves and let a 33rd, empty container through). Same for objects."""
    for build in (nested_empty, nested_empty_map):
        freeze_json(build(MAX_JSON_DEPTH), "p")
        with pytest.raises(InvalidProductError, match="nesting deeper than 32"):
            freeze_json(build(MAX_JSON_DEPTH + 1), "p")
    assert MAX_JSON_DEPTH == 32


def nested_empty(levels: int) -> Any:
    value: Any = []
    for _ in range(levels - 1):
        value = [value]
    return value


def nested_empty_map(levels: int) -> Any:
    value: Any = {}
    for _ in range(levels - 1):
        value = {"k": value}
    return value


def test_every_string_at_any_depth_must_be_printable() -> None:
    """WP-1.7g finding 6: terminal escapes and bidirectional overrides are refused in string
    values at any depth, naming the path (keys were already checked)."""
    for bad in ("\x1b[2J", "\u202e", "line\nbreak", "\x00", "\u2066"):
        for value in ({"a": bad}, {"a": [1, {"b": bad}]}, [bad]):
            with pytest.raises(InvalidProductError, match="printable"):
                freeze_json(value, "extra")
    with pytest.raises(InvalidProductError, match=r"extra\.a\[1\]\.b"):
        freeze_json({"a": [1, {"b": "\x1b"}]}, "extra")
    assert freeze_json({"a": "plain é 値 😀"}, "p") == {"a": "plain é 値 😀"}


def test_canonical_encoder_refuses_depth_beyond_the_limit() -> None:
    """WP-1.7g item 7: the encoder, not only the freezer, enforces the depth limit with the
    package's own error (not a RecursionError): a document may nest the block limit plus the
    envelope; one more level is refused, even for 100 000 levels."""
    limit = MAX_JSON_DEPTH + DOCUMENT_ENVELOPE_DEPTH
    assert canonical_dumps(nested(limit - 1)).count("[") == limit - 1
    canonical_dumps(nested_empty(limit))
    canonical_dumps(nested_empty_map(limit))
    with pytest.raises(InvalidProductError, match="nested deeper"):
        canonical_dumps(nested_empty(limit + 1))
    with pytest.raises(InvalidProductError, match="nested deeper"):
        canonical_dumps(nested_empty_map(limit + 1))
    with pytest.raises(InvalidProductError, match="nested deeper"):
        canonical_dumps(nested(100_000))


def test_encoder_refuses_values_json_cannot_hold() -> None:
    """WP-1.7g item 7: an object json cannot encode is the package's error too."""
    with pytest.raises(InvalidProductError, match="cannot be written"):
        canonical_dumps({"x": object()})


def test_loader_depth_limit_is_the_documented_one() -> None:
    """WP-1.7g item 7: a document nested exactly to the limit loads; one level deeper is the
    package's error (well below Python's recursion limit)."""
    limit = MAX_JSON_DEPTH + DOCUMENT_ENVELOPE_DEPTH
    ok = "[" * limit + "]" * limit
    assert strict_loads(ok, "doc") is not None
    with pytest.raises(InvalidProductError, match="doc: the document is nested deeper than 34"):
        strict_loads("[" * (limit + 1) + "]" * (limit + 1), "doc")
    with pytest.raises(InvalidProductError, match="nested deeper"):
        strict_loads('{"a":' * (limit + 1) + "1" + "}" * (limit + 1), "doc")
