"""Provenance block (WP-1.7 AC2, AC7)."""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
from typing import Any

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from tests.io.conftest import make_provenance

from orss import __version__
from orss.errors import (
    InvalidProductError,
    MissingProvenanceError,
    UnsupportedProductError,
)
from orss.io import PROVENANCE_SCHEMA_VERSION, Product, Provenance, SpectrumSource
from orss.io.product import require_provenance
from orss.io.provenance import MAX_SEED

PROFILE = settings(
    derandomize=True,
    database=None,
    max_examples=100,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)

# Recorded literal: provenance for fixed inputs serialises to exactly this text. Nothing in it
# may come from the clock, the host name or the working directory (WP-1.7 AC7).
GOLDEN = (
    '{"extra":{"grid_nm":[400.0,2500.0,5.0],"note":"test","spp":64},'
    '"input_documents_hash":"sha256:'
    + "ab"
    * 32
    + '","renderer_name":"analytic","renderer_version":"0.1","schema_version":2,"seed":"7",'
    '"software_name":"orss","software_version":"VERSION","spectra":['
    '{"citation":"Meerdink et al. (2019)","id":"ecostress:0001","license":"CC-BY-4.0"},'
    '{"citation":"Kokaly et al. (2017), USGS splib07","id":"usgs:grass_1","license":"CC0-1.0"}]}'
)


GOOD_HASH = "sha256:" + "0f" * 32


def fields(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "renderer_name": "analytic",
        "renderer_version": "0.1",
        "input_documents_hash": GOOD_HASH,
        "seed": 1,
    }
    base.update(overrides)
    return base


def test_construction_and_defaults() -> None:
    """WP-1.7 AC2: a typed block with schema version, software, renderer, hash, seed, spectra and
    extra; software defaults to orss and its installed version."""
    p = Provenance(**fields())
    assert p.schema_version == PROVENANCE_SCHEMA_VERSION == 2
    assert (p.software_name, p.software_version) == ("orss", __version__)
    assert p.spectra == ()
    assert dict(p.extra) == {}
    assert (p.renderer_name, p.renderer_version) == ("analytic", "0.1")


def test_golden_json_is_deterministic_literal() -> None:
    """WP-1.7 AC7: provenance for fixed inputs equals a literal string: no clock, host name or
    working directory leaks into it."""
    assert make_provenance().to_json() == GOLDEN.replace("VERSION", __version__)


def test_golden_json_independent_of_cwd(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """WP-1.7 AC7: the serialisation is the same from another working directory."""
    monkeypatch.chdir(tmp_path)
    assert make_provenance().to_json() == GOLDEN.replace("VERSION", __version__)


def test_fields_are_required_and_keyword_only() -> None:
    """WP-1.7 AC2: the required fields have no defaults and are keyword-only."""
    for missing in ("renderer_name", "renderer_version", "input_documents_hash", "seed"):
        kwargs = fields()
        del kwargs[missing]
        with pytest.raises(TypeError):
            Provenance(**kwargs)
    with pytest.raises(TypeError):
        Provenance("a", "b", "c", 1)  # type: ignore[misc]


@pytest.mark.parametrize(
    "name", ["software_name", "software_version", "renderer_name", "renderer_version"]
)
@pytest.mark.parametrize("bad", ["", None, 3, b"x", "a\nb", "\ud800", "x" * 129])
def test_text_fields_validated(name: str, bad: Any) -> None:
    """WP-1.7 AC2: wrong types, empty, multi-line, lone-surrogate and over-long (>128) strings
    are rejected, naming the field."""
    with pytest.raises(InvalidProductError, match=name):
        Provenance(**fields(**{name: bad}))


@pytest.mark.parametrize("name", ["software_name", "renderer_name", "renderer_version"])
def test_text_field_length_boundary(name: str) -> None:
    """WP-1.7 AC2: exactly 128 characters is accepted."""
    assert getattr(Provenance(**fields(**{name: "x" * 128})), name) == "x" * 128


@pytest.mark.parametrize(
    "bad",
    [
        "",
        " ",
        "a b",
        "a\n",
        "é",
        None,
        5,
        "x" * 257,
        "\x7f",
        "tab\tx",
        "<script>alert(1)</script>",
        "sha256:abc",
        "sha256:" + "ab" * 31,
        "sha256:" + "ab" * 33,
        "sha256:" + "AB" * 32,
        "SHA256:" + "ab" * 32,
        "sha256:" + "g" * 64,
        "md5:" + "ab" * 16,
        "ab" * 32,
        "sha256:" + "ab" * 32 + "\n",
        "sha256:" + "ab" * 32 + " ",
    ],
)
def test_hash_validated(bad: Any) -> None:
    """WP-1.7g finding 6: the content hash is the documented digest format, ``sha256:`` plus
    64 lowercase hex digits; HTML, other lengths, uppercase, other algorithms and trailing
    whitespace are refused with a message that states the format."""
    with pytest.raises(InvalidProductError, match=r"input_documents_hash.*sha256:.*64 lowercase"):
        Provenance(**fields(input_documents_hash=bad))
    assert Provenance(**fields(input_documents_hash=GOOD_HASH)).input_documents_hash == GOOD_HASH


@pytest.mark.parametrize("name", ["renderer_name"])
@pytest.mark.parametrize("bad", [" ", "   ", "  "])
def test_whitespace_only_renderer_name_refused(name: str, bad: str) -> None:
    """WP-1.7g finding 6: a renderer name of only spaces is refused (it is printable, so the
    text rule alone accepts it); a name with surrounding spaces and content is kept as is."""
    with pytest.raises(InvalidProductError, match=r"renderer_name.*whitespace"):
        Provenance(**fields(**{name: bad}))
    assert Provenance(**fields(renderer_name=" a ")).renderer_name == " a "


def test_seed_boundaries() -> None:
    """WP-1.7 AC2: 0 and 2**128-1 are valid seeds; negative, 2**128, floats, bools and numpy
    integers are rejected."""
    assert Provenance(**fields(seed=0)).seed == 0
    assert Provenance(**fields(seed=MAX_SEED)).seed == MAX_SEED
    for bad in (-1, MAX_SEED + 1, 1.0, True, np.int64(3), "7", None):
        with pytest.raises(InvalidProductError, match="seed"):
            Provenance(**fields(seed=bad))


@pytest.mark.parametrize("version", [0, 1, 3, -1, "2", 2.0, True, None])
def test_schema_version_must_match(version: Any) -> None:
    """WP-1.7 AC2: any schema_version other than the current int is rejected."""
    with pytest.raises(InvalidProductError, match="schema_version"):
        Provenance(**fields(schema_version=version))


@pytest.mark.parametrize(
    "extra",
    [
        {"s": {1, 2}},
        {"b": b"x"},
        {"n": float("nan")},
        {"i": float("inf")},
        {"np": np.int32(1)},
        {"arr": np.zeros(2)},
        {1: "a"},
        {"deep": {"x": object()}},
        [1, 2],
        "text",
        3,
        {"": 1},
    ],
)
def test_extra_rejects_non_json_values(extra: Any) -> None:
    """WP-1.7 AC2: a set, bytes, NaN, infinity, numpy scalar/array, non-str key, a non-mapping
    or an empty key in extra is rejected with InvalidProductError."""
    with pytest.raises(InvalidProductError, match="extra"):
        Provenance(**fields(extra=extra))


def test_extra_converts_numpy_float64_and_tuples() -> None:
    """WP-1.7 AC2: documented conversions: np.float64 becomes float, tuples become lists in JSON."""
    p = Provenance(**fields(extra={"x": np.float64(0.5), "t": (1, 2)}))
    assert json.loads(p.to_json())["extra"] == {"t": [1, 2], "x": 0.5}


def test_extra_is_copied_and_immutable() -> None:
    """WP-1.7 AC2: mutating the dict passed as extra afterwards does not change the provenance,
    and the stored extra cannot be mutated."""
    source: dict[str, Any] = {"a": [1, 2], "b": {"c": 1}}
    p = Provenance(**fields(extra=source))
    before = p.to_json()
    source["a"].append(3)
    source["b"]["c"] = 99
    source["new"] = 1
    assert p.to_json() == before
    with pytest.raises(TypeError):
        p.extra["new"] = 1  # type: ignore[index]
    with pytest.raises(TypeError):
        p.extra["b"]["c"] = 5  # type: ignore[index]
    p.to_dict()["extra"]["b"]["c"] = 7  # the plain copy is independent
    assert p.to_json() == before


def test_frozen_dataclass() -> None:
    """WP-1.7 AC2: assigning to any field raises FrozenInstanceError."""
    p = make_provenance()
    for f in dataclasses.fields(p):
        with pytest.raises(dataclasses.FrozenInstanceError):
            setattr(p, f.name, getattr(p, f.name))
    with pytest.raises((AttributeError, TypeError)):
        p.new_attribute = 1  # type: ignore[attr-defined]


def test_spectra_sorted_unique_and_validated() -> None:
    """WP-1.7 AC2: spectra are stored sorted by id; duplicates, wrong types and non-sequences are
    rejected; the input list is not retained."""
    a, b = SpectrumSource("a", "MIT", "A"), SpectrumSource("b", "MIT", "B")
    source = [b, a]
    p = Provenance(**fields(spectra=source))
    assert p.spectra == (a, b)
    assert isinstance(p.spectra, tuple)
    source.append(SpectrumSource("c", "MIT", "C"))
    assert len(p.spectra) == 2
    for bad in ([a, a], [a, "b"], "ab", {"a": 1}, 5, [{"id": "a"}]):
        with pytest.raises(InvalidProductError, match="spectra"):
            Provenance(**fields(spectra=bad))


@pytest.mark.parametrize("field", ["id", "license", "citation"])
@pytest.mark.parametrize("bad", ["", None, 3, "a\nb", "\ud800"])
def test_spectrum_source_fields_validated(field: str, bad: Any) -> None:
    """WP-1.7 AC2: each spectrum carries a non-empty printable id, licence and citation."""
    kwargs = {"id": "a", "license": "MIT", "citation": "c"}
    kwargs[field] = bad
    with pytest.raises(InvalidProductError):
        SpectrumSource(**kwargs)


def test_spectrum_source_length_boundaries() -> None:
    """WP-1.7 AC2: id 256, licence 128, citation 4096 characters are accepted, one more is not."""
    SpectrumSource("i" * 256, "l" * 128, "c" * 4096)
    for kwargs in (
        {"id": "i" * 257, "license": "l", "citation": "c"},
        {"id": "i", "license": "l" * 129, "citation": "c"},
        {"id": "i", "license": "l", "citation": "c" * 4097},
    ):
        with pytest.raises(InvalidProductError):
            SpectrumSource(**kwargs)


def test_spectrum_source_is_frozen() -> None:
    """WP-1.7 AC2: SpectrumSource cannot be mutated."""
    s = SpectrumSource("a", "MIT", "A")
    with pytest.raises(dataclasses.FrozenInstanceError):
        s.id = "b"  # type: ignore[misc]


# ------------------------------------------------------------------ serialisation


def test_equal_provenance_gives_identical_bytes_regardless_of_key_order() -> None:
    """WP-1.7 AC2: equal provenance gives byte-identical JSON regardless of the key order of the
    mappings it was built from and the order of the spectra."""
    spectra = [SpectrumSource("b", "MIT", "B"), SpectrumSource("a", "MIT", "A")]
    one = Provenance(**fields(spectra=spectra, extra={"x": 1, "y": {"p": 1, "q": 2}, "z": 3}))
    two = Provenance(**fields(spectra=spectra[::-1], extra={"z": 3, "y": {"q": 2, "p": 1}, "x": 1}))
    assert one == two
    assert hash(one) == hash(two)
    assert one.to_json_bytes() == two.to_json_bytes()
    assert one.to_json() == two.to_json()


def test_round_trip_is_byte_identical() -> None:
    """WP-1.7 AC2: dump, load, dump again is byte-identical and the loaded value is equal."""
    p = make_provenance()
    first = p.to_json_bytes()
    loaded = Provenance.from_json(first)
    assert loaded == p
    assert loaded.to_json_bytes() == first
    assert Provenance.from_json(first.decode()) == p
    assert Provenance.from_dict(p.to_dict()) == p
    assert first.endswith(b"\n")
    assert first.isascii()
    assert first.count(b"\n") == 1


def test_loading_accepts_any_key_order_and_whitespace() -> None:
    """WP-1.7 AC2: input key order and whitespace do not matter; output is canonical."""
    p = make_provenance()
    data = p.to_dict()
    shuffled = json.dumps(dict(reversed(list(data.items()))), indent=3)
    assert Provenance.from_json(shuffled).to_json() == p.to_json()


def test_non_ascii_round_trip() -> None:
    """WP-1.7 AC2: non-ASCII text is escaped in the file and round-trips unchanged."""
    p = Provenance(**fields(renderer_name="mitsuba é", extra={"ключ": "値😀"}))
    raw = p.to_json_bytes()
    assert raw.isascii()
    back = Provenance.from_json(raw)
    assert back == p
    assert back.renderer_name == "mitsuba é"
    assert back.extra["ключ"] == "値😀"


def test_equality_distinguishes_json_types_and_other_objects() -> None:
    """WP-1.7 AC2: 1, 1.0 and True in extra are different values (as in the file); comparing with
    another type is NotImplemented-False."""
    values = [Provenance(**fields(extra={"v": v})) for v in (1, 1.0, True)]
    assert len({p.to_json() for p in values}) == 3
    assert values[0] != values[1]
    assert values[0] != values[2]
    assert values[0] != "x"
    assert (values[0] == 1) is False
    assert len({make_provenance(), make_provenance()}) == 1


def test_changing_any_field_changes_equality() -> None:
    """WP-1.7 AC2: provenance equality looks at every field."""
    base = make_provenance()
    for change in (
        {"seed": 8},
        {"renderer_name": "other"},
        {"renderer_version": "9"},
        {"input_documents_hash": "sha256:" + "cd" * 32},
        {"software_name": "x"},
        {"software_version": "9"},
        {"extra": {}},
        {"spectra": ()},
    ):
        assert dataclasses.replace(base, **change) != base


def good_dict() -> dict[str, Any]:
    return make_provenance().to_dict()


def test_loading_rejects_unknown_and_missing_fields() -> None:
    """WP-1.7 AC2: unknown and missing top-level and spectrum fields each give InvalidProductError
    naming them."""
    data = good_dict()
    with pytest.raises(InvalidProductError, match=r"unknown keys.*surprise"):
        Provenance.from_dict({**data, "surprise": 1})
    for key in list(data):
        trimmed = {k: v for k, v in data.items() if k != key}
        with pytest.raises(InvalidProductError, match=f"missing keys.*{key}"):
            Provenance.from_dict(trimmed)
    extra_spectrum = copy.deepcopy(data)
    extra_spectrum["spectra"][0]["doi"] = "x"
    with pytest.raises(InvalidProductError, match=r"spectra\[0\].*doi"):
        Provenance.from_dict(extra_spectrum)
    short_spectrum = copy.deepcopy(data)
    del short_spectrum["spectra"][1]["license"]
    with pytest.raises(InvalidProductError, match=r"spectra\[1\].*license"):
        Provenance.from_dict(short_spectrum)


def test_loading_rejects_wrong_schema_version() -> None:
    """WP-1.7 AC2: a newer version is UnsupportedProductError; zero, negative, string or float
    versions are InvalidProductError."""
    data = good_dict()
    with pytest.raises(UnsupportedProductError, match="newer"):
        Provenance.from_dict({**data, "schema_version": 3})
    for bad in (0, -1, 1, "2", 2.0, None, True):
        with pytest.raises(InvalidProductError, match="schema_version"):
            Provenance.from_dict({**data, "schema_version": bad})


@pytest.mark.parametrize(
    "text",
    ["", "{", "[]", "null", "3", '"x"', "{}", '{"a":1,"a":2}', "NaN", "\ufeff{}", "{'a':1}"],
)
def test_loading_rejects_malformed_json(text: str) -> None:
    """WP-1.7 AC2: malformed or non-object JSON gives InvalidProductError."""
    with pytest.raises(InvalidProductError):
        Provenance.from_json(text)


def test_loading_rejects_bad_bytes_and_duplicate_keys() -> None:
    """WP-1.7 AC2: invalid UTF-8 and duplicate keys inside a real document are rejected."""
    text = make_provenance().to_json()
    with pytest.raises(InvalidProductError, match="UTF-8"):
        Provenance.from_json(text.encode() + b"\xff")
    with pytest.raises(InvalidProductError, match="duplicate"):
        Provenance.from_json(text[:-1] + ',"seed":9}')


def test_loading_rejects_bad_value_types() -> None:
    """WP-1.7 AC2: wrong value types (spectra not a list, spectrum not an object, seed as a float,
    NaN in extra) are InvalidProductError."""
    data = good_dict()
    for change in (
        {"spectra": {}},
        {"spectra": ["x"]},
        {"seed": 1.5},
        {"seed": -1},
        {"seed": "-1"},
        {"extra": []},
        {"extra": {"x": [{"y": float("nan")}]}},
        {"renderer_name": 3},
    ):
        with pytest.raises(InvalidProductError):
            Provenance.from_dict({**data, **change})
    with pytest.raises(InvalidProductError, match="must be a JSON object"):
        Provenance.from_dict([1])
    with pytest.raises(InvalidProductError):
        Provenance.from_json(json.dumps({**data, "extra": {"x": float("nan")}}))


# ------------------------------------------------ writer-facing requirement (AC2)


def test_writers_refuse_a_product_without_provenance(product: Product) -> None:
    """WP-1.7 AC2: the check every writer calls (require_provenance in product.py, also used by the
    ENVI writer) refuses a product with no provenance with MissingProvenanceError, and returns
    the provenance when present."""
    assert require_provenance(product) is product.provenance
    bare = Product(product.layers)
    with pytest.raises(MissingProvenanceError, match="no provenance"):
        require_provenance(bare)
    with pytest.raises(InvalidProductError, match="expected a Product"):
        require_provenance("nope")  # type: ignore[arg-type]
    assert issubclass(MissingProvenanceError, InvalidProductError)


# ----------------------------------------------------------------- properties

text = st.text(st.characters(codec="utf-8", exclude_categories=["C", "Z"]), min_size=1, max_size=12)
json_leaf = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(-(2**53 - 1), 2**53 - 1),
    st.floats(allow_nan=False, allow_infinity=False),
    st.text(st.characters(codec="utf-8", exclude_categories=["C", "Z"]), max_size=10),
)
json_values = st.recursive(
    json_leaf,
    lambda c: st.one_of(st.lists(c, max_size=3), st.dictionaries(text, c, max_size=3)),
    max_leaves=10,
)
sources = st.lists(
    st.builds(SpectrumSource, text, text, text), max_size=4, unique_by=lambda s: s.id
)
provenances = st.builds(
    Provenance,
    renderer_name=text,
    renderer_version=text,
    input_documents_hash=st.binary(min_size=32, max_size=32).map(lambda b: "sha256:" + b.hex()),
    seed=st.integers(0, MAX_SEED),
    spectra=sources,
    extra=st.dictionaries(text, json_values, max_size=4),
)


@PROFILE
@given(provenances)
def test_property_dump_load_inverse_and_canonical(p: Provenance) -> None:
    """WP-1.7 AC2: for generated provenance, load(dump(p)) == p and dumping again gives the same
    bytes."""
    raw = p.to_json_bytes()
    loaded = Provenance.from_json(raw)
    assert loaded == p
    assert loaded.to_json_bytes() == raw


@PROFILE
@given(provenances, st.randoms(use_true_random=False))
def test_property_input_order_does_not_matter(p: Provenance, rnd: Any) -> None:
    """WP-1.7 AC2: rebuilding provenance from shuffled spectra and re-keyed extra gives equal
    bytes."""
    items = list(p.to_dict()["extra"].items())
    rnd.shuffle(items)
    spectra = list(p.spectra)
    rnd.shuffle(spectra)
    again = dataclasses.replace(p, extra=dict(items), spectra=tuple(spectra))
    assert again.to_json_bytes() == p.to_json_bytes()


# ------------------------------------------------- WP-1.7g finding 6: the trust boundary

# Recorded literal for the schema-2 canonical JSON of fixed inputs (software version pinned so
# the text does not move with releases), and its SHA-256. Both are checked against an
# independent encoder written in this file, so the literal is not just the implementation's
# own earlier output.
V2_CANONICAL = (
    '{"extra":{"a":{"n":9007199254740991,"s":"\\u5024"},"z":[1.5,1e-05,400.0,true,null,-0.0]},'
    '"input_documents_hash":"sha256:' + "0f" * 32 + '","renderer_name":"mitsuba",'
    '"renderer_version":"3.5.0","schema_version":2,'
    '"seed":"340282366920938463463374607431768211455","software_name":"orss",'
    '"software_version":"1.2.3","spectra":[{"citation":"A","id":"usgs:a","license":"MIT"},'
    '{"citation":"B \\u00e9 \\ud83d\\ude00","id":"usgs:b","license":"CC0-1.0"}]}'
)
V2_SHA256 = "9d14499178783153d879adaf8a86d92bb6e680312996c7abff0b7b1bb274168d"


def v2_provenance() -> Provenance:
    return Provenance(
        software_version="1.2.3",
        renderer_name="mitsuba",
        renderer_version="3.5.0",
        input_documents_hash="sha256:" + "0f" * 32,
        seed=MAX_SEED,
        spectra=(
            SpectrumSource("usgs:b", "CC0-1.0", "B \u00e9 \U0001f600"),
            SpectrumSource("usgs:a", "MIT", "A"),
        ),
        extra={"z": [1.5, 1e-05, 400.0, True, None, -0.0], "a": {"n": 2**53 - 1, "s": "\u5024"}},
    )


def encode_independently(value: Any) -> str:
    """Canonical JSON written from the rules alone (no ``json`` module): object keys sorted by
    code point, no whitespace, strings escaped as ASCII with surrogate pairs, floats by repr."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return repr(value)
    if isinstance(value, str):
        out = ['"']
        for ch in value:
            code = ord(ch)
            if ch == '"' or ch == "\\":
                out.append("\\" + ch)
            elif code < 0x20 or code > 0x7E or code == 0x7F:
                if code >= 0x10000:
                    code -= 0x10000
                    out.append(f"\\u{0xD800 + (code >> 10):04x}\\u{0xDC00 + (code & 0x3FF):04x}")
                else:
                    out.append(f"\\u{code:04x}")
            else:
                out.append(ch)
        out.append('"')
        return "".join(out)
    if isinstance(value, list):
        return "[" + ",".join(encode_independently(v) for v in value) + "]"
    return (
        "{"
        + ",".join(
            f"{encode_independently(k)}:{encode_independently(value[k])}" for k in sorted(value)
        )
        + "}"
    )


def test_canonical_json_is_stable_against_a_recorded_literal_and_hash() -> None:
    """WP-1.7g finding 6: the schema-2 canonical JSON of fixed inputs equals a recorded literal,
    an independent re-implementation of the encoding, and a recorded SHA-256 (a stable content
    hash for provenance)."""
    text = v2_provenance().to_json()
    assert text == V2_CANONICAL
    assert text == encode_independently(v2_provenance().to_dict())
    assert hashlib.sha256(text.encode("ascii")).hexdigest() == V2_SHA256
    assert Provenance.from_json(V2_CANONICAL) == v2_provenance()
    assert v2_provenance().to_json_bytes() == V2_CANONICAL.encode("ascii") + b"\n"


@pytest.mark.parametrize(
    "bad", ["\x1b[2J", "\u202e", "\u2066x", "two\nlines", "\x00", "\x7f", "\u200b", "\u2028"]
)
def test_extra_strings_at_any_depth_follow_the_text_rule(bad: str) -> None:
    """WP-1.7g finding 6: terminal escape sequences, bidirectional overrides and other control
    characters are refused in ``extra`` string *values* at any depth, as they are in keys."""
    for extra in ({"a": bad}, {"a": [{"b": [bad]}]}, {"a": {"b": {"c": bad}}}):
        with pytest.raises(InvalidProductError, match=r"extra.*printable"):
            Provenance(**fields(extra=extra))
    with pytest.raises(InvalidProductError, match=r"extra key.*printable"):
        Provenance(**fields(extra={bad: 1}))
    data = good_dict()
    data["extra"] = {"note": [bad]}
    with pytest.raises(InvalidProductError, match=r"extra\.note\[0\]"):
        Provenance.from_json(json.dumps(data))


def test_extra_integers_are_limited_to_the_exact_double_range() -> None:
    """WP-1.7g finding 6: 2**53 - 1 is accepted in ``extra`` (both signs, at depth), 2**53 is
    refused at construction and on load, and the message says to use a string."""
    limit = 2**53 - 1
    p = Provenance(**fields(extra={"hi": limit, "lo": -limit, "deep": [{"n": limit}]}))
    assert Provenance.from_json(p.to_json()) == p
    for bad in (limit + 1, -limit - 1, 2**64, 2**128):
        for extra in ({"n": bad}, {"a": [[bad]]}):
            with pytest.raises(InvalidProductError, match=r"extra.*decimal strings"):
                Provenance(**fields(extra=extra))
    data = good_dict()
    data["extra"] = {"n": limit + 1}
    with pytest.raises(InvalidProductError, match="decimal strings"):
        Provenance.from_json(json.dumps(data))
    assert Provenance(**fields(extra={"n": str(2**64)})).extra["n"] == str(2**64)


def test_extra_depth_is_32_levels_with_extra_as_level_one() -> None:
    """WP-1.7g finding 6: code and documentation agree: ``extra`` may nest 32 levels counting
    itself; 32 is accepted, 33 is refused (also through a file), and a limit file survives
    a round trip with the envelope."""

    def levels(n: int) -> dict[str, Any]:
        value: dict[str, Any] = {}
        for _ in range(n - 1):
            value = {"k": value}
        return value

    p = Provenance(**fields(extra=levels(32)))
    assert Provenance.from_json(p.to_json()) == p
    with pytest.raises(InvalidProductError, match="nesting deeper than 32"):
        Provenance(**fields(extra=levels(33)))
    data = good_dict()
    data["extra"] = levels(33)
    with pytest.raises(InvalidProductError, match="nesting deeper than 32"):
        Provenance.from_json(json.dumps(data))
    assert "32 levels" in (Provenance.__doc__ or "")


@pytest.mark.parametrize("seed", [0, 1, 2**53, 2**53 + 1, 2**64, MAX_SEED])
def test_seed_is_written_as_a_decimal_string_and_read_back(seed: int) -> None:
    """WP-1.7g finding 6: whatever its size, the seed is a JSON string of decimal digits (so a
    JavaScript parser cannot round it), and loads back to the same int; no JSON number in the
    file is above 2**53 - 1."""
    p = Provenance(**fields(seed=seed))
    text = p.to_json()
    assert f'"seed":"{seed}"' in text
    assert json.loads(text)["seed"] == str(seed)
    assert Provenance.from_json(text).seed == seed
    numbers: list[int] = []
    json.loads(text, parse_int=lambda t: numbers.append(int(t)) or 0)
    assert all(abs(n) <= 2**53 - 1 for n in numbers)


def test_seed_bounds_exactly_two_to_the_128() -> None:
    """WP-1.7g finding 6: 2**128 - 1 is accepted (constructor and file); 2**128 is refused in
    both."""
    assert Provenance.from_json(Provenance(**fields(seed=2**128 - 1)).to_json()).seed == 2**128 - 1
    with pytest.raises(InvalidProductError, match="seed"):
        Provenance(**fields(seed=2**128))
    data = good_dict()
    data["seed"] = str(2**128)
    with pytest.raises(InvalidProductError, match=r"seed.*2\*\*128"):
        Provenance.from_dict(data)
    data["seed"] = str(2**128 - 1)
    assert Provenance.from_dict(data).seed == 2**128 - 1


@pytest.mark.parametrize("bad", [7, 7.0, 2**64, True, None, [7]])
def test_seed_as_a_json_number_is_refused_with_the_format_explained(bad: Any) -> None:
    """WP-1.7g finding 6: a seed that is not a string is refused on load, with a message that
    says it must be a string of decimal digits."""
    data = good_dict()
    data["seed"] = bad
    with pytest.raises(InvalidProductError, match=r"seed must be a JSON string of decimal digits"):
        Provenance.from_dict(data)


@pytest.mark.parametrize(
    "bad", ["", "-1", "+1", "01", "00", " 1", "1 ", "1.0", "1e3", "0x10", "1_0", "٣", "1" * 40]
)
def test_seed_string_must_be_canonical_decimal(bad: str) -> None:
    """WP-1.7g finding 6: only canonical decimal strings (no sign, spaces, leading zeros,
    other digit systems or separators; at most 39 digits) are accepted."""
    data = good_dict()
    data["seed"] = bad
    with pytest.raises(InvalidProductError, match="canonical decimal string"):
        Provenance.from_dict(data)


def test_spectra_are_sorted_by_id_not_by_licence_or_citation() -> None:
    """WP-1.7g finding 6: the id decides the order. Ids b, a, c with licences AAA, ZZZ, MMM
    would order b, c, a by licence (and by citation 1, 3, 2: b, c, a) but are a, b, c by id."""
    b = SpectrumSource("b", "AAA", "1")
    a = SpectrumSource("a", "ZZZ", "3")
    c = SpectrumSource("c", "MMM", "2")
    p = Provenance(**fields(spectra=[b, a, c]))
    assert [s.id for s in p.spectra] == ["a", "b", "c"]
    assert sorted(p.spectra, key=lambda s: s.license) != list(p.spectra)
    assert [s["id"] for s in json.loads(p.to_json())["spectra"]] == ["a", "b", "c"]
    data = good_dict()
    data["spectra"] = [s.to_dict() for s in (b, a, c)]
    assert [s.id for s in Provenance.from_dict(data).spectra] == ["a", "b", "c"]
