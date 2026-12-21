"""Provenance block (WP-1.7 AC2, AC7)."""

from __future__ import annotations

import copy
import dataclasses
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
from orss.io.provenance import MAX_SEED
from orss.io.zarr_io import require_provenance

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
    + '","renderer_name":"analytic","renderer_version":"0.1","schema_version":1,"seed":7,'
    '"software_name":"orss","software_version":"VERSION","spectra":['
    '{"citation":"Meerdink et al. (2019)","id":"ecostress:0001","license":"CC-BY-4.0"},'
    '{"citation":"Kokaly et al. (2017), USGS splib07","id":"usgs:grass_1","license":"CC0-1.0"}]}'
)


def fields(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "renderer_name": "analytic",
        "renderer_version": "0.1",
        "input_documents_hash": "sha256:abc",
        "seed": 1,
    }
    base.update(overrides)
    return base


def test_construction_and_defaults() -> None:
    """WP-1.7 AC2: a typed block with schema version, software, renderer, hash, seed, spectra and
    extra; software defaults to orss and its installed version."""
    p = Provenance(**fields())
    assert p.schema_version == PROVENANCE_SCHEMA_VERSION == 1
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


@pytest.mark.parametrize("bad", ["", " ", "a b", "a\n", "é", None, 5, "x" * 257, "\x7f", "tab\tx"])
def test_hash_validated(bad: Any) -> None:
    """WP-1.7 AC2: the content hash is 1-256 printable ASCII characters without spaces."""
    with pytest.raises(InvalidProductError, match="input_documents_hash"):
        Provenance(**fields(input_documents_hash=bad))
    assert Provenance(**fields(input_documents_hash="x" * 256)).input_documents_hash == "x" * 256


def test_seed_boundaries() -> None:
    """WP-1.7 AC2: 0 and 2**128-1 are valid seeds; negative, 2**128, floats, bools and numpy
    integers are rejected."""
    assert Provenance(**fields(seed=0)).seed == 0
    assert Provenance(**fields(seed=MAX_SEED)).seed == MAX_SEED
    for bad in (-1, MAX_SEED + 1, 1.0, True, np.int64(3), "7", None):
        with pytest.raises(InvalidProductError, match="seed"):
            Provenance(**fields(seed=bad))


@pytest.mark.parametrize("version", [0, 2, -1, "1", 1.0, True, None])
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
        {"input_documents_hash": "sha256:00"},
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
        Provenance.from_dict({**data, "schema_version": 2})
    for bad in (0, -1, "1", 1.0, None, True):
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
    """WP-1.7 AC2: the check every writer calls (require_provenance in zarr_io, also used by the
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
    st.integers(-(2**128), 2**128),
    st.floats(allow_nan=False, allow_infinity=False),
    st.text(st.characters(codec="utf-8"), max_size=10),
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
    input_documents_hash=st.text(
        st.characters(min_codepoint=33, max_codepoint=126), min_size=1, max_size=40
    ),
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
