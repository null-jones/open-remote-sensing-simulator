"""WP-1.2b: the JSON and YAML value counts agree; surrogates are rejected by every YAML parser."""

import importlib.util
import json
from typing import Any

import pytest
import yaml

from orss.errors import SpecLoadError
from orss.services.specs import serialization
from orss.services.specs.serialization import MAX_NODES, parse_json, parse_yaml
from orss.specs.codes import IssueCode


def outcome(parse: Any, text: str) -> str:
    try:
        parse(text)
    except SpecLoadError as exc:
        return exc.issues[0].code.value
    return "ok"


@pytest.mark.parametrize("empties", [0, 1, 150_000, MAX_NODES - 3, MAX_NODES - 2, MAX_NODES])
def test_json_and_yaml_count_empty_containers_the_same(empties: int) -> None:
    """WP-1.2b: n empty lists in a list count as n values in JSON and in YAML.

    The root mapping, the list holding them and the n empty lists are n + 2 values, so exactly
    MAX_NODES - 2 empty lists are accepted, by both formats (JSON used to count each twice and
    refused 150 000).
    """
    items = ",".join(["[]"] * empties)
    json_text = '{"x":[' + items + "]}"
    yaml_text = "x: [" + items + "]\n"
    expected = "ok" if empties + 2 <= MAX_NODES else "too_large"
    assert outcome(parse_json, json_text) == expected
    assert outcome(parse_yaml, yaml_text) == expected


@pytest.mark.parametrize(
    ("json_text", "yaml_text", "values"),
    [
        ("[]", "[]", 1),
        ('{"a": {}}', "a: {}", 2),
        ('{"a": [1, 2, 3], "b": {"c": []}}', "a: [1, 2, 3]\nb: {c: []}", 7),
        ("[[], [[]], {}]", "[[], [[]], {}]", 5),
        ('{"a": [ ]}', "a: [ ]", 2),
    ],
)
def test_value_counts_match_for_small_documents(
    json_text: str, yaml_text: str, values: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WP-1.2b: a document of ``values`` values is accepted at exactly that limit, in both."""
    for limit in (values, values - 1):
        monkeypatch.setattr(serialization, "MAX_NODES", limit)
        expected = "ok" if values <= limit else "too_large"
        assert outcome(parse_json, json_text) == expected
        assert outcome(parse_yaml, yaml_text) == expected


def test_scalars_and_nested_empties_count_one_each(monkeypatch: pytest.MonkeyPatch) -> None:
    """WP-1.2b: scalars count once; a non-empty container counts once, not once per child."""
    text = json.dumps({"x": [[1], [], [2, 3], {}]})
    values = 9  # root, x, [1], 1, [], [2, 3], 2, 3, {}
    monkeypatch.setattr(serialization, "MAX_NODES", values)
    assert outcome(parse_json, text) == "ok"
    monkeypatch.setattr(serialization, "MAX_NODES", values - 1)
    assert outcome(parse_json, text) == "too_large"


# --------------------------------------------------------------------------- pure-Python YAML


@pytest.fixture
def pure() -> Any:
    """A copy of the serialisation module on PyYAML's pure-Python loader (like the parity test)."""
    if not hasattr(yaml, "CSafeLoader"):  # pragma: no cover - libyaml is normally present
        pytest.skip("libyaml is not available, so the pure-Python parser is already in use")
    patch = pytest.MonkeyPatch()
    try:
        patch.delattr(yaml, "CSafeLoader")
        spec = importlib.util.spec_from_file_location(
            "_orss_pure_surrogates", serialization.__file__
        )
        assert spec is not None
        assert spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        patch.undo()
    assert module._CoreLoader.__mro__[1] is yaml.SafeLoader
    return module


@pytest.mark.parametrize(
    ("text", "path"),
    [
        ('a: "\\ud800"\n', "/a"),
        ('"\\udc00k": 1\n', None),
        ("a: x\ud800\n", ""),
        ('a: {b: "x\\udfffy"}\n', "/a/b"),
        ('? "\\ud800"\n: 1\n', None),
        ("- 'ok'\n- \"\\ud83d\"\n", "/1"),
    ],
)
def test_pure_python_parser_rejects_unpaired_surrogates(
    pure: Any, text: str, path: str | None
) -> None:
    """WP-1.2b: without libyaml, escaped and raw unpaired surrogates are invalid_unicode.

    This is the pure-Python path of the surrogate check (``_check_string``), which the default
    run never reaches because libyaml rejects escaped surrogates itself.
    """
    with pytest.raises(SpecLoadError) as caught:
        pure.parse_yaml(text)
    (issue,) = caught.value.issues
    assert issue.code is IssueCode.INVALID_UNICODE
    if path is not None:
        assert issue.path.startswith(path)
        assert issue.path == path or "\\ud800" in issue.path or path == ""


def test_pure_python_parser_accepts_astral_characters(pure: Any) -> None:
    """WP-1.2b: an escaped astral character (an emoji) is ordinary text in the pure parser too."""
    assert pure.parse_yaml('a: "\\U0001F600"\n').data == {"a": "\U0001f600"}
