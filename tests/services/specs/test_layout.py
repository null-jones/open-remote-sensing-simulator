"""WP-2.0c: editing a document's text keeps its comments and layout."""

import difflib
from pathlib import Path
from typing import Any

import pytest
import yaml
from hypothesis import given, settings
from hypothesis import strategies as st

from orss.services.projects.patching import apply_json_patch, apply_merge_patch
from orss.services.projects.textpatch import patch_text
from orss.services.specs.layout import comment_lines, plain, read_tree, render
from orss.services.specs.serialization import parse_yaml

REPO = Path(__file__).resolve().parents[3]
EXAMPLES = sorted((REPO / "examples").rglob("*.yaml"))


def _data(text: str) -> Any:
    return parse_yaml(text).data


def _patched(text: str, patch: object, *, merge: bool = False) -> str:
    """Apply ``patch`` to the text and require that it says what the patch says."""
    apply = apply_merge_patch if merge else apply_json_patch
    expected = apply(_data(text), patch)
    new = patch_text(
        text, patch, _data(text), patch_format="merge_patch" if merge else "json_patch"
    )
    assert new is not None
    assert _data(new) == expected, new
    return new


def _changed(before: str, after: str) -> tuple[list[str], list[str]]:
    """``(lines removed, lines added)``."""
    diff = difflib.unified_diff(before.splitlines(), after.splitlines(), n=0, lineterm="")
    body = [line for line in list(diff)[2:] if not line.startswith("@@")]
    return (
        [line[1:] for line in body if line.startswith("-")],
        [line[1:] for line in body if line.startswith("+")],
    )


def _paths(data: Any, path: str = "") -> list[tuple[str, Any]]:
    found = [(path, data)] if path else []
    if isinstance(data, dict):
        for key, value in data.items():
            found += _paths(value, f"{path}/{key.replace('~', '~0').replace('/', '~1')}")
    elif isinstance(data, list):
        for index, value in enumerate(data):
            found += _paths(value, f"{path}/{index}")
    return found


MAX_ENTRIES_TRIED = 40
"""Entries of one example that are each patched: the generated examples have thousands, and a
patch costs several readings of the whole document. Taken evenly through the document."""


def _sample(found: list[tuple[str, Any]]) -> list[tuple[str, Any]]:
    return found[:: max(1, -(-len(found) // MAX_ENTRIES_TRIED))]


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.name)
def test_every_example_is_read_and_written_byte_for_byte(path: Path) -> None:
    """AC1: every example document survives the editor unchanged."""
    text = path.read_text("utf-8")
    tree = read_tree(text)
    assert plain(tree.root.node) == _data(text)
    assert render(tree) == text


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.name)
def test_replacing_any_value_of_an_example_changes_its_line_only(path: Path) -> None:
    """AC1: one value patched, one line changed, its comment kept."""
    text = path.read_text("utf-8")
    for pointer, value in _sample(_paths(_data(text))):
        if isinstance(value, dict | list):
            continue
        new = _patched(text, [{"op": "replace", "path": pointer, "value": "changed"}])
        removed, added = _changed(text, new)
        # A value written over several lines becomes one.
        assert removed, (pointer, added)
        assert len(added) == 1, (pointer, removed, added)
        assert removed[0].partition("#")[2] == added[0].partition("#")[2], pointer


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.name)
def test_removing_any_entry_of_an_example_keeps_the_rest(path: Path) -> None:
    """AC1: removal takes the entry's lines (and its comment) and nothing else."""
    text = path.read_text("utf-8")
    for pointer, _ in _sample(_paths(_data(text))):
        new = _patched(text, [{"op": "remove", "path": pointer}])
        removed, added = _changed(text, new)
        # At most one line is rewritten: the brackets of a flow collection, the key left with
        # an empty collection, or the "- " that the next key of a list item moves up to.
        assert len(added) <= 1, (pointer, added)
        assert len(removed) >= len(added), pointer


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.name)
def test_adding_to_any_collection_of_an_example_adds_lines_only(path: Path) -> None:
    """AC1: a new entry is inserted; a flow collection changes its own line."""
    text = path.read_text("utf-8")
    for pointer, value in [("", _data(text)), *_sample(_paths(_data(text)))]:
        if isinstance(value, dict):
            operation = {"op": "add", "path": f"{pointer}/zz_new", "value": 1}
        elif isinstance(value, list):
            operation = {"op": "add", "path": f"{pointer}/-", "value": 1}
        else:
            continue
        removed, added = _changed(text, _patched(text, [operation]))
        assert len(removed) <= 1, (pointer, removed)
        if removed and len(added) == 2:
            # A flow collection over several lines: the entry gets a line of its own, the
            # last one gains a comma and the closing bracket moves down.
            assert added[0] == removed[0][:-1] + ",", (pointer, removed, added)
            assert added[1].strip() in ("zz_new: 1" + removed[0][-1], "1" + removed[0][-1])
        else:
            assert len(added) == 1, (pointer, removed, added)


DOCUMENT = """\
# A header: stays whatever is removed.

title: café 🚗   # non-ASCII, and a comment beside it
# about notes
notes: |
  line one
  # not a comment

  line three
# about the list
items:
  # about alpha
  - name: alpha     # beside alpha
    size: [1, 2, 3]
  # about beta
  - name: beta
    size:
    - 4
    - - 5           # nested
      - 6
        # under six

# a section of its own

  # about gamma
  - {name: gamma, size: []}
flow: [one,   # about one
       two,   # about two
       three]
map: {a: 1, "b c": 'two', d: {e: 1.50}}
quoted: "x # y"
empty:
end: 1
# the last word
"""


def _edit(patch: list[dict[str, Any]]) -> tuple[list[str], list[str]]:
    return _changed(DOCUMENT, _patched(DOCUMENT, patch))


def test_the_test_document_is_written_byte_for_byte() -> None:
    assert render(read_tree(DOCUMENT)) == DOCUMENT


@pytest.mark.parametrize(
    ("patch", "removed", "added"),
    [
        (
            {"op": "replace", "path": "/title", "value": "thé"},
            ["title: café 🚗   # non-ASCII, and a comment beside it"],
            ["title: thé   # non-ASCII, and a comment beside it"],
        ),
        (
            {"op": "replace", "path": "/items/1/size/1/0", "value": 7},
            ["    - - 5           # nested"],
            ["    - - 7           # nested"],
        ),
        (
            {"op": "replace", "path": "/map/d/e", "value": 2.5},
            ["map: {a: 1, \"b c\": 'two', d: {e: 1.50}}"],
            ["map: {a: 1, \"b c\": 'two', d: {e: 2.5}}"],
        ),
        (
            {"op": "replace", "path": "/map/b c", "value": "three"},
            ["map: {a: 1, \"b c\": 'two', d: {e: 1.50}}"],
            ["map: {a: 1, \"b c\": 'three', d: {e: 1.50}}"],
        ),
        (
            {"op": "replace", "path": "/notes", "value": "new\ntext\n"},
            ["  line one", "  # not a comment", "", "  line three"],
            ["  new", "  text"],
        ),
        (
            {"op": "replace", "path": "/quoted", "value": "z # w"},
            ['quoted: "x # y"'],
            ['quoted: "z # w"'],
        ),
        ({"op": "replace", "path": "/empty", "value": 3}, ["empty:"], ["empty: 3"]),
        ({"op": "add", "path": "/items/2/size/-", "value": 9}, None, None),
        (
            {"op": "add", "path": "/flow/-", "value": "four"},
            ["       three]"],
            ["       three,", "       four]"],
        ),
        (
            {"op": "add", "path": "/flow/1", "value": "mid"},
            [],
            ["       mid,"],
        ),
        ({"op": "remove", "path": "/flow/1"}, ["       two,   # about two"], []),
        (
            {"op": "remove", "path": "/items/0"},
            [
                "  # about alpha",
                "  - name: alpha     # beside alpha",
                "    size: [1, 2, 3]",
            ],
            [],
        ),
        (
            {"op": "remove", "path": "/items/0/name"},
            ["  - name: alpha     # beside alpha", "    size: [1, 2, 3]"],
            ["  - size: [1, 2, 3]"],
        ),
        (
            {"op": "remove", "path": "/items/1/size/1/1"},
            ["      - 6", "        # under six"],
            [],
        ),
        (
            {"op": "remove", "path": "/items/2"},
            ["  # about gamma", "  - {name: gamma, size: []}"],
            [],
        ),
        (
            {"op": "remove", "path": "/notes"},
            ["# about notes", "notes: |", "  line one", "  # not a comment", "", "  line three"],
            [],
        ),
        ({"op": "move", "from": "/end", "path": "/finish"}, ["end: 1"], ["finish: 1"]),
    ],
    ids=lambda value: (
        value.get("op", "") + value.get("path", "") if isinstance(value, dict) else ""
    ),
)
def test_a_patch_changes_the_expected_lines(
    patch: dict[str, Any], removed: list[str] | None, added: list[str] | None
) -> None:
    """AC1: nested lists, flow style, multi-line strings, comments everywhere, non-ASCII."""
    found = _edit([patch])
    if removed is not None:
        assert found == (removed, added)


def test_a_moved_entry_takes_its_comments() -> None:
    new = _patched(DOCUMENT, [{"op": "move", "from": "/items/0", "path": "/items/1"}])
    lines = new.splitlines()
    at = lines.index("  # about alpha")
    assert lines[at + 1 : at + 3] == ["  - name: alpha     # beside alpha", "    size: [1, 2, 3]"]
    assert lines.index("  # about beta") < at
    assert sorted(lines) == sorted(DOCUMENT.splitlines())


def test_a_moved_entry_is_indented_for_its_new_place() -> None:
    new = _patched(DOCUMENT, [{"op": "move", "from": "/items/0", "path": "/map2"}])
    assert "map2:" in new
    new = _patched(DOCUMENT, [{"op": "move", "from": "/end", "path": "/items/0/end"}])
    assert "    end: 1\n" in new


def test_replacing_a_whole_list_keeps_the_items_that_stay() -> None:
    items = _data(DOCUMENT)["items"]
    new = _patched(
        DOCUMENT, [{"op": "replace", "path": "/items", "value": [items[1], {"name": "d"}]}]
    )
    assert "# about beta" in new
    assert "# about alpha" not in new


@pytest.mark.parametrize(
    "patch",
    [
        [{"op": "replace", "path": "/items/0/size", "value": {"w": [1, {"x": None}]}}],
        [{"op": "replace", "path": "/items", "value": []}],
        [{"op": "replace", "path": "/items", "value": "none"}],
        [{"op": "replace", "path": "/notes", "value": {"a": "b"}}],
        [{"op": "replace", "path": "/notes", "value": " leading space\n"}],
        [{"op": "replace", "path": "/notes", "value": "kept\n\n\n"}],
        [{"op": "replace", "path": "/notes", "value": "no end"}],
        [{"op": "replace", "path": "/title", "value": [["a"], ["b"]]}],
        [{"op": "replace", "path": "/end", "value": {"k": 1}}],
        [{"op": "replace", "path": "/empty", "value": [{"k": 1}]}],
        [{"op": "add", "path": "/items/2/size/-", "value": {"k": [1]}}],
        [{"op": "add", "path": "/items/-", "value": {"name": "a\nb", "size": {"deep": {}}}}],
        [{"op": "add", "path": "/map/new", "value": [1, {"a": "yes"}]}],
        [{"op": "add", "path": "/items/1/size/1/-", "value": [1, [2]]}],
        [{"op": "copy", "from": "/items/1", "path": "/items/0"}],
        [{"op": "move", "from": "/items/0/size", "path": "/flow/0"}],
        [{"op": "move", "from": "/flow/0", "path": "/items/0/size/-"}],
        [{"op": "move", "from": "/map/d", "path": "/d"}],
        [{"op": "test", "path": "/end", "value": 1}],
        [{"op": "remove", "path": "/map/a"}, {"op": "remove", "path": "/map/b c"}],
        [{"op": "add", "path": "", "value": {"title": "only", "end": 1}}],
    ],
    ids=str,
)
def test_awkward_patches_say_what_they_should(patch: list[dict[str, Any]]) -> None:
    _patched(DOCUMENT, patch)


@pytest.mark.parametrize(
    "patch",
    [
        {"title": None, "map": {"a": 2, "new": {"x": 1, "y": None}}},
        {"items": [{"name": "beta"}], "end": {"now": "a mapping"}},
        {"flow": None, "extra": 5},
    ],
    ids=str,
)
def test_merge_patches(patch: dict[str, Any]) -> None:
    new = _patched(DOCUMENT, patch, merge=True)
    assert "# about notes" in new


@pytest.mark.parametrize(
    "text",
    [
        "{a: 1, b: [2, 3]}  # all in braces\n",
        "---\n# start\n{a: 1,\n # about b\n b: 2,\n}\n...\n",
        "a:\n- b: 1\n  c: 2\n-\n  b: 3\n- - 4\n  - 5\nd: !!str 6\ne: plain\n  over two lines\n",
        "a:\n  - >-\n    folded\n    text\n  - |+\n    kept\n\nb: 2\n",
    ],
)
def test_other_layouts(text: str) -> None:
    assert render(read_tree(text)) == text
    for pointer, value in _sample(_paths(_data(text))):
        _patched(text, [{"op": "remove", "path": pointer}]) if pointer != "/a" else None
        if not isinstance(value, dict | list):
            _patched(text, [{"op": "replace", "path": pointer, "value": "v"}])


@pytest.mark.parametrize("text", ["? a\n: 1\n", "a: [b: 1]\n", "- 1\n"])
def test_a_layout_that_cannot_be_edited_is_said_so(text: str) -> None:
    """The caller then stores the canonical form."""
    assert patch_text(text, [], _data(text)) is None


def test_comments_are_found_between_values_only() -> None:
    assert list(comment_lines("a: '# no'  # yes\n# also\n")) == ["# yes", "# also"]
    assert list(comment_lines("a: 1\n")) == []


# ---------------------------------------------------------------------- random documents


_SCALARS = st.one_of(
    st.integers(-1000, 1000),
    st.floats(allow_nan=False, allow_infinity=False, width=32),
    st.booleans(),
    st.none(),
    st.text(alphabet="ab: #-é🚗'\"[]{},|>&*!", max_size=8),
)
_KEYS = st.text(alphabet="abcxyzé _-", min_size=1, max_size=5)
_VALUES = st.recursive(
    _SCALARS,
    lambda inner: st.one_of(st.lists(inner, max_size=3), st.dictionaries(_KEYS, inner, max_size=3)),
    max_leaves=10,
)
_DOCUMENTS = st.dictionaries(_KEYS, _VALUES, min_size=1, max_size=4)


def _scalar_text(value: object) -> str:
    dumped: str = yaml.safe_dump([value], default_flow_style=True, width=10**6, allow_unicode=True)
    return dumped.strip()[1:-1]


class _Writer:
    """Writes data as YAML in a random mix of styles, with numbered comments, and records the
    lines of each entry (its own comment included)."""

    def __init__(self, draw: st.DataObject) -> None:
        self.draw = draw
        self.lines: list[str] = []
        self.spans: dict[str, tuple[int, int]] = {}
        self.count = 0

    def chance(self) -> bool:
        return self.draw.draw(st.booleans())

    def comment(self) -> str:
        self.count += 1
        return f"# c{self.count}"

    def flow(self, value: object) -> str:
        if isinstance(value, dict):
            inner = ", ".join(f"{_scalar_text(k)}: {self.flow(v)}" for k, v in value.items())
            return "{" + inner + "}"
        if isinstance(value, list):
            return "[" + ", ".join(self.flow(v) for v in value) + "]"
        return _scalar_text(value)

    def block(self, value: Any, indent: int, path: str) -> None:
        pad = " " * indent
        pairs = value.items() if isinstance(value, dict) else enumerate(value)
        for key, item in pairs:
            if self.chance():
                self.lines += [pad + self.comment() + " free", ""]
            start = len(self.lines)
            if self.chance():
                self.lines.append(pad + self.comment())
            here = f"{path}/{key}"
            marker = f"{_scalar_text(key)}:" if isinstance(value, dict) else "-"
            beside = f"  {self.comment()}" if self.chance() else ""
            if isinstance(item, dict | list) and item and self.chance():
                self.lines.append(f"{pad}{marker}{beside}")
                self.block(item, indent + 2, here)
            else:
                self.lines.append(f"{pad}{marker} {self.flow(item)}{beside}")
            self.spans[here] = (start, len(self.lines))


def _written(draw: st.DataObject, data: dict[str, Any]) -> tuple[str, "_Writer"]:
    writer = _Writer(draw)
    writer.block(data, 0, "")
    text = "\n".join(writer.lines) + "\n"
    assert _data(text) == data, text
    return text, writer


def _operation(draw: st.DataObject, data: dict[str, Any]) -> dict[str, Any]:
    paths = [("", data), *_paths(data)]
    name = draw.draw(st.sampled_from(["replace", "add", "remove", "move", "copy"]))
    if name == "add":
        where, box = draw.draw(st.sampled_from([p for p in paths if isinstance(p[1], dict | list)]))
        if isinstance(box, dict):
            key = draw.draw(_KEYS)
        else:
            key = str(draw.draw(st.integers(0, len(box))))
        return {"op": "add", "path": f"{where}/{key}", "value": draw.draw(_VALUES)}
    if len(paths) == 1:
        return {"op": "add", "path": "/new", "value": 1}
    source, _ = draw.draw(st.sampled_from(paths[1:]))
    if name == "remove":
        return {"op": "remove", "path": source}
    if name == "replace":
        return {"op": "replace", "path": source, "value": draw.draw(_VALUES)}
    return {"op": name, "from": source, "path": "/moved"}


@settings(max_examples=300, deadline=None, derandomize=True)
@given(data=_DOCUMENTS, draw=st.data())
def test_any_patch_of_any_document_says_what_the_patch_says(
    data: dict[str, Any], draw: st.DataObject
) -> None:
    """AC2: the parsed result equals the patch applied to the parsed data."""
    text, _ = _written(draw, data)
    assert render(read_tree(text)) == text
    operations: list[dict[str, Any]] = []
    now = data
    for _ in range(draw.draw(st.integers(1, 4))):
        operations.append(_operation(draw, now))
        now = apply_json_patch(data, operations)
        if not now:
            return
    new = patch_text(text, operations, data)
    assert new is not None
    assert _data(new) == now, (text, operations, new)


@settings(max_examples=300, deadline=None, derandomize=True)
@given(data=_DOCUMENTS, draw=st.data())
def test_lines_of_untouched_entries_are_identical(
    data: dict[str, Any], draw: st.DataObject
) -> None:
    """AC2: one operation leaves every line outside its entry as it was."""
    text, writer = _written(draw, data)
    paths = [p for p, _ in _paths(data)]
    target = draw.draw(st.sampled_from(paths))
    name = draw.draw(st.sampled_from(["replace", "remove"]))
    operation: dict[str, Any] = {"op": name, "path": target}
    if name == "replace":
        operation["value"] = draw.draw(_SCALARS)
    if not apply_json_patch(data, [operation]):
        return
    new = _patched(text, [operation]).splitlines()
    old = text.splitlines()
    # The span of the target; if it is written in brackets on the line of an ancestor, that
    # ancestor's.
    where = target
    parent = target.rsplit("/", 1)[0]
    if (
        name == "remove"
        and parent
        and not dict(_paths(apply_json_patch(data, [operation])))[parent]
    ):
        where = parent  # emptied: its key line says so
    while where not in writer.spans:
        where = where.rsplit("/", 1)[0]
    start, end = writer.spans[where]
    assert new[:start] == old[:start], (text, operation, new)
    rest = old[end:]
    if rest:
        assert new[-len(rest) :] == rest, (text, operation, new)


def test_a_long_list_replaced_is_aligned_in_bounded_time() -> None:
    """A hostile pair of lists must not make the matching quadratic."""
    old = [i % 2 for i in range(9000)]
    text = f"a: {old}  # keep\n"
    new = _patched(text, [{"op": "replace", "path": "/a", "value": [2, *old[1:-1], 3]}])
    assert new.endswith("  # keep\n")


def test_a_new_block_keeps_the_old_indentation_so_a_comment_stays_outside() -> None:
    text = "a: |-\n    old\n  # after\nb: 1\n"
    new = _patched(text, [{"op": "replace", "path": "/a", "value": "new"}])
    assert new == "a: |-\n    new\n  # after\nb: 1\n"


# The text leaves fields at their default out; the patch addresses the filled-in document.
FILLED = {"a": 1, "m": {"x": 2, "y": None}, "items": [{"k": 1, "d": 0}], "unset": None}
SHORT = "# head\na: 1\nitems:\n- k: 1   # one\n"


@pytest.mark.parametrize(
    ("patch", "expected"),
    [
        # A value in a part that is not written: that part is written.
        ([{"op": "replace", "path": "/m/x", "value": 3}], {"m": {"x": 3}}),
        ([{"op": "add", "path": "/m/z", "value": 3}], {"m": {"x": 2, "z": 3}}),
        ([{"op": "replace", "path": "/items/0/d", "value": 5}], {"items": [{"k": 1, "d": 5}]}),
        ([{"op": "remove", "path": "/m/x"}], {}),
        # Moving and copying a value that only the filled-in document has.
        ([{"op": "copy", "from": "/m", "path": "/n"}], {"n": {"x": 2}}),
        ([{"op": "move", "from": "/m/x", "path": "/b"}], {"b": 2}),
        ([{"op": "move", "from": "/a", "path": "/m/a"}], {"a": None, "m": {"x": 2, "a": 1}}),
    ],
)
def test_patching_a_value_left_at_its_default(
    patch: list[dict[str, Any]], expected: dict[str, Any]
) -> None:
    new = patch_text(SHORT, patch, FILLED)
    assert new is not None
    assert new.startswith("# head\n")
    assert "# one" in new
    wanted = {**_data(SHORT), **expected}
    assert _data(new) == {k: v for k, v in wanted.items() if v is not None}


def test_a_patch_of_the_whole_document_by_move() -> None:
    text = "a:\n  b: 1  # c\n"
    new = _patched(text, [{"op": "move", "from": "/a", "path": ""}])
    assert _data(new) == {"b": 1}
