"""WP-2.11b2: canonical YAML put together from entries is the canonical YAML."""

from pathlib import Path

import numpy as np
import pytest

from orss.services.specs.documents import check_text, dump_text
from orss.services.specs.scene_cache import SCENES
from orss.services.specs.serialization import dump_yaml, dump_yaml_by_entry, to_plain

ROOT = Path(__file__).parents[3]
SECTIONS = ("materials", "objects", "scatter")
SCENES_SHIPPED = sorted(p.name for p in (ROOT / "examples" / "scenes").glob("*.yaml"))
SEED = 20261222
ATOMS: list[object] = [
    None,
    True,
    False,
    0,
    1,
    -1,
    1.0,
    0.0,
    -0.0,
    1e300,
    1e-7,
    float("inf"),
    float("nan"),
    "",
    " ",
    "a",
    "no",
    "yes",
    "1",
    "1.0",
    "1e3",
    "~",
    "null",
    "...",
    "---",
    "a: b",
    "a #b",
    "# c",
    "- d",
    "[x]",
    "{y}",
    "'",
    '"',
    "%",
    "@",
    "`",
    "|",
    ">",
    "&a",
    "*a",
    "!t",
    "?",
    "trailing ",
    " leading",
    "line\nbreak",
    "ends\n",
    "ends\n\n",
    "\n",
    "tab\there",
    "\r",
    "word " * 60,
    "x" * 300,
    "é µ 中 😀",
    "\u2028",
    "\x85",
    "\ufeff",
    "\x00",
    "\x7f",
]


def _value(rng: np.random.Generator, depth: int) -> object:
    kind = int(rng.integers(0, 4 if depth < 3 else 2))
    if kind < 2:
        return ATOMS[int(rng.integers(len(ATOMS)))]
    size = int(rng.integers(0, 5))
    if kind == 2:
        return [_value(rng, depth + 1) for _ in range(size)]
    return {_name(rng): _value(rng, depth + 1) for _ in range(size)}


def _name(rng: np.random.Generator) -> str:
    chosen = ATOMS[int(rng.integers(len(ATOMS)))]
    return chosen if isinstance(chosen, str) and rng.random() < 0.4 else f"n{rng.integers(99)}"


def _document(rng: np.random.Generator) -> dict[str, object]:
    keys = ["kind", "materials", "objects", "scatter", "x" * int(rng.integers(1, 200))]
    return {
        key: {_name(rng): _value(rng, 0) for _ in range(int(rng.integers(0, 5)))}
        if key in SECTIONS
        else _value(rng, 0)
        for key in (keys[i] for i in rng.permutation(len(keys)))
    }


def _by_entry(plain: dict[str, object], memo: dict[bytes, str]) -> str:
    return dump_yaml_by_entry(plain, SECTIONS, memo.get, memo.__setitem__)


def test_random_documents_are_written_as_at_once() -> None:
    rng = np.random.default_rng(SEED)
    memo: dict[bytes, str] = {}
    for case in range(600):
        plain = _document(rng)
        whole = dump_yaml(plain)
        assert _by_entry(plain, memo) == whole, (case, plain)
        assert _by_entry(plain, memo) == whole, (case, "remembered", plain)


@pytest.mark.parametrize("name", SCENES_SHIPPED)
def test_shipped_scenes_are_written_as_at_once(name: str) -> None:
    spec = check_text((ROOT / "examples" / "scenes" / name).read_bytes(), kind="scene").spec
    assert spec is not None
    whole = dump_yaml(to_plain(spec))
    SCENES.clear()
    assert dump_text(spec) == whole
    assert dump_text(spec) == whole


def test_an_entry_is_written_once_however_its_value_was_built() -> None:
    shared = "building"
    first = {"objects": {"a": {"class": shared, "other": shared}}}
    second = {"objects": {"a": {"class": "".join(shared), "other": str(shared.encode(), "ascii")}}}
    memo: dict[bytes, str] = {}
    assert _by_entry(first, memo) == _by_entry(second, memo)
    assert len(memo) == 1
