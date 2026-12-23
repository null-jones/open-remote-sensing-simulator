"""WP-2.3e: baked textures and joined meshes are kept, by what they are made from."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from orss.services import view_cache
from orss.services.view_cache import cached_arrays, digest_of


@pytest.fixture
def cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("ORSS_VIEW_CACHE", str(tmp_path / "view"))
    return tmp_path / "view"


def arrays() -> dict[str, np.ndarray]:
    return {"a": np.arange(12.0).reshape(4, 3), "b": np.arange(5, dtype=np.uint32)}


def build_counting(calls: list[int]):
    def build() -> dict[str, np.ndarray]:
        calls.append(1)
        return arrays()

    return build


def test_an_entry_is_made_once(cache: Path) -> None:
    calls: list[int] = []
    key = digest_of("x", np.arange(3))
    for _ in range(3):
        found = cached_arrays(key, build_counting(calls))
        assert found.keys() == {"a", "b"}
        assert all(np.array_equal(found[k], v) for k, v in arrays().items())
    assert calls == [1]
    assert [p.name for p in cache.iterdir()] == [f"{key}.npz"]


@pytest.mark.parametrize("damage", ["truncated", "one byte", "not a zip", "empty"])
def test_a_damaged_entry_is_made_again(cache: Path, damage: str) -> None:
    calls: list[int] = []
    key = digest_of("x")
    cached_arrays(key, build_counting(calls))
    path = cache / f"{key}.npz"
    data = path.read_bytes()
    at = data.index(np.arange(12.0).tobytes()) + 20
    path.write_bytes(
        {
            "truncated": data[: len(data) // 2],
            "one byte": data[:at] + bytes([data[at] ^ 1]) + data[at + 1 :],
            "not a zip": b"nonsense",
            "empty": b"",
        }[damage]
    )
    found = cached_arrays(key, build_counting(calls))
    assert np.array_equal(found["a"], arrays()["a"])
    assert calls == [1, 1]
    assert path.read_bytes() == data or len(path.read_bytes()) == len(data)


def test_a_change_of_content_shape_type_or_version_changes_the_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    values = np.arange(6.0)
    names = {
        digest_of(values),
        digest_of(values + 1),
        digest_of(values.reshape(2, 3)),
        digest_of(values.astype(np.float32)),
        digest_of(None),
        digest_of(b""),
        digest_of("a", "bc"),
        digest_of("ab", "c"),
    }
    assert len(names) == 8
    before = digest_of(values)
    monkeypatch.setattr(view_cache, "VERSION", view_cache.VERSION + 1)
    view_cache._fingerprint.cache_clear()
    try:
        assert digest_of(values) != before
    finally:
        monkeypatch.undo()
        view_cache._fingerprint.cache_clear()


def test_the_entries_unused_longest_go_first(cache: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    keys = [digest_of(str(i)) for i in range(4)]
    big = {"a": np.zeros(50_000)}  # 0.4 MB
    for i, key in enumerate(keys[:3]):
        cached_arrays(key, lambda: big)
        os.utime(cache / f"{key}.npz", (1000 + i, 1000 + i))
    cached_arrays(keys[0], lambda: pytest.fail("kept"))  # used again
    (cache / "other.txt").write_text("not ours")
    stale = cache / "left.tmp"
    stale.write_bytes(b"x")
    os.utime(stale, (0, 0))
    monkeypatch.setenv("ORSS_VIEW_CACHE_MB", "1")
    cached_arrays(keys[3], lambda: big)
    assert {p.name for p in cache.iterdir()} == {
        "other.txt",
        f"{keys[0]}.npz",
        f"{keys[3]}.npz",
    }


def test_a_cache_that_cannot_be_used_costs_only_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "file").write_text("x")
    monkeypatch.setenv("ORSS_VIEW_CACHE", str(tmp_path / "file" / "below"))
    calls: list[int] = []
    for _ in range(2):
        cached_arrays(digest_of("x"), build_counting(calls))
    assert calls == [1, 1]
    for off in ("off", "none"):
        monkeypatch.setenv("ORSS_VIEW_CACHE", off)
        assert view_cache.view_cache_root() is None
    monkeypatch.delenv("ORSS_VIEW_CACHE")
    assert view_cache.view_cache_root() is None  # tests set ORSS_TABLE_CACHE=off
    monkeypatch.delenv("ORSS_TABLE_CACHE")
    assert view_cache.view_cache_root() is not None


WRITER = """
import sys, numpy as np
from orss.services.view_cache import cached_arrays, digest_of
for i in range(30):
    found = cached_arrays(digest_of(str(i % 3)), lambda: {"a": np.full(100_000, float(i % 3))})
    assert np.all(found["a"] == i % 3)
"""


def test_several_processes_share_it(cache: Path) -> None:
    running = [
        subprocess.Popen([sys.executable, "-c", WRITER], stderr=subprocess.PIPE, text=True)
        for _ in range(3)
    ]
    for process in running:
        _, errors = process.communicate(timeout=120)
        assert process.returncode == 0, errors
    assert len(list(cache.glob("*.npz"))) == 3
    assert not list(cache.glob("*.tmp"))


def test_by_default_it_is_in_the_users_cache_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WP-2.3e: never beside a scene."""
    monkeypatch.delenv("ORSS_VIEW_CACHE", raising=False)
    monkeypatch.delenv("ORSS_TABLE_CACHE")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))  # where Windows keeps caches
    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
    root = view_cache.view_cache_root()
    assert root is not None
    assert root.is_relative_to(tmp_path)
    assert root.parts[-1] == "view"
    assert "orss" in [p.lower() for p in root.parts]
