"""The cache of the starter material packs."""

from __future__ import annotations

import os
import threading
from collections.abc import Callable
from pathlib import Path

import pytest

from orss.core import SpectralGrid
from orss.materials import build_pack
from orss.materials.pack import MaterialPack
from orss.materials.starter import load_starter_definition, write_grey_panels
from orss.materials.taxonomy import class_rule_requests
from orss.services import pack_cache
from orss.services.pack_cache import cached_pack, pack_cache_root


@pytest.fixture
def source(tmp_path: Path) -> Path:
    return write_grey_panels(tmp_path / "orss_synthetic.parquet", [10, 50])


@pytest.fixture
def cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("ORSS_PACK_CACHE", str(tmp_path / "cache"))
    return tmp_path / "cache"


def _builder(source: Path) -> tuple[Callable[[], MaterialPack], list[int]]:
    built: list[int] = []

    def build() -> MaterialPack:
        built.append(1)
        request = load_starter_definition().request.model_copy(
            update={"class_rules": list(class_rule_requests())}
        )
        return build_pack([source], SpectralGrid.regular(400, 700, 10), request=request)

    return build, built


def _entries(cache: Path) -> list[Path]:
    return sorted(cache.rglob("*.parquet"))


def test_a_pack_is_built_once_and_read_back_equal(cache: Path, source: Path) -> None:
    build, built = _builder(source)
    first = cached_pack("reflectance", [source], build)
    second = cached_pack("reflectance", [source], build)
    assert len(built) == 1
    assert second.content_sha256 == first.content_sha256
    assert len(_entries(cache)) == 1


def test_other_data_kind_or_code_builds_anew(
    cache: Path, source: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    build, built = _builder(source)
    cached_pack("reflectance", [source], build)
    cached_pack("transmittance", [source], build)
    write_grey_panels(source, [10, 60])  # the release changed under the same name
    changed = cached_pack("reflectance", [source], build)
    assert len(built) == 3
    assert changed.ids == ("orss_synthetic:grey10", "orss_synthetic:grey60")
    monkeypatch.setattr(pack_cache, "_fingerprint", lambda: "0" * 16)
    cached_pack("reflectance", [source], build)
    assert len(built) == 4


@pytest.mark.parametrize("damage", ["truncated", "not a pack", "flipped"])
def test_a_damaged_entry_is_built_again(cache: Path, source: Path, damage: str) -> None:
    build, built = _builder(source)
    good = cached_pack("reflectance", [source], build)
    (entry,) = _entries(cache)
    data = bytearray(entry.read_bytes())
    if damage == "truncated":
        data = data[: len(data) // 2]
    elif damage == "not a pack":
        data = bytearray(b"nonsense")
    else:
        data[len(data) // 3] ^= 0xFF
    entry.write_bytes(bytes(data))
    again = cached_pack("reflectance", [source], build)
    assert len(built) == 2
    assert again.content_sha256 == good.content_sha256
    assert MaterialPack.load(entry).content_sha256 == good.content_sha256


def test_two_runs_at_once(cache: Path, source: Path) -> None:
    both = threading.Barrier(2, timeout=60)
    build, built = _builder(source)

    def together() -> MaterialPack:
        both.wait()  # neither finds an entry, both write the same name
        return build()

    digests: list[str] = []
    threads = [
        threading.Thread(
            target=lambda: digests.append(
                cached_pack("reflectance", [source], together).content_sha256
            )
        )
        for _ in range(2)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(60)
    assert len(digests) == 2
    assert digests[0] == digests[1]
    (entry,) = _entries(cache)
    assert MaterialPack.load(entry).content_sha256 == digests[0]
    assert not [p for p in cache.rglob("*") if p.name.startswith(".")]
    assert len(built) == 2


def test_a_symlink_in_an_entrys_place_is_not_read(
    cache: Path, source: Path, tmp_path: Path
) -> None:
    build, built = _builder(source)
    cached_pack("reflectance", [source], build)
    (entry,) = _entries(cache)
    elsewhere = tmp_path / "elsewhere.parquet"
    entry.rename(elsewhere)
    entry.symlink_to(elsewhere)
    cached_pack("reflectance", [source], build)
    assert len(built) == 2


def test_a_directory_that_cannot_be_used_costs_time_only(
    source: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "file").write_text("")
    monkeypatch.setenv("ORSS_PACK_CACHE", str(tmp_path / "file"))
    build, built = _builder(source)
    assert cached_pack("reflectance", [source], build).ids
    assert len(built) == 1


@pytest.mark.parametrize(
    ("pack", "table", "on"),
    [("off", None, False), (None, "off", False), ("DIR", "off", True), (None, None, True)],
)
def test_the_switch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, pack: str | None, table: str | None, on: bool
) -> None:
    for name, value in (("ORSS_PACK_CACHE", pack), ("ORSS_TABLE_CACHE", table)):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, str(tmp_path) if value == "DIR" else value)
    assert (pack_cache_root() is not None) is on


def test_the_size_is_bounded(cache: Path, source: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    build, _ = _builder(source)
    cached_pack("reflectance", [source], build)
    (old,) = _entries(cache)
    os.utime(old, (1, 1))
    stranger = cache / "keep.txt"
    stranger.write_text("mine")
    monkeypatch.setenv("ORSS_PACK_CACHE_MB", "0")
    cached_pack("transmittance", [source], build)
    assert _entries(cache) == []
    assert stranger.is_file()
