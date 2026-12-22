"""The cache of the starter material packs."""

from __future__ import annotations

import errno
import fcntl
import os
from collections.abc import Callable
from pathlib import Path

import pytest

from orss.core import SpectralGrid
from orss.materials import build_pack
from orss.materials.pack import MaterialPack
from orss.materials.starter import load_starter_definition, write_grey_panels
from orss.materials.taxonomy import class_rule_requests
from orss.services import material_library, pack_cache
from orss.services.pack_cache import build_share, cached_pack, pack_cache_root


@pytest.fixture
def source(tmp_path: Path) -> Path:
    return write_grey_panels(tmp_path / "orss_synthetic.parquet", [10, 50])


@pytest.fixture
def cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("ORSS_PACK_CACHE", str(tmp_path / "cache"))
    return tmp_path / "cache"


def _builder(source: Path) -> tuple[Callable[..., MaterialPack], list[int]]:
    built: list[int] = []

    def build(tell: object = None) -> MaterialPack:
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


def test_a_build_says_how_far_it_is(source: Path) -> None:
    said: list[tuple[int, int]] = []
    request = load_starter_definition().request.model_copy(
        update={"class_rules": list(class_rule_requests())}
    )
    build_pack(
        [source],
        SpectralGrid.regular(400, 700, 10),
        request=request,
        progress=lambda _, done, total: said.append((done, total)),
    )
    total = source.stat().st_size
    assert said[0] == (0, total)
    assert said[-1] == (total, total)
    assert [d for d, _ in said] == sorted(d for d, _ in said)


@pytest.mark.skipif(os.name != "posix", reason="needs flock")
@pytest.mark.parametrize("code", [errno.ENOTSUP, errno.ENOLCK])
def test_without_flock_it_builds_and_nobody_says_building(
    cache: Path, source: Path, monkeypatch: pytest.MonkeyPatch, code: int
) -> None:
    def fails(*_: object) -> None:
        raise OSError(code, os.strerror(code))

    build, built = _builder(source)
    monkeypatch.setattr(pack_cache, "starter_sources", lambda **_: [source])
    monkeypatch.setenv("ORSS_OPENSPECLIB_DIR", str(source.parent))
    monkeypatch.delenv("ORSS_MATERIAL_PACK", raising=False)
    monkeypatch.setattr(fcntl, "flock", fails)
    cached_pack("transmittance", [source], build)  # the first load of the libraries behind it
    before = sum(1 for _ in Path("/dev/fd").iterdir())
    cached_pack("reflectance", [source], build, wait=False)
    assert len(built) == 2
    assert len(_entries(cache)) == 2
    assert list(cache.rglob("*.lock"))  # there to be asked about
    assert build_share() == (False, None)
    assert not material_library.material_library_building()
    assert sum(1 for _ in Path("/dev/fd").iterdir()) == before


@pytest.mark.skipif(os.name != "posix", reason="needs flock")
def test_a_held_lock_is_not_waited_for_when_asked_not_to(
    cache: Path, source: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    build, built = _builder(source)
    monkeypatch.setattr(pack_cache, "starter_sources", lambda **_: [source])
    cached_pack("reflectance", [source], build)
    (entry,) = _entries(cache)
    held = os.open(entry.with_suffix(".lock"), os.O_RDWR)
    try:
        fcntl.flock(held, fcntl.LOCK_EX)
        entry.unlink()
        assert build_share()[0]
        with pytest.raises(pack_cache.PackBeingBuilt):
            cached_pack("reflectance", [source], build, wait=False)
    finally:
        os.close(held)
    assert len(built) == 1
