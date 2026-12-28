"""WP-2.14q: the source of libquadmath that a release carries. Made-up archives; no network."""

import hashlib
import importlib.util
import io
import sys
import tarfile
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

_ROOT = Path(__file__).resolve().parents[1]


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"q_{name}", _ROOT / "scripts" / f"{name}.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look their module up
    spec.loader.exec_module(module)
    return module


source = _load("libquadmath_source")
notices = _load("notices")

_MEMBERS = {
    "gcc-1.0.0/COPYING.LIB": b"the LGPL",
    "gcc-1.0.0/libquadmath/quadmath.h": b"header",
    "gcc-1.0.0/libquadmath/configure": b"#!/bin/sh\n",
    "gcc-1.0.0/config/multi.m4": b"m4",
    "gcc-1.0.0/gcc/BASE-VER": b"1.0.0",
    "gcc-1.0.0/gcc/fold-const.c": b"the compiler: not wanted",
    "gcc-1.0.0/COPYING3": b"GPL: not wanted",
    "gcc-1.0.0/libgfortran/io.c": b"not wanted",
}


def _release(path: Path, members: dict[str, bytes], link: str = "") -> Any:
    with tarfile.open(path, "w:xz") as tar:
        for name, content in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(content)
            info.mtime = 12345
            info.uid = 1000
            info.mode = 0o755 if name.endswith("configure") else 0o600
            tar.addfile(info, io.BytesIO(content))
        if link:
            info = tarfile.TarInfo(link)
            info.type = tarfile.SYMTYPE
            info.linkname = "/etc/passwd"
            tar.addfile(info)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return source.Source("1.0.0", f"https://ftp.gnu.org/gnu/gcc/gcc-1.0.0/{path.name}", digest)


@pytest.fixture
def made(tmp_path: Path) -> tuple[Path, Any]:
    (tmp_path / "cache").mkdir()
    return tmp_path / "cache", _release(tmp_path / "cache" / "gcc-1.0.0.tar.xz", _MEMBERS)


@pytest.fixture(autouse=True)
def _no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*_: object, **__: object) -> None:
        raise OSError("no network in tests")

    monkeypatch.setattr(source.urllib.request, "urlopen", refuse)


def test_it_takes_the_library_its_build_files_and_the_licence_only(
    tmp_path: Path, made: tuple[Path, Any]
) -> None:
    cache, release = made
    written = source.make(tmp_path / "out", cache, offline=True, sources=[release])
    assert written.name == notices.SOURCE_ARCHIVE
    with tarfile.open(written) as tar:
        members = {m.name: m for m in tar.getmembers()}
        origin = tar.extractfile("ORSS-libquadmath-source/ORIGIN.txt")
        assert origin is not None
        text = origin.read().decode()
    top = "ORSS-libquadmath-source"
    assert sorted(members) == sorted(
        [
            f"{top}/ORIGIN.txt",
            f"{top}/gcc-1.0.0/COPYING.LIB",
            f"{top}/gcc-1.0.0/config/multi.m4",
            f"{top}/gcc-1.0.0/gcc/BASE-VER",
            f"{top}/gcc-1.0.0/libquadmath/configure",
            f"{top}/gcc-1.0.0/libquadmath/quadmath.h",
        ]
    )
    configure = members[f"{top}/gcc-1.0.0/libquadmath/configure"]
    assert (configure.mode, configure.uid, configure.mtime) == (0o755, 0, 0)
    assert release.url in text
    assert release.sha256 in text
    checksum = (tmp_path / "out" / f"{written.name}.sha256").read_text()
    assert checksum == f"{hashlib.sha256(written.read_bytes()).hexdigest()}  {written.name}\n"


def test_the_same_inputs_give_the_same_bytes(tmp_path: Path, made: tuple[Path, Any]) -> None:
    cache, release = made
    one = source.make(tmp_path / "a", cache, offline=True, sources=[release])
    two = source.make(tmp_path / "b", cache, offline=True, sources=[release])
    assert one.read_bytes() == two.read_bytes()


def test_without_network_it_says_what_is_missing(tmp_path: Path) -> None:
    wanted = source.Source("1.0.0", "https://ftp.gnu.org/gnu/gcc/x/gcc-1.0.0.tar.xz", "0" * 64)
    with pytest.raises(source.SourceError, match=r"missing from the cache .*gcc-1\.0\.0\.tar\.xz"):
        source.make(tmp_path / "out", tmp_path / "cache", offline=True, sources=[wanted])
    with pytest.raises(source.SourceError, match="could not be downloaded"):
        source.make(tmp_path / "out", tmp_path / "cache", sources=[wanted])
    assert not (tmp_path / "out").exists()


def test_a_download_with_another_sum_is_refused_and_removed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(source.urllib.request, "urlopen", lambda url, timeout: io.BytesIO(b"bad"))
    wanted = source.Source("1.0.0", "https://ftp.gnu.org/gnu/gcc/x/gcc-1.0.0.tar.xz", "0" * 64)
    with pytest.raises(source.SourceError, match="SHA-256 is"):
        source.fetch(wanted, tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_a_changed_file_in_the_cache_is_not_used(tmp_path: Path, made: tuple[Path, Any]) -> None:
    cache, release = made
    (cache / "gcc-1.0.0.tar.xz").write_bytes(b"changed")
    with pytest.raises(source.SourceError, match="missing from the cache"):
        source.fetch(release, cache, offline=True)


@pytest.mark.parametrize(
    "name", ["/etc/x", "gcc-1.0.0/libquadmath/../../x", "libquadmath", "gcc-1.0.0/gcc/x.c"]
)
def test_names_that_are_not_wanted_are_not_taken(name: str) -> None:
    assert source._wanted(name) is None


def test_a_link_among_the_wanted_files_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "gcc-1.0.0.tar.xz"
    _release(path, _MEMBERS, link="gcc-1.0.0/libquadmath/evil")
    with pytest.raises(source.SourceError, match="not a regular file"):
        source.taken(path)


def test_an_archive_without_the_library_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "gcc-1.0.0.tar.xz"
    _release(path, {"gcc-1.0.0/COPYING.LIB": b"x"})
    with pytest.raises(source.SourceError, match=r"holds no libquadmath/quadmath\.h"):
        source.taken(path)


def test_every_shipped_libquadmath_has_its_source_listed() -> None:
    versions = {version for version, _ in notices.QUADMATH_BUILDS.values()}
    assert versions == {s.version for s in source.SOURCES}
    for s in source.SOURCES:
        assert s.url.startswith(f"https://ftp.gnu.org/gnu/gcc/gcc-{s.version}/")
        assert len(s.sha256) == 64
    text = source.origin(source.SOURCES)
    for name, (version, _) in notices.QUADMATH_BUILDS.items():
        assert name in text
        assert f"gcc-{version}/" in text
    assert "gcc-13.4.0.diff" in text  # what Homebrew changed is said, with where it is
