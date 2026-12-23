"""WP-1.7f: overwrite safety, concurrency cleanup and operating-system errors of the writers.

Every test names the review finding it closes (M5, m2, m3). Files only under ``tmp_path``.
"""

from __future__ import annotations

import errno
import os
import re
import stat
import sys
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from tests.io.conftest import make_product, tree_bytes

import orss.io._fs as fs
from orss.errors import (
    OrssError,
    ProductWriteError,
    UnreplaceableTargetError,
    UnsafePathError,
    WorkingDirectoryTargetError,
)
from orss.io import Product, read_envi, read_zarr, render_quicklook, write_quicklook
from orss.io.envi import write_envi
from orss.io.zarr_io import write_zarr

Writer = Callable[..., Path]


def _envi(product: Product, directory: Path, name: str, *, overwrite: bool = False) -> Path:
    return write_envi(product, "radiance", directory, name, overwrite=overwrite)


def _zarr(product: Product, directory: Path, name: str, *, overwrite: bool = False) -> Path:
    return write_zarr(product, directory, name, overwrite=overwrite)


WRITERS = pytest.mark.parametrize("write", [_envi, _zarr], ids=["envi", "zarr"])
not_root = pytest.mark.skipif(
    (not hasattr(os, "geteuid") or os.geteuid() == 0),
    reason="root and Windows ignore directory permissions",
)


def other_product() -> Product:
    """A product that differs from :func:`make_product` (so replacement is observable)."""
    base = make_product(rows=3, cols=3, bands=2)
    return Product(base.layers, base.provenance)


def listing(directory: Path) -> list[str]:
    return sorted(p.name for p in directory.iterdir())


def any_dir(_path: Path) -> str | None:
    return None


# ----------------------------------------------------------------- M5: what may be replaced


@WRITERS
def test_user_directory_survives_overwrite_byte_for_byte(tmp_path: Path, write: Writer) -> None:
    """M5: overwrite=True never deletes a directory of user files; the error says why and that
    nothing changed, and no leftovers remain."""
    docs = tmp_path / "thesis"
    (docs / "chapters").mkdir(parents=True)
    (docs / "chapters" / "one.tex").write_bytes(b"\\chapter{One}")
    (docs / "notes.txt").write_bytes(b"keep me")
    before = tree_bytes(docs)
    with pytest.raises(UnreplaceableTargetError, match=r"Nothing was changed") as info:
        write(make_product(), tmp_path, "thesis", overwrite=True)
    assert "thesis" in str(info.value)
    assert tree_bytes(docs) == before
    assert listing(tmp_path) == ["thesis"]


@WRITERS
def test_empty_directory_and_hidden_files_are_refused(tmp_path: Path, write: Writer) -> None:
    """M5: an empty directory, and one holding only unrelated hidden files, is not a product."""
    (tmp_path / "empty").mkdir()
    (tmp_path / "hidden").mkdir()
    (tmp_path / "hidden" / ".DS_Store").write_bytes(b"x")
    for name in ("empty", "hidden"):
        before = tree_bytes(tmp_path / name)
        with pytest.raises(UnreplaceableTargetError):
            write(make_product(), tmp_path, name, overwrite=True)
        assert tree_bytes(tmp_path / name) == before
    assert listing(tmp_path) == ["empty", "hidden"]


@WRITERS
def test_product_with_an_extra_entry_is_refused(tmp_path: Path, write: Writer) -> None:
    """M5: a genuine product to which the user added any file, directory or hidden file is no
    longer replaceable."""
    for extra, make in (
        ("notes.txt", lambda p: p.write_bytes(b"mine")),
        (".hidden", lambda p: p.write_bytes(b"mine")),
        ("subdir", lambda p: p.mkdir()),
    ):
        out = write(make_product(), tmp_path, "p", overwrite=True)
        make(out / extra)
        before = tree_bytes(out)
        with pytest.raises(UnreplaceableTargetError):
            write(other_product(), tmp_path, "p", overwrite=True)
        assert tree_bytes(out) == before
        assert listing(tmp_path) == ["p"]
        (out / extra).unlink() if (out / extra).is_file() else (out / extra).rmdir()
        write(other_product(), tmp_path, "p", overwrite=True)  # once clean it is replaceable
        assert listing(tmp_path) == ["p"]


def test_zarr_layer_directory_with_an_extra_file_is_refused(tmp_path: Path) -> None:
    """M5: the Zarr rule looks one level into each layer directory as well."""
    out = write_zarr(make_product(), tmp_path, "s.zarr")
    (out / "radiance" / "readme.txt").write_bytes(b"mine")
    with pytest.raises(UnreplaceableTargetError, match=r"readme\.txt"):
        write_zarr(other_product(), tmp_path, "s.zarr", overwrite=True)
    assert (out / "radiance" / "readme.txt").read_bytes() == b"mine"


def test_zarr_store_with_a_foreign_marker_is_refused(tmp_path: Path) -> None:
    """M5: a Zarr group whose attributes lack the ORSS marker (or name another format) is not
    replaceable."""
    import json

    out = write_zarr(make_product(), tmp_path, "s.zarr")
    meta = json.loads((out / "zarr.json").read_text())
    for attrs in ({}, {"orss_product": {"format": "other", "layers": []}}, {"orss_product": 3}):
        meta["attributes"] = attrs
        (out / "zarr.json").write_text(json.dumps(meta))
        before = tree_bytes(out)
        with pytest.raises(UnreplaceableTargetError):
            write_zarr(other_product(), tmp_path, "s.zarr", overwrite=True)
        assert tree_bytes(out) == before


def test_envi_bundle_with_foreign_header_is_refused(tmp_path: Path) -> None:
    """M5: three files with the right names are still refused unless the header says ORSS wrote
    them for that layer."""
    out = _envi(make_product(), tmp_path, "b")
    header = (out / "radiance.hdr").read_text().replace("orss layer name = radiance\n", "")
    (out / "radiance.hdr").write_text(header)
    with pytest.raises(UnreplaceableTargetError, match="not written by ORSS"):
        _envi(other_product(), tmp_path, "b", overwrite=True)
    (out / "radiance.hdr").write_bytes(b"\x00garbage")
    with pytest.raises(UnreplaceableTargetError, match="readable ENVI header"):
        _envi(other_product(), tmp_path, "b", overwrite=True)


@pytest.mark.skipif(not hasattr(os, "symlink"), reason="no symlinks")
@WRITERS
def test_symlink_inside_a_product_makes_it_unreplaceable(tmp_path: Path, write: Writer) -> None:
    """M5: a symlink in place of a product file is refused, and what it points to survives."""
    secret = tmp_path / "secret.txt"
    secret.write_bytes(b"s")
    out = write(make_product(), tmp_path, "p")
    victim = out / ("radiance.img" if write is _envi else "zarr.json")
    victim.unlink()
    victim.symlink_to(secret)
    with pytest.raises(OrssError):
        write(other_product(), tmp_path, "p", overwrite=True)
    assert secret.read_bytes() == b"s"
    assert victim.is_symlink()
    assert listing(tmp_path) == ["p", "secret.txt"]


@WRITERS
def test_product_of_the_other_format_is_refused(tmp_path: Path, write: Writer) -> None:
    """M5: a Zarr store is not replaced by write_envi and an ENVI bundle not by write_zarr."""
    other = _zarr if write is _envi else _envi
    other(make_product(), tmp_path, "p")
    before = tree_bytes(tmp_path / "p")
    with pytest.raises(UnreplaceableTargetError):
        write(other_product(), tmp_path, "p", overwrite=True)
    assert tree_bytes(tmp_path / "p") == before
    assert listing(tmp_path) == ["p"]


def test_real_envi_product_is_replaced(tmp_path: Path) -> None:
    """M5: an ORSS ENVI bundle is replaced by overwrite=True, completely."""
    _envi(make_product(), tmp_path, "b")
    new = other_product()
    out = _envi(new, tmp_path, "b", overwrite=True)
    assert out == tmp_path.resolve() / "b"
    assert listing(tmp_path) == ["b"]
    assert np.array_equal(read_envi(out)["radiance"].data, new["radiance"].data, equal_nan=True)


def test_real_zarr_product_is_replaced(tmp_path: Path) -> None:
    """M5: an ORSS Zarr store is replaced by overwrite=True, completely."""
    write_zarr(make_product(), tmp_path, "s.zarr")
    new = other_product()
    out = write_zarr(new, tmp_path, "s.zarr", overwrite=True)
    assert listing(tmp_path) == ["s.zarr"]
    assert read_zarr(out).load()["radiance"].shape == new["radiance"].shape


@WRITERS
def test_working_directory_target_is_refused_before_writing(
    tmp_path: Path, write: Writer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """M5: a target that is the current directory is refused, intact, with no raw error."""
    out = write(make_product(), tmp_path, "p")
    before = tree_bytes(out)
    monkeypatch.chdir(out)
    with pytest.raises(WorkingDirectoryTargetError, match="working directory"):
        write(other_product(), tmp_path, "p", overwrite=True)
    assert tree_bytes(out) == before
    assert listing(tmp_path) == ["p"]
    assert Path.cwd().exists()


def test_parent_of_working_directory_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """M5: a target that contains the current directory is refused (a Zarr store's layer
    directory is a real subdirectory to stand in)."""
    out = write_zarr(make_product(), tmp_path, "s.zarr")
    before = tree_bytes(out)
    monkeypatch.chdir(out / "radiance")
    with pytest.raises(WorkingDirectoryTargetError):
        write_zarr(other_product(), tmp_path, "s.zarr", overwrite=True)
    assert tree_bytes(out) == before
    assert listing(tmp_path) == ["s.zarr"]


def test_ancestor_of_working_directory_refused_at_the_shared_helper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """M5: the shared helper refuses any ancestor of the cwd, even with a predicate that
    accepts everything, before creating a temporary directory."""
    deep = tmp_path / "a" / "b" / "c"
    deep.mkdir(parents=True)
    monkeypatch.chdir(deep)
    for name in ("a",):
        with (
            pytest.raises(WorkingDirectoryTargetError),
            fs.atomic_directory(tmp_path, name, overwrite=True, replaceable=any_dir),
        ):
            pytest.fail("the block must not run")
    assert listing(tmp_path) == ["a"]


def test_directory_without_a_predicate_is_never_replaced(tmp_path: Path) -> None:
    """M5: the shared helper refuses to replace anything unless told what is replaceable."""
    (tmp_path / "d").mkdir()
    with (
        pytest.raises(UnreplaceableTargetError),
        fs.atomic_directory(tmp_path, "d", overwrite=True),
    ):
        pytest.fail("the block must not run")


def test_target_swapped_after_the_first_check_is_caught_on_the_backup(tmp_path: Path) -> None:
    """M5: what is actually moved aside is checked again; if it is not replaceable it is put
    back untouched."""
    (tmp_path / "d").mkdir()
    (tmp_path / "d" / "mine.txt").write_bytes(b"1")
    calls = []

    def second_look_refuses(_path: Path) -> str | None:
        calls.append(1)
        return None if len(calls) == 1 else "it changed"

    with (
        pytest.raises(UnreplaceableTargetError, match="it changed"),
        fs.atomic_directory(tmp_path, "d", overwrite=True, replaceable=second_look_refuses),
    ):
        pass
    assert len(calls) == 2
    assert listing(tmp_path) == ["d"]
    assert (tmp_path / "d" / "mine.txt").read_bytes() == b"1"


@WRITERS
def test_no_error_can_follow_the_commit(
    tmp_path: Path, write: Writer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """M5: after the new product is in place the writer calls nothing that can fail; the returned
    path was computed before the commit."""
    write(make_product(), tmp_path, "p")
    expected = tmp_path.resolve() / "p"
    real_rename, real_resolve = Path.rename, Path.resolve
    committed = []

    def rename(self: Path, target: Any) -> Path:
        result = real_rename(self, target)
        if self.name.endswith(".tmp"):
            committed.append(1)
        return result

    def resolve(self: Path, strict: bool = False) -> Path:
        if committed:
            raise OSError(errno.EIO, "resolve after commit")
        return real_resolve(self, strict=strict)

    monkeypatch.setattr(Path, "rename", rename)
    monkeypatch.setattr(Path, "resolve", resolve)
    out = write(other_product(), tmp_path, "p", overwrite=True)
    assert committed
    assert out == expected


def test_post_commit_cleanup_errors_do_not_turn_success_into_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """M5: a failing unlink of the temporary hard link after a committed file write, and a
    failing fsync/close of the directory, are ignored (the file is in place)."""
    real_unlink = Path.unlink

    def unlink(self: Path, missing_ok: bool = False) -> None:
        if self.name.endswith(".tmp"):
            raise PermissionError(errno.EACCES, "no")
        real_unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", unlink)
    with fs.atomic_file(tmp_path, "f.bin", overwrite=False) as handle:
        handle.write(b"data")
    monkeypatch.undo()
    assert (tmp_path / "f.bin").read_bytes() == b"data"
    for leftover in tmp_path.glob(".f.bin.*.tmp"):
        leftover.unlink()
    real_close = os.close

    def close_then_fail(fd: int) -> None:
        real_close(fd)
        raise OSError(errno.EIO, "close")

    with monkeypatch.context() as scoped:
        scoped.setattr(fs.os, "close", close_then_fail)
        fs._fsync_path(tmp_path, directory=True)  # must not raise


# ------------------------------------------------------------- m2: cleanup after failures


TEMP_NAME = re.compile(r"\.p\.[0-9a-f]{16}\.(tmp|old)")


def test_hidden_work_names_follow_the_documented_pattern(tmp_path: Path) -> None:
    """m2: the temporary and backup names that docs/guides/products.md describes."""
    seen = []
    write_envi(make_product(), "radiance", tmp_path, "p")
    real_rename = Path.rename

    def spy(self: Path, target: Any) -> Path:
        seen.append(self.name)
        seen.append(Path(target).name)
        return real_rename(self, target)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(Path, "rename", spy)
        write_envi(other_product(), "radiance", tmp_path, "p", overwrite=True)
    hidden = [n for n in seen if n.startswith(".")]
    assert len(hidden) == 2  # target -> backup (.old), then tmp (.tmp) -> target
    assert all(TEMP_NAME.fullmatch(n) for n in hidden)


@pytest.mark.parametrize("rounds", [12])
def test_concurrent_overwriting_writers_leave_only_the_target(tmp_path: Path, rounds: int) -> None:
    """m2: with several concurrent overwrite=True writers, every loser removes its temporary
    directory and its backup copy; afterwards the parent holds exactly the target."""
    _envi(make_product(), tmp_path, "t")
    products = [other_product(), make_product(rows=4, cols=4, bands=3)]
    for _round in range(rounds):
        barrier = threading.Barrier(6)

        def work(index: int, barrier: threading.Barrier = barrier) -> str:
            barrier.wait()
            try:
                _envi(products[index % 2], tmp_path, "t", overwrite=True)
            except OrssError as exc:
                return type(exc).__name__
            return "ok"

        with ThreadPoolExecutor(6) as pool:
            outcomes = list(pool.map(work, range(6)))
        assert "ok" in outcomes
        assert set(outcomes) <= {"ok", "UnreplaceableTargetError", "ProductWriteError"}
        assert listing(tmp_path) == ["t"]
    assert read_envi(tmp_path / "t")["radiance"].shape[0] in (3, 4)


def _stage_other_bundle(tmp_path: Path) -> Path:
    stage = tmp_path.parent / (tmp_path.name + "-stage")
    stage.mkdir()
    return _envi(other_product(), stage, "theirs")


def test_loser_of_a_commit_race_removes_its_backup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """m2: another writer commits between our two renames. We do not leave the backup copy of
    the old product behind; we replace their product, as overwrite=True asks."""
    _envi(make_product(), tmp_path, "t")
    theirs = _stage_other_bundle(tmp_path)
    real_rename = Path.rename
    raced = []

    def rename(self: Path, target: Any) -> Path:
        if self.name.endswith(".tmp") and not raced:
            raced.append(1)
            real_rename(theirs, tmp_path / "t")  # the other writer wins the race
        return real_rename(self, target)

    monkeypatch.setattr(Path, "rename", rename)
    mine = make_product(rows=4, cols=4, bands=3)
    _envi(mine, tmp_path, "t", overwrite=True)
    monkeypatch.undo()
    assert raced
    assert listing(tmp_path) == ["t"]
    assert read_envi(tmp_path / "t")["radiance"].shape == (4, 4, 3)


def test_failed_second_rename_restores_the_old_product_and_removes_the_rest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """m2: if putting the new product in place fails, the old one comes back and neither the
    temporary directory nor the backup is left."""
    old = _envi(make_product(), tmp_path, "t")
    before = tree_bytes(old)
    real_rename = Path.rename

    def rename(self: Path, target: Any) -> Path:
        if self.name.endswith(".tmp"):
            raise OSError(errno.EIO, "disk on fire")
        return real_rename(self, target)

    monkeypatch.setattr(Path, "rename", rename)
    with pytest.raises(ProductWriteError, match="disk on fire"):
        _envi(other_product(), tmp_path, "t", overwrite=True)
    monkeypatch.undo()
    assert listing(tmp_path) == ["t"]
    assert tree_bytes(old) == before


def test_backup_is_kept_and_named_when_it_is_the_only_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """m2: if the new product cannot be placed and the old one cannot be put back, the backup
    is the only copy: it stays, and the error names it."""
    _envi(make_product(), tmp_path, "t")
    real_rename = Path.rename

    def rename(self: Path, target: Any) -> Path:
        if self.name.endswith(".tmp") or self.name.endswith(".old"):
            raise OSError(errno.EIO, "stuck")
        return real_rename(self, target)

    # the first rename (target -> backup) is by name "t", so it works; the other two fail
    monkeypatch.setattr(Path, "rename", rename)
    with pytest.raises(ProductWriteError, match=r"kept at .*\.old"):
        _envi(other_product(), tmp_path, "t", overwrite=True)
    monkeypatch.undo()
    names = listing(tmp_path)
    assert len(names) == 1
    assert re.fullmatch(r"\.t\.[0-9a-f]{16}\.old", names[0])
    assert (tmp_path / names[0] / "radiance.hdr").is_file()


def test_keyboard_interrupt_between_the_renames_restores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """m2: an interrupt between the two renames puts the old product back."""
    old = _envi(make_product(), tmp_path, "t")
    before = tree_bytes(old)
    real_rename = Path.rename

    def rename(self: Path, target: Any) -> Path:
        if self.name.endswith(".tmp"):
            raise KeyboardInterrupt
        return real_rename(self, target)

    monkeypatch.setattr(Path, "rename", rename)
    with pytest.raises(KeyboardInterrupt):
        _envi(other_product(), tmp_path, "t", overwrite=True)
    monkeypatch.undo()
    assert listing(tmp_path) == ["t"]
    assert tree_bytes(old) == before


# ---------------------------------------------------------- m3: only ORSS errors escape


def quicklook_writer(
    product: Product, directory: Path, name: str, *, overwrite: bool = False
) -> Path:
    return write_quicklook(
        render_quicklook(product["radiance"]), directory, name, overwrite=overwrite
    )


ALL_WRITERS = pytest.mark.parametrize(
    "write", [_envi, _zarr, quicklook_writer], ids=["envi", "zarr", "quicklook"]
)


@not_root
@ALL_WRITERS
def test_parent_without_search_permission_gives_orss_error(tmp_path: Path, write: Writer) -> None:
    """m3: a parent directory that cannot be searched raises ProductWriteError naming the path,
    with the OSError as __cause__ (no raw PermissionError)."""
    locked = tmp_path / "locked"
    locked.mkdir()
    locked.chmod(0)
    try:
        with pytest.raises(ProductWriteError, match="locked") as info:
            write(make_product(), locked, "p", overwrite=True)
    finally:
        locked.chmod(stat.S_IRWXU)
    assert isinstance(info.value.__cause__, PermissionError)
    assert listing(locked) == []


def _deep_directory(root: Path, spare: int) -> Path:
    """A real directory whose absolute path is ``spare`` characters short of PATH_MAX."""
    limit = os.pathconf("/", "PC_PATH_MAX")
    here = Path.cwd()
    os.chdir(root)
    try:
        while True:
            current = len(str(Path.cwd()))
            room = limit - spare - current - 1
            if room < 1:
                break
            piece = "d" * min(200, room)
            Path(piece).mkdir()
            os.chdir(piece)
        return Path.cwd()
    finally:
        os.chdir(here)


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no PATH_MAX to ask for")
@ALL_WRITERS
def test_path_near_the_system_maximum_gives_orss_error(
    tmp_path: Path, write: Writer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """m3: a target whose full path exceeds PATH_MAX (while the parent is fine) raises
    ProductWriteError, not a raw OSError."""
    monkeypatch.chdir(tmp_path)
    deep = _deep_directory(tmp_path, spare=20)
    with pytest.raises(ProductWriteError) as info:
        write(make_product(), deep, "n" * 60, overwrite=True)
    assert isinstance(info.value.__cause__, OSError)
    assert info.value.__cause__.errno == errno.ENAMETOOLONG


def test_os_error_while_checking_the_target_is_wrapped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """m3: any OSError from inspecting or creating the target is wrapped, naming the path."""
    real_lstat = os.lstat

    def lstat(path: Any, *args: Any, **kwargs: Any) -> os.stat_result:
        if str(path).endswith("victim"):
            raise OSError(errno.EIO, "boom")
        return real_lstat(path, *args, **kwargs)

    monkeypatch.setattr(fs.os, "lstat", lstat)
    with pytest.raises(ProductWriteError, match="victim"):
        _envi(make_product(), tmp_path, "victim")
    with pytest.raises(ProductWriteError, match="victim"):
        quicklook_writer(make_product(), tmp_path, "victim")


def test_mkdir_failure_is_wrapped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """m3: failing to create the temporary directory raises ProductWriteError."""
    real_mkdir = Path.mkdir

    def mkdir(self: Path, *args: Any, **kwargs: Any) -> None:
        if self.name.endswith(".tmp"):
            raise OSError(errno.ENOSPC, "full")
        real_mkdir(self, *args, **kwargs)

    monkeypatch.setattr(Path, "mkdir", mkdir)
    with pytest.raises(ProductWriteError, match="full"):
        _zarr(make_product(), tmp_path, "p")
    assert listing(tmp_path) == []


def test_unreadable_parent_stat_is_wrapped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """m3: failing to stat the (resolved) parent raises ProductWriteError."""
    real_stat = Path.stat
    parent = tmp_path.resolve()

    def stat_(self: Path, *args: Any, **kwargs: Any) -> os.stat_result:
        if self == parent:
            raise PermissionError(errno.EACCES, "no")
        return real_stat(self, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", stat_)
    with pytest.raises(ProductWriteError, match="cannot inspect directory"):
        _envi(make_product(), tmp_path, "p")


def test_symlinked_target_still_refused_with_predicate(tmp_path: Path) -> None:
    """M5 control: a symlink target is refused as before."""
    real = tmp_path / "real"
    real.mkdir()
    (tmp_path / "link").symlink_to(real)
    with pytest.raises(UnsafePathError):
        _envi(make_product(), tmp_path, "link", overwrite=True)
