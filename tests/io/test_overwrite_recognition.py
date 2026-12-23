"""WP-1.7i items 3 and 5: a failed overwrite never loses the old product, and ``overwrite=True``
replaces only what the reader would read (and never deletes across a mount point)."""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from tests.io.conftest import make_product, tree_bytes

import orss.io._fs as fs
from orss.errors import ProductWriteError, UnreplaceableTargetError
from orss.io import read_envi, read_zarr, write_envi, write_zarr

not_root = pytest.mark.skipif(
    (not hasattr(os, "geteuid") or os.geteuid() == 0),
    reason="root and Windows ignore directory permissions",
)


def accepts_marked(path: Path) -> str | None:
    return None if (path / "who").is_file() else "no marker"


def _old_product(root: Path) -> Path:
    old = root / "t"
    old.mkdir()
    (old / "who").write_text("OLD")
    (old / "payload").write_text("OLD" * 100)
    return old


# ------------------------------------------------------------------ item 3: _restore


def _obstruct_file(path: Path) -> None:
    path.write_text("a file somebody created in the gap")


def _obstruct_fifo(path: Path) -> None:
    if not hasattr(os, "mkfifo"):
        pytest.skip("Windows has no FIFOs")
    os.mkfifo(path)


def _obstruct_symlink(path: Path) -> None:
    path.symlink_to(path.parent / "elsewhere")


def _obstruct_symlink_to_directory(path: Path) -> None:
    (path.parent / "elsewhere").mkdir()
    path.symlink_to(path.parent / "elsewhere", target_is_directory=True)


@pytest.mark.parametrize(
    "obstruct",
    [_obstruct_file, _obstruct_fifo, _obstruct_symlink, _obstruct_symlink_to_directory],
    ids=["file", "fifo", "dangling-symlink", "symlink-to-directory"],
)
def test_a_non_directory_put_at_the_target_between_the_renames_keeps_the_backup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, obstruct: Callable[[Path], None]
) -> None:
    """WP-1.7i item 3: between moving the old product aside and moving the new one in, something
    that is not a directory appears at the target. The rename of the new product fails (ENOTDIR),
    so does the rename back; the old product's backup must NOT be deleted (it is the only copy):
    it is kept and named in the ProductWriteError, with its content intact."""
    old = _old_product(tmp_path)
    real_rename = Path.rename

    def rename(self: Path, target: Any) -> Path:
        result = real_rename(self, target)
        if self.name == "t" and str(target).endswith(".old"):  # just moved the old one aside
            obstruct(old)
        return result

    monkeypatch.setattr(Path, "rename", rename)
    with (
        pytest.raises(ProductWriteError, match=r"kept at") as caught,
        fs.atomic_directory(tmp_path, "t", overwrite=True, replaceable=accepts_marked) as tmp,
    ):
        (tmp / "who").write_text("NEW")
    monkeypatch.undo()
    backups = [p for p in tmp_path.iterdir() if p.name.endswith(".old")]
    assert len(backups) == 1, sorted(p.name for p in tmp_path.iterdir())
    assert str(backups[0]) in str(caught.value)
    assert (backups[0] / "who").read_text() == "OLD"
    assert (backups[0] / "payload").read_text() == "OLD" * 100
    assert not [p for p in tmp_path.iterdir() if p.name.endswith(".tmp")]
    assert os.path.lexists(old)  # what appeared at the target is left alone


def test_a_directory_at_the_target_still_supersedes_the_backup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WP-1.7i item 3 (control, the race fix kept): when a non-empty *directory* is at the
    target the other writer won (ENOTEMPTY): the backup is superseded and removed, and the
    writer retries and succeeds."""
    old = _old_product(tmp_path)
    real_rename = Path.rename
    done = []

    def rename(self: Path, target: Any) -> Path:
        result = real_rename(self, target)
        if self.name == "t" and str(target).endswith(".old") and not done:
            done.append(1)
            old.mkdir()
            (old / "who").write_text("OTHER")
        return result

    monkeypatch.setattr(Path, "rename", rename)
    with fs.atomic_directory(tmp_path, "t", overwrite=True, replaceable=accepts_marked) as tmp:
        (tmp / "who").write_text("NEW")
    monkeypatch.undo()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["t"]
    assert (old / "who").read_text() == "NEW"


# ------------------------------------------------------------------ item 5: backups and devices


@not_root
def test_a_backup_that_cannot_be_fully_removed_is_an_error(tmp_path: Path) -> None:
    """WP-1.7i item 5: the new product is in place but part of the old one could not be deleted
    (an unwritable subdirectory): that is ProductWriteError naming what is left, not success."""
    old = _old_product(tmp_path)
    (old / "sub").mkdir()
    (old / "sub" / "stuck").write_text("x")
    (old / "sub").chmod(0o500)
    try:
        with (
            pytest.raises(ProductWriteError, match=r"could not be removed completely") as caught,
            fs.atomic_directory(tmp_path, "t", overwrite=True, replaceable=accepts_marked) as tmp,
        ):
            (tmp / "who").write_text("NEW")
        leftovers = [p for p in tmp_path.iterdir() if p.name.endswith(".old")]
        assert len(leftovers) == 1
        assert str(leftovers[0]) in str(caught.value)
        assert (tmp_path / "t" / "who").read_text() == "NEW"  # the new product is in place
    finally:
        for sub in tmp_path.glob(".t.*.old/sub"):
            sub.chmod(0o700)


def test_deletion_never_crosses_a_device_boundary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WP-1.7i item 5: a directory with an entry on another device (a mount point below the
    target) is refused although the predicate accepts it, and nothing is changed. The device
    number of one entry is faked (a real mount needs privileges)."""
    old = _old_product(tmp_path)
    (old / "mnt").mkdir()
    (old / "mnt" / "data").write_text("belongs to another file system")
    before = tree_bytes(old)
    real_stat = fs._os.entry_stat

    def entry_stat(entry: os.DirEntry[str]) -> os.stat_result:
        info = real_stat(entry)
        if entry.name != "mnt":
            return info
        values = list(info)
        values[2] += 1  # st_dev
        return os.stat_result(values)

    monkeypatch.setattr(fs._os, "entry_stat", entry_stat)
    with (
        pytest.raises(UnreplaceableTargetError, match=r"another file system"),
        fs.atomic_directory(tmp_path, "t", overwrite=True, replaceable=accepts_marked),
    ):
        raise AssertionError("must be refused before the body runs")
    monkeypatch.undo()
    assert tree_bytes(old) == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["t"]


def test_a_swapped_in_directory_is_reported_as_what_happened(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WP-1.7i item 12: when what was moved aside is not what was checked (another process
    swapped the directory between the check and the rename), the error says so (it names the
    swap, not just 'not an ORSS product'), puts the swapped-in directory back and writes
    nothing."""
    old = _old_product(tmp_path)
    real_rename = Path.rename

    def rename(self: Path, target: Any) -> Path:
        if self.name == "t" and str(target).endswith(".old"):
            shutil.rmtree(self)  # the checked directory is replaced by somebody else's data
            self.mkdir()
            (self / "precious.txt").write_text("not an ORSS product")
        return real_rename(self, target)

    monkeypatch.setattr(Path, "rename", rename)
    with (
        pytest.raises(UnreplaceableTargetError, match=r"swapped it for something else"),
        fs.atomic_directory(tmp_path, "t", overwrite=True, replaceable=accepts_marked),
    ):
        pass
    monkeypatch.undo()
    assert (old / "precious.txt").read_text() == "not an ORSS product"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["t"]


# ------------------------------------------------------------------ item 5: the Zarr rule


def _zarr(tmp_path: Path) -> Path:
    return write_zarr(make_product(), tmp_path, "p.zarr", chunk_side=2)


def _refused(tmp_path: Path, store: Path, *, match: str) -> None:
    before = tree_bytes(store)
    with pytest.raises(UnreplaceableTargetError, match=match):
        write_zarr(make_product(), tmp_path, store.name, overwrite=True)
    assert tree_bytes(store) == before
    assert sorted(p.name for p in tmp_path.iterdir()) == [store.name]


def test_zarr_overwrite_replaces_a_store_it_wrote(tmp_path: Path) -> None:
    """WP-1.7i item 5 (control): a store written by write_zarr (many chunks) is replaced, and
    nothing is left beside the result."""
    store = _zarr(tmp_path)
    write_zarr(make_product(rows=3, cols=3), tmp_path, "p.zarr", overwrite=True)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["p.zarr"]
    with read_zarr(store) as product:
        assert product.rows == 3


def test_zarr_marker_without_layers_is_not_replaced(tmp_path: Path) -> None:
    """WP-1.7i item 5: a directory with an ORSS-marked zarr.json that lists no layer (which
    read_zarr refuses) is not replaced."""
    store = tmp_path / "p.zarr"
    store.mkdir()
    (store / "zarr.json").write_text(
        json.dumps(
            {
                "zarr_format": 3,
                "node_type": "group",
                "attributes": {
                    "orss_product": {"format": "orss.product", "format_version": 1, "layers": []}
                },
            }
        )
    )
    (store / "notes.txt").write_text("user data")
    _refused(tmp_path, store, match="lists no ORSS layers|does not open")


def test_zarr_listed_layer_without_its_zarr_json_is_not_replaced(tmp_path: Path) -> None:
    """WP-1.7i item 5: every listed layer needs its zarr.json."""
    store = _zarr(tmp_path)
    (store / "labels" / "zarr.json").unlink()
    _refused(tmp_path, store, match="exactly 'zarr.json' and 'c'")


@pytest.mark.parametrize("where", ["labels/c", "labels/c/0", "dn/c/0/1"])
@pytest.mark.parametrize("name", ["notes.txt", ".DS_Store", "007", "1.5"])
def test_zarr_user_files_under_c_are_not_deleted(tmp_path: Path, where: str, name: str) -> None:
    """WP-1.7i item 5: nothing under <layer>/c/ is taken on trust: a user file, a hidden file or a
    badly named one (alone, or extra among the chunks) makes the store not replaceable."""
    store = _zarr(tmp_path)
    (store / where / name).write_text("user data")
    _refused(tmp_path, store, match="chunk name|hold|does not open|more than|not a chunk")


def test_zarr_hidden_file_at_the_root_is_read_but_not_replaced(tmp_path: Path) -> None:
    """WP-1.7i item 5/6 decision: the reader ignores a hidden file such as .DS_Store, but
    overwrite=True does not delete a store that has one (it might be somebody's file): move it
    or delete it first. The message says what it holds."""
    store = _zarr(tmp_path)
    (store / ".DS_Store").write_bytes(b"\x00\x00")
    read_zarr(store).close()
    _refused(tmp_path, store, match=r"\.DS_Store")


def test_zarr_store_that_the_reader_refuses_is_not_replaced(tmp_path: Path) -> None:
    """WP-1.7i item 5: whatever read_zarr refuses (a missing chunk, a corrupt layer document)
    is not replaceable, although its marker is intact."""
    store = _zarr(tmp_path)
    chunk = next(p for p in (store / "dn" / "c").rglob("*") if p.is_file())
    chunk.unlink()
    _refused(tmp_path, store, match="does not open")
    chunk.write_bytes(b"x")
    (store / "labels" / "zarr.json").write_text("{not json")
    _refused(tmp_path, store, match="does not open")


def test_zarr_symlink_inside_the_store_is_not_replaced(tmp_path: Path) -> None:
    """WP-1.7i item 5: a symlink anywhere in the tree (here a chunk) refuses the replacement."""
    store = _zarr(tmp_path)
    chunk = next(p for p in (store / "dn" / "c").rglob("*") if p.is_file())
    target = tmp_path.parent / "outside.bin"
    target.write_bytes(chunk.read_bytes())
    chunk.unlink()
    chunk.symlink_to(target)
    _refused(tmp_path, store, match="symlink")


# ------------------------------------------------------------------ item 5: the ENVI rule


def _bundle(tmp_path: Path) -> Path:
    return write_envi(make_product(), "dn", tmp_path, "b.envi")


def _refused_envi(tmp_path: Path, bundle: Path, *, match: str) -> None:
    before = tree_bytes(bundle)
    with pytest.raises(UnreplaceableTargetError, match=match):
        write_envi(make_product(), "dn", tmp_path, bundle.name, overwrite=True)
    assert tree_bytes(bundle) == before
    assert sorted(p.name for p in tmp_path.iterdir()) == [bundle.name]


def test_envi_overwrite_replaces_a_bundle_the_reader_reads(tmp_path: Path) -> None:
    """WP-1.7i item 5 (control): a bundle that reads is replaced."""
    bundle = _bundle(tmp_path)
    read_envi(bundle)
    write_envi(make_product(rows=3), "dn", tmp_path, "b.envi", overwrite=True)
    assert read_envi(bundle)["dn"].shape[0] == 3


def test_envi_bundle_the_reader_refuses_is_not_replaced(tmp_path: Path) -> None:
    """WP-1.7i item 5: a bundle with the right three names and header lines but which read_envi
    refuses (data file truncated; data digest line removed) is not replaced."""
    bundle = _bundle(tmp_path)
    image = bundle / "dn.img"
    image.write_bytes(image.read_bytes()[:-2])
    _refused_envi(tmp_path, bundle, match="does not read as an ORSS ENVI bundle")
    shutil.rmtree(bundle)
    bundle = _bundle(tmp_path)
    header = bundle / "dn.hdr"
    header.write_text(
        "".join(
            line + "\n"
            for line in header.read_text().splitlines()
            if not line.startswith("orss data sha256")
        )
    )
    _refused_envi(tmp_path, bundle, match="does not read as an ORSS ENVI bundle")


def test_envi_bundle_with_a_hidden_file_is_not_replaced(tmp_path: Path) -> None:
    """WP-1.7i item 5/6: the reader ignores .DS_Store, overwrite does not delete around it."""
    bundle = _bundle(tmp_path)
    (bundle / ".DS_Store").write_bytes(b"\x00")
    read_envi(bundle)
    _refused_envi(tmp_path, bundle, match="more than the three files")


@pytest.mark.parametrize("alive", [False, True])
def test_the_next_overwrite_puts_back_what_a_killed_writer_left_aside(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, alive: bool
) -> None:
    """WP-2.14e: killed between the two renames, the old product is only under a hidden name.
    A writer that is still running is between them itself and is left alone."""
    _old_product(tmp_path)
    (tmp_path / "t").rename(tmp_path / ".t.0000109200000000.old")
    monkeypatch.setattr(fs._os, "process_alive", lambda _: alive)

    def write() -> None:
        with fs.atomic_directory(tmp_path, "t", overwrite=True, replaceable=accepts_marked):
            raise KeyboardInterrupt  # before the new product is put in place

    with pytest.raises(KeyboardInterrupt):
        write()
    assert (tmp_path / "t").is_dir() is not alive
    assert ("put back" in caplog.text) is not alive
