"""WP-1.3g finding 6: saving is atomic, never overwrites by accident, and fails with the
package's own error, leaving nothing behind.

Real concurrency: ``saveworker.py`` processes call ``save`` on the same names at the same
wall-clock instant, in many rounds.
"""

from __future__ import annotations

import errno
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import pytest
from packkit import GRID, direct_pack

from orss.errors import MaterialError, PackExistsError, PackWriteError
from orss.materials import MaterialPack

WORKER = Path(__file__).parent / "saveworker.py"


@pytest.fixture(scope="module")
def pack() -> MaterialPack:
    pack: MaterialPack = direct_pack(4, GRID)
    return pack


def entries(directory: Path) -> list[str]:
    return sorted(p.name for p in directory.iterdir())


def test_save_writes_a_loadable_pack_and_leaves_only_it(tmp_path: Path, pack: MaterialPack) -> None:
    """Finding 6: the committed file loads; the hidden temporary is gone."""
    path = pack.save(tmp_path / "a.parquet")
    assert entries(tmp_path) == ["a.parquet"]
    assert MaterialPack.load(path) == pack


def test_replacing_a_pack_waits_for_a_reader_that_holds_it(
    tmp_path: Path, pack: MaterialPack, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WP-2.14e: a direct replace fails on Windows while the pack is open; `orss._os` waits."""
    path = pack.save(tmp_path / "a.parquet")

    def refuse(*_: object) -> None:
        raise PermissionError(errno.EACCES, "in use")

    monkeypatch.setattr(Path, "replace", refuse)
    pack.save(path, overwrite=True)
    assert entries(tmp_path) == ["a.parquet"]


def test_a_name_created_between_the_check_and_the_commit_is_not_overwritten(
    tmp_path: Path, pack: MaterialPack, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Finding 6: the old check-then-rename could replace a file created in between. The target is
    created by "another process" after the existence check and before the commit (inside
    ``os.link``): the save fails with PackExistsError, the other file is untouched, no temporary
    remains."""
    target = tmp_path / "a.parquet"
    real_link = os.link

    def link_after_a_rival(src: Any, dst: Any, **kwargs: Any) -> None:
        Path(dst).write_bytes(b"the rival's file")
        real_link(src, dst, **kwargs)

    monkeypatch.setattr(os, "link", link_after_a_rival)
    with pytest.raises(PackExistsError):
        pack.save(target)
    assert target.read_bytes() == b"the rival's file"
    assert entries(tmp_path) == ["a.parquet"]


def test_an_existing_file_is_refused_without_overwrite_and_replaced_with_it(
    tmp_path: Path, pack: MaterialPack
) -> None:
    """Finding 6: ``overwrite=False`` (default) keeps an existing file; ``overwrite=True`` replaces
    it atomically."""
    target = tmp_path / "a.parquet"
    target.write_bytes(b"old")
    with pytest.raises(PackExistsError):
        pack.save(target)
    assert target.read_bytes() == b"old"
    pack.save(target, overwrite=True)
    assert MaterialPack.load(target) == pack
    assert entries(tmp_path) == ["a.parquet"]


def test_overwrite_uses_an_atomic_rename_so_a_reader_never_sees_a_partial_file(
    tmp_path: Path, pack: MaterialPack, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Finding 6: while the new file is being written the old file is intact; the new name appears
    by rename. Here the write is interrupted half way: the old content is untouched."""
    target = tmp_path / "a.parquet"
    pack.save(target)
    before = target.read_bytes()

    class BoomError(RuntimeError):
        pass

    def broken(self: Any, *args: Any, **kwargs: Any) -> None:
        raise BoomError

    monkeypatch.setattr(pq.ParquetWriter, "write_table", broken)
    with pytest.raises(BoomError):
        pack.save(target, overwrite=True)
    assert target.read_bytes() == before
    assert entries(tmp_path) == ["a.parquet"]


def test_a_directory_as_target_is_the_packages_error(tmp_path: Path, pack: MaterialPack) -> None:
    """Finding 6: saving onto a directory raised a raw IsADirectoryError; it is a PackWriteError
    (also an OSError, a MaterialError) saying so, with or without ``overwrite``."""
    (tmp_path / "d").mkdir()
    for overwrite in (False, True):
        with pytest.raises(PackWriteError, match="not a regular file") as caught:
            pack.save(tmp_path / "d", overwrite=overwrite)
        assert isinstance(caught.value, MaterialError | OSError)
    assert entries(tmp_path) == ["d"]


def test_a_missing_parent_directory_is_the_packages_error_with_the_cause(
    tmp_path: Path, pack: MaterialPack
) -> None:
    """Finding 6: a missing parent raised a raw FileNotFoundError; it is a PackWriteError whose
    ``__cause__`` is that FileNotFoundError."""
    with pytest.raises(PackWriteError) as caught:
        pack.save(tmp_path / "missing" / "a.parquet")
    assert isinstance(caught.value.__cause__, FileNotFoundError)
    assert entries(tmp_path) == []


def test_a_symbolic_link_as_target_is_refused_and_not_followed(
    tmp_path: Path, pack: MaterialPack
) -> None:
    """Finding 6: a symlink at the target name (even to a missing file, or to a file elsewhere) is
    never written through, with or without ``overwrite``."""
    elsewhere = tmp_path / "elsewhere.txt"
    elsewhere.write_bytes(b"keep")
    link = tmp_path / "link.parquet"
    link.symlink_to(elsewhere)
    dangling = tmp_path / "dangling.parquet"
    dangling.symlink_to(tmp_path / "nowhere")
    for target in (link, dangling):
        for overwrite in (False, True):
            with pytest.raises(PackWriteError, match="symbolic link"):
                pack.save(target, overwrite=overwrite)
    assert elsewhere.read_bytes() == b"keep"
    assert not (tmp_path / "nowhere").exists()


@pytest.mark.skipif(
    (not hasattr(os, "geteuid") or os.geteuid() == 0),
    reason="root and Windows ignore directory permissions",
)
def test_a_read_only_directory_is_the_packages_error_with_the_cause(
    tmp_path: Path, pack: MaterialPack
) -> None:
    """Finding 6: a PermissionError is wrapped, cause kept, nothing created."""
    directory = tmp_path / "ro"
    directory.mkdir()
    directory.chmod(0o500)
    try:
        with pytest.raises(PackWriteError) as caught:
            pack.save(directory / "a.parquet")
    finally:
        directory.chmod(0o700)
    assert isinstance(caught.value.__cause__, PermissionError)
    assert entries(directory) == []


@pytest.mark.parametrize("where", ["fsync", "replace", "link", "writer"])
def test_a_failure_while_writing_is_wrapped_with_its_cause_and_leaves_nothing(
    tmp_path: Path, pack: MaterialPack, monkeypatch: pytest.MonkeyPatch, where: str
) -> None:
    """Finding 6: a full disk at any step (flush/sync, rename, link, the Parquet writer's own
    error) is a PackWriteError whose ``__cause__`` is the original error; no temporary file and no
    target are left behind."""
    cause: Exception = OSError(errno.ENOSPC, "No space left on device")
    target = tmp_path / "a.parquet"

    def fail(*args: Any, **kwargs: Any) -> None:
        raise cause

    overwrite = False
    if where == "fsync":
        monkeypatch.setattr(os, "fsync", fail)
    elif where == "replace":
        monkeypatch.setattr(os, "replace", fail)
        overwrite = True
    elif where == "link":
        monkeypatch.setattr(os, "link", fail)
    else:
        import pyarrow as pa

        cause = pa.ArrowIOError("disk full")
        monkeypatch.setattr(pq.ParquetWriter, "write_table", fail)
    with pytest.raises(PackWriteError) as caught:
        pack.save(target, overwrite=overwrite)
    assert caught.value.__cause__ is cause
    assert str(target) in str(caught.value)
    assert entries(tmp_path) == []


def test_an_interrupt_during_the_write_leaves_nothing_behind(
    tmp_path: Path, pack: MaterialPack, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Finding 6: KeyboardInterrupt is not wrapped, and the temporary file is removed."""

    def interrupt(*args: Any, **kwargs: Any) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(pq.ParquetWriter, "write_table", interrupt)
    with pytest.raises(KeyboardInterrupt):
        pack.save(tmp_path / "a.parquet")
    assert entries(tmp_path) == []


def test_a_file_system_without_hard_links_falls_back_to_a_rename(
    tmp_path: Path, pack: MaterialPack, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Finding 6: if ``os.link`` is unsupported (EPERM, as on some network and FAT file systems)
    the pack is committed by rename; any other link error is an error."""

    def no_links(*args: Any, **kwargs: Any) -> None:
        raise OSError(errno.EPERM, "Operation not permitted")

    monkeypatch.setattr(os, "link", no_links)
    path = pack.save(tmp_path / "a.parquet")
    assert MaterialPack.load(path) == pack
    assert entries(tmp_path) == ["a.parquet"]
    with pytest.raises(PackExistsError):  # the fallback still refuses an existing name
        pack.save(tmp_path / "a.parquet")
    assert entries(tmp_path) == ["a.parquet"]


def test_the_temporary_is_a_hidden_sibling_named_after_the_target(
    tmp_path: Path, pack: MaterialPack, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Finding 6: while writing, the only other file is ``.<name>.<random>.tmp`` in the same
    directory (same file system, so the final step is atomic), hidden from ``*.parquet`` globs."""
    seen: list[list[str]] = []
    globbed: list[list[Path]] = []
    real = os.fsync

    def spy(fd: int) -> None:
        seen.append(entries(tmp_path))
        globbed.append(list(tmp_path.glob("*.parquet")))
        real(fd)

    monkeypatch.setattr(os, "fsync", spy)
    pack.save(tmp_path / "a.parquet")
    during = seen[0]
    assert len(during) == 1
    assert during[0].startswith(".a.parquet.")
    assert during[0].endswith(".tmp")
    assert globbed[0] == []


def test_the_pack_is_synced_before_the_name_is_committed(
    tmp_path: Path, pack: MaterialPack, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Finding 6: the file is fsynced while it still has only its temporary name, i.e. before the
    final name exists."""
    states: list[bool] = []
    real = os.fsync

    def spy(fd: int) -> None:
        states.append((tmp_path / "a.parquet").exists())
        real(fd)

    monkeypatch.setattr(os, "fsync", spy)
    pack.save(tmp_path / "a.parquet")
    assert states[0] is False


@pytest.mark.parametrize(
    ("overwrite", "rounds"),
    [
        pytest.param(False, 4, id="no-overwrite-4-rounds"),  # the recorded default configuration
        pytest.param(False, 12, id="no-overwrite-12-rounds", marks=pytest.mark.slow),
        pytest.param(True, 12, id="overwrite-12-rounds", marks=pytest.mark.slow),
    ],
)
def test_concurrent_saves_to_one_name_have_exactly_one_winner_without_overwrite(
    tmp_path: Path, overwrite: bool, rounds: int
) -> None:
    """Finding 6, real concurrency: 4 processes call ``save`` on the same names (one per round) at
    the same wall-clock instant (4 rounds in the default run; 12 rounds and the overwrite case
    under ``slow``). Without ``overwrite`` every round has exactly one ``ok`` and three
    ``exists``; the winner's file loads; no temporary remains and no other error occurs. With
    ``overwrite`` all four succeed in every round and the surviving file loads. (A race that the
    old check-then-rename allowed would show as two ``ok`` rounds.)"""
    workers = 4
    start = time.time() + 3.0  # time for every interpreter to start and import
    processes = [
        subprocess.Popen(
            [
                sys.executable,
                str(WORKER),
                str(tmp_path),
                str(w),
                str(rounds),
                str(start),
                "1" if overwrite else "0",
            ],
            stdout=subprocess.PIPE,
            text=True,
        )
        for w in range(workers)
    ]
    outcomes: dict[int, list[str]] = {r: [] for r in range(rounds)}
    for process in processes:
        out, _ = process.communicate(timeout=120)
        assert process.returncode == 0
        for line in out.splitlines():
            item = json.loads(line)
            outcomes[item["round"]].append(item["outcome"])
    for index, results in outcomes.items():
        assert len(results) == workers, (index, results)
        if overwrite:
            assert results == ["ok"] * workers, (index, results)
        else:
            assert sorted(results) == ["exists"] * (workers - 1) + ["ok"], (index, results)
        assert len(MaterialPack.load(tmp_path / f"race{index}.parquet")) == 4
    assert entries(tmp_path) == sorted(f"race{r}.parquet" for r in range(rounds))
