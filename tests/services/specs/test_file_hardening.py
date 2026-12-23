"""WP-1.2b: reading referenced files: size bound, case portability, descriptor leaks, FIFOs."""

import contextlib
import gc
import os
import signal
import sys
import tracemalloc
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from orss.errors import SpecLoadError, SpecValidationError
from orss.services.specs import files
from orss.services.specs.crosscheck import load_run_bundle
from orss.services.specs.documents import load_file
from orss.services.specs.files import FileProblem, read_relative_file
from orss.services.specs.serialization import MAX_DOCUMENT_BYTES
from orss.specs.codes import IssueCode

RUN = """\
kind: run
schema_version: 0
scene: {path: scenes/flat_site.yaml}
sensor: {preset: __SENSOR__}
atmosphere: {preset: __ATMOSPHERE__}
seed: 3
"""

SCENE = """\
kind: scene
schema_version: 0
sun: {type: angles, solar_zenith_deg: 30, solar_azimuth_deg: 0}
ground: {material: soil}
materials:
  soil: {reflectance: {type: constant, value: 0.2}}
"""


@contextlib.contextmanager
def watchdog(seconds: int = 10) -> Iterator[None]:
    """Fail (instead of hanging the suite) if the block takes longer than ``seconds``.

    Uses ``SIGALRM`` and restores the previous handler and timer afterwards; skips where the
    signal does not exist (Windows).
    """
    if not hasattr(signal, "SIGALRM"):  # pragma: no cover - Windows
        pytest.skip("needs SIGALRM")

    def expired(signum: int, frame: Any) -> None:
        raise TimeoutError(f"still running after {seconds} s")

    previous = signal.signal(signal.SIGALRM, expired)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)


def preset_ids() -> tuple[str, str]:
    from orss.services.specs.preset_catalog import list_presets

    return list_presets("sensor")[0], list_presets("atmosphere")[0]


@pytest.fixture
def bundle(tmp_path: Path) -> Path:
    """A run with a scene file in ``scenes/`` and presets for the rest; returns the run path."""
    sensor, atmosphere = preset_ids()
    (tmp_path / "scenes").mkdir()
    (tmp_path / "scenes" / "flat_site.yaml").write_text(SCENE, encoding="utf-8")
    run = tmp_path / "run.yaml"
    run.write_text(RUN.replace("__SENSOR__", sensor).replace("__ATMOSPHERE__", atmosphere))
    return run


def issues_of(run: Path) -> list[tuple[str, str, IssueCode]]:
    with pytest.raises(SpecValidationError) as caught:
        load_run_bundle(run)
    return [(i.document, i.path, i.code) for i in caught.value.issues]


# --------------------------------------------------------------------------- size bound


def test_a_file_far_over_the_limit_is_not_read_whole(bundle: Path) -> None:
    """WP-1.2b: a referenced file 10 MB over the limit is cut at the limit, never read whole.

    The peak memory stays near the 4 MiB limit: measured 8.4 MB (the bytes and one copy of them);
    reading the whole 14.2 MB file would need at least 14.2 MB for the bytes alone, so the
    14 MB bound separates the two. Allocation sizes do not vary with machine speed. The result
    is ``too_large``.
    """
    scene = bundle.parent / "scenes" / "flat_site.yaml"
    with scene.open("wb") as handle:
        handle.write(b"# " + b"x" * (MAX_DOCUMENT_BYTES + 10 * 1024 * 1024 - 3))
    assert scene.stat().st_size > MAX_DOCUMENT_BYTES + 10 * 1024 * 1024 - 10
    tracemalloc.start()
    try:
        found = issues_of(bundle)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert found == [("scene", "", IssueCode.TOO_LARGE)]
    assert peak < 14e6, f"peaked at {peak / 1e6:.0f} MB"


def test_read_relative_file_returns_at_most_the_limit(tmp_path: Path) -> None:
    """WP-1.2b: the read stops at the byte limit even for a very large file."""
    path = tmp_path / "big.yaml"
    path.write_bytes(b"y" * 3_000_000)
    tracemalloc.start()
    try:
        data = read_relative_file(tmp_path, "big.yaml", 1000)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert len(data) == 1000
    assert peak < 1_000_000  # measured 0.002 MB; reading the 3 MB file whole needs over 3 MB


# --------------------------------------------------------------------------- descriptors


def open_descriptors() -> int:
    return sum(1 for _ in Path("/dev/fd").iterdir())


@pytest.mark.skipif(
    sys.platform not in ("darwin", "linux") or not Path("/dev/fd").is_dir(),
    reason="counts descriptors through /dev/fd",
)
def test_no_file_descriptor_leaks_over_1000_bundles(bundle: Path) -> None:
    """WP-1.2b: 1 000 loads cycling through success and every failure path leave no descriptor.

    Failures covered: missing file, directory, symbolic link, FIFO, case mismatch (where the file
    system has one), unsupported extension, unreadable text, and a file too large.
    """
    root = bundle.parent
    (root / "scenes" / "folder.yaml").mkdir()
    (root / "scenes" / "link.yaml").symlink_to(root / "scenes" / "flat_site.yaml")
    (root / "scenes" / "note.txt").write_text("x", encoding="utf-8")
    (root / "scenes" / "bad.yaml").write_text("a: [", encoding="utf-8")
    (root / "scenes" / "huge.yaml").write_bytes(b"# " + b"x" * (MAX_DOCUMENT_BYTES + 100))
    if hasattr(os, "mkfifo"):
        os.mkfifo(root / "scenes" / "pipe.yaml")
    targets = [
        "scenes/flat_site.yaml",
        "scenes/missing.yaml",
        "scenes/folder.yaml",
        "scenes/link.yaml",
        "scenes/note.txt",
        "scenes/bad.yaml",
        "scenes/huge.yaml",
        "nodir/x.yaml",
        "scenes/flat_site.yaml/x.yaml",
        "Scenes/Flat_Site.yaml",
    ]
    if hasattr(os, "mkfifo"):
        targets.append("scenes/pipe.yaml")
    original = bundle.read_text(encoding="utf-8")
    gc.collect()  # close what earlier tests in this process left to the collector
    before = open_descriptors()
    with watchdog(120):
        for i in range(1000):
            target = targets[i % len(targets)]
            bundle.write_text(original.replace("scenes/flat_site.yaml", target), encoding="utf-8")
            with contextlib.suppress(SpecValidationError, SpecLoadError):
                load_run_bundle(bundle)
    # Not equality: a descriptor left by an earlier test may close meanwhile. A leak on any one
    # path would add at least 1000 // len(targets) descriptors.
    assert open_descriptors() <= before


# --------------------------------------------------------------------------- hanging reads


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs FIFOs")
def test_a_fifo_reference_fails_fast_not_hangs(bundle: Path) -> None:
    """WP-1.2b: a FIFO as a referenced file is refused; a watchdog fails the test if it blocks.

    Without the non-blocking open, opening a FIFO with no writer blocks forever; the 10-second
    alarm turns that into a failure instead of a hung suite.
    """
    (bundle.parent / "scenes" / "pipe.yaml").unlink(missing_ok=True)
    os.mkfifo(bundle.parent / "scenes" / "pipe.yaml")
    bundle.write_text(
        bundle.read_text(encoding="utf-8").replace("flat_site.yaml", "pipe.yaml"), encoding="utf-8"
    )
    with watchdog(10):
        assert issues_of(bundle) == [("run", "/scene/path", IssueCode.INVALID_PATH)]
    with watchdog(10), pytest.raises(FileProblem) as caught:
        read_relative_file(bundle.parent, "scenes/pipe.yaml", 100)
    assert caught.value.code is IssueCode.INVALID_PATH
    with watchdog(10), pytest.raises(SpecLoadError):
        load_file(bundle.parent / "scenes" / "pipe.yaml")


def test_the_watchdog_really_interrupts() -> None:
    """WP-1.2b: the watchdog raises TimeoutError in a block that never returns, and cleans up."""

    def spin() -> None:
        with watchdog(1):
            while True:
                pass

    with pytest.raises(TimeoutError):
        spin()
    assert signal.getitimer(signal.ITIMER_REAL)[0] == 0.0


# --------------------------------------------------------------------------- letter case


def filesystem_is_case_insensitive(directory: Path) -> bool:
    probe = directory / "CaseProbe.tmp"
    probe.write_text("x", encoding="utf-8")
    try:
        return (directory / "caseprobe.tmp").exists()
    finally:
        probe.unlink()


def test_a_reference_with_the_wrong_letter_case_is_an_issue(bundle: Path) -> None:
    """WP-1.2b: ``Scenes/Flat_Site.yaml`` for ``scenes/flat_site.yaml`` is path_case_mismatch.

    On a case-insensitive file system (the macOS default) the file opens, so the check is what
    reports it; on a case-sensitive one it is simply not found. Both give a failing bundle, and
    the specific code is asserted only where the file system can open the wrong spelling.
    """
    root = bundle.parent
    for wrong in ("Scenes/flat_site.yaml", "scenes/Flat_Site.yaml", "Scenes/Flat_Site.yaml"):
        bundle.write_text(
            bundle.read_text(encoding="utf-8").replace("scenes/flat_site.yaml", wrong),
            encoding="utf-8",
        )
        found = issues_of(bundle)
        if filesystem_is_case_insensitive(root):
            assert found == [("run", "/scene/path", IssueCode.PATH_CASE_MISMATCH)], wrong
        else:
            assert found == [("run", "/scene/path", IssueCode.REFERENCE_NOT_FOUND)], wrong
        bundle.write_text(
            bundle.read_text(encoding="utf-8").replace(wrong, "scenes/flat_site.yaml"),
            encoding="utf-8",
        )
    assert load_run_bundle(bundle).scene.kind == "scene"  # the exact spelling still loads


def test_case_mismatch_message_names_both_spellings(bundle: Path) -> None:
    """WP-1.2b: the message shows the written and the real spelling (where it can be reached)."""
    if not filesystem_is_case_insensitive(bundle.parent):
        pytest.skip("the file system is case-sensitive: the wrong spelling does not open")
    with pytest.raises(FileProblem) as caught:
        read_relative_file(bundle.parent, "SCENES/flat_site.yaml", 100)
    assert caught.value.code is IssueCode.PATH_CASE_MISMATCH
    assert "'SCENES'" in caught.value.message
    assert "'scenes'" in caught.value.message


def test_both_spellings_present_is_not_a_mismatch(tmp_path: Path) -> None:
    """WP-1.2b: files differing only in case (case-sensitive systems) each open as themselves."""
    (tmp_path / "a.yaml").write_text("lower", encoding="utf-8")
    if filesystem_is_case_insensitive(tmp_path):
        pytest.skip("the file system cannot hold two names differing only in case")
    (tmp_path / "A.yaml").write_text("upper", encoding="utf-8")
    assert read_relative_file(tmp_path, "a.yaml", 10) == b"lower"
    assert read_relative_file(tmp_path, "A.yaml", 10) == b"upper"


def test_exact_spelling_of_digits_only_names_is_fine(tmp_path: Path) -> None:
    """WP-1.2b: a name with no letters has no case to mismatch and is never scanned."""
    (tmp_path / "123").mkdir()
    (tmp_path / "123" / "456.yaml").write_text("ok", encoding="utf-8")
    assert read_relative_file(tmp_path, "123/456.yaml", 10) == b"ok"


# --------------------------------------------------------------------------- messages


def test_reference_not_found_message_is_truncated(bundle: Path) -> None:
    """WP-1.2b: a ~1000-character missing reference is shortened in the message."""
    long = "/".join(["d" * 250] * 3) + "/x.yaml"
    bundle.write_text(
        bundle.read_text(encoding="utf-8").replace("scenes/flat_site.yaml", long), encoding="utf-8"
    )
    with pytest.raises(SpecValidationError) as caught:
        load_run_bundle(bundle)
    (issue,) = caught.value.issues
    assert issue.code is IssueCode.REFERENCE_NOT_FOUND
    assert len(issue.message) < 200
    assert "\u2026" in issue.message
    with pytest.raises(FileProblem) as problem:
        read_relative_file(bundle.parent, long, 10)
    assert len(problem.value.message) < 200


def test_references_read_by_path_as_on_windows(tmp_path: Path) -> None:
    """Where files cannot be opened relative to a directory, the same is refused."""
    (tmp_path / "scenes").mkdir()
    (tmp_path / "scenes" / "a.yaml").write_bytes(b"a")
    (tmp_path / "link").symlink_to(tmp_path / "scenes", target_is_directory=True)

    def read(relative: str) -> bytes:
        return files._read_by_path(tmp_path, relative.split("/"), relative, 10)

    assert read("scenes/a.yaml") == b"a"
    for relative, code in {
        "link/a.yaml": IssueCode.INVALID_PATH,
        "scenes/b.yaml": IssueCode.REFERENCE_NOT_FOUND,
        "scenes": IssueCode.INVALID_PATH,
    }.items():
        with pytest.raises(FileProblem) as caught:
            read(relative)
        assert caught.value.code is code, relative
    if filesystem_is_case_insensitive(tmp_path):
        with pytest.raises(FileProblem) as caught:
            read("Scenes/a.yaml")
        assert caught.value.code is IssueCode.PATH_CASE_MISMATCH
