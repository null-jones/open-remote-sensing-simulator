"""Taking back the pictures of a running job (``ProgressReporter.withdraw_preview``)."""

from __future__ import annotations

import os
from pathlib import Path

from orss.services.jobs.context import ProgressReporter
from orss.services.jobs.runner import _touch


def _reporter(directory: Path) -> ProgressReporter:
    return ProgressReporter(directory / "progress.json", directory / "log.txt")


def test_the_picture_and_its_figures_are_taken_back(tmp_path: Path) -> None:
    reporter = _reporter(tmp_path)
    reporter.report(0.5, "rendering")
    reporter.publish_preview(b"png", "{}")
    before = (tmp_path / "progress.json").read_text()
    reporter.withdraw_preview()
    assert not (tmp_path / "preview.json").exists()
    assert not (tmp_path / "preview.png").exists()
    assert (tmp_path / "progress.json").read_text() != before, "it counts as a change"


def test_the_figures_go_even_if_the_picture_cannot(tmp_path: Path) -> None:
    reporter = _reporter(tmp_path)
    reporter.publish_preview(b"png", "{}")
    (tmp_path / "preview.png").unlink()
    (tmp_path / "preview.png").mkdir()  # cannot be written over, or unlinked as a file
    (tmp_path / "preview.png" / "kept").write_bytes(b"")
    reporter.withdraw_preview()
    assert not (tmp_path / "preview.json").exists()


def test_asking_for_the_picture_is_seen_by_the_job(tmp_path: Path) -> None:
    reporter = _reporter(tmp_path)
    assert reporter.preview_asked_age_s() is None
    marker = tmp_path / "preview.asked"
    _touch(marker)
    age = reporter.preview_asked_age_s()
    assert age is not None
    assert age < 60.0
    os.utime(marker, (0, 0))
    old = reporter.preview_asked_age_s()
    assert old is not None
    assert old > 3600.0
    _touch(marker)
    again = reporter.preview_asked_age_s()  # 0.0 where the clock is coarse
    assert again is not None
    assert again < 60.0


def test_the_mark_is_never_made_through_a_link(tmp_path: Path) -> None:
    target = tmp_path / "elsewhere"
    target.write_bytes(b"kept")
    os.utime(target, (0, 0))
    (tmp_path / "preview.asked").symlink_to(target)
    _touch(tmp_path / "preview.asked")
    assert target.stat().st_mtime == 0.0
