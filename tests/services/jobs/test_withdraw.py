"""Taking back the pictures of a running job (``ProgressReporter.withdraw_preview``)."""

from __future__ import annotations

from pathlib import Path

from orss.services.jobs.context import ProgressReporter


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
