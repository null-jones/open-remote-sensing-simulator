"""Fixtures for the project store tests: injected clock and ids, example documents."""

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from orss.services.projects import create_project

REPO = Path(__file__).resolve().parents[3]
EXAMPLES = REPO / "examples"


class FakeClock:
    """A deterministic UTC clock: each call is one second after the previous."""

    def __init__(self) -> None:
        self.now = datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)

    def __call__(self) -> datetime:
        value = self.now
        self.now += timedelta(seconds=1)
        return value


@pytest.fixture
def repo_root() -> Path:
    """The repository root, so tests never depend on the working directory."""
    return REPO


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def root(tmp_path: Path, clock: FakeClock) -> Path:
    """A fresh project."""
    path = tmp_path / "project"
    create_project(path, "Test project", "for tests", clock=clock, id_factory=lambda: "ab" * 16)
    return path


@pytest.fixture
def scene_text() -> str:
    return (EXAMPLES / "scenes" / "flat_site.yaml").read_text("utf-8")


@pytest.fixture
def sensor_text() -> str:
    return (EXAMPLES / "sensors" / "uav_multispectral.yaml").read_text("utf-8")


@pytest.fixture
def atmosphere_text() -> str:
    return (EXAMPLES / "atmospheres" / "clear_continental.yaml").read_text("utf-8")


@pytest.fixture
def run_text() -> str:
    return (EXAMPLES / "flat_site_sentinel2.run.yaml").read_text("utf-8")
