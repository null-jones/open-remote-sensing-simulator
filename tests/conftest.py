"""Shared fixtures. Paths are derived from this file, never from the working directory."""

import os
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="session")
def repo_root() -> Path:
    """Absolute path of the repository root."""
    return REPO_ROOT


@pytest.fixture
def clean_subprocess_env() -> dict[str, str]:
    """Environment for child Python processes, free of settings that would change their behaviour.

    Drops pytest and coverage variables (so a child pytest is not configured by the parent run),
    Python path overrides, and colour forcing.
    """
    blocked_prefixes = ("PYTEST_", "COV_CORE_", "COVERAGE_")
    blocked = {"PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP", "FORCE_COLOR"}
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in blocked and not key.startswith(blocked_prefixes)
    }
    env["PYTHONIOENCODING"] = "utf-8"
    env["NO_COLOR"] = "1"
    return env
