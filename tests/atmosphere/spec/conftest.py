"""Every issue created during these tests must serialise to strict JSON and encode as UTF-8."""

import json

import pytest

from orss.specs.issues import Issue


@pytest.fixture(autouse=True)
def _issues_always_serialise(monkeypatch: pytest.MonkeyPatch) -> None:
    """WP-1.2: wrap Issue construction with an encodability check for the whole test."""
    original = Issue.__post_init__

    def checked(self: Issue) -> None:
        original(self)
        json.dumps(self.to_dict(), ensure_ascii=False, allow_nan=False).encode("utf-8")

    monkeypatch.setattr(Issue, "__post_init__", checked)
