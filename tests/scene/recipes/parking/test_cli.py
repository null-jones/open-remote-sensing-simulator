"""``orss scene new`` and a scene that does not validate (WP-1.13k, B5)."""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from orss.cli.main import build_app
from orss.services import recipes
from orss.services.projects.models import IssueInfo


def test_wp113k_nothing_is_written_for_an_invalid_scene(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    broken = IssueInfo(
        document="scene", source="", path="/materials", line=None, severity="error",
        code="too_many", message="too many shapes", value=None,
    )  # fmt: skip
    monkeypatch.setattr(
        recipes, "recipe_document", lambda *a, **k: recipes.RecipeText("x: 1\n", (broken,), {})
    )
    out = tmp_path / "park.yaml"
    done = CliRunner().invoke(build_app(), ["scene", "new", "car-park", "--out", str(out)])
    assert done.exit_code == 1
    assert not out.exists()
    assert "wrote park" not in done.output and f"wrote {out}" not in done.output
    assert "nothing was written" in done.output
