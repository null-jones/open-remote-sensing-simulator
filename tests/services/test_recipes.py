"""Recipes through the service layer, the CLI and the MCP server."""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from orss.cli.main import build_app
from orss.errors import InvalidRecipeParameterError
from orss.services.projects import create_project, get_document
from orss.services.recipes import recipe_document, recipe_parameters, save_recipe
from orss.services.specs.documents import check_text


def test_recipe_document_and_parameters() -> None:
    built = recipe_document("car_park", {"bays": 8})
    assert not built.issues
    assert check_text(built.text, kind="scene").spec is not None
    assert "crack_m_per_m2" in recipe_parameters("car_park")
    with pytest.raises(
        InvalidRecipeParameterError, match="car_park, container_terminal, lawn, pool"
    ):
        recipe_document("pond")


def test_save_recipe_into_a_project(tmp_path: Path) -> None:
    root = tmp_path / "demo"
    create_project(root, "Demo")
    saved = save_recipe(root, "main", "lawn", {"seed": 2})
    assert saved.created
    assert saved.valid
    again = get_document(root, "scene", "main")
    built = recipe_document("lawn", {"seed": 2}).text
    assert check_text(again.text, kind="scene").spec == check_text(built, kind="scene").spec
    tried = save_recipe(root, "other", "lawn", dry_run=True)
    assert tried.valid
    assert not tried.created


def test_cli_writes_a_scene(tmp_path: Path) -> None:
    runner = CliRunner()
    out = tmp_path / "park.yaml"
    done = runner.invoke(
        build_app(),
        ["scene", "new", "car-park", "--bays", "8", "--set", "litter_per_100m2=2",
         "--out", str(out)],
    )  # fmt: skip
    assert done.exit_code == 0, done.output
    assert out.read_text() == recipe_document("car_park", {"bays": 8, "litter_per_100m2": 2}).text
    refused = runner.invoke(build_app(), ["scene", "new", "car-park", "--out", str(out)])
    assert refused.exit_code == 1
    assert "exists" in refused.output
    printed = runner.invoke(build_app(), ["scene", "new", "lawn", "--width-m", "20"])
    assert printed.exit_code == 0
    assert "kind: scene" in printed.output


@pytest.mark.parametrize(
    ("arguments", "says"),
    [
        (["--set", "nonsense=1"], "nonsense"),
        (["--set", "bays"], "NAME=VALUE"),
        (["--set", "dirt=[1"], "YAML"),
        (["--bays", "2"], "bays"),
        (["--project", "p", "--out", "x"], "--project"),
    ],
)
def test_cli_errors_name_the_parameter(arguments: list[str], says: str) -> None:
    done = CliRunner().invoke(build_app(), ["scene", "new", "car-park", *arguments])
    assert done.exit_code == 1
    assert says in done.output


def test_cli_saves_into_a_project(tmp_path: Path) -> None:
    root = tmp_path / "demo"
    create_project(root, "Demo")
    runner = CliRunner()
    command = ["scene", "new", "lawn", "--project", str(root), "--name", "grass"]
    first = runner.invoke(build_app(), command)
    assert first.exit_code == 0
    assert "revision 1" in first.output
    stale = runner.invoke(build_app(), [*command, "--seed", "5"])
    assert stale.exit_code == 2
    replaced = runner.invoke(build_app(), [*command, "--seed", "5", "--base-revision", "1"])
    assert replaced.exit_code == 0
    assert "revision 2" in replaced.output
    broken = runner.invoke(
        build_app(), ["scene", "new", "lawn", "--project", str(tmp_path / "no"), "--name", "x"]
    )
    assert broken.exit_code == 2


def test_review_s3_named_spectra_are_one_note_without_a_pack_and_no_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("ORSS_MATERIAL_PACK", raising=False)
    monkeypatch.delenv("ORSS_OPENSPECLIB_DIR", raising=False)
    params = {"layout": "roadside", "bays": 24, "seed": 2}
    built = recipe_document("car_park", params)
    assert "spectrum_ids" in built.text  # or the case shows nothing
    assert built.issues == ()
    assert len(built.notes) == 1
    root = tmp_path / "demo"
    create_project(root, "Demo")
    saved = save_recipe(root, "main", "car_park", params)
    assert saved.created
    assert saved.warnings == ()
    assert built.notes[0] in saved.message
    result = CliRunner().invoke(build_app(), ["scene", "new", "car-park", "--set",
                                              "layout=roadside", "--bays", "24",
                                              "--out", str(tmp_path / "a.yaml")])  # fmt: skip
    assert result.exit_code == 0, result.output
    assert "warning" not in result.output
    assert result.output.count("note: some materials") == 1


def test_the_command_line_writes_a_pool(tmp_path: Path) -> None:
    """WP-8.3a: ``orss scene new pool``."""
    out = tmp_path / "pool.yaml"
    done = CliRunner().invoke(
        build_app(), ["scene", "new", "pool", "--deep-m", "6", "--out", str(out)]
    )
    assert done.exit_code == 0, done.output
    assert out.read_text(encoding="utf-8") == recipe_document("pool", {"deep_m": 6.0}).text
