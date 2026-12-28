"""WP-2.18e: ``orss disk`` lists and removes what takes disk."""

from pathlib import Path

from typer.testing import CliRunner

from orss.cli.main import app
from orss.services.projects import Workspace


def test_wp218e_13_orss_disk_lists_asks_and_deletes(tmp_path: Path) -> None:
    workspace = Workspace(tmp_path / "ws", create=True)
    workspace.create("p", "P")
    run = workspace.path("p") / "outputs" / "car-run"
    run.mkdir()
    (run / "cube.bin").write_bytes(b"x" * 3000)
    cli, at = CliRunner(), ["--workspace", str(workspace.root)]
    listed = cli.invoke(app, ["disk", "list", *at])
    assert listed.exit_code == 0, listed.output
    assert "p run car-run" in listed.output
    refused = cli.invoke(app, ["disk", "delete", "p", "run", "car-run", *at], input="n\n")
    assert refused.exit_code == 1
    assert run.is_dir()
    done = cli.invoke(app, ["disk", "delete", "p", "run", "car-run", "--yes", *at])
    assert done.exit_code == 0, done.output
    assert not run.exists()
    again = cli.invoke(app, ["disk", "delete", "p", "run", "car-run", "--yes", *at])
    assert again.exit_code == 1
    assert "no run" in again.output
