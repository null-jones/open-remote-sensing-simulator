"""WP-2.3b: every example document saves into a project as it is."""

from pathlib import Path

import pytest

from orss.services import SaveResult, save_document
from orss.services.projects import Workspace

EXAMPLES = Path(__file__).parents[2] / "examples"
#: documents in the order they refer to each other
FOLDERS = (("sensor", "sensors"), ("atmosphere", "atmospheres"), ("scene", "scenes"))


def documents() -> list[tuple[str, Path]]:
    found = [
        (kind, path) for kind, folder in FOLDERS for path in (EXAMPLES / folder).glob("*.yaml")
    ]
    runs = [("run", path) for path in EXAMPLES.glob("*.run.yaml")]
    return sorted(found, key=lambda d: (d[0] == "scene", d)) + sorted(runs)


@pytest.fixture(scope="module")
def saved(tmp_path_factory: pytest.TempPathFactory) -> dict[Path, SaveResult]:
    workspace = Workspace(tmp_path_factory.mktemp("examples") / "w", create=True)
    workspace.create("p", "p", "")
    root = workspace.path("p")
    return {
        path: save_document(root, kind, path.name.split(".")[0], path.read_text(), author="test")
        for kind, path in documents()
    }


@pytest.mark.parametrize(
    "path", [p for _, p in documents()], ids=lambda p: str(p.relative_to(EXAMPLES))
)
def test_every_example_saves_into_a_project(saved: dict[Path, SaveResult], path: Path) -> None:
    assert saved[path].valid, saved[path].issues
