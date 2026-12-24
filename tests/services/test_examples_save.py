"""WP-2.3b and 2.3c: every example saves into a project as it is, and every run passes its
check there."""

from pathlib import Path

import pytest
from tests.example_models import needs_models

from orss.services import SaveResult, save_document
from orss.services.geometry import report_run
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
def project(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[Path, SaveResult]]:
    workspace = Workspace(tmp_path_factory.mktemp("examples") / "w", create=True)
    workspace.create("p", "p", "")
    root = workspace.path("p")
    return root, {
        path: save_document(root, kind, path.name.split(".")[0], path.read_text(), author="test")
        for kind, path in documents()
    }


@pytest.mark.parametrize(
    "path", [p for _, p in documents()], ids=lambda p: str(p.relative_to(EXAMPLES))
)
def test_every_example_saves_into_a_project(
    project: tuple[Path, dict[Path, SaveResult]], path: Path
) -> None:
    saved = project[1]
    assert saved[path].valid, saved[path].issues


RUNS = sorted(
    p.name.removesuffix(".run.yaml")
    for p in EXAMPLES.glob("*.run.yaml")
    if not needs_models(p.name)
)


@pytest.mark.parametrize("name", RUNS)
def test_every_example_run_passes_its_check(
    project: tuple[Path, dict[Path, SaveResult]], name: str
) -> None:
    root, saved = project
    assert saved[EXAMPLES / f"{name}.run.yaml"].valid
    report, _ = report_run(root, name)
    assert [p.message for p in report.problems] == []
