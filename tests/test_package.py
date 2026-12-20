"""Package tree, version and error hierarchy."""

import ast
import importlib
import importlib.metadata
import tomllib
from pathlib import Path

import pytest

import orss
from orss.errors import OrssError

# Subpackages named in docs/DEVELOPMENT_PLAN.md section 10 and WP-0.1 AC4.
PLANNED_SUBPACKAGES = (
    "core",
    "materials",
    "atmosphere",
    "scene",
    "render",
    "platform",
    "instrument",
    "truth",
    "io",
    "factory",
    "services",
    "cli",
    "api",
    "mcp",
)


@pytest.mark.parametrize("name", PLANNED_SUBPACKAGES)
def test_planned_subpackage_is_importable_and_documented(name: str) -> None:
    """WP-0.1 AC4: each planned subpackage imports and has a substantive docstring."""
    module = importlib.import_module(f"orss.{name}")
    assert module.__file__ is not None
    assert Path(module.__file__).name == "__init__.py"
    doc = module.__doc__
    assert doc is not None
    assert len(doc.split()) >= 10, f"orss.{name} needs a one-paragraph docstring"


@pytest.mark.parametrize("name", PLANNED_SUBPACKAGES)
def test_subpackage_init_holds_only_its_docstring(name: str, repo_root: Path) -> None:
    """WP-0.1 AC4: subpackage __init__.py files carry a docstring and nothing else."""
    source = (repo_root / "src" / "orss" / name / "__init__.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    assert len(tree.body) == 1
    node = tree.body[0]
    assert isinstance(node, ast.Expr)
    assert isinstance(node.value, ast.Constant)
    assert isinstance(node.value.value, str)


def test_package_tree_matches_plan(repo_root: Path) -> None:
    """WP-0.1 AC4: every planned subpackage exists as a regular package in src/orss."""
    package_dir = repo_root / "src" / "orss"
    found = {p.parent.name for p in package_dir.glob("*/__init__.py")}
    missing = set(PLANNED_SUBPACKAGES) - found
    assert not missing, f"missing subpackages: {sorted(missing)}"


def test_orss_error_is_the_base_exception() -> None:
    """WP-0.1 AC4: orss.errors.OrssError exists, derives from Exception and can be caught."""
    assert issubclass(OrssError, Exception)
    assert OrssError.__doc__

    class _SpecificError(OrssError):
        pass

    with pytest.raises(OrssError, match="boom"):
        raise _SpecificError("boom")


def test_version_is_single_sourced(repo_root: Path) -> None:
    """WP-0.1 AC3: the version lives only in orss/__init__.py and installed metadata agrees."""
    pyproject = tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))
    project = pyproject["project"]
    assert "version" not in project
    assert "version" in project["dynamic"]
    assert pyproject["tool"]["hatch"]["version"]["path"] == "src/orss/__init__.py"
    assert importlib.metadata.version("orss") == orss.__version__
    assert orss.__version__


def test_package_is_typed(repo_root: Path) -> None:
    """WP-0.1 AC3: the package ships a py.typed marker so mypy users get its types."""
    assert (repo_root / "src" / "orss" / "py.typed").is_file()
