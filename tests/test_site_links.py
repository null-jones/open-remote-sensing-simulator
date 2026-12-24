"""WP-2.17e, point 5: a download holds no ``docs/`` folder, so what the program says points to
the documentation site, and every page it names exists."""

import ast
import re
from collections.abc import Iterator
from pathlib import Path

from orss._site import SITE_URL, doc_url

REPO = Path(__file__).resolve().parents[1]
SOURCE = REPO / "src" / "orss"
NAMED = re.compile(r"""doc_url\(\s*["']([^"']+)["']""")
FILE = re.compile(r"(?:docs/|\bguides/|\bscience/|\bdevelopment/)[\w./-]*\.md")


def _said(path: Path) -> Iterator[tuple[int, str]]:
    """The strings of a module that a person may be shown: not docstrings (but those of
    commands, which are their help) and not schema field descriptions."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    silent = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            silent.add(id(node.value))  # a docstring of a module, class, function or attribute
        if isinstance(node, ast.FunctionDef) and any(
            "command" in ast.unparse(d) or "callback" in ast.unparse(d) for d in node.decorator_list
        ):
            first = node.body[0]
            if isinstance(first, ast.Expr):
                silent.discard(id(first.value))
        if isinstance(node, ast.keyword) and node.arg == "description":
            silent.update(id(inner) for inner in ast.walk(node.value))
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "doc_url":
            silent.update(id(arg) for arg in node.args)  # the page, not what is said
    if path.name == "_site.py":
        return
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and id(node) not in silent
        ):
            yield node.lineno, node.value


def test_the_address_is_the_sites() -> None:
    config = (REPO / "website" / "config.yml").read_text(encoding="utf-8")
    assert re.search(rf"^site_url: {re.escape(SITE_URL)}$", config, re.MULTILINE)
    assert doc_url("guides/data.md") == SITE_URL + "guides/data/"
    assert doc_url("guides/README.md#x") == SITE_URL + "guides/#x"


def test_nothing_the_program_says_names_a_file_of_the_docs() -> None:
    found = [
        f"{path.relative_to(REPO)}:{line}: {match.group(0)}"
        for path in sorted(SOURCE.rglob("*.py"))
        for line, text in _said(path)
        if (match := FILE.search(text)) and "://" not in text
    ]
    assert found == []


def test_every_page_the_program_names_exists() -> None:
    named = {
        (path.relative_to(REPO), page.partition("#")[0])
        for path in SOURCE.rglob("*.py")
        for page in NAMED.findall(path.read_text(encoding="utf-8"))
        if path.name != "_site.py"
    }
    assert len(named) >= 6
    assert sorted(f"{p}: {page}" for p, page in named if not (REPO / "docs" / page).is_file()) == []
