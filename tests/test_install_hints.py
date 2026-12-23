"""WP-2.0j: nothing tells anyone to install ORSS from a package index.

``orss`` and ``orss-core`` are not registered on PyPI, so a stranger could take the names, and a
command in our messages or pages would install their code.
"""

import re
from collections.abc import Iterator
from pathlib import Path

import pytest

#: Flip to True in the release that publishes ``orss`` and ``orss-core`` on PyPI.
PUBLISHED_ON_PYPI = False

_ROOT = Path(__file__).resolve().parents[1]
_FOLDERS = (".github", "docs", "rust", "schemas", "src", "studio", "validation")
_SKIPPED = {"__pycache__", "dist", "node_modules", "playwright-report", "target", "test-results"}
_TEXT = {".css", ".html", ".js", ".json", ".md", ".mjs", ".py", ".rs", ".toml", ".ts", ".tsx"}
_TEXT |= {".txt", ".yaml", ".yml"}

#: A command that fetches by name, then, on the same line, a package called orss*. A path to a
#: local folder or wheel (``./orss``, ``dist/orss_core-1.whl``) is not a name.
_FETCH = re.compile(
    r"\b(?:pip3?\s+(?:install|download)|pipx\s+(?:install|run)|uvx|"
    r"uv\s+(?:add|pip\s+install|tool\s+(?:install|run)))\b"
    r"[^\n;&|]{0,80}?(?<![\w./-])orss(?:[-_]core)?(?!\.\w|[\w/])",
    re.IGNORECASE,
)


def _files() -> Iterator[Path]:
    yield from (p for p in _ROOT.iterdir() if p.is_file() and p.suffix in _TEXT | {""})
    for folder in _FOLDERS:
        for directory, subfolders, names in (_ROOT / folder).walk():
            subfolders[:] = [name for name in subfolders if name not in _SKIPPED]
            yield from (directory / name for name in names if Path(name).suffix in _TEXT)


@pytest.mark.parametrize(
    "line",
    [
        "pip install 'orss[render]'",
        "pip install orss",
        "pip install orss.",
        "pip3 install --force-reinstall orss_core",
        "python -m pip install -U orss-core==0.1.0",
        "mise exec -- uv add orss",
        "uv pip install `orss`",
        "uvx orss --help",
        "pipx run orss",
    ],
)
def test_the_pattern_finds_a_command(line: str) -> None:
    assert _FETCH.search(line)


@pytest.mark.parametrize(
    "line",
    [
        "pip install 'embreex>=4.4.0.post1'",
        "Never `pip install` into the project environment.",
        "pip install dist/orss_core-0.1.0-cp312-abi3-macosx.whl",
        "pip install ./orss",
        "uv run orss doctor",
        "uv sync --extra render",
    ],
)
def test_the_pattern_leaves_other_lines(line: str) -> None:
    assert not _FETCH.search(line)


@pytest.mark.skipif(PUBLISHED_ON_PYPI, reason="the names are ours on PyPI")
def test_no_file_installs_orss_from_an_index() -> None:
    files = list(_files())
    assert _ROOT / "README.md" in files
    assert _ROOT / "src/orss/services/renderer_state.py" in files
    found = [
        f"{path.relative_to(_ROOT)}:{number}: {line.strip()[:120]}"
        for path in files
        for number, line in enumerate(path.read_text("utf-8", "replace").splitlines(), 1)
        if _FETCH.search(line)
    ]
    assert not found, "\n".join(found)
