"""WP-2.17: the shape of the documentation, as docs/development/design/documentation.md sets it.

Every page of Start here, Learn and How to says first what the reader will have, names the next
page last, and is short. Old addresses go on working because no page is moved or removed.
"""

import re
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
DESIGN = DOCS / "development" / "design" / "documentation.md"

WORDS = 1200
WORDS_README = 500
FIRST = "**At the end:** "
LAST = "**Next:** "
READER_SECTIONS = ("Start here", "Learn", "How to")
INDEXES = {"documentation.md", "guides/README.md"}

#: Pages that do not have the shape yet, and the package that gives it to them. A package is done
#: when its pages are gone from here; a page that has the shape must not be listed.
PENDING = {
    "guides/studio.md": "WP-2.17b",
    "guides/water.md": "WP-2.17b",
    "guides/osm.md": "WP-2.17b",
    "guides/terrain.md": "WP-2.17b",
    "guides/data.md": "WP-2.17b",
}

#: Addresses that people, the program's messages and other sites already link to.
ADDRESSES = (
    "README.md",
    *(
        f"guides/{name}.md"
        for name in (
            "README", "data", "datasets", "error-codes", "getting-started", "http-api", "jobs",
            "mac-app", "mcp", "osm", "products", "projects", "recipes", "running", "sensors",
            "specs", "studio", "terrain", "water",
        )
    ),
    "science/README.md",
    *(
        f"science/physics/{name}.md"
        for name in (
            "assembly", "atmosphere", "gap-filling", "gas-absorption", "gas-table-build",
            "geodesy", "instrument", "materials", "optics", "rendering", "spectral", "water",
        )
    ),
    "science/validation/l1-report.md",
    "science/research/gas-absorption-and-solar.md",
    "science/research/surface-variation.md",
    "openapi.json",
)  # fmt: skip


def _nav() -> list[dict[str, Any]]:
    nav: list[dict[str, Any]] = yaml.safe_load((ROOT / "website/nav.yml").read_text("utf-8"))
    return nav


def _leaves(entries: list[Any]) -> list[str]:
    found: list[str] = []
    for entry in entries:
        for value in entry.values():
            found += _leaves(value) if isinstance(value, list) else [value]
    return found


def _reader_pages() -> list[str]:
    """The pages of the three sections that exist, as paths from docs/."""
    pages = []
    for section in _nav():
        ((title, entries),) = section.items()
        if title not in READER_SECTIONS:
            continue
        for name in _leaves(entries):
            path = name.removeprefix("?")
            if path in INDEXES or (name.startswith("?") and not (DOCS / path).is_file()):
                continue
            pages.append(path if "/" in path else f"guides/{path}")
    return pages


def words(text: str) -> int:
    """Words a reader reads: no code blocks, comments, addresses of links or folded details."""
    text = re.sub(r"<details>.*?</details>", "", text, flags=re.S)
    text = re.sub(r"^ *(```|~~~).*?^ *\1", "", text, flags=re.S | re.M)
    text = re.sub(r"<!--.*?-->|<[^>]+>", " ", text, flags=re.S)
    text = re.sub(r"\]\([^)]*\)", "]", text)
    return len(re.findall(r"\w[\w'\u2019.,-]*", text))


def shape_problems(text: str) -> list[str]:
    """What a page of the reader's sections lacks."""
    problems = []
    if (count := words(text)) > WORDS:
        problems.append(f"{count} words, more than {WORDS}")
    body = re.sub(r"\A---\n.*?\n---\n", "", text, flags=re.S)
    parts = [p for p in re.split(r"\n\s*\n", body.strip()) if p.strip()]
    if not parts[0].startswith("# "):
        problems.append("does not start with a title")
    if len(parts) < 2 or not parts[1].startswith(FIRST):
        problems.append(f"does not say first what the reader will have ({FIRST!r})")
    if not parts[-1].startswith(LAST) or "](" not in parts[-1]:
        problems.append(f"does not end with the next page ({LAST!r} and a link)")
    return problems


def test_the_reader_sections_are_there_in_order() -> None:
    titles = [next(iter(section)) for section in _nav()]
    assert titles == ["Home", *READER_SECTIONS, "Reference", "Science", "Development"]


@pytest.mark.parametrize("page", _reader_pages())
def test_a_page_says_what_you_will_have_and_what_comes_next(page: str) -> None:
    problems = shape_problems((DOCS / page).read_text("utf-8"))
    if page in PENDING:
        assert problems, f"{page} has the shape now: take it out of PENDING"
    else:
        assert problems == []


def test_the_shape_is_checked() -> None:
    good = "# T\n\n**At the end:** a picture.\n\nText.\n\n**Next:** [more](more.md)\n"
    assert shape_problems(good) == []
    assert len(shape_problems("# T\n\nText.\n")) == 2
    assert len(shape_problems(good.replace("Text.", "word " * (WORDS + 1)))) == 1
    assert words("one [two](three.md) <!-- no -->\n```\nno no\n```\n<details>no</details>") == 2


def test_old_addresses_still_exist() -> None:
    assert [name for name in ADDRESSES if not (DOCS / name).is_file()] == []


def test_every_reference_and_science_page_can_be_reached_from_the_navigation() -> None:
    named = [name.removeprefix("?") for name in _leaves(_nav())]
    for name in ADDRESSES:
        if name != "README.md":  # documentation.md on the site
            assert any(name == n or name.endswith(f"/{n}") for n in named), name


def test_planned_pages_and_pending_work_are_in_the_design() -> None:
    design = DESIGN.read_text("utf-8")
    planned = [name.removeprefix("?") for name in _leaves(_nav()) if name.startswith("?")]
    assert [name for name in planned if name not in design] == []
    assert [package for package in PENDING.values() if package not in design] == []


def test_the_readme_is_short_and_puts_the_downloads_first() -> None:
    text = (ROOT / "README.md").read_text("utf-8")
    assert words(text) <= WORDS_README
    first_heading = text.index("\n## ")
    for system in ("Windows", "macOS", "Linux"):
        assert text.index(f'alt="Download for {system}"') < first_heading
    assert "There is no release yet" in text[:first_heading]


#: Button names that the Studio puts together from parts, as its source writes them.
COMPOSED = {
    "Get data": "Get {chosen.length ? 'data' : 'models'}",
    "Get models": "Get {chosen.length ? 'data' : 'models'}",
}


def test_every_name_in_the_first_image_is_in_the_studio() -> None:
    """WP-2.17a, point 4: each bold name of the first page is on the screen."""
    text = (DOCS / "guides" / "getting-started.md").read_text("utf-8")
    names = set(re.findall(r"\*\*([^*]+)\*\*", text)) - {"At the end:", "Next:"}
    source = "\n".join(
        re.sub(r"/\*.*?\*/|^\s*//[^\n]*", "", path.read_text("utf-8"), flags=re.S | re.M)
        for path in sorted((ROOT / "studio" / "src").rglob("*.ts*"))
        if ".test." not in path.name
    )
    assert names >= {"Car park example", "Simulate", "Look", "Caveats"}
    missing = [
        n
        for n in sorted(names)
        if not re.search(rf"\b{re.escape(COMPOSED.get(n, n))}", source) and n != "≈"
    ]
    assert missing == []
