"""WP-2.13b: the brand files, and the staging of docs/ for the documentation site.

The site itself is built, strictly, by `mise run site` (.github/workflows/site.yml); Zensical is not
installed for these tests.
"""

import importlib.util
import re
import struct
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
BRAND = ROOT / "docs" / "assets" / "brand"


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("orss_site_script", ROOT / "scripts" / "site.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


site = _load()


def _paths(text: str) -> list[str]:
    return re.findall(r'\sd="([^"]+)"', text)


def test_the_mark_and_word_are_the_studios() -> None:
    studio = _paths((ROOT / "studio/src/ui/Mark.tsx").read_text("utf-8"))
    squares, looked_at, word = studio
    for name in ("mark.svg", "mark-light.svg", "mark-dark.svg"):
        assert _paths((BRAND / name).read_text("utf-8")) == [squares, looked_at]
    for name in ("logo-light.svg", "logo-dark.svg"):
        assert _paths((BRAND / name).read_text("utf-8")) == [squares, looked_at, word]


def test_the_studio_icon_is_the_brand_favicon() -> None:
    assert (ROOT / "studio/public/favicon.svg").read_bytes() == (BRAND / "favicon.svg").read_bytes()
    assert 'href="/favicon.svg"' in (ROOT / "studio/index.html").read_text("utf-8")


def test_brand_svgs_hold_outlines_not_text() -> None:
    for path in BRAND.glob("*.svg"):
        assert "<text" not in path.read_text("utf-8"), path.name


@pytest.mark.parametrize(
    ("name", "size"),
    [
        ("favicon-16.png", (16, 16)),
        ("favicon-32.png", (32, 32)),
        ("icon-180.png", (180, 180)),
        ("icon-512.png", (512, 512)),
        ("social.png", (1280, 640)),
    ],
)
def test_brand_pngs_have_their_sizes(name: str, size: tuple[int, int]) -> None:
    assert struct.unpack(">II", (BRAND / name).read_bytes()[16:24]) == size


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("Text:\n- a\n- b", "Text:\n\n- a\n- b"),
        ("- a\n  - b\n    more of b\n- c", "- a\n    - b\n        more of b\n\n- c"),
        ("1. a\n\n   ```bash\n   x\n   ```\n2. b", "1. a\n\n    ```bash\n    x\n    ```\n\n2. b"),
        ("```\nText\n- not a list\n```", "```\nText\n- not a list\n```"),
    ],
)
def test_lists_are_spaced_for_python_markdown(source: str, expected: str) -> None:
    assert site.space_lists(source) == expected


def _tree(root: Path) -> None:
    for name in ("docs/README.md", "docs/a.md", "docs/sub/README.md", "src/x.py"):
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text("x", "utf-8")


def test_links_that_leave_the_site_go_to_github(tmp_path: Path) -> None:
    _tree(tmp_path)
    problems: list[str] = []
    text = (
        "[x](../src/x.py#L1) [d](../src/) [i](README.md) [s](sub/) [w](https://example.org) "
        "`[c](gone.md)`\n```\n[f](gone.md)\n```"
    )
    result = site.rewrite_links(text, "docs/a.md", tmp_path, problems)
    assert problems == []
    assert result == (
        f"[x]({site.GITHUB}/blob/main/src/x.py#L1) [d]({site.GITHUB}/tree/main/src) "
        "[i](documentation.md) [s](sub/README.md) [w](https://example.org) "
        "`[c](gone.md)`\n```\n[f](gone.md)\n```"
    )


@pytest.mark.parametrize("target", ["gone.md", "../../outside.md", "../src/gone.py"])
def test_a_link_to_nothing_is_reported(tmp_path: Path, target: str) -> None:
    _tree(tmp_path)
    problems: list[str] = []
    site.rewrite_links(f"[x]({target})", "docs/a.md", tmp_path, problems)
    assert len(problems) == 1
    assert target in problems[0]


def test_every_link_in_docs_has_a_target() -> None:
    problems: list[str] = []
    for path in sorted((ROOT / "docs").rglob("*.md")):
        name = path.relative_to(ROOT).as_posix()
        site.rewrite_links(path.read_text("utf-8"), name, ROOT, problems)
    assert problems == []


def test_every_page_of_the_navigation_and_home_page_exists() -> None:
    docs = ROOT / "docs"
    pages = [site.staged_name(p.relative_to(ROOT).as_posix()) for p in docs.rglob("*")]
    nav: list[Any] = yaml.safe_load((ROOT / "website/nav.yml").read_text("utf-8"))
    site.resolve_nav(nav, [*pages, "index.md"])
    for name in re.findall(r"\]\(([\w.-]+\.md)\)", (ROOT / "website/home.md").read_text("utf-8")):
        site.resolve_page(name, pages)


def test_a_planned_page_is_left_out_until_it_exists() -> None:
    learn = [{"Bands": "?learn/bands.md"}, {"Air": "?learn/air.md"}]
    nav = [{"Learn": learn}, {"New": [{"X": "?x.md"}]}]
    assert site.resolve_nav(nav, ["learn/air.md"]) == [{"Learn": [{"Air": "learn/air.md"}]}]


def test_a_picture_for_each_colour_scheme_follows_the_sites_theme() -> None:
    text = (
        'A\n\n<picture>\n  <source media="(prefers-color-scheme: dark)" srcset="i/x-dark.svg">\n'
        '  <img src="i/x-light.svg" alt="Grass [measured]">\n</picture>\n\nB'
    )
    assert site.theme_pictures(text) == (
        "A\n\n![Grass (measured)](i/x-light.svg){ .only-light }\n"
        "![Grass (measured)](i/x-dark.svg){ .only-dark }\n\nB"
    )


def test_an_ambiguous_or_missing_page_name_is_an_error() -> None:
    with pytest.raises(site.SiteError, match="several files"):
        site.resolve_page("a.md", ["x/a.md", "y/a.md"])
    with pytest.raises(site.SiteError, match="no file"):
        site.resolve_page("b.md", ["x/a.md"])


def test_the_home_page_offers_three_downloads_and_says_there_is_no_release() -> None:
    home = (ROOT / "website/home.md").read_text("utf-8")
    for system in ("Windows", "macOS", "Linux"):
        assert f"[Download for {system}]({site.GITHUB}/releases)" in home
    assert "first release is being prepared" in home


def test_docs_dependencies_stay_out_of_setup() -> None:
    mise = (ROOT / "mise.toml").read_text("utf-8")
    setup = mise.split("[tasks.setup]")[1].split("[tasks.")[0]
    assert "docs" not in setup.split("run = ")[1]
    assert "--only-group docs" in mise
    assert "default-groups" not in (ROOT / "pyproject.toml").read_text("utf-8")


def _built(folder: Path, name: str, body: str) -> None:
    path = folder / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"<html><body>{body}</body></html>", "utf-8")


def test_wp217h_a_built_page_with_a_dead_link_or_raw_markdown_fails(tmp_path: Path) -> None:
    _built(tmp_path, "guides/x/index.html", '<h2 id="here">Here</h2>')
    _built(
        tmp_path,
        "index.html",
        '<a href="guides/x/#here">fine</a> <a href="/base/guides/x/">fine</a>'
        ' <a href="https://example.org/nothing">not ours</a> <code>[a](b.md) **x**</code>',
    )
    assert site.check_site(tmp_path, "/base/") == []
    _built(
        tmp_path,
        "index.html",
        '<p><a href="what-orss-does/">404</a> <a href="guides/x/#gone">no heading</a>'
        " [how to open it](https://example.org/a#b) and **bold** text</p>",
    )
    problems = "\n".join(site.check_site(tmp_path, "/base/"))
    for found in ("'what-orss-does/'", "no such heading", "](https://example.org", "**bold**"):
        assert found in problems


def test_wp217h_markdown_inside_html_of_the_home_page_is_switched_on() -> None:
    """Without ``markdown="1"`` a link written in Markdown inside HTML is shown as written."""
    home = (ROOT / "website/home.md").read_text("utf-8")
    for tag, attributes, inner in re.findall(r"<(p|figcaption)\b([^>]*)>(.*?)</\1>", home, re.S):
        if "](" in inner:
            assert "markdown" in attributes, f"<{tag}>: {inner[:60]}"
    assert not re.search(r'<a href="(?!https?:)', home), "use a Markdown link to a .md file"


def test_wp217h_the_search_index_is_checked() -> None:
    def item(location: str, text: str) -> dict[str, Any]:
        return {"location": location, "title": "", "text": text, "path": []}

    good = [item(pages[0] + "#a", f"<p>{query}</p>") for query, pages in site.SEARCHES.items()]
    assert site.check_search(good) == []
    missing = site.check_search([*good[1:], item("development/STATUS/", "own 3D model")])
    assert any("is indexed" in problem for problem in missing)
    assert not any("'add my own 3D model'" in problem for problem in missing)


def test_wp217h_the_pages_hold_the_words_people_search_for() -> None:
    """The source pages; ``mise run site`` checks the built index itself."""
    for query, pages in site.SEARCHES.items():
        texts = [(ROOT / "docs" / f"{p.rstrip('/')}.md").read_text("utf-8").lower() for p in pages]
        assert any(all(w in text for w in query.lower().split()) for text in texts), query


def test_wp217h_development_pages_are_left_out_of_the_search(tmp_path: Path) -> None:
    text = (ROOT / "scripts/site.py").read_text("utf-8")
    assert "exclude: true" in text
    assert site.UNSEARCHED == ("docs/development/",)
