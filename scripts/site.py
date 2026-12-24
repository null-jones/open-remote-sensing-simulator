"""Build the documentation site from docs/ (`mise run site`).

The Markdown in docs/ is written to be read on GitHub and is not changed. A copy is staged in
build/site-src with what the site needs done differently:

* a relative link to something that is not on the site (source code, CONTRIBUTING.md, a folder)
  becomes a link to it on GitHub; a link to nothing at all fails the build;
* docs/README.md becomes documentation.md, because the site's first page is website/home.md;
* a ``<picture>`` with a light and a dark file becomes two pictures, shown by the theme chosen on
  the page rather than by the reader's system;
* lists are spaced and indented as Python-Markdown wants them, which GitHub does not ask for.

A page of website/nav.yml that starts with "?" is planned: it is left out until its file exists.

Zensical then builds the staged copy with `--strict`, which checks the links and anchors between
pages.
"""

import posixpath
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any
from urllib.parse import unquote

import yaml

ROOT = Path(__file__).resolve().parents[1]
GITHUB = "https://github.com/null-jones/open-remote-sensing-simulator"
RENAMED = {"docs/README.md": "documentation.md"}

FENCE = re.compile(r"^\s*(`{3,}|~{3,})")
ITEM = re.compile(r"^( *)([-*+]|\d{1,9}[.)])( +)(?=\S)")
CODE_SPAN = re.compile(r"(`+)(?:(?!\1).)+?\1")
LINK = re.compile(
    r"(?P<head>\]\(\s*<?|^\s{0,3}\[[^\]^]+\]:\s*<?|<(?:a|img|source)\b[^>]*?\s(?:href|src|srcset)=\")"
    r"(?P<url>[^)\s>\"]+)"
)
PICTURE = re.compile(
    r'^<picture>\s*<source media="\(prefers-color-scheme: dark\)" srcset="(?P<dark>[^"\s]+)">\s*'
    r'<img src="(?P<light>[^"\s]+)" alt="(?P<alt>[^"]*)">\s*</picture>$',
    re.MULTILINE,
)
PLANNED = "?"


class SiteError(Exception):
    """The documentation cannot be turned into a site; the message lists why."""


def space_lists(text: str) -> str:
    """Give lists the blank line before them and the four-space nesting Python-Markdown needs."""
    out: list[str] = []
    levels: list[tuple[int, int]] = []  # (indent, content column) of each open list item
    fence: str | None = None
    fence_shift = 0
    for line in text.split("\n"):
        stripped = line.lstrip(" ")
        indent = len(line) - len(stripped)
        if fence is not None:
            out.append(_shift(line, fence_shift))
            if stripped.startswith(fence) and not stripped.strip(fence[0]).strip():
                fence = None
            continue
        item = ITEM.match(line)
        if item and (levels or indent < 4):
            while levels and indent < levels[-1][1]:
                if indent >= levels[-1][0] and indent < levels[-1][0] + 2:
                    break
                levels.pop()
            if levels and indent < levels[-1][1]:
                levels.pop()  # the next item of the same list
            previous = out[-1].strip() if out else ""
            # Also between items where the one before ends in a paragraph or a code block.
            if previous and not levels and not ITEM.match(out[-1]) and previous[0] not in "#|":
                out.append("")
            out.append(" " * 4 * len(levels) + line[indent:])
            levels.append((indent, len(item.group(0))))
            continue
        shift = 0
        if stripped:
            while levels and indent <= levels[-1][0] and (not out or not out[-1].strip()):
                levels.pop()
            owners = [n for n, (start, _) in enumerate(levels) if indent > start]
            if owners:
                owner = owners[-1]
                extra = max(indent - levels[owner][1], 0)
                shift = 4 * (owner + 1) + extra - indent
        if opening := FENCE.match(line):
            fence, fence_shift = opening.group(1), shift
        out.append(_shift(line, shift))
    return "\n".join(out)


def _shift(line: str, by: int) -> str:
    if not line.strip():
        return line
    return " " * by + line if by >= 0 else line[min(-by, len(line) - len(line.lstrip(" "))) :]


def theme_pictures(text: str) -> str:
    """Turn a ``<picture>`` with a file for each colour scheme into the site's pair of pictures."""

    def pair(found: re.Match[str]) -> str:
        alt = found["alt"].replace("[", "(").replace("]", ")")
        light, dark = (f"![{alt}]({found[s]}){{ .only-{s} }}" for s in ("light", "dark"))
        return f"{light}\n{dark}"

    return PICTURE.sub(pair, text)


def staged_name(path: str) -> str:
    """Where a file of docs/ (given from the repository root) goes in the staged copy."""
    return RENAMED.get(path, path.removeprefix("docs/"))


def rewrite_links(
    text: str, source: str, root: Path, problems: list[str], target_name: str | None = None
) -> str:
    """Point every relative link of the page ``source`` at the right place on the site."""
    here = posixpath.dirname(target_name or staged_name(source))

    def replace(match: re.Match[str]) -> str:
        url = match["url"]
        if re.match(r"[a-z][a-z0-9+.-]*:|#|//", url, re.IGNORECASE):
            return match[0]
        path, mark, anchor = url.partition("#")
        found = posixpath.normpath(posixpath.join(posixpath.dirname(source), unquote(path)))
        target = root / found
        if found.startswith("..") or not target.exists():
            problems.append(f"{source}: link to {url!r}, which is not in the repository")
            return match[0]
        if found.startswith("docs/") and target.is_dir() and (target / "README.md").is_file():
            found, target = f"{found}/README.md", target / "README.md"
        if found.startswith("docs/") and target.is_file():
            new = posixpath.relpath(staged_name(found), here or ".")
        else:
            kind = "tree" if target.is_dir() else "blob"
            new = f"{GITHUB}/{kind}/main/{found}"
        return match["head"] + new + mark + anchor

    lines, fence = text.split("\n"), None
    for number, line in enumerate(lines):
        stripped = line.lstrip()
        if fence is not None:
            if stripped.startswith(fence) and not stripped.strip(fence[0]).strip():
                fence = None
            continue
        if opening := FENCE.match(line):
            fence = opening.group(1)
            continue
        # A link inside `code` is text, not a link: hide the spans, then put them back.
        spans = [m.group(0) for m in CODE_SPAN.finditer(line)]
        masked = CODE_SPAN.sub("\0", line)
        parts = LINK.sub(replace, masked).split("\0")
        lines[number] = "".join(a + b for a, b in zip(parts, [*spans, ""], strict=True))
    return "\n".join(lines)


def resolve_page(name: str, pages: list[str]) -> str:
    """The one staged page whose path ends in ``name``."""
    if name in pages:
        return name
    found = [page for page in pages if page.endswith(f"/{name}")]
    if len(found) != 1:
        kind = "no file" if not found else f"several files ({', '.join(found)})"
        raise SiteError(f"website/nav.yml or home.md names {name!r}: {kind} under docs/")
    return found[0]


def resolve_nav(nav: list[Any], pages: list[str]) -> list[Any]:
    """The navigation with whole paths; planned pages that do not exist yet are left out."""
    resolved: list[Any] = []
    for entry in nav:
        ((title, value),) = entry.items()
        if isinstance(value, list):
            if inner := resolve_nav(value, pages):
                resolved.append({title: inner})
        elif value.startswith(PLANNED):
            path = value.removeprefix(PLANNED)
            if path in pages:
                resolved.append({title: path})
        else:
            resolved.append({title: resolve_page(value, pages)})
    return resolved


def stage(root: Path, build: Path) -> Path:
    """Write build/site-src and build/mkdocs.yml; return the latter."""
    source, website = root / "docs", root / "website"
    staged = build / "site-src"
    shutil.rmtree(staged, ignore_errors=True)
    staged.mkdir(parents=True)
    problems: list[str] = []
    for path in sorted(source.rglob("*")):
        if not path.is_file() or path.name.startswith("."):
            continue
        name = path.relative_to(root).as_posix()
        target = staged / staged_name(name)
        target.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix == ".md":
            text = theme_pictures(path.read_text("utf-8"))
            text = rewrite_links(text, name, root, problems)
            target.write_text(space_lists(text), "utf-8")
        else:
            shutil.copyfile(path, target)

    pages = sorted(p.relative_to(staged).as_posix() for p in staged.rglob("*") if p.is_file())

    home = (website / "home.md").read_text("utf-8")

    def named(match: re.Match[str]) -> str:
        return f"]({resolve_page(match[1], pages)})"

    (staged / "index.md").write_text(re.sub(r"\]\(([\w.-]+\.md)\)", named, home), "utf-8")

    assets = staged / "assets"
    shutil.copytree(website / "assets", assets, dirs_exist_ok=True)
    fonts = root / "studio" / "src" / "ui" / "fonts"
    shutil.copytree(fonts, assets / "fonts", dirs_exist_ok=True)
    katex = website / "node_modules" / "katex"
    if not katex.is_dir():
        raise SiteError("KaTeX is not installed: run `pnpm install --frozen-lockfile` in website/")
    dist = katex / "dist"
    (assets / "katex" / "fonts").mkdir(parents=True, exist_ok=True)
    for file in ("katex.min.js", "katex.min.css", "contrib/auto-render.min.js"):
        shutil.copyfile(dist / file, assets / "katex" / Path(file).name)
    shutil.copyfile(katex / "LICENSE", assets / "katex" / "LICENSE")
    for font in (dist / "fonts").glob("*.woff2"):
        shutil.copyfile(font, assets / "katex" / "fonts" / font.name)

    if problems:
        raise SiteError("\n".join(problems))
    nav = yaml.safe_load((website / "nav.yml").read_text("utf-8"))
    pages = [*pages, "index.md"]
    config = build / "mkdocs.yml"
    config.write_text(
        (website / "config.yml").read_text("utf-8")
        + yaml.safe_dump({"nav": resolve_nav(nav, pages)}, sort_keys=False),
        "utf-8",
    )
    return config


def main(arguments: list[str]) -> int:
    command = arguments[0] if arguments else "build"
    if command not in {"build", "serve", "stage"}:
        sys.stderr.write("usage: python scripts/site.py [build|serve|stage]\n")
        return 2
    try:
        config = stage(ROOT, ROOT / "build")
    except SiteError as error:
        sys.stderr.write(f"site: {error}\n")
        return 1
    if command == "stage":
        return 0
    options = ["--clean", "--strict"] if command == "build" else []
    zensical = shutil.which("zensical", path=str(Path(sys.executable).parent))
    if zensical is None:
        sys.stderr.write("site: Zensical is not installed; run `mise run site`\n")
        return 1
    return subprocess.run(  # noqa: S603 - a fixed program from our own environment
        [zensical, command, "--config-file", str(config), *options], check=False
    ).returncode


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
