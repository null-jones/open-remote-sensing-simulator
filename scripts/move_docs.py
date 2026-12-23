"""Move the documentation into docs/guides, docs/science and docs/development (WP-2.13a).

Run from anywhere in a clean checkout::

    python scripts/move_docs.py            # move, rewrite links and paths, stage
    python scripts/move_docs.py --commit   # the same, then commit
    python scripts/move_docs.py --check    # only list broken relative links

Running it again is safe. After merging a branch that still uses the old layout, it moves the
files the branch added and rewrites the links and paths it brought. It edits no other text: where
a longer path pushes a Python line over 100 columns, it formats or wraps that line.
"""

# ruff: noqa: T201, S603, S607, SIM905

from __future__ import annotations

import argparse
import io
import json
import os
import posixpath
import re
import subprocess
import sys
import tokenize
from pathlib import Path

GUIDES = (
    "getting-started studio running specs recipes datasets osm mcp http-api projects jobs products"
).split()
DEVELOPMENT = "DEVELOPMENT_PLAN WORK_PACKAGES STATUS ORCHESTRATION ASSET_LIBRARY rust".split()
FILES = {f"docs/{n}.md": f"docs/guides/{n}.md" for n in GUIDES}
FILES |= {f"docs/{n}.md": f"docs/development/{n}.md" for n in DEVELOPMENT}
DIRS = {f"docs/{n}": f"docs/science/{n}" for n in ("physics", "research", "validation")}
DIRS |= {f"docs/{n}": f"docs/development/{n}" for n in ("adr", "design", "reviews")}
# Stay where they are: the index, the generated HTTP contract and the pictures and brand files.
STAYS = ("docs/README.md", "docs/openapi.json", "docs/images/", "docs/assets/")

WIDTH = 100
MESSAGE = """docs: move the documentation into guides, science and development

Made by scripts/move_docs.py: files moved, links and paths rewritten, nothing else.

Co-Authored-By: Claude Sonnet 5.6 <noreply@anthropic.com>
"""

_file_names = "|".join(re.escape(p[len("docs/") : -len(".md")]) for p in FILES)
_dir_names = "|".join(p[len("docs/") :] for p in DIRS)
TEXT_PATH = re.compile(rf"(?<![\w-])docs/(?:(?:{_file_names})\.md(?!\w)|(?:{_dir_names})(?![\w-]))")
# Python paths written in parts: REPO / "docs" / "specs.md".
PARTS = re.compile(rf"""(["'])docs\1(\s*/\s*)(["'])((?:{_file_names})\.md|(?:{_dir_names}))\3""")
LINKS = (
    re.compile(r"(\]\(\s*<?)([^)\s>]+)"),
    re.compile(r"(^\s{0,3}\[[^\]\n]+\]:\s+<?)([^\s>]+)", re.MULTILINE),
    re.compile(r"""(\b(?:href|src|srcset)=["'])([^"'\s]+)"""),
)
EXTERNAL = re.compile(r"^(?:[a-zA-Z][\w+.-]*:|#|/|\$|\{)")


def git(*args: str) -> str:
    return subprocess.run(["git", *args], check=True, capture_output=True, text=True).stdout


def new_path(path: str) -> str:
    if path in FILES:
        return FILES[path]
    for old, new in DIRS.items():
        if path == old or path.startswith(old + "/"):
            return new + path[len(old) :]
    return path


def old_path(path: str) -> str:
    for old, new in [*FILES.items(), *DIRS.items()]:
        if path == new or path.startswith(new + "/"):
            return old + path[len(new) :]
    return path


def with_parents(files: list[str]) -> set[str]:
    found = {"."}
    for name in files:
        while name:
            found.add(name)
            name = posixpath.dirname(name)
    return found


def split_target(target: str) -> tuple[str, str]:
    cut = min((i for i in (target.find("#"), target.find("?")) if i >= 0), default=len(target))
    return target[:cut], target[cut:]


def resolve(directory: str, link: str) -> str:
    return posixpath.normpath(posixpath.join(directory, link))


def rewrite_links(text: str, current: str, moving: bool, exists: set[str]) -> str:
    """Relative links of a Markdown or HTML file, seen from its new place."""
    here = posixpath.dirname(new_path(current))
    bases = [posixpath.dirname(current)]
    if not moving:  # a link written before the file was moved
        bases.append(posixpath.dirname(old_path(current)))

    def replace(match: re.Match[str]) -> str:
        target = match[2]
        link, tail = split_target(target)
        if not link or EXTERNAL.match(target):
            return match[0]
        for base in bases:
            aim = new_path(resolve(base, link))
            if aim in exists:
                if resolve(here, link) == aim:
                    return match[0]
                slash = "/" if link.endswith("/") else ""
                return match[1] + posixpath.relpath(aim, here or ".") + slash + tail
        return match[0]

    for pattern in LINKS:
        text = pattern.sub(replace, text)
    return text


def rewrite_paths(text: str, name: str) -> str:
    """Paths from the repository root: in prose, messages, code and URLs of this repository."""

    def replace(match: re.Match[str]) -> str:
        start = match.start()
        while start and not match.string[start - 1].isspace() and match.string[start - 1] != "(":
            start -= 1
        before = match.string[start : match.start()]
        if "://" in before and "open-remote-sensing-simulator" not in before:
            return match[0]
        return new_path(match[0])

    text = TEXT_PATH.sub(replace, text)
    if name.endswith(".py"):

        def parts(match: re.Match[str]) -> str:
            quote = match[1]
            pieces = new_path(f"docs/{match[4]}").split("/")
            return match[2].join(f"{quote}{piece}{quote}" for piece in pieces)

        text = PARTS.sub(parts, text)
    return text


def read(name: str) -> str | None:
    path = Path(name)
    if path.is_symlink() or not path.is_file():
        return None
    try:
        return path.read_bytes().decode("utf-8")
    except UnicodeDecodeError:
        return None


def ruff(*args: str) -> str:
    command = ["mise", "exec", "--", "ruff", *args]
    return subprocess.run(command, capture_output=True, text=True, check=False).stdout


def wrap(line: str, in_string: bool) -> list[str] | None:
    """``line`` as two lines of at most 100 columns, or None if it cannot be done safely."""
    body = line.lstrip()
    indent = line[: len(line) - len(body)]
    if not in_string and (literal := re.fullmatch(r"""([rf]?)(["'])(.*)\2(,?)""", body)):
        prefix, quote, content, comma = literal.groups()
        cut = content.rfind(" ", 0, WIDTH - len(indent) - len(prefix) - 2)
        if cut < 0:
            return None
        return [
            f"{indent}{prefix}{quote}{content[: cut + 1]}{quote}",
            f"{indent}{prefix}{quote}{content[cut + 1 :]}{quote}{comma}",
        ]
    comment = re.match(r"#:? ", body)
    cut = line.rfind(" ", len(indent) + 4, WIDTH + 1)
    if cut < 0 or not (in_string or comment):
        return None
    lead = indent + (comment[0] if comment and not in_string else "")
    return [line[:cut].rstrip(), lead + line[cut + 1 :]]


def fit_lines(names: list[str]) -> None:
    """Keep the linter passing where a longer path made a Python line too long."""
    ruff("format", *names)
    report = json.loads(ruff("check", "--output-format", "json", *names) or "[]")
    long: dict[str, list[int]] = {}
    for item in report:
        if item["code"] == "E501":
            long.setdefault(item["filename"], []).append(item["location"]["row"])
    for name, rows in long.items():
        path = Path(name)
        text = path.read_text(encoding="utf-8")
        strings: set[int] = set()
        for token in tokenize.generate_tokens(io.StringIO(text).readline):
            if token.type == tokenize.STRING and token.string.lstrip("rRbB").startswith('"""'):
                strings.update(range(token.start[0], token.end[0] + 1))
        lines = text.split("\n")
        for row in sorted(rows, reverse=True):
            if wrapped := wrap(lines[row - 1], row in strings):
                lines[row - 1 : row] = wrapped
            else:
                print(f"too long, wrap by hand: {name}:{row}")
        path.write_text("\n".join(lines), encoding="utf-8")
    ruff("format", *names)


def broken_links() -> list[str]:
    files = git("ls-files", "-z").split("\0")[:-1]
    exists = with_parents(files)
    broken = []
    for name in files:
        if not name.endswith(".md") or (text := read(name)) is None:
            continue
        prose = re.sub(r"```.*?```|`[^`\n]*`", "", text, flags=re.DOTALL)
        for pattern in LINKS:
            for match in pattern.finditer(prose):
                link, _ = split_target(match[2])
                if not link or EXTERNAL.match(match[2]):
                    continue
                if resolve(posixpath.dirname(name), link) not in exists:
                    broken.append(f"{name}: {match[2]}")
    return broken


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--commit", action="store_true", help="commit what was changed")
    parser.add_argument("--check", action="store_true", help="only list broken relative links")
    args = parser.parse_args()
    os.chdir(git("rev-parse", "--show-toplevel").strip())
    if args.check:
        broken = broken_links()
        print("\n".join(broken) if broken else "no broken relative links")
        return 1 if broken else 0

    if git("status", "--porcelain", "--untracked-files=no").strip():
        print("move_docs: commit or set aside your changes first", file=sys.stderr)
        return 1
    files = git("ls-files", "-z").split("\0")[:-1]
    moves = {name: new_path(name) for name in files if new_path(name) != name}
    if clash := sorted(new for new in moves.values() if new in files):
        print(f"move_docs: already there, merge by hand: {', '.join(clash)}", file=sys.stderr)
        return 1
    exists = with_parents([new_path(name) for name in files])

    changed: dict[str, str] = {}
    myself = Path(__file__).resolve()
    for name in files:
        text = read(name)
        if text is None or Path(name).resolve() == myself:
            continue
        result = text
        if name.endswith((".md", ".html")):
            result = rewrite_links(result, name, name in moves, exists)
        result = rewrite_paths(result, name)
        if result != text:
            changed[new_path(name)] = result

    for old, new in moves.items():
        Path(new).parent.mkdir(parents=True, exist_ok=True)
        git("mv", old, new)
    for name, text in changed.items():
        Path(name).write_bytes(text.encode("utf-8"))
    if changed:
        if python := [name for name in changed if name.endswith(".py")]:
            fit_lines(python)
        git("add", "--", *changed)

    stray = [
        name
        for name in git("ls-files", "docs").split("\n")
        if name.count("/") == 1 and name not in STAYS
    ]
    print(f"moved {len(moves)} files, rewrote {len(changed)}")
    if stray:
        print("not in the layout, move by hand or add to this script:", ", ".join(stray))
    for line in broken_links():
        print("broken link:", line)
    if args.commit and (moves or changed):
        git("commit", "--quiet", "-m", MESSAGE)
        print("committed", git("rev-parse", "--short", "HEAD").strip())
    return 0


if __name__ == "__main__":
    sys.exit(main())
