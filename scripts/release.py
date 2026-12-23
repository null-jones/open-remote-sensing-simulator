"""The checks of the release workflow (WP-2.14f, ADR-0008, 6).

``python scripts/release.py version --expect 0.1.0 [--publish --ref refs/heads/main]``
``python scripts/release.py assemble DIR [--notes FILE] [--no-windows]``

``version`` compares the version a release was started with with the one of the code; with
``--publish`` (a release that will be drafted, not a rehearsal) it also wants the main branch,
a version that is no development version and an entry in ``CHANGELOG.md``. ``assemble`` wants
the three archives of :data:`ARCHIVES` and nothing else but their ``.sha256`` files in ``DIR``,
compares each with its ``.sha256``, and writes ``SHA256SUMS``; with ``--no-windows`` the Windows
archive is not wanted (and not accepted), and the notes say that there is none. Only the
standard library.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
from collections.abc import Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

#: The files of one release, one for each system.
ARCHIVES = ("ORSS-linux-x64.tar.gz", "ORSS-macos-arm64.tar.gz", "ORSS-windows-x64.zip")
WINDOWS_ARCHIVE = "ORSS-windows-x64.zip"
NO_WINDOWS = "There is no Windows file in this release."
SUMS = "SHA256SUMS"
#: What may be given as a version: it becomes part of a tag, a title and a file name.
_VERSION = re.compile(r"\d{1,4}\.\d{1,4}\.\d{1,4}(?:(?:a|b|rc|\.dev)\d{1,4})?")


class ReleaseError(Exception):
    """The release is not in order."""


def code_version(root: Path = ROOT) -> str:
    text = (root / "src" / "orss" / "__init__.py").read_text(encoding="utf-8")
    found = re.search(r'^__version__ = "([^"]+)"$', text, re.MULTILINE)
    if found is None:
        raise ReleaseError("src/orss/__init__.py names no version")
    return found.group(1)


def changelog_entry(version: str, root: Path = ROOT) -> str:
    """The text under ``## <version>`` in ``CHANGELOG.md``.

    Raises:
        ReleaseError: there is no file, or no entry with text.
    """
    path = root / "CHANGELOG.md"
    if not path.is_file():
        raise ReleaseError("CHANGELOG.md is missing; a release needs an entry")
    heading = re.compile(rf"##\s+\[?v?{re.escape(version)}\]?(\s.*)?")
    lines = path.read_text(encoding="utf-8").splitlines()
    for start, line in enumerate(lines):
        if heading.fullmatch(line):
            body = []
            for following in lines[start + 1 :]:
                if following.startswith("## "):
                    break
                body.append(following)
            if text := "\n".join(body).strip():
                return text
            break
    raise ReleaseError(f"CHANGELOG.md has no entry '## {version}' with text")


def check_version(expect: str, *, publish: bool, ref: str = "", root: Path = ROOT) -> None:
    if not _VERSION.fullmatch(expect):
        raise ReleaseError(f"'{expect}' is not a version such as 0.1.0, 0.1.0rc1 or 0.1.0.dev0")
    found = code_version(root)
    if expect != found:
        raise ReleaseError(f"the code is version {found}, not {expect}")
    if publish:
        if ref != "refs/heads/main":
            raise ReleaseError(f"a release is drafted from main only, not from '{ref}'")
        if ".dev" in expect:
            raise ReleaseError(f"{expect} is a development version: set a release version")
        changelog_entry(expect, root)


def _digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def assemble(folder: Path, *, windows: bool = True) -> Path:
    """Compare every archive with its ``.sha256`` and write ``SHA256SUMS``."""
    archives = [name for name in ARCHIVES if windows or name != WINDOWS_ARCHIVE]
    wanted = {name for archive in archives for name in (archive, f"{archive}.sha256")}
    found = {path.name for path in folder.iterdir()} - {SUMS}
    if found != wanted:
        missing, extra = sorted(wanted - found), sorted(found - wanted)
        raise ReleaseError(f"{folder}: missing {missing}, not expected {extra}")
    lines = []
    for name in archives:
        stated = (folder / f"{name}.sha256").read_text(encoding="utf-8").split()
        digest = _digest(folder / name)
        if stated != [digest, name]:
            raise ReleaseError(f"{name}: its .sha256 does not fit the file")
        lines.append(f"{digest}  {name}\n")
    sums = folder / SUMS
    sums.write_text("".join(lines), encoding="utf-8", newline="\n")
    for name in archives:
        (folder / f"{name}.sha256").unlink()
    return sums


def notes(version: str, root: Path = ROOT, *, windows: bool = True) -> str:
    """The text of the release page: a warning, then the changelog entry if there is one."""
    head = (
        "Pre-alpha. No image has been compared with field or satellite measurements. "
        "The downloads are not signed. Check a download against SHA256SUMS."
    )
    if not windows:
        head = f"{head}\n\n**{NO_WINDOWS}**"
    try:
        return f"{head}\n\n{changelog_entry(version, root)}\n"
    except ReleaseError:
        return head + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    version = commands.add_parser("version")
    version.add_argument("--expect", required=True)
    version.add_argument("--publish", action="store_true")
    version.add_argument("--ref", default="")
    collect = commands.add_parser("assemble")
    collect.add_argument("folder", type=Path)
    collect.add_argument("--notes", type=Path, help="also write the text of the release page")
    collect.add_argument("--no-windows", action="store_true")
    options = parser.parse_args(argv)
    try:
        if options.command == "version":
            check_version(options.expect, publish=options.publish, ref=options.ref)
        else:
            windows = not options.no_windows
            assemble(options.folder, windows=windows)
            if options.notes:
                text = notes(code_version(), windows=windows)
                options.notes.write_text(text, encoding="utf-8")
    except ReleaseError as error:
        print(f"release:\n{error}", file=sys.stderr)  # noqa: T201
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
