"""The checks of the release workflow (WP-2.14f, ADR-0008, 6).

``python scripts/release.py version --expect 0.1.0 [--publish --ref refs/heads/main]``
``python scripts/release.py assemble DIR [--notes FILE --repository OWNER/NAME] [--no-windows]``
``    [--also FILE]... [--expect ARCHIVE=SHA256]...``

``version`` compares the version a release was started with with the one of the code; with
``--publish`` (a release that will be drafted, not a rehearsal) it also wants the main branch,
a version that is no development version, an entry in ``CHANGELOG.md`` and no open licence gap
(``KNOWN_GAPS`` of ``scripts/notices.py``). ``assemble`` wants
the three archives of :data:`ARCHIVES`, :data:`SOURCE_ARCHIVE` and nothing else but their
``.sha256`` files in ``DIR``,
compares each with its ``.sha256``, and writes ``SHA256SUMS``; with ``--no-windows`` the Windows
archive is not wanted (and not accepted), and the notes say that there is none. ``--also``
names another file of ``DIR`` that is released and summed (the list of packages), ``--expect``
the sum that the job that built an archive stated. Only the standard library, and
``scripts/notices.py`` beside it.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import re
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

#: The files of one release, one for each system.
ARCHIVES = ("ORSS-linux-x64.tar.gz", "ORSS-macos-arm64.dmg", "ORSS-windows-x64.zip")
WINDOWS_ARCHIVE = "ORSS-windows-x64.zip"
#: The source of libquadmath (LGPL), which every release carries beside its downloads.
SOURCE_ARCHIVE = "ORSS-libquadmath-source.tar.xz"
NO_WINDOWS = "There is no Windows file in this release."
#: What the release page says about opening the macOS application while it is not signed.
MACOS = (
    "**macOS** (Apple silicon, 14 or later): open `ORSS-macos-arm64.dmg`, drag ORSS to "
    "Applications and open it. ORSS is not signed with an Apple Developer ID and not "
    "notarised (the project does not pay for one yet), so macOS refuses it the first time. "
    "Choose **Done**, not Move to Trash. Within about an hour, open System Settings, Privacy & "
    "Security, choose **Open Anyway**, then confirm again and give your password (on a managed "
    "Mac an administrator may be needed). We have not tried this with a downloaded copy. "
    "Do not turn Gatekeeper off."
)
#: The same when the application was signed and notarised.
MACOS_SIGNED = (
    "**macOS** (Apple silicon, 14 or later): open `ORSS-macos-arm64.dmg`, drag ORSS to "
    "Applications and open it."
)
SOURCE_NOTE = (
    f"`{SOURCE_ARCHIVE}` is the source of libquadmath, a library under the LGPL that the "
    "macOS and Linux downloads use (see their THIRD-PARTY-NOTICES.txt). Running ORSS does "
    "not need it."
)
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


def open_licence_gaps() -> dict[tuple[str, str], str]:
    """``KNOWN_GAPS`` of the notices, without those a passing build has closed: what is open
    about the licences of a download."""
    spec = importlib.util.spec_from_file_location("release_notices", ROOT / "scripts/notices.py")
    assert spec is not None  # noqa: S101 - a file of the repository
    assert spec.loader is not None  # noqa: S101
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look their module up
    spec.loader.exec_module(module)
    gaps: dict[tuple[str, str], str] = module.KNOWN_GAPS
    return {key: why for key, why in gaps.items() if key not in module.GAPS_CLOSED_BY_BUILD}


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
        if gaps := open_licence_gaps():
            listed = "\n".join(f"  {p}, {lib}: {why}" for (p, lib), why in sorted(gaps.items()))
            raise ReleaseError(
                "a release is not drafted while these licence points are open "
                f"(KNOWN_GAPS of scripts/notices.py):\n{listed}"
            )


def _digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def assemble(
    folder: Path,
    *,
    windows: bool = True,
    also: Sequence[str] = (),
    expected: Mapping[str, str] | None = None,
) -> Path:
    """Compare every archive, the source of libquadmath among them, with its ``.sha256`` (and
    ``expected``, the sums the builds stated) and write ``SHA256SUMS`` of them and the files
    ``also`` names."""
    archives = [name for name in ARCHIVES if windows or name != WINDOWS_ARCHIVE]
    archives.append(SOURCE_ARCHIVE)
    wanted = {name for archive in archives for name in (archive, f"{archive}.sha256")}
    wanted.update(also)
    found = {path.name for path in folder.iterdir()} - {SUMS}
    if found != wanted:
        missing, extra = sorted(wanted - found), sorted(found - wanted)
        raise ReleaseError(f"{folder}: missing {missing}, not expected {extra}")
    if expected is not None and set(expected) != set(archives):
        raise ReleaseError(f"a sum of the build is wanted for each of {archives}")
    lines = []
    for name in archives:
        stated = (folder / f"{name}.sha256").read_text(encoding="utf-8").split()
        digest = _digest(folder / name)
        if stated != [digest, name]:
            raise ReleaseError(f"{name}: its .sha256 does not fit the file")
        if expected is not None and expected[name] != digest:
            raise ReleaseError(f"{name}: not the file that its build made")
        lines.append(f"{digest}  {name}\n")
    lines += [f"{_digest(folder / name)}  {name}\n" for name in also]
    sums = folder / SUMS
    sums.write_text("".join(lines), encoding="utf-8", newline="\n")
    for name in archives:
        (folder / f"{name}.sha256").unlink()
    return sums


def how_to_verify(repository: str) -> str:
    """The command that checks a download against the attestation of the workflow."""
    return (
        "To check that a download was built by this project's workflow from its main branch:\n\n"
        "```\n"
        f"gh attestation verify ORSS-... --repo {repository} "
        f"--signer-workflow {repository}/.github/workflows/release.yml "
        "--source-ref refs/heads/main\n"
        "```"
    )


def _unsigned(windows: bool, mac_signed: bool) -> str:
    if not mac_signed:
        return "The downloads are not signed."
    others = "Linux and Windows downloads are" if windows else "Linux download is"
    return f"The {others} not signed."


def notes(
    version: str,
    root: Path = ROOT,
    *,
    windows: bool = True,
    repository: str = "",
    mac_signed: bool = False,
) -> str:
    """The text of the release page: a warning, how to verify, then the changelog entry if
    there is one."""
    head = (
        "Pre-alpha. Agreed with a satellite at one flat desert site on one day; over a town it "
        "failed six of seven limits, and one was not computed. "
        f"{_unsigned(windows, mac_signed)} Check a download against SHA256SUMS."
    )
    if not windows:
        head = f"{head}\n\n**{NO_WINDOWS}**"
    head = f"{head}\n\n{MACOS_SIGNED if mac_signed else MACOS}"
    head = f"{head}\n\n{SOURCE_NOTE}"
    if repository:
        head = f"{head}\n\n{how_to_verify(repository)}"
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
    collect.add_argument("--mac-signed", action="store_true", help="signed and notarised")
    collect.add_argument("--repository", default="", help="OWNER/NAME, for the notes")
    collect.add_argument("--also", action="append", default=[], help="another released file")
    collect.add_argument("--expect", action="append", help="ARCHIVE=SHA256 of its build")
    options = parser.parse_args(argv)
    try:
        if options.command == "version":
            check_version(options.expect, publish=options.publish, ref=options.ref)
        else:
            windows = not options.no_windows
            expected = None
            if options.expect is not None:
                expected = dict(pair.partition("=")[::2] for pair in options.expect)
            assemble(options.folder, windows=windows, also=options.also, expected=expected)
            if options.notes:
                text = notes(
                    code_version(),
                    windows=windows,
                    repository=options.repository,
                    mac_signed=options.mac_signed,
                )
                options.notes.write_text(text, encoding="utf-8")
    except ReleaseError as error:
        print(f"release:\n{error}", file=sys.stderr)  # noqa: T201
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
