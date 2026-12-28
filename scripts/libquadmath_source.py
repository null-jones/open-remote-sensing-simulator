"""Makes the source of libquadmath that a release carries beside its downloads (WP-2.14q).

``python scripts/libquadmath_source.py [--out DIR] [--cache DIR] [--offline]``

SciPy's macOS and Linux wheels bring libquadmath, which is under the LGPL, so a release offers
its source. No LGPL code is committed to this repository: this script fetches the official GCC
release archives (:data:`SOURCES`), compares each with its SHA-256 and copies the library's
folder, the files its build needs and the LGPL's text into one archive,
``ORSS-libquadmath-source.tar.xz``, with an ``ORIGIN.txt`` and a ``.sha256`` beside it. Nothing
is unpacked to disk and nothing from the archives is run. The same inputs give the same bytes
(on one version of liblzma). With ``--offline`` it uses only what is already in the cache and
says what is missing. Only the standard library, and ``scripts/notices.py`` beside it.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import io
import lzma
import shutil
import sys
import tarfile
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from types import ModuleType

ROOT = Path(__file__).resolve().parents[1]
TOP = "ORSS-libquadmath-source"


class SourceError(Exception):
    """The source archive cannot be made."""


@dataclass(frozen=True)
class Source:
    """One official GCC release."""

    version: str
    url: str
    sha256: str
    """Of the file at ``url``; the release's ``sha512.sum`` on gcc.gnu.org agreed with it."""

    @property
    def filename(self) -> str:
        return self.url.rsplit("/", 1)[-1]


_GNU = "https://ftp.gnu.org/gnu/gcc"
_MIRROR = "https://ftpmirror.gnu.org/gcc"
SOURCES = (
    Source(
        "4.8.5",
        f"{_GNU}/gcc-4.8.5/gcc-4.8.5.tar.bz2",
        "22fb1e7e0f68a63cee631d85b20461d1ea6bda162f03096350e38c8d427ecf23",
    ),
    Source(
        "8.5.0",
        f"{_GNU}/gcc-8.5.0/gcc-8.5.0.tar.xz",
        "d308841a511bb830a6100397b0042db24ce11f642dab6ea6ee44842e5325ed50",
    ),
    Source(
        "13.4.0",
        f"{_GNU}/gcc-13.4.0/gcc-13.4.0.tar.xz",
        "9c4ce6dbb040568fdc545588ac03c5cbc95a8dbf0c7aa490170843afb59ca8f5",
    ),
)

#: The folders of a GCC release that the archive takes whole.
FOLDERS = ("libquadmath", "config", "include")
#: The other files it takes: the LGPL's text and what libquadmath's configure and build read.
FILES = frozenset(
    {
        "COPYING.LIB",
        "README",
        "compile",
        "config-ml.in",
        "config.guess",
        "config.rpath",
        "config.sub",
        "depcomp",
        "install-sh",
        "libtool-ldflags",
        "libtool.m4",
        "ltgcc.m4",
        "ltmain.sh",
        "ltoptions.m4",
        "ltsugar.m4",
        "ltversion.m4",
        "lt~obsolete.m4",
        "missing",
        "mkinstalldirs",
        "move-if-change",
        "multilib.am",
        "gcc/BASE-VER",
        "gcc/DATESTAMP",
        "gcc/DEV-PHASE",
        "contrib/make_sunver.pl",
    }
)
#: Each version's archive must hold these, or it is not what it claims to be.
REQUIRED = ("COPYING.LIB", "libquadmath/quadmath.h", "libquadmath/configure")

_HOMEBREW = (
    "https://github.com/Homebrew/homebrew-core/blob/"
    "1cf441a09f572566b1b7c4695a4d169d1177248a/Patches/gcc/gcc-13.4.0.diff"
)
_PATCHES = f"""\
What the builders changed, and what is not here
-----------------------------------------------
The source here is that of the official GCC releases. The files that SciPy ships were built by
others, who build GCC with patches of their own:

* GCC 13.4.0 (macOS): Homebrew's patch {_HOMEBREW}
  changes libquadmath's build files (Makefile.am, Makefile.in, configure, configure.ac) and the
  top-level libtool.m4, so that the library is found next to the program that loads it. It
  changes no C source or header of libquadmath.
* GCC 8.5.0 (Linux): AlmaLinux 8 builds gcc-8.5.0-28.el8_10.alma.1 from
  https://vault.almalinux.org/8.10/BaseOS/Source/Packages/gcc-8.5.0-28.el8_10.alma.1.src.rpm .
  None of its patches is named for libquadmath; their contents were not checked.
* GCC 4.8.5 (Linux): CentOS 7 builds gcc-4.8.5-44.el7 from
  https://vault.centos.org/7.9.2009/os/Source/SPackages/gcc-4.8.5-44.el7.src.rpm .
  None of the patches in the part of its recipe that was read is named for libquadmath.
"""

_BUILD = """\
To build one (not tried by the ORSS project)
--------------------------------------------
Unpack this archive, then in the folder of the version you need:

    mkdir build && cd build && ../libquadmath/configure && make

The library is then under build/.libs/. A compiler with __float128 support is needed (GCC).
"""


def _notices() -> ModuleType:
    spec = importlib.util.spec_from_file_location("source_notices", ROOT / "scripts/notices.py")
    assert spec is not None  # noqa: S101 - a file of the repository
    assert spec.loader is not None  # noqa: S101
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look their module up
    spec.loader.exec_module(module)
    return module


def origin(sources: Sequence[Source]) -> str:
    """The text of ``ORIGIN.txt``: where each version comes from and which shipped file it is."""
    notices = _notices()
    out = [
        "Source of libquadmath, as used by the macOS and Linux downloads of ORSS",
        "=======================================================================",
        "",
        "libquadmath is under the GNU Lesser General Public License, version 2.1 or later",
        "(COPYING.LIB in each folder). The files here are copied unchanged from the official GCC",
        "releases below: the folders libquadmath, config and include and the files their build",
        "reads. This is not the whole of GCC.",
        "",
    ]
    for source in sources:
        out += [f"gcc-{source.version}/", f"  from   {source.url}", f"  SHA-256 {source.sha256}"]
        out += [
            f"  is the source of {name} ({known})"
            for name, (version, known) in sorted(notices.QUADMATH_BUILDS.items())
            if version == source.version
        ]
        out.append("")
    out.append(f"These are the libraries of SciPy {notices.QUADMATH_SCIPY}.")
    return "\n".join(out) + f"\n\n{_PATCHES}\n{_BUILD}"


def _digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def fetch(source: Source, cache: Path, *, offline: bool = False) -> Path:
    """The release archive in ``cache``, downloaded if it is not there, and compared with its
    SHA-256. A file with another sum is deleted and refused."""
    path = cache / source.filename
    if path.is_file() and _digest(path) == source.sha256:
        return path
    if offline:
        raise SourceError(f"missing from the cache {cache}: {source.filename} ({source.url})")
    cache.mkdir(parents=True, exist_ok=True)
    partial = cache / f"partial-{source.filename}"
    failures = []
    for url in (source.url, source.url.replace(_GNU, _MIRROR)):
        if not url.startswith("https://"):
            raise SourceError(f"not an https address: {url}")
        try:
            with urllib.request.urlopen(url, timeout=60) as reply, partial.open("wb") as out:  # noqa: S310
                shutil.copyfileobj(reply, out, 1 << 20)
        except OSError as error:
            failures.append(f"{url}: {error}")
            continue
        if (found := _digest(partial)) != source.sha256:
            partial.unlink()
            raise SourceError(f"{url}: SHA-256 is {found}, not {source.sha256}")
        partial.replace(path)
        return path
    partial.unlink(missing_ok=True)
    raise SourceError("could not be downloaded:\n" + "\n".join(failures))


def _wanted(name: str) -> str | None:
    """The name inside the release (without its top folder) if the archive takes this member."""
    parts = PurePosixPath(name).parts
    if name.startswith("/") or ".." in parts or len(parts) < 2:
        return None
    inner = "/".join(parts[1:])
    return inner if parts[1] in FOLDERS or inner in FILES else None


def taken(archive: Path) -> dict[str, tuple[bytes, bool]]:
    """The wanted files of one release archive: name to content and whether it is executable.
    Read as a stream; nothing is unpacked."""
    found: dict[str, tuple[bytes, bool]] = {}
    with tarfile.open(archive, "r|*") as tar:
        for member in tar:
            inner = _wanted(member.name)
            if inner is None or member.isdir():
                continue
            handle = tar.extractfile(member) if member.isfile() else None
            if handle is None:
                raise SourceError(f"{archive.name}: {member.name} is not a regular file")
            found[inner] = (handle.read(), bool(member.mode & 0o111))
    if missing := [name for name in REQUIRED if name not in found]:
        raise SourceError(f"{archive.name}: holds no {', '.join(missing)}")
    return found


def _add(tar: tarfile.TarFile, name: str, content: bytes, *, executable: bool = False) -> None:
    info = tarfile.TarInfo(f"{TOP}/{name}")
    info.size = len(content)
    info.mode = 0o755 if executable else 0o644
    tar.addfile(info, io.BytesIO(content))


def make(
    out: Path, cache: Path, *, offline: bool = False, sources: Sequence[Source] = SOURCES
) -> Path:
    """Write ``out/ORSS-libquadmath-source.tar.xz`` and its ``.sha256``.

    Raises:
        SourceError: an archive is missing, has another SHA-256 or lacks the library.
    """
    name: str = _notices().SOURCE_ARCHIVE
    archives = [fetch(source, cache, offline=offline) for source in sources]
    out.mkdir(parents=True, exist_ok=True)
    target = out / name
    partial = out / f"partial-{name}"
    with (
        lzma.open(partial, "wb", preset=9) as packed,
        tarfile.open(fileobj=packed, mode="w", format=tarfile.GNU_FORMAT) as tar,
    ):
        _add(tar, "ORIGIN.txt", origin(sources).encode())
        for source, archive in zip(sources, archives, strict=True):
            for inner, (content, executable) in sorted(taken(archive).items()):
                _add(tar, f"gcc-{source.version}/{inner}", content, executable=executable)
    partial.replace(target)
    line = f"{_digest(target)}  {name}\n"
    (out / f"{name}.sha256").write_text(line, encoding="utf-8", newline="\n")
    return target


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, default=ROOT / "build" / "release")
    parser.add_argument("--cache", type=Path, default=ROOT / "build" / "cache" / "gcc")
    parser.add_argument("--offline", action="store_true", help="download nothing")
    options = parser.parse_args(argv)
    try:
        written = make(options.out, options.cache, offline=options.offline)
    except SourceError as error:
        print(f"libquadmath source:\n{error}", file=sys.stderr)  # noqa: T201
        return 1
    print(f"wrote {written} ({written.stat().st_size / 1e6:.1f} MB)")  # noqa: T201
    return 0


if __name__ == "__main__":
    sys.exit(main())
