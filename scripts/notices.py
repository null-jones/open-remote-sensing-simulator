"""Writes the third-party notices for what ORSS distributes, and checks them (WP-2.14d).

``python scripts/notices.py studio``
    The notices of the built Studio, from the list of packages the bundle really holds
    (``studio/dist/bundle-packages.json``, written by the build), into
    ``studio/dist/THIRD-PARTY-NOTICES.txt``. The build runs it, so it needs only Python.
``python scripts/notices.py [--check]``
    Everything a download holds: Python, the locked Python packages with the extras of a
    download, the Rust crates and the Studio. Writes ``build/notices/THIRD-PARTY-NOTICES.txt``
    and ``third_party/inventory.tsv``; with ``--check`` it writes nothing and fails if the
    committed inventory or the Studio's notices are out of date. Needs the locked environment,
    so it describes the platform it runs on: run it on each platform a download is built for.

Every licence text is read from the installed package; none is written here, save those that a
package does not ship and ORSS adds (:data:`SUPPLIED_APACHE`, :data:`SUPPLIED_TEXTS`). It fails for
a
package without a licence text, for a licence that is not allowed (the GPL family included)
and for a bundled copyleft library, save SciPy's ``libquadmath``, which must be named. It fails too
for a bundled library that no text names, unless it is one of the :data:`KNOWN_GAPS`.
"""

from __future__ import annotations

import argparse
import json
import platform
import re
import subprocess
import sys
import sysconfig
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STUDIO_NOTICES = "THIRD-PARTY-NOTICES.txt"
MODULES = "bundle-packages.json"
INVENTORY = Path("third_party/inventory.tsv")
#: The extras the downloads hold (ADR-0008, 1.3). ``core`` is our own wheel: see the crates.
EXTRAS = ("core", "solar")
#: The platforms a download is built for, as environment markers. Windows is not yet one.
TARGETS = (
    {"sys_platform": "darwin", "platform_machine": "arm64"},
    {"sys_platform": "linux", "platform_machine": "x86_64"},
)
ALLOWED = frozenset(
    {
        "0BSD",
        "Apache-2.0",
        "BSD-2-Clause",
        "BSD-3-Clause",
        "CC0-1.0",
        "ISC",
        "MIT",
        "MIT-0",
        "MIT-CMU",
        "OFL-1.1",
        "PSF-2.0",
        "Zlib",
    }
)
#: For packages whose metadata names no licence expression, read from their licence text.
#: pywin32's is that of the parts a download keeps: adodbapi (LGPL-2.1) is taken out of it
#: (``scripts/build_release.py``).
IDENTIFIED = {
    "colorama": "BSD-3-Clause",
    "embreex": "BSD-2-Clause",
    "pywin32": "PSF-2.0",
    "scipy": "BSD-3-Clause",
}
#: The libraries that a package is made of itself, by the start of their names: their licence
#: is the package's. Every other ``.dll`` of a package is a library it brought along.
OWN_LIBRARIES = {
    "pyarrow": ("arrow", "parquet"),
    "pywin32": ("perfmondata", "pythoncom", "pywintypes"),
}
_CLASSIFIERS = {
    "MIT License": "MIT",
    "ISC License (ISCL)": "ISC",
    "Apache Software License": "Apache-2.0",
}
#: The one approved copyleft library: (package, library file).
APPROVED_LIBRARY = ("scipy", "libquadmath")
_LICENCE_FILE = re.compile(r"(?i)^(licen[cs]es?|copying|notice|authors)([._-].*)?$")
_NATIVE = re.compile(r"(?i)\.(so|dylib|dll|pyd)(\.[0-9.]+)?$")
_COPYLEFT = re.compile(r"(?i)\b(A|L)?GPL")
#: Library names that a licence text calls by their project's name.
_PARTS_OF = {"brotli": "brotli", "webp": "webp", "sharpyuv": "webp", "hdf": "hdf5", "gcc": "gcc"}
#: Libraries under Apache-2.0 whose wheel ships no text, and whose own notices neither the wheel
#: nor PyPI holds (embreex has no sdist there): (package, library stem) to the project's name.
#: ORSS adds the Apache text, which is its own ``LICENSE``.
SUPPLIED_APACHE = {("embreex", "embree"): "Embree", ("embreex", "tbb"): "oneTBB"}
#: Other texts that a wheel does not ship, committed as their project publishes them:
#: (package, library stem) to the project's name, the file and where it is from. libaec is
#: also the SZIP library (``libsz``). From the tag of the version that h5py 3.16 holds.
_LIBAEC = (
    "libaec",
    "third_party/licences/libaec-LICENSE.txt",
    "https://gitlab.dkrz.de/dkrz-sw/libaec/-/raw/v1.1.4/LICENSE.txt",
)
SUPPLIED_TEXTS = {("h5py", "aec"): _LIBAEC, ("h5py", "sz"): _LIBAEC}
#: Microsoft's C++ runtime, which Windows wheels bring. Microsoft lets it be passed on under
#: the terms of Visual Studio; whether ORSS takes those on is not decided.
_MSVC = "Microsoft's C++ runtime, no text of its terms: needs the owner's decision"
#: Bundled libraries that may, for now, be distributed without a text that names them or without
#: the text of their licence. Each is an open point before a download is offered (ADR-0008, 4).
KNOWN_GAPS = {
    # BSD-3-Clause. Neither google-crc32c's wheel nor its sdist on PyPI holds its text.
    ("google-crc32c", "crc32c"): "no licence text for libcrc32c",
    # LGPL-2.1-or-later. SciPy names it but ships no LGPL text: waits for the owner's decision.
    ("scipy", "quadmath"): "the LGPL's text and source are not included (owner's decision)",
    ("embreex", "msvcp"): _MSVC,
    ("numpy", "msvcp"): _MSVC,
    ("pyarrow", "msvcp"): _MSVC,
    ("pyarrow", "msvcp140_atomic_wait"): _MSVC,
}


@dataclass(frozen=True)
class Package:
    """One distributed thing with the licence texts it ships."""

    ecosystem: str
    name: str
    version: str
    licence: str
    texts: tuple[tuple[str, str], ...]
    libraries: tuple[str, ...] = ()
    """Native libraries bundled with it, by file name."""


class NoticesError(Exception):
    """The notices cannot be written, or are not in order."""


def allowed(expression: str) -> bool:
    """Whether an SPDX licence expression can be met with allowed licences alone. One that
    cannot be read is not."""
    tokens = re.findall(r"\(|\)|[A-Za-z0-9.+-]+", expression)

    def take(word: str) -> bool:
        if tokens and tokens[0].upper() == word:
            tokens.pop(0)
            return True
        return False

    def either() -> bool:
        found = both()
        while take("OR"):
            found = both() or found
        return found

    def both() -> bool:
        found = one()
        while take("AND"):
            found = one() and found
        return found

    def one() -> bool:
        word = tokens.pop(0)  # IndexError: an operand is missing
        if word == "(":
            found = either()
            tokens.pop(0)
            return found
        if take("WITH"):
            tokens.pop(0)
            return False  # an exception to a licence is judged when it turns up
        return word in ALLOWED

    try:
        result = either()
    except IndexError:
        return False
    return result and not tokens


def library_stem(library: str) -> str:
    """The project's part of a library's file name: ``libpng16.so.16`` is ``png``."""
    stem = re.split(r"[-.]", library.lower())[0].removeprefix("lib").removeprefix("scipy_")
    stem = re.sub(r"[0-9_]+$", "", stem)
    return next((part for part in _PARTS_OF if stem.startswith(part)), stem)


def _named(library: str, texts: str) -> bool:
    stem = library_stem(library)
    return not stem or _PARTS_OF.get(stem, stem) in texts


def _gap(package: Package, library: str) -> str | None:
    return KNOWN_GAPS.get((package.name.lower(), library_stem(library)))


def known_gaps(packages: Iterable[Package]) -> list[str]:
    """The entries of :data:`KNOWN_GAPS` that these packages use, for a person to see."""
    return [
        f"{p.name} {p.version}: {library}: {reason}"
        for p in packages
        for library in p.libraries
        if (reason := _gap(p, library))
    ]


def problems(packages: Iterable[Package], *, libraries: bool = True) -> list[str]:
    """Why these packages may not be distributed as they are; empty if they may."""
    found = []
    for p in packages:
        label = f"{p.ecosystem} {p.name} {p.version}"
        if not any(text.strip() for _, text in p.texts):
            found.append(f"{label}: ships no licence text")
        if not p.licence:
            found.append(f"{label}: states no licence")
        elif not allowed(p.licence):
            kind = "a GPL-family licence" if _COPYLEFT.search(p.licence) else "not an allowed one"
            found.append(f"{label}: licence {p.licence!r} is {kind}")
        if not libraries:
            continue
        texts = " ".join(text for _, text in p.texts).lower()
        for library in p.libraries:
            if not _named(library, texts) and _gap(p, library) is None:
                found.append(f"{label}: bundles {library} and no licence text names it")
            if not library.lower().startswith(APPROVED_LIBRARY[1]):
                continue
            if p.name.lower() != APPROVED_LIBRARY[0]:
                found.append(f"{label}: bundles {library} (LGPL); only SciPy's is approved")
            elif not any(f"Name: {APPROVED_LIBRARY[1]}" in text for _, text in p.texts):
                found.append(f"{label}: bundles {library} and its licence text does not name it")
    return found


def unmentioned_libraries(packages: Iterable[Package]) -> list[str]:
    """Bundled libraries whose name appears in none of the package's licence texts."""
    found = []
    for p in packages:
        texts = " ".join(text for _, text in p.texts).lower()
        found += [f"{p.name} {p.version}: {x}" for x in p.libraries if not _named(x, texts)]
    return found


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n")


# ------------------------------------------------------------------ the Studio


def studio_packages(studio: Path) -> list[Package]:
    """The npm packages in the built Studio, and its font."""
    listing = studio / "dist" / MODULES
    if not listing.is_file():
        raise NoticesError(f"no {listing.name} in studio/dist: build the Studio first")
    found = []
    for folder in json.loads(_read(listing)):
        manifest = json.loads(_read(studio / folder / "package.json"))
        licence = manifest.get("license")
        texts = tuple(
            (f.name, _read(f))
            for f in sorted((studio / folder).iterdir())
            if f.is_file() and (_LICENCE_FILE.match(f.name) or "licen" in f.name.lower())
        )
        found.append(
            Package(
                "npm",
                manifest["name"],
                manifest["version"],
                licence if isinstance(licence, str) else "",
                texts,
            )
        )
    font = studio / "src" / "ui" / "fonts" / "OFL.txt"
    if font.is_file():
        texts = (("OFL.txt", _read(font)),)
        found.append(Package("font", "Source Sans 3 (renamed subset)", "-", "OFL-1.1", texts))
    return sorted(set(found), key=lambda p: (p.ecosystem, p.name, p.version))


# ------------------------------------------------------------------ Python


def locked_names(export: str) -> list[str]:
    """The distributions of ``uv export`` that some target platform installs."""
    from packaging.requirements import Requirement

    names = []
    for line in export.splitlines():
        if not line or line.startswith(("#", " ", ".", "-")):
            continue
        requirement = Requirement(line.split("\\")[0].strip())
        marker = requirement.marker
        wanted = marker is None or any(marker.evaluate(dict(target)) for target in TARGETS)
        if wanted and requirement.name != "orss-core":
            names.append(requirement.name)
    return names


def export_lock(root: Path) -> str:
    command = ["uv", "export", "--locked", "--offline", "--no-dev", "--no-emit-project"]
    command += ["--no-hashes", *(f"--extra={extra}" for extra in EXTRAS)]
    done = subprocess.run(  # noqa: S603 - a fixed command
        command, cwd=root, capture_output=True, text=True, check=False
    )
    if done.returncode != 0:
        raise NoticesError(f"uv export failed: {done.stderr.strip()}")
    return done.stdout


def _licence_of(name: str, meta: metadata.PackageMetadata) -> str:
    if expression := meta.get("License-Expression"):
        return expression
    if name in IDENTIFIED:
        return IDENTIFIED[name]
    if (field := (meta.get("License") or "").strip()) in ALLOWED:
        return field
    for classifier in meta.get_all("Classifier") or []:
        if classifier.startswith("License ::"):
            return _CLASSIFIERS.get(classifier.split(" :: ")[-1], "")
    return ""


def supplied_texts(name: str, libraries: Iterable[str]) -> list[tuple[str, str]]:
    """The texts ORSS adds for the libraries of ``name`` in :data:`SUPPLIED_APACHE`."""
    apache = None
    found = []
    for library in sorted(libraries):
        project = SUPPLIED_APACHE.get((name.lower(), library_stem(library)))
        if project is None:
            continue
        apache = apache or _read(ROOT / "LICENSE")
        note = (
            f"The package ships {project} ({library}) and no licence text for it. ORSS adds "
            f"this one: {project} is distributed under the Apache License 2.0. Neither the "
            f"package nor PyPI holds {project}'s own copyright and third-party notices."
        )
        found.append((f"added by ORSS: {project}", f"{note}\n\n{apache}"))
    return found


def other_supplied_texts(name: str, libraries: Iterable[str]) -> list[tuple[str, str]]:
    """The texts ORSS adds for the libraries of ``name`` in :data:`SUPPLIED_TEXTS`."""
    wanted: dict[tuple[str, str, str], list[str]] = {}
    for library in sorted(libraries):
        if entry := SUPPLIED_TEXTS.get((name.lower(), library_stem(library))):
            wanted.setdefault(entry, []).append(library)
    found = []
    for (project, file, url), shipped in wanted.items():
        note = (
            f"The package ships {project} ({', '.join(shipped)}) and no licence text for it. "
            f"ORSS adds the text that {project} publishes at {url}."
        )
        found.append((f"added by ORSS: {project}", f"{note}\n\n{_read(ROOT / file)}"))
    return found


def _is_library(package: str, file: metadata.PackagePath) -> bool:
    """Whether ``file`` of ``package`` is a library it brought along: a native file in the
    folders that wheel repair tools make, or, on Windows, any ``.dll`` of the package that is
    not its own (:data:`OWN_LIBRARIES`)."""
    if not _NATIVE.search(file.name):
        return False
    if any(part.endswith((".libs", ".dylibs")) for part in file.parts):
        return True
    own = OWN_LIBRARIES.get(package.lower(), ())
    return file.name.lower().endswith(".dll") and not file.name.lower().startswith(own or ("\0",))


def installed_package(name: str, path: list[str] | None = None) -> Package:
    """The installed distribution ``name`` with the licence files it shipped, from the
    environment that runs this, or from the ``site-packages`` folders in ``path``."""
    try:
        if path is None:
            found = metadata.distribution(name)
        else:
            found = next(iter(metadata.distributions(name=name, path=path)), None)
    except metadata.PackageNotFoundError:
        found = None
    if found is None:
        raise NoticesError(f"{name} is locked but not installed: run mise run setup")
    texts, libraries = [], []
    for file in found.files or []:
        parts = file.parts
        in_info = any(part.endswith(".dist-info") for part in parts)
        licence = _LICENCE_FILE.match(file.name) or (in_info and "licenses" in parts)
        if licence and file.suffix not in (".py", ".pyc"):
            path = Path(str(file.locate()))
            if path.is_file():
                texts.append((file.as_posix(), _read(path)))
        elif _is_library(name, file) and Path(str(file.locate())).exists():
            libraries.append(file.name)
    return Package(
        "python",
        found.metadata["Name"],
        found.version,
        _licence_of(name, found.metadata),
        (
            *sorted(texts),
            *supplied_texts(name, libraries),
            *other_supplied_texts(name, libraries),
        ),
        tuple(sorted(libraries)),
    )


def interpreter_package(stdlib: Path | None = None, version: str = "") -> Package:
    """Python itself, which the folder of a download holds."""
    stdlib = stdlib or Path(sysconfig.get_path("stdlib"))
    licence = stdlib / "LICENSE.txt"
    if not licence.is_file():  # Windows: at the top of the interpreter, not in ``Lib``
        licence = stdlib.parent / "LICENSE.txt"
    texts = (("LICENSE.txt", _read(licence)),) if licence.is_file() else ()
    version = version or platform.python_version()
    return Package("interpreter", "CPython", version, "PSF-2.0", texts)


# ------------------------------------------------------------------ writing


def inventory(packages: Sequence[Package]) -> str:
    """The committed list: what is distributed, and under which licence."""
    lines = ["ecosystem\tname\tversion\tlicence"]
    lines += sorted(f"{p.ecosystem}\t{p.name}\t{p.version}\t{p.licence}" for p in packages)
    return "\n".join(lines) + "\n"


def render(title: str, packages: Sequence[Package], appendix: str = "") -> str:
    """The notices file: a list, then each package's licence texts as it shipped them."""
    rule = "=" * 79
    out = [title, "", "Each entry holds the licence files of the package as it ships them.", ""]
    out += [f"  {p.name} {p.version}  [{p.licence}]" for p in packages]
    for p in packages:
        out += ["", rule, f"{p.name} {p.version}  [{p.licence}]", rule]
        for file, text in p.texts:
            out += ["", f"--- {file} ---", "", text.strip("\n")]
    if appendix:
        out += ["", rule, appendix.strip("\n")]
    return "\n".join(out) + "\n"


def _refuse(found: list[str]) -> None:
    if found:
        raise NoticesError("\n".join(found))


#: The notices of the data files that come with ORSS, as the data release ships them.
DATA_NOTICES = Path("src/orss/services/notices")


def data_appendix(root: Path) -> str:
    """The terms of the data that comes with ORSS: every notice, as it is.

    Raises:
        NoticesError: there is none.
    """
    found = sorted((root / DATA_NOTICES).glob("*.NOTICE.txt"))
    if not found:
        raise NoticesError(f"no data notices in {root / DATA_NOTICES}")
    head = (
        "Data that comes with ORSS\n\n"
        "ORSS comes with material spectra, a measured solar spectrum and a gas absorption table.\n"
        "Each has its own terms, given below; ORSS's own licence does not cover them."
    )
    return "\n\n".join([head, *(f"--- {path.name} ---\n\n{_read(path).strip()}" for path in found)])


def _studio_notices(root: Path, packages: Sequence[Package]) -> str:
    title = "Third-party software and data in the ORSS Web Studio"
    return render(title, packages, data_appendix(root))


def write_studio(root: Path) -> None:
    studio = root / "studio"
    packages = studio_packages(studio)
    _refuse(problems(packages))
    text = _studio_notices(root, packages)
    (studio / "dist" / STUDIO_NOTICES).write_text(text, encoding="utf-8")


def crates_appendix(root: Path) -> str:
    folder = root / "rust" / "python"
    return "\n\n".join(_read(folder / name) for name in ("THIRD-PARTY-NOTICES.md", "LICENSE"))


def write_all(root: Path, *, check: bool) -> None:
    studio = studio_packages(root / "studio")
    python = [installed_package(name) for name in locked_names(export_lock(root))]
    packages = [interpreter_package(), *python, *studio]
    _refuse(problems(packages))
    for gap in known_gaps(python):
        print(f"known licence gap (ADR-0008, 4): {gap}")  # noqa: T201
    listed = inventory(packages)
    appendix = "\n\n".join((crates_appendix(root), data_appendix(root)))
    text = render("Third-party software and data in ORSS", packages, appendix)
    if not check:
        (root / INVENTORY).write_text(listed, encoding="utf-8")
        out = root / "build" / "notices"
        out.mkdir(parents=True, exist_ok=True)
        (out / STUDIO_NOTICES).write_text(text, encoding="utf-8")
        return
    stale = []
    if not (root / INVENTORY).is_file() or _read(root / INVENTORY) != listed:
        stale.append(f"{INVENTORY} is out of date: run `mise run notices` and commit it")
    shipped = root / "studio" / "dist" / STUDIO_NOTICES
    expected = _studio_notices(root, studio)
    if not shipped.is_file() or _read(shipped) != expected:
        stale.append("studio/dist's notices are out of date: build the Studio again")
    _refuse(stale)


def main(argv: Sequence[str] | None = None, root: Path = ROOT) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("what", nargs="?", choices=("all", "studio"), default="all")
    parser.add_argument("--check", action="store_true", help="write nothing")
    options = parser.parse_args(argv)
    try:
        if options.what == "studio":
            write_studio(root)
        else:
            write_all(root, check=options.check)
    except NoticesError as error:
        print(f"notices:\n{error}", file=sys.stderr)  # noqa: T201
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
