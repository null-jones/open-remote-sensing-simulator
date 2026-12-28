"""WP-2.14d: third-party notices of what is distributed. Made-up packages; no network."""

import importlib.util
import json
import sys
import tomllib
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

_ROOT = Path(__file__).resolve().parents[1]


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("orss_notices", _ROOT / "scripts/notices.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look their module up
    spec.loader.exec_module(module)
    return module


notices = _load()


def _package(name: str = "made-up", **changes: Any) -> Any:
    given: dict[str, Any] = {
        "ecosystem": "python",
        "version": "1.0",
        "licence": "MIT",
        "texts": (("LICENSE", "Copyright (c) Nobody"),),
    }
    return notices.Package(name=name, **(given | changes))


def test_a_package_in_order_has_no_problem() -> None:
    assert notices.problems([_package()]) == []


@pytest.mark.parametrize(
    ("changes", "said"),
    [
        ({"texts": ()}, "ships no licence text"),
        ({"texts": (("LICENSE", "  \n"),)}, "ships no licence text"),
        ({"licence": ""}, "states no licence"),
        ({"licence": "Proprietary"}, "not an allowed one"),
        ({"licence": "GPL-3.0-only"}, "GPL-family"),
        ({"licence": "LGPL-2.1-or-later"}, "GPL-family"),
        ({"licence": "AGPL-3.0"}, "GPL-family"),
        ({"licence": "MIT AND GPL-2.0-only"}, "GPL-family"),
    ],
)
def test_each_failure_is_named(changes: dict[str, Any], said: str) -> None:
    (problem,) = notices.problems([_package(**changes)])
    assert "made-up 1.0" in problem
    assert said in problem


@pytest.mark.parametrize(
    ("expression", "may"),
    [
        ("MIT OR GPL-2.0-only", True),
        ("(Apache-2.0 OR BSD-3-Clause) AND PSF-2.0", True),
        ("BSD-3-Clause AND 0BSD AND Zlib", True),
        ("MPL-2.0 AND MIT", False),
        ("Apache-2.0 WITH LLVM-exception", False),
        ("MIT OR", False),
        ("MIT BSD-3-Clause", False),
        ("", False),
    ],
)
def test_licence_expressions(expression: str, may: bool) -> None:
    assert notices.allowed(expression) is may


_NAMES_QUADMATH = "BSD\n\nName: libquadmath\nLicense: LGPL-2.1-or-later\n"


def _scipy(library: str, *, texts: str = _NAMES_QUADMATH, version: str = "") -> Any:
    added = notices.quadmath_texts("scipy", [library])
    return _package(
        "scipy",
        version=version or notices.QUADMATH_SCIPY,
        libraries=(library,),
        texts=(("LICENSE.txt", texts), *added),
    )


def test_only_scipys_libquadmath_is_approved_and_it_must_be_named() -> None:
    library = "libquadmath.0.dylib"
    assert notices.problems([_scipy(library)]) == []
    # without any text that names it: SciPy's own, and ORSS's added one, left out
    (unnamed, *_) = notices.problems(
        [_package("scipy", version=notices.QUADMATH_SCIPY, libraries=(library,))]
    )
    assert "no licence text names it" in unnamed or "does not name it" in unnamed
    named = (("LICENSE.txt", _NAMES_QUADMATH),)
    (other,) = notices.problems([_package(libraries=(library,), texts=named)])
    assert "only SciPy's is approved" in other
    assert notices.problems([_package(libraries=(library,))], libraries=False) == []


def test_libraries_no_text_names_are_listed() -> None:
    package = _package(
        libraries=("libfoo.1.dylib", "libpng16.so.16", "libwebpmux.3.dylib"),
        texts=(("LICENSE", "libpng and WebP licences"),),
    )
    assert notices.unmentioned_libraries([package]) == ["made-up 1.0: libfoo.1.dylib"]


@pytest.mark.parametrize("library", ["libfoo.1.dylib", "libfoo-1a2b3c.so.1"])
def test_a_bundled_library_no_text_names_fails_the_build(library: str) -> None:
    """WP-2.14c, ADR-0008 4."""
    (problem,) = notices.problems([_package(libraries=(library,))])
    assert problem == f"python made-up 1.0: bundles {library} and no licence text names it"


def test_a_known_gap_passes_and_is_listed_only_for_its_own_package(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    library = ("libcrc32c.1.1.0.dylib",)
    monkeypatch.setitem(notices.KNOWN_GAPS, ("google-crc32c", "crc32c"), "no text for libcrc32c")
    assert notices.problems([_package("google-crc32c", libraries=library)]) == []
    (gap,) = notices.known_gaps([_package("google-crc32c", libraries=library)])
    assert "libcrc32c" in gap
    assert notices.known_gaps([_package(libraries=library)]) == []
    (problem,) = notices.problems([_package(libraries=library)])
    assert "no licence text names it" in problem


def test_the_gaps_are_exactly_these() -> None:
    """WP-2.14q: one point is open, and only a Windows build can close it."""
    assert set(notices.KNOWN_GAPS) == {("pyarrow", "msvcp140_atomic_wait")}
    assert set(notices.KNOWN_GAPS) == notices.CONDITIONAL_GAPS
    assert notices.GAPS_CLOSED_BY_BUILD <= notices.CONDITIONAL_GAPS


@pytest.mark.parametrize(
    "libraries",
    [
        ("libembree4.4.dylib", "libtbb.12.11.dylib"),
        ("libembree4-0a1b2c.so.4", "libtbb-3d4e5f.so.12"),
    ],
)
def test_orss_adds_the_apache_text_for_embree_and_tbb(libraries: tuple[str, ...]) -> None:
    added = notices.supplied_texts("embreex", libraries)
    assert [file for file, _ in added] == ["added by ORSS: Embree", "added by ORSS: oneTBB"]
    for _, text in added:
        assert "TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION" in text
    package = _package("embreex", libraries=libraries, texts=tuple(added))
    assert notices.problems([package]) == []
    assert notices.supplied_texts("made-up", libraries) == []


def test_the_locked_names_of_the_platforms_of_a_download() -> None:
    export = """\
# written by uv
-e .
./rust/python
alpha==1.0
only-windows==2.0 ; sys_platform == 'win32'
only-arm-mac==3.0 ; sys_platform == 'darwin' and platform_machine == 'arm64'
only-linux==4.0 ; sys_platform == 'linux'
    # via alpha
orss-core==0.1.0
"""
    assert notices.locked_names(export) == ["alpha", "only-arm-mac", "only-linux"]


class _Meta(dict[str, Any]):
    def get_all(self, key: str) -> Any:
        return self.get(key)


class _File:
    def __init__(self, root: Path, name: str) -> None:
        self.parts = tuple(name.split("/"))
        self.name = self.parts[-1]
        self.suffix = Path(self.name).suffix
        self._name = name
        self._path = root / name

    def as_posix(self) -> str:
        return self._name

    def locate(self) -> Path:
        return self._path


def test_an_installed_package_gives_its_own_texts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    files = {
        "made_up-1.0.dist-info/licenses/vendored/terms.txt": "vendored terms",
        "made_up-1.0.dist-info/LICENSE": "Copyright (c) Nobody",
        "made_up/licensing.py": "not a licence",
        "made_up/.dylibs/libfoo.1.dylib": "",
    }
    for name, text in files.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text)

    class Distribution:
        version = "1.0"
        metadata = _Meta(
            {"Name": "made-up", "Classifier": ["License :: OSI Approved :: MIT License"]}
        )

    Distribution.files = [_File(tmp_path, n) for n in files]  # type: ignore[attr-defined]
    monkeypatch.setattr(notices.metadata, "distribution", lambda name: Distribution)
    found = notices.installed_package("made-up")
    assert [text for _, text in found.texts] == ["Copyright (c) Nobody", "vendored terms"]
    assert (found.licence, found.libraries) == ("MIT", ("libfoo.1.dylib",))


def test_a_package_that_is_locked_but_missing_is_refused() -> None:
    with pytest.raises(notices.NoticesError, match="not installed"):
        notices.installed_package("orss-no-such-package")


def test_the_interpreter_without_its_licence_has_no_text(tmp_path: Path) -> None:
    (problem,) = notices.problems([notices.interpreter_package(tmp_path)])
    assert "ships no licence text" in problem
    assert notices.problems([notices.interpreter_package()]) == []


def _studio(root: Path, *, licence: str = "MIT", text: bool = True) -> Path:
    studio = root / "studio"
    package = studio / "node_modules" / "made-up"
    package.mkdir(parents=True)
    manifest = {"name": "made-up", "version": "2.0", "license": licence}
    (package / "package.json").write_text(json.dumps(manifest))
    if text:
        (package / "LICENSE.md").write_text("Copyright (c) Nobody")
    (studio / "dist").mkdir()
    (studio / "dist" / notices.MODULES).write_text('["node_modules/made-up"]')
    (studio / "src" / "ui" / "fonts").mkdir(parents=True)
    (studio / "src" / "ui" / "fonts" / "OFL.txt").write_text("font licence")
    (root / notices.DATA_NOTICES).mkdir(parents=True)
    (root / notices.DATA_NOTICES / "made.NOTICE.txt").write_text("made-up data terms")
    return studio


def test_the_studios_notices_hold_what_the_bundle_holds(tmp_path: Path) -> None:
    studio = _studio(tmp_path)
    assert notices.main(["studio"], tmp_path) == 0
    written = (studio / "dist" / notices.STUDIO_NOTICES).read_text()
    for part in (
        "made-up 2.0  [MIT]",
        "Copyright (c) Nobody",
        "font licence",
        "made-up data terms",
    ):
        assert part in written


@pytest.mark.parametrize(
    ("change", "said"),
    [
        ({"licence": "GPL-3.0-only"}, "GPL-family"),
        ({"text": False}, "ships no licence text"),
    ],
)
def test_a_studio_package_that_may_not_be_passed_on_stops_the_build(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    change: dict[str, Any],
    said: str,
) -> None:
    studio = _studio(tmp_path, **change)
    assert notices.main(["studio"], tmp_path) == 1
    assert said in capsys.readouterr().err
    assert not (studio / "dist" / notices.STUDIO_NOTICES).exists()


def test_an_unbuilt_studio_is_refused(tmp_path: Path) -> None:
    with pytest.raises(notices.NoticesError, match="build the Studio first"):
        notices.studio_packages(tmp_path)


def test_stale_notices_are_found_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    studio = _studio(tmp_path)
    (tmp_path / "rust" / "python").mkdir(parents=True)
    (tmp_path / "rust" / "python" / "THIRD-PARTY-NOTICES.md").write_text("crates table")
    (tmp_path / "rust" / "python" / "LICENSE").write_text("Apache text")
    (tmp_path / "third_party").mkdir()
    monkeypatch.setattr(notices, "export_lock", lambda root: "made-up==1.0\n")
    monkeypatch.setattr(notices, "installed_package", _package)

    assert notices.main(["--check"], tmp_path) == 1  # nothing written yet
    said = capsys.readouterr().err
    assert "inventory.tsv is out of date" in said
    assert "build the Studio again" in said

    assert notices.main(["studio"], tmp_path) == 0
    assert notices.main([], tmp_path) == 0
    assert notices.main(["--check"], tmp_path) == 0
    everything = (tmp_path / "build" / "notices" / notices.STUDIO_NOTICES).read_text()
    for part in ("CPython", "made-up 1.0", "made-up 2.0", "crates table", "Apache text"):
        assert part in everything

    monkeypatch.setattr(notices, "installed_package", lambda n: _package(n, version="1.1"))
    assert notices.main(["--check"], tmp_path) == 1
    assert "inventory.tsv is out of date" in capsys.readouterr().err
    (studio / "node_modules" / "made-up" / "LICENSE.md").write_text("Copyright (c) Another")
    assert notices.main(["--check"], tmp_path) == 1
    assert "build the Studio again" in capsys.readouterr().err


def _committed() -> list[list[str]]:
    lines = (_ROOT / notices.INVENTORY).read_text(encoding="utf-8").splitlines()
    return [line.split("\t") for line in lines[1:]]


def test_the_committed_list_matches_the_locked_python_packages() -> None:
    """The real packages: locked, licensed and allowed. Bundled libraries differ by platform,
    so ``mise run notices-check`` judges those on each platform a download is built for."""
    export = notices.export_lock(_ROOT)
    found = [notices.installed_package(name) for name in notices.locked_names(export)]
    assert notices.problems(found, libraries=False) == []
    listed = [row for row in _committed() if row[0] in ("python", "interpreter")]
    found.append(notices.interpreter_package())
    assert sorted(listed) == sorted([p.ecosystem, p.name, p.version, p.licence] for p in found)


def test_the_committed_list_matches_the_studios_lock_file() -> None:
    lock = (_ROOT / "studio" / "pnpm-lock.yaml").read_text(encoding="utf-8")
    npm = [(name, version) for kind, name, version, _ in _committed() if kind == "npm"]
    assert len(npm) > 10
    for name, version in npm:
        assert f"{name}@{version}" in lock, f"{name} {version}: run mise run notices"


def test_the_studios_build_writes_the_notices() -> None:
    config = (_ROOT / "studio" / "vite.config.ts").read_text(encoding="utf-8")
    assert "notices()" in config
    tasks = tomllib.loads((_ROOT / "mise.toml").read_text(encoding="utf-8"))["tasks"]
    assert tasks["notices-check"]["run"].endswith("scripts/notices.py --check")


# --------------------------------------------------------------------------- WP-2.14f review


@pytest.mark.parametrize(
    "libraries",
    [
        ("libaec-a27cf049.so.0.1.4", "libsz-c6be10dd.so.2.0.1"),
        ("libaec.0.dylib", "libsz.2.dylib"),
    ],
)
def test_orss_adds_the_libaec_text_to_h5py(libraries: tuple[str, ...]) -> None:
    """Review B2: the Linux wheel of h5py brings libaec and libsz without a text."""
    ((file, text),) = notices.other_supplied_texts("h5py", libraries)
    assert file == "added by ORSS: libaec"
    assert "Mathis Rosenhauer" in text
    assert "Redistributions in binary form must reproduce" in text
    package = _package("h5py", libraries=libraries, texts=((file, text),))
    assert notices.problems([package]) == []
    assert notices.other_supplied_texts("made-up", libraries) == []


def _installed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    files: list[str],
    classifier: str = "License :: OSI Approved :: MIT License",
) -> Any:
    for file in (*files, f"{name}-1.0.dist-info/LICENSE"):
        (tmp_path / file).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / file).write_text("Copyright (c) Nobody")

    class Distribution:
        version = "1.0"
        metadata = _Meta({"Name": name, "Classifier": [classifier]})

    listed = [*files, f"{name}-1.0.dist-info/LICENSE"]
    Distribution.files = [_File(tmp_path, n) for n in listed]  # type: ignore[attr-defined]
    monkeypatch.setattr(notices.metadata, "distribution", lambda _: Distribution)
    return notices.installed_package(name)


@pytest.mark.parametrize(
    ("name", "classifier", "licence"),
    [
        ("colorama", "License :: OSI Approved :: BSD License", "BSD-3-Clause"),
        (
            "pywin32",
            "License :: OSI Approved :: Python Software Foundation License",
            "PSF-2.0",
        ),
    ],
)
def test_the_licences_of_the_windows_packages_are_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, classifier: str, licence: str
) -> None:
    """Review B2: their metadata names no licence expression."""
    found = _installed(tmp_path, monkeypatch, name, [], classifier)
    assert found.licence == licence
    assert notices.problems([found]) == []


def test_windows_libraries_outside_the_repair_folders_are_seen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review H1: a ``.dll`` of a Windows wheel may lie anywhere; a package's own do not count."""
    files = ["pyarrow/arrow.dll", "pyarrow/parquet.dll", "pyarrow/msvcp140.dll", "pyarrow/x.pyd"]
    found = _installed(tmp_path, monkeypatch, "pyarrow", files)
    assert found.libraries == ("msvcp140.dll",)
    other = _installed(tmp_path / "b", monkeypatch, "made-up", ["made_up/extra-dll/foo.dll"])
    assert other.libraries == ("foo.dll",)
    (problem,) = notices.problems([other])
    assert "bundles foo.dll and no licence text names it" in problem


def test_a_library_that_was_taken_out_does_not_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    found = _installed(tmp_path, monkeypatch, "made-up", ["made_up/foo.dll"])
    (tmp_path / "made_up/foo.dll").unlink()
    assert notices.installed_package("made-up").libraries == ()
    assert found.libraries == ("foo.dll",)


# --------------------------------------------------------------------------- WP-2.14q

_DOWNLOADS = json.loads((_ROOT / "tests/fixtures/download_libraries.json").read_text("utf-8"))


def _shipped(system: str, extra: tuple[str, ...] = ()) -> list[Any]:
    """The packages of one test download that bring libraries: their own licence texts as far
    as they name a library, and every text ORSS adds."""
    found = []
    for name, held in _DOWNLOADS[system].items():
        libraries = (*held["libraries"], *extra)
        named = [notices._PARTS_OF.get(x, x) for x in held["named_by_its_own_texts"]]
        own = "own licence files name: " + " ".join(named)
        if held["names_libquadmath"]:
            own += "\nName: libquadmath\n"
        files = dict.fromkeys(libraries)
        texts = (
            ("LICENSE", own),
            *notices.supplied_texts(name, libraries),
            *notices.other_supplied_texts(name, libraries),
            *notices.quadmath_texts(name, libraries),
            *notices.microsoft_texts(name, files),
        )
        version = notices.QUADMATH_SCIPY if name == "scipy" else "1.0"
        found.append(
            _package(name, version=version, libraries=libraries, texts=texts, licence="MIT")
        )
    return found


@pytest.mark.parametrize("system", ["linux", "macos", "windows"])
def test_the_libraries_of_each_download_are_all_covered(system: str) -> None:
    packages = _shipped(system)
    assert len(packages) >= 5
    assert notices.problems(packages) == []
    assert notices.known_gaps(packages) == []


@pytest.mark.parametrize("system", ["linux", "macos", "windows"])
def test_an_unknown_bundled_library_still_fails_each_download(system: str) -> None:
    found = notices.problems(_shipped(system, extra=("libmadeup.so.1",)))
    assert len(found) == len(_DOWNLOADS[system])
    assert all("libmadeup.so.1 and no licence text names it" in x for x in found)


@pytest.mark.parametrize(
    ("system", "gcc"),
    [("linux", ("8.5.0", "4.8.5")), ("macos", ("13.4.0",))],
)
def test_the_lgpls_text_and_source_are_named_for_each_libquadmath(
    system: str, gcc: tuple[str, ...]
) -> None:
    held = _DOWNLOADS[system]["scipy"]["libraries"]
    ((file, text),) = notices.quadmath_texts("scipy", held)
    assert file == "added by ORSS: libquadmath (LGPL)"
    for part in (
        "GNU LESSER GENERAL PUBLIC LICENSE",
        "Version 2.1, February 1999",
        "END OF TERMS AND CONDITIONS",
        notices.SOURCE_ARCHIVE,
        notices.RELEASES,
        "You may replace it",
        "ORSS changes no code in",
    ):
        assert part in text
    shipped = [x for x in held if x.startswith("libquadmath")]
    assert len(shipped) == len(gcc)
    for library, version in zip(sorted(shipped), gcc, strict=True):
        assert f"{library}: built from GCC {version}" in text


def test_windows_downloads_bring_no_libquadmath_file() -> None:
    libraries = [x for held in _DOWNLOADS["windows"].values() for x in held["libraries"]]
    assert not [x for x in libraries if "quadmath" in x]
    assert notices.quadmath_texts("scipy", _DOWNLOADS["windows"]["scipy"]["libraries"]) == []


@pytest.mark.parametrize(
    ("library", "version", "said"),
    [
        ("libquadmath-ffffffff.so.0.0.0", "", "not established"),
        ("libquadmath.0.dylib", "1.19.0", "not established"),
    ],
)
def test_another_scipy_or_libquadmath_must_be_traced_again(
    library: str, version: str, said: str
) -> None:
    (problem,) = notices.problems([_scipy(library, version=version)])
    assert said in problem


def test_libquadmath_without_the_lgpls_text_is_refused() -> None:
    package = _package(
        "scipy",
        version=notices.QUADMATH_SCIPY,
        libraries=("libquadmath.0.dylib",),
        texts=(("LICENSE.txt", _NAMES_QUADMATH),),
    )
    (problem,) = notices.problems([package])
    assert "without the text of the LGPL" in problem


def test_orss_adds_the_libcrc32c_text_to_google_crc32c() -> None:
    libraries = ("libcrc32c.1.1.0.dylib", "crc32c.dll")
    ((file, text),) = notices.other_supplied_texts("google-crc32c", libraries)
    assert file == "added by ORSS: libcrc32c"
    assert "The CRC32C Authors" in text
    assert "Redistributions in binary form must reproduce" in text
    assert "1.1.2" in text
    assert (
        notices.problems([_package("google-crc32c", libraries=libraries, texts=((file, text),))])
        == []
    )


def _pe(signed: bool) -> bytes:
    """The least a Windows library needs for its signature to be looked for."""
    data = bytearray(512)
    data[:2] = b"MZ"
    data[0x3C:0x40] = (128).to_bytes(4, "little")
    optional = 128 + 24
    data[optional : optional + 2] = (0x20B).to_bytes(2, "little")
    if signed:
        entry = optional + 112 + 4 * 8
        data[entry : entry + 8] = (400).to_bytes(4, "little") + (8).to_bytes(4, "little")
    return bytes(data)


def test_the_notice_for_microsofts_files_says_which_were_changed(tmp_path: Path) -> None:
    files = {
        "msvcp140-aaaa.dll": _pe(signed=True),
        "msvcp140_atomic_wait-bbbb.dll": _pe(signed=False),
        "arrow.dll": _pe(signed=True),
    }
    paths = {}
    for name, content in files.items():
        (tmp_path / name).write_bytes(content)
        paths[name] = tmp_path / name
    ((file, text),) = notices.microsoft_texts("pyarrow", paths)
    assert file == "added by ORSS: Microsoft Visual C++ Runtime"
    assert "msvcp140-aaaa.dll: carries Microsoft's signature" in text
    assert "msvcp140_atomic_wait-bbbb.dll: changed" in text
    assert "arrow.dll" not in text
    assert "learn.microsoft.com" in text
    assert "you agree not to" in text
    assert notices.microsoft_texts("made-up", paths) == []
    assert (
        notices.problems([_package("pyarrow", libraries=tuple(paths)[:2], texts=((file, text),))])
        == []
    )


def test_the_private_pythons_runtime_files_are_named(tmp_path: Path) -> None:
    python = tmp_path / "python"
    (python / "Lib").mkdir(parents=True)
    (python / "LICENSE.txt").write_text("PSF")
    (python / "vcruntime140.dll").write_bytes(_pe(signed=True))
    (python / "vcruntime140_1.dll").write_bytes(_pe(signed=True))
    found = notices.interpreter_package(python / "Lib", "3.12.16")
    assert found.libraries == ("vcruntime140.dll", "vcruntime140_1.dll")
    said = " ".join(text for _, text in found.texts)
    assert "vcruntime140_1.dll: carries Microsoft's signature" in said
    assert notices.problems([found]) == []


_WAIT = "msvcp140_atomic_wait-0123abcd.dll"


@pytest.mark.parametrize("signed", [True, False])
def test_the_atomic_wait_gap_holds_only_for_a_changed_file(tmp_path: Path, signed: bool) -> None:
    """WP-2.14q: the gap goes when the build has put Microsoft's own file there."""
    (tmp_path / _WAIT).write_bytes(_pe(signed))
    changed = notices.changed_files("pyarrow", {_WAIT: tmp_path / _WAIT})
    assert changed == (() if signed else (_WAIT,))
    package = _package("pyarrow", libraries=(_WAIT,), changed=changed)
    assert len(notices.known_gaps([package])) == (0 if signed else 1)


def test_another_changed_microsoft_file_fails_the_build() -> None:
    package = _package(
        "numpy",
        texts=(("LICENSE", "msvcp140-0a.dll"),),
        libraries=("msvcp140-0a.dll",),
        changed=("msvcp140-0a.dll",),
    )
    (problem,) = notices.problems([package])
    assert "changed Microsoft file" in problem


@pytest.mark.parametrize("system", ["darwin", "linux", "win32"])
def test_each_library_built_into_the_private_python_has_its_text(system: str) -> None:
    """WP-2.14q: the lists against what python-build-standalone says each platform holds."""
    given = json.loads((_ROOT / "tests/fixtures/python_components.json").read_text())[system]
    # Not in the downloads: Tk (all), _dbm (Linux) -- see build_release.py.
    expected = {
        licence
        for module, entry in given.items()
        if module not in ("_tkinter", "_dbm")
        for licence in entry["licences"]
    }
    # macOS uses the computer's own ncurses, libedit and zlib; pyexpat and _decimal of the
    # Windows build are part of python312.dll, which the file does not list.
    if system == "darwin":
        for entry in given.values():
            if any(name == "z" and how == "system" for name, how in entry["links"]):
                expected -= {"zlib", "zlib-ng"}
        expected -= {"libedit", "ncurses"}
    if system == "win32":
        expected |= {"expat", "mpdecimal", "zlib"}
        expected -= {"libuuid"}  # its _uuid is Windows's rpcrt4, whatever the file lists
    assert set(notices.PYTHON_COMPONENTS[system]) == expected

    python = notices.interpreter_package(version="3.12.16", system=system)
    named = [
        name.removeprefix("added by ORSS: ").removesuffix(" (in Python)")
        for name, _ in python.texts
        if name.endswith(" (in Python)")
    ]
    assert sorted(named) == sorted(expected)
    assert all(len(text) > 500 for name, text in python.texts if name.endswith(" (in Python)"))


def test_no_text_of_the_private_python_is_unused() -> None:
    held = {p.name for p in (_ROOT / "third_party/licences/python").glob("LICENSE.*.txt")}
    used = {c for names in notices.PYTHON_COMPONENTS.values() for c in names}
    assert held == {f"LICENSE.{c}.txt" for c in used}
