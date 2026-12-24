"""WP-2.14g: ORSS.app and its disk image (scripts/mac_app.py, packaging/macos/).

The criteria are those of the work package: 1 the application and the image, 2 a double-click,
3 where it runs, 4 what is said when it cannot start, 5 icon and description, 6 signature and
smoke test. What needs a built download is in the smoke test (scripts/smoke_release.py).
"""

import importlib.util
import json
import os
import plistlib
import shutil
import stat
import struct
import subprocess
import sys
import tarfile
import threading
import time
import zlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

if sys.platform == "win32":
    pytest.skip("the Mac app is made and started on macOS only", allow_module_level=True)

import orss
from orss.api import studio as studio_api
from orss.errors import StudioError
from orss.services.studio import Record

_ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


mac = _load("t_mac_app", _ROOT / "scripts" / "mac_app.py")
launch = _load("t_launch", _ROOT / "packaging" / "macos" / "launch.py")
build = _load("t_build_release", _ROOT / "scripts" / "build_release.py")

macos = pytest.mark.skipif(sys.platform != "darwin", reason="needs macOS's own tools")
STUB_LIMIT_S = 60


# ------------------------------------------------------- 1: the application and the image


@pytest.fixture(autouse=True)
def _nothing_left_running() -> Any:
    """``launch.start`` leaves the Studio running and holds its process: end it here."""
    yield
    while launch._LEFT:
        child = launch._LEFT.pop()
        child.kill()
        child.wait(timeout=30)


def _licences(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for name in mac.LICENCE_FILES:
        (folder / name).write_text(f"the text of {name}")


def _folder(tmp_path: Path) -> Path:
    folder = tmp_path / "folder"
    (folder / "python" / "bin").mkdir(parents=True)
    _licences(folder)
    (folder / "python" / "bin" / "python3.12").write_text("p")
    (folder / "python" / "bin" / "python3").symlink_to("python3.12")
    (folder / "orss").write_text("launcher")
    return folder


class _Calls:
    """Stands in for the system's tools: keeps the commands, and copies where asked to."""

    def __init__(self) -> None:
        self.commands: list[list[str]] = []

    def __call__(self, command: Any) -> str:
        words = [str(w) for w in command]
        self.commands.append(words)
        if words[0] == "cp":
            shutil.copytree(words[2], words[3], symlinks=True)
        elif words[0] == "clang":
            Path(words[words.index("-o") + 1]).write_bytes(_macho(14, 0))
        elif words[0] in ("iconutil", "hdiutil"):
            Path(words[-1] if words[0] == "hdiutil" else words[words.index("--output") + 1]).touch()
        return ""

    def tool(self, name: str) -> list[list[str]]:
        return [c for c in self.commands if c[0] == name]


def test_1_the_application_is_the_folder_once_with_a_stub_a_script_and_an_icon(
    tmp_path: Path,
) -> None:
    app = mac.make_app(
        _folder(tmp_path), tmp_path, version="0.1.0.dev0", deployment="14.0", call=_Calls()
    )
    resources = app / "Contents" / "Resources"
    assert (resources / "orss" / "orss").read_text() == "launcher"
    assert (resources / "orss" / "python" / "bin" / "python3").is_symlink()  # no second copy
    assert (resources / "launch.py").read_bytes() == (mac.PACKAGING / "launch.py").read_bytes()
    assert (resources / "ORSS.icns").is_file()
    assert (app / "Contents" / "MacOS" / "ORSS").is_file()
    assert sorted(p.name for p in resources.iterdir()) == ["ORSS.icns", "launch.py", "orss"]


def test_1_the_download_of_macos_is_an_image_within_the_limit_of_160_mb() -> None:
    target = build.TARGETS["macos-arm64"]
    assert target.archive_name == "ORSS-macos-arm64.dmg"
    assert (target.app, target.archive_limit_mb) == (True, 160)
    assert [t.archive_name for t in build.TARGETS.values() if not t.app] == [
        "ORSS-linux-x64.tar.gz",
        "ORSS-windows-x64.zip",
    ]


def test_1_the_image_holds_the_application_a_link_and_what_to_do_unsigned(
    tmp_path: Path,
) -> None:
    app = tmp_path / "out" / "ORSS.app"
    _licences(app / "Contents" / "Resources" / "orss")
    seen: dict[str, Any] = {}

    class Image(_Calls):
        def __call__(self, command: Any) -> str:
            words = [str(w) for w in command]
            if words[0] == "hdiutil":
                staging = Path(words[words.index("-srcfolder") + 1])
                seen["names"] = sorted(p.name for p in staging.iterdir())
                seen["link"] = str((staging / "Applications").readlink())
                seen["readme"] = (staging / "Read me first.txt").read_text()
                seen["licences"] = {p.name: p.read_text() for p in (staging / "Licences").iterdir()}
            return super().__call__(command)

    calls = Image()
    mac.make_image(app, tmp_path / "out" / "x.dmg", {}, calls)
    assert seen["names"] == ["Applications", "Licences", "ORSS.app", "Read me first.txt"]
    assert seen["licences"] == {name: f"the text of {name}" for name in mac.LICENCE_FILES}
    assert seen["link"] == "/Applications"
    (create,) = calls.tool("hdiutil")
    assert create[create.index("-format") + 1] == mac.IMAGE_FORMAT == "ULFO"
    assert create[create.index("-fs") + 1] == "HFS+"
    assert not (tmp_path / "out" / "image").exists()


def test_the_read_me_and_the_docs_never_say_to_turn_a_protection_off() -> None:
    said = mac._READ_ME
    assert "Open Anyway" in said
    assert "Do not turn off Gatekeeper" in said
    assert "not notarised" in said
    for page in ("README.md", "docs/development/releases.md"):
        text = (_ROOT / page).read_text(encoding="utf-8")
        for never in ("spctl --master-disable", "xattr -d com.apple.quarantine", "xattr -cr"):
            assert never not in text, (page, never)


# ----------------------------------------------------------------- 2 and 4: a double-click


def _python(code: str) -> list[str]:
    return [sys.executable, "-u", "-c", code]


def _logs(home: Path) -> list[Path]:
    return sorted((home / "Library" / "Logs" / "ORSS").glob("app-*.log"))


def _start(tmp_path: Path, code: str, environ: Any = None, **more: Any) -> tuple[int, list[str]]:
    told: list[str] = []
    status = launch.start(
        _python(code), {**os.environ, **(environ or {})}, tmp_path, told.append, **more
    )
    return status, told


@pytest.mark.skipif(sys.platform == "win32", reason="the application is of macOS")
def test_2_a_double_click_ends_once_the_studio_is_open_and_leaves_it_running(
    tmp_path: Path,
) -> None:
    pid = tmp_path / "pid"
    code = (
        "import os, time\n"
        f"open({str(pid)!r}, 'w').write(str(os.getpid()))\n"
        f"print('{launch.OPENED}, at x', flush=True)\n"
        "time.sleep(30)\n"
    )
    status, told = _start(tmp_path, code)
    assert (status, told) == (0, [])
    child = int(pid.read_text())
    try:
        os.kill(child, 0)  # the Studio goes on
        assert os.getsid(child) != os.getsid(0)  # in a session of its own
    finally:
        os.kill(child, 9)
        launch._LEFT.pop().wait()


@pytest.mark.skipif(sys.platform == "win32", reason="the application is of macOS")
def test_2_a_second_double_click_ends_with_the_running_studio(tmp_path: Path) -> None:
    """``orss studio`` opens the running one and ends with 0."""
    assert _start(tmp_path, "print('opened the running one')") == (0, [])


@pytest.mark.skipif(sys.platform == "win32", reason="the application is of macOS")
@pytest.mark.parametrize(
    ("code", "sentence"),
    [
        ("import sys; print('error: the port is taken'); sys.exit(1)", "the port is taken"),
        ("import sys; sys.exit(7)", "ORSS could not start."),
    ],
)
def test_4_a_start_that_fails_is_told_with_where_the_log_is(
    tmp_path: Path, code: str, sentence: str
) -> None:
    status, (said,) = _start(tmp_path, code)
    assert status == launch.TOLD
    assert sentence in said
    (log,) = _logs(tmp_path)
    assert str(log) in said


@pytest.mark.skipif(sys.platform == "win32", reason="the application is of macOS")
def test_4_a_start_that_takes_too_long_is_ended_and_told(tmp_path: Path) -> None:
    status, (said,) = _start(tmp_path, "import time; time.sleep(30)", limit_s=1)
    assert status == launch.TOLD
    assert "did not start within 1 seconds" in said


@pytest.mark.skipif(sys.platform == "win32", reason="the application is of macOS")
def test_4_without_a_browser_the_address_is_told(tmp_path: Path) -> None:
    code = f"print('{launch.ADDRESS}'); print('  http://127.0.0.1:8/?token=t')"
    status, (said,) = _start(tmp_path, code, {"ORSS_APP_NO_BROWSER": ""})
    assert status == launch.TOLD
    assert "http://127.0.0.1:8/?token=t" in said
    assert _start(tmp_path, code, {"ORSS_APP_NO_BROWSER": "1"}) == (0, [])


def test_4_an_unwritable_log_folder_is_told(tmp_path: Path) -> None:
    (tmp_path / "Library").write_text("a file")
    status, (said,) = _start(tmp_path, "pass")
    assert status == launch.TOLD
    assert "cannot write its log" in said


def test_4_the_dialog_gets_the_sentence_as_an_argument(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[list[str]] = []
    monkeypatch.setattr(launch.subprocess, "run", lambda words, **_: calls.append(words))
    sentence = 'a "quoted" line with $(nothing)'
    launch.show(sentence, {})
    (words,) = calls
    assert words[0] == "/usr/bin/osascript"
    assert words[-1] == sentence  # never part of the program text
    assert words[-2] != "-e"
    assert not any(sentence in word for word in words[:-1])


# --------------------------------------------------------------------- 3: where it runs


class _Stat:
    def __init__(self, flag: int) -> None:
        self.f_flag = flag


@pytest.mark.parametrize(
    ("path", "flag", "moved"),
    [
        ("/Applications/ORSS.app", 0, False),
        ("/Users/é a/My Programs/ORSS.app", 0, False),
        ("/Volumes/ORSS/ORSS.app", os.ST_RDONLY if hasattr(os, "ST_RDONLY") else 1, True),
        ("/private/var/folders/x/AppTranslocation/1/d/ORSS.app", 0, True),
    ],
)
def test_3_from_the_image_or_a_translocated_copy_it_asks_to_be_moved(
    path: str, flag: int, moved: bool
) -> None:
    assert launch.must_move(Path(path), lambda _: _Stat(flag)) is moved


def test_3_nothing_the_user_set_for_python_reaches_the_studio() -> None:
    env = launch.clean_environment({"PYTHONPATH": "x", "PYTHONHOME": "y", "HOME": "/h"})
    assert "PYTHONPATH" not in env
    assert "PYTHONHOME" not in env
    assert (env["HOME"], env["PYTHONDONTWRITEBYTECODE"]) == ("/h", "1")


def test_3_no_developer_tool_is_named_by_the_application() -> None:
    for name in ("stub.c", "launch.py"):
        text = (mac.PACKAGING / name).read_text()
        for tool in ("/usr/bin/python", "python3 ", "git", "xcrun", "clang"):
            assert tool not in text.replace('python3"', ""), (name, tool)


# -------------------------------------------------------------------- 5: icon and Info.plist


def _pixels(png: bytes) -> tuple[int, list[bytes]]:
    size = struct.unpack(">I", png[16:20])[0]
    data = b""
    at = 8
    while at < len(png):
        length, kind = struct.unpack(">I4s", png[at : at + 8])
        if kind == b"IDAT":
            data += png[at + 8 : at + 8 + length]
        at += 12 + length
    raw = zlib.decompress(data)
    stride = size * 4 + 1
    return size, [raw[y * stride + 1 : (y + 1) * stride] for y in range(size)]


@pytest.mark.parametrize("size", [32, 256])
def test_5_the_icon_is_the_logo_on_its_tile(size: int) -> None:
    got, rows = _pixels(mac.draw_icon(size))
    assert got == size

    def at(x: float, y: float) -> tuple[int, ...]:
        column, row = int(x * size), int(y * size)
        return tuple(rows[row][column * 4 : column * 4 + 4])

    assert at(0.01, 0.01)[3] == 0  # outside the tile
    assert at(0.35, 0.35) == (0xEC, 0xEC, 0xEC, 255)  # the large square
    assert at(0.72, 0.72) == (0xB9, 0xD6, 0x5C, 255)  # the pixel looked at
    assert at(0.5, 0.14) == (0x17, 0x17, 0x17, 255)  # the tile


def test_5_the_icon_is_read_from_the_logo_and_refuses_another_shape(tmp_path: Path) -> None:
    tile, drawn = mac.icon_source()
    assert tile == "#171717"
    assert [(colour, len(squares)) for colour, squares in drawn] == [
        ("#ececec", 5),
        ("#b9d65c", 1),
    ]
    other = tmp_path / "x.svg"
    other.write_text('<svg><rect fill="#000000"/><path fill="#ffffff" d="M1 1C2 2 3 3 4 4"/></svg>')
    with pytest.raises(mac.AppError, match="only squares"):
        mac.icon_source(other)


def test_5_name_version_copyright_and_system_are_stated_honestly() -> None:
    info = mac.info_plist("0.1.0.dev0", (14, 2))
    assert (info["CFBundleName"], info["CFBundleShortVersionString"]) == ("ORSS", "0.1.0.dev0")
    assert info["CFBundleVersion"] == "0.1.0"
    assert info["NSHumanReadableCopyright"] in (_ROOT / "NOTICE").read_text()
    assert info["LSMinimumSystemVersion"] == "14.2"
    assert info["LSUIElement"] is True
    with pytest.raises(mac.AppError):
        mac.info_plist("x", (14, 0))


def _macho(major: int, minor: int, command: int = 0x32) -> bytes:
    version = major << 16 | minor << 8
    body = (
        struct.pack("<IIIIII", command, 24, 1, version, version, 0)
        if command == 0x32
        else struct.pack("<IIIIII", command, 24, version, version, 0, 0)
    )
    return struct.pack("<IiiIIIII", 0xFEEDFACF, 0x0100000C, 0, 2, 1, len(body), 0, 0) + body


@pytest.mark.parametrize("command", [0x32, 0x24])
def test_5_the_oldest_macos_is_measured_from_the_binaries(tmp_path: Path, command: int) -> None:
    (tmp_path / "a.so").write_bytes(_macho(11, 0, command))
    (tmp_path / "b.dylib").write_bytes(_macho(14, 2, command))
    fat = struct.pack(">II", 0xCAFEBABE, 1) + struct.pack(">iiIII", 0, 0, 64, 100, 0)
    (tmp_path / "c").write_bytes(fat.ljust(64, b"\0") + _macho(13, 0, command))
    (tmp_path / "Java.class").write_bytes(struct.pack(">II", 0xCAFEBABE, 52) + b"\0" * 40)
    (tmp_path / "text").write_text("not one")
    assert sorted(p.name for p in mac.macho_files(tmp_path)) == ["a.so", "b.dylib", "c"]
    assert mac.measured_minimum(tmp_path) == (14, 2)


def test_5_a_binary_that_needs_more_than_the_pages_say_stops_the_build(tmp_path: Path) -> None:
    folder = _folder(tmp_path)
    (folder / "newer.so").write_bytes(_macho(15, 0))
    with pytest.raises(mac.AppError, match=r"needs macOS 15\.0; the pages say 14\.0"):
        mac.make_app(folder, tmp_path, version="1.0", deployment="14.0", call=_Calls())


@macos
def test_5_the_stub_of_this_checkout_compiles_and_needs_the_stated_macos(tmp_path: Path) -> None:
    mac.compile_stub(tmp_path / "ORSS", "14.0")
    assert mac.minimum_macos(tmp_path / "ORSS") == (14, 0)


@macos
def test_5_the_icon_file_is_made_by_iconutil(tmp_path: Path) -> None:
    mac.write_icon(tmp_path / "ORSS.icns", tmp_path)
    assert (tmp_path / "ORSS.icns").read_bytes()[:4] == b"icns"


@macos
@pytest.mark.parametrize("fault", ["missing script", "missing python"])
def test_4_the_stub_tells_the_user_when_its_parts_are_gone(tmp_path: Path, fault: str) -> None:
    contents = tmp_path / "é b" / "ORSS.app" / "Contents"
    mac.compile_stub(contents / "MacOS" / "ORSS", "14.0")
    if fault == "missing script":
        python = contents / "Resources" / "orss" / "python" / "bin"
        python.mkdir(parents=True)
        (python / "python3").symlink_to(sys.executable)
    told = tmp_path / "dialog"
    done = subprocess.run(
        [str(contents / "MacOS" / "ORSS")],
        env={**os.environ, "ORSS_APP_DIALOG_FILE": str(told)},
        check=False,
        timeout=STUB_LIMIT_S,
        capture_output=True,
    )
    # said with everything, so that a failure under load shows its reason
    seen = (done.returncode, done.stderr, told.read_text() if told.exists() else "no dialog")
    assert done.returncode != 0, seen
    assert "missing or damaged" in seen[2], seen


@macos
def test_4_the_stub_runs_the_script_and_keeps_quiet_after_its_dialog(tmp_path: Path) -> None:
    contents = tmp_path / "ORSS.app" / "Contents"
    mac.compile_stub(contents / "MacOS" / "ORSS", "14.0")
    python = contents / "Resources" / "orss" / "python" / "bin"
    python.mkdir(parents=True)
    (python / "python3").symlink_to(sys.executable)
    (contents / "Resources" / "launch.py").write_text(
        "import sys\nprint(sys.argv[1:], sys.flags.isolated)\nsys.exit(3)\n"
    )
    told = tmp_path / "dialog"
    done = subprocess.run(
        [str(contents / "MacOS" / "ORSS"), "--x"],
        env={**os.environ, "ORSS_APP_DIALOG_FILE": str(told)},
        check=False,
        timeout=60,
        capture_output=True,
        text=True,
    )
    assert done.returncode == 1
    assert done.stdout.strip() == "['--x'] 1"
    assert not told.exists()


# ------------------------------------------------------------------------- 6: signing


def test_6_without_an_identity_it_is_signed_ad_hoc_and_verified(tmp_path: Path) -> None:
    app = tmp_path / "ORSS.app"
    calls = _Calls()
    mac.sign(app, {}, calls)
    first, verify = calls.tool("codesign")
    assert first == ["codesign", "--force", "--sign", "-", str(app)]
    assert verify == ["codesign", "--verify", "--deep", "--strict", str(app)]


def test_6_with_an_identity_every_binary_is_signed_first_with_the_hardened_runtime(
    tmp_path: Path,
) -> None:
    app = tmp_path / "ORSS.app"
    lib = app / "Contents" / "Resources" / "orss" / "python" / "lib"
    lib.mkdir(parents=True)
    (lib / "a.dylib").write_bytes(_macho(14, 0))
    (app / "Contents" / "Resources" / "top.so").write_bytes(_macho(14, 0))
    calls = _Calls()
    mac.sign(app, {"ORSS_SIGN_IDENTITY": "Developer ID Application: X"}, calls)
    *signed, verify = calls.tool("codesign")
    assert [c[-1] for c in signed] == [
        str(lib / "a.dylib"),
        str(app / "Contents" / "Resources" / "top.so"),
        str(app),
    ]
    for command in signed:
        assert command[command.index("--options") + 1] == "runtime"
        assert "--timestamp" in command
        assert command[command.index("--entitlements") + 1].endswith("entitlements.plist")
    assert "--verify" in verify


def test_6_the_image_is_notarised_only_with_an_identity_and_a_profile(tmp_path: Path) -> None:
    app = tmp_path / "ORSS.app"
    _licences(app / "Contents" / "Resources" / "orss")
    env = {"ORSS_SIGN_IDENTITY": "Developer ID Application: X", "ORSS_NOTARY_PROFILE": "p"}
    calls = _Calls()
    mac.make_image(app, tmp_path / "x.dmg", env, calls)
    submit, staple = calls.tool("xcrun")
    assert submit[1:3] == ["notarytool", "submit"]
    assert submit[submit.index("--keychain-profile") + 1] == "p"
    assert staple[1:3] == ["stapler", "staple"]
    unsigned = _Calls()
    mac.make_image(app, tmp_path / "y.dmg", {"ORSS_NOTARY_PROFILE": "p"}, unsigned)
    assert unsigned.tool("xcrun") == []


def test_6_the_entitlements_are_a_plist_that_keeps_library_validation_on() -> None:
    with (mac.PACKAGING / "entitlements.plist").open("rb") as stream:
        entitlements = plistlib.load(stream)
    assert set(entitlements) == {"com.apple.security.cs.allow-unsigned-executable-memory"}


def test_no_secret_of_signing_is_in_the_repository() -> None:
    """Criterion: identity and keychain profile come from the environment."""
    text = (_ROOT / "scripts" / "mac_app.py").read_text()
    assert 'environ.get("ORSS_SIGN_IDENTITY")' in text
    assert 'environ.get("ORSS_NOTARY_PROFILE")' in text
    for never in ("--password", "--apple-id", "APPLE_ID", "P12"):
        assert never not in text


# ----------------------------------------------- 6 and 7: smoke test, workflow, the pages


def test_7_release_yml_builds_the_image_and_smoke_tests_it() -> None:
    text = (_ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    assert "mise run release-folder" in text  # which builds the application on macOS
    assert "path: build/release/ORSS-macos-arm64.dmg*" in text
    assert "scripts/smoke_release.py download/ORSS-macos-arm64.dmg" in text
    assert "ORSS_SIGN_IDENTITY" not in text  # no certificate in the repository's workflow yet


def test_7_the_release_page_and_the_readme_say_how_to_open_the_unsigned_application() -> None:
    release = _load("t_release", _ROOT / "scripts" / "release.py")
    page = release.notes("0.1.0")
    readme = (_ROOT / "README.md").read_text(encoding="utf-8")
    for text in (page, readme):
        assert "not signed with an Apple Developer ID" in text
        assert "not notarised" in text
        assert "Open Anyway" in text
        assert "ORSS-macos-arm64.dmg" in text
    assert "## Opening ORSS on a Mac" in readme


def test_6_the_smoke_test_opens_an_image_and_checks_the_application() -> None:
    smoke = _load("t_smoke", _ROOT / "scripts" / "smoke_release.py")
    assert smoke.app_command(Path("A.app")) == [str(Path("A.app/Contents/MacOS/ORSS"))]
    profile = smoke.isolation_prefix("darwin")[2]
    for tool in ("/usr/bin/python3", "/usr/bin/git", "/usr/bin/xcrun", "/Library/Developer"):
        assert tool in profile


@macos
def test_2_processes_are_found_by_their_path_also_inside_the_sandbox(tmp_path: Path) -> None:
    folder = tmp_path / "smoke tést (folder)" / "ORSS.app"
    folder.mkdir(parents=True)
    script = folder / "wait.py"
    script.write_text("import time; print(flush=True); time.sleep(60)")
    child = subprocess.Popen([sys.executable, str(script)], stdout=subprocess.PIPE)
    try:
        assert child.stdout is not None
        child.stdout.readline()
        smoke = _load("t_smoke_p", _ROOT / "scripts" / "smoke_release.py")
        (line,) = smoke.processes_of(folder)
        assert line.split()[0] == str(child.pid)
        code = (
            "import sys; sys.path.insert(0, sys.argv[1]); import smoke_release as s;"
            "from pathlib import Path; print(len(s.processes_of(Path(sys.argv[2]))))"
        )
        words = [sys.executable, "-c", code, str(_ROOT / "scripts"), str(folder)]
        done = subprocess.run(
            [*smoke.isolation_prefix("darwin"), *words],
            capture_output=True,
            text=True,
            check=True,
            timeout=60,
        )
        assert done.stdout.strip() == "1"
        assert smoke.processes_of(folder.parent / "other") == []
    finally:
        child.kill()
        child.communicate()


@macos
def test_6_a_copy_of_the_read_only_application_can_be_broken(tmp_path: Path) -> None:
    smoke = _load("t_smoke_c", _ROOT / "scripts" / "smoke_release.py")
    app = tmp_path / "ORSS.app"
    (app / "Contents" / "Resources").mkdir(parents=True)
    (app / "Contents" / "Resources" / "launch.py").write_text("x")
    smoke.set_writable(app, False)
    try:
        copy = tmp_path / "broken" / "ORSS.app"
        smoke.copy_to_break(app, copy)
        (copy / "Contents" / "Resources" / "launch.py").unlink()
    finally:
        smoke.set_writable(app, True)


# ---------------------------------------------------- review: M1, the start inside the image

smoke = _load("t_smoke_r", _ROOT / "scripts" / "smoke_release.py")

posix = pytest.mark.skipif(sys.platform == "win32", reason="the application is of macOS")


def _image_environment(tmp_path: Path) -> dict[str, str]:
    return {"HOME": str(tmp_path)}


def test_m1_the_first_start_from_the_image_must_answer_within_a_minute(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    limits: list[float] = []
    says = ["Move ORSS to your Applications folder first"]

    def start(app: Path, env: dict[str, str], cwd: Path, timeout: float = 0.0) -> None:
        limits.append(timeout)
        Path(env["ORSS_APP_DIALOG_FILE"]).write_text(says[0])

    monkeypatch.setattr(smoke, "start_application", start)
    monkeypatch.setattr(smoke, "wait_until_gone", lambda path: None)
    smoke.check_image_start(tmp_path / "mount", _image_environment(tmp_path), tmp_path)
    assert limits == [smoke.IMAGE_START_LIMIT_S] == [60.0]
    says[0] = "something else"
    with pytest.raises(smoke.SmokeError, match="did not say to move it"):
        smoke.check_image_start(tmp_path / "mount", _image_environment(tmp_path), tmp_path)


def test_m1_a_start_that_is_too_slow_is_not_taken_for_an_expected_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def run(*args: Any, **more: Any) -> str:
        raise smoke.SmokeTimeoutError("not done after 60 s")

    monkeypatch.setattr(smoke, "run", run)
    with pytest.raises(smoke.SmokeTimeoutError):
        smoke.start_application(tmp_path, {}, tmp_path, 60)


def _smoke_with_stubs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, fail_at: str = ""
) -> list[str]:
    """Run ``smoke.smoke`` on a disk image with every step replaced; the steps in order."""
    steps: list[str] = []

    def step(name: str, result: Any = None) -> Any:
        def call(*args: Any, **more: Any) -> Any:
            steps.append(name)
            if name == fail_at:
                raise smoke.SmokeError(name)
            return result

        monkeypatch.setattr(smoke, name, call)

    app = tmp_path / "work" / "ORSS.app"
    folder = app / "Contents" / "Resources" / "orss"
    folder.mkdir(parents=True)
    (folder / "COMMIT.txt").write_text("c")
    step("verify_archive")
    step("unpack_image", app)
    step("check_notices")
    step("check_image_start")
    step("probe_network")
    step("simulate", {})
    step("compare", [])
    step("use_studio")
    step("check_app")
    step("verify_signature")
    step("detach")
    step("set_writable")
    step("snapshot", {})
    step("run", "orss 1.0")
    step("interpreter", Path("python"))
    step("command_line", [])
    monkeypatch.setattr(smoke.os.path, "ismount", lambda path: True)
    reference = tmp_path / "reference.json"
    reference.write_text("{}")
    monkeypatch.setattr(smoke, "offsets", lambda found, expected: [])
    smoke.smoke(
        tmp_path / "x.dmg",
        tmp_path / "work",
        expect_version="1.0",
        block=True,
        reference=reference,
    )
    return steps


def test_m1_m3_the_smoke_test_starts_from_the_image_before_anything_else_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(smoke.sys, "platform", "darwin")
    steps = _smoke_with_stubs(tmp_path, monkeypatch)
    first = steps.index("check_image_start")
    assert first < min(steps.index(n) for n in ("probe_network", "run", "simulate", "check_app"))
    assert steps[-1] == "detach"


@pytest.mark.parametrize("fail_at", ["unpack_image", "check_notices"])
def test_l4_a_failure_right_after_mounting_still_detaches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fail_at: str
) -> None:
    seen: list[str] = []
    monkeypatch.setattr(smoke, "say", lambda text: None)
    with pytest.raises(smoke.SmokeError, match=fail_at):
        _smoke_with_stubs(tmp_path, monkeypatch, fail_at=fail_at)
    monkeypatch.setattr(smoke, "detach", lambda mount: seen.append("detach"))
    with pytest.raises(smoke.SmokeError):
        smoke.smoke(tmp_path / "x.dmg", tmp_path / "work", expect_version="1.0", block=False)
    assert seen == ["detach"]


# ------------------------------------------------ review: M2, another version is running

# A made-up older server: it holds the lock and record of a workspace as `orss studio` does,
# proves itself, lists as many jobs as it is told (none: it fails) and quits when asked.
_OLD_SERVER = """
import json, sys, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
from orss.services.studio import Instance, Record, StudioSession

workspace, version, jobs, log = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), Path(sys.argv[4])
instance = Instance(workspace)
claim = instance.claim()

class Handler(BaseHTTPRequestHandler):
    def answer(self, status, body):
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        url = urlsplit(self.path)
        if url.path.endswith("/hello"):
            self.answer(200, {"proof": session.proof(parse_qs(url.query)["nonce"][0])})
        elif jobs < 0:
            self.answer(500, {})
        else:
            self.answer(200, {"jobs": [{}] * jobs})

    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        log.write_text(body.decode())
        self.answer(200, {"quit": True, "running_jobs": jobs})
        threading.Thread(target=server.shutdown).start()

    def log_message(self, *args):
        pass

server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
record = Record(server.server_port, "t" * 30, version)
session = StudioSession(record)
instance.write(record)
print("ready", flush=True)
server.serve_forever()
instance.forget()
claim.release()
"""


class _Old:
    """The made-up older server, with a home of its own."""

    def __init__(self, tmp_path: Path, version: str, jobs: int) -> None:
        self.home = tmp_path / "home"
        self.home.mkdir()
        self.workspace = tmp_path / "workspace"
        self.log = tmp_path / "quit.json"
        self.dialog = tmp_path / "dialog"
        dropped = ("XDG_DATA_HOME", "XDG_STATE_HOME", "XDG_CACHE_HOME", "ORSS_WORKSPACE")
        self.environ = {k: v for k, v in os.environ.items() if k not in dropped}
        self.environ |= {
            "HOME": str(self.home),
            "ORSS_APP_DIALOG_FILE": str(self.dialog),
            "ORSS_APP_NO_BROWSER": "1",
        }
        words = [str(self.workspace), version, str(jobs), str(self.log)]
        self.process = subprocess.Popen(
            [sys.executable, "-c", _OLD_SERVER, *words],
            env=self.environ,
            stdout=subprocess.PIPE,
            text=True,
        )
        assert self.process.stdout is not None
        assert self.process.stdout.readline() == "ready\n"

    def open_application(self, answer: str) -> tuple[int, list[str]]:
        """A double-click on the new application, with ``answer`` as the button pressed."""
        environ = {**self.environ, "ORSS_APP_ANSWER": answer}
        words = ["studio", "--replace-question", "--no-browser", "--port", "0"]
        words += ["--workspace", str(self.workspace)]
        told: list[str] = []
        status = launch.start(
            [sys.executable, "-u", "-c", launch.CODE, *words],
            environ,
            self.home,
            told.append,
            lambda sentence: launch.choose(sentence, environ),
            limit_s=120,
        )
        return status, told

    def said(self) -> str:
        return self.dialog.read_text() if self.dialog.is_file() else ""

    def stop(self) -> None:
        for child in launch._LEFT:
            child.kill()
            child.wait(timeout=30)
        launch._LEFT.clear()
        self.process.kill()
        self.process.communicate(timeout=30)


@pytest.fixture
def old_server(tmp_path: Path) -> Any:
    made: list[_Old] = []

    def make(version: str = "0.0.1", jobs: int = 0) -> _Old:
        made.append(_Old(tmp_path, version, jobs))
        return made[-1]

    yield make
    for old in made:
        old.stop()


@posix
@pytest.mark.parametrize(
    ("jobs", "work"),
    [
        (0, ""),
        (1, "Work is running in it (1 job) and will stop."),
        (2, "Work is running in it (2 jobs) and will stop."),
        (-1, "Any work still running in it will stop."),
    ],
)
def test_m2_the_question_says_both_versions_and_whether_work_will_stop(
    old_server: Any, jobs: int, work: str
) -> None:
    old = old_server(jobs=jobs)
    assert old.open_application("Cancel") == (0, [])
    said = old.said()
    assert f"ORSS 0.0.1 is still running; you opened ORSS {orss.__version__}." in said
    assert work in said
    assert ("stop" in said) is bool(work)
    # Cancel: the old one goes on, was not asked to quit, and nothing was started or opened.
    assert old.process.poll() is None
    assert not old.log.exists()
    (log,) = _logs(old.home)
    assert launch.ADDRESS not in log.read_text()


@posix
def test_m2_quit_the_old_one_stops_it_and_opens_this_one(old_server: Any) -> None:
    old = old_server(jobs=2)
    assert old.open_application("Quit the old one") == (0, [])
    assert json.loads(old.log.read_text()) == {"jobs": "stop"}
    assert old.process.wait(timeout=30) == 0
    (log,) = _logs(old.home)
    assert launch.ADDRESS in log.read_text()  # this one serves
    (child,) = launch._LEFT
    assert child.poll() is None


@posix
def test_m2_the_same_version_is_opened_without_a_question(old_server: Any) -> None:
    old = old_server(version=orss.__version__)
    assert old.open_application("Cancel") == (0, [])
    assert old.said() == ""
    assert old.process.poll() is None
    assert not old.log.exists()


@posix
def test_m2_the_time_the_dialog_is_open_does_not_count(tmp_path: Path) -> None:
    code = (
        "import sys, time\n"
        f"print('{launch.QUESTION}q', flush=True)\n"
        "assert sys.stdin.readline() == 'yes\\n'\n"
        f"print('{launch.OPENED}', flush=True)\n"
    )
    asked: list[str] = []

    def ask(sentence: str) -> bool:
        asked.append(sentence)
        time.sleep(1.5)
        return True

    told: list[str] = []
    status = launch.start(_python(code), dict(os.environ), tmp_path, told.append, ask, limit_s=1.2)
    assert (status, told, asked) == (0, [], ["q"])


@posix
def test_m2_a_question_half_written_is_not_asked_yet(tmp_path: Path) -> None:
    code = (
        "import sys, time\n"
        f"print('{launch.QUESTION}the first', end='', flush=True)\n"
        "time.sleep(0.8)\n"
        "print(' and the rest', flush=True)\n"
        "sys.stdin.readline()\n"
    )
    asked: list[str] = []
    told: list[str] = []
    launch.start(
        _python(code), dict(os.environ), tmp_path, told.append, lambda q: bool(asked.append(q))
    )
    assert asked == ["the first and the rest"]


def test_m2_the_dialog_has_two_buttons_and_only_quit_replaces(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[list[str]] = []
    answers = [(0, "Quit the old one\n"), (0, "Cancel\n"), (1, "")]

    def run(words: list[str], **more: Any) -> Any:
        calls.append(words)
        status, out = answers[len(calls) - 1]
        return subprocess.CompletedProcess(words, status, out, "")

    monkeypatch.setattr(launch.subprocess, "run", run)
    assert [launch.choose("a $(b)", {}) for _ in answers] == [True, False, False]
    assert calls[0][0] == "/usr/bin/osascript"
    assert calls[0][-1] == "a $(b)"
    assert calls[0][-2] != "-e"  # an argument of the program, not a line of it
    program = " ".join(calls[0][:-1])
    assert 'buttons {"Cancel", "Quit the old one"} default button "Cancel"' in program


def test_m2_the_question_of_the_command_line_is_the_one_the_application_reads() -> None:
    from orss.cli import main as cli

    assert cli._APPLICATION_QUESTION == launch.QUESTION


@pytest.mark.parametrize("quits", [True, False])
def test_m2_one_that_cannot_be_told_to_quit_may_have_ended_meanwhile(
    monkeypatch: pytest.MonkeyPatch, quits: bool
) -> None:
    record, claim = object(), object()
    found = [record, claim] if quits else [claim]

    class Instance:
        def claim(self, **more: Any) -> Any:
            return found.pop(0)

    monkeypatch.setattr(studio_api, "quit_running", lambda record, **more: quits)
    assert studio_api._take_over(Instance(), record, "stop", print) is claim  # type: ignore[arg-type]


def test_m2_one_that_does_not_quit_is_told(monkeypatch: pytest.MonkeyPatch) -> None:
    record = Record(1, "t", "0.0.1")

    class Instance:
        def claim(self, **more: Any) -> Any:
            return record

    monkeypatch.setattr(studio_api, "quit_running", lambda record, **more: True)
    monkeypatch.setattr(studio_api, "running_jobs_of", lambda record: 0)
    monkeypatch.setattr(studio_api, "_QUIT_S", 0.0)
    with pytest.raises(StudioError, match=r"ORSS 0\.0\.1 did not quit"):
        studio_api._replace(
            Instance(),
            record,
            say=print,
            ask=None,
            confirm=lambda q: True,  # type: ignore[arg-type]
        )


# ------------------------------------------------------------- review: M3, what a start does


def test_m3_every_variable_that_changes_which_python_runs_is_dropped() -> None:
    dropped = [
        "PYTHONPATH",
        "PYTHONHOME",
        "PYTHONPLATLIBDIR",
        "PYTHONUSERBASE",
        "PYTHONEXECUTABLE",
        "PYTHONSTARTUP",
        "PYTHONPYCACHEPREFIX",
        "PYTHONWARNINGS",
        "PYTHONBREAKPOINT",
    ]
    env = launch.clean_environment({**dict.fromkeys(dropped, "x"), "HOME": "/h"})
    assert env == {"HOME": "/h", "PYTHONNOUSERSITE": "1", "PYTHONDONTWRITEBYTECODE": "1"}


def _main(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, moved: bool
) -> tuple[int, list[Any], list[Path], Path]:
    app = tmp_path / "ORSS.app"
    resources = app / "Contents" / "Resources"
    resources.mkdir(parents=True)
    checked: list[Path] = []
    calls: list[Any] = []
    monkeypatch.setattr(launch, "__file__", str(resources / "launch.py"))
    monkeypatch.setattr(launch, "must_move", lambda path: bool(checked.append(path)) or moved)
    monkeypatch.setattr(launch, "show", lambda sentence: calls.append(("show", sentence)))

    def start(*args: Any, **more: Any) -> int:
        calls.append(("start", args, more))
        return 0

    monkeypatch.setattr(launch, "start", start)
    monkeypatch.delenv("ORSS_APP_NO_BROWSER", raising=False)
    return launch.main([]), calls, checked, resources.resolve()


def test_m3_a_double_click_starts_the_studio_and_nothing_else(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    defaults = launch.start.__kwdefaults__  # before it is replaced
    status, calls, checked, resources = _main(tmp_path, monkeypatch, moved=False)
    assert checked == [resources.parents[1]]
    python = str(resources / "orss" / "python" / "bin" / "python3")
    command = [python, "-I", "-B", "-u", "-c", launch.CODE, "studio", "--replace-question"]
    ((what, args, more),) = calls
    assert (what, status, more) == ("start", 0, {})
    assert args == (command, os.environ, Path.home(), launch.show, launch.choose)
    assert launch.LIMIT_S >= 120  # a first start on a slow machine
    assert defaults == {"limit_s": launch.LIMIT_S}


def test_m3_from_a_place_it_cannot_stay_it_only_asks_to_be_moved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    status, calls, _, _ = _main(tmp_path, monkeypatch, moved=True)
    assert (status, calls) == (launch.TOLD, [("show", launch.MOVE)])


@posix
def test_m3_the_log_is_for_the_user_only_and_old_ones_go(tmp_path: Path) -> None:
    folder = tmp_path / "Library" / "Logs" / "ORSS"
    folder.mkdir(parents=True)
    for number in range(launch.KEPT_LOGS + 5):
        (folder / f"app-20000101-000000-{number:09d}-1.log").write_text("old")
    assert _start(tmp_path, "print('x')") == (0, [])
    logs = _logs(tmp_path)
    assert len(logs) == launch.KEPT_LOGS == 10
    assert logs[-1].read_text() == "x\n"  # the newest is this start's, and it was kept
    assert logs[0].name == "app-20000101-000000-000000006-1.log"
    assert stat.S_IMODE(logs[-1].stat().st_mode) == 0o600


def test_m3_the_stub_names_the_dialog_program_of_macos() -> None:
    assert '"/usr/bin/osascript",' in (mac.PACKAGING / "stub.c").read_text()


@macos
def test_m3_the_compiled_stub_names_a_dialog_program_that_exists(tmp_path: Path) -> None:
    mac.compile_stub(tmp_path / "ORSS", "14.0")
    assert b"/usr/bin/osascript\0" in (tmp_path / "ORSS").read_bytes()
    assert os.access("/usr/bin/osascript", os.X_OK)


def test_m3_the_description_names_the_program_the_icon_and_the_identifier(
    tmp_path: Path,
) -> None:
    app = mac.make_app(
        _with_binary(tmp_path), tmp_path, version="1.0", deployment="14.0", call=_Calls()
    )
    with (app / "Contents" / "Info.plist").open("rb") as stream:
        info = plistlib.load(stream)
    assert info["CFBundleIdentifier"] == "io.github.null-jones.orss"
    assert (app / "Contents" / "MacOS" / info["CFBundleExecutable"]).is_file()
    assert (app / "Contents" / "Resources" / f"{info['CFBundleIconFile']}.icns").is_file()
    assert info["CFBundlePackageType"] == "APPL"


def _with_binary(tmp_path: Path) -> Path:
    folder = _folder(tmp_path)
    (folder / "a.so").write_bytes(_macho(14, 0))
    return folder


def test_m3_the_image_is_made_of_the_signed_application(tmp_path: Path) -> None:
    calls = _Calls()
    mac.package(
        _with_binary(tmp_path),
        tmp_path / "out",
        tmp_path / "out" / "x.dmg",
        version="1.0",
        deployment="14.0",
        environ={},
        call=calls,
    )
    names = [
        command[0] + (" --verify" if "--verify" in command else "") for command in calls.commands
    ]
    assert names.index("codesign --verify") < names.index("hdiutil")
    assert max(i for i, n in enumerate(names) if n.startswith("codesign")) < names.index("hdiutil")


def _build_with_stubs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, fails: str = ""
) -> list[Path]:
    """``build.build`` for macOS with every step replaced; what was searched for private
    paths."""
    searched: list[Path] = []

    class AppError(Exception):
        pass

    def package(folder: Path, out: Path, target: Path, **more: Any) -> Path:
        if fails:
            raise AppError(fails)
        target.write_text("image")
        return out / "ORSS.app"

    tools = {
        "mac_app": SimpleNamespace(AppError=AppError, package=package),
        "release": SimpleNamespace(code_version=lambda: "1.0"),
    }

    def fetch_interpreter(target: Any, cache: Path) -> Path:
        archive = tmp_path / "python.tar"
        tarfile.open(archive, "w").close()
        return archive

    def build_wheels(target: Any, wheels: Path, env: Any) -> list[Path]:
        wheels.mkdir(parents=True)
        return []

    unused = (
        "claim_output",
        "install",
        "scrub_sboms",
        "add_data",
        "check_forbidden",
        "write_notices",
        "record_commit",
        "rewrite_records",
        "compile_bytecode",
        "write_launchers",
        "check_size",
    )
    for name in unused:
        monkeypatch.setattr(build, name, lambda *args, **more: None)
    monkeypatch.setattr(build, "target_for", lambda *args: build.TARGETS["macos-arm64"])
    monkeypatch.setattr(build, "gather_data", lambda *args: {})
    monkeypatch.setattr(build, "trim", lambda folder: [])
    monkeypatch.setattr(build, "package_sizes", lambda folder: [])
    monkeypatch.setattr(build, "tree_size", lambda folder: 1)
    monkeypatch.setattr(build, "fetch_interpreter", fetch_interpreter)
    monkeypatch.setattr(build, "build_wheels", build_wheels)
    monkeypatch.setattr(build, "_script", tools.__getitem__)
    monkeypatch.setattr(build, "check_private_paths", lambda folder, *args: searched.append(folder))
    (tmp_path / "out").mkdir()
    build.build(tmp_path / "out", tmp_path, archive=True, environ={"SOURCE_DATE_EPOCH": "1"})
    return searched


def test_m3_the_application_is_searched_for_private_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path.resolve() / "out"
    assert _build_with_stubs(tmp_path, monkeypatch) == [out / "orss", out / "ORSS.app"]


def test_l5_an_application_that_cannot_be_made_is_a_sentence_of_the_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(build.ReleaseError, match="a binary needs more"):
        _build_with_stubs(tmp_path, monkeypatch, fails="a binary needs more")


def _check_app_with_stubs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    steps: list[str] = []
    app = tmp_path / "ORSS.app"
    (app / "Contents").mkdir(parents=True)
    with (app / "Contents" / "Info.plist").open("wb") as stream:
        plistlib.dump(mac.info_plist("1.0", (14, 0)), stream)

    def copy_to_break(source: Path, copy: Path) -> None:
        for part in ("Contents/Resources/launch.py", "Contents/Resources/orss/python/bin/python3"):
            (copy / part).parent.mkdir(parents=True, exist_ok=True)
            (copy / part).write_text("x")

    def start_application(copy: Path, env: dict[str, str], cwd: Path, *more: Any) -> None:
        log = "Library/Logs/ORSS/app-1.log"
        Path(env["ORSS_APP_DIALOG_FILE"]).write_text(f"missing or damaged, could not start, {log}")

    monkeypatch.setattr(smoke, "verify_signature", lambda app: None)
    monkeypatch.setattr(
        smoke.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 3, "", "rejected")
    )
    monkeypatch.setattr(smoke, "run", lambda what, *a, **k: steps.append(what) or "")
    monkeypatch.setattr(smoke, "processes_of", lambda path: ["1 x"])
    monkeypatch.setattr(smoke, "last_address", lambda logs: "http://127.0.0.1:1/?token=t")
    monkeypatch.setattr(smoke, "visit", lambda address: (address, {}))
    monkeypatch.setattr(smoke, "quit_studio", lambda *a: steps.append("quit"))
    monkeypatch.setattr(smoke, "wait_until_gone", lambda path: steps.append(f"gone {path.name}"))
    monkeypatch.setattr(smoke, "copy_to_break", copy_to_break)
    monkeypatch.setattr(smoke, "set_writable", lambda *a: None)
    monkeypatch.setattr(smoke, "start_application", start_application)
    smoke.check_app(app, {"HOME": str(tmp_path)}, tmp_path, "1.0")
    return steps


def test_m3_the_smoke_test_checks_that_nothing_runs_after_quit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    steps = _check_app_with_stubs(tmp_path, monkeypatch)
    assert steps[steps.index("quit") + 1] == "gone ORSS.app"


@posix
def test_m3_a_process_left_after_quit_fails_the_smoke_test(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        monkeypatch.setattr(smoke, "processes_of", lambda path: [f"{child.pid} left"])
        with pytest.raises(smoke.SmokeError, match="still running after Quit"):
            smoke.wait_until_gone(tmp_path, limit_s=0.1)
        assert child.wait(timeout=30) != 0  # and it was ended
    finally:
        child.kill()
        child.wait(timeout=30)


# ------------------------------------------------------------- review: M4 and R1, the words


def _plain(text: str) -> str:
    return " ".join(text.replace("*", "").split())


def test_m4_every_page_says_how_to_open_it_in_apples_words() -> None:
    release = _load("t_release_w", _ROOT / "scripts" / "release.py")
    guide = (_ROOT / "docs" / "guides" / "mac-app.md").read_text(encoding="utf-8")
    readme = (_ROOT / "README.md").read_text(encoding="utf-8")
    for text in (mac._READ_ME, release.notes("0.1.0"), guide, readme):
        said = _plain(text)
        for words in ("Done", "Move to Trash", "about an hour", "password", "Open Anyway"):
            assert words in said, words
        assert "administrator" in said
        assert "not tried" in said
    assert "guides/mac-app.md" in readme


def test_r1_the_message_has_a_way_out_for_one_who_already_moved_it() -> None:
    assert (
        "If it is already there, move it to the Desktop and back with Finder, then open it "
        "again." in launch.MOVE
    )


def test_r1_the_release_checklist_has_the_test_by_hand() -> None:
    text = _plain((_ROOT / "docs" / "development" / "releases.md").read_text(encoding="utf-8"))
    part = text.partition("## Before a release is published")[2].partition(" ## ")[0]
    for words in ("macOS 14, 15 and 26", "browser", "README", "preview", "Restart", "again"):
        assert words in part, words


# ------------------------------------------------------------------ review: L1 to L3, L6


@macos
@pytest.mark.parametrize(
    ("code", "sentence"),
    [
        ("os.kill(os.getpid(), signal.SIGTERM)", ""),
        ("os.kill(os.getpid(), signal.SIGINT)", ""),
        ("os.kill(os.getpid(), signal.SIGKILL)", ""),
        ("os.kill(os.getpid(), signal.SIGSEGV)", "stopped with an error"),
        ("raise RuntimeError('x')", "stopped with an error"),
    ],
)
def test_l1_the_stub_knows_an_end_on_purpose_from_a_fault(
    tmp_path: Path, code: str, sentence: str
) -> None:
    contents = tmp_path / "ORSS.app" / "Contents"
    mac.compile_stub(contents / "MacOS" / "ORSS", "14.0")
    python = contents / "Resources" / "orss" / "python" / "bin"
    python.mkdir(parents=True)
    (python / "python3").symlink_to(sys.executable)
    script = f"import os, signal\nsignal.signal(signal.SIGINT, signal.SIG_DFL)\n{code}\n"
    (contents / "Resources" / "launch.py").write_text(script)
    told = tmp_path / "dialog"
    done = subprocess.run(
        [str(contents / "MacOS" / "ORSS")],
        env={**os.environ, "ORSS_APP_DIALOG_FILE": str(told)},
        check=False,
        timeout=STUB_LIMIT_S,
        capture_output=True,
    )
    assert done.returncode == 1
    said = told.read_text() if told.exists() else ""
    assert (sentence in said) if sentence else (said == "")
    assert "missing or damaged" not in said


def test_l1_a_fault_of_the_script_is_kept_where_the_sentence_points(tmp_path: Path) -> None:
    try:
        raise RuntimeError("the fault")
    except RuntimeError as error:
        launch.report(error, tmp_path)
    log = tmp_path / "Library" / "Logs" / "ORSS" / "error.log"
    assert "RuntimeError: the fault" in log.read_text()


@posix
def test_l2_a_second_start_does_not_take_the_first_ones_lines_for_its_own(
    tmp_path: Path,
) -> None:
    opened = tmp_path / "opened"
    second = (
        "import pathlib, sys, time\n"
        f"while not pathlib.Path({str(opened)!r}).exists(): time.sleep(0.02)\n"
        "print('error: the second one failed'); sys.exit(1)\n"
    )
    first = (
        "import pathlib\n"
        f"print('{launch.OPENED}', flush=True)\n"
        f"pathlib.Path({str(opened)!r}).touch()\n"
    )
    result: list[tuple[int, list[str]]] = []
    thread = threading.Thread(target=lambda: result.append(_start(tmp_path, second)))
    thread.start()
    deadline = time.monotonic() + 30
    while not _logs(tmp_path) and time.monotonic() < deadline:
        time.sleep(0.02)
    assert _start(tmp_path, first) == (0, [])
    thread.join(timeout=60)
    ((status, (said,)),) = result
    assert status == launch.TOLD
    assert "the second one failed" in said


@posix
def test_l3_an_address_half_written_is_not_told_cut_off(tmp_path: Path) -> None:
    code = (
        "import sys, time\n"
        f"print('{launch.ADDRESS}', flush=True)\n"
        "sys.stdout.write('  http://127.0'); sys.stdout.flush()\n"
        "time.sleep(0.8)\n"
        "print('.0.1:8/?token=t', flush=True)\n"
    )
    status, (said,) = _start(tmp_path, code, {"ORSS_APP_NO_BROWSER": ""})
    assert status == launch.TOLD
    assert said.endswith("http://127.0.0.1:8/?token=t")


@pytest.mark.parametrize("adhoc", [True, False])
def test_l6_a_signed_image_needs_no_read_me(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, adhoc: bool
) -> None:
    def run(what: str, command: list[str], env: Any, cwd: Path) -> str:
        if command[0] == "hdiutil":
            mount = tmp_path / "mount"
            _licences(mount / "Licences")
            (mount / "Applications").symlink_to("/Applications")
        return ""

    monkeypatch.setattr(smoke, "run", run)
    monkeypatch.setattr(smoke, "check_links", lambda app: None)
    monkeypatch.setattr(smoke, "unsigned", lambda app: adhoc)
    args = (tmp_path / "x.dmg", tmp_path / "copy", tmp_path / "mount")
    if adhoc:
        with pytest.raises(smoke.SmokeError, match="says nothing about it"):
            smoke.unpack_image(*args)
    else:
        assert smoke.unpack_image(*args) == tmp_path / "copy" / "ORSS.app"


def test_l6_what_says_nobody_signed_it(monkeypatch: pytest.MonkeyPatch) -> None:
    said = [(0, "Signature=adhoc\n"), (0, "Authority=Developer ID\n"), (1, "not signed")]
    for (status, text), expected in zip(said, [True, False, True], strict=True):
        done = subprocess.CompletedProcess([], status, "", text)
        monkeypatch.setattr(smoke.subprocess, "run", lambda *a, done=done, **k: done)
        assert smoke.unsigned(Path("A.app")) is expected


def test_l6_the_release_page_of_a_signed_application_does_not_say_it_is_unsigned(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    release = _load("t_release_s", _ROOT / "scripts" / "release.py")
    signed = release.notes("0.1.0", mac_signed=True)
    assert "Open Anyway" not in signed
    assert "not signed with an Apple" not in signed
    assert "The Linux and Windows downloads are not signed" in signed
    alone = release.notes("0.1.0", mac_signed=True, windows=False)
    assert "The Linux download is not signed" in alone
    assert "The downloads are not signed" in release.notes("0.1.0")
    seen: dict[str, Any] = {}
    monkeypatch.setattr(release, "assemble", lambda *a, **k: None)
    monkeypatch.setattr(release, "notes", lambda *a, **more: seen.update(more) or "t")
    notes = tmp_path / "notes.md"
    assert release.main(["assemble", str(tmp_path), "--notes", str(notes), "--mac-signed"]) == 0
    assert seen["mac_signed"] is True
