"""WP-2.14g: ORSS.app and its disk image (scripts/mac_app.py, packaging/macos/).

The criteria are those of the work package: 1 the application and the image, 2 a double-click,
3 where it runs, 4 what is said when it cannot start, 5 icon and description, 6 signature and
smoke test. What needs a built download is in the smoke test (scripts/smoke_release.py).
"""

import importlib.util
import os
import plistlib
import shutil
import struct
import subprocess
import sys
import zlib
from pathlib import Path
from typing import Any

import pytest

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


# ------------------------------------------------------- 1: the application and the image


def _folder(tmp_path: Path) -> Path:
    folder = tmp_path / "folder"
    (folder / "python" / "bin").mkdir(parents=True)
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


def test_1_the_download_of_macos_is_an_image_within_the_limit_of_150_mb() -> None:
    target = build.TARGETS["macos-arm64"]
    assert target.archive_name == "ORSS-macos-arm64.dmg"
    assert (target.app, target.archive_limit_mb) == (True, 150)
    assert [t.archive_name for t in build.TARGETS.values() if not t.app] == [
        "ORSS-linux-x64.tar.gz",
        "ORSS-windows-x64.zip",
    ]


def test_1_the_image_holds_the_application_a_link_and_what_to_do_unsigned(
    tmp_path: Path,
) -> None:
    app = tmp_path / "out" / "ORSS.app"
    app.mkdir(parents=True)
    seen: dict[str, Any] = {}

    class Image(_Calls):
        def __call__(self, command: Any) -> str:
            words = [str(w) for w in command]
            if words[0] == "hdiutil":
                staging = Path(words[words.index("-srcfolder") + 1])
                seen["names"] = sorted(p.name for p in staging.iterdir())
                seen["link"] = str((staging / "Applications").readlink())
                seen["readme"] = (staging / "Read me first.txt").read_text()
            return super().__call__(command)

    calls = Image()
    mac.make_image(app, tmp_path / "out" / "x.dmg", {}, calls)
    assert seen["names"] == ["Applications", "ORSS.app", "Read me first.txt"]
    assert seen["link"] == "/Applications"
    (create,) = calls.tool("hdiutil")
    assert create[create.index("-format") + 1] == mac.IMAGE_FORMAT == "ULMO"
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
    log = tmp_path / "Library" / "Logs" / "ORSS" / "app.log"
    assert str(log) in said
    assert log.is_file()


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
    assert not any(sentence in word for word in words[:-1])


# --------------------------------------------------------------------- 3: where it runs


class _Stat:
    def __init__(self, flag: int) -> None:
        self.f_flag = flag


@pytest.mark.skipif(sys.platform == "win32", reason="statvfs")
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
        timeout=60,
        capture_output=True,
    )
    assert done.returncode != 0
    assert "missing or damaged" in told.read_text()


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
    app.mkdir()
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
