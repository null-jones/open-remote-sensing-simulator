"""WP-2.14g: ``ORSS.app`` around the release folder, and the disk image of the macOS download.

The application is the folder of ``scripts/build_release.py`` under ``Contents/Resources/orss``,
with a small compiled executable (``packaging/macos/stub.c``), the start script
(``packaging/macos/launch.py``), the icon and ``Info.plist``. Nothing of the folder is in it
twice.

Signing: ``ORSS_SIGN_IDENTITY`` names a "Developer ID Application" identity of the keychain;
without it the application is signed ad hoc, which lets it run but proves nothing about who
made it. ``ORSS_NOTARY_PROFILE`` names a ``notarytool`` keychain profile; with both, the image
is notarised and stapled. No secret is in the repository. Only the standard library; macOS.
"""

from __future__ import annotations

import os
import plistlib
import re
import shutil
import struct
import subprocess
import zlib
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGING = ROOT / "packaging" / "macos"
ICON_SOURCE = ROOT / "docs" / "assets" / "brand" / "favicon.svg"
APP = "ORSS.app"
NAME = "ORSS"
BUNDLE_ID = "io.github.null-jones.orss"
#: LZFSE on an HFS+ volume. LZMA is 29 MB smaller, but the first start from such an image took
#: minutes (docs/development/releases.md, "The macOS application"). macOS 10.11 and later open it.
IMAGE_FORMAT = "ULFO"

Run = Callable[[Sequence[str]], str]


class AppError(Exception):
    """The application cannot be made."""


def run(command: Sequence[str]) -> str:
    done = subprocess.run(  # noqa: S603 - our own commands
        list(command), capture_output=True, encoding="utf-8", errors="replace", check=False
    )
    if done.returncode:
        raise AppError(f"{' '.join(command[:3])} failed:\n{done.stdout}{done.stderr}")
    return done.stdout


# ------------------------------------------------------------------ Mach-O

_THIN = 0xFEEDFACF  # 64 bit, little-endian
_FAT = 0xCAFEBABE  # universal, big-endian
_VERSION_MIN_MACOSX, _BUILD_VERSION = 0x24, 0x32


def _version(value: int) -> tuple[int, int]:
    return value >> 16, (value >> 8) & 0xFF


def _thin_minimum(data: bytes, offset: int) -> tuple[int, int] | None:
    if offset + 32 > len(data) or struct.unpack_from("<I", data, offset)[0] != _THIN:
        return None
    count = struct.unpack_from("<I", data, offset + 16)[0]
    at = offset + 32
    for _ in range(count):
        command, size = struct.unpack_from("<II", data, at)
        if command == _BUILD_VERSION:
            return _version(struct.unpack_from("<I", data, at + 12)[0])
        if command == _VERSION_MIN_MACOSX:
            return _version(struct.unpack_from("<I", data, at + 8)[0])
        at += max(size, 8)
    return None


def is_macho(path: Path) -> bool:
    with path.open("rb") as stream:
        head = stream.read(8)
    if len(head) < 8:
        return False
    if struct.unpack_from("<I", head)[0] == _THIN:
        return True
    # 0xCAFEBABE is also a Java class file, whose second word is its version, 45 or more
    return struct.unpack(">II", head)[0] == _FAT and struct.unpack(">II", head)[1] < 20


def minimum_macos(path: Path) -> tuple[int, int] | None:
    """The oldest macOS a Mach-O file says it runs on; ``None`` if it says nothing."""
    data = path.read_bytes()
    if len(data) >= 8 and struct.unpack_from(">I", data)[0] == _FAT:
        found = []
        for index in range(struct.unpack_from(">I", data, 4)[0]):
            offset = struct.unpack_from(">I", data, 8 + 20 * index + 8)[0]
            found.append(_thin_minimum(data, offset))
        return max((v for v in found if v), default=None)
    return _thin_minimum(data, 0)


def macho_files(folder: Path) -> Iterator[Path]:
    for directory, _, files in os.walk(folder):
        for name in sorted(files):
            path = Path(directory, name)
            if not path.is_symlink() and is_macho(path):
                yield path


def measured_minimum(folder: Path) -> tuple[int, int]:
    found = [v for path in macho_files(folder) if (v := minimum_macos(path))]
    if not found:
        raise AppError(f"no binary of {folder} says which macOS it needs")
    return max(found)


# ------------------------------------------------------------------ the icon

#: The icon is a rounded tile on a transparent square, as Apple draws its own: of 1024
#: points, the tile is 824 wide with corners of 185.
_CANVAS, _TILE, _CORNER = 1024, 824, 185
#: The mark's 16 units are set into this many, so that no square reaches a rounded corner.
_UNITS = 20.0

Rectangle = tuple[float, float, float, float]


def icon_source(svg: Path = ICON_SOURCE) -> tuple[str, list[tuple[str, list[Rectangle]]]]:
    """The tile's colour and, for each other colour, the squares of ``favicon.svg``."""
    text = svg.read_text(encoding="utf-8")
    tile = re.search(r'<rect [^>]*fill="(#[0-9a-fA-F]{6})"', text)
    paths = re.findall(r'<path fill="(#[0-9a-fA-F]{6})" d="([^"]+)"', text)
    if not tile or not paths:
        raise AppError(f"{svg} is not the mark on a tile that the icon is made of")
    drawn = []
    for colour, outline in paths:
        squares = re.findall(r"M([\d.]+) ([\d.]+)h([\d.]+)v([\d.]+)[Hh]-?[\d.]+z", outline)
        if len(squares) != outline.count("M"):
            raise AppError(f"{svg}: only squares are read, not {outline!r}")
        drawn.append((colour, [tuple(map(float, s)) for s in squares]))
    return tile.group(1), drawn  # type: ignore[return-value]


def _png(size: int, pixels: bytes) -> bytes:
    rows = b"".join(b"\0" + pixels[y * size * 4 : (y + 1) * size * 4] for y in range(size))

    def chunk(kind: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
        )

    head = struct.pack(">IIBBBBB", size, size, 8, 6, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", head)
        + chunk(b"IDAT", zlib.compress(rows, 9))
        + chunk(b"IEND", b"")
    )


def _covered(x: float, y: float, low: float, high: float, radius: float) -> float:
    """How much of the pixel at (x, y) the rounded square from ``low`` to ``high`` covers."""
    dx = max(low + radius - x, 0.0, x - (high - radius))
    dy = max(low + radius - y, 0.0, y - (high - radius))
    return min(max(radius - (dx * dx + dy * dy) ** 0.5 + 0.5, 0.0), 1.0)


def draw_icon(size: int, svg: Path = ICON_SOURCE) -> bytes:
    """The application's icon at ``size`` pixels, as a PNG: the mark of ``favicon.svg``."""
    background, drawn = icon_source(svg)
    scale = size / _CANVAS
    low, high = (_CANVAS - _TILE) / 2 * scale, (_CANVAS + _TILE) / 2 * scale
    unit = _TILE * scale / _UNITS
    start = low + (_UNITS - 16) / 2 * unit
    squares = [
        (start + x * unit, start + y * unit, start + (x + w) * unit, start + (y + h) * unit, c)
        for c, group in drawn
        for x, y, w, h in group
    ]

    def rgb(colour: str) -> bytes:
        return bytes.fromhex(colour[1:])

    pixels = bytearray(size * size * 4)
    base = rgb(background)
    for row in range(size):
        y = row + 0.5
        for column in range(size):
            x = column + 0.5
            alpha = _covered(x, y, low, high, _CORNER * scale)
            if not alpha:
                continue
            colour = [float(v) for v in base]
            for left, top, right, bottom, ink in squares:
                wide = min(right, column + 1) - max(left, column)
                tall = min(bottom, row + 1) - max(top, row)
                if wide > 0 and tall > 0:
                    share = wide * tall
                    colour = [a + (b - a) * share for a, b in zip(colour, rgb(ink), strict=True)]
            at = (row * size + column) * 4
            pixels[at : at + 4] = bytes([*(round(v) for v in colour), round(alpha * 255)])
    return _png(size, bytes(pixels))


def write_icon(target: Path, work: Path, call: Run = run) -> None:
    """``ORSS.icns``, by ``iconutil`` from the sizes Apple asks for."""
    iconset = work / "ORSS.iconset"
    shutil.rmtree(iconset, ignore_errors=True)
    iconset.mkdir(parents=True)
    drawn: dict[int, bytes] = {}
    for points in (16, 32, 128, 256, 512):
        for scale, suffix in ((1, ""), (2, "@2x")):
            size = points * scale
            drawn[size] = drawn.get(size) or draw_icon(size)
            (iconset / f"icon_{points}x{points}{suffix}.png").write_bytes(drawn[size])
    call(["iconutil", "--convert", "icns", "--output", str(target), str(iconset)])
    shutil.rmtree(iconset)


# ------------------------------------------------------------------ the bundle


def copyright_line(notice: Path = ROOT / "NOTICE") -> str:
    found = re.search(r"^Copyright .+$", notice.read_text(encoding="utf-8"), re.MULTILINE)
    if not found:
        raise AppError(f"{notice} has no copyright line")
    return found.group()


def info_plist(version: str, minimum: tuple[int, int]) -> dict[str, object]:
    release = re.match(r"\d+(\.\d+)*", version)
    if release is None:
        raise AppError(f"{version!r} is not a version")
    return {
        "CFBundleName": NAME,
        "CFBundleDisplayName": NAME,
        "CFBundleIdentifier": BUNDLE_ID,
        "CFBundleExecutable": NAME,
        "CFBundleIconFile": "ORSS",
        "CFBundlePackageType": "APPL",
        "CFBundleInfoDictionaryVersion": "6.0",
        "CFBundleShortVersionString": version,
        "CFBundleVersion": release.group(),
        "NSHumanReadableCopyright": copyright_line(),
        "LSMinimumSystemVersion": f"{minimum[0]}.{minimum[1]}",
        # no Dock icon: the application starts the Studio and ends; the browser is its window
        "LSUIElement": True,
        "LSArchitecturePriority": ["arm64"],
        "LSRequiresNativeExecution": True,
        "NSHighResolutionCapable": True,
    }


def compile_stub(target: Path, deployment: str, call: Run = run) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    call(
        [
            "clang",
            "-arch",
            "arm64",
            f"-mmacosx-version-min={deployment}",
            "-Os",
            "-Wall",
            "-Werror",
            "-o",
            str(target),
            str(PACKAGING / "stub.c"),
        ]
    )


def make_app(folder: Path, out: Path, *, version: str, deployment: str, call: Run = run) -> Path:
    """``out/ORSS.app`` with ``folder`` (the release folder) inside, not yet signed."""
    app = out / APP
    shutil.rmtree(app, ignore_errors=True)
    resources = app / "Contents" / "Resources"
    resources.mkdir(parents=True)
    # -c: a clone on APFS, no second copy of the blocks while both exist
    call(["cp", "-Rc", str(folder), str(resources / "orss")])
    shutil.copyfile(PACKAGING / "launch.py", resources / "launch.py")
    compile_stub(app / "Contents" / "MacOS" / NAME, deployment, call)
    write_icon(resources / "ORSS.icns", out, call)
    minimum = measured_minimum(app)
    stated = tuple(int(part) for part in deployment.split("."))
    if minimum > stated[:2]:
        raise AppError(
            f"a binary needs macOS {minimum[0]}.{minimum[1]}; the pages say {deployment}"
        )
    with (app / "Contents" / "Info.plist").open("wb") as stream:
        plistlib.dump(info_plist(version, minimum), stream)
    return app


# ------------------------------------------------------------------ signing and the image


def identity(environ: Mapping[str, str]) -> str:
    return environ.get("ORSS_SIGN_IDENTITY") or "-"


def sign(app: Path, environ: Mapping[str, str], call: Run = run) -> None:
    """Ad hoc without an identity. With one, every binary is signed with it first (deepest
    first), then the application, with the hardened runtime that notarisation asks for."""
    who = identity(environ)
    command = ["codesign", "--force", "--sign", who]
    if who != "-":
        command += [
            "--timestamp",
            "--options",
            "runtime",
            "--entitlements",
            str(PACKAGING / "entitlements.plist"),
        ]
        inner = sorted(macho_files(app / "Contents" / "Resources"), key=lambda p: -len(p.parts))
        for path in inner:
            call([*command, str(path)])
    call([*command, str(app)])
    call(["codesign", "--verify", "--deep", "--strict", str(app)])


#: Copied from the folder inside the application to the image, where they can be read.
LICENCE_FILES = ("LICENSE", "NOTICE", "THIRD-PARTY-NOTICES.txt")
LICENCES = "Licences"

_READ_ME = """ORSS is not signed with an Apple Developer ID and not notarised: the project has not
paid for one. macOS therefore cannot tell who made it and will refuse to open it the first time.

1. Drag ORSS to Applications.
2. Double-click it there. macOS says it could not check it for malicious software:
   choose Done, not Move to Trash.
3. Within about an hour, open System Settings, Privacy & Security, scroll down and choose
   Open Anyway.
4. Confirm again and give your password. On a managed Mac an administrator may be needed.

We have not tried these steps ourselves with a downloaded copy; they follow Apple's pages
(support.apple.com/102445). Do not turn off Gatekeeper or any other protection for this. You can
check the download against SHA256SUMS on the release page. ORSS has no Dock icon; quit it in the
Studio. The licences are in the Licences folder.
"""


def make_image(app: Path, target: Path, environ: Mapping[str, str], call: Run = run) -> None:
    """The disk image: the application, a link to Applications, the licences and, unsigned, what
    to do."""
    staging = target.parent / "image"
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir()
    call(["cp", "-Rc", str(app), str(staging / APP)])
    (staging / "Applications").symlink_to("/Applications")
    (staging / LICENCES).mkdir()
    for name in LICENCE_FILES:
        shutil.copyfile(app / "Contents" / "Resources" / "orss" / name, staging / LICENCES / name)
    who = identity(environ)
    if who == "-":
        (staging / "Read me first.txt").write_text(_READ_ME, encoding="utf-8", newline="\n")
    target.unlink(missing_ok=True)
    call(
        [
            "hdiutil",
            "create",
            "-volname",
            NAME,
            "-fs",
            "HFS+",
            "-format",
            IMAGE_FORMAT,
            "-srcfolder",
            str(staging),
            str(target),
        ]
    )
    shutil.rmtree(staging)
    if who == "-":
        return
    call(["codesign", "--force", "--sign", who, "--timestamp", str(target)])
    if profile := environ.get("ORSS_NOTARY_PROFILE"):
        call(
            ["xcrun", "notarytool", "submit", str(target), "--keychain-profile", profile, "--wait"]
        )
        call(["xcrun", "stapler", "staple", str(target)])


def package(
    folder: Path,
    out: Path,
    target: Path,
    *,
    version: str,
    deployment: str,
    environ: Mapping[str, str] = os.environ,
    call: Run = run,
) -> Path:
    """The application from ``folder`` into ``out``, signed, and its disk image ``target``."""
    app = make_app(folder, out, version=version, deployment=deployment, call=call)
    sign(app, environ, call)
    make_image(app, target, environ, call)
    return app
