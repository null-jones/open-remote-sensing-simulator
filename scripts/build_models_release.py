"""Make the folder of the release ``models-v1`` from an asset library (WP-2.14k).

    mise exec -- uv run python scripts/build_models_release.py LIBRARY --out FOLDER \
        [--index-out src/orss/scene/recipes/models_index.json.gz]

``LIBRARY`` is the ``assets`` folder of an asset library. For each model: ``<id>.base.zip``
(manifest, ATTRIBUTION.md, L0, maps) and ``<id>.l1.zip`` (L1, with the ATTRIBUTION.md again, so
that no archive is passed on without its credit). Beside them ``models-index.json``, a README
with every credit and ``SHA256SUMS``. Previews stay out. The same input gives the same bytes
(with the same zlib). Nothing is uploaded.

Only the categories of :data:`PUBLISHED_CATEGORIES` are published. A model is left out, and
listed, if it is marked not to be published (``publish: false`` in its manifest, or a file
``DO_NOT_PUBLISH`` in its folder, its category's or the library's); if it lacks an author, a
source link, a licence, a licence link or its ATTRIBUTION.md; if its licence is not CC0 or
CC BY 4.0, or the licence link is another licence's; if a file's SHA-256 is not stated by the
manifest or does not match; or if it holds private data (a local or network path, the name of
this computer's user, an e-mail address) in a text, a glTF or an image's metadata. The exit
status is then 1; the other models are built.

Give this script only a library whose models may all be published.
"""

import argparse
import base64
import binascii
import contextlib
import getpass
import hashlib
import io
import json
import re
import struct
import sys
import zipfile
import zlib
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

from orss.errors import AssetLibraryError, RenderError
from orss.scene.recipes import assets, model_index, roof_input

LICENCES = {
    "CC0-1.0": "https://creativecommons.org/publicdomain/zero/1.0/",
    "CC-BY-4.0": "https://creativecommons.org/licenses/by/4.0/",
}
SOURCE_LICENCE_PAGES = {"polyhaven.com/license": ("CC0-1.0", "https://polyhaven.com/")}
"""Licence pages of a source that states one licence for all it offers, with that licence and
where its models lie."""
PUBLISHED_CATEGORIES = (
    "aircraft",
    "buildings",
    "containers",
    "infrastructure",
    "military",
    "ships",
    "vegetation",
    "vehicles",
)
"""What the owner has decided to publish (2026-12-23). A new category is added here by hand."""
_MARK = "DO_NOT_PUBLISH"
_NAME = re.compile(r"[a-z0-9_]{1,64}")
_LINK = re.compile(r"https?://[^\s]{4,500}")
_PRIVATE = (
    ("a local path", re.compile(r"(?<![A-Za-z0-9._-])/(?:Users|home|Volumes)/[^/\s\"'<>]+")),
    ("a network path", re.compile(r"(?<!\\)\\\\[A-Za-z0-9_.-]+\\[A-Za-z0-9_$.-]+")),
    ("a local path", re.compile(r"(?<![A-Za-z0-9._-])/(?:private/(?:tmp|var)|var/folders)/")),
    ("a local path", re.compile(r"file://", re.IGNORECASE)),
    ("a local path", re.compile(r"(?<![A-Za-z0-9])[A-Za-z]:\\{1,2}(?=[A-Za-z0-9_])")),
    ("a local path", re.compile(r"(?<![A-Za-z0-9])[A-Za-z]:/(?=[A-Za-z0-9_])")),
    ("an e-mail address",
     re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")),
)  # fmt: skip
_IN_BINARY = re.compile(r"/(?:Users|home|Volumes)/[A-Za-z0-9._-]{2}|file://[/A-Za-z]")
_PNG_CHUNKS = frozenset(
    b"IHDR PLTE IDAT IEND tRNS cHRM gAMA iCCP sBIT sRGB cICP mDCV cLLI bKGD hIST pHYs sPLT "
    b"tIME eXIf tEXt zTXt iTXt acTL fcTL fdAT".split()
)
_COMMON_USERS = {"root", "user", "admin", "runner", "ubuntu", "nobody"}


class Refused(Exception):  # noqa: N818 - what happens to a model
    """Why a model is not published."""


def user_names() -> tuple[str, ...]:
    """The names of this computer's user, which no published file may hold."""
    found = {Path.home().name}
    with contextlib.suppress(OSError, KeyError):
        found.add(getpass.getuser())
    return tuple(sorted(n for n in found if len(n) >= 4 and n.casefold() not in _COMMON_USERS))


def check_private(text: str, where: str, names: Sequence[str]) -> None:
    for what, pattern in _PRIVATE:
        if found := pattern.search(text):
            raise Refused(f"{where} holds {what}: {found[0][:80]!r}")
    check_names(text, where, names)


def check_names(text: str, where: str, names: Sequence[str]) -> None:
    for name in names:
        if re.search(rf"(?<![A-Za-z]){re.escape(name)}(?![A-Za-z])", text, re.IGNORECASE):
            raise Refused(f"{where} holds the name of this computer's user")


def _png_texts(data: bytes) -> Iterator[str]:
    at = 8
    while at + 8 <= len(data):
        length, kind = struct.unpack(">I4s", data[at : at + 8])
        body = data[at + 8 : at + 8 + length]
        at += 12 + length
        if kind not in _PNG_CHUNKS:
            raise Refused(f"an image holds a chunk that cannot be checked ({kind!r})")
        if kind == b"IEND" and at != len(data):
            raise Refused("an image holds more bytes after its end")
        if kind in (b"tEXt", b"eXIf"):
            yield body.decode("latin-1")
        elif kind == b"zTXt":
            key, _, rest = body.partition(b"\0")
            yield key.decode("latin-1") + " " + _inflate(rest[1:]).decode("latin-1")
        elif kind == b"iTXt":
            key, _, rest = body.partition(b"\0")
            compressed, rest = rest[:1], rest[2:]
            language, _, rest = rest.partition(b"\0")
            translated, _, text = rest.partition(b"\0")
            if compressed == b"\x01":
                text = _inflate(text)
            yield " ".join(p.decode("utf-8", "replace") for p in (key, language, translated, text))


def _inflate(data: bytes) -> bytes:
    unpacker = zlib.decompressobj()
    out = unpacker.decompress(data, 4_000_000)
    if unpacker.unconsumed_tail:
        raise Refused("an image holds more compressed metadata than can be checked")
    return out


def _jpeg_texts(data: bytes) -> Iterator[str]:
    at = 2
    while at + 4 <= len(data) and data[at] == 0xFF:
        marker = data[at + 1]
        if marker in (0xD9, 0xDA):
            return
        length = struct.unpack(">H", data[at + 2 : at + 4])[0]
        if marker == 0xFE or 0xE1 <= marker <= 0xEF:
            body = data[at + 4 : at + 2 + length]
            yield body.decode("latin-1")
            yield body.decode("utf-16-le", "replace")  # Windows tags are UTF-16
        at += 2 + length


def check_image(data: bytes, where: str, names: Sequence[str]) -> None:
    """The metadata of a PNG or JPEG image."""
    try:
        if data.startswith(b"\x89PNG\r\n\x1a\n"):
            texts = list(_png_texts(data))
        elif data.startswith(b"\xff\xd8"):
            texts = list(_jpeg_texts(data))
        else:
            raise Refused(f"{where} is an image of a format that cannot be checked")
    except (struct.error, zlib.error, IndexError):
        raise Refused(f"{where} is a damaged image") from None
    for text in texts:
        check_private(text, f"the metadata of {where}", names)


def _strings(value: object) -> Iterator[str]:
    stack = [value]
    while stack:
        item = stack.pop()
        if isinstance(item, str):
            yield item
        elif isinstance(item, dict):
            yield from item
            stack.extend(item.values())
        elif isinstance(item, list):
            stack.extend(item)


def check_glb(data: bytes, where: str, names: Sequence[str]) -> None:
    """Every string of a glTF binary and the metadata of the images in it."""
    try:
        magic, version, total = struct.unpack("<4sII", data[:12])
        if magic != b"glTF" or version != 2 or total != len(data):
            raise Refused(f"{where} is not a glTF 2.0 binary")
        length = struct.unpack("<I", data[12:16])[0]
        document = json.loads(data[20 : 20 + length])
        at = 20 + length
        binary = b""
        if at < len(data):
            size = struct.unpack("<I", data[at : at + 4])[0]
            binary = data[at + 8 : at + 8 + size]
            if at + 8 + size != len(data):
                raise Refused(f"{where} holds more than its two chunks")
        for text in _strings(document):
            if text.startswith("data:") and ";base64," in text[:200]:
                continue  # bytes: the images among them are read below
            check_private(text, where, names)
        pictures = bytearray(binary)
        for number, image in enumerate(document.get("images", [])):
            label = f"image {number} of {where}"
            if "bufferView" in image:
                view = document["bufferViews"][image["bufferView"]]
                start = view.get("byteOffset", 0)
                check_image(binary[start : start + view["byteLength"]], label, names)
                pictures[start : start + view["byteLength"]] = bytes(view["byteLength"])
            elif str(image.get("uri", "")).startswith("data:"):
                encoded = image["uri"].partition(",")[2]
                check_image(base64.b64decode(encoded, validate=True), label, names)
            else:
                raise Refused(f"{label} is not inside the file")
        rest = pictures.decode("latin-1")
        if found := _IN_BINARY.search(rest):
            raise Refused(f"the binary data of {where} holds a local path: {found[0][:80]!r}")
        check_names(rest, f"the binary data of {where}", names)
    except (struct.error, ValueError, KeyError, IndexError, TypeError, binascii.Error):
        raise Refused(f"{where} is not a readable glTF binary") from None


def _read_file(root: Path, directory: Path, relative: str) -> bytes:
    path = directory.joinpath(*relative.split("/"))
    if not model_index.safe_member(relative) or not assets._plain_file(root, path):
        raise Refused(f"{relative[:100]!r} is missing, a link, or not a plain relative path")
    if path.stat().st_size > model_index.MAX_MEMBER_BYTES:
        raise Refused(f"{relative} is too large")
    return path.read_bytes()


def _listed(manifest: Mapping[str, Any]) -> tuple[dict[str, object], dict[str, object]]:
    """``({path: stated SHA-256} of the levels, the same of the maps)``."""
    levels = manifest.get("levels")
    if not isinstance(levels, Mapping) or "L0" not in levels or set(levels) - {"L0", "L1"}:
        raise Refused("levels must be L0 and, if there is one, L1")
    meshes = {
        str(levels[n].get("file")): levels[n].get("sha256") for n in ("L0", "L1") if n in levels
    }
    maps: dict[str, object] = {}
    for slot in manifest.get("slots") or ():
        detail = slot.get("detail")
        if not detail:
            continue
        lists = [detail.get("maps"), (detail.get("brightness") or {}).get("maps")]
        for entry in (e for found in lists for e in found or ()):
            maps[str(entry.get("file"))] = entry.get("sha256")
    return meshes, maps


def read_model(
    root: Path, directory: Path, names: Sequence[str]
) -> tuple[model_index.IndexedModel, dict[str, bytes]]:
    """One model, checked: its index entry (archives still empty) and its files.

    Raises:
        Refused: see the module docstring.
    """
    model_id, category = directory.name, directory.parent.name
    if not _NAME.fullmatch(model_id) or not _NAME.fullmatch(category):
        raise Refused("the names of its folders must be of a-z, 0-9 and _, at most 64")
    if any((folder / _MARK).exists() for folder in (directory, directory.parent, root)):
        raise Refused(f"marked not to be published ({_MARK})")
    if category not in PUBLISHED_CATEGORIES:
        raise Refused(f"the category {category!r} is not one that is published")
    manifest_bytes = _read_file(root, directory, "asset.yaml")
    loaded = assets.load_manifest(manifest_bytes)
    if not isinstance(loaded, Mapping):
        raise Refused("asset.yaml is not a mapping")
    if loaded.get("publish", True) is not True:
        raise Refused("marked not to be published (publish in asset.yaml)")
    if loaded.get("id") != model_id or loaded.get("category") != category:
        raise Refused("id and category must be the names of the model's folders")
    source = loaded.get("provenance")
    source = source if isinstance(source, Mapping) else {}
    missing = [
        key for key in ("author", "source_url", "licence", "licence_url") if not source.get(key)
    ]
    if not assets._plain_file(root, directory / "ATTRIBUTION.md"):
        missing.append("ATTRIBUTION.md (the credit and licence text)")
    if missing:
        raise Refused(f"no {', '.join(missing)}")
    author, url = str(source["author"]), str(source["source_url"])
    licence, licence_url = str(source["licence"]), str(source["licence_url"])
    if licence not in LICENCES:
        raise Refused(f"licence {licence[:40]!r} is not {' or '.join(LICENCES)}")
    if not _LINK.fullmatch(url) or not _LINK.fullmatch(licence_url):
        raise Refused("source_url and licence_url must be web addresses")
    stated = licence_url.removeprefix("http://").removeprefix("https://").rstrip("/")
    of_source = SOURCE_LICENCE_PAGES.get(stated)
    if stated != LICENCES[licence].removeprefix("https://").rstrip("/") and not (
        of_source and of_source[0] == licence and url.startswith(of_source[1])
    ):
        raise Refused(f"licence_url is not the page of {licence}")
    attribution = _read_file(root, directory, "ATTRIBUTION.md")
    text = attribution.decode("utf-8")
    absent = [
        n for n, v in (("author", author), ("source", url), ("licence", licence)) if v not in text
    ]
    if absent:
        raise Refused(f"ATTRIBUTION.md does not name the {', '.join(absent)}")
    files = {"asset.yaml": manifest_bytes, "ATTRIBUTION.md": attribution}
    check_private(manifest_bytes.decode("utf-8"), "asset.yaml", names)
    check_private("\n".join(_strings(loaded)), "asset.yaml", names)
    check_private(text, "ATTRIBUTION.md", names)
    meshes, maps = _listed(loaded)
    sides: dict[str, int] = {}
    for relative, stated in {**meshes, **maps}.items():
        data = _read_file(root, directory, relative)
        if not stated:
            raise Refused(f"the manifest states no SHA-256 for {relative}")
        if hashlib.sha256(data).hexdigest() != stated:
            raise Refused(f"{relative} does not match the SHA-256 of the manifest")
        if relative in maps:
            check_image(data, relative, names)
            sides[relative] = assets._png_side(directory.joinpath(*relative.split("/")))
        else:
            check_glb(data, relative, names)
        files[relative] = data
    if category in assets.CATEGORIES:  # the recipes read these: ORSS must accept it
        try:
            read = assets._read(root, directory / "asset.yaml")
        except AssetLibraryError as exc:
            raise Refused(f"ORSS cannot read it: {exc}") from None
        if read is None or read.missing_maps:
            raise Refused("ORSS cannot read it: geometry or maps are missing")
    entry = model_index.IndexedModel.model_construct(
        id=model_id,
        category=category,
        name=assets._line(loaded.get("name"), 200),
        author=assets._line(author, 200),
        licence=licence,
        source_url=url,
        manifest=manifest_bytes.decode("utf-8"),
        attribution=text,
        map_sides=sides,
    )
    return entry, files


def roof_inputs(
    manifest: Mapping[str, Any], files: Mapping[str, bytes]
) -> dict[str, model_index.RoofInput]:
    """For each level, what the recipes read of a building's roof, where small enough."""
    slots = tuple(
        str(s.get("name"))
        for s in manifest.get("slots") or ()
        if roof_input.is_roof_class(str(s.get("material_class")))
    )
    found: dict[str, model_index.RoofInput] = {}
    if manifest.get("category") != "buildings" or not slots:
        return found
    for level, stated in manifest["levels"].items():
        try:
            mesh = roof_input.from_mesh(files[stated["file"]], "model.glb")
        except RenderError:
            continue  # the recipes keep the plain material of such a mesh too
        held = None if mesh is None else roof_input.encode(mesh, slots)
        if held is not None:
            found[level] = held
    return found


def zip_bytes(members: Mapping[str, bytes]) -> bytes:
    """A zip that depends only on the names and contents."""
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as archive:
        for name in sorted(members):
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(info, members[name], compresslevel=9)
    return out.getvalue()


def _archive(out: Path, name: str, folder: str, files: Mapping[str, bytes]) -> model_index.Archive:
    data = zip_bytes({f"{folder}/{path}": content for path, content in files.items()})
    (out / name).write_bytes(data)
    members = tuple(
        model_index.Member(path=p, bytes=len(c), sha256=hashlib.sha256(c).hexdigest())
        for p, c in sorted(files.items())
    )
    return model_index.Archive(
        file=name, bytes=len(data), sha256=hashlib.sha256(data).hexdigest(), members=members
    )


def readme(index: model_index.ModelIndex) -> str:
    """The release's README: what the files are and every model's credit."""
    lines = [
        f"# Models of the Open Remote Sensing Simulator, {index.release}",
        "",
        f"{len(index.models)} three-dimensional models whose surfaces name material classes. "
        "ORSS fetches the ones a scene needs; unzipped together, the archives are an asset "
        "library. `<id>.base.zip` holds the manifest, the credit, the coarse level and the maps; "
        "`<id>.l1.zip` holds the finer level. `SHA256SUMS` checks them.",
        "",
        "Each model has its own licence, stated below and in its `ATTRIBUTION.md`: "
        + ", ".join(f"[{name}]({url})" for name, url in LICENCES.items())
        + ". Pass the credit on with the model and with pictures made from it, as the licence "
        "asks. The authors have not endorsed ORSS.",
        "",
        "## Credits",
        "",
    ]
    for model in index.models:
        lines += [f"### {model.id} ({model.category})", ""]
        body = model.attribution.strip().splitlines()
        lines += [line for line in body if not line.startswith("# ")]
        lines.append("")
    return "\n".join(lines)


def build(
    library: Path, out: Path, *, index_out: Path | None = None, names: Sequence[str] | None = None
) -> tuple[model_index.ModelIndex, dict[str, str]]:
    """Write the release folder ``out``; ``(the index, {model: why it was refused})``."""
    root = library.resolve()
    if not root.is_dir():
        raise SystemExit(f"{library} is not a folder")
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise SystemExit(f"{out} is there and not empty; give a new or an empty folder")
    out.mkdir(parents=True, exist_ok=True)
    names = user_names() if names is None else names
    models: list[model_index.IndexedModel] = []
    refused: dict[str, str] = {}
    seen: set[str] = set()
    for manifest in sorted(root.glob("*/*/asset.yaml")):
        directory = manifest.parent
        label = f"{directory.parent.name}/{directory.name}"
        try:
            entry, files = read_model(root, directory, names)
            if entry.id in seen:
                raise Refused("another model has the same id")
        except Refused as exc:
            refused[label] = str(exc)
            continue
        except (yaml.YAMLError, OSError, UnicodeDecodeError, TypeError, AttributeError) as exc:
            refused[label] = f"cannot be read: {type(exc).__name__}: {str(exc)[:200]}"
            continue
        seen.add(entry.id)
        folder = f"{entry.category}/{entry.id}"
        parsed = assets.load_manifest(files["asset.yaml"])
        fine = parsed["levels"].get("L1", {}).get("file")
        base = {path: data for path, data in files.items() if path != fine}
        values = dict(entry.__dict__)
        values["roofs"] = roof_inputs(parsed, files)
        values["base"] = _archive(out, f"{entry.id}.base.zip", folder, base)
        if fine:
            values["l1"] = _archive(
                out,
                f"{entry.id}.l1.zip",
                folder,
                {"ATTRIBUTION.md": files["ATTRIBUTION.md"], fine: files[fine]},
            )
        models.append(model_index.IndexedModel.model_validate(values))
    if not models:
        raise SystemExit("no model can be published; " + "; ".join(sorted(refused.values()))[:2000])
    index = model_index.ModelIndex(release=model_index.RELEASE, models=tuple(models))
    text = index.to_json()
    check_private("\n".join(_strings(json.loads(text))), "models-index.json", names)
    (out / "models-index.json").write_bytes(text)
    (out / "README.md").write_text(readme(index), encoding="utf-8", newline="\n")
    sums = "".join(
        f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n"
        for path in sorted(out.iterdir())
    )
    (out / "SHA256SUMS").write_text(sums, encoding="utf-8", newline="\n")
    if index_out is not None:
        index_out.write_bytes(index.to_gzip())
    return index, refused


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").partition("\n")[0])
    parser.add_argument("library", type=Path, help="the assets folder of an asset library")
    parser.add_argument("--out", type=Path, required=True, help="a new or empty folder")
    parser.add_argument("--index-out", type=Path, help="also write the index that ORSS ships")
    args = parser.parse_args(argv)
    index, refused = build(args.library, args.out, index_out=args.index_out)
    archives = [a for m in index.models for a in (m.base, m.l1) if a]
    sys.stdout.write(
        f"{len(index.models)} models, {len(archives)} archives, "
        f"{sum(a.bytes for a in archives) / 1e6:.1f} MB\n"
    )
    for name, reason in sorted(refused.items()):
        sys.stdout.write(f"refused {name}: {reason}\n")
    return 1 if refused else 0


if __name__ == "__main__":
    sys.exit(main())
