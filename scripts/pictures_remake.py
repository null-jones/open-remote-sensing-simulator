"""Makes every documentation picture again, one after another, and can be stopped and resumed.

    mise exec -- uv run python scripts/pictures_remake.py DIR [--via COMMAND]

DIR keeps the pictures as they were (``before``), what is done (``done.json``) and a sheet with each
picture old beside new (``old-new.jpg``). Run the same command again to go on where it stopped;
remove DIR to start over. ``--via`` is put before each step, for a queue that runs one heavy
command at a time. The environment is that of ``scripts/pictures.py``; a ``HOME`` made for the runs
is left out of the steps that need mise, which keeps its tools under the user's own.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pictures

ROOT = pictures.ROOT
SOCIAL = ROOT / "docs" / "assets" / "brand" / "social.png"
#: GitHub and the site take the social picture as a PNG of this size at most.
SOCIAL_BYTES = 400_000


def steps() -> list[tuple[str, list[list[str]]]]:
    """``(name, commands)``: pictures of one run are one step, so the run is computed once."""
    python = sys.executable
    script = str(ROOT / "scripts" / "pictures.py")
    runs: dict[str, list[str]] = {}
    for picture in pictures.PICTURES:
        runs.setdefault(picture.run, []).append(picture.name)
    found = [(name, [[python, script, *names]]) for name, names in runs.items()]
    found += [(Path(c).stem, [[python, script, Path(c).stem]]) for c in pictures.CHARTS]
    shot = Path(pictures.SCREENSHOTS[0]).stem
    found.append(("studio", [[python, script, shot]]))
    numbers = ROOT / "scripts" / "first_image.py"
    if numbers.is_file():
        found.append(("first-image-numbers", [[python, str(numbers), "--write"]]))
    mise = ["mise", "exec", "--", "uv", "run"]
    brand = [*mise, "--no-project", "--with", "fonttools==4.63.0", "--with", "brotli==1.2.0"]
    found.append(
        (
            "social",
            [
                [*brand, "python", str(ROOT / "scripts" / "brand.py")],
                ["mise", "exec", "--", "node", str(ROOT / "scripts" / "brand_png.mjs")],
                [python, str(Path(__file__).resolve()), "--shrink"],
            ],
        )
    )
    return found


def shrink(path: Path = SOCIAL) -> None:
    """Keep the social picture a PNG under the limit, with a palette of 256 colours."""
    from PIL import Image

    if path.stat().st_size <= SOCIAL_BYTES:
        return
    with Image.open(path) as image:
        small = image.convert("RGB").quantize(colors=256, method=Image.Quantize.MEDIANCUT)
    small.save(path, "PNG", optimize=True)


def environment(command: list[str]) -> dict[str, str]:
    """The environment of one command."""
    if command[0] != "mise":
        return dict(os.environ)
    import pwd  # not on Windows, where HOME is not what mise goes by

    return os.environ | {"HOME": pwd.getpwuid(os.getuid()).pw_dir}


def files() -> list[Path]:
    """Every picture that is made again."""
    return [*sorted(pictures.IMAGES.glob("*.webp")), SOCIAL]


def sheet(before: Path, target: Path) -> None:
    """Each picture as it was, on the left, beside what it is now."""
    from PIL import Image, ImageDraw, ImageFont

    rows = files()
    width, height = 640, 420
    page = Image.new("RGB", (2 * width, height * len(rows)), (255, 255, 255))
    draw = ImageDraw.Draw(page)
    font = ImageFont.load_default(size=18)
    for row, new in enumerate(rows):
        for column, (word, path) in enumerate((("old", before / new.name), ("new", new))):
            at = (column * width + 5, row * height + 5)
            draw.text(at, f"{word}: {new.name}", fill=(0, 0, 0), font=font)
            if not path.is_file():
                continue
            with Image.open(path) as image:
                small = image.convert("RGB")
            small.thumbnail((width - 10, height - 34))
            page.paste(small, (at[0], at[1] + 24))
    page.save(target, quality=88)


def remake(folder: Path, via: list[str], only: list[str] | None = None) -> int:
    before, done_file = folder / "before", folder / "done.json"
    if not before.is_dir():
        partial = folder / "before.partial"
        partial.mkdir(parents=True, exist_ok=True)
        for path in files():
            shutil.copy(path, partial / path.name)
        partial.rename(before)
    done: dict[str, float] = json.loads(done_file.read_text("utf-8")) if done_file.is_file() else {}
    failed = []
    for name, commands in steps():
        if only and name not in only:
            continue
        if name in done:
            print(f"{name}: done already ({done[name]:.0f} s)", flush=True)  # noqa: T201
            continue
        work = folder / "work"
        start = time.monotonic()
        with (folder / f"{name}.log").open("w", encoding="utf-8") as log:
            for command in commands:
                extra = ["--work", str(work)] if command[1].endswith("pictures.py") else []
                found = subprocess.run(  # noqa: S603
                    [*via, *command, *extra],
                    cwd=ROOT,
                    env=environment(command),
                    stdout=log,
                    stderr=log,
                    check=False,
                )
                if found.returncode:
                    break
        shutil.rmtree(work, ignore_errors=True)
        seconds = time.monotonic() - start
        if found.returncode:
            failed.append(name)
            print(f"{name}: FAILED after {seconds:.0f} s, see {name}.log", flush=True)  # noqa: T201
            continue
        done[name] = round(seconds, 1)
        done_file.write_text(json.dumps(done, indent=2) + "\n", "utf-8")
        print(f"{name}: {seconds:.0f} s", flush=True)  # noqa: T201
    sheet(before, folder / "old-new.jpg")
    print(f"sheet: {folder / 'old-new.jpg'}")  # noqa: T201
    if failed:
        print(f"failed, run the same command again: {failed}")  # noqa: T201
    return 1 if failed else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n", 1)[0])
    parser.add_argument("folder", type=Path, nargs="?", help="where the run is kept")
    parser.add_argument("--via", default="", help="a command to put before each step")
    parser.add_argument("--only", action="append", help="make this step only (may be repeated)")
    parser.add_argument("--list", action="store_true", help="print the steps and stop")
    parser.add_argument("--shrink", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.shrink:
        shrink()
        return 0
    if args.list:
        print("\n".join(name for name, _ in steps()))  # noqa: T201
        return 0
    if args.folder is None:
        parser.error("name a folder to keep the run in")
    return remake(args.folder.resolve(), shlex.split(args.via), args.only)


if __name__ == "__main__":
    sys.exit(main())
