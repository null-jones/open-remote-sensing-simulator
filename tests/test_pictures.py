"""The pictures of the README and the guides (WP-2.13g): what they show and where they come from."""

from __future__ import annotations

import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from PIL import Image

from orss.services.models import shipped_index

ROOT = Path(__file__).resolve().parents[1]
IMAGES = ROOT / "docs" / "images"
#: the pages whose pictures are held to the record
PAGES = sorted([ROOT / "README.md", ROOT / "docs" / "README.md", ROOT / "website" / "home.md",
                *(ROOT / "docs" / "guides").glob("*.md")])  # fmt: skip
NOT_PICTURES = {"pictures.json", "CREDITS.md"}
MOST_BYTES = 420_000
_MARKDOWN = re.compile(r"!\[(?P<alt>[^\]]*)\]\((?P<path>[^)\s]+)\)")
_HTML = re.compile(r"<img\b[^>]*>")


def _script() -> ModuleType:
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        spec = importlib.util.spec_from_file_location("pictures", ROOT / "scripts" / "pictures.py")
        assert spec is not None
        assert spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules["pictures"] = module
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.remove(str(ROOT / "scripts"))


def _record() -> dict[str, Any]:
    found: dict[str, Any] = json.loads((IMAGES / "pictures.json").read_text("utf-8"))
    return found


def _shown() -> list[tuple[Path, str, Path]]:
    """``(page, alt text, image file)`` of every picture of ``docs/images`` on the pages."""
    found = []
    for page in PAGES:
        text = page.read_text("utf-8")
        pairs = [(m["alt"], m["path"]) for m in _MARKDOWN.finditer(text)]
        for tag in _HTML.findall(text):
            source = re.search(r'\bsrc="([^"]+)"', tag)
            alt = re.search(r'\balt="([^"]*)"', tag)
            if source:
                pairs.append((alt[1] if alt else "", source[1]))
        for alt, path in pairs:
            # the site's home page is built at the top of docs/
            base = ROOT / "docs" if page.parent.name == "website" else page.parent
            file = (base / path).resolve()
            if file.parent == IMAGES:
                found.append((page, alt, file))
    return found


def test_the_record_lists_the_pictures_of_the_script() -> None:
    script = _script()
    listed = {p.file for p in script.PICTURES} | set(script.CHARTS) | set(script.SCREENSHOTS)
    assert set(_record()) == listed


def test_every_picture_on_a_page_is_in_the_record() -> None:
    missing = {
        f"{page.name}: {file.name}" for page, _, file in _shown() if file.name not in _record()
    }
    assert not missing


def test_no_file_in_images_is_unused() -> None:
    files = {p.name for p in IMAGES.iterdir() if p.is_file() and p.name not in NOT_PICTURES}
    assert files == set(_record())
    assert files == {file.name for _, _, file in _shown()}


def test_no_picture_is_made_with_stand_in_shapes() -> None:
    charts = set(_script().CHARTS)
    for name, entry in _record().items():
        if name in charts:
            continue
        assert entry["models"], name
        assert entry.get("stand_ins", 0) == 0, name
        assert "ORSS_PUBLISHED_MODELS" not in entry["scene"], name


def test_every_model_shown_is_published_and_credited() -> None:
    index = {m.id: m for m in shipped_index().models}
    credits_page = (IMAGES / "CREDITS.md").read_text("utf-8")
    for name, entry in _record().items():
        assert set(entry["models"]) <= set(index), name
        for model in entry["models"]:
            found = index[model]
            line = f"{found.name}: {found.author}, {found.licence}, {found.source_url}"
            assert line in entry["credits"], f"{name}: {model}"
            assert line in credits_page, model
        for line in entry["data"]:
            assert line in credits_page, name


def test_every_picture_has_alt_text_that_says_what_is_seen() -> None:
    assert _shown()
    for page, alt, file in _shown():
        assert len(alt.split()) >= 6, f"{page.name}: {file.name}: {alt!r}"


def test_pictures_are_wide_enough_and_small_enough() -> None:
    hero = next(f for page, _, f in _shown() if page == ROOT / "README.md")
    for name in _record():
        file = IMAGES / name
        assert file.stat().st_size <= MOST_BYTES, name
        if file.suffix != ".svg":
            with Image.open(file) as picture:
                assert picture.width >= (1280 if file == hero else 960), name


@pytest.mark.external
@pytest.mark.slow
def test_the_script_reproduces_a_picture_byte_for_byte() -> None:
    """Needs the spectra, the renderer and the published models (``orss data get models``)."""
    pytest.importorskip("mitsuba")
    if not os.environ.get("ORSS_OPENSPECLIB_DIR"):
        pytest.skip("ORSS_OPENSPECLIB_DIR is not set")
    command = [sys.executable, str(ROOT / "scripts" / "pictures.py"), "--check",
               "terminal-sentinel2"]  # fmt: skip
    # the tests turn the data off; the picture was made with what the app finds by itself
    env = {k: v for k, v in os.environ.items() if not k.startswith("ORSS_")}
    env["ORSS_OPENSPECLIB_DIR"] = os.environ["ORSS_OPENSPECLIB_DIR"]
    found = subprocess.run(command, capture_output=True, text=True, check=False, env=env)
    assert found.returncode == 0, found.stdout + found.stderr
