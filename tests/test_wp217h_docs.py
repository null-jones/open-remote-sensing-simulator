"""WP-2.17h: what a newcomer stumbled over stays fixed in the pages."""

import importlib.util
import json
import re
import shlex
import shutil
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from typer.testing import CliRunner

from orss import _folders
from orss.cli.main import app
from orss.services.datasets import load_dataset
from orss.services.recipes import recipe_document

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"


def page(name: str) -> str:
    return (DOCS / name).read_text("utf-8")


def blocks(text: str, language: str) -> list[str]:
    return re.findall(rf"^```{language}\n(.*?)^```", text, re.DOTALL | re.MULTILINE)


def material_name(identifier: str) -> str:
    """As ``materialName`` of the Studio says it, with its list of words read from the source."""
    source = (ROOT / "studio/src/look/names.ts").read_text("utf-8")
    listed = re.search(r"const BEFORE = new Set\(\s*'([^']+)'", source)
    assert listed
    words = identifier.removeprefix("illustrative_").split("_")
    if len(words) > 1 and words[-1] in listed[1].split():
        words.insert(0, words.pop())
    text = " ".join(words)
    return text[:1].upper() + text[1:]


def test_wp217h_the_row_names_of_the_first_image_are_in_the_scene() -> None:
    text = page("guides/getting-started.md")
    step = text.split("## 4.")[1].split("## 5.")[0]
    named = re.findall(r'"([^"]+ grass)"', step)
    materials = recipe_document("car_park", {}).document["materials"]
    assert named
    assert set(named) <= {material_name(m) for m in materials}


def script(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_wp217h_the_numbers_of_the_first_image_can_be_rewritten() -> None:
    first_image = script("first_image")
    found = first_image.BLOCK.search(page("guides/getting-started.md"))
    assert found is not None
    assert "| Reflectance, % |" in found[0]
    made = first_image.table([475.0, 560.0], [3.5, 12.0])
    assert made.splitlines()[0] == "| Band | 475 (blue) | 560 (green) |"
    assert made.splitlines()[2] == "| Reflectance, % | 3.50 | 12.0 |"


@pytest.mark.external
def test_wp217h_the_first_image_has_the_numbers_of_the_example() -> None:
    """Needs the data and the models; ``scripts/first_image.py --write`` updates the page."""
    assert script("first_image").main([]) == 0


def test_wp217h_no_link_is_named_after_a_file() -> None:
    named = [
        f"{path.relative_to(DOCS)}: {text}"
        for folder in ("guides", "science", "learn")
        for path in sorted((DOCS / folder).rglob("*.md"))
        for text in re.findall(r"\[`?([\w./-]+\.md)`?\]\(", path.read_text("utf-8"))
    ]
    assert named == []


def test_wp217h_each_figure_of_the_wavelength_table_is_in_a_source_it_links() -> None:
    table = page("science/trust.md").split("## Which wavelengths can I trust?")[1].split("\n## ")[0]
    rows = [line for line in table.splitlines() if re.match(r"\| \d+ nm \|", line)]
    assert [int(line.split()[1]) for line in rows] == [760, 940, 1130, 1380, 1900, 2000, 2200]
    sources = [
        page("science/physics/atmosphere.md"),
        page("science/physics/gas-table-build.md"),
        (ROOT / "tests/atmosphere/gas_build/test_real_table.py").read_text("utf-8"),
    ]
    together = "\n".join(sources)
    for row in rows:
        cell = re.sub(r"\]\([^)]*\)", "]", row.split("|", 3)[3])
        figures = re.findall(r"\d+(?:\.\d+)?", cell.replace("ASTM G173", ""))
        missing = [
            f for f in figures if not re.search(rf"(?<![\d.]){re.escape(f)}(?!\d)", together)
        ]
        assert missing == [], row


def test_wp217h_the_own_camera_of_the_training_page_is_a_dataset() -> None:
    text = page("guides/training-images.md")
    spec = load_dataset(blocks(text, "yaml")[1])
    assert spec.sensor is not None


def test_wp217h_the_coco_to_yolo_script_converts_a_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    code = blocks(page("guides/training-images.md"), "python")[0]
    source, out = tmp_path / "three", tmp_path / "yolo"
    chip = source / "chips" / "000000"
    chip.mkdir(parents=True)
    (chip / "rgb.png").write_bytes(b"picture")
    (source / "README.md").write_text("credits", "utf-8")
    coco = {
        "images": [{"id": 1, "file_name": "chips/000000/rgb.png", "width": 100, "height": 50}],
        "categories": [{"id": 1, "name": "car"}],
        "annotations": [
            {"image_id": 1, "category_id": 1, "bbox": [10, 5, 20, 10], "iscrowd": 0},
            {"image_id": 1, "category_id": 1, "bbox": [0, 0, 1, 1], "iscrowd": 1},
        ],
    }
    (source / "annotations").mkdir()
    (source / "annotations" / "train.json").write_text(json.dumps(coco), "utf-8")
    monkeypatch.setattr(sys, "argv", ["coco_to_yolo.py", str(source), str(out)])
    exec(compile(code, "coco_to_yolo.py", "exec"), {"__name__": "__main__"})  # noqa: S102
    (label,) = (out / "labels").rglob("*.txt")
    first, *rest = label.read_text("utf-8").split("\n")
    assert [float(v) for v in first.split()] == pytest.approx([0, 0.2, 0.2, 0.2, 0.2], abs=1e-6)
    assert not [line for line in rest if line]
    assert "car" in (out / "data.yaml").read_text("utf-8")
    assert (out / "CREDITS.md").read_text("utf-8") == "credits"


def test_wp217h_the_green_pool_of_the_water_page_checks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its two commands and its run file, without the measured data."""
    section = page("guides/water.md").split("## A green pool")[1].split("\n## ")[0]
    for name, value in (
        ("HOME", str(tmp_path / "home")),
        ("USERPROFILE", str(tmp_path / "home")),
        ("ORSS_GAS_TABLE", ""),
        ("ORSS_SOLAR_SPECTRUM", "synthetic"),
        ("ORSS_MATERIAL_PACK", ""),
        ("ORSS_OPENSPECLIB_DIR", ""),
    ):
        monkeypatch.setenv(name, value)
    monkeypatch.chdir(tmp_path)
    shutil.copytree(ROOT / "examples", tmp_path / "examples")
    (command,) = [b for b in blocks(section, "bash") if "scene new" in b]
    made = CliRunner().invoke(app, shlex.split(command)[1:])
    assert made.exit_code == 0, made.output
    (tmp_path / "green.yaml").write_text(blocks(section, "yaml")[0], "utf-8")
    checked = CliRunner().invoke(app, ["check", "green.yaml"])
    assert checked.exit_code == 0, checked.output


def test_wp217h_a_pool_can_be_two_metres_deep() -> None:
    water: Any = recipe_document("pool", {"deep_m": 2.0}).document["water"]
    depths = [zone["depth_m"] for zone in water["bottom"]["zones"]]
    assert sorted([*depths, water["bottom"]["depth"]["depth_m"]]) == [1.0, 2.0, 2.0]


@pytest.mark.parametrize(("system", "column"), [("darwin", 2), ("linux", 3), ("win32", 4)])
def test_wp217h_the_folders_to_delete_are_those_of_the_code(
    system: str, column: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_folders, "_system", lambda: system)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    for name in ("XDG_CACHE_HOME", "XDG_DATA_HOME", "XDG_STATE_HOME"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    rows = {
        line.split("|")[1].strip(" *"): line.split("|")[column].strip(" `")
        for line in page("guides/remove.md").splitlines()
        if line.startswith("| **")
    }
    functions = {
        "Caches": _folders.cache_dir,
        "Data": _folders.data_dir,
        "Logs": _folders.log_dir,
        "Workspace": _folders.workspace_dir,
    }
    assert rows.keys() == functions.keys()
    for what, function in functions.items():
        shown = rows[what].replace("\\", "/")
        shown = shown.replace("%LOCALAPPDATA%", "~/local").replace("%USERPROFILE%", "~")
        assert function() == tmp_path / shown.removeprefix("~/"), what
