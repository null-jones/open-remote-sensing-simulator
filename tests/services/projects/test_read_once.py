"""A project reads each scene once: how often it is validated, and that nothing changes it."""

import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from orss.scene.spec.models import SceneSpec
from orss.services.geometry import check_project_run
from orss.services.projects import get_document, patch_document, save_document
from orss.services.projects.content import meaning_hash
from orss.services.scene3d.service import build_view
from orss.services.specs.documents import check_text, parse_text
from orss.services.specs.scene_cache import SCENES

RUN = {
    "kind": "run",
    "schema_version": 0,
    "scene": {"path": "scenes/main.yaml"},
    "sensor": {"preset": "sentinel2a_msi"},
    "atmosphere": {"preset": "midlatitude_summer_clear"},
    "samples_per_pixel": 16,
    "seed": 1,
    "outputs": ["radiance"],
}
SCENE = """\
# a car on asphalt
kind: scene
schema_version: 0
sun: {type: angles, solar_zenith_deg: 40, solar_azimuth_deg: 160}
ground: {material: asphalt}
materials:
  asphalt: {reflectance: 0.1}
  white: {reflectance: 0.7}
objects:
  car:
    geometry: {type: box, size_m: [4.5, 1.8, 1.5]}
    transform: {translation_m: [0, 0, 0.75]}
    material: asphalt
    semantic_class: vehicle
    instance_id: 1
  shed:
    geometry: {type: mesh, path: meshes/shed.obj}
    transform: {translation_m: [20, 0, 0]}
    material: white
    semantic_class: building
    instance_id: 2
"""
WHITE = [{"op": "replace", "path": "/objects/car/material", "value": "white"}]


def _cube(side_m: float) -> str:
    corners = [(x, y, z) for x in (0, side_m) for y in (0, side_m) for z in (0, side_m)]
    faces = ["1 2 4 3", "5 7 8 6", "1 5 6 2", "3 4 8 7", "1 3 7 5", "2 6 8 4"]
    return "".join(f"v {x} {y} {z}\n" for x, y, z in corners) + "".join(f"f {f}\n" for f in faces)


@pytest.fixture
def project(root: Path) -> Path:
    mesh = root / "documents" / "scenes" / "meshes" / "shed.obj"
    mesh.parent.mkdir(parents=True)
    mesh.write_text(_cube(3.0))
    assert save_document(root, "scene", "main", SCENE).valid
    assert save_document(root, "run", "main", RUN).valid
    return root


@pytest.fixture
def validations(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """The data of every scene model that gets built from here on."""
    seen: list[dict[str, Any]] = []
    original = SceneSpec.model_validate

    def counted(data: Any, *args: Any, **kwargs: Any) -> SceneSpec:
        seen.append(data)
        return original(data, *args, **kwargs)

    monkeypatch.setattr(SceneSpec, "model_validate", counted)
    return seen


def test_patching_an_opened_document_validates_twice(
    project: Path, validations: list[dict[str, Any]]
) -> None:
    SCENES.clear()  # a process that has only opened the document, as the Studio's editor does
    get_document(project, "scene", "main")
    validations.clear()
    patched = patch_document(project, "scene", "main", WHITE)
    assert patched.valid
    assert patched.saved
    assert patched.text is not None
    # the patched data, and the new text read back; the current text is remembered
    assert len(validations) == 2
    assert validations[0] == patched.document
    assert validations[1] == parse_text(patched.text, "yaml").data


def test_patching_in_a_new_process_validates_three_different_texts(
    project: Path, validations: list[dict[str, Any]]
) -> None:
    before = parse_text(SCENE, "yaml").data
    SCENES.clear()
    patched = patch_document(project, "scene", "main", WHITE)
    assert patched.valid
    assert patched.text is not None
    current, filled, new = validations
    assert current == before  # 1: the current text, to know what the patch applies to
    assert filled == patched.document  # 2: the patched document with every default
    assert new == parse_text(patched.text, "yaml").data  # 3: the edited text, read back


def test_checking_a_run_validates_the_scene_once(
    project: Path, validations: list[dict[str, Any]]
) -> None:
    SCENES.clear()
    check_project_run(project, "main")
    assert len(validations) == 1
    check_project_run(project, "main")
    get_document(project, "scene", "main")
    assert len(validations) == 1


def test_a_changed_mesh_is_noticed_though_the_scene_is_remembered(
    project: Path, validations: list[dict[str, Any]]
) -> None:
    first = check_project_run(project, "main")
    validations.clear()
    (project / "documents" / "scenes" / "meshes" / "shed.obj").write_text(_cube(8.0))
    second = check_project_run(project, "main")
    assert not validations
    assert first.mesh_bounds != second.mesh_bounds
    assert second.mesh_bounds["meshes/shed.obj"][1] == pytest.approx((8.0, 8.0, 8.0))


def test_check_view_and_patch_leave_the_remembered_scene_as_it_was(project: Path) -> None:
    text = get_document(project, "scene", "main").text
    saved = get_document(project, "scene", "main").revision.content_hash
    entries = dict(SCENES._entries)
    assert entries

    def use(number: int) -> None:
        if number % 3 == 0:
            check_project_run(project, "main")
        elif number % 3 == 1:
            build_view(project, run="main")
        else:
            assert patch_document(project, "scene", "main", WHITE, dry_run=True).valid
        spec = check_text(text, kind="scene").spec
        assert isinstance(spec, SceneSpec)
        assert meaning_hash(spec) == saved
        spec.objects.clear()

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(use, range(12)))
    for key, value in entries.items():
        assert SCENES.get(key) == value


def test_opening_a_document_imports_no_numpy_or_scipy(
    project: Path, clean_subprocess_env: dict[str, str]
) -> None:
    code = (
        "import sys, json; from orss.services.projects import get_document;"
        "get_document(sys.argv[1], 'scene', 'main');"
        "print(json.dumps([m for m in ('numpy', 'scipy') if m in sys.modules]))"
    )
    done = subprocess.run(
        [sys.executable, "-c", code, str(project)],
        env=clean_subprocess_env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(done.stdout) == []
