"""The content, input and layer-pattern hashes of every shipped example and of recipe outputs.

``pinned_hashes.json`` was written by the code of ``main`` at cc161a3, without the general rule
for the hashed form and without the cache of validated scenes. A change of a hash means that old
runs no longer hash as they did, or that a saved document "means" something else. Change the file
only when a change of meaning is intended (an example edited, a recipe that writes another
scene), with::

    python tests/specs/test_pinned_hashes.py

WP-1.4n changed the input hashes of the runs and recipes with a midlatitude_summer atmosphere:
their surface pressure is now that profile's 1013 hPa, not 1013.25, which changes the image.

CR-7 changed the input hashes of the runs and recipes with the sentinel2a_msi preset: its document
now states noise and its description says so. Runs without 'dn' give the same image.
"""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from orss.scene.layered import _layer_keys
from orss.scene.spec.models import SceneSpec
from orss.services.projects.content import meaning_hash
from orss.services.recipes import recipe_document
from orss.services.run.plan import _input_hash
from orss.services.specs.crosscheck import load_run_bundle
from orss.services.specs.documents import load_file, load_text
from orss.services.specs.presets import load_preset
from orss.services.specs.run import RunSpec

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ROOT / "examples"
PINNED = Path(__file__).with_name("pinned_hashes.json")

RECIPES: dict[str, tuple[str, dict[str, object]]] = {
    "lawn-default": ("lawn", {"seed": 1}),
    "lawn-other": ("lawn", {"seed": 20261222}),
    "car_park-default": ("car_park", {"seed": 1}),
    "car_park-other": ("car_park", {"seed": 20261222}),
}

RECIPE_RUN = {
    "kind": "run",
    "schema_version": 0,
    "scene": {"path": "scenes/main.yaml"},
    "sensor": {"preset": "sentinel2a_msi"},
    "atmosphere": {"preset": "midlatitude_summer_clear"},
    "seed": 1,
    "outputs": ["radiance"],
}


def _input(bundle: Any, samples: int) -> str:
    # Files, pack, gas and sun are not part of the documents: fixed, so the hash holds the rest.
    sun: Any = SimpleNamespace(is_synthetic=True)
    return _input_hash(bundle, {}, [], False, samples, None, sun)


def _patterns(scene: SceneSpec) -> dict[str, list[str]]:
    return {
        name: list(_layer_keys(material.layers))
        for name, material in scene.materials.items()
        if hasattr(material, "layers")
    }


def _document(name: str) -> dict[str, object]:
    spec = load_file(EXAMPLES / name)
    found: dict[str, object] = {"content": meaning_hash(spec)}
    if isinstance(spec, SceneSpec):
        found["layers"] = _patterns(spec)
    if isinstance(spec, RunSpec):
        if name == "car_park.run.yaml":  # its 3D models are not in a checkout: not looked for
            assert spec.sensor.path is not None
            bundle = SimpleNamespace(
                run=spec,
                scene=load_file(EXAMPLES / spec.scene.path),
                sensor=load_file(EXAMPLES / spec.sensor.path),
                atmosphere=load_preset("atmosphere", spec.atmosphere.preset or ""),
            )
        else:
            bundle = load_run_bundle(EXAMPLES / name)
        found["input"] = _input(bundle, spec.samples_per_pixel)
    return found


def _recipe(name: str) -> dict[str, object]:
    recipe, parameters = RECIPES[name]
    scene = load_text(recipe_document(recipe, parameters).text, kind="scene")
    assert isinstance(scene, SceneSpec)
    run = load_text(json.dumps(RECIPE_RUN), text_format="json", kind="run")
    bundle = SimpleNamespace(
        run=run,
        scene=scene,
        sensor=load_preset("sensor", "sentinel2a_msi"),
        atmosphere=load_preset("atmosphere", "midlatitude_summer_clear"),
    )
    return {"content": meaning_hash(scene), "layers": _patterns(scene), "input": _input(bundle, 64)}


def _examples() -> list[str]:
    return sorted(p.relative_to(EXAMPLES).as_posix() for p in EXAMPLES.rglob("*.yaml"))


def _pinned() -> dict[str, Any]:
    return dict(json.loads(PINNED.read_text(encoding="utf-8")))


def test_every_example_and_recipe_is_pinned() -> None:
    assert sorted(_pinned()) == sorted([*_examples(), *(f"recipe:{n}" for n in RECIPES)]), (
        "add the new example to pinned_hashes.json: python tests/specs/test_pinned_hashes.py"
    )


@pytest.mark.parametrize("name", _examples())
def test_an_example_hashes_as_on_main(name: str) -> None:
    pinned = _pinned()[name]
    assert _document(name) == pinned
    # and again: the scene of a run document now comes from the cache of validated scenes
    # (loading a file of any other kind validates each time)
    assert _document(name) == pinned


@pytest.mark.parametrize("name", sorted(RECIPES))
def test_a_recipe_scene_hashes_as_on_main(name: str) -> None:
    pinned = _pinned()[f"recipe:{name}"]
    assert _recipe(name) == pinned


def main() -> None:
    found = {name: _document(name) for name in _examples()}
    found |= {f"recipe:{name}": _recipe(name) for name in sorted(RECIPES)}
    PINNED.write_text(json.dumps(found, indent=1, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
