"""Every recipe and example, and which of them the Rust loop does not trace (WP-1.16d3, CR-4).

``python -m tests.render.rust_scenes --write`` writes the table of docs/development/rust.md from
:data:`NOT_IN_THE_LOOP`; tests/render/test_rust_scenes.py fails where either is stale.
"""

from __future__ import annotations

import functools
import hashlib
import os
import sys
import typing
from collections.abc import Callable
from pathlib import Path

import numpy as np
import yaml
from tests.example_models import needs_models

from orss.render.materials import Curve
from orss.render.scene import RenderScene, compile_scene
from orss.scene.spec.models import SceneSpec
from orss.services.recipes import RECIPES
from orss.services.specs.crosscheck import expand_scene

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ROOT / "examples" / "scenes"
PAGE = ROOT / "docs" / "development" / "rust.md"
BEGIN = "<!-- rust-scenes: begin (python -m tests.render.rust_scenes --write) -->\n"
END = "<!-- rust-scenes: end -->\n"

#: The scenes of :func:`scenes` that the Python tracer traces whole, and why
#: (``rust_loop.UNSUPPORTED_FEATURES``). Everything else is traced by the loop.
NOT_IN_THE_LOOP: dict[str, tuple[str, ...]] = dict.fromkeys(
    (
        "pool",
        "pool water=clear_sea",
        "pool water=coastal",
        "pool water=river_mouth",
        "pool water=green_lake",
        "pool water=cyanobacteria_bloom",
        "pool water=bog_lake",
        "example pool",
    ),
    ("water",),
) | {
    # the windows of the shapes that stand in for vehicles without an asset library
    "car_park glossy=True": ("glass or bare metal",),
    # coated paint is a gloss
    "car_park car_paint=coated": ("gloss",),
    "container_terminal car_paint=coated": ("gloss",),
}

#: a folder holding the published models (``assets/``) of the examples that place them
EXAMPLE_MODELS = "ORSS_EXAMPLE_MODELS"


class Resolver:
    """Spectra made up for the test: one dim value from each class or id, so that no recipe's
    brightening takes a reflectance above 1."""

    def draw(self, class_id: str, rng: np.random.Generator) -> Curve:
        value = round(0.05 + 0.35 * float(rng.random()), 6)
        return Curve(f"{class_id}:{value}", None, np.array([value]))

    def spectrum(self, spectrum_id: str) -> Curve:
        step = hashlib.sha256(spectrum_id.encode()).digest()[0]
        return Curve(spectrum_id, None, np.array([0.05 + 0.35 * step / 255]))


def models_missing(name: str) -> bool:
    """Whether ``name`` is an example that places published models and there are none."""
    example = name.removeprefix("example ")
    return example != name and needs_models(example) and not os.environ.get(EXAMPLE_MODELS)


def _recipe(name: str, **values: object) -> tuple[SceneSpec, Path | None]:
    return SceneSpec.model_validate(RECIPES[name].build(None, **values)), None


#: what a choice cannot stand without
NEEDS: dict[tuple[str, object], dict[str, object]] = {
    ("layout", "large"): {"lot_width_m": 120.0, "lot_depth_m": 100.0},
}


def _example(path: Path) -> tuple[SceneSpec, Path | None]:
    return SceneSpec.model_validate(yaml.safe_load(path.read_text("utf-8"))), path.parent


def scenes() -> dict[str, Callable[[], tuple[SceneSpec, Path | None]]]:
    """Name to (document, its folder): each recipe as it stands, with each other choice of each
    of its parameters that is a choice or a switch, and each example scene. A new one of these
    is here without being listed."""
    found: dict[str, Callable[[], tuple[SceneSpec, Path | None]]] = {}
    for name, recipe in RECIPES.items():
        found[name] = functools.partial(_recipe, name)
        for key, field in recipe.params.model_fields.items():
            if typing.get_origin(field.annotation) is typing.Literal:
                others = [v for v in typing.get_args(field.annotation) if v != field.default]
            elif field.annotation is bool:
                others = [not field.default]
            else:
                continue
            for value in others:
                found[f"{name} {key}={value}"] = functools.partial(
                    _recipe, name, **{key: value}, **NEEDS.get((key, value), {})
                )
    for path in sorted(EXAMPLES.glob("*.yaml")):
        found[f"example {path.stem}"] = functools.partial(_example, path)
    return found


@functools.lru_cache(maxsize=4)
def compiled(name: str) -> RenderScene:
    """The scene compiled with made-up spectra, without an asset library or material pack."""
    document, folder = scenes()[name]()
    if name.startswith("example ") and needs_models(name.removeprefix("example ")):
        folder = Path(os.environ[EXAMPLE_MODELS])
    expanded = expand_scene(document, folder or ROOT)
    return compile_scene(expanded, seed=1, resolver=Resolver(), assets_dir=folder)


def table() -> str:
    """The table of docs/development/rust.md."""
    rows = ["| Scene | In the Rust loop | Kept out by |", "|---|---|---|"]
    for name in scenes():
        why = NOT_IN_THE_LOOP.get(name, ())
        rows.append(f"| `{name}` | {'no' if why else 'yes'} | {', '.join(why)} |")
    return "\n".join(rows) + "\n"


def written(page: str) -> str:
    """``page`` with the table between its two marks replaced by :func:`table`."""
    before, rest = page.split(BEGIN)
    _, after = rest.split(END)
    return f"{before}{BEGIN}{table()}{END}{after}"


if __name__ == "__main__":
    if sys.argv[1:] != ["--write"]:
        sys.exit("usage: python -m tests.render.rust_scenes --write")
    PAGE.write_text(written(PAGE.read_text("utf-8")), "utf-8")
