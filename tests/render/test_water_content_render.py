"""WP-8.5a: what a scene document puts in the water reaches the rendered picture."""

from __future__ import annotations

import numpy as np
import pytest
from tests.render.render_helpers import WL
from tests.render.test_water import image, look
from tests.render.test_water_column import _fresnel

from orss.render.scene import compile_scene
from orss.render.water_column import SUN
from orss.render.water_document import document_optics
from orss.render.water_solver import water_column
from orss.scene.spec.models import SceneSpec

pytest.importorskip("embreex", reason="the 'render' extra is not installed")

DEPTH_M = 500.0


def scene(preset: str) -> SceneSpec:
    return SceneSpec.model_validate(
        {
            "kind": "scene",
            "schema_version": 0,
            "sun": {"type": "angles", "solar_zenith_deg": 30, "solar_azimuth_deg": 180},
            "ground": {"material": "floor"},
            "materials": {"floor": {"reflectance": 0.3}},
            "water": {"preset": preset, "bottom": {"depth": DEPTH_M}},
        }
    )


def test_the_picture_of_a_river_mouth_differs_from_pure_water_as_its_optics_say() -> None:
    seen, said = {}, {}
    for preset in ("pure_water", "river_mouth"):
        spec = scene(preset)
        assert spec.water is not None
        optics = document_optics(spec.water)
        compiled = compile_scene(spec)
        assert compiled.water is not None
        assert compiled.water.optics.digest() == optics.digest()
        seen[preset] = image(look(compiled, 0.0, sun=(30.0, 180.0)))[0][1, 2]
        # the column of those optics behind Fresnel's law, straight down
        n = optics.evaluate(WL)[1]
        through = np.array([(1.0 - _fresnel(1.0, float(i))) / float(i) ** 2 for i in n])
        said[preset] = (
            through * water_column(optics, WL, 30.0).below(SUN, DEPTH_M, 0.0, 0.0, 0.3)[0]
        )
    difference = seen["river_mouth"] - seen["pure_water"]
    assert difference == pytest.approx(said["river_mouth"] - said["pure_water"], rel=2e-3, abs=1e-6)
    # and it is no small one: muddy water is far brighter at 550 nm
    assert seen["river_mouth"][1] > 5 * seen["pure_water"][1]
