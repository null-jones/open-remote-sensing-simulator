"""The preview and the 3D view of the Studio take every layout (WP-1.13k)."""

import pytest

from orss.scene.recipes import car_park
from orss.scene.recipes.parking.types import TYPES
from orss.scene.recipes.preview import render
from orss.scene.spec import SceneSpec
from orss.services.scene3d.view import view_of


def _scene(layout: str) -> SceneSpec:
    """A site of this type with a flat-roofed building, if the type has them at all."""
    for seed in range(20):
        document = car_park(None, bays=40, layout=layout, seed=seed)
        if any(name.startswith("building_") for name in document["objects"]):
            break
    return SceneSpec.model_validate(document)


@pytest.mark.parametrize("layout", sorted(TYPES))
def test_wp113k_every_layout_draws_in_the_preview_and_the_3d_view(layout: str) -> None:
    scene = _scene(layout)
    picture = render(scene, (-20.0, -20.0, 20.0, 20.0), pixel_m=1.0)
    assert picture.shape == (40, 40, 3)
    view = view_of(
        scene, name="s", run=None, revision="r", mesh_bounds={}, texture_px=64, coarse=True
    )
    assert view is not None
