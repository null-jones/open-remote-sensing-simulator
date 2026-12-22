"""The top-down preview of a scene."""

from pathlib import Path

import numpy as np
import pytest
from tests.scene.recipes.helpers import spec_of

from orss.errors import InvalidRecipeParameterError
from orss.scene.recipes import car_park, lawn
from orss.scene.recipes.preview import render, save_png


def test_preview_draws_the_scene(tmp_path: Path) -> None:
    spec = spec_of(car_park(bays=8, seed=1, condition=0.4))
    image = render(spec, (-10.0, -8.0, 10.0, 8.0), pixel_m=0.25)
    assert image.shape == (64, 80, 3)
    assert image.dtype == np.uint8
    assert image.std() > 5
    again = render(spec, (-10.0, -8.0, 10.0, 8.0), pixel_m=0.25)
    assert np.array_equal(image, again)
    save_png(image, tmp_path / "p.png")
    assert (tmp_path / "p.png").read_bytes().startswith(b"\x89PNG")
    turf = render(spec_of(lawn(seed=1)), (-8.0, -8.0, 8.0, 8.0), pixel_m=0.5, supersample=2)
    assert turf.shape == (32, 32, 3)


def test_preview_refuses_a_picture_too_large() -> None:
    spec = spec_of(lawn())
    with pytest.raises(InvalidRecipeParameterError) as caught:
        render(spec, (-500.0, -500.0, 500.0, 500.0), pixel_m=0.01)
    assert caught.value.details["parameter"] == "pixel_m"
