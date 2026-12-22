"""WP-1.13a item 5: the preview draws layered stacks top down."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from orss.errors import InvalidSurfaceParameterError
from orss.scene.surface import Uniform
from orss.scene.surface.preview import PreviewBase, PreviewLayer, main, render


def test_render_mixes_layers_over_the_base() -> None:
    base = PreviewBase(((0, 0, 0),))
    top = PreviewLayer((255, 255, 255), Uniform(0.5))
    image = render(base, [top], (1.0, 0.5), pixel_m=0.1)
    assert image.shape == (5, 10, 3)
    # Half white in linear light: 255 * 0.5 ** (1 / 2.2) = 186.1.
    assert np.abs(image.astype(int) - 186).max() <= 1
    plain = render(base, [], (1.0, 0.5), pixel_m=0.1)
    assert plain.max() == 0


def test_render_is_north_up() -> None:
    class North:
        def evaluate(self, points_m: np.ndarray) -> np.ndarray:
            return (np.asarray(points_m)[:, 1] > 1.0).astype(np.float64)

    image = render(PreviewBase(((0, 0, 0),)), [PreviewLayer((200, 0, 0), North())], (1.0, 2.0), 0.5)
    assert image[0, 0, 0] == 200
    assert image[-1, 0, 0] == 0


def test_render_rejects_bad_arguments() -> None:
    with pytest.raises(InvalidSurfaceParameterError, match="samples"):
        render(PreviewBase(((0, 0, 0),)), [], (1.0, 1.0), samples=0)


def test_demonstrations_are_written(tmp_path: Path) -> None:
    main([str(tmp_path), "0.5"])
    with Image.open(tmp_path / "car_park.png") as car_park:
        assert car_park.size == (80, 63)
        assert np.asarray(car_park).std() > 3  # not a flat picture
    with Image.open(tmp_path / "lawn.png") as lawn:
        assert lawn.size == (80, 80)
        assert np.asarray(lawn).std() > 3
