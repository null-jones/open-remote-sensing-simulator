"""The plan stays small, effects cope with runs that cannot be loaded, messages are rounded."""

import io

import numpy as np
from PIL import Image

from orss.services.geometry import plan
from orss.services.specs.crosscheck import _down, _near, _up


def test_a_busy_plan_is_reduced_to_the_size_limit() -> None:
    noise = np.random.default_rng(1).integers(0, 256, (800, 1140, 3), dtype=np.uint8)
    data = plan._png(Image.fromarray(noise))
    assert len(data) <= plan.MAX_PLAN_BYTES
    assert Image.open(io.BytesIO(data)).format == "PNG"


def test_wavelengths_in_messages_are_rounded_outwards() -> None:
    assert (_down(387.2537), _up(412.7462)) == ("387.2", "412.8")
    assert (_down(400.00000000001), _up(400.00000000001)) == ("400", "400")
    assert _near(664.6000000001) == "664.6"
    assert _up(100000.0) == "100000"
