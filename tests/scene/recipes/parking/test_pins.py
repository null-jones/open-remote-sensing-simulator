"""The documents of the layouts other than ``large`` are what they were before WP-2.11l."""

import hashlib
import json

import pytest

from orss.scene.recipes import car_park
from orss.scene.spec.models import SceneSpec
from orss.specs import hashing

# computed with the code of the main branch before WP-2.11l, for 30 uk bays and seed 1
PINNED = {
    "rows": "ffec4fd324fcdac2",
    "blocks": "4c25b7453de3af21",
    "angled": "456727d69fda78e8",
    "l_shape": "501b279b8f6d3e68",
    "ring": "3426d10e5f802cf3",
    "strip": "9a4ab53d8f42530d",
    "roadside": "039203dd435e2d7f",
}


@pytest.mark.parametrize("layout", PINNED)
def test_wp211l_c4_a_document_of_the_other_layouts_keeps_its_hash(layout: str) -> None:
    scene = SceneSpec.model_validate(car_park(layout=layout, bays=30, standard="uk", seed=1))
    form = json.dumps(hashing.hashed_form(scene, hashing.INPUT_HASH), sort_keys=True)
    assert hashlib.sha256(form.encode()).hexdigest()[:16] == PINNED[layout]
