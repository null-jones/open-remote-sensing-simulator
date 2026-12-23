"""WP-2.14k2: what of a building's roof the index carries, and what it refuses."""

import base64
import zlib

import numpy as np
import pytest

from orss.scene.recipes import roof_input

SLOTS = ("roof.tile", "wall.brick")


def _mesh(height_m: float) -> roof_input.RoofMesh:
    """A roof triangle at 3 m and a wall triangle whose centre is at ``height_m``."""
    vertices = np.array(
        [[0, 0, 3], [1, 0, 3], [0, 1, 3], [0, 0, height_m], [1, 0, height_m], [0, 1, height_m]],
        dtype=np.float64,
    )
    faces = np.arange(6).reshape(2, 3)
    return roof_input.RoofMesh(vertices, faces, np.array([0, 1]), SLOTS, np.zeros((0, 3)))


@pytest.mark.parametrize(("height_m", "kept"), [(5.0, 1), (1.0, 0)])
def test_only_what_is_higher_than_the_roof_is_carried(height_m: float, kept: int) -> None:
    held = roof_input.encode(_mesh(height_m), ("roof.tile",))
    assert held is not None
    found = roof_input.decode(held)
    assert found.slots == ("roof.tile",)
    np.testing.assert_array_equal(found.vertices, _mesh(height_m).vertices[:3])
    assert len(found.above) == kept


def test_a_roof_that_cannot_be_carried_exactly_is_left_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert roof_input.encode(_mesh(5.0), ("roof.none",)) is None
    inexact = _mesh(5.0)
    inexact.vertices[0, 0] = 0.1  # not a float32
    assert roof_input.encode(inexact, ("roof.tile",)) is None
    monkeypatch.setattr(roof_input, "MAX_ENCODED_BYTES", 10)
    assert roof_input.encode(_mesh(5.0), ("roof.tile",)) is None


def test_a_roof_input_that_unpacks_too_large_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    held = roof_input.encode(_mesh(5.0), ("roof.tile",))
    assert held is not None
    monkeypatch.setattr(roof_input, "_MAX_DECODED_BYTES", 100)
    large = base64.b64encode(zlib.compress(bytes(1000))).decode("ascii")
    with pytest.raises(ValueError, match="too large"):
        roof_input.decode(held.model_copy(update={"triangles": large}))


def test_a_mesh_without_slots_per_face_has_no_roof_input(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    from orss.render import meshio

    monkeypatch.setattr(meshio, "load_mesh", lambda data, name: SimpleNamespace(face_slot=None))
    assert roof_input.from_mesh(b"", "model.glb") is None
