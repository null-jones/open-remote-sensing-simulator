import math

import numpy as np
import pytest
from validation.l1.cases import oblique_box
from validation.l1.geometry import View

from orss.render.geometry import (
    AlphaMask,
    Geometry,
    Instance,
    TriangleMesh,
    box_mesh,
    cylinder_mesh,
    plane_mesh,
    sphere_mesh,
    transform_matrix,
)
from orss.render.materials import Texture


def _faces(mesh: TriangleMesh) -> tuple[np.ndarray, np.ndarray]:
    p = mesh.vertices[mesh.faces]
    n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    return p, n


@pytest.mark.parametrize(
    ("mesh", "area", "volume"),
    [
        (box_mesh(), 6.0, 1.0),
        (sphere_mesh(3), 4 * math.pi, 4 / 3 * math.pi),
        (cylinder_mesh(), 4 * math.pi, math.pi),
    ],
)
def test_primitives_are_closed_and_face_outwards(mesh, area, volume):
    p, n = _faces(mesh)
    assert 0.5 * np.linalg.norm(n, axis=1).sum() == pytest.approx(area, rel=2e-2, abs=0)
    assert np.einsum("ij,ij->i", p[:, 0], n).sum() / 6 == pytest.approx(volume, rel=2e-2, abs=0)
    assert np.all(np.einsum("ij,ij->i", p.mean(axis=1), n) > 0)


def test_plane_faces_up():
    _, n = _faces(plane_mesh())
    assert np.all(n[:, 2] > 0)


def test_transform_is_scale_then_x_y_z_rotation_then_translation():
    matrix = transform_matrix((1, 2, 3), (90, 0, 90), (2, 3, 4))
    # (0, 1, 0) -> scaled (0, 3, 0) -> about x (0, 0, 3) -> about z unchanged
    np.testing.assert_allclose(matrix @ [0, 1, 0, 1], [1, 2, 6], atol=1e-12)
    np.testing.assert_allclose(matrix @ [1, 0, 0, 1], [1, 4, 3], atol=1e-12)


def test_box_corners_agree_with_the_validation_geometry():
    case = oblique_box()
    item = case.scene.objects["box"]
    t = item.transform
    matrix = transform_matrix(t.translation_m, t.rotation_deg, t.scale)
    matrix[:, :3] *= item.geometry.size_m
    corners = box_mesh().vertices @ matrix[:, :3].T + matrix[:, 3]
    view = View(4, 4, 1.0)
    assert view is not None
    low, high = corners.min(axis=0), corners.max(axis=0)
    c, s = math.cos(math.radians(20)), math.sin(math.radians(20))
    half = np.array([2 * c + 3 * s, 2 * s + 3 * c, 4]) / 2
    np.testing.assert_allclose(low, np.array([0.5, 0, 2]) - half, atol=1e-12)
    np.testing.assert_allclose(high, np.array([0.5, 0, 2]) + half, atol=1e-12)


def test_surface_points_normals_and_texture_coordinates():
    sphere = sphere_mesh(3)
    matrix = transform_matrix((10, 0, 0), (0, 0, 0), (1, 1, 2))  # an ellipsoid
    geometry = Geometry([sphere, plane_mesh()], [
        Instance(0, matrix, (7,)),
        Instance(1, transform_matrix((0, 0, 1)), (3,)),
    ], origin_m=np.array([10.0, 0, 0]))  # fmt: skip
    face = np.arange(0, len(sphere.faces), 17)
    u = np.full(len(face), 0.3, np.float32)
    v = np.full(len(face), 0.2, np.float32)
    surface = geometry.surface(np.zeros(len(face), int), face, u, v)
    p = surface.point  # relative to the origin: the ellipsoid is centred on it
    gradient = p / np.array([1.0, 1.0, 4.0])
    gradient /= np.linalg.norm(gradient, axis=1, keepdims=True)
    # smooth normals follow the ellipsoid, facet normals only roughly
    assert np.sum(surface.shading * gradient, axis=1).min() > 0.9999
    assert np.sum(surface.geometric * gradient, axis=1).min() > 0.98
    assert set(surface.material) == {7}
    flat = geometry.surface(np.array([1]), np.array([0]), u[:1], v[:1])
    np.testing.assert_allclose(flat.uv[0], flat.point[0, :2] + [10, 0] + [0.5, 0.5], atol=1e-6)
    assert flat.material[0] == 3
    assert geometry.n_triangles == len(sphere.faces) + 2
    low, high = geometry.bounds()
    assert high[2] == pytest.approx(2.0, abs=0.01)
    assert low[0] == pytest.approx(-10.5)


def test_alpha_mask_coverage():
    mask = AlphaMask(Texture(np.array([[1.0, 0.0]])), 0.5)
    mesh = plane_mesh()
    cut = TriangleMesh(mesh.vertices, mesh.faces, uvs=mesh.uvs, masks=(mask,),
                       face_mask=np.zeros(2, int))  # fmt: skip
    geometry = Geometry([cut], [Instance(0, transform_matrix(), (0,))])
    face = np.array([0, 0])
    covered = geometry.covered(np.zeros(2, int), face, np.array([0.1, 0.9]), np.array([0.05, 0.05]))
    assert covered.tolist() == [True, False]


@pytest.mark.parametrize(
    "bad",
    [
        {"vertices": np.zeros((3, 2))},
        {"faces": np.zeros((0, 3), int)},
        {"faces": np.array([[0, 1, 5]])},
        {"face_slot": np.array([1])},
        {"face_mask": np.array([0])},
    ],
)
def test_mesh_refusals(bad):
    arguments = {"vertices": np.eye(3), "faces": np.array([[0, 1, 2]]), **bad}
    with pytest.raises(ValueError, match=r"must|indices"):
        TriangleMesh(**arguments)


def test_instance_needs_a_material_per_slot():
    with pytest.raises(ValueError, match="one material"):
        Geometry([plane_mesh()], [Instance(0, transform_matrix(), ())])
