"""Closed-form checks on the instanced route (WP-1.18): every mesh is instanced, so the plate,
the leaf sheet, the furnace sphere and the swept shadow are traced through two levels."""

from __future__ import annotations

import pytest
from tests.render.test_extruded_polygons import (
    test_the_shadow_of_an_l_shaped_building_is_the_swept_outline as shadow_outline,
)
from tests.render.test_leaves import test_a_leaf_sheet_over_ground_matches_the_closed_form as leaf
from tests.render.test_renderer import test_a_plate_is_exact_and_labelled as plate
from tests.render.test_tiles import (
    test_the_coarsest_spheres_lose_less_than_0_3_per_cent_in_a_white_furnace as furnace,
)

from orss.render import intersect, renderer

pytest.importorskip("embreex", reason="the 'render' extra is not installed")


@pytest.fixture
def routes(monkeypatch):
    """Instance everything, and note which route each renderer took."""
    monkeypatch.setattr(intersect, "FLAT_TRIANGLES", 0)
    monkeypatch.setattr(intersect, "MIN_SAVED_TRIANGLES", 0)
    monkeypatch.setattr(intersect, "MIN_COPIES", 1)
    taken: list[str] = []
    make = renderer.make_intersector

    def noted(geometry, backend="auto"):
        found = make(geometry, backend)
        taken.append(found.name)
        return found

    monkeypatch.setattr(renderer, "make_intersector", noted)
    yield taken
    assert taken
    assert set(taken) <= {"embree-instanced", "empty"}
    assert "embree-instanced" in taken


def test_a_plate(routes):
    plate()


def test_a_leaf_sheet(routes):
    leaf()


def test_a_white_furnace(routes):
    furnace(0.5)


@pytest.mark.parametrize("azimuth", [135.0, 225.0])
def test_the_length_of_a_shadow(routes, azimuth):
    shadow_outline(azimuth)
