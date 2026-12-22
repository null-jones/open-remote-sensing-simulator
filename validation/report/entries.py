"""The tests the report can run: each L1 case and each check, with its description.

The order fixes each test's random seed, so add new ones at the end of their list.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

from validation.l1 import cases
from validation.l1.cases import Case
from validation.l1.radiometry import gradient_sky, lobe_sky

#: tests of ``--quick``: cheap ones that between them use the sun, the sky and shadows
QUICK = (
    "horizontal_plate_30",
    "tilted_plate_south_east_sun",
    "white_furnace",
    "shadow_edge",
    "diagonal_mixture_45",
    "orientation_scene",
    "sky_superposition",
)


@dataclass(frozen=True)
class Entry:
    """One test.

    Attributes:
        id: unique name, used by ``--case``.
        tests: what is tested, in plain words.
        build: the case to render.
        check: ``None`` for a scene case, else which check of ``validation.l1.checks``.
    """

    id: str
    tests: str
    build: Callable[[], Case]
    check: str | None = None
    #: show the direct-sun quantity as a line of its own, then the sky
    direct_sun_line: bool = False
    #: why this test cannot see an error of 1%, where it cannot
    limit: str = ""
    #: renders of each side of a check (a scene case states its own)
    renders: int = 16


def _plates(size: int = 24) -> Case:
    case = cases.perpendicular_plates()
    return case.with_view(replace(case.view, rows=size, columns=size))


def reciprocity_plates(projection: str) -> Case:
    """The two plates for a reciprocity check.

    With perspective the check allows for the asymmetry, about object size over altitude, so
    the camera is put at 5 km (0.2% allowed; 15% at the 50 m of the scene case).
    """
    case = _plates()
    altitude_m = 5000.0 if projection == "perspective" else case.view.altitude_m
    view = replace(case.view, projection=projection, altitude_m=altitude_m)  # type: ignore[arg-type]
    return case.with_view(view)


def _sum_of_suns() -> Case:
    return replace(_plates(8), sky=cases.SKIES)


SUPERPOSED_SKIES = (gradient_sky(90), lobe_sky(40, 200))
RECIPROCAL_DIRECTION = (25.0, 60.0)

CASES = (
    Entry(
        "horizontal_plate_0",
        "Flat grey ground, sun straight overhead: brightness from sun and sky",
        lambda: cases.horizontal_plate(0.0),
        direct_sun_line=True,
    ),
    Entry(
        "horizontal_plate_30",
        "Flat grey ground, sun 30 degrees from overhead",
        lambda: cases.horizontal_plate(30.0),
        direct_sun_line=True,
    ),
    Entry(
        "horizontal_plate_60",
        "Flat grey ground, sun 60 degrees from overhead",
        lambda: cases.horizontal_plate(60.0),
        direct_sun_line=True,
    ),
    Entry(
        "horizontal_plate_80",
        "Flat grey ground, low sun (80 degrees from overhead)",
        lambda: cases.horizontal_plate(80.0),
        direct_sun_line=True,
    ),
    Entry(
        "tilted_plate_south_east_sun",
        "A tilted plate, sun in the south-east: the angle of the surface to sun and sky",
        lambda: cases.tilted_plate(),
        direct_sun_line=True,
    ),
    Entry(
        "tilted_plate_west_sun",
        "The same tilted plate, sun in the west-south-west",
        lambda: cases.tilted_plate(solar_azimuth_deg=250.0),
        direct_sun_line=True,
    ),
    Entry(
        "tilted_plate_steep",
        "A steep plate (70 degrees) under a lower sun",
        lambda: cases.tilted_plate(tilt_deg=70.0, solar_azimuth_deg=250.0, solar_zenith_deg=60.0),
        direct_sun_line=True,
    ),
    Entry(
        "white_furnace",
        "Energy conservation: everything white under an even sky must look exactly as bright "
        "as the sky",
        cases.white_open_furnace,
    ),
    Entry(
        "ported_sphere",
        "Many reflections: the inside of a hollow sphere lit through a hole (integrating sphere)",
        cases.ported_sphere,
    ),
    Entry(
        "perpendicular_plates",
        "A floor and a wall that light each other, seen from 45 degrees",
        cases.perpendicular_plates,
    ),
    Entry(
        "coloured_shadow",
        "Colour bleeding: a shaded floor lit only by light reflected from a sunlit wall",
        cases.coloured_shadow,
    ),
    Entry(
        "shadow_edge",
        "Position and darkness of the sharp shadow of a raised slab",
        cases.shadow_edge,
    ),
    Entry(
        "diagonal_mixture_45",
        "Mixed pixels: two materials meeting on a 45 degree line",
        cases.diagonal_mixture,
    ),
    Entry(
        "diagonal_mixture_28",
        "Mixed pixels: two materials meeting on a 28 degree line",
        lambda: cases.diagonal_mixture(28.0),
    ),
    Entry(
        "panel_mosaic",
        "Mixed pixels: 81 panels of four materials with edges inside pixels",
        cases.panel_mosaic,
    ),
    Entry(
        "sloped_receiver_shaded",
        "A sloped plate shaded by a wall: how much of each of three skies it still sees",
        cases.sloped_receiver,
    ),
    Entry(
        "sloped_receiver_sunlit",
        "The same plate and wall with the sun on the other side",
        lambda: replace(cases.sloped_receiver(solar_azimuth_deg=90.0), renders=32),
    ),
    Entry(
        "level_receiver",
        "A level plate beside the wall, under three skies",
        lambda: cases.sloped_receiver(0.0),
    ),
    Entry(
        "open_receiver",
        "A steeply sloped plate in the open, under three skies",
        lambda: cases.sloped_receiver(55.0, 200.0, wall=False),
    ),
    Entry(
        "orientation_scene",
        "The image is the right way round: an L, a post with its shadow, three panels",
        cases.orientation_scene,
        limit="the expected direct-sun image is itself known only to 1.7% of its peak, because "
        "its flat panels are 1 mm thick in height",
    ),
    Entry(
        "oblique_box_faces",
        "A box seen 35 degrees off nadir: brightness and outline of each visible face",
        lambda: cases.oblique_box("box"),
    ),
    Entry(
        "oblique_box_ground",
        "The same view of a black box: the ground it hides and the shadow it casts",
        lambda: cases.oblique_box("ground"),
    ),
)

CHECKS = (
    Entry(
        "sky_superposition",
        "Consistency: rendering a mix of two skies equals mixing the two renderings",
        _plates,
        "superposition",
    ),
    Entry(
        "reflectance_linearity",
        "Consistency: half the reflectance gives half the signal (no reflections between "
        "surfaces in this scene)",
        cases.sloped_receiver,
        "linearity",
        renders=64,
    ),
    Entry(
        "reciprocity_orthographic",
        "Consistency: swapping sun and camera leaves the total light unchanged (parallel rays)",
        lambda: reciprocity_plates("orthographic"),
        "reciprocity",
    ),
    Entry(
        "reciprocity_perspective",
        "Consistency: the same with a perspective camera, 5 km up (perspective itself breaks "
        "the symmetry a little, and that is allowed for)",
        lambda: reciprocity_plates("perspective"),
        "reciprocity",
    ),
    Entry(
        "sky_from_sun",
        "Consistency: the sky result equals the sum of 1024 sun results spread over the sky "
        "(a coarse test)",
        _sum_of_suns,
        "sky_from_sun",
        limit="the sun is sampled over the whole sky and shadows make the result jump with "
        "its direction; 4 times as many suns would only about halve the figure",
    ),
)

ALL = CASES + CHECKS
