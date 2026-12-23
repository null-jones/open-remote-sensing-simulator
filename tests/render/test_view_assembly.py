"""WP-1.14d: assembly with the view of each pixel."""

from __future__ import annotations

import math

import numpy as np
import pytest
from numpy.typing import NDArray
from tests.atmosphere.test_views import GAS_GRID, STATE, gas_backend

from orss.atmosphere import (
    AtmosphereTables,
    DiscreteOrdinatesBackend,
    SunViewGeometry,
    ViewNode,
    synthetic_solar_irradiance,
    view_stencil,
)
from orss.core import SpectralGrid
from orss.render.assembly import (
    Environment,
    ReflectanceBackground,
    assemble_block,
    environment_from,
)
from orss.render.camera import Camera
from orss.render.transfer import TransferBlock
from orss.render.view_assembly import ViewAssembler
from orss.render.view_geometry import (
    CONTROL_SPACING_DEG,
    control_directions,
    pixel_geometry,
)

PIXELS = 128
REFLECTANCE = 0.2
SUN_ZENITH_DEG, SUN_AZIMUTH_DEG = 45.0, 100.0
GRID = SpectralGrid([450.0, 670.0, 1650.0])
BACKEND = DiscreteOrdinatesBackend(synthetic_solar_irradiance())
#: a drone at 120 m looking 35 degrees off nadir away from the sun, 59 degrees from corner to
#: corner; a pixel spans 0.3 degrees, so a control cell holds about three
CAMERA = Camera(PIXELS, PIXELS, 0.75, 120.0, 35.0, 280.0, projection="perspective")


def _geometry(zenith_deg: float, azimuth_deg: float) -> SunViewGeometry:
    return SunViewGeometry(
        solar_zenith_deg=SUN_ZENITH_DEG,
        solar_azimuth_deg=SUN_AZIMUTH_DEG,
        view_zenith_deg=zenith_deg,
        view_azimuth_deg=azimuth_deg % 360.0,
        earth_sun_distance_au=1.0,
        sensor_altitude_m=120.0,
    )


def _uniform(
    tables: AtmosphereTables, rows: int, cols: int, row: int = 0, col: int = 0
) -> tuple[TransferBlock, ReflectanceBackground]:
    """The transfer of a flat, open, Lambertian ground, exactly, and surroundings like it."""
    factors = [basis.horizontal_irradiance_factor for basis in tables.sky_bases]
    mu0 = math.cos(math.radians(SUN_ZENITH_DEG))
    nm = tables.grid.wavelength_nm
    direct = REFLECTANCE * mu0 / math.pi
    sky = np.array([REFLECTANCE * f / math.pi for f in factors])
    block = TransferBlock(
        wavelength_nm=nm,
        k_dir=np.full((rows, cols, nm.size), direct),
        k_sky=np.broadcast_to(sky[:, None, None, None], (len(sky), rows, cols, nm.size)).copy(),
        row_offset=row,
        col_offset=col,
    )
    around = ReflectanceBackground(
        name="same", wavelength_nm=nm, reflectance=np.full(nm.size, REFLECTANCE)
    )
    return block, around


class _Frame:
    def __init__(self, backend: DiscreteOrdinatesBackend, grid: SpectralGrid) -> None:
        self.backend, self.grid = backend, grid
        u, v, zenith, azimuth = control_directions(CAMERA)
        nodes: set[ViewNode] = set()
        for z, a in zip(zenith.ravel(), azimuth.ravel(), strict=True):
            nodes.update(n for n, _ in view_stencil(float(z), float(a) - SUN_AZIMUTH_DEG))
        self.lattice = backend.compute_views(STATE, _geometry(0.0, 0.0), grid, sorted(nodes))
        self.centre = backend.compute(STATE, _geometry(35.0, 280.0), grid)
        _, around = _uniform(self.centre, 1, 1)
        self.environment: Environment = environment_from(
            self.centre, around, image_shape=(PIXELS, PIXELS)
        )
        self.assembler = ViewAssembler(
            self.lattice, self.centre, self.environment, u, v, zenith, azimuth
        )
        block, _ = _uniform(self.centre, PIXELS, PIXELS)
        self.radiance: NDArray[np.float64] = self.assembler.assemble(block)

    def direct(self, row: int, col: int) -> NDArray[np.float64]:
        """The same pixel from a solution of the atmosphere at its own angles."""
        seen = pixel_geometry(CAMERA, slice(row, row + 1), 0.0, SUN_ZENITH_DEG, SUN_AZIMUTH_DEG)
        view = _geometry(float(seen.view_zenith_deg[0, col]), float(seen.view_azimuth_deg[0, col]))
        tables = self.backend.compute(STATE, view, self.grid)
        block, around = _uniform(tables, 1, 1)
        environment = environment_from(tables, around, image_shape=(1, 1))
        return assemble_block(block, tables, environment).radiance_w_m2_sr_nm[0, 0]


@pytest.fixture(scope="module")
def clear() -> _Frame:
    return _Frame(BACKEND, GRID)


@pytest.fixture(scope="module")
def gas() -> _Frame:
    # lines strong enough that leaving out the change of the gas products with the view (q = 1
    # in the module's terms) puts a pixel 2 percent off, four times the tolerance
    return _Frame(gas_backend(strength=30.0), GAS_GRID)


@pytest.mark.parametrize("name", ["clear", "gas"])
def test_each_pixel_of_uniform_ground_is_what_its_own_view_gives(
    name: str, request: pytest.FixtureRequest
) -> None:
    frame: _Frame = request.getfixturevalue(name)
    block, around = _uniform(frame.centre, 1, 1)
    one_view = assemble_block(
        block, frame.centre, environment_from(frame.centre, around, image_shape=(1, 1))
    ).radiance_w_m2_sr_nm[0, 0]
    worst = 0.0
    for row, col in [(0, 0), (0, 127), (127, 0), (127, 127), (63, 64), (29, 105), (94, 11)]:
        truth = frame.direct(row, col)
        np.testing.assert_allclose(frame.radiance[row, col], truth, rtol=5e-3, atol=0)
        worst = max(worst, float(np.max(np.abs(one_view / truth - 1.0))))
    assert worst > 1e-2  # one view for the frame would be twice the tolerance off


@pytest.mark.parametrize("name", ["clear", "gas"])
def test_no_control_grid_shows_in_the_image(name: str, request: pytest.FixtureRequest) -> None:
    """Between neighbouring pixels of uniform ground the slope of the radiance changes by less
    than 0.05 percent of the radiance, on the cell borders of the control grid as anywhere."""
    frame: _Frame = request.getfixturevalue(name)
    mean = frame.radiance.mean((0, 1))
    for axis in (0, 1):
        second = np.abs(np.diff(frame.radiance, 2, axis=axis)) / mean
        assert second.max() < 5e-4


@pytest.mark.parametrize(("name", "rtol"), [("clear", 1e-12), ("gas", 1e-3)])
def test_at_one_view_it_is_the_ordinary_assembly(
    name: str, rtol: float, request: pytest.FixtureRequest
) -> None:
    """At a node, with the centre's view somewhere else: exact without gas lines, where only
    ``T_up`` and the added light change with the view."""
    frame: _Frame = request.getfixturevalue(name)
    tables = next(iter(frame.lattice.values()))
    z, a = tables.geometry.view_zenith_deg, tables.geometry.view_azimuth_deg
    u = v = np.array([0.0, float(PIXELS)])
    one = ViewAssembler(
        frame.lattice,
        frame.centre,
        frame.environment,
        u,
        v,
        np.full((2, 2), z),
        np.full((2, 2), a),
    )
    block, around = _uniform(frame.centre, 3, 5)
    environment = environment_from(tables, around, image_shape=(PIXELS, PIXELS))
    ordinary = assemble_block(block, tables, environment).radiance_w_m2_sr_nm
    np.testing.assert_allclose(one.assemble(block), ordinary, rtol=rtol, atol=0)


def test_tiles_give_the_same_radiance(clear: _Frame) -> None:
    parts = np.empty_like(clear.radiance)
    for row, col, rows, cols in [(80, 0, 48, 128), (0, 0, 80, 29), (0, 29, 80, 99)]:
        block, _ = _uniform(clear.centre, rows, cols, row, col)
        parts[row : row + rows, col : col + cols] = clear.assembler.assemble(block)
    np.testing.assert_allclose(parts, clear.radiance, rtol=1e-13, atol=0)


def test_control_points_are_at_most_one_degree_apart() -> None:
    """ADR-0005: the blend between control points was measured at this spacing."""
    assert CONTROL_SPACING_DEG == 1.0


def test_a_pixel_takes_the_terms_at_its_centre(clear: _Frame) -> None:
    """Control points at the corners of a 2 x 2 image, two views side by side: the centres of
    the columns are a quarter and three quarters of the way, not at the pixels' edges."""
    lines = np.array([0.0, 2.0])
    views = [(10.0, 100.0), (40.0, 100.0)]

    def assembler(left: tuple[float, float], right: tuple[float, float]) -> ViewAssembler:
        zenith = np.array([[left[0], right[0]]] * 2)
        azimuth = np.array([[left[1], right[1]]] * 2)
        nodes: set[ViewNode] = set()
        for z, a in (left, right):
            nodes.update(n for n, _ in view_stencil(z, a - SUN_AZIMUTH_DEG))
        lattice = clear.backend.compute_views(
            STATE, _geometry(0.0, 0.0), clear.grid, sorted(nodes)
        )
        return ViewAssembler(
            lattice, clear.centre, clear.environment, lines, lines, zenith, azimuth
        )

    block, _ = _uniform(clear.centre, 2, 2)
    left, right = (assembler(view, view).assemble(block) for view in views)
    both = assembler(views[0], views[1]).assemble(block)
    for column, share in enumerate((0.25, 0.75)):
        expected = (1.0 - share) * left[:, column] + share * right[:, column]
        np.testing.assert_allclose(both[:, column], expected, rtol=1e-12, atol=0)
    assert np.max(np.abs(right / left - 1.0)) > 1e-3  # the two views differ, far above the 1e-12
