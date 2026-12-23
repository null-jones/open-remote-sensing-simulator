"""The level L1 validation cases: a scene document, a camera, and the expected transfer.

Every case is a :class:`Case`. ``case.scene`` is a valid scene document, ``case.oracle()``
the expected per-pixel ``K_dir`` and ``K_sky``. Reflectances differ between the three
channels, so a mix-up of wavelengths or materials shows. ``validation/README.md`` lists what
each case can and cannot find.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from orss.scene.spec import SceneSpec
from validation.l1 import oracles
from validation.l1.furnace import PortedSphere
from validation.l1.geometry import FloatArray, View
from validation.l1.oracles import Oracle, reflectance, sun_direction
from validation.l1.radiometry import ISOTROPIC, SkyShape, gradient_sky, lobe_sky

#: Channel wavelengths. Reflectance tables have nodes here, so interpolation adds nothing.
WAVELENGTH_NM: FloatArray = np.array([450.0, 550.0, 850.0])
BLACK = {"reflectance": {"type": "constant", "value": 0.0}}
#: Height of panels laid on reflecting ground, m.
LIFT_M = 1e-3


@dataclass(frozen=True)
class Case:
    """One validation case.

    Attributes:
        name: identifier.
        scene: the scene document.
        view: the camera.
        sky: sky shapes; ``K_sky`` has one image for each, the first isotropic.
        solver: computes the oracle from the case.
        vertices: most surface reflections in a path that the expected values include;
            ``None`` for all. Set it to the renderer's limit with :meth:`with_vertices`.
            Cases where one reflection is the whole answer ignore it.
        spheres: mesh objects that stand for a ported sphere, by object id.
        wavelength_nm: channels.
        renders: independent renders needed for the image means to see a 1% error.
    """

    name: str
    scene: SceneSpec
    view: View
    solver: Callable[[Case], Oracle]
    sky: tuple[SkyShape, ...] = (ISOTROPIC,)
    vertices: int | None = None
    spheres: Mapping[str, PortedSphere] = field(default_factory=dict)
    wavelength_nm: FloatArray = field(default_factory=lambda: WAVELENGTH_NM.copy())
    renders: int = 16

    def oracle(self) -> Oracle:
        """The expected transfer."""
        return self.solver(self)

    def with_view(self, view: View) -> Case:
        """The same scene seen by another camera."""
        return replace(self, view=view)

    def with_vertices(self, vertices: int | None) -> Case:
        """The same case for a renderer that stops after ``vertices`` reflections."""
        return replace(self, vertices=vertices)

    def write_assets(self, directory: Path) -> None:
        """Write the mesh files the scene document refers to, relative to ``directory``."""
        for name, sphere in self.spheres.items():
            path = directory / getattr(self.scene.objects[name].geometry, "path")  # noqa: B009
            path.parent.mkdir(parents=True, exist_ok=True)
            sphere.write_mesh(path)


def spectrum(blue: float, green: float, infrared: float) -> dict[str, Any]:
    """A material with the given reflectance at the three channels."""
    return {
        "reflectance": {
            "type": "tabulated",
            "wavelength_nm": [400.0, 450.0, 550.0, 850.0, 900.0],
            "values": [blue, blue, green, infrared, infrared],
        }
    }


def make_scene(
    sun: tuple[float, float],
    ground: str,
    materials: dict[str, Any],
    objects: dict[str, tuple[dict[str, Any], dict[str, Any], str]] | None = None,
    name: str = "",
) -> SceneSpec:
    """Build and validate a scene document; objects are ``(geometry, transform, material)``."""
    return SceneSpec.model_validate(
        {
            "kind": "scene",
            "schema_version": 0,
            "metadata": {"name": name or "L1 validation"},
            "sun": {
                "type": "angles",
                "solar_zenith_deg": float(sun[0]),
                "solar_azimuth_deg": float(sun[1]),
            },
            "ground": {"material": ground},
            "materials": materials,
            "objects": {
                key: {
                    "geometry": geometry,
                    "transform": transform,
                    "material": material,
                    "semantic_class": "target",
                    "instance_id": i + 1,
                }
                for i, (key, (geometry, transform, material)) in enumerate((objects or {}).items())
            },
        }
    )


def _plane(x: float, y: float) -> dict[str, Any]:
    return {"type": "plane", "size_m": [float(x), float(y)]}


def _box(x: float, y: float, z: float) -> dict[str, Any]:
    return {"type": "box", "size_m": [float(x), float(y), float(z)]}


def _at(
    x: float, y: float, z: float, rotation_deg: tuple[float, float, float] = (0.0, 0.0, 0.0)
) -> dict[str, Any]:
    return {
        "translation_m": [float(x), float(y), float(z)],
        "rotation_deg": [float(a) for a in rotation_deg],
    }


def tilt_rotation(tilt_deg: float, azimuth_deg: float) -> tuple[float, float, float]:
    """Scene rotation that leans a +z normal by ``tilt_deg`` towards an azimuth.

    Rotating about x by ``-tilt`` leans it north; rotating about z by ``-azimuth`` (clockwise)
    then turns it to the azimuth.
    """
    return (-tilt_deg, 0.0, -azimuth_deg)


def _solve_flat(case: Case) -> Oracle:
    return oracles.flat_scene(case.scene, case.view, case.wavelength_nm, case.sky)


def _solve_convex(case: Case) -> Oracle:
    return oracles.convex_object(case.scene, case.view, case.wavelength_nm, case.sky)


def _solve_receiver(case: Case) -> Oracle:
    return oracles.receiver_and_wall(case.scene, case.view, case.wavelength_nm, case.sky)


def _solve_plates(case: Case) -> Oracle:
    return oracles.two_plates(case.scene, case.view, case.wavelength_nm, vertices=case.vertices)


GREY = spectrum(0.2, 0.5, 0.8)
SKIES = (ISOTROPIC, gradient_sky(90.0), lobe_sky(40.0, 200.0))


# --------------------------------------------------------------------------- 1. plates


def horizontal_plate(solar_zenith_deg: float = 30.0, solar_azimuth_deg: float = 140.0) -> Case:
    """Case 1a. Bare ground: ``K_dir = rho cos(zenith) / pi`` and ``K_sky,0 = rho``."""
    scene = make_scene((solar_zenith_deg, solar_azimuth_deg), "grey", {"grey": GREY})
    return Case("horizontal_plate", scene, View(8, 8, 1.0), _solve_flat, SKIES)


def tilted_plate(
    tilt_deg: float = 35.0,
    tilt_azimuth_deg: float = 70.0,
    solar_zenith_deg: float = 30.0,
    solar_azimuth_deg: float = 140.0,
) -> Case:
    """Case 1b. A sloped plate on black ground, seen from above, edges included.

    ``K_dir = rho max(0, n . s) / pi``; ``K_sky,0 = rho (1 + cos(tilt)) / 2``.
    """
    scene = make_scene(
        (solar_zenith_deg, solar_azimuth_deg),
        "black",
        {"black": BLACK, "grey": GREY},
        {
            "plate": (
                _plane(6, 6),
                _at(0, 0, 4, tilt_rotation(tilt_deg, tilt_azimuth_deg)),
                "grey",
            )
        },
    )
    return Case("tilted_plate", scene, View(12, 12, 0.7), _solve_convex, SKIES)


# --------------------------------------------------------------------------- 2. furnaces


def white_open_furnace() -> Case:
    """Case 2a. Every surface white under an isotropic sky: ``K_sky,0 = 1`` everywhere.

    The converged value only; with ``N`` reflections the result must lie in ``[.., 1]`` and
    rise with ``N``. There is no statement about the sun (``K_dir`` is not claimed).
    """
    white = {"reflectance": {"type": "constant", "value": 1.0}}
    scene = make_scene(
        (30, 140),
        "white",
        {"white": white},
        {
            "box": (_box(2, 3, 2), _at(-1, 0, 1, (0, 0, 25)), "white"),
            "ball": ({"type": "sphere", "radius_m": 1.0}, _at(2, 1, 1), "white"),
        },
    )

    def solve(case: Case) -> Oracle:
        size = (case.view.rows, case.view.columns, len(case.wavelength_nm))
        return Oracle(
            case.wavelength_nm,
            np.full(size, np.nan),
            np.ones((1, *size)),
            np.inf,
            1e-12,
            np.ones(size[:2], dtype=bool),
        )

    # A white scene lets Russian roulette build rare paths of very large weight (one pixel of
    # one render in some hundreds); 32 renders keep one of them from hiding a 1 % error.
    return Case("white_open_furnace", scene, View(12, 12, 0.7), solve, renders=32)


def ported_sphere(vertices: int | None = None, solar_zenith_deg: float = 20.0) -> Case:
    """Case 2b. An integrating sphere: grey walls, sky and sun through a port at the top.

    The scene refers to a mesh; call :meth:`Case.write_assets` before rendering. The bound
    covers its flat facets (see ``validation/README.md``). The sphere's outside and the ground
    are not claimed.
    """
    sphere = PortedSphere((0.0, 0.0, 6.0), 5.0, 40.0)
    scene = make_scene(
        (solar_zenith_deg, 140),
        "black",
        {"black": BLACK, "wall": spectrum(0.3, 0.6, 0.9)},
        {
            "sphere": (
                {"type": "mesh", "path": "meshes/ported_sphere.obj"},
                _at(*sphere.centre_m),
                "wall",
            )
        },
    )

    def solve(case: Case) -> Oracle:
        rho = reflectance(case.scene, "wall", case.wavelength_nm)
        sun = sun_direction(case.scene)
        return sphere.solve(
            case.view, sun, rho, case.wavelength_nm, case.vertices, relative_bound=1e-3
        )

    return Case(
        "ported_sphere",
        scene,
        View(16, 16, 0.4),
        solve,
        vertices=vertices,
        spheres={"sphere": sphere},
        # 16 renders are at the edge: on Linux one run could only see 1.01% of the 1% required
        renders=32,
    )


# --------------------------------------------------------------------------- 3. two plates


def perpendicular_plates(vertices: int | None = None) -> Case:
    """Case 3. A floor and a wall that light each other, seen from 45 degrees."""
    scene = make_scene(
        (50, 75),
        "black",
        {
            "black": BLACK,
            "floor": spectrum(0.9, 0.5, 0.2),
            "wall": spectrum(0.3, 0.8, 0.9),
        },
        {
            "floor": (_plane(1, 1), _at(0.5, 0, 0.5), "floor"),
            "wall": (_plane(1, 1), _at(-0.25, 0, 1.25, (0, 90, 0)), "wall"),
        },
    )
    view = View(
        14,
        12,
        0.1,
        altitude_m=50.0,
        view_zenith_deg=45,
        view_azimuth_deg=90,
        heading_deg=270,
        target_m=(0.1, 0.0, 0.8),
    )
    return Case("perpendicular_plates", scene, view, _solve_plates, vertices=vertices)


def coloured_shadow(vertices: int | None = None) -> Case:
    """Case 3b. The floor of case 3 in the shadow of a black screen, the wall still in the sun.

    All of the floor's ``K_dir`` has come from the wall first, so it carries the product of the
    two spectra. A renderer without that light shows a black floor.
    """
    lit = perpendicular_plates()
    data = lit.scene.model_dump()
    data["sun"]["solar_azimuth_deg"] = 90.0
    data["objects"]["screen"] = {
        "geometry": _box(0.05, 1.6, 1.15),
        "transform": _at(3.0, 0, 2.65),
        "material": "black",
        "semantic_class": "target",
        "instance_id": 3,
    }
    view = replace(lit.view, view_zenith_deg=20)
    scene = SceneSpec.model_validate(data)
    return replace(lit, name="coloured_shadow", scene=scene, view=view, vertices=vertices)


# --------------------------------------------------------------------------- 4. shadow edge


def shadow_edge(solar_zenith_deg: float = 45.0, solar_azimuth_deg: float = 270.0) -> Case:
    """Case 4. A black slab in the air casts a sharp shadow on reflecting ground.

    The slab is 6 x 6 m, 0.2 m thick, its underside 4 m up. With the default sun due west the
    shadow is displaced east. In the umbra ``K_dir`` is exactly 0 (nothing else reflects) and
    ``K_sky,0`` is the part of the sky the slab leaves open.
    """
    scene = make_scene(
        (solar_zenith_deg, solar_azimuth_deg),
        "ground",
        {"black": BLACK, "ground": GREY},
        {"slab": (_box(6, 6, 0.2), _at(0, 0, 4.1), "black")},
    )
    view = View(20, 20, 0.55, target_m=(4.0, 0.0, 0.0))
    return Case("shadow_edge", scene, view, _solve_flat)


def sunlit_fraction(
    offset_m: float, height_m: float, sun_radius_deg: float, zenith_deg: float
) -> float:
    """Fraction of a uniform sun disc seen past a straight edge, for a sun of finite size.

    ``offset_m`` is the ground distance from the geometric shadow edge towards the light,
    measured in the sun's plane, for an edge at ``height_m`` perpendicular to that plane.
    Moving by ``x`` changes the edge's zenith angle by ``x cos^2(zenith) / height`` (first
    order in the disc radius ``a``), so with ``t = x cos^2(zenith) / (height a)`` the fraction
    is the circular segment ``1/2 + (t sqrt(1 - t^2) + asin t) / pi``. The penumbra is
    ``2 a height / cos^2(zenith)`` wide. A renderer with a point sun has a step instead.
    """
    a = np.radians(sun_radius_deg)
    t = np.clip(offset_m * np.cos(np.radians(zenith_deg)) ** 2 / (height_m * a), -1.0, 1.0)
    return float(0.5 + (t * np.sqrt(1 - t * t) + np.arcsin(t)) / np.pi)


# --------------------------------------------------------------------------- 5. mixed pixels


def diagonal_mixture(angle_deg: float = 45.0) -> Case:
    """Case 5a. Two coplanar panels meeting along a slanted line through the image centre.

    At 45 degrees the line cuts the pixels it crosses exactly in half. ``angle_deg`` is the
    line's angle, counter-clockwise from east.
    """
    a = np.radians(angle_deg)
    offset = 20.0 * np.array([-np.sin(a), np.cos(a)])
    panels = {
        name: (
            _plane(80, 40),
            _at(sign * offset[0], sign * offset[1], 0.01, (0, 0, angle_deg)),
            name,
        )
        for name, sign in (("above", 1), ("below", -1))
    }
    scene = make_scene(
        (35, 200),
        "black",
        {"black": BLACK, "above": spectrum(0.9, 0.1, 0.4), "below": spectrum(0.1, 0.7, 0.3)},
        panels,
    )
    return Case("diagonal_mixture", scene, View(8, 8, 1.0), _solve_flat, SKIES)


def panel_mosaic(seed: int = 20261221) -> Case:
    """Cases 5b and 8. Coplanar panels of four materials whose edges fall inside pixels.

    No shadows, no gaps: in every pixel ``K_dir = cos(zenith)/pi * sum of abundance x
    reflectance``. Panel widths are not multiples of the pixel, so a shift of a fraction of a
    pixel changes every mixed pixel.
    """
    rng = np.random.default_rng(seed)
    names = ["a", "b", "c", "d"]
    materials = {
        "black": BLACK,
        "a": spectrum(0.05, 0.10, 0.60),
        "b": spectrum(0.40, 0.45, 0.50),
        "c": spectrum(0.80, 0.30, 0.10),
        "d": spectrum(0.10, 0.75, 0.30),
    }
    widths = rng.uniform(2.0, 3.4, (2, 9))
    x_edges, y_edges = (np.concatenate([[0], np.cumsum(w)]) - w.sum() / 2 for w in widths)
    objects = {}
    for i in range(9):
        for j in range(9):
            (x0, x1), (y0, y1) = x_edges[i : i + 2], y_edges[j : j + 2]
            objects[f"p{i:02d}_{j:02d}"] = (
                _plane(x1 - x0, y1 - y0),
                _at((x0 + x1) / 2, (y0 + y1) / 2, 0.01),
                names[int(rng.integers(4))],
            )
    scene = make_scene((40, 120), "black", materials, objects)
    return Case("panel_mosaic", scene, View(16, 16, 1.0), _solve_flat, SKIES)


# --------------------------------------------------------------------------- 6. slopes, shadow


def sloped_receiver(
    tilt_deg: float = 30.0,
    tilt_azimuth_deg: float = 60.0,
    *,
    wall: bool = True,
    solar_azimuth_deg: float = 270.0,
) -> Case:
    """Case 6. A sloped plate beside a black wall under three skies.

    The wall (6 x 0.5 x 5 m, its broad side north-south) stands 1.5 m west of the plate's
    centre. With the default sun (due west, 50 degrees from the zenith) the plate is wholly in
    its shadow, so everything it reflects comes from the sky; with the sun in the east it is
    lit. The skies are isotropic, a gradient towards the east, and a circumsolar lobe.
    """
    objects: dict[str, tuple[dict[str, Any], dict[str, Any], str]] = {
        "receiver": (
            _plane(1.2, 1.2),
            _at(0, 0, 0.8, tilt_rotation(tilt_deg, tilt_azimuth_deg)),
            "grey",
        )
    }
    if wall:
        objects["wall"] = (_box(0.5, 6, 5), _at(-1.75, 0, 2.5), "black")
    scene = make_scene((50, solar_azimuth_deg), "black", {"black": BLACK, "grey": GREY}, objects)
    return Case("sloped_receiver", scene, View(6, 6, 0.25), _solve_receiver, SKIES)


# --------------------------------------------------------------------------- 7. orientation


def orientation_scene(solar_azimuth_deg: float = 160.0, heading_deg: float = 30.0) -> Case:
    """Case 7. An L, one tall black post with its shadow, and three different panels.

    The scene has no symmetry, the top of the image points 30 degrees east of north, and the
    shadow falls to azimuth 340. See :mod:`validation.l1.orientation`.
    """
    materials = {
        "black": BLACK,
        "ground": spectrum(0.35, 0.40, 0.45),
        "letter": spectrum(0.80, 0.85, 0.90),
        "one": spectrum(0.05, 0.10, 0.60),
        "two": spectrum(0.70, 0.20, 0.10),
        "three": spectrum(0.10, 0.70, 0.20),
    }
    objects = {
        "stem": (_plane(1.5, 6), _at(-5, -1, LIFT_M), "letter"),
        "foot": (_plane(3, 1.5), _at(-2.75, -3.25, LIFT_M), "letter"),
        "panel_1": (_plane(2, 2), _at(4, 4, LIFT_M), "one"),
        "panel_2": (_plane(3, 1.2), _at(-1, 5, LIFT_M), "two"),
        "panel_3": (_plane(1.2, 3), _at(5.5, -2, LIFT_M), "three"),
        "post": (_box(1, 1, 4), _at(2, -2, 2), "black"),
    }
    scene = make_scene((40, solar_azimuth_deg), "ground", materials, objects)
    view = View(32, 32, 0.5, heading_deg=heading_deg)
    return Case("orientation_scene", scene, view, _solve_flat)


# --------------------------------------------------------------------------- 9. box off nadir


def oblique_box(reflecting: str = "box") -> Case:
    """Case 9. A box 2 x 3 x 4 m on a plane, seen 35 degrees off nadir from azimuth 60.

    ``reflecting="box"``: ground black; each visible face has its own constant value.
    ``reflecting="ground"``: box black; the ground shows the area hidden by the leaning box and
    its shadow. Together they cover both without reflections between box and ground.
    """
    if reflecting not in ("box", "ground"):
        raise ValueError("reflecting must be 'box' or 'ground'")
    on_box = reflecting == "box"
    scene = make_scene(
        (40, 150),
        "black" if on_box else "grey",
        {"black": BLACK, "grey": GREY},
        {"box": (_box(2, 3, 4), _at(0.5, 0, 2, (0, 0, 20)), "grey" if on_box else "black")},
    )
    view = View(24, 24, 0.4, view_zenith_deg=35, view_azimuth_deg=60)
    solver, sky = (_solve_convex, SKIES) if on_box else (_solve_flat, (ISOTROPIC,))
    return Case(f"oblique_box_{reflecting}", scene, view, solver, sky)


def all_cases() -> list[Case]:
    """One instance of every case, for a renderer to run."""
    return [
        *(horizontal_plate(zenith) for zenith in (0.0, 30.0, 60.0, 80.0)),
        tilted_plate(),
        tilted_plate(solar_azimuth_deg=250.0),
        tilted_plate(tilt_deg=70.0, solar_azimuth_deg=250.0, solar_zenith_deg=60.0),
        white_open_furnace(),
        ported_sphere(),
        perpendicular_plates(),
        coloured_shadow(),
        shadow_edge(),
        diagonal_mixture(),
        diagonal_mixture(28.0),
        panel_mosaic(),
        sloped_receiver(),
        # the sunlit plate: 16 renders see only 1.07% under the gradient sky
        replace(sloped_receiver(solar_azimuth_deg=90.0), renders=32),
        sloped_receiver(0.0),
        sloped_receiver(55.0, 200.0, wall=False),
        orientation_scene(),
        oblique_box("box"),
        oblique_box("ground"),
    ]
