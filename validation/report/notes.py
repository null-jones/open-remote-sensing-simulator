"""What the L1 tests do not cover, and what has been checked by other means.

The list follows "Blind spots" in ``validation/README.md``, revised where a test of the
renderer now covers one. Every ``path::test`` named here must exist (a test checks that).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Note:
    topic: str
    text: str
    tests: tuple[str, ...] = ()


#: what a pass does not mean, said up front
NOT_SHOWN = (
    "No simulated image has been compared with field or satellite measurements. A pass means "
    "the renderer solves the mathematics of these scenes correctly, not that its images match "
    "reality.",
    "Full image runs use a synthetic sunlight spectrum unless the user has fetched the measured "
    "TSIS-1 spectrum; no test below uses the measured one.",
    "Gas absorption in the atmosphere (water vapour, oxygen, ozone, carbon dioxide and others) "
    "needs the gas table that comes with ORSS or with 'orss data get' (made from HITRAN lines); "
    "a run without it has none and says so. No test below uses the atmosphere.",
)

BLIND_SPOTS = (
    Note(
        "Light reflected off the object that casts a shadow",
        "Every object that casts a shadow onto a tested surface is black. A car that shades the "
        "ground and also lights it is not tested by this command. A box and a panel on "
        "reflecting ground are compared with another renderer (needs Mitsuba).",
        ("tests/render/test_mitsuba_path.py::test_radiance_agrees_with_mitsubas_path_integrator",),
    ),
    Note(
        "Curved shapes",
        "Spheres appear only where shape does not matter (white furnace) and cylinders not at "
        "all. One unit test checks the shading of a smooth sphere under the sun; the radiometry "
        "of cylinders is not tested.",
        ("tests/render/test_scene.py::test_smooth_sphere_shades_like_a_sphere",),
    ),
    Note(
        "3D model files",
        "One mesh, without materials per face, textures or smooth normals. Unit tests cover "
        "materials per face, glTF's y-up axes and texture lookup.",
        (
            "tests/render/test_scene.py::test_mesh_slots_give_each_face_its_material",
            "tests/render/test_meshio.py::test_glb_is_turned_z_up_with_node_transforms",
            "tests/render/test_materials.py::"
            "test_texture_lookup_is_bilinear_with_row_zero_at_the_top_and_repeats",
        ),
    ),
    Note(
        "Scaled objects and combined rotations",
        "These cases never scale an object. A unit test checks the order of scale, rotation "
        "and translation.",
        (
            "tests/render/test_geometry.py::"
            "test_transform_is_scale_then_x_y_z_rotation_then_translation",
        ),
    ),
    Note(
        "The size of the sun",
        "The sun is treated as a point, so shadows have sharp edges. Soft edges (penumbra, "
        "about 0.2 m for a 10 m building) are neither simulated nor tested.",
    ),
    Note(
        "Spectra between wavelengths",
        "Three wavelengths, all at points of the reflectance tables. Interpolating between them "
        "(about 0.6% at the red edge of vegetation, ADR-0001) is not tested here; unit tests "
        "cover straight-line reflectance only.",
        (
            "tests/render/test_materials.py::"
            "test_curve_interpolates_never_extrapolates_and_reads_noise_as_zero",
            "tests/render/test_assembly.py::test_transfer_is_interpolated_onto_the_tables_grid",
        ),
    ),
    Note(
        "Many objects, and class and instance labels",
        "At most 81 objects and 6 materials, and class and instance layers are not compared. "
        "Unit tests check material, class and instance labels across tiles.",
        (
            "tests/render/test_tiles.py::"
            "test_an_asymmetric_scene_is_in_its_place_across_tiles_with_the_right_names",
        ),
    ),
    Note(
        "Everything after the surfaces: atmosphere, sensor and files",
        "Path radiance, transmittance, light scattered between neighbours, band responses, "
        "noise and the written image are not run by this command. They have their own tests.",
        (
            "tests/render/test_assembly.py::test_uniform_scene_matches_closed_form",
            "tests/render/test_assembly.py::test_uniform_field_through_assembly_and_instrument",
        ),
    ),
    Note(
        "Large coordinates and high orbits",
        "All cases are within 50 m of the origin with the camera 50 to 500 m up. A unit test "
        "covers a 2 cm object kilometres from the origin seen from 800 km.",
        (
            "tests/render/test_renderer.py::"
            "test_orbital_altitude_and_kilometre_coordinates_keep_their_precision",
        ),
    ),
    Note(
        "Wide fields of view",
        "The cases span only a few degrees. A unit test checks only where the camera's rays go.",
        ("tests/render/test_camera.py::test_rays_agree_with_the_validation_camera",),
    ),
    Note(
        "Glossy, leaf-like and terrain surfaces",
        "These cases are all matt (Lambertian). Gloss and leaves have unit tests against closed "
        "forms; terrain is not in the scene format yet.",
        (
            "tests/render/test_leaves.py::test_a_leaf_sheet_over_ground_matches_the_closed_form",
            "tests/render/test_mixtures_and_gloss.py::"
            "test_a_glossy_plate_matches_the_closed_form_and_quadrature",
            "tests/render/test_mixtures_and_gloss.py::test_gloss_is_reciprocal",
        ),
    ),
    Note(
        "Light from below the horizon",
        "Every scene has ground, which would hide a renderer that lights scenes from below.",
    ),
    Note(
        "The meaning of the scene document",
        "The expected values and the renderer read object positions and the camera from the "
        "same document. Image orientation is now defined in docs/guides/specs.md and checked at "
        "nadir; if another part of the specification is ambiguous, both could agree on a "
        "reading users do not expect.",
        ("tests/render/test_camera.py::test_top_is_north_and_right_is_east_at_nadir",),
    ),
    Note(
        "Settings of everyday renders",
        "These runs draw pixel positions independently and allow 40 reflections; ordinary "
        "renders spread the positions evenly and stop at 24. A unit test checks that the two "
        "sampling schemes agree on average.",
        (
            "tests/render/test_renderer.py::"
            "test_stratified_pixels_agree_with_independent_ones_in_the_mean",
            "tests/render/test_l1.py::test_oracle_case_with_stratified_pixels",
        ),
    ),
    Note(
        "The other ray caster and the noise estimate",
        "This command uses one ray-casting library (Embree). The same cases with Mitsuba's, and "
        "the renderer's own estimate of its noise, are tested separately.",
        (
            "tests/render/test_l1.py::test_oracle_case_mitsuba",
            "tests/render/test_noise.py::test_the_default_estimate_reads_close_over_a_sunlit_region",
        ),
    ),
)

#: what each case cannot see, from the table in validation/README.md
CASE_LIMITS = (
    "Flat, shadow-free cases (plates, mixed pixels) cannot see errors in shadows, sky direction "
    "(except the tilted plate) or light bouncing between surfaces.",
    "The white furnace passes any error that conserves energy, including wrong geometry.",
    "The hollow sphere averages over all directions, so it barely sees how light is scattered.",
    "In the two-wall scene only 4 to 7% of the signal is reflected between the walls (in the "
    "shaded floor all of the direct sunlight part).",
    "The orientation case is judged here by brightness; small shifts below about a pixel pass.",
    "The consistency checks pass any renderer that is wrong in a consistent way, for example one "
    "that draws the wrong geometry.",
    "The sum of suns is coarse (see its resolution): it finds errors of several per cent, "
    "such as a missing factor of pi, not of 1%.",
)

#: results that exist elsewhere in the project; this command does not reproduce them
OTHER_MEANS = (
    Note(
        "Radiance against reflectance in a whole image run",
        "In one full run of the car park demo at commit d6f818f, a straight line in surface "
        "reflectance fitted the at-sensor radiance of open, sunlit, level asphalt, concrete, "
        "lawn and two roof materials within 0.5% at 475 nm and 0.25% in the other four bands. "
        "This shows the image chain is consistent with itself, not that the radiance level is "
        "right. Checked once by hand; the method is in validation/README.md, section "
        "'Radiance against reflectance'.",
    ),
    Note(
        "Comparison with Mitsuba's own renderer",
        "A scene with a box and a panel on reflecting ground. The test accepts a difference of "
        "up to 0.3% in the image mean, up to 2% in blocks of pixels, and |z| below 5; "
        "docs/development/STATUS.md (row WP-1.5) records agreement within 0.1%.",
        ("tests/render/test_mitsuba_path.py::test_radiance_agrees_with_mitsubas_path_integrator",),
    ),
    Note(
        "Noise against repeated renders",
        "docs/science/physics/rendering.md, section 'Noise', records how noise falls with more "
        "samples "
        "(one 10 m pixel over buildings: 0.14% at 4096 samples).",
    ),
)
