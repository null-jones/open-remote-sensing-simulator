# ORSS validation report, level L1 (scenes with known answers)

**PASSED: all 27 tests run agree with their expected values, 0 failed.**

## What a pass does not show

- No simulated image has been compared with field or satellite measurements. A pass means the renderer solves the mathematics of these scenes correctly, not that its images match reality.
- Full image runs use a synthetic sunlight spectrum unless the user has fetched the measured TSIS-1 spectrum; no test below uses the measured one.
- Gas absorption in the atmosphere (water vapour, oxygen, ozone, carbon dioxide and others) needs the gas table that comes with ORSS or with 'orss data get' (made from HITRAN lines); a run without it has none and says so. No test below uses the atmosphere.

## This run

- Date (UTC): 2026-12-22T05:14:50+00:00
- ORSS version: 0.1.0.dev0
- Git commit: 3b6683e4eae369ac1162561ab4056d71e090dd9e (working tree clean)
- Platform: system Darwin 25.6.0, machine arm64, python 3.12.16, numpy 2.5.5, scipy 1.18.1, embreex 4.4.0.post1
- Renderer settings: renderer: orss path histories, samples per pixel: 256, independent renders per test: 16 (except reflectance_linearity 64, sloped_receiver_sunlit 32), most reflections per path: 40, stratified pixel positions: no, ray caster: embree, roulette: from reflection 5, survival 0.8
- Root seed: 1 (each test uses numpy.random.SeedSequence(root seed, spawn_key=(test number,)))
- Running time: 281 s

## L1: closed-form radiometry and consistency

- Expected and Simulated are averages over the image, at the wavelength where they differ most for their noise; Uncertainty is one standard error of the difference shown.
- Largest |z|: the worst disagreement anywhere in the test, counted in units of its noise; every value must stay below 5.
- Resolution: an image average off by more than this, in per cent, would have failed the test; much smaller errors would pass unnoticed. It includes how well the expected value itself is known.
- A flat or tilted plate has two lines, direct sunlight (rho cos(theta) / pi) and sky, each with its own |z| and resolution.
- K_dir: brightness the camera sees for direct sunlight of 1 W/m²/nm (unit 1/sr). K_sky: brightness for a sky of radiance 1. These are the renderer's outputs before atmosphere and sensor.

| Test | What is tested | Quantity shown | Expected | Simulated | Difference % | Uncertainty ±% | Largest \|z\| | Resolution % | Result |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| horizontal_plate_0 | Flat grey ground, sun straight overhead: brightness from sun and sky | brightness from direct sunlight (K_dir), 550 nm [1/sr] | 0.15915 | 0.15915 | -0.000 | 0.000 | 0.00 | 0.00 | pass |
| horizontal_plate_0 | Flat grey ground, sun straight overhead: brightness from sun and sky | brightness from the sky (K_sky, sky with a bright patch), 550 nm [per unit sky radiance] | 0.13772 | 0.13772 | -0.001 | 0.004 | 3.32 | 0.04 | pass |
| horizontal_plate_30 | Flat grey ground, sun 30 degrees from overhead | brightness from direct sunlight (K_dir), 850 nm [1/sr] | 0.22053 | 0.22053 | -0.000 | 0.000 | 0.00 | 0.00 | pass |
| horizontal_plate_30 | Flat grey ground, sun 30 degrees from overhead | brightness from the sky (K_sky, even sky), 550 nm [per unit sky radiance] | 0.5 | 0.49998 | -0.003 | 0.002 | 3.23 | 0.05 | pass |
| horizontal_plate_60 | Flat grey ground, sun 60 degrees from overhead | brightness from direct sunlight (K_dir), 550 nm [1/sr] | 0.079577 | 0.079577 | -0.000 | 0.000 | 0.00 | 0.00 | pass |
| horizontal_plate_60 | Flat grey ground, sun 60 degrees from overhead | brightness from the sky (K_sky, sky brighter to one side), 850 nm [per unit sky radiance] | 0.8 | 0.80002 | +0.003 | 0.002 | 3.25 | 0.05 | pass |
| horizontal_plate_80 | Flat grey ground, low sun (80 degrees from overhead) | brightness from direct sunlight (K_dir), 850 nm [1/sr] | 0.044219 | 0.044219 | +0.000 | 0.000 | 0.00 | 0.00 | pass |
| horizontal_plate_80 | Flat grey ground, low sun (80 degrees from overhead) | brightness from the sky (K_sky, sky with a bright patch), 850 nm [per unit sky radiance] | 0.22035 | 0.22036 | +0.005 | 0.006 | 3.29 | 0.05 | pass |
| tilted_plate_south_east_sun | A tilted plate, sun in the south-east: the angle of the surface to sun and sky | brightness from direct sunlight (K_dir), 550 nm [1/sr] | 0.054583 | 0.054539 | -0.080 | 0.072 | 2.57 | 0.25 | pass |
| tilted_plate_south_east_sun | A tilted plate, sun in the south-east: the angle of the surface to sun and sky | brightness from the sky (K_sky, even sky), 550 nm [per unit sky radiance] | 0.19315 | 0.193 | -0.079 | 0.070 | 2.57 | 0.27 | pass |
| tilted_plate_west_sun | The same tilted plate, sun in the west-south-west | brightness from direct sunlight (K_dir), 850 nm [1/sr] | 0.045707 | 0.045709 | +0.003 | 0.084 | 3.35 | 0.29 | pass |
| tilted_plate_west_sun | The same tilted plate, sun in the west-south-west | brightness from the sky (K_sky, even sky), 850 nm [per unit sky radiance] | 0.30905 | 0.30914 | +0.029 | 0.082 | 3.42 | 0.40 | pass |
| tilted_plate_steep | A steep plate (70 degrees) under a lower sun | brightness from direct sunlight (K_dir), 450 nm [1/sr] | 0 | 0 | — | — | 0.00 | — | pass |
| tilted_plate_steep | A steep plate (70 degrees) under a lower sun | brightness from the sky (K_sky, sky with a bright patch), 550 nm [per unit sky radiance] | 0.0047321 | 0.0047234 | -0.185 | 0.196 | 2.43 | 0.29 | pass |
| white_furnace | Energy conservation: everything white under an even sky must look exactly as bright as the sky | brightness from the sky (K_sky, even sky), 450 nm [per unit sky radiance] | 1 | 0.99979 | -0.021 | 0.010 | 2.63 | 0.08 | pass |
| ported_sphere | Many reflections: the inside of a hollow sphere lit through a hole (integrating sphere) | brightness from direct sunlight (K_dir), 850 nm [1/sr] | 0.23483 | 0.23423 | -0.254 | 0.100 | 2.76 | 0.94 | pass |
| perpendicular_plates | A floor and a wall that light each other, seen from 45 degrees | brightness from the sky (K_sky, even sky), 850 nm [per unit sky radiance] | 0.13958 | 0.13948 | -0.074 | 0.100 | 3.43 | 0.20 | pass |
| coloured_shadow | Colour bleeding: a shaded floor lit only by light reflected from a sunlit wall | brightness from direct sunlight (K_dir), 450 nm [1/sr] | 0.016837 | 0.016847 | +0.065 | 0.069 | 2.63 | 0.20 | pass |
| shadow_edge | Position and darkness of the sharp shadow of a raised slab | brightness from the sky (K_sky, even sky), 850 nm [per unit sky radiance] | 0.55932 | 0.55934 | +0.003 | 0.017 | 2.74 | 0.10 | pass |
| diagonal_mixture_45 | Mixed pixels: two materials meeting on a 45 degree line | brightness from the sky (K_sky, sky brighter to one side), 850 nm [per unit sky radiance] | 0.35 | 0.34997 | -0.008 | 0.009 | 2.94 | 0.26 | pass |
| diagonal_mixture_28 | Mixed pixels: two materials meeting on a 28 degree line | brightness from the sky (K_sky, sky brighter to one side), 850 nm [per unit sky radiance] | 0.35 | 0.35002 | +0.007 | 0.010 | 2.96 | 0.25 | pass |
| panel_mosaic | Mixed pixels: 81 panels of four materials with edges inside pixels | brightness from the sky (K_sky, sky brighter to one side), 450 nm [per unit sky radiance] | 0.34847 | 0.34839 | -0.021 | 0.038 | 3.49 | 0.16 | pass |
| sloped_receiver_shaded | A sloped plate shaded by a wall: how much of each of three skies it still sees | brightness from the sky (K_sky, sky brighter to one side), 850 nm [per unit sky radiance] | 0.49525 | 0.49577 | +0.105 | 0.106 | 2.74 | 0.73 | pass |
| sloped_receiver_sunlit | The same plate and wall with the sun on the other side | brightness from the sky (K_sky, even sky), 850 nm [per unit sky radiance] | 0.36109 | 0.36136 | +0.074 | 0.130 | 2.78 | 0.58 | pass |
| level_receiver | A level plate beside the wall, under three skies | brightness from the sky (K_sky, even sky), 850 nm [per unit sky radiance] | 0.35879 | 0.3591 | +0.086 | 0.126 | 2.63 | 0.80 | pass |
| open_receiver | A steeply sloped plate in the open, under three skies | brightness from the sky (K_sky, sky with a bright patch), 550 nm [per unit sky radiance] | 0.061255 | 0.061248 | -0.012 | 0.143 | 2.18 | 0.44 | pass |
| orientation_scene | The image is the right way round: an L, a post with its shadow, three panels | brightness from the sky (K_sky, even sky), 550 nm [per unit sky radiance] | 0.40978 | 0.40974 | -0.009 | 0.007 | 0.00 | 1.70 (coarser than 1%: the expected direct-sun image is itself known only to 1.7% of its peak, because its flat panels are 1 mm thick in height) | pass |
| oblique_box_faces | A box seen 35 degrees off nadir: brightness and outline of each visible face | brightness from the sky (K_sky, sky brighter to one side), 850 nm [per unit sky radiance] | 0.063027 | 0.063041 | +0.022 | 0.086 | 2.67 | 0.06 | pass |
| oblique_box_ground | The same view of a black box: the ground it hides and the shadow it casts | brightness from the sky (K_sky, even sky), 850 nm [per unit sky radiance] | 0.67654 | 0.67657 | +0.004 | 0.009 | 3.81 | 0.06 | pass |
| sky_superposition | Consistency: rendering a mix of two skies equals mixing the two renderings | brightness from the combined sky (K_sky), 850 nm [per unit sky radiance] (expected: mix of two renders; simulated: render of the mix) | 0.13835 | 0.13835 | -0.000 | 0.000 | 0.00 | 0.01 | pass |
| reflectance_linearity | Consistency: half the reflectance gives half the signal (no reflections between surfaces in this scene) | brightness from the sky (K_sky, mean of skies), 550 nm [per unit sky] (expected: full reflectance; simulated: 2 x half reflectance) | 0.19086 | 0.1908 | -0.029 | 0.096 | 0.27 | 0.54 | pass |
| reciprocity_orthographic | Consistency: swapping sun and camera leaves the total light unchanged (parallel rays) | total light sent out by the object (K_dir summed over the image), 850 nm [m2/sr] (expected: sun to camera; simulated: camera to sun) | 0.12092 | 0.12094 | +0.017 | 0.063 | 0.23 | 0.49 | pass |
| reciprocity_perspective | Consistency: the same with a perspective camera, 5 km up (perspective itself breaks the symmetry a little, and that is allowed for) | total light sent out by the object (K_dir summed over the image), 450 nm [m2/sr] (expected: sun to camera; simulated: camera to sun) | 0.21758 | 0.21767 | +0.042 | 0.076 | 0.00 | 0.79 | pass |
| sky_from_sun | Consistency: the sky result equals the sum of 1024 sun results spread over the sky (a coarse test) | brightness from the sky (K_sky, sky with a bright patch), 450 nm [per unit sky radiance] (expected: sky rendered directly; simulated: sum of suns) | 0.07543 | 0.076641 | +1.606 | 0.687 | 2.12 | 5.68 (coarser than 1%: the sun is sampled over the whole sky and shadows make the result jump with its direction; 4 times as many suns would only about halve the figure) | pass |

## L1 figures

Maps show one image at one wavelength; the bar charts show a consistency check at all wavelengths. The difference always has a scale of its own, so noise looks large in it: read its size from the scale. Grey pixels: nothing is expected there. The scenes are plain shapes on purpose: each has an answer that can be worked out by hand.

### horizontal_plate_0: pass

Flat grey ground, sun straight overhead: brightness from sun and sky

![horizontal_plate_0: brightness from direct sunlight (K_dir)](figures/horizontal_plate_0.png)

![horizontal_plate_0: brightness from the sky (K_sky, sky with a bright patch)](figures/horizontal_plate_0_sky.png)

### horizontal_plate_30: pass

Flat grey ground, sun 30 degrees from overhead

![horizontal_plate_30: brightness from direct sunlight (K_dir)](figures/horizontal_plate_30.png)

![horizontal_plate_30: brightness from the sky (K_sky, even sky)](figures/horizontal_plate_30_sky.png)

### horizontal_plate_60: pass

Flat grey ground, sun 60 degrees from overhead

![horizontal_plate_60: brightness from direct sunlight (K_dir)](figures/horizontal_plate_60.png)

![horizontal_plate_60: brightness from the sky (K_sky, sky brighter to one side)](figures/horizontal_plate_60_sky.png)

### horizontal_plate_80: pass

Flat grey ground, low sun (80 degrees from overhead)

![horizontal_plate_80: brightness from direct sunlight (K_dir)](figures/horizontal_plate_80.png)

![horizontal_plate_80: brightness from the sky (K_sky, sky with a bright patch)](figures/horizontal_plate_80_sky.png)

### tilted_plate_south_east_sun: pass

A tilted plate, sun in the south-east: the angle of the surface to sun and sky

![tilted_plate_south_east_sun: brightness from direct sunlight (K_dir)](figures/tilted_plate_south_east_sun.png)

![tilted_plate_south_east_sun: brightness from the sky (K_sky, even sky)](figures/tilted_plate_south_east_sun_sky.png)

### tilted_plate_west_sun: pass

The same tilted plate, sun in the west-south-west

![tilted_plate_west_sun: brightness from direct sunlight (K_dir)](figures/tilted_plate_west_sun.png)

![tilted_plate_west_sun: brightness from the sky (K_sky, even sky)](figures/tilted_plate_west_sun_sky.png)

### tilted_plate_steep: pass

A steep plate (70 degrees) under a lower sun

![tilted_plate_steep: brightness from direct sunlight (K_dir)](figures/tilted_plate_steep.png)

![tilted_plate_steep: brightness from the sky (K_sky, sky with a bright patch)](figures/tilted_plate_steep_sky.png)

### white_furnace: pass

Energy conservation: everything white under an even sky must look exactly as bright as the sky

![white_furnace: brightness from the sky (K_sky, even sky)](figures/white_furnace.png)

### ported_sphere: pass

Many reflections: the inside of a hollow sphere lit through a hole (integrating sphere)

![ported_sphere: brightness from direct sunlight (K_dir)](figures/ported_sphere.png)

### perpendicular_plates: pass

A floor and a wall that light each other, seen from 45 degrees

![perpendicular_plates: brightness from the sky (K_sky, even sky)](figures/perpendicular_plates.png)

### coloured_shadow: pass

Colour bleeding: a shaded floor lit only by light reflected from a sunlit wall

![coloured_shadow: brightness from direct sunlight (K_dir)](figures/coloured_shadow.png)

### shadow_edge: pass

Position and darkness of the sharp shadow of a raised slab

![shadow_edge: brightness from the sky (K_sky, even sky)](figures/shadow_edge.png)

### diagonal_mixture_45: pass

Mixed pixels: two materials meeting on a 45 degree line

![diagonal_mixture_45: brightness from the sky (K_sky, sky brighter to one side)](figures/diagonal_mixture_45.png)

### diagonal_mixture_28: pass

Mixed pixels: two materials meeting on a 28 degree line

![diagonal_mixture_28: brightness from the sky (K_sky, sky brighter to one side)](figures/diagonal_mixture_28.png)

### panel_mosaic: pass

Mixed pixels: 81 panels of four materials with edges inside pixels

![panel_mosaic: brightness from the sky (K_sky, sky brighter to one side)](figures/panel_mosaic.png)

### sloped_receiver_shaded: pass

A sloped plate shaded by a wall: how much of each of three skies it still sees

![sloped_receiver_shaded: brightness from the sky (K_sky, sky brighter to one side)](figures/sloped_receiver_shaded.png)

### sloped_receiver_sunlit: pass

The same plate and wall with the sun on the other side

![sloped_receiver_sunlit: brightness from the sky (K_sky, even sky)](figures/sloped_receiver_sunlit.png)

### level_receiver: pass

A level plate beside the wall, under three skies

![level_receiver: brightness from the sky (K_sky, even sky)](figures/level_receiver.png)

### open_receiver: pass

A steeply sloped plate in the open, under three skies

![open_receiver: brightness from the sky (K_sky, sky with a bright patch)](figures/open_receiver.png)

### orientation_scene: pass

The image is the right way round: an L, a post with its shadow, three panels

![orientation_scene: brightness from the sky (K_sky, even sky)](figures/orientation_scene.png)

### oblique_box_faces: pass

A box seen 35 degrees off nadir: brightness and outline of each visible face

![oblique_box_faces: brightness from the sky (K_sky, sky brighter to one side)](figures/oblique_box_faces.png)

### oblique_box_ground: pass

The same view of a black box: the ground it hides and the shadow it casts

![oblique_box_ground: brightness from the sky (K_sky, even sky)](figures/oblique_box_ground.png)

### sky_superposition: pass

Consistency: rendering a mix of two skies equals mixing the two renderings

![sky_superposition: brightness from the combined sky (K_sky)](figures/sky_superposition.png)

### reflectance_linearity: pass

Consistency: half the reflectance gives half the signal (no reflections between surfaces in this scene)

![reflectance_linearity: brightness from the sky (K_sky, mean of skies)](figures/reflectance_linearity.png)

### reciprocity_orthographic: pass

Consistency: swapping sun and camera leaves the total light unchanged (parallel rays)

![reciprocity_orthographic: total light sent out by the object (K_dir summed over the image)](figures/reciprocity_orthographic.png)

### reciprocity_perspective: pass

Consistency: the same with a perspective camera, 5 km up (perspective itself breaks the symmetry a little, and that is allowed for)

![reciprocity_perspective: total light sent out by the object (K_dir summed over the image)](figures/reciprocity_perspective.png)

### sky_from_sun: pass

Consistency: the sky result equals the sum of 1024 sun results spread over the sky (a coarse test)

![sky_from_sun: brightness from the sky (K_sky, sky with a bright patch)](figures/sky_from_sun.png)

## What this does not test

- **Light reflected off the object that casts a shadow.** Every object that casts a shadow onto a tested surface is black. A car that shades the ground and also lights it is not tested by this command. A box and a panel on reflecting ground are compared with another renderer (needs Mitsuba). Covered elsewhere (not run here): `tests/render/test_mitsuba_path.py::test_radiance_agrees_with_mitsubas_path_integrator`
- **Curved shapes.** Spheres appear only where shape does not matter (white furnace) and cylinders not at all. One unit test checks the shading of a smooth sphere under the sun; the radiometry of cylinders is not tested. Covered elsewhere (not run here): `tests/render/test_scene.py::test_smooth_sphere_shades_like_a_sphere`
- **3D model files.** One mesh, without materials per face, textures or smooth normals. Unit tests cover materials per face, glTF's y-up axes and texture lookup. Covered elsewhere (not run here): `tests/render/test_scene.py::test_mesh_slots_give_each_face_its_material`, `tests/render/test_meshio.py::test_glb_is_turned_z_up_with_node_transforms`, `tests/render/test_materials.py::test_texture_lookup_is_bilinear_with_row_zero_at_the_top_and_repeats`
- **Scaled objects and combined rotations.** These cases never scale an object. A unit test checks the order of scale, rotation and translation. Covered elsewhere (not run here): `tests/render/test_geometry.py::test_transform_is_scale_then_x_y_z_rotation_then_translation`
- **The size of the sun.** The sun is treated as a point, so shadows have sharp edges. Soft edges (penumbra, about 0.2 m for a 10 m building) are neither simulated nor tested.
- **Spectra between wavelengths.** Three wavelengths, all at points of the reflectance tables. Interpolating between them (about 0.6% at the red edge of vegetation, ADR-0001) is not tested here; unit tests cover straight-line reflectance only. Covered elsewhere (not run here): `tests/render/test_materials.py::test_curve_interpolates_never_extrapolates_and_reads_noise_as_zero`, `tests/render/test_assembly.py::test_transfer_is_interpolated_onto_the_tables_grid`
- **Many objects, and class and instance labels.** At most 81 objects and 6 materials, and class and instance layers are not compared. Unit tests check material, class and instance labels across tiles. Covered elsewhere (not run here): `tests/render/test_tiles.py::test_an_asymmetric_scene_is_in_its_place_across_tiles_with_the_right_names`
- **Everything after the surfaces: atmosphere, sensor and files.** Path radiance, transmittance, light scattered between neighbours, band responses, noise and the written image are not run by this command. They have their own tests. Covered elsewhere (not run here): `tests/render/test_assembly.py::test_uniform_scene_matches_closed_form`, `tests/render/test_assembly.py::test_uniform_field_through_assembly_and_instrument`
- **Large coordinates and high orbits.** All cases are within 50 m of the origin with the camera 50 to 500 m up. A unit test covers a 2 cm object kilometres from the origin seen from 800 km. Covered elsewhere (not run here): `tests/render/test_renderer.py::test_orbital_altitude_and_kilometre_coordinates_keep_their_precision`
- **Wide fields of view.** The cases span only a few degrees. A unit test checks only where the camera's rays go. Covered elsewhere (not run here): `tests/render/test_camera.py::test_rays_agree_with_the_validation_camera`
- **Glossy, leaf-like and terrain surfaces.** These cases are all matt (Lambertian). Gloss and leaves have unit tests against closed forms; terrain is not in the scene format yet. Covered elsewhere (not run here): `tests/render/test_leaves.py::test_a_leaf_sheet_over_ground_matches_the_closed_form`, `tests/render/test_mixtures_and_gloss.py::test_a_glossy_plate_matches_the_closed_form_and_quadrature`, `tests/render/test_mixtures_and_gloss.py::test_gloss_is_reciprocal`
- **Light from below the horizon.** Every scene has ground, which would hide a renderer that lights scenes from below.
- **The meaning of the scene document.** The expected values and the renderer read object positions and the camera from the same document. Image orientation is now defined in docs/guides/specs.md and checked at nadir; if another part of the specification is ambiguous, both could agree on a reading users do not expect. Covered elsewhere (not run here): `tests/render/test_camera.py::test_top_is_north_and_right_is_east_at_nadir`
- **Settings of everyday renders.** These runs draw pixel positions independently and allow 40 reflections; ordinary renders spread the positions evenly and stop at 24. A unit test checks that the two sampling schemes agree on average. Covered elsewhere (not run here): `tests/render/test_renderer.py::test_stratified_pixels_agree_with_independent_ones_in_the_mean`, `tests/render/test_l1.py::test_oracle_case_with_stratified_pixels`
- **The other ray caster and the noise estimate.** This command uses one ray-casting library (Embree). The same cases with Mitsuba's, and the renderer's own estimate of its noise, are tested separately. Covered elsewhere (not run here): `tests/render/test_l1.py::test_oracle_case_mitsuba`, `tests/render/test_noise.py::test_the_default_estimate_reads_close_over_a_sunlit_region`

### Limits of individual tests

- Flat, shadow-free cases (plates, mixed pixels) cannot see errors in shadows, sky direction (except the tilted plate) or light bouncing between surfaces.
- The white furnace passes any error that conserves energy, including wrong geometry.
- The hollow sphere averages over all directions, so it barely sees how light is scattered.
- In the two-wall scene only 4 to 7% of the signal is reflected between the walls (in the shaded floor all of the direct sunlight part).
- The orientation case is judged here by brightness; small shifts below about a pixel pass.
- The consistency checks pass any renderer that is wrong in a consistent way, for example one that draws the wrong geometry.
- The sum of suns is coarse (see its resolution): it finds errors of several per cent, such as a missing factor of pi, not of 1%.

## Checked by other means (not run by this command)

These results come from elsewhere in the project and were not repeated here.

- **Radiance against reflectance in a whole image run.** In one full run of the car park demo at commit d6f818f, a straight line in surface reflectance fitted the at-sensor radiance of open, sunlit, level asphalt, concrete, lawn and two roof materials within 0.5% at 475 nm and 0.25% in the other four bands. This shows the image chain is consistent with itself, not that the radiance level is right. Checked once by hand; the method is in validation/README.md, section 'Radiance against reflectance'.
- **Comparison with Mitsuba's own renderer.** A scene with a box and a panel on reflecting ground. The test accepts a difference of up to 0.3% in the image mean, up to 2% in blocks of pixels, and |z| below 5; docs/development/STATUS.md (row WP-1.5) records agreement within 0.1%. Covered elsewhere (not run here): `tests/render/test_mitsuba_path.py::test_radiance_agrees_with_mitsubas_path_integrator`
- **Noise against repeated renders.** docs/science/physics/rendering.md, section 'Noise', records how noise falls with more samples (one 10 m pixel over buildings: 0.14% at 4096 samples).

## How to reproduce

At commit 3b6683e4eae369ac1162561ab4056d71e090dd9e, run `mise run setup` and then the command below. The same seed gives the same numbers on the same platform and library versions.

```bash
mise run validate
```
