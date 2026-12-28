# Level L1 validation: scenes with known answers

Expected transfer (`K_dir`, `K_sky`) for scenes simple enough to solve without a renderer (development plan, section 8; conventions from ADR-0001, Amendment 1). Written without sight of the renderer, so that the answers cannot share its mistakes.

## The report

```bash
mise run validate                        # every case and check; writes out/validation/
mise run validate -- --quick             # seven cheap ones
mise run validate -- --case shadow_edge  # one, repeatable; --seed N changes the root seed
mise exec -- uv run python -m validation.report --out DIR
```

`validation/report` runs every case below, and the checks of case 10, against the real renderer, and writes `report.md`, `report.html` (one file with the figures inside) and `report.json` (`validation/report/model.py`). The exit code is 1 if a test fails or cannot run. A run with `--quick` or `--case` says that it is partial. A committed copy of a full run is [docs/science/validation/l1-report.md](../docs/science/validation/l1-report.md).

To add a case to the report, add it to `validation/report/entries.py` (a test compares that list with `all_cases()`). What the report says it does not test is in `validation/report/notes.py`; keep it in step with "Blind spots" below.

## Radiance against reflectance

A hand check of a whole `orss run`, not part of the report command and not repeated by any test (it needs a material pack). Made once at commit d6f818f on `examples/car_park_demo.run.yaml` (seed 11, starter pack from OpenSpecLib v0.3.0, 64 samples). From `product.zarr`, pixels were taken that hold one material only, are not shadowed (`shadow_fraction` 0 over a 15-pixel window) and are level (height range under 0.05 m over that window), for asphalt, concrete, lawn, bitumen membrane and clay tiles. For each band, `radiance = a + b x surface_reflectance` was fitted by least squares to the median of each material.

| Band | 475 nm | 560 nm | 670 nm | 720 nm | 840 nm |
|---|---|---|---|---|---|
| Largest residual | 0.45% | 0.21% | 0.07% | 0.06% | 0.06% |

A 31-pixel window gives the same within 0.04%. Limits: a straight line leaves out the small curvature from light bouncing between ground and air; concrete is far brighter than the rest in most bands and so largely fixes the line; and the slope and offset are fitted, so an error in the radiance level would not show.

## Using it

A renderer plugs in as one function:

```python
from validation.l1.cases import Case, all_cases
from validation.l1.checks import Transfer, run_case, summary


def render(case: Case, seed: np.random.SeedSequence) -> Transfer:
    # case.scene          a SceneSpec document (case.write_assets(directory) writes its meshes)
    # case.view           the camera: view.rays(u, v), view.axes, view.position_m
    # case.wavelength_nm  channels
    # case.sky            sky shapes; shape.evaluate(zenith_deg, azimuth_deg), the first is 1
    # case.vertices       reflections in a path; None means all
    return Transfer(k_dir_per_sr, k_sky, samples)  # (rows, cols, bands), (skies, rows, cols, bands)


for case in all_cases():
    results = run_case(render, case.with_vertices(8), np.random.SeedSequence(1))
    assert all(r.passed for r in results), summary(results)
```

`validation/l1/reference.py` is a working example. `Transfer` can also carry `abundance` and `shadow_fraction` truth layers, which are then compared too.

Give `with_vertices` the renderer's real path limit. The expected values of the interreflecting cases change with it: for the ported sphere in the brightest channel, 24 reflections instead of all is 0.4% low, and the comparison sees that. If the renderer uses Russian roulette without a limit, leave `None`.

`run_case` renders 16 times with independent seeds and makes two tests per image: each pixel, and the image mean. Both need `|z| < 5` after subtracting the case's own bound. The standard error is converted from Student's t, because 5 "sigma" from 8 or 16 renders is not rare. The image mean must also be precise enough to see a 1% error (`resolution`), counted as the pass rule counts it (Student's t for the number of renders, about 8 standard errors for 16), and beyond the case's own bound; otherwise a noisy renderer would pass everything. A case that needs more renders for that says so (`Case.renders`: the sunlit sloped receiver uses 32). Pixels with a sliver of another surface that few paths hit are left out of the per-pixel test only (`Oracle.testable`).

## Conventions fixed here

* Row 0 is the top of the image, column 0 the left, seen from the camera, not mirrored. The top points towards `heading_deg`; at heading 0 and nadir, row 0 is north and column 0 west. **The sensor document does not define this yet.**
* The boresight passes through `target_m`; `altitude_m` is above the target. For targets on the ground this is the platform block of a sensor document, with `nadir_gsd_m = altitude x pitch / focal length`.
* Pixels average over their area with equal weight (box filter).
* The sun is a point. `sunlit_fraction` gives the penumbra for a disc.
* The ground is endless. Planes block light from both sides. No expected value depends on how the back of a plane reflects.
* The ported sphere needs flat (not smoothed) mesh normals. Its triangles face inwards.

## Cases

Bounds are the largest error of the expected value itself. `rho` is reflectance, `n` the surface normal, `s` the direction to the sun.

| Case (`validation/l1/cases.py`) | Expected value | Evidence besides the tracer | Bound |
|---|---|---|---|
| 1a `horizontal_plate` | `K_dir = rho cos(zenith)/pi`, `K_sky,0 = rho` | Closed form | 1e-12; 1e-10 for other skies |
| 1b `tilted_plate` | `rho max(0, n.s)/pi`; `rho (1 + cos tilt)/2`; closed form for a sky gradient; quadrature for a lobe | Closed forms; plain hemisphere sum to 1e-5 | 1e-12, 1e-10 |
| 2a `white_open_furnace` | `K_sky,0 = 1` everywhere when every surface is white and the sky isotropic; lower with a path limit | Zero-variance trace gives exactly 1 | exact |
| 2b `ported_sphere` | Integrating sphere, port share `f`: `rho f sum (rho(1-f))^k`; sun term likewise | Energy balance; limits | 0.1% (mesh facets) |
| 2c `closed_enclosure_radiance` | `L_e (1 - rho^(N+1))/(1 - rho)`. Formula only: ORSS transfer has no emitting surface | Closed box traced without variance | exact |
| 3 `perpendicular_plates` | Radiosity equation solved at Gauss nodes, any path limit | Form factors against published cube values; refinement | 1e-6 |
| 3b `coloured_shadow` | As 3, with the floor in the shadow of a black screen: its `K_dir` is all light from the sunlit wall | Wall radiance x form factor at one pixel, two reflections | 1e-6 |
| 4 `shadow_edge` | Umbra from projection; `K_dir = 0` inside; `K_sky,0 = rho (1 - F(slab))` | Edges by hand; Lambert's polygon formula | 1e-12 sun, 2e-5 sky |
| 5a `diagonal_mixture` | Area fractions by clipping; exactly one half at 45 degrees | Trapezium areas by hand | 1e-12 |
| 5b, 8 `panel_mosaic` | `cos(zenith)/pi x sum(abundance x reflectance)` | Fractions add to 1; random points | 1e-12 |
| 6 `sloped_receiver` | `rho/pi x` direct integral of sky x cosine over the visible sky | Endless-wall closed form; polygon formula; refinement | 1e-6 |
| 7 `orientation_scene` | Panels, post and shadow projected to the image | Each of the eight orientations recovered | 1.7% of the peak, from 1 mm panel height |
| 9 `oblique_box` (`"box"`, `"ground"`) | Projected faces, hidden ground, shadow | Face areas and displacement `H tan(zenith)` by hand | 1e-12 sun, 2e-5 sky |

Every case is also compared with `validation/l1/tracer.py`, a brute-force path tracer that uses no form factors, clipping or area formulas. It does share the camera and the scene-to-polygon code with the oracles. Those are tested against hand coordinates instead (`tests/validation/test_geometry.py`).

Tools for cases 7 and 8:

* `orientation.match_orientation(image, expected)` names which of the eight orientations an image has. It ignores gain and offset, so it also works on a radiance product or a quick-look. `orientation.diagnose(k_dir)` also tries three wrong sun-azimuth conventions and a reversed heading.
* `alignment.ShiftFinder(case)` measures the displacement of a radiance image or of abundance maps, each on its own, in pixels. `alignment.mixture_residual` compares the two directly.

Checks that need no expected image (case 10, `validation/l1/checks.py`):

* `check_sky_superposition`: the transfer of a combined sky is the combination of transfers.
* `check_reflectance_linearity`: half the reflectance gives half the signal, where nothing interreflects.
* `check_reciprocity`: swapping sun and camera leaves the light sent out by a finite object unchanged, interreflection included.
* `check_sky_from_sun`: the sky transfer is the sun transfer integrated over the hemisphere. This ties the two units together on any scene. It is coarse: with 1024 suns it sees errors of several per cent, not 1%.

## What each case finds, and what it cannot

Each row is a deliberately wrong renderer run by `tests/validation/test_checks.py`. "Cannot" means the wrong renderer passes that case.

| Fault | Found by | Cannot be found by |
|---|---|---|
| `K_dir` per unit horizontal irradiance | plates, mosaic | a receiver in shadow |
| `K_sky` per unit irradiance (factor of pi) | plates, receiver, shadow edge | |
| Sun azimuth counter-clockwise | tilted plate, shadow edge, box | horizontal plate, mosaic |
| Sky azimuth counter-clockwise | tilted plate, receiver, box | horizontal plate, and any case with only an isotropic sky |
| Anisotropic sky treated as isotropic | tilted plate, receiver, horizontal plate (through the lobe) | any case with only an isotropic sky |
| Sky factor of a slope left out | receiver | |
| Sun and sky pass through objects | receiver, shadow edge | horizontal plate |
| One reflection only | ported sphere, two plates, coloured shadow | every other case |
| Eight reflections where all are expected | ported sphere | two plates (the rest is too small) |
| Channels reversed | plates, two plates, sphere | |
| Image transposed | mosaic, shadow edge, box | horizontal plate |
| Shift of half a pixel | mosaic, diagonal, shadow edge, box | horizontal plate |
| Pixel centres instead of pixel averages | mosaic, slanted line, box | horizontal plate |
| 0.5% too bright | plates, mosaic, two plates, sphere | |

Limits of the individual cases:

* 1, 5, 8: flat and shadow-free, so blind to visibility, sky direction (except 1b) and interreflection.
* 2a: blind to any error that conserves energy, including wrong directions of scattering, wrong visibility and wrong geometry. It says nothing about the sun.
* 2b: averages over the whole sphere, so it is nearly blind to the angular distribution of scattering.
* 3: 4 to 7% of the signal is interreflected, so an error in that part is diluted about twentyfold. In 3b the floor's `K_dir` is nothing else.
* 4, 6, 9: everything that casts a shadow is black. They cannot find a wrong colour of light reflected into a shadow; 3b can.
* 7: judged by correlation, so blind to brightness, to spectral errors that leave the pattern, and to shifts below about a pixel.
* 8: `mixture_residual` is blind to a shift shared by radiance and labels. `ShiftFinder` is not.
* 10: every check passes for a renderer that is wrong in a linear and reciprocal way, for example one that renders the wrong geometry.

## Blind spots: effects in the first image that nothing here tests

1. **Reflection off the object that casts the shadow.** Every occluder is black. 3b tests light from a sunlit wall into a shadow cast by something else, for the sun and an isotropic sky. A car that shades the ground and also lights it, standing on it, is not tested.
2. **Curved primitives.** Spheres appear only in the white furnace, where shape does not matter, and cylinders nowhere. The first example scene has both.
3. **Meshes.** One mesh, without materials per face, texture or smooth normals. Import scale, axis order (glTF is y-up) and winding are not tested.
4. **Object scale and combined rotations in the renderer.** The scenes rotate about one or two axes and never scale. `examples/scenes/vehicles.yaml` scales its shed.
5. **The sun's disc.** The oracle is a sharp edge. `sunlit_fraction` gives the penumbra, but no case uses it. At 0.1 m pixels a 10 m building has a penumbra of about 0.2 m at 45 degrees.
6. **Spectra between channels.** Three wavelengths at table nodes. Interpolation of reflectance and of `K` between transfer nodes (0.6% at a red edge, per ADR-0001) is not tested.
7. **Many materials and objects.** At most 81 objects and 6 materials, so index overflow, id mix-ups beyond that and instancing are not tested. Instance and class masks are not compared at all.
8. **Everything after transfer:** path radiance, transmittance, adjacency, coupling, band integration, noise and the written file. `match_orientation` can be applied to the final file, and should be.
9. **Precision far from the origin.** All scenes are within 50 m of it, with the camera 50 to 500 m up. Single-precision self-intersection at orbital altitude or with coordinates of kilometres is not tested.
10. **Wide fields of view.** Pixels are equal in image coordinates. The change of ground area and view angle across a wide image is tested only through the camera's own geometry, one or two degrees at most.
11. **Non-Lambertian and transmitting surfaces**, terrain, and thin-leaf canopies: not in the scene format yet.
12. **Sky from below the horizon.** All scenes have ground. A renderer that lights scenes from below would be hidden by it.
13. **The scene document's meaning.** Oracles and tracer share one reading of transforms and of the camera. If the specification itself is ambiguous (image orientation, back faces of planes), both sides could agree on a reading that users do not expect.

# Level L5: a real Sentinel-2 image

Step A of [the comparison](../docs/development/design/sentinel2-comparison.md): the desert site at Gobabeb and a lake as a dark target. What is committed is in `l5/stored/` (see its `NOTICE.md`); the data themselves are fetched by list.

```bash
mise exec -- uv run python -m validation.l5.fetch --out data/sentinel2    # about 1.2 GB
mise exec -- uv run python -m validation.l5.prepare --data data/sentinel2 # stored arrays; the mast's values stay in data/
mise exec -- uv run python -m validation.l5.desert                        # ORSS; needs the gas table and the measured sun
mise exec -- uv run python -m validation.l5.compare                       # the uncertainty table and A1 to A4
mise exec -- uv run python -m validation.l5.figure                        # the figure, written beside the local files
mise exec -- uv run python -m validation.l5.lake --data data/sentinel2    # the dark water
```

The mast's values are not committed, because the two licences of the HYPERNETS files disagree (credits: `l5/stored/NOTICE.md`), so `compare` and `figure` need the local file that `prepare` writes (`ORSS_L5_DERIVED` names another folder). The tests of the arithmetic run without it; the real result is tested by the `external` tests. Step B, a town, is below.

**How the air is given to ORSS.** An atmosphere document takes measured depths (`aod_measured`, [specs](../docs/guides/specs.md#air-that-was-measured)). The script uses the Python interface to the same fields: every AERONET depth of the hour, the Ångström exponent fitted to them, the AERONET water vapour and ozone, and ORSS's desert single-scattering albedo and asymmetry, which are assumed, not measured.

The stored results were computed from radiance and reflectance without sensor noise or digital numbers: the Sentinel-2 presets' band shapes, blur and pixel sizes only. The presets' noise (added later, for `dn`) changes none of them.

**The result, and only this strong.** At one bright, flat desert site on one day, ORSS's top-of-atmosphere reflectance was 0 to 4 % above Sentinel-2B's in ten bands, within the stated uncertainty. Water-vapour, cirrus and 2.2 um bands were not judged. Twice the uncertainty per band cannot see an error that all bands share. `stored/desert_results.json` holds only the verdicts, and the mean and range in whole percent.

**Step B, the edge of Utrecht** (opened once, on 2026-12-24): six of the seven limits failed and one could not be computed. The [page](../docs/science/validation/sentinel2.md) has the pictures, the limits and how to repeat it; `l5/stored/utrecht_*` holds the choices, the measures, the results and the causes.

**The mast's azimuth was corrected after the result had been seen.** The HYPERNETS files were made with hypernets_processor v1.0, whose viewing azimuth is the direction the instrument looks, 180 degrees from the satellite convention ([version notes](https://hypernets-processor.readthedocs.io/en/latest/content/developers/version_note.html)); the files' own attribute says otherwise. The mast's data agree with the notes: at 60 degrees the gravel is brightest where that reading puts the view on the sun's side. The first reading is still computed, as `stated`.

**The budget was changed after review.** The term from mast to pixel is now the measured scatter between near-nadir views, 3.1 %, not 1.5 %. The limit A1 keeps the 1.5 % fixed before. Polarisation is in the budget and is also a bias: ORSS is expected to be low in the blue.

**The dark water** range is a floor (a black lake that reflects nothing at its surface), not a prediction of a real lake.
