# ADR-0005: View geometry over the frame

| | |
|---|---|
| Status | Accepted, 2026-12-22 (WP-1.14 design), with the conditions under [Conditions of acceptance](#conditions-of-acceptance) |
| Affects | atmosphere backends, assembly, camera, sensor spec, run service, product, geometry checks and views |

## Context: where one angle or one position is used today

| Place (main at 72db390) | What is single | What it affects |
|---|---|---|
| `services/atmosphere.py:203-250` | one `SunViewGeometry`: view angle at the scene centre, sun at the scene origin | everything computed from the tables |
| `atmosphere/discrete_ordinates.py:505, 633-712`; `points.py` | path radiance and both upward transmittances at that view | the same |
| `services/run/pipeline.py:345-379` | one table set; the renderer gets one sun direction | radiance, shadows, `K_dir` |
| `render/assembly.py:697-731` | `L_path`, two-way terms, `t_d` (adjacency), sky coupling: one value per wavelength | path radiance, view transmittance, adjacency |
| `services/run/pipeline.py:668-671` | one `cos(sun zenith)` | `toa_reflectance` |
| `render/camera.py:83-89` | one position; `altitude / cos(zenith)` on a flat Earth | pixel footprint of a pointed satellite |
| `services/run/plan.py:95-105`; `render/camera.py:6-10` | image extent and GSD from the centre or nadir pixel | surroundings warning, recorded GSD |
| `instrument/spec/models.py:338-367`; `instrument/params.py:255-270` | platform `fixed`; one pixel solid angle | no pushbroom; no off-axis falloff (stays out of scope) |

Already per pixel: ray directions, so surface BRDF, water glint and sky reflection see the true angle (the sky bases do not depend on the view). Labels hold no view or sun angle, range or GSD. `services/run/accuracy.py` estimates the error at the frame's edge at 450 nm and warns above 1 %.

## The error

Calculated with the repository's discrete ordinates (32 streams at every gas point, no anchor correction), local HITRAN gas table, US Standard profile at 1013.25 hPa, aerosol scale height 2 km, sun zenith 45°, Lambertian ground of reflectance 0.05. Clear: continental, AOD 0.1; hazy: urban, AOD 0.5. Value: at-sensor radiance with the centre's angle over radiance with the edge pixel's own angle, minus 1, in %. "Away": the sensor is on the sun's side of the pixel (it looks away from the sun); "towards": the opposite. Flat uniform ground; satellite at 600 km, spherical Earth.

| Case, edge pixel | Air, direction | 450 | 550 | 670 | 865 | 940 | 1650 nm |
|---|---|---|---|---|---|---|---|
| Drone 120 m, 30° half-angle (60° field) | clear away / towards | −1.1 / −0.4 | −0.5 / −0.3 | −0.2 / −0.3 | −0.1 / −0.2 | +0.2 / +0.1 | 0.0 / −0.1 |
| | hazy away / towards | −1.0 / −2.5 | −0.4 / −2.0 | −0.1 / −1.5 | 0.0 / −1.1 | +0.3 / −0.6 | +0.1 / −0.4 |
| Drone 120 m, 45° (90° field) | clear away / towards | −2.2 / −1.7 | −1.0 / −1.2 | −0.5 / −0.8 | −0.2 / −0.6 | +0.6 / +0.2 | 0.0 / −0.2 |
| | hazy away / towards | −2.9 / −6.8 | −1.4 / −5.3 | −0.7 / −4.1 | −0.2 / −2.8 | +0.6 / −1.7 | 0.0 / −1.0 |
| Airborne 3 km, 20° (40° field) | clear away / towards | −7.4 / +1.2 | −4.3 / +0.2 | −2.1 / −0.6 | −0.6 / −0.8 | +0.4 / 0.0 | +0.1 / −0.5 |
| | hazy away / towards | −4.4 / −6.6 | −1.7 / −7.4 | +0.1 / −7.1 | +1.0 / −5.8 | +2.1 / −5.2 | +0.8 / −2.5 |
| Satellite nadir, 100 km swath (±5.2° at the ground) | clear away / towards | −3.0 / +2.5 | −2.2 / +1.8 | −1.3 / +1.0 | −0.5 / +0.3 | −0.5 / +0.4 | 0.0 / −0.1 |
| | hazy away / towards | −2.1 / +1.4 | −1.1 / +0.4 | −0.2 / −0.3 | +0.4 / −0.8 | +0.4 / −0.7 | +0.4 / −0.5 |
| Satellite 30° off nadir (33.2° at the ground), far edge of 100 km (36.9°) | clear away / towards | −3.8 / −2.6 | −2.9 / −2.1 | −2.0 / −1.7 | −1.0 / −1.2 | −0.4 / −0.6 | 0.0 / −0.4 |
| | hazy away / towards | −3.8 / −4.3 | −3.1 / −4.7 | −2.3 / −4.7 | −1.3 / −4.1 | −0.8 / −3.9 | −0.2 / −1.9 |

The near edge of the pointed satellite has the opposite sign and about the same size. Across the sun errors are smaller (up to 4.0 %, airborne and drone 45°, both hazy). At reflectance 0.3 they are mostly under 1 % and at most 1.8 %. **Every case in the brief exceeds 0.5 %.**

## Decisions

### 1. When one angle is good enough

**Decision.** With `δ` the largest angle, in degrees, between any pixel's view direction and the image centre's, and `θc` the centre's view zenith: one angle if `δ·(1 + 3·tan θc) ≤ 1`, else the view lattice (decision 2). So δ ≤ 1° at nadir, 0.37° at 30°, 0.25° at 45°, 0.16° at 60°.

**Reason.** Calculated: pixels 1° from the centre direction differ by up to 0.54 % at nadir, 1.0 % at 30°, 2.2 % at 45° and 3.6 % at 60° (dark ground, worst of six wavelengths, two atmospheres, all directions; at 30° looking towards the sun 1.2 %). Taken linearly, the rule keeps the error near 0.6 % at sun 45°. At sun 70° (450 nm only) the figures per degree are up to 1.8 times larger, so up to 1.0 % (the review of WP-1.14c measured 0.97 % at 865 nm, view zenith 45 and 60°, hazy). Narrow frames take **today's code path, byte for byte**. Rejected: a fixed angle (too loose off nadir); deciding from the computed tables (exact, but output would switch code paths with haze and wavelength, and tests could not predict which).

Consequence: most drone frames leave the one-angle path (512 pixels of 10 cm at 500 m is already 4° to the corner), so their radiance changes once. That is the point, and it needs a release note.

### 2. Atmosphere: one solve, a lattice of views

**Decision.** The two `pydisort` solves at a wavelength or gas point do not depend on the view: the returned function takes arrays of `μ` and `φ`. Evaluate it at a fixed lattice, view zenith 0, 5, …, 75° and relative azimuth 0, 30, …, 180° (the other half is its mirror image about the principal plane). The lattice is **global**, never fitted to the frame, so a pixel's value does not depend on the crop. 75° exists only to support interpolation at 70°. Store only the nodes the frame touches.

View-dependent arrays: `L_path`, `T_up`, `t_d`, the two-way and adjacent terms, the coupling terms. Not view-dependent: irradiances, sky coefficients, spherical albedo.

**Interpolate** the finished band arrays (never optical depths or transmittances averaged over gas lines) with 4-point cubic Lagrange in zenith and azimuth, mirrored through nadir and about the principal plane. Each quantity is interpolated directly.

Calculated worst error against direct values every 1° and 5°, six wavelengths, clear and hazy, reflectance 0.05 and 0.3, sensor at 3 km and in space, sun 45°:

| Scheme | to 30° | to 45° | to 60° |
|---|---|---|---|
| Cubic, 5° × 30° (**chosen**) | 0.06 % | 0.17 % | 0.40 % |
| Cubic, 5° × 15° | 0.006 % | 0.02 % | 0.06 % |
| Linear, 5° × 15° | 0.19 % | 0.35 % | 0.70 % |
| Linear, 10° × 45° | 1.3 % | 2.5 % | 3.5 % |

Airmass `1/μ` as the coordinate, or `ln T` as the quantity, made no consistent difference. From 60 to 70° the cubic stencil was cut off at the top in the prototype (2 %); the 75° row removes that and the package must show it. Sun 60° and 70° were not tested for interpolation.

**Forward peak and glint.** For an upwelling ray the scattering angle is at least `180° − θs − θv`, so with both zeniths at most 70° the haze's forward peak is never in the path radiance, and the Henyey-Greenstein backscatter is smooth. Glint is a surface effect and is traced per pixel.

**In the image.** Tables are formed at control points on a grid fixed to the image, at most 2° of view direction apart, by the cubic above, and blended bilinearly between them per pixel, two control rows at a time. This holds assembly to 4 times the node arithmetic (16 times if each pixel used its cubic stencil) and memory to about 0.13 GB for a 90° frame at 2101 wavelengths. The 2° spacing is **not yet measured**; the expected extra error is below 0.05 %, and it must be shown.

**Cost** (measured on one loaded core). One solve pair costs 76 ms CPU at 32 streams and 2.7 ms at 8; evaluating 112 views instead of 1 adds 2.6 ms and 0.24 ms: **about +3 % and +9 %**. Gas products and each node's tables take about 0.08 s of main-process CPU per node at 400–1000 nm and 0.2 s at 400–2500 nm, measured on the built code (1 view 2 s, 60 views 14 s, 240 views 50 s; an earlier figure of 1 and 4 ms here was wrong). A node holds about 86 arrays; in a run, 240 views take 0.94 GB against 0.35 GB for one at 400–2500 nm, which the run's estimate counts. The increase in assembly time is unmeasured.

**Cache.** One entry per node, keyed as today plus the lattice indices and a lattice version. Vectorised evaluation differs from a single evaluation by up to 1e-14 (measured), so a node must never share a key with a one-angle table; the full lattice is always evaluated, so a node's bytes do not depend on which frame asked first. The default 500 MB bound holds 3 full-lattice sets at 2101 wavelengths, more when a frame touches few nodes.

**Rejected:** a full solve per node (hundreds of times the cost); more one-angle tables at corners, blended (no accuracy bound, costs a solve each); scaling `T` by airmass and keeping `L_path` single (path radiance is the larger error); a lattice in the frame's own coordinates (values depend on the crop); tables per pixel (gas points × pixels).

### 3. Ground height, later

A third axis: whole lattices at 2 or 3 ground heights (own pressure, column, and sensor height above ground), linear in height per pixel from the traced height. These are separate solves, so solve cost multiplies by the number of heights. ADR-0003's 300 m warning stays until then. The node key, the control points and the blend take the third index without change of design.

### 4. Curvature

- **The ground angle stays the meaning of `view_zenith_deg`**, which the atmosphere already needs. A satellite's off-nadir angle is `asin(R sin θ / (R + h))`: 3.2° less than θ at 30° off nadir from 600 km. Record both.
- **Camera distance** becomes the spherical slant range `√((R cos θ)² + h² + 2Rh) − R cos θ` where it differs from `h / cos θ` by more than 0.1 %. Flat distance is too long by 1.3 % at θ = 30°, 4 % at 45°, 12 % at 60° (600 km). Aircraft are unaffected. Pointed satellite runs change.
- **Per-pixel angles** use the local vertical at the pixel (tilted by `d/R` from the frame's). It costs nothing and removes ADR-0003's 0.45° at 50 km from angles and lattice. Geometry stays flat, and ADR-0003's limits (silent to 10 km half-width, warning to 50 km, refused beyond) are unchanged. A wider swath needs curved ground and is out of scope.

### 5. Sun over the frame and over time

**Decision.** One sun direction per image, at the origin and mid-time. Label layers give each pixel's true sun angles; warn when they differ from the one used by more than 0.25°, stating `1.75 %·tan θs` per degree of direct-sun radiance.

From geometry (not from a solver): across a 100 km swath the local sun zenith spans ±0.45°, so ±0.8 % of direct irradiance at 45° and ±1.7 % at 65°; this is **above 0.5 %** and is warned, not corrected. During a satellite pushbroom scene (100 km in 15 s) the sun moves 0.06°: ignore. An aircraft line of 10 km at 60 m/s takes 170 s, up to 0.7°, about 1 %: warned. Correcting it means a sun per tile in the renderer, or a flat-ground factor in assembly that is wrong for shadows; neither now.

### 6. Pushbroom

**Decision.** `platform.type: track` with `camera.type: pushbroom` (detector columns, pixel angle, line rate, line count). Version 1 motion: constant height, speed and heading in a straight line (aircraft) or along a great circle (satellite, speed from the altitude), constant roll, pitch and yaw, optionally a per-line table of attitude offsets. `PushbroomCamera.rays(u, v)` offers the framing camera's interface: origin and attitude from line `floor(v)`, angle within the pixel from the fraction. The tracer and tiles need no change.

- Each line is instantaneous. Smear over the integration time belongs to the instrument's MTF (WP-3.x).
- **Product:** per line, time since start, position (local metres, and latitude, longitude, height with an origin) and roll, pitch, yaw; per pixel, optional layers `view_zenith_deg`, `view_azimuth_deg`, `sun_zenith_deg`, `sun_azimuth_deg`, `slant_range_m`, `gsd_along_m`, `gsd_across_m`. Layers are computed from pixel-centre rays and the traced height, and are off by default, so default products keep their bytes.
- **Out of scope:** rolling shutter (the same `rays(u, v)` could take it later), orbit propagation from TLEs, Earth rotation, RPCs, refraction.

## Refused or warned about

| Condition | Result |
|---|---|
| Any pixel's view zenith above 70° | refused, naming the field of view or pointing (today only the centre is checked, so some wide tilted frames that run now will be refused) |
| Swath half-width over 10 / 50 km | warned / refused (ADR-0003) |
| Sun angle differs across the image or scene by over 0.25° | warned |
| Pushbroom track that changes height, or attitude offsets that move pixels past 70° | refused |
| Terrain relief over 300 m, before the height axis | warned (ADR-0003) |
| Orthographic camera | one angle, exact for parallel rays |

The present view-angle warning is removed for lattice runs; a note states the lattice and its error bound. `toa_reflectance` keeps the one sun angle and its layer note says so.

## Conditions of acceptance

Where these differ from the text above, these hold.

- A run records which path it took, one angle or lattice. Radiance of wide frames changes once, with a release note.
- One sun per image, with the warning and the true angles as labels, for now. Correcting it is package 1.14i.
- A refusal above 70° names the edge of the image, how far over it is, and a tilt or field of view that would work. A shipped example or preset that hits it is reported to the owner.
- The 75° row must bring interpolation from 60 to 70° under 0.5 %, shown at sun zeniths of 30, 60 and 70°.
- The 2° spacing of the control points is measured with the worst case that has no glint.
- The error table of this record is repeated at sun zenith 70° in package 1.14e.
- No outside tables. Validation is: the single-scattering closed form at small optical depth, reciprocity, the principal-plane symmetry, and one comparison with a solver that shares no code with ORSS (a small Monte Carlo or successive-orders calculation written in the test), at two or three view angles off nadir, |z| < 5. A published case is cited only once its numbers have been read. This replaces the published comparison under Testing.

- Amended in WP-1.14b: the lattice is 5° × 15° (208 nodes), not 5° × 30°, and the interpolation is Catmull-Rom cubic convolution (continuous first derivative) on the variables listed in `docs/science/physics/atmosphere.md`, "Between the nodes". With 5° × 30° and the values themselves the path radiance was up to 5.5 % off between 60 and 70° at sun 70°; logarithms on 5° × 15° give 0.38 %. Evaluating more nodes costs little, as they come from the same solves; cache entries per full lattice grow from 112 to 208.
- Amended after the review of WP-1.14b: azimuths 7.5 and 172.5° added (16 × 15 = 240 nodes; slopes from parabolas, Catmull-Rom where the spacing is equal). Without them the path radiance was 0.40 % off at view zenith 69°, relative azimuth 170°, sun 70°; with them 0.07 % there and 0.17 % at (69°, 157°). The evaluation of 32 more nodes adds about 1 % to the solving time (estimated from the measured cost per node). Tables of `|g|` above 0.85 are refused. A full lattice is now about 380 MB at 2101 wavelengths. Measured on 144 wavelengths with the gas table: 109 kB a node, so about 330 MB for a full lattice at 2101 wavelengths, and the default 500 MB bound holds one such set.

- Amended in WP-1.14c: control points are at most 1° apart, not 2°. At 2° the blend differs from interpolation by up to 0.47 % (above the 0.05 % expected here), at 1° by up to 0.12 %. Satellite ranges differ from the flat ones by 1.7 % at 30° off nadir (33° at the ground) from 600 km.
- Amended after the review of WP-1.14c: the 1° is measured between the view directions at the ground, each from its own vertical, not at the camera; from 35 786 km the two differ ninefold.
- Built in WP-1.14d: a wide frame solves the lattice only; what has one view (environment, sky bases, noise) takes tables interpolated at the centre's. The assembly scales, per pixel, the light leaving it (formed once, with the centre's tables) by `T_up` times the change of the direct two-way ratio, and adds the path and surroundings' light: exact without gas lines, and two spectra to blend per pixel instead of twelve. The one-view error estimate (`view_angle_error`) is made only for frames with one view.
- **Release note (WP-1.14d).** A frame too wide for one view now gives each pixel the atmosphere of its own view, so its radiance differs from that of earlier versions, by some percent towards the edges; narrow frames are unchanged. Sampling-noise layers, the light of the surroundings and the live picture still use the centre's view.

## Testing

| Test | Oracle and tolerance |
|---|---|
| `T_up` at each node, one wavelength, homogeneous layer | `exp(−τ / μ)`, rel 1e-12 |
| Thin layer (τ = 1e-4) path radiance over zenith and azimuth | single scattering `ω P(Θ) E μ0 (1 − e^(−τ(1/μ + 1/μ0))) / (4π (μ + μ0))`, rel 1e-3 (second order scattering is of order τ) |
| Node against a direct `compute` at that view, gas and no gas | rel 1e-10 |
| Between nodes, frame directions not on the lattice | direct solution; within 0.2 % to 45°, 0.5 % to 70° |
| Principal plane: +Δφ and −Δφ; mirrored camera over a mirrored scene | equal to rel 1e-12 for the tables; renders agree at |z| < 5 |
| Tiles in any order, 1 and 4 workers; a crop against the full frame | identical bytes |
| Frames under the rule of decision 1 | identical bytes to main |
| Angle and range layers | closed forms on the sphere (nadir, edge, 30° pointed) |
| Published values | Garcia and Siewert 1985, *Transport Theory Stat. Phys.* 14, 437 (haze L, upward radiance at several angles), for the vectorised evaluation; see below |

The published comparison is **not yet checked**: the paper was not read; a later paper (Bailey and Kedziora-Chudczer, *MNRAS*, arXiv:1109.3748) is reported by a search summary to reproduce it with DISORT. It calls the solver with that phase function, not ORSS's atmosphere, and may cover only azimuth averages. Natraj, Li and Yung 2009 (*ApJ* 691, 1909) tabulate zenith and azimuth but with polarisation, which the scalar solver misses by up to about 4 % (`docs/science/physics/atmosphere.md`), too coarse for this. An independent scalar code run once over several views, as was done for the backend with SASKTRAN2, is the fallback.

## Packages

About a day each. "Shared" marks files that WP-1.13f or WP-2.9b-4 also change; those packages should start after both merge.

| Package | Testable outcome | Files | Shared | After |
|---|---|---|---|---|
| 1.14a Views from one solve | `compute_views` returns lattice tables for gas and no gas; closed forms, direct agreement, cache keys | `atmosphere/discrete_ordinates.py`, `points.py`, `gas_tables.py`, new `views.py`, `services/table_cache.py` | none | now |
| 1.14b Interpolation | cubic stencil with mirrors; between-node bound including 60–70° and sun 60°, 70° | new `atmosphere/views.py` functions | none | a |
| 1.14c Pixel geometry and labels | angle, range and GSD layers on the sphere; spherical camera distance | new `render/view_geometry.py`, `render/camera.py`, `services/run/pipeline.py`, run spec | `camera.py` | 2.9b-4 |
| 1.14d Assembly over the view | the rule of decision 1; control points; byte identity, crop and tile order; refusals; assembly time measured | `render/assembly.py`, `services/run/pipeline.py`, `accuracy.py`, `notes.py`, `estimate.py` | `notes.py`, `estimate.py` | b, c, 1.13f |
| 1.14e Validation and notes | published or independent-code comparison; `docs/science/physics/assembly.md` | `validation/`, docs | none | d |
| 1.14f Pushbroom camera | spec, schema errors, `PushbroomCamera`, a render over a marker grid lands where closed forms say | `instrument/spec/`, `render/camera.py`, `services/run/renderer.py`, `plan.py`, `estimate.py` | `camera.py`, `renderer.py`, `estimate.py` | c, 1.13f, 2.9b-4 |
| 1.14g Pushbroom records and checks | per-line records in the product; geometry checks, plan and 3D views show the track | `io/`, `services/geometry/`, `services/scene3d/` | none seen | f |
| 1.14h Ground height axis | two or three lattices blended by pixel height; error against direct solutions | `views.py`, `assembly.py`, `pipeline.py` | with terrain work | d, 2.9b-4 |
| 1.14i Sun per tile | the sun direction of each tile in the renderer and its tables, against the 0.8 % of direct irradiance at 45° (1.7 % at 65°) between the middle and an edge of a 100 km swath | `render/renderer.py`, `tracer.py`, `assembly.py`, `pipeline.py` | `renderer.py`, `tracer.py` | d |

`render/scene.py`, `tracer.py` and `render/renderer.py` need no change under this design, apart from package 1.14i.
