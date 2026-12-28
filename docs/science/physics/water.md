# Water: equations and constants

Working page for [ADR-0009](../../development/adr/0009-water.md). Each package of WP-8 adds what it built. Symbols: `a`, `b`, `bb` absorption, scattering and backscattering, m⁻¹; `λ` in nm; `n` refractive index of water; `θ` zenith angle; `μ = cos θ` in the water.

## The column as built (WP-8.1a)

`orss.render.water_column` holds the interface of ADR-0009, 1.3: below-surface `P`, `B_z`, `B_x` (sun and uniform sky) at 60 depth nodes and at direction nodes, `s` at the depth nodes and `(1 − F(1))/n²`. Every term but one does not depend on the azimuth of the view and stores radial nodes of `|u|`, 0 to 1.4 in steps of 0.1. The one that does, the path light `P` under the sun, stores a grid of `u` along (29 nodes, −1.4 to 1.4) and across (those 15) the sun's plane. The closed form below is that of water that only absorbs; water that scatters is [solved](#the-solver-wp-81b).

With `θ₀` the sun's zenith angle in air, `μ₀` and `μ` the cosines in the water of the sun and of the view (index 1.34), and `R(m)` the underside's reflectance at the water cosine `m` (1 beyond the critical angle):

    B_z(sun) = (1 − F(θ₀)) cos θ₀ · exp(−a d (1/μ₀ + 1/μ)) / π,   B_x(sun) = B_z(sun) tan θ₀(water)
    B_z(sky) = 2 ∫₀¹ (1 − F(c)) exp(−a d/μ(c)) c dc · exp(−a d/μ),   B_x(sky) = 0
    s        = 2 ∫₀¹ R(m) exp(−2 a d/m) m dm,   P = 0

The path lengths of a view follow the index 1.34; Fresnel, the critical angle and `n²` use the true `n(λ)`.

**Depth nodes:** the dry bottom, then 59 a factor 2^(1/3) apart, from 0.49 mm (0.05 m / 2^(20/3)) to 325 m. Interpolation is cubic in the logarithm of depth over 4 nodes, linear to the dry bottom below 0.49 mm. A bottom deeper than 325 m is not there at all (the run says so).

**Error of the interpolation** against the closed form, pure water at 350 to 2500 nm, sun 30°, nadir view, bottom 0.4, random depths, in reflectance:

| Depth | Worst error | Note |
|---|---|---|
| 0.49 mm to 325 m | 0.00003 (at most 1.7 % of any value above 0.001) | |
| below 0.49 mm | 0.2, near 1935 nm (absorption 10⁴ m⁻¹), 99 % below 0.19; 0.0004 up to 1000 nm | a film of water on a shore, linear to the dry bottom; too bright in the strong infrared bands |

The built-in water (`pure_water`) takes `n` from Segelstein (1981; CC0, shipped in `render/optical_data/water/`) and, from 700 nm to 4000 nm, `a = 4πk/λ` from his `k`; outside 350 to 4000 nm a run that needs a wavelength is refused, and others give NaN with a note. Below 700 nm his `k` is many times that of pure water, so there the absorption is **illustrative** (rounded orders of magnitude from no source that was read, with more nodes at 575 and 590 nm, where a straight line between 550 and 600 nm read far too high) until WP-8.5. The run notes it.

## The solver (WP-8.1b)

`orss.render.water_solver` fills the same column for water that scatters; `water_column` picks it or the closed form and keeps the last four solutions under a SHA-256 of the optics, wavelengths, sun and settings.

**Method.** A homogeneous slab over a black bottom, in 16 quadrature directions a hemisphere (half within the critical angle) and 8 Fourier modes of azimuth. It starts as a slab of optical thickness below 10⁻⁸ with single scattering only and is doubled (van de Hulst); the depth nodes are a factor 2^(1/3) apart, so three doubling chains give all of them. The surface is then put on top: Fresnel reflection from below, `n` and `k` of the wavelength. The phase matrix is built from 16 Legendre moments after delta-M scaling (Wiscombe 1977: the share `f` of the forward peak counts as not scattered) and scaled, keeping reciprocity, so that no light is made or lost on the quadrature. The single scattering of the sun, and of the sky towards each view, is then replaced by the exact one of the uncut phase function (the TMS correction of Nakajima and Tanaka 1988, restated; the paper was not read). Wavelengths whose scattering albedo is below 10⁻⁴ take the closed form. Wavelengths are solved in classes of extinction `a + b`, each a factor of 16 wide, at most 64 at a time, so that the doubling of each, and so its result, does not depend on what it is solved with (beside water of `a` = 10⁴ m⁻¹ a shared start lost up to 11 % of a clear wavelength's furnace); the blocks run in up to 4 threads, never more than the run's workers, with the same bytes for any number. The bottom's light, cubic between depth nodes, is kept from dipping below 0 where nothing of it is left.

**What scatters.** `pure_water(salinity)` scatters by its molecules (Morel 1974, not read; the values of ADR-0009, section 3): `b = 0.00193 (550/λ)^4.32` m⁻¹ in sea water, 1.30 times less in fresh, phase function `(1 + 0.835 cos²ψ)/(1 + 0.835/3)`. `pure_water(None)` does not scatter. Anything else is added with `optics.with_scatterer(b_per_m, phase)`; particles take the function of Fournier and Forand (formula as in the Ocean Optics Web Book; `n` 1.10, `μ` 3.5835 give backscattering 0.0183, near Petzold's average particle). Choosing by backscattering fraction, and constituents by concentration, are WP-8.5. The absorption below 700 nm stays illustrative.

**Quadrature.** Worst relative error of `P` under the sun against 64 directions, turbid water (albedo 0.9, particles), 18 combinations of depth and view:

| Directions a hemisphere | 8 | **16** | 32 |
|---|---|---|---|
| Sun 30° | 3.2 % | 0.65 % | 0.09 % |
| Sun 60° | 1.9 % | 0.60 % | 0.22 % |

Every other term is closer (below 0.03 % at 16 for clear, turbid and albedo-0.99 water), and for `|u|` ≤ 1 (every view of flat water) 8 azimuth modes are within 0.6 % of 16. Beyond, steeper than the critical angle, they are not: up to 21 % with 16 nodes (median 0.05 to 0.4 %; in very thin layers single nodes near `|u|` 1.3 are off 10 to 33 times). Flat water never looks there; waves (WP-8.7) will, and must settle it. 16 is chosen: it halves the error of 8 at least twice over, and 32 costs several times the time for an error already far below that of the column's other assumptions. A starting slab of 10⁻⁶ instead of 10⁻⁸ loses up to 1.6 % of the light of a deep conservative slab; below 10⁻¹⁰ rounding shows.

**White furnace** (no absorption, white bottom, uniform sky; views to 75°, depths to 325 m, scattering 0.001 to 10 m⁻¹, both phase functions): the worst pixel is off by 0.05 %; the tolerance is 0.5 %.

**Without scattering** the closed form is used, bit for bit. Pushed through the solver with a scattering of 10⁻⁹ m⁻¹ the two agree within 10⁻⁴ of the dry bottom's value (the sky is summed over 16 directions against 64).

**What the column leaves out**, beside [the limits below](#declared-limits-with-sizes):

- *Sideways spread* (WP-8.10a). All light from the bottom is taken from the point the view ray meets; in truth much of it comes from around that point, so a dark patch on a bright bottom looks brighter than the column says and edges and depth steps are softer. Measured by the scientific review's Monte Carlo, a square patch of albedo 0.05 in sand of 0.4, side equal to the depth, seen from straight above; true radiance over the column's:

| Water (`a`, `b` m⁻¹) and depth | true / column | the column is |
|---|---|---|
| `a` 0.2, `b` 1.0, 2 m | 1.45 | 31 % too dark |
| clear, 5 m / 10 m | 1.35 / 1.54 | 26 / 35 % too dark |
| coastal (0.15, 2.0), 2 m / 5 m | 1.95 / 2.61 | 49 / 62 % too dark |
| blue water 10 m / pure water | 1.13 / 1.01 | 12 / 1 % too dark |

  A view 40° from nadir is worse (to 3.19). A patch of half the depth: 1.8 to 4.6 times; twice the depth: 1.13 to 1.45; four times: 1.02 to 1.13. The share of the bottom's light that comes from outside a square pixel of 1, 2, 5 and 10 m: clear water 5 m deep 26, 15, 5, 2 %; clear 10 m 60, 43, 20, 8 %; coastal 5 m 82, 59, 23, 6 %. This harms mapping of patchy bottoms at pixels of 1 to 5 m and bathymetry at steps; depth over an even bottom is not harmed.
- *Shadows.* The sun on `P` is tested where the view ray enters the surface, not along it (WP-8.11): all or nothing. In truth a 2 m wide shadow leaves 0.36 to 0.88 of the light of open turbid water, a 10 m wide one 0.07 to 0.83.
- *Sky glow* (WP-8.10b). The sky is a uniform sky's table weighted by what each basis sends through the surface; the rule of ADR-0009 1.3 that treats the glow around the sun as sunlight is **not** in. Error of the sky's own part, bottom 0.3, by the review's Monte Carlo: CIE clear sky, nadir −3 to +4 %; view 60°, −12 % (deep water, away from the sun, sun 60°), −10 % (blue water, towards the sun), +7 %; hazy glow −10.6 to +9 %; a brighter or darker horizon alone at most 3.5 %, mostly under 2; bright shallow bottoms within about 2 %. **Assuming** the sky gives 40 % of the light (450 nm, sun 60°), this is at most about 5 % of the water-leaving light off nadir and 1.5 % at nadir; less at a sensor. In absorbing water with a horizon-bright sky it is larger (below, +17 % at `a d` = 2).
- *Tilted bottoms* use `B_z` and `B_x` once the tracer has them (WP-8.9). `P` of a tilted bottom is that of the level depth.
- No layers in depth, no waves, no Raman scattering, no fluorescence.

## Walls and sloping bottoms (WP-8.9a)

`orss.render.water_bed` holds the bed as one function `D(x, y)`, the depth below the level, m:
0 beside the water, a zone's depth in a zone, else the rest, level or the plane
`D = depth_m + tan s ((x, y) - at) . (sin az, cos az)`. All below it is solid. The refracted
ray, `tan θ_w = sin θ / (n cos θ_w)` for each metre of depth, stops at the first place as deep
as `D`: on the bed, or on the upright wall where it crosses into a part whose bed is higher. The
ray to the sun in the water is tested the same way. `water_depth` is the depth there;
`water_depth_below` is `D` under the point where the view ray meets the surface.

**Light on a surface of unit normal `m`** out of the solid, `m_x` its part towards the sun, `d`
its depth, `ρ` its reflectance, and for the bed in front of it `ρ_b` its reflectance and `D` its
depth:

    on a wall
    sky:  [w B_z(sky, d) / (1 - s(d) ρ_b)
           + (1 - w)(q(D) ρ_b B_z(sky, D) / (1 - s(D) ρ_b) + P(D) - P(d))] ρ
    sun:  m_x B_x(d) ρ / (1 - s(d) ρ_b)                        dark if the sun is behind it
        + (1 - w) q(D) ρ_b g B_z(D) ρ / (1 - s(D) ρ_b)
    on a slope
    sky:  [m_z + (1 - m_z)(q(d) ρ)^8] B_z(sky, d) ρ / (1 - s(d) ρ)
    sun:  (m_z B_z(d) + m_x B_x(d)) ρ / (1 - s(d) ρ)
    q(d) = min(s(d) / s(0), 1)        g = h / sqrt(h^2 + L^2) * sun on the bed there

`w = 0.19` is the sky that reaches an upright wall from above, as a share of a level bed's: the
light under a level surface fills a cone of half angle `asin(1/n)` = 48°, so

    w = ∫ (1 - F) sin² t dt / (π ∫ (1 - F) sin t cos t dt),   t from 0 to asin(1/n)

(`water_column.wall_sky_share`, by quadrature; in air it would be a half). The rest of the
wall's half space looks at the bed. `q` is what the water takes of light on the way from there
(1 without absorption, so a white furnace stays exact). `h = D - d` is the point's height over
the floor, `L = (D - top) max(0, -m . step)` the shadow that the wall itself throws on it (`step`
the travel towards the sun per metre risen), and `h / sqrt(h² + L²)` the share of the floor the
wall sees that lies beyond the shadow (the view factor of a strip). Objects and other walls, and
`ρ_b`, are read at one place, `sqrt(h² + L²)` in front. Light by way of the floor, sun and sky, has `B_z` of the floor's depth, since it has gone all
the way down; `P` is the path light of the sky, so `P(D) - P(d)` is what the water between the
point and the floor sends it (0 without scattering), and keeps a white box of scattering water
at 1. A slope is its own bed and gets `m_z B_z`; the power 8 has no physics in it and only
serves a white bed in water that takes nothing, which must give all of `B_z`.

<details markdown="1">
<summary>Errors against Monte Carlo, and what is left out</summary>

**A sloping bed** (`tests/render/bed_mc.py`): sun only, straight down, bottom 0.4, 5 m deep,
tilted 10° and 20° towards and away from the sun at 30° and 60°, clear and coastal water: within
3 % and the noise. Level layers are more than 15 % off the bed tilted 20° away from the sun.

**Walls** (`validation/reference_wall.py`, which has the wall in it and imports nothing of
`orss`), at three wavelengths: clear and scattering water (`b` 0 to 2.5 m⁻¹), sun 0° to 75°,
the wall facing to turned away, wall and bed 0.1 to 0.8; 286 cases with walls of 0.8 to 5 m and
71 more to 20 m, the point at 0.02 to 0.95 of the height.

| Error of the light on a wall, walls to 5 m / to 20 m | mean | 9 in 10 within | most too bright | most too dark |
|---|---|---|---|---|
| Sky (so also overcast) | 11 / 11 % | 25 / 25 % | +30 / +34 % | −46 / −79 % |
| Sun | 19 / 21 % | 52 / 58 % | +111 / +111 % | −100 / −100 % |
| Both, clear sky (sky radiance 0.066 of the beam) | 15 / 15 % | 36 / 36 % | +38 / +69 % | −73 / −97 % |

A turned wall has only the floor's light from the sun, and an unlit one none; the darkest sky
and total are light so deep that next to none is left. **A second wall** 1 to 6 m opposite (2 m
deep, 1 m down): sky −16 to +51 %, sun −97 to +77 %, both −64 to +67 %. **A slope**, straight
down, by the bed's reflectance: at 20° within 5 % over 0.4, 7 % over 0.6 and 11 % over 0.8
(clear water, 3 m); at 30° 8 % over 0.4 and 16 % over 0.7; at 45° 22 % over 0.7 and 31 % over
0.9.

This walk and the reviewer's own are built alike, so their agreement is weak evidence;
independent of both are the white furnace and the closed form without scattering.

**Left out:** walls do not hide the sky from the bed, nor the bed from walls; light mirrored or
scattered sideways off walls; the floor beside a wall is one place's; other walls light no wall.
Water shallower than the slope's corners allow is not there.

</details>

## Floating hulls (WP-8.9c)

A water body fills everything below its level, so an open boat whose floor is under the water
would show water inside. An object with `floating: true` keeps the water out of its hull
(`orss.render.water_hulls`). This is geometry, not fluid statics: nothing moves, and the draught
is where the document puts the object.

A point of the water surface is **dry** when it is inside the thing's waterline outline **and**
the vertical line down from it meets the thing. The outline is found by cutting the triangles at
the water level: each set of segments that touch or cross gives its outer boundary, so parts that
overlap close each other's gaps (the tubes and transom of an inflatable), and a loose end inside
does no harm. The second condition keeps water over a hull that is wider below the surface than
at it, and where a hull is open below (a hole in the bottom, the pool in a ring of pontoons).
All objects of one `instance_id` (as those of a `group`) are one thing, and one floating part
makes it float. Where the water has an outline, only points inside it can be dry, so a hull that
reaches over the shore keeps the ground there. An object wholly under the level whose middle
lies over a dry point is seen, and is not refused.

The tracer then treats a dry point as no water: a ray passes it to what is below, a ray from
inside the hull going up passes it to the sky, and the sun reaches a floor under the water level.
A ray that passes and then meets nothing shows water, as from a leak. Under the level, sun and
sky are judged where a ray crosses the level: out through a dry point it is lit, else dark. The truth layers are those
of what is seen there: no water depth, and the boat's class, instance and material. Under the
boat the bottom is shadowed by the hull as before. Python only, as all water.

- **Checked:** the floor of an open box 0.2 m under the water level reads as the same box on
  land (eight renders each, |z| < 5 and 2 %); at the hull's edge the water share and the depth
  layers are right to one sixteenth of a pixel.
- **A warning** says when a hull does not close round a floor that is under water (a hole in the
  mesh, or a rim under water), is open below, or does not reach down to the water. The first
  two are found by looking straight down at about 96 places along the longer side, and said
  from 1 % of the places, so a smaller leak is not said.
- **Cost:** each mesh has one tree whatever its copies, and things that differ only in heading
  and position share their outline and check. Copies of different size are each cut anew.
- **Left out:** water shipped inside a hull, the bow wave, and a hull that the water itself moves.
  The pool of a ring, such as between the hulls of a catamaran closed by beams at the water
  level, is dry wherever some part of the same thing lies below it, a foil for one.
  As for all objects, the sky on the bottom beside a hull is that of open water.

## Flat water in the tracer (WP-8.2)

`orss.render.water` is the interface: `with_water(scene, Water(bottom, optics, outline, level_m))`, where `bottom` is one or more `BottomZone(depth_m, material, areas)`; the last has no areas and is the rest, which may slope. `orss.render.water_trace` does the work, in Python; the Rust loop leaves a scene with water to it.

- The ground plane is the water surface inside the outline. A camera ray writes the reflection (the mirrored sky at both angle nodes, with no noise on open water, or a path onward where an object is mirrored) and the light from below for every depth node, direction node and bottom spectrum, summed by pixel. After a bounce a path takes one of the two parts, and below the surface one node and one bottom spectrum. The sun's disc seen through mirrors is written for every such path, without that choice.
- The bounces between bottom and surface are exact: a history of light from the bottom holds the symbol of `B` at a depth and direction node and the symbol of `ρ/(1 − sρ)` for that depth node and bottom spectrum.
- The refracted ray (index 1.34) travels `tan θ_w = sin θ / (n cos θ_w)` for each metre of depth and stops on the bed or a wall (above).
- The sun reaches a bottom point up the refracted ray to the surface, then in air: walls, steps and objects block the first stretch, objects the second. The sky on the bottom is that of endless water.
- The truth's `shadow_fraction` over water is that of the water's **surface**, not of the bottom: a bottom in a shadow under a sunlit surface counts as lit.
- Objects below the surface are not seen through it (a note says so); floating hulls keep it out of their insides (above).
- Water that scatters also writes the path light `P`: it needs no bottom spectrum and is there over any depth. Under the sun it is on the full grid of directions, whose symbols (60 × 435) come after the bounces; under the sky it has nodes of `|u|`.
- Not in yet: waves, whitecaps, shadows at depth nodes, gridded depths, terrain. After a diffuse bounce the sun's mirror image in the water is left out (the slope roughening of WP-8.7).
- The reflectance of a pixel that sees water is NaN; its material and class are `water`, its height the water level.
- **Memory:** a pixel of level water writes up to `2 · 16 · n + 2` history pairs from its camera samples, `n` the bottom spectra it sees (34 for one), each with a weight for the sun and for every sky basis. Measured (128 × 128, 64 samples, 421 wavelengths): water adds 175 MB with one sky basis and 595 MB with eight. `water_records_per_pixel` and `water_tile_bytes` of `water_trace` state it; `estimate_render` and the number of tiles traced at once add it. Water that scatters adds up to 80 pairs a pixel (`scatters=True`) and 26 100 rows of spectra (29 784 water rows in all for one bottom spectrum, of 65 535 symbols; about 100 MB of table for a tile at 421 wavelengths, and about 60 MB for each cached column). Measured (128 × 128, 64 samples, 421 wavelengths, one sky basis, two runs): peak 1.2 to 1.6 GB for pure water and 1.3 GB for turbid, against 0.91 to 0.97 GB without scattering and 0.72 to 0.75 GB dry. Trace 12 to 19 s against 6 to 8 s. The first tile shaded waits 9 to 17 s for the solver and its table, later ones 0.4 to 1.1 s. The machine was loaded (load average 30 to 50), so times are upper figures.

### Declared limits, with sizes

Errors of the renderer against a Monte Carlo of the scientific review, sun 40° (other where said), nadir view unless said; water of absorption `a` m⁻¹; positive: the renderer is too bright. Sun and sky are separate, the figures are over the middle of the water, the extremes within one depth of a wall.

| Scene | Sun part, middle | Sun part, extreme | Sky part, middle | Sky part, at a wall |
|---|---|---|---|---|
| Pool 12 × 6 × 2 m, bottom 0.6, walls 0.6, `a` 0.06 | +1 to +10 % | −6 % (lit wall), −100 % (the shadow of the far wall is black, the true value about 0.02) | +5 % | +32 % |
| The same, walls 0.2 | +9 to +14 % | | +12 % | +51 % |
| The same, walls 0.6, `a` 0.3 | +1 % | −12 % | −1 % | +24 % |
| The same, view 30°, walls 0.6, `a` 0.06 | +3 to +10 % | +19 %, −4 % | +5 % | +93 % |
| Harbour 200 × 60 × 10 m, bottom 0.1, walls 0.3, `a` 0.06 | within 1 % | −5 % | within 2 % | +12 % |
| River 30 m wide, 3 m deep, bottom 0.15, `a` 0.3 | within 0.1 % | −2 % | within 2 % | +7 % |
| Ship above the water, sun 30° | within 0.2 % | | +2 to +16 % beside the hull | close under the hull up to twice the truth, or light where the truth is black |
| Under a bridge 4 m up | within 0.2 % | | +5 to +13 % | at one point light where the truth is black |

These figures were taken before walls were traced (WP-8.9a), with the wall's own light left out of the bottom's. The causes: the walls do not light or hide the bottom (only the sun is tested there), the sky on the bottom is endless water's, and sunlight mirrored by the surface onto a wall or hull is left out (of the direct light on a wall facing the sun, the share `F` of the sun's zenith angle is missing: 2.2 % at 30°, 2.8 % at 45°, 6 % at 60°, 13 % at 70°, 35 % at 80°).

**The mirrored sky** (WP-8.2b, WP-1.4o) is looked up in the direction of the reflected ray from the sky's samples, linear between them, not from the bins that light matt surfaces ([the atmosphere notes](atmosphere.md), section 7). Against the solver's own sky, at states drawn after the sky's shapes were fixed and asymmetry 0.60 to 0.76: within 1.7 % to 60° from the zenith without a gas table (3.6 % to 80°); within 6.2 % with one, the default of a run (8.5 % to 80°), outside 1389 to 1453 nm (at 2200 to 2400 nm with a low sun, a faint sky, up to 14 %). **Inside the water vapour bands near 940, 1130, 1400 and 1900 nm**, where the gases pass little light, the reflected sky can be off by 60 % with the sun 45° or more from the zenith (more where the sky is all but black); a scan of the bands is in the atmosphere notes. Light the ground throws back is added as a level sky: over ground of reflectance 0.05 the reflected sky is off by up to 7 % to 60° (13 % to 80°), over soil or vegetation by tens of percent. Before WP-8.2b the bins put steps of 1 % (450 nm) to 22 % (865 nm) across flat water at every 10°.

**Polarisation** is ignored. The reflected sky is wrong by the product of the sky's polarisation and the difference of the two Fresnel reflectances. Estimate for a single Rayleigh sky of maximum polarisation 0.8 (0.5 in brackets), over the azimuths, error of the reflected sky:

| Sun zenith | View 20° | View 30° | View 40° | View 53° | View 60° | View 70° |
|---|---|---|---|---|---|---|
| 30° | −2 to +6 % (−1 to +4) | −3 to +21 % (−2 to +13) | −2 to +48 % (−1 to +30) | +5 to +78 % (+3 to +49) | +10 to +74 % (+6 to +47) | +13 to +49 % (+8 to +31) |
| 60° | −9 to +14 % (−6 to +9) | −20 to +35 % (−13 to +22) | −34 to +57 % (−22 to +36) | −44 to +59 % (−27 to +37) | −40 to +45 % (−25 to +28) | −27 to +22 % (−17 to +14) |

At nadir there is none.

**A sky that is not uniform** enters the water as one number, its irradiance through the surface at no depth, so its attenuation is that of the uniform sky's directions. Error of the light from below for a nadir view over a bottom of 0.3 (positive: too bright):

| Sky | `a·d` = 0 | 1 | 2 |
|---|---|---|---|
| Dark horizon | −0.1 % | −2.5 % | −4.7 % |
| Bright horizon | +0.1 % | +8 % | +17 % |
| Bright patch at 30 to 45° from the zenith, as around the sun | +1.8 % | +7 % | +13 % |

## Radiance across the surface

A facet with normal `m` is seen from the unit direction `o` (towards the viewer), with `c = m·o`. The ray goes on in the water along

    t = −o/n + (c/n − sqrt(1 − (1 − c²)/n²)) m

and the radiance that leaves towards `o` is `L_w = (1 − F(c)) L(t) / n²`. `L` is the upward radiance just below the surface, W m⁻² sr⁻¹ nm⁻¹, tabulated by the two horizontal components of `n·t`. For a level surface their length is `sin θ_view`, at most 1. Behind a tilted facet it can reach `n`.

The factor is split so that only one part depends on wavelength:

    (1 − F(c, λ))/n(λ)² ≈ (1 − F(1, λ))/n(λ)² · (1 − F(c, 1.34))/(1 − F(1, 1.34))

Largest error for `n` between 1.324 and 1.350 (400 to 900 nm): 0.01 % at 30°, 0.04 % at 45°, 0.15 % at 60°, 0.33 % at 70°, 0.47 % at 75°. Water's `n` falls further in the infrared (Segelstein: 1.314 at 1400 nm, 1.297 at 2000, 1.253 at 2500, 1.18 at 2700, then 1.35 at 3000). At `n` = 1.30 (near 2000 nm) the error is 0.01 % at 30°, 0.39 % at 60° and 1.2 % at 75°; at 1.26 (near 2500 nm) 0.03, 0.83 and 2.7 %. Refraction follows 1.34 at all wavelengths too, but there the water absorbs nearly everything and only the surface is seen.

A facet counts with the weight `max(c, 0)/(m_z o_z)`, the share of it that the viewer sees. Valid while waves do not hide each other (view zenith to about 60°).

## Light on a tilted bottom

Let `E` be the vector `∫ L_d(ω) ω dω` over the directions `ω` the light comes from. A plane with unit normal `m` receives `m·E`, exactly, if no light comes from behind it. By symmetry about the sun's plane only `E_z` and the component towards the sun `E_x` are not zero for a level column. So a bottom of reflectance `ρ` contributes `ρ (m_z B_z + m_x B_x)`.

Error against a three-dimensional Monte Carlo, bottom tilted away from (+) or towards (−) the sun, nadir view, `ρ` = 0.4, standard error 0.6 to 1.9 %:

| Water | Sun | +10° | +20° | +30° | −30° |
|---|---|---|---|---|---|
| Clear, `a` 0.07, `b` 0.3, 5 m | 30° | −0.2 % | −0.9 % | −0.6 % | −0.9 % |
| | 60° | +0.2 % | −0.1 % | −4.6 % | −1.3 % |
| Coastal, `a` 0.15, `b` 2, 2 m | 30° | +1.2 % | +0.1 % | +0.5 % | −2.7 % |
| | 60° | +1.2 % | +2.4 % | +3.1 % | −3.2 % |
| The same, 5 m | 30° | +0.7 % | −1.0 % | −1.0 % | −6.9 % |
| | 60° | +0.4 % | −0.2 % | +5.1 % | −5.1 % |

What remains is mostly the change of depth to the side, which a level column cannot know.

## Bounces between bottom and surface

`ρ/(1 − sρ)` with `s` at a depth node: one row of the table for each depth node and bottom spectrum, exact for every bottom (no mean bottom, so a pixel does not depend on what else is in the frame). `ρ` changes with the spectra of a run, the trace does not.

## Sideways spread

For light that travels a distance `d` along its first direction and is scattered through small angles only, with mean square angle `σ²` for each axis, the variance of the displacement for each axis is

    b σ² d³ / 3

**Measured** with a small Monte Carlo: 0.0415, 0.2083 and 0.832 m² against 0.0417, 0.2083 and 0.833 m² (`d` = 5 m; `b` = 0.4 or 2 m⁻¹; `σ` = 0.05 or 0.1). It tests the table's maker without using the column. Real phase functions have wide tails, so the table itself is not a Gaussian.

## Reference tracer

Backward paths from the viewer; validation only.

1. The unscattered way to the bottom is taken in closed form, with weight `exp(−c d/μ)`, and a second path is forced to scatter before the bottom, with weight `1 − exp(−c d/μ)`. Each branch starts with its own record of having touched the bottom.
2. Scattering inside a forward cone counts as no scattering: `b` is multiplied by the share outside the cone. A cone of 10° moved results by less than 5 %, one of 25° by up to 12 % in turbid water.
3. Other wavelengths reuse the path with the ratio of their probabilities.

## Comparison with published values

Mobley et al. (1993), means of several codes and their spread (CV), as tabulated in the [AOMC documentation](https://mgimond.github.io/aomc/input_docs/comparison.html) (read 2026-12-23); sun 60°, 0.5 W m⁻² nm⁻¹ on the level surface, `n` = 1.34, `τ` optical depth. `Ed` downward irradiance, `Eou` upward scalar irradiance, `Lu` nadir radiance. "Own MC" is the plain forward Monte Carlo of `tests/render/water_mc.py`, 1.6 million photons, sharing no code.

| Problem 1 (Rayleigh) | `τ` | Published `Ed`, `Eou`, `Lu` | Solver | Own MC |
|---|---|---|---|---|
| Albedo 0.9 | 1 | 0.366, 0.372, 0.0485 | 0.3660, 0.3727, 0.04879 | 0.3662, 0.3725, 0.04879 |
| | 5 | 0.0433, 0.0435, 0.00559 | 0.04329, 0.04354, 0.005783 | 0.04339, 0.04367, 0.005801 |
| | 10 | 0.00316, 0.00320, 0.000437 | 0.003147, 0.003158, 0.0004205 | 0.003146, 0.003173, 0.0004231 |
| Albedo 0.2 | 1 | 0.141, 0.0134, 0.00172 | 0.1415, 0.01339, 0.001706 | |
| | 5 | 1.07e-3, 1.0e-4, 1.37e-5 | 1.066e-3, 9.92e-5, 1.296e-5 | |
| | 10 | 2.9e-6, 3e-7, – | 3.03e-6, 2.70e-7, 3.76e-8 | |

All within twice the published spread (at least 1 %), with a few per cent more where the published value has one or two digits.

| Problem 6: albedo 0.2, bottom 0.5 at `τ` = 5 | Published | Solver | Own MC |
|---|---|---|---|
| `τ` = 1 | 0.162, 9.81e-4, 6.84e-5 | 0.1624, 9.49e-4, 7.42e-5 | 0.1626, 9.12e-4 ± 0.26e-4, 7.34e-5 ± 0.13e-5 |
| `τ` = 5 (the bottom) | 0.00228, 0.00228, 0.00036 | 0.002303, 0.002303, 0.0003666 | 0.002299, 0.002271, 0.000366 |

Fournier and Forand's function (backscattering 0.0183), the particle that ORSS ships, stands in above for Petzold's average particle, so `Eou` and `Lu` at `τ` = 1, which follow the backward part, differ by −3 and +8 %. With Petzold's own table (Table 2 of Mobley et al., read on the publisher's page, typed into the test only) the solver is within twice the published spread for problems 2 and 6: problem 6 within 1.3 %, problem 2 within 1.2 % on `Ed` and within 6.2 % on `Eou` and `Lu` except `Lu` at albedo 0.2, `τ` 5 and 10 (+27 and +14 %, published spread 36 and 25 %). The published values of that test are those of the paper's Table 5 (the AOMC page prints 3.29e-3 for problem 2, albedo 0.9, `τ` 5, `Lu`, where the paper has 3.26e-3).

## What is in the water (WP-8.5a)

`orss.render.water_constituents` adds to pure water: `a = a_w + Σ a_i`, and one scatterer with its own phase function for each particle. With nothing in it the optics are the very object of pure water. `λ` in nm.

| Constituent | Absorption, m⁻¹ | Scattering, m⁻¹ | `bb/b` |
|---|---|---|---|
| Minerals, `M` mg/L | `0.041 M exp(−0.0123 (λ − 443))` | `0.5 M (555/λ)^0.5` | 0.018 (settable 0.002–0.05) |
| Algae, chlorophyll `C` mg/m³ | `C a*(λ)`, measured | `0.416 C^0.766 (λ/550)^ν`, `ν = 0.5 (log₁₀C − 0.3)` for 0.02 < `C` < 2 | `0.01 (0.78 − 0.42 log₁₀C)`, 0.0019 to 0.05 |
| Cyanobacteria, `C`, phycocyanin `P` | `C k a*_cy(λ) + (P − rC) 0.007 exp(−ln2 ((λ − 625)/25)²)` | `C 0.0055/0.03` | 0.03 |
| Dissolved, `a440` | `a440 exp(−0.0176 (λ − 440))` | – | – |

**Phase functions.** Fournier and Forand with the size slope held at 3.5835 and the particles' index chosen to give `bb/b`.

**Pigment table.** `render/water_data/phytoplankton_absorption.csv`, built by `scripts/water_tables.py` from table mmc1 of Clementson and Wojtasiewicz (Data in Brief 25, 104020, 2019, CC BY 4.0): each culture's absorption over its chlorophyll-a, 400–800 nm every 2 nm. Algae: mean of the means of six classes (Chlorophyceae, Prymnesiophyceae, Bacillariophyceae, Prasinophyceae, Dinophyceae, Eustigmataceae); the standard deviation between the cultures is 0.0126 m²/mg at 440 nm (mean 0.031) and 0.0069 at 676 nm (mean 0.0184). Left out: the red alga and one culture with negative absorption. Cyanobacteria: the one culture, *Synechococcus* CS-94 (peaks at 676 and 624 nm). Below 400 nm the 400 nm value holds; beyond 800 nm the pigments are 0.

**Two values for cyanobacteria.**

- `k` = 0.53 (0.42 to 0.66 between genera). The culture's cells are about 1 µm, without gas vacuoles, and absorb 0.033 m²/mg at 676 nm, nearly as pigment in solution does; bloom-forming colonies and filaments shade their own pigment. `k` is the mean `a*(675)` of bloom-forming cyanobacteria, 0.0176 m²/mg, over the culture's: *Microcystis* 0.022, *Aphanizomenon* 0.021, *Anabaena* 0.019, *Nostoc* 0.016, *Nodularia* 0.014 (table 2 of Wojtasiewicz and Stoń-Egiert, J. Appl. Phycol. 28, 2299, 2016, CC BY 4.0), and the values its table 9 cites: *Aphanizomenon* 0.017, *Anabaena* 0.016, *Nodularia* 0.014 (Subramaniam et al. 1999, read from their figures) and *Trichodesmium* 0.0192. A first version of `k` (0.55) was chosen after comparing with GLORIA; it was replaced by these measurements, so the comparison with GLORIA is again an independent test.
- `r` = 1.50 mg phycocyanin per mg chlorophyll-a, the default: what `k a*_cy` at 625 nm has beyond the algae's shape, divided by 0.007 (Yacobi et al. 2015). The culture's pigment was not measured.

**Measured against GLORIA** (`tests/render/test_water_gloria.py`, external; figures in [the guide](../../guides/water.md#how-it-compares-with-measured-water)). Measured spectra within a factor 1.5 of the chlorophyll (and 3 of the suspended matter), or of the suspended matter.

**Not as in ADR-0009.** Algae absorption is measured cultures with a constant `a*`, not Bricaud's `A C^E`: that table is not open. So `a*` does not fall as `C` rises. The field is `minerals_mg_l`, not `minerals_g_m3` (the same number). The preset names are others. `secchi_m` as an input is not built. The molecules' phase function stays that of Morel (0.835).

### Clarity

`orss.render.water_clarity`: `Kd(λ) = ln(Ed(0)/Ed(z))/z` with `z` the depth of 1/e, from the solver, endlessly deep, sun alone, 8 directions. Secchi depth `Z = ln(|0.14 − Rrs|/0.013)/(2.5 min Kd)` (Lee et al. 2015) with `min Kd` over 440–670 nm every 10 nm; a depth of 50 m or more is said as "over 50 m".

| Check | Result |
|---|---|
| `Kd(490)` of sea water with 0.1, 0.5, 1 mg/m³ against Morel and Maritorena (2001), `0.0166 + 0.07242 C^0.68955` (dissolved matter `a(440)` = 0.2 of the algae's) | 0.031, 0.046, 0.062 against 0.031, 0.062, 0.089 |
| The same without the water's own `Kd` (0.026 here, 0.0166 in Morel's): the constituents' part against `0.07242 C^0.68955` | 0.36, 0.44, 0.50 of it: **too low by half or more** (tolerance 0.3 to 0.7) |
| `Z · K`, `K` of broad light from the surface to `Z`, against Poole and Atkins (1929), 1.7 | 1.2 to 2.2 over clear sea to muddy water (tolerance 1.1 to 2.3) |

Pure water's `Kd(490)` is 0.026 m⁻¹ where Morel's is 0.0166: the illustrative absorption below 700 nm. So the totals at 0.1 mg/m³ agree only because two errors cancel: too much absorption by the water, too little by what is in it. **The deficit**: Morel's relation is of the open sea, where algae come with other particles (detritus, bacteria) and with more dissolved matter than the 0.2 taken here, and these absorb at 490 nm too. ORSS adds only what the document names; for a natural sea, give `dissolved_440_per_m` and `minerals_mg_l` beside the chlorophyll.

## Constants

**Read**: on the page named. **Abstract**: in the abstract or a search summary. **Reviewer**: read by the scientific reviewer, not by the author. **Illustrative**: plausible, no source read. WP-8.5 replaces what it can and keeps the mark on the rest.

| Quantity | Value | Source and status |
|---|---|---|
| Scattering, sea water | `0.00193 (550/λ)^4.32` m⁻¹ | Morel (1974). Reviewer: 0.00288 m⁻¹ at 500 nm for a salinity of 35–39, which gives 0.00191 at 550 nm |
| Scattering, fresh water | the same divided by 1.30: 0.00148 m⁻¹ at 550 nm | Abstract: sea water scatters 30 % more. **The 0.00193 already holds the salt** |
| Phase function of molecules | `1 + 0.925 cos²θ` | from a depolarisation `δ` of 0.039, `(1−δ)/(1+δ)`; Zhang et al., Opt. Express 17, 5698 (2009). Abstract. Morel's `δ` of 0.09 gives 0.835 |
| Minerals, scattering | 0.5 m² g⁻¹ at 555 nm, coastal; 1.0 open ocean | Babin et al., Limnol. Oceanogr. 48, 843 (2003). Reviewer. Exponent 0.5 of the fall with wavelength illustrative |
| Minerals, absorption | `A exp(−0.0123 (λ − 443))`; slope ± 0.0013 nm⁻¹ | Babin et al., J. Geophys. Res. 108 (2003), doi:10.1029/2001JC000882. Abstract |
| | `A` = 0.041 m² g⁻¹ | Illustrative. Reviewer: 0.033–0.067 cited elsewhere; mineral dust 0.03–1.0, rising with iron (Babin and Stramski 2004) |
| Minerals, backscattering fraction | 0.018 | near Petzold's average. Read (Web Book) |
| Algae, absorption | measured `a*(λ)`, above | Clementson and Wojtasiewicz (2019), CC BY 4.0. Bricaud et al. (1995): 0.18 to 0.01 m²/mg at the blue peak (abstract) |
| Algae, scattering | `0.416 C^0.766 (λ/550)^ν`; `ν = 0.5 (log₁₀ C − 0.3)` for 0.02 < `C` < 2, 0 above | Morel et al. (2002). Read (Web Book) |
| Algae, backscattering fraction | `0.01 (0.78 − 0.42 log₁₀ C)`, not below 0.0019 | Ulloa et al. (1994); the lower bound is the large-particle value of Morel et al. (2002). Read (Web Book); using it as a bound is our choice |
| Cyanobacteria with vacuoles, backscattering | 0.0039–0.0072 m² per mg chlorophyll-a at 510 nm; default the middle, 0.0055 | Matthews and Bernard, Biogeosciences 10, 8139 (2013). Read (abstract page). Flat with wavelength and a backscattering fraction of 0.03: illustrative |
| Phycocyanin, absorption | 0.007 m² mg⁻¹ at 625 nm above 10 mg m⁻³ | Yacobi et al., Limnol. Oceanogr. Methods 13, 157 (2015). Abstract. Bell shape, 25 nm half width: illustrative (it changes only the phycocyanin beyond the culture's) |
| Dissolved matter, slope | 0.0176 ± 0.0020 nm⁻¹ | Babin et al. (2003). Abstract |
| Slopes of the sea, `U` at 12.5 m | along the wind `0.00316 U` ± 0.004; across `0.003 + 0.00192 U` ± 0.002 | Cox and Munk (1954). Read (Web Book) |
| Whitecap cover | `2.95e-6 U₁₀^3.52` | Monahan and O'Muircheartaigh (1980). Reviewer, on a NASA page that has since moved |
| Whitecap reflectance | 0.22; NASA multiplies by a further 0.4 | Koepke (1984). Reviewer, same page |
| Secchi depth | `ln(│0.14 − Rrs│/0.013) / (2.5 min Kd)` | Lee et al., Remote Sens. Environ. 169, 139 (2015). The dependence on the smallest `Kd`: abstract. The constants: illustrative until read |

`Kd(490)`, m⁻¹, is not taken from a formula: see [Clarity](#clarity).

**Check of the algae law against blooms.** At 60 mg m⁻³ of chlorophyll the first draft's law gives a backscattering of `0.018 · 0.3 · 60^0.62 · 550/510` = 0.074 m⁻¹. Matthews and Bernard's range gives 0.23 to 0.43 m⁻¹.
