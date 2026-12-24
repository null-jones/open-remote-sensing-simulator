# The reference tracer of flat water

`validation/reference_water.py` (WP-8.4a) is a small photon Monte Carlo used only to check ORSS. It imports nothing of `orss`: not the water column, not its solver, not the renderer, not their tables or phase functions. Its formulas are written again from the sources below. What it shares with the product is what a user would type: `a`, `b`, the refractive index, the sun's angle.

## Scene

A level surface (Fresnel's law for unpolarised light, Snell's law in both directions, total internal reflection), homogeneous water with absorption `a` and one or more scatterers `b_i` with phase functions `p_i` (m⁻¹; `c = a + b`), a level Lambertian bottom at depth `d` (m) whose reflectance `ρ(x, y)` may vary, the sun at zenith angle `θs`, and a uniform sky.

| Quantity | Formula | Source |
|---|---|---|
| Surface, from air | `F = (r_s² + r_p²)/2`, `r_s = (c − n c_t)/(c + n c_t)`, `r_p = (n c − c_t)/(n c + c_t)` | Born and Wolf, section 1.5 |
| Surface, from below | `R` = `F` of the matching angle in air; 1 beyond the critical angle | Stokes' relations |
| Sun under the surface, per unit irradiance normal to the beam in air | normal irradiance `E = (1 − F) cos θs / μ0`, `μ0 = cos θ` in water | flux through the surface |
| Molecules | `p = (1 + f x²)/(1 + f/3)`, `x = cos ψ`; `f` = 0.835, or 1 for Rayleigh | ADR-0009, section 3 |
| Particles | Fournier and Forand, `n` = 1.10, `μ` = 3.5835 | [Ocean Optics Web Book](https://www.oceanopticsbook.info/view/scattering/the-fournier-forand-phase-function) |

## What is computed

Radiance below the surface, `L`, along the refracted view; above it `L_w = (1 − F) L / n²`. Reported is the water-leaving radiance factor `π L_w / E_d`, `E_d` the irradiance on the level surface from the sun or from the sky (dimensionless). Light reflected by the surface itself is not in it.

## Method

Paths run backwards from the viewer, many at once.

1. On each straight piece of length `l`, until the path first meets the bottom, the sun's light scattered once into it is added: a point drawn from `c e^{−ct}`, weight `(1 − e^{−cl}) b/c · p(ψ)/(4π) · E e^{−c z/μ0}`.
2. The path scatters after a length drawn from `b e^{−bs}`, and is weighted by `e^{−as}`.
3. The bottom turns it into a cosine-weighted upward direction with weight `ρ`, and adds `ρ E_b / π`. `E_b` is the sunlight that reaches the bottom without having touched it before, traced **forwards** from the sun: the unscattered beam in closed form, the rest by photons made to scatter once on the way down. It is the same everywhere on a level bottom in endless water.
4. The surface lets the sky in, weight `(1 − R) n²`, and reflects the path with weight `R`.
5. Weak paths are ended by Russian roulette. Standard errors come from independent batches, seeded by children of one `numpy.random.SeedSequence`.

**Why `E_b` runs forwards.** Particles scatter far forwards, so in turbid water most light on the bottom is sunlight turned by a few degrees. Followed backwards with the sun as a point, such light is found by rare paths with a huge weight: a first version read 0.028 where the answer is 0.115 (`a` 0.15, `b` 2, 2 m, bottom 0.4, sun 30°), with a standard error that did not show it.

**The sun's size.** For the path light of step 1 the phase function is replaced by its mean over a disc of radius 5° (in the water) around the sun. Without it the variance is infinite. Radii of 2.5°, 5° and 10° agree within the noise, about 1 % (tested).

## What it leaves out

Waves, walls, objects, slopes, shores, layers in depth, polarisation, Raman scattering, fluorescence, the sun's true disc, a sky that is not uniform. The surface is the same for every wavelength of a call: one `n`, no absorption index.

## Tests

`tests/validation/test_reference_water.py`, names starting `test_wp84a`.

| Against | What |
|---|---|
| Closed forms | Fresnel, Brewster, the critical angle; `n²`; flux of the beam; both phase functions and their samplers; energy with `a` = 0 and a white bottom (sky and sun); Beer–Lambert with all rounds between bottom and surface; single scattering at small `b`; where the ray meets the bottom |
| Published | Mobley et al. (1993), problem 1 (Rayleigh), as tabulated in the [AOMC documentation](https://mgimond.github.io/aomc/input_docs/comparison.html) |
| ORSS | the column of WP-8.1b over an even bottom |
| Stored table | the sideways spread below |

## Sideways spread

`validation/reference_water_spread.json`, made by `python -m validation.reference_water_spread` (about 20 minutes of processor time; seeds and standard errors are in the file): a square patch of reflectance 0.05 in sand of 0.4, sides of half to four depths, seen at its centre or as the mean over it, from nadir and 40° (three azimuths), suns at 30°, 40° and 60° and the sky. A level column sees only the bottom at the point the view ray meets, so it says "uniform patch". WP-8.10a is to be accepted against this table. Three comparisons are stored:

| Name | Formula | Says |
|---|---|---|
| `ratio` | `true / uniform patch` | how much too dark the column's pixel is, path light and all |
| `bottom_ratio` | `(true − P) / (uniform patch − P)`, `P` the path light | the same for the light from the bottom alone; very large and noisy where almost none comes back |
| `contrast` | `(sand − true) / (sand − uniform patch)` | the share of the column's contrast that is left; `P` cancels |

**Against the figures of the review** (WP-8.10a; nadir, side equal to the depth, sun 30° here). The review's "true over column radiance" is `bottom_ratio` at the patch's centre: it cannot be total radiance, since in coastal water at 5 m even sand everywhere is less than twice the dark patch, and it states 2.61.

| Water (`a`, `b` m⁻¹), depth | Review | This table: `bottom_ratio` | `ratio` | `contrast` |
|---|---|---|---|---|
| (0.2, 1.0), 2 m | 1.45 | 1.50 | 1.28 | 0.93 |
| clear (0.07, 0.3), 5 m | 1.35 | 1.40 | 1.27 | 0.95 |
| clear, 10 m | 1.54 | 1.57 | 1.21 | 0.92 |
| coastal (0.15, 2.0), 2 m | 1.95 | 2.07 | 1.38 | 0.86 |
| coastal, 5 m | 2.61 | 2.71 | 1.10 | 0.77 |
| blue (0.02, 0.05), 10 m | 1.13 | 1.22 | 1.19 | 0.97 |
| pure (0.06, 0.0019), 5 m | 1.01 | 1.07 | 1.06 | 0.99 |

All seven are within 0.13, this table higher in each; the review's tracer counted scattering within 25° of forward as none, which moved its results by up to 12 % in turbid water. Its other figures hold too: a patch of half the depth 1.8 to 4.6 times (here 1.1 in pure water to 4.7), twice the depth 1.13 to 1.45 (here 1.06 to 1.49), four times 1.02 to 1.13 (here 1.04 to 1.16), and at 40° up to 3.19 (here up to 3.32 with the side equal to the depth, on the sun's side). The review states neither its sun, its phase function, nor the values of its blue and pure water; the two used here are guesses. Read this table, not the review's, as the target of WP-8.10a; say which of the three comparisons is meant.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../images/learn/water-spread-dark.svg">
  <img src="../../images/learn/water-spread-light.svg" alt="The share of its contrast that a dark square patch in bright sand keeps, against the side of the patch in water depths, for three waters. In turbid coastal water 5 metres deep a patch half a depth wide keeps half of it and one of four depths nearly all. Clear water 10 metres deep takes a fifth from the smallest patch. Pure water takes almost nothing.">
</picture>
