# Water: equations and constants

Working page for [ADR-0009](../../development/adr/0009-water.md). Each package of WP-8 adds what it built. Symbols: `a`, `b`, `bb` absorption, scattering and backscattering, m⁻¹; `λ` in nm; `n` refractive index of water; `θ` zenith angle; `μ = cos θ` in the water.

## The column as built (WP-8.1a)

`orss.render.water_column` holds the interface of ADR-0009, 1.3: below-surface `P`, `B_z`, `B_x` (sun and uniform sky) at 31 depth nodes and at direction nodes, `s` at the depth nodes and `(1 − F(1))/n²`. A column of water that only absorbs does not depend on azimuth and stores radial nodes of `|u|`, 0 to 1.4 in steps of 0.1; a scattering column stores a grid of `u` along and across the sun's plane (the weights are built and tested, the solver is WP-8.1b).

With `θ₀` the sun's zenith angle in air, `μ₀` and `μ` the cosines in the water of the sun and of the view (index 1.34), and `R(m)` the underside's reflectance at the water cosine `m` (1 beyond the critical angle):

    B_z(sun) = (1 − F(θ₀)) cos θ₀ · exp(−a d (1/μ₀ + 1/μ)) / π,   B_x(sun) = B_z(sun) tan θ₀(water)
    B_z(sky) = 2 ∫₀¹ (1 − F(c)) exp(−a d/μ(c)) c dc · exp(−a d/μ),   B_x(sky) = 0
    s        = 2 ∫₀¹ R(m) exp(−2 a d/m) m dm,   P = 0

The path lengths of a view follow the index 1.34; Fresnel, the critical angle and `n²` use the true `n(λ)`. Depth is interpolated cubically in its logarithm: against the closed form, at random depths of 0.05 to 40 m, 90 % of errors are below 0.11 % and the worst 0.00004 in reflectance for a bottom of 0.3 (1.2 × 10⁻⁴ for a white one, where the bounces amplify it). Below 0.05 m the value is linear to the dry bottom, so strongly absorbing wavelengths are a few per cent off in the last centimetres (5 % at `a` = 12 m⁻¹).

The built-in water (`pure_water`) takes `n` from Segelstein (1981; CC0, shipped in `render/optical_data/water/`) and, from 700 nm, `a = 4πk/λ` from his `k`. Below 700 nm his `k` is many times that of pure water, so there the absorption is **illustrative** (rounded orders of magnitude from no source that was read) until WP-8.5.

## Flat water in the tracer (WP-8.2)

`orss.render.water` is the interface: `with_water(scene, Water(bottom, optics, outline, level_m))`, where `bottom` is one or more level `BottomZone(depth_m, material, areas)`; the last has no areas and is the deepest. `orss.render.water_trace` does the work, in Python; the Rust loop leaves a scene with water to it.

- The ground plane is the water surface inside the outline. A camera ray writes the reflection (the mirrored sky at both angle nodes, with no noise on open water, or a path onward where an object is mirrored) and the light from below for every depth node, direction node and bottom spectrum, summed by pixel. After a bounce a path takes one of the two parts, and below the surface one node and one bottom spectrum.
- The refracted ray (index 1.34) reaches the bottom at `tan θ_w = sin θ / (n cos θ_w)` for each metre of depth. A step is taken where the ray reaches its depth inside its area; upright step faces are not there.
- The sun reaches a bottom point up the refracted ray to the surface, then in air: objects block both stretches, and with an outline the ground beside the water blocks the rest, as a wall would. The sky on the bottom is that of endless water.
- Objects below the surface are not seen through it (a note says so).
- Not in yet: scattering, waves, whitecaps, shadows at depth nodes, walls seen from below, terrain. After a diffuse bounce the sun's mirror image in the water is left out (the slope roughening of WP-8.7).
- The reflectance of a pixel that sees water is NaN; its material and class are `water`, its height the water level.

## Radiance across the surface

A facet with normal `m` is seen from the unit direction `o` (towards the viewer), with `c = m·o`. The ray goes on in the water along

    t = −o/n + (c/n − sqrt(1 − (1 − c²)/n²)) m

and the radiance that leaves towards `o` is `L_w = (1 − F(c)) L(t) / n²`. `L` is the upward radiance just below the surface, W m⁻² sr⁻¹ nm⁻¹, tabulated by the two horizontal components of `n·t`. For a level surface their length is `sin θ_view`, at most 1. Behind a tilted facet it can reach `n`.

The factor is split so that only one part depends on wavelength:

    (1 − F(c, λ))/n(λ)² ≈ (1 − F(1, λ))/n(λ)² · (1 − F(c, 1.34))/(1 − F(1, 1.34))

Largest error for `n` between 1.324 and 1.350: 0.01 % at 30°, 0.04 % at 45°, 0.15 % at 60°, 0.33 % at 70°, 0.47 % at 75°.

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

`ρ/(1 − sρ)` around the mean bottom `ρ̄(λ)` of the scene, with `q = 1/(1 − sρ̄)`:

    ρ/(1 − sρ) ≈ ρ q (1 + s q (ρ − ρ̄)) = ρ (q − s q² ρ̄) + ρ² s q²

The relative error is `−(s q (ρ − ρ̄))²`. Both brackets belong in the table, so a history holds one node symbol and `ρ` once or twice.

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

Mobley et al. (1993), means of several codes, as tabulated in the AOMC documentation; sun 60°, 0.5 W m⁻² nm⁻¹ on the surface, `n` = 1.34, `τ` optical depth. `Ed` downward irradiance, `Eou` upward scalar irradiance, `Lu` nadir radiance.

| Case | Published `Ed`, `Eou`, `Lu` | Column prototype |
|---|---|---|
| Problem 1, albedo 0.9, `τ` = 1 | 0.366, 0.372, 0.0485 | 0.366, 0.373, 0.0487 |
| `τ` = 10 | 0.00316, 0.00320, 0.000437 | 0.00314, 0.00315, 0.000418 |
| Problem 6: albedo 0.2, bottom 0.5 at `τ` = 5; at the bottom | 0.00228, 0.00228, 0.00036 | 0.00230, 0.00230, 0.000367 |

At albedo 0.2 the largest differences are in `Lu`: 9 % at `τ` = 1 of problem 6 and 8 % at `τ` = 5 of problem 1. The spread between the published codes at albedo 0.2 was not noted.

The reviewer's independent Monte Carlo gave 0.366, 0.373 and 0.0487 for the first row, and `Lu` = 0.000423 ± 0.000015 for the second.

## Constants

**Read**: on the page named. **Abstract**: in the abstract or a search summary. **Reviewer**: read by the scientific reviewer, not by the author. **Illustrative**: plausible, no source read. WP-8.5 replaces what it can and keeps the mark on the rest.

| Quantity | Value | Source and status |
|---|---|---|
| Scattering, sea water | `0.00193 (550/λ)^4.32` m⁻¹ | Morel (1974). Reviewer: 0.00288 m⁻¹ at 500 nm for a salinity of 35–39, which gives 0.00191 at 550 nm |
| Scattering, fresh water | the same divided by 1.30: 0.00148 m⁻¹ at 550 nm | Abstract: sea water scatters 30 % more. **The 0.00193 already holds the salt** |
| Phase function of molecules | `1 + 0.925 cos²θ` | from a depolarisation `δ` of 0.039, `(1−δ)/(1+δ)`; Zhang et al., Opt. Express 17, 5698 (2009). Abstract. Morel's `δ` of 0.09 gives 0.835 |
| Minerals, scattering | 0.5 m² g⁻¹ at 555 nm, coastal; 1.0 open ocean | Babin et al., Limnol. Oceanogr. 48, 843 (2003). Reviewer. Slope with wavelength illustrative |
| Minerals, absorption | `A exp(−0.0123 (λ − 443))`; slope ± 0.0013 nm⁻¹ | Babin et al., J. Geophys. Res. 108 (2003), doi:10.1029/2001JC000882. Abstract |
| | `A` = 0.041 m² g⁻¹ | Illustrative. Reviewer: 0.033–0.067 cited elsewhere; mineral dust 0.03–1.0, rising with iron (Babin and Stramski 2004) |
| Minerals, backscattering fraction | 0.018 | near Petzold's average. Read (Web Book) |
| Algae, absorption | `A(λ) C^E(λ)`, `C` in mg m⁻³ | Bricaud et al. (1998); the 1995 paper uses `a* = A C^−B`. Read (Web Book), which holds the table for 300–1000 nm; not copied |
| Algae, scattering | `0.416 C^0.766 (λ/550)^ν`; `ν = 0.5 (log₁₀ C − 0.3)` for 0.02 < `C` < 2, 0 above | Morel et al. (2002). Read (Web Book) |
| Algae, backscattering fraction | `0.01 (0.78 − 0.42 log₁₀ C)`, not below 0.0019 | Ulloa et al. (1994); the lower bound is the large-particle value of Morel et al. (2002). Read (Web Book); using it as a bound is our choice |
| Cyanobacteria with vacuoles, backscattering | 0.0039–0.0072 m² per mg chlorophyll-a at 510 nm; default the middle, 0.0055 | Matthews and Bernard, Biogeosciences 10, 8139 (2013). Read (abstract page). Flat with wavelength and a backscattering fraction of 0.03: illustrative |
| Phycocyanin, absorption | 0.007 m² mg⁻¹ at 625 nm above 10 mg m⁻³ | Yacobi et al., Limnol. Oceanogr. Methods 13, 157 (2015). Abstract. Bell shape, 25 nm half width: illustrative |
| Dissolved matter, slope | 0.0176 ± 0.0020 nm⁻¹ | Babin et al. (2003). Abstract |
| Slopes of the sea, `U` at 12.5 m | along the wind `0.00316 U` ± 0.004; across `0.003 + 0.00192 U` ± 0.002 | Cox and Munk (1954). Read (Web Book) |
| Whitecap cover | `2.95e-6 U₁₀^3.52` | Monahan and O'Muircheartaigh (1980). Reviewer, on a NASA page that has since moved |
| Whitecap reflectance | 0.22; NASA multiplies by a further 0.4 | Koepke (1984). Reviewer, same page |
| Secchi depth | `ln(│0.14 − Rrs│/0.013) / (2.5 min Kd)` | Lee et al., Remote Sens. Environ. 169, 139 (2015). The dependence on the smallest `Kd`: abstract. The constants: illustrative until read |

`Kd(490)`, m⁻¹, is not taken from a formula: it is `ln(Ed(0)/Ed(z))/z` from the column, with `z` where `Ed` has fallen to `1/e`.

**Check of the algae law against blooms.** At 60 mg m⁻³ of chlorophyll the first draft's law gives a backscattering of `0.018 · 0.3 · 60^0.62 · 550/510` = 0.074 m⁻¹. Matthews and Bernard's range gives 0.23 to 0.43 m⁻¹.
