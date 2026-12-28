# Radiance assembly

`orss.render.assembly` turns the renderer's scene transfer (`TransferBlock`) and the atmosphere's
tables into at-sensor spectral radiance. It implements ADR-0001, Amendment 1, with the coupling
closure corrected on 2026-12-21.

## Conventions

| Symbol | Meaning | Unit |
|---|---|---|
| `E_dir` | direct irradiance on a plane normal to the beam, at the surface | W m⁻² nm⁻¹ |
| `E_sky_j` | coefficient of sky basis `j`: a **radiance** | W m⁻² sr⁻¹ nm⁻¹ |
| `K_dir` | radiance per unit irradiance on a plane normal to the beam | sr⁻¹ |
| `K_sky_j` | radiance per unit radiance of basis `j` (basis 0 isotropic) | 1 |

A flat open Lambertian surface has `K_dir = ρ cos θ_s / π` and `K_sky_iso = ρ`.

The transfer grid must reach to or beyond both ends of the tables' grid: nothing is
extrapolated. A ray that misses the scene gives NaN, not 0.

## Equations

`⟨·⟩` is the environment.

```
L_surf   = E_dir K_dir + Σ_j E_sky_j K_sky_j
⟨L_surf⟩ = E_dir ⟨K_dir⟩ + Σ_j E_sky_j ⟨K_sky_j⟩
K_bounce = Σ_j w_j K_sky_j                      (w: the tables' sky_bounce_weights, Σ_j w_j = 1)
ΔL_sky   = s ⟨L_surf⟩ / (1 − s ⟨K_bounce⟩)
L_sensor = L_path + (T E_dir) K_dir + Σ_j (T E_sky_j) K_sky_j + T_dir ΔL_sky K_bounce
           + t_d (⟨L_surf⟩ + ΔL_sky ⟨K_bounce⟩)
```

`(T E)` are the two-way fields of `AtmosphereTables`. The light returned to the ground arrives
brighter towards the horizon than overhead ([the atmosphere notes](atmosphere.md), "The sky lit by
the ground"; tables without weights, such as the analytic backend's, take it as level,
`K_bounce = K_sky_iso`), so each bounce multiplies by `s ⟨K_bounce⟩`. For a uniform flat scene the
equations reduce exactly to `L_path + (T_dir + t_d) ρ E_g / (π (1 − s ρ))`.

## Environment

The environment is kept as mean transfer (`MeanTransfer`), which holds no atmosphere. One pass
over the image serves any tables of the same sun and view geometry. The caller chooses it:

- the image's own mean (default);
- the mean transfer of a larger or coarser render (`mean_transfer(label=...)`);
- a named background reflectance spectrum (`ReflectanceBackground`), taken as flat, open and
  Lambertian.

**A run names its surroundings in `run:/surroundings` (a flat, open Lambertian background);
without it `orss run` uses the image's own mean and says so.

The image's own mean is poor for small images.** Most of the scattered neighbour light comes
from far away. With the 6S environment functions (Vermote et al. 1997, IEEE TGRS 35(3), 675;
sensor above the atmosphere, `r` in km)

```
F_molecules(r) = 1 − 0.930 exp(−0.080 r) − 0.070 exp(−1.100 r)
F_aerosol(r)   = 1 − 0.448 exp(−0.270 r) − 0.552 exp(−2.83 r)
```

and `r` half the image's side, the share that starts inside a square image is:

| Image side | Molecules | Aerosol |
|---|---|---|
| 256 m | 2% | 18% |
| 1 km | 7% | 47% |
| 2.5 km | 14% | 66% |
| 5 km | 23% | 77% |
| 10 km | 38% | 88% |
| 30 km | 72% | 99% |

The reviewer's estimate is that a dark 256 m chip in bright surroundings, assembled with its own
mean, is about 30% too low. `finalize(tables, image_extent_m=...)` adds a warning when either
share is below 90%, or when the extent is not given.

## Missing values

A NaN stays NaN in its own pixel. In the mean, a pixel counts at a transfer node only if `K_dir`
and every `K_sky_j` are present there, so all means at a node are over the same pixels. This
biases the mean if missing pixels are systematically dark or bright. A node with no valid pixel
is NaN, and so is every wavelength interpolated from it.

## What is approximated

- One environment for the whole image, not a point-spread-weighted neighbourhood: adjacency has
  no spatial structure.
- The coupling gain is uniform over the image.
- `t_d` and the coupling term multiply band values. With gas absorption lines narrower than the
  grid these terms are biased (the direct two-way terms are not); a gas backend must supply
  `t_d E_dir`, `t_d E_sky_j` and the coupling term formed at its own resolution.
- The extra sky radiance from coupling has the angular shape over a uniform, endless ground of
  the surroundings' mean.
- With the analytic backend: single scattering, no gas absorption, isotropic sky.

## Spectral chunks

An image assembled in spectral chunks has one set of tables per chunk (the mean transfer is
shared). The analytic tables' `approximation` text depends on the chunk's wavelengths, so
`combine_provenance` keeps the statement of the chunk with the smallest direct transmittance.

## Resolving an atmosphere document

`orss.services.atmosphere.resolve_atmosphere(atmosphere, acquisition=..., solar_1au=..., grid=...,
method=...)` takes the sun, view angle, sensor altitude and site from the run's
`EffectiveAcquisition` and from nowhere else; an issue about one of them points at the document and
field in `acquisition.sources` (for example `run:/acquisition/sensor_altitude_m`, not the sensor's
value that the run overrode).

`method="multiple_scattering"` (the default, and what `orss run` uses) is the discrete-ordinates
backend of [the atmosphere notes](atmosphere.md): it supports sensors inside the atmosphere and needs up to
eight sky shapes besides the isotropic one, which the renderer integrates. It has no gas absorption. `method="single_scattering"`
is the analytic preview for sensors above 100 km, with the treatment below:

| Field | Treatment |
|---|---|
| `type: none` | no-atmosphere backend |
| `aod_550nm`, `surface_pressure_hpa` | used |
| `aod_measured`, `angstrom_exponent`, `single_scattering_albedo`, `asymmetry_parameter` | used instead of a preset's ([atmosphere](atmosphere.md), "Measured aerosol"); `approximated` states what was used |
| `surface_elevation_m`, scene origin height | converted to the pressure of the document's `profile` at that height; `approximated` warning for the origin height |
| `aerosol_type` | representative optics (below); `approximated` |
| `profile` | sets the surface pressure where none is given; gases and temperature unused without a gas table (and always in this preview), `not_honoured`; with a table it sets the gases' temperatures, pressures, heights and default columns |
| `water_vapour_cm`, `ozone_du` | `not_honoured` |
| sensor below 100 km | refused (multiple scattering accepts it) |
| synthetic solar spectrum | `approximated` |

### Refusals for thickness, angle and wavelength

The backend needs `τ(λ) / min(μ0, μ) ≤ 1` at every wavelength, zeniths of at most 70° and
wavelengths in 250 to 2600 nm. These are checked when the document is resolved, with the run's
grid and angles. A refusal for haze names `aod_550nm` and the largest accepted value. Even a
clear sky can be refused: AOD 0.1 from 400 nm at a sun zenith of 60° is too thick, and at large
zeniths the molecules alone are (then the angle or the grid start is named).

### Aerosol optics at 550 nm

Representative values as read by the WP-1.12 reviewer from Hess, Koepke and Schult 1998 (Bull.
Amer. Meteor. Soc. 79, 831) and Dubovik et al. 2002 (J. Atmos. Sci. 59, 590). They are not the 6S
models. The exponent, albedo and asymmetry are held constant over wavelength.

| Type | Ångström exponent (range) | Single-scattering albedo (range) | Asymmetry (range) |
|---|---|---|---|
| continental | 1.4 (1.1 to 1.8) | 0.925 (0.89 to 0.98) | 0.70 (0.63 to 0.71) |
| maritime | 0.3 (0.05 to 0.8) | 0.99 (0.97 to 1.00) | 0.76 (0.72 to 0.78) |
| urban (strongly absorbing) | 1.4 (1.2 to 1.9) | 0.82 (0.80 to 0.97) | 0.69 (0.60 to 0.70) |
| desert | 0.2 (0 to 0.6) | 0.945 (0.92 to 0.98) | 0.70 (0.66 to 0.74) |
