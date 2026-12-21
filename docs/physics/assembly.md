# Radiance assembly

`orss.render.assembly` turns the renderer's scene transfer (`TransferBlock`) and the atmosphere's
tables into at-sensor spectral radiance. It implements ADR-0001, Amendment 1.

## Conventions

| Symbol | Meaning | Unit |
|---|---|---|
| `E_dir` | direct irradiance on a plane normal to the beam, at the surface | W m⁻² nm⁻¹ |
| `E_sky_j` | coefficient of sky basis `j`: a **radiance** | W m⁻² sr⁻¹ nm⁻¹ |
| `K_dir` | radiance per unit irradiance on a plane normal to the beam | sr⁻¹ |
| `K_sky_j` | radiance per unit radiance of basis `j` (basis 0 isotropic) | 1 |

A flat open Lambertian surface has `K_dir = ρ cos θ_s / π` and `K_sky_iso = ρ`.

## Equations

```
L_surf   = E_dir K_dir + Σ_j E_sky_j K_sky_j
E_g      = E_dir μ0 + E_diff
ρ_env    = π ⟨L_surf⟩ / E_g
ΔL_sky   = s ρ_env E_g / (π (1 − s ρ_env)) = s ⟨L_surf⟩ / (1 − s ρ_env)
L_sensor = L_path + (T E_dir) K_dir + Σ_j (T E_sky_j) K_sky_j + T_dir ΔL_sky K_sky_iso
           + t_d (⟨L_surf⟩ + ΔL_sky ⟨K_sky_iso⟩)
```

`(T E)` are the two-way fields of `AtmosphereTables`. `K` is interpolated linearly from the
transfer grid to the tables' grid, which it must cover. For a uniform scene the equations reduce
exactly to `L_path + (T_dir + t_d) ρ E_g / (π (1 − s ρ))`.

## Missing values

A NaN stays NaN in its own pixel. Pixels missing at a wavelength are left out of the mean at that
wavelength, which biases the mean if missing pixels are systematically dark or bright. A
wavelength with no valid pixel is NaN everywhere.

## What is approximated

- The environment is the mean of the whole image, not a point-spread-weighted neighbourhood:
  adjacency has no spatial structure, and a scene crop changes its own environment.
- `ρ_env` is one number per image and wavelength, so the coupling gain is uniform.
- `t_d` and the coupling term multiply band values. With gas absorption lines narrower than the
  grid these terms are biased (the direct two-way terms are not); gas backends will need
  two-way forms of them.
- The extra sky radiance from coupling is isotropic.
- With the analytic backend: single scattering, no gas absorption, isotropic sky.

## Spectral chunks

An image assembled in spectral chunks has one set of tables and one environment per chunk. The
analytic tables' `approximation` text depends on the chunk's wavelengths, so
`combine_provenance` keeps the statement of the chunk with the smallest direct transmittance.

## Resolving an atmosphere document

`orss.services.atmosphere.resolve_atmosphere`, analytic backend:

| Field | Treatment |
|---|---|
| `type: none` | no-atmosphere backend |
| `aod_550nm`, `surface_pressure_hpa` | used |
| `surface_elevation_m`, scene origin height | converted with the US Standard 1976 troposphere; `approximated` warning for other profiles and for the origin height |
| `aerosol_type` | nominal ORSS Ångström exponent, single-scattering albedo and asymmetry (`AEROSOL_OPTICS`), **not** the 6S models and not checked against a source; `approximated` |
| `profile` | gases and temperature unused; `not_honoured` |
| `water_vapour_cm`, `ozone_du` | `not_honoured` |
| sensor below 100 km | refused; with `airborne_as_spaceborne=True`, `not_honoured` (path radiance then 2 to 3 times too high at 3 km, about 30 % at 10 km) |
| synthetic solar spectrum | `approximated` |

The analytic backend refuses slant optical depths above 1 when the tables are computed. Hazy
atmospheres (aerosol optical depth about 0.5 and above) exceed this in the blue.
