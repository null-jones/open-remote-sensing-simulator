# How ORSS computes an image

For a scientist who wants to know what is in the numbers. In reading order; each part links to its full page. Units are nm, W m⁻² sr⁻¹ nm⁻¹ for radiance and W m⁻² nm⁻¹ for irradiance.

The chain for one image:

1. Trace light paths through the scene.
2. Solve the atmosphere for the sun, the view and the air.
3. Multiply in the spectra of the materials and combine the two into radiance at the sensor.
4. Apply the sensor: bands, blur, electrons, noise, digital numbers.

## Light transport and path histories

For each pixel the renderer records which surfaces its paths met, not a colour. It keeps two kinds of transfer: from the direct sun, and from each of a few sky shapes `j`:

```
K_dir(λ)   = Σ_h w_dir(h)   Π_{s ∈ h} ρ_s(λ)        [sr⁻¹]
K_sky_j(λ) = Σ_h w_sky_j(h) Π_{s ∈ h} ρ_s(λ)        [1]
```

`h` is a set of reflectances met along a path and `w` its weight. No choice along a path depends on a spectrum, so one trace serves every wavelength, and all bands share the same sampling noise. Paths end after 24 reflections at most; from the fifth, Russian roulette stops some and reweights the rest.

The tracer is ORSS's own, in Python with Intel Embree for the ray hits. Surfaces in a scene file are Lambertian, and leaves also transmit. Gloss, glass and bare metal exist in the renderer, but a scene file cannot use them.

The sampling noise of a pixel falls as one over the square root of the samples. By default a run writes an upper estimate of it for every pixel, at two wavelengths (560 and 840 nm, or the sensor's nearest).

Read: [rendering](physics/rendering.md), [the choice of method](../development/adr/0001-render-decomposition.md).

## Atmosphere and gases

The atmosphere is plane-parallel. It is solved with discrete ordinates (PythonicDISORT, 32 streams) for Rayleigh and aerosol scattering, without polarisation. The sun's position comes from the Solar Position Algorithm of Reda and Andreas. Zenith angles above 70 degrees are refused.

The radiance at the sensor is

```
L_surf   = E_dir K_dir + Σ_j E_sky_j K_sky_j
⟨L_surf⟩ = E_dir ⟨K_dir⟩ + Σ_j E_sky_j ⟨K_sky_j⟩
ΔL_sky   = s ⟨L_surf⟩ / (1 − s ⟨K_sky_iso⟩)
L_sensor = L_path + (T E_dir) K_dir + Σ_j (T E_sky_j) K_sky_j + T_dir ΔL_sky K_sky_iso
           + t_d (⟨L_surf⟩ + ΔL_sky ⟨K_sky_iso⟩)
```

`L_path` is light scattered into the view without touching the ground, `s` the spherical albedo of the atmosphere, `T_dir` the direct and `t_d` the diffuse transmittance to the sensor, and `⟨·⟩` the mean over the surroundings. `(T E)` are two-way terms, formed before any averaging over wavelength. The surroundings are one value for the whole image: its own mean, or a background reflectance named in the run.

**Gas absorption is optional.** It needs a table that you build from HITRAN lines: H2O, CO2, O2, CH4, N2O and CO, with ozone cross-sections. Without the table a run has no gas absorption and says so. The table does not include the water-vapour continuum, NO2 or line mixing.

**The sun** is a black body unless you give the measured TSIS-1 HSRS spectrum.

Read: [atmosphere](physics/atmosphere.md), [assembly](physics/assembly.md), [gas absorption](physics/gas-absorption.md), [building the gas table](physics/gas-table-build.md), [the research note on gases and the sun](research/gas-absorption-and-solar.md).

## Materials and spectra

A material is a number, a table typed into the scene, one spectrum of a library, or a **class** such as `pavement.concrete`, from which a spectrum is drawn with the run's seed. Library and class spectra come from a material pack built from [OpenSpecLib](https://github.com/null-jones/openspeclib), which records each spectrum's source and licence. A number or a typed table is marked illustrative in the output: nothing says it was measured.

Missing values are NaN. A spectrum that stops a little short of the wavelengths a run needs is completed by estimate, by stated rules, and the run says so; `strict_spectra: true` refuses instead.

Read: [materials](physics/materials.md), [gap filling and its measured errors](physics/gap-filling.md), [spectral grids and resampling](physics/spectral.md).

## Layered surfaces

A scene can give a ground or an object a surface of several layers: paint, patches, cracks, stains, soil, worn grass. Procedural fields decide how much of each layer covers each point, and the renderer mixes their reflectances there. The labels carry the same fractions (`abundance`). The patterns and amounts are partly from published measurements and partly chosen; the recipes mark which.

Read: [layered surfaces in a scene](../guides/specs.md#layered-surfaces), [recipes](../guides/recipes.md), [evidence for the amounts](research/surface-variation.md), [the decision](../development/adr/0002-surface-variation.md).

## Sensor and noise

Each band averages the radiance over its spectral response `R`:

```
L_band = ∫ R L dλ / ∫ R dλ
N_e    = t · QE · τ · A · Ω · ∫ R L λ/(h c) dλ
```

`t` is the integration time, `QE` the quantum efficiency, `τ` the transmission of the optics, `A` the aperture area and `Ω` the pixel's solid angle. Blur is applied from the sensor's stated MTF. Shot, read, dark and quantisation noise give the digital numbers.

Not modelled: pushbroom geometry, smile, keystone, stray light, polarisation, fall-off off axis, and a quantum efficiency that changes with wavelength (one value serves all bands).

Read: [instrument](physics/instrument.md), [optics of glass and metal](physics/optics.md).

## Terrain

The ground is a flat plane, or follows an elevation file (GeoTIFF) as a triangle mesh. The atmosphere is computed for the mean ground, not for each height.

Read: [geodesy and elevation files](physics/geodesy.md), [terrain in a scene](../guides/specs.md#terrain), [the decision](../development/adr/0003-georeferencing-and-terrain.md).

## Validation, and what is not validated

**Checked.** The renderer passes [27 tests on scenes with known answers](validation/l1-report.md): flat and tilted plates, shadows, reciprocity, a white furnace and others, each with a stated resolution. How they are made and what each cannot see is in [validation/README.md](../../validation/README.md). Parts have their own checks in their pages, for example the instrument model against the published design figure of HYPSO-1.

**Not validated:**

- No simulated image has been compared with a field, airborne or satellite measurement.
- The L1 tests stop at the renderer's transfer. They do not cover the atmosphere, the sensor or the written file as one chain.
- General scenes are not compared with an independent renderer through the whole chain.
- The procedural surfaces are not compared statistically with real ones.

Do not use ORSS output as a measurement. What limits one run is listed in its `summary.json`, and the general limits are in [running](../guides/running.md#limits).
