# ADR-0001: The renderer computes scene transfer; atmospheric line physics stays outside it

| | |
|---|---|
| Status | Accepted in principle, 2026-12-20. Amended the same day (Amendment 1, below): the assembly equation gains the diffuse and coupling terms. The sampling mechanism (decision 3) is pending spike S1c. |
| Decided by | Orchestrator, from the reviews of spike S1 (WP-0.2) |
| Affects | WP-1.4 (atmosphere), WP-1.5 (render backend), WP-1.6 (instrument), WP-1.10 (pipeline), the fast renderer |

## Context

Spike S1 showed that stock Mitsuba 3.9.1 renders correct band-integrated radiance from 400 to 2500 nm through `specfilm`, within 0.1% of closed forms. Its three reviews then established four facts that the original plan (render at-sensor radiance on a 1 nm grid, apply the sensor afterwards) did not account for.

1. **Band-averaging products of line-structured terms is biased.** Gas absorption lines are far narrower than 1 nm. Multiplying a band-averaged downward transmittance by a band-averaged upward transmittance is wrong by about 0.6% at 95% mean transmittance, 7% at 80% and 29% at 50%, and the error does not shrink with a finer render grid. The two-way product must be formed by the atmosphere code on its own spectral representation.
2. **Hero-wavelength rendering decorrelates bands in mixed pixels.** Mitsuba assigns each sample a few wavelengths. In a pixel with sub-pixel contrast (an edge, a shadow, a texture), the samples that land in each band are a different random subset of sub-pixel positions. Per-band noise then scales as √(bands / samples) even with stratified wavelength sampling, and the resulting spectrum has band-to-band jitter that is not a physical mixture. A 200-band image at 1% noise needs about 1.7 × 10⁵ samples per pixel this way.
3. **`specfilm` has a hard cap of about 1022 channels**, and its per-sample cost grows linearly with the channel count.
4. **Scene transfer is spectrally smooth.** At each wavelength the surface-leaving radiance is linear in the illumination: `L_surface(λ) = E_dir(λ)·K_dir(λ) + ∫ L_sky(λ, ω)·K_sky(λ, ω) dω`. The transfer terms `K` contain only geometry and products of surface reflectances, so they are as smooth as the material spectra.

## Decision

1. **The renderer outputs transfer cubes, not radiance.** For each pixel it produces `K_dir(λ_m)` for a unit-irradiance sun and `K_sky,j(λ_m)` for a small set of unit-radiance sky angular basis functions, on a *transfer grid* `λ_m` chosen from the smoothness of the scene's material spectra (default 5 nm; finer where a material needs it). No atmospheric gas structure enters the renderer.
2. **The at-sensor signal is assembled outside the renderer**, on the atmosphere backend's spectral axis:

   ```
   S_b = ∫ SRF_b(λ) · [ L_path(λ) + T_up(λ) · ( E_dir(λ)·K_dir(λ) + Σ_j E_sky,j(λ)·K_sky,j(λ) ) ] dλ
   ```

   The backend supplies the two-way terms (`T_up·E_dir`, `T_up·E_sky,j`) already combined at its own resolution. `K` is interpolated to that axis.
3. **All transfer channels share the same sub-pixel samples.** A pixel's spectrum must be the same linear mixture in every channel, with noise that is common to all bands. Either each channel is rendered with common random numbers, or one integrator carries every channel along each path. Spike S1c chooses the mechanism and measures its cost.
4. **Phase 1 special case.** With the analytic atmosphere (no line structure), the L1 validation suite may render the sensor's response functions directly as film channels. This is exact for that case and is the configuration spike S1 validated.
5. **The Mitsuba backend enforces these guard rails** (each observed as a silent failure in S1):
   - every spectrum passed to Mitsuba is an explicit table covering the full support of every response function; no floats, RGB values or default illuminants;
   - no NaN reaches Mitsuba (ORSS uses NaN for missing values; one NaN knot makes every band NaN);
   - reflectance, transmittance and emissivity must lie in [0, 1] unless a material explicitly opts out;
   - wavelength tables are checked for plausible units;
   - all-zero spectra are replaced by a uniform zero, and negative values are rejected before Mitsuba sees them;
   - box reconstruction filter and a fixed integrator block size, for results that do not depend on the thread count;
   - no analytic sphere used as both emitter and reflector on Mitsuba 3.9.1 (fixed upstream after that release);
   - a warning for closed or very high-albedo scenes with reflectance above 0.97, where path termination has unbounded variance;
   - the Mitsuba version is pinned, and the plate and furnace checks are the gate for upgrading it.
6. **Monte Carlo tests are statistical.** A test asserts a z-score bound (|z| < 5) against a standard error estimated from independent renders, in addition to any absolute acceptance tolerance. Seeds for independent renders are derived by hashing (`numpy.random.SeedSequence`), not consecutive integers.

## Amendment 1 (2026-12-20): diffuse upward transmittance and surface–atmosphere coupling

The scientific review of the atmosphere package showed that the assembly equation in decision 2 is incomplete, and biased even for a perfectly uniform scene. It keeps only light that travels from the pixel to the sensor without being scattered. Two terms are missing:

- light leaving the surroundings that is scattered into the line of sight (diffuse upward transmittance `t_d`), which is the adjacency effect and also most of the "missing" brightness of a uniform scene;
- light reflected by the surface, scattered back down by the atmosphere and reflected again (coupling through the spherical albedo `s`).

For a uniform Lambertian surface the exact result is `L = L_path + (T_dir + t_d)·ρ·E_g / (π·(1 − s·ρ))`. With the original equation and exact atmospheric tables, top-of-atmosphere radiance at 550 nm is low by 7% for a reflectance of 0.05, 13% for 0.3 and 16% for 0.5.

**Revised assembly.** With `L_surf(x) = E_dir·K_dir(x) + Σ_j E_sky,j·K_sky,j(x)` the surface-leaving radiance of pixel `x` under the atmosphere's own sun and sky:

```
E_g      = E_dir·μ0 + E_diff                         ground irradiance on a horizontal plane, before coupling
ρ_env    = π·⟨L_surf⟩_env / E_g                      environment reflectance
c        = 1 / (1 − s·ρ_env)                         coupling gain
ΔL_sky   = s·ρ_env·E_g·c / π                         extra isotropic sky radiance from coupling
L_surf'  = L_surf + ΔL_sky·K_sky,iso                 pixel under the coupled illumination
L_sensor = L_path + T_dir·L_surf' + t_d·⟨L_surf'⟩_env
```

`⟨·⟩_env` is a spatial average around the pixel weighted by the atmosphere's point-spread function; the first implementation uses the scene mean. All products of line-structured terms are still formed by the atmosphere backend at its own resolution.

**Correction (2026-12-21, coupling closure).** The lines `ρ_env`, `c` and `ΔL_sky` above are replaced by

```
ΔL_sky   = s·⟨L_surf⟩_env / (1 − s·⟨K_sky,iso⟩_env)
```

The light the atmosphere returns arrives as isotropic sky, so each further bounce multiplies by `s·⟨K_sky,iso⟩`. It equals the form above for a flat open Lambertian scene, needs no `E_g`, and does not refuse slopes or terrain facing the sun, whose `π⟨L_surf⟩/E_g` can exceed 1.

**Note (2026-12-28, where the returned light comes from).** The light the atmosphere returns is not level: it is brighter towards the horizon. `K_sky,iso` in the correction above and in Amendment 2, point 2, is now `K_bounce = sum_j w_j K_sky,j`, with weights the backend's tables give and further sky bases for the shapes it needs. `ΔL_sky` is unchanged in meaning: the level sky with the same light on level ground. See "The sky lit by the ground" in `docs/science/physics/atmosphere.md`.

**Note (2026-12-21, environment and gas absorption).** The environment is kept as mean transfer (`⟨K_dir⟩`, `⟨K_sky,j⟩`), so new atmospheres need no new pass, and the caller may supply it. A backend that resolves gas lines must supply `t_d·E_dir` and `t_d·E_sky,j` formed at its own resolution, to multiply `⟨K_dir⟩` and `⟨K_sky,j⟩`, and likewise the coupling term (`T_dir·ΔL_sky` and `t_d·ΔL_sky`). Until then assembly multiplies band values. Not yet in `AtmosphereTables`.

**What this requires.**

1. `AtmosphereTables` gains an upward diffuse transmittance for the view geometry, and backends supply it. The spherical albedo, already stored, is now used.
2. The renderer always produces `K_sky` for the isotropic basis, whatever other sky bases a backend uses, because the coupling increment is isotropic.
3. The environment average needs the transfer cubes of the surroundings, so assembly works on the image, not pixel by pixel.
4. Conventions, stated because a factor of π hides here: `K_dir` is the response per unit irradiance on a plane normal to the beam; `K_sky,j` is the response per unit *radiance* of basis `j`; the sky coefficients `E_sky,j` are radiances (W m⁻² sr⁻¹ nm⁻¹), not irradiances.
5. The tables state the sensor position. The first backends assume a sensor above the whole atmosphere; an airborne sensor needs a sensor-altitude input, which is added to the geometry now so the cache key and backends do not change shape later.
6. The tables carry which solar spectrum was used and whether it is synthetic, and which approximation produced them, so a product's provenance can say so.

## Amendment 2 (2026-12-21): the renderer records path histories

Decision 3 (all channels share the same sub-pixel samples) is met by tracing each light path once and applying the spectra afterwards, not by one render per wavelength. Spike S1d (`spikes/s1d_path_histories/RESULT.md`) has the evidence.

1. A path's contribution is a wavelength-independent weight times a product of spectra. The renderer stores, per pixel, the summed weight of each multiset of spectra, for the sun and for each sky basis, and expands it to transfer blocks tile by tile. All wavelengths share all paths exactly.
2. The transfer terms are unchanged: `K_dir` per unit irradiance on a plane normal to the beam, `K_sky,j` per unit radiance of basis `j` over the upper hemisphere, basis 0 isotropic.
3. The transfer is evaluated directly at the wavelengths asked for, so there is no interpolation error from a coarse transfer grid.
4. Surfaces must be linear in their spectra, with sampling that does not depend on wavelength: Lambertian, leaves with reflectance and transmittance, mixtures by texture, grey maps, and diffuse plus Schlick gloss. Dispersive glass, wavelength-dependent roughness, exact conductor Fresnel and volumes such as water do not fit. They are refused, or rendered with common random numbers (spike S1c), which also stays as the independent check.
5. Only ray intersection comes from Mitsuba. Sampling, weights and truth labels are ORSS code, so the correctness of the estimator is ours to prove: against `validation/`, Mitsuba's own integrator and closed forms.

**Consequences.** A new material spectrum or wavelength grid needs only shading while the history table is kept. Measured on an Apple M2 at 421 wavelengths and 64 samples: about 6 s for a simple 256 by 256 image, 25 to 36 s for a dense canopy with 60 bounces, and 60 to 80 s with 30 leaf species, where most histories are distinct. A sky lobe narrower than about 20 degrees is noisier than with Mitsuba until the renderer samples the sky directly.

## Consequences

- Changing the atmosphere state or the sensor (bands, smile, quantum efficiency) does not require re-rendering. The dataset factory can randomise both cheaply, and "re-image this scene with a different sensor" is a fast operation for the MCP server and the Studio.
- Per-pixel upward transmittance and path radiance (view angle, terrain elevation) are applied naturally in assembly.
- The fast GPU renderer planned for later is the same decomposition ("trace once, shade per band"), so the reference and fast renderers share one output contract.
- The analytic single-scattering backend is a test and preview tool only. Against a scalar multiple-scattering solution, in the reference case (AOD 0.1, sun 30°, nadir) it underestimates path radiance by about 21% at 550 nm and 30% at 450 nm; inside its accepted range the shortfall is about 50% at slant optical depth 0.7 and 64% at the limit of 1. At slant depth 0.23 and above, diffuse upward transmittance is 15 to 39% low and spherical albedo 31 to 66% low. At-sensor radiance of a uniform scene is 7 to 12% low at 550 nm in the reference case, rising to about 50% at the limit. The synthetic Planck solar spectrum is low by 5% over 400 to 2500 nm and by 16% near 1600 nm. The case table is in `docs/science/physics/atmosphere.md` section 5; the tables carry an estimated accuracy note. Quantitative work needs the multiple-scattering backend and a measured solar spectrum.
- An isotropic sky is exact for an unobstructed horizontal surface and badly wrong elsewhere: errors of tens of percent on slopes and a factor of two to four in shadow or with part of the sky blocked. Anisotropic sky bases are needed before 3D scenes are trusted.
- New error terms to budget and test: interpolation of `K` between transfer-grid nodes (across a vegetation red edge at 5 nm: about 2.4% median and 6.2% worst at 1 nm, 1.4% and 3.6% after 10 nm averaging; corrected 2026-12-21 from 0.6%), and the spectral variation of the sky's angular shape within a band.
- Stock Mitsuba has no diffuse-transmitting BSDF and no RPV, Hapke or Ross-Li plugin. Leaves and the planned BRDF models will need custom plugins; "no custom build" holds only for opaque Lambertian scenes.

## Alternatives rejected

- **Film channels are the sensor's response functions, multiplied by upward transmittance.** Exact in the renderer, but the result is tied to one sensor and one atmosphere, upward transmittance cannot vary per pixel, and the unresolved-line error remains unless the tables are given on a pseudo-spectral axis. Kept only as the Phase 1 special case.
- **Narrow box channels of radiance, with transmittance and response functions applied afterwards.** Carries the two-way band-averaging error in every gas band regardless of box width.
