# ADR-0001: The renderer computes scene transfer; atmospheric line physics stays outside it

| | |
|---|---|
| Status | Accepted in principle, 2026-12-20. The sampling mechanism (decision 3) is pending spike S1c. |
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

## Consequences

- Changing the atmosphere state or the sensor (bands, smile, quantum efficiency) does not require re-rendering. The dataset factory can randomise both cheaply, and "re-image this scene with a different sensor" is a fast operation for the MCP server and the Studio.
- Per-pixel upward transmittance and path radiance (view angle, terrain elevation) are applied naturally in assembly.
- The fast GPU renderer planned for later is the same decomposition ("trace once, shade per band"), so the reference and fast renderers share one output contract.
- New error terms to budget and test: interpolation of `K` between transfer-grid nodes (about 0.6% across a vegetation red edge at 5 nm), and the spectral variation of the sky's angular shape within a band.
- Stock Mitsuba has no diffuse-transmitting BSDF and no RPV, Hapke or Ross-Li plugin. Leaves and the planned BRDF models will need custom plugins; "no custom build" holds only for opaque Lambertian scenes.

## Alternatives rejected

- **Film channels are the sensor's response functions, multiplied by upward transmittance.** Exact in the renderer, but the result is tied to one sensor and one atmosphere, upward transmittance cannot vary per pixel, and the unresolved-line error remains unless the tables are given on a pseudo-spectral axis. Kept only as the Phase 1 special case.
- **Narrow box channels of radiance, with transmittance and response functions applied afterwards.** Carries the two-way band-averaging error in every gas band regardless of box width.
