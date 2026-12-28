# Can I trust the numbers?

**At the end:** you know what was tested, how close it came, and what was never tested.

The short answer: the parts are tested, the whole hardly. **ORSS agreed with a satellite at one flat desert site, on one day. Over a town it did not: six of seven limits failed, and one could not be computed.** Do not use ORSS output as a measurement.

## What was compared with what

| Part | Compared with | Largest difference found |
|---|---|---|
| Light in the scene | 27 [scenes with known answers](validation/l1-report.md) | 0.25 % of an image average; every test within its noise limit |
| Air without gases | Published solutions and two other programs | 0.02 % |
| Gases | Line-by-line calculation | Bands 3 nm wide: 5.9 %, inside a water band. 10 nm wide: 2.8 % |
| Gases | A published standard spectrum (ASTM G173) | Carbon dioxide near 2000 nm: 0.30 against 0.36 transmitted, not explained |
| Measured sunlight | Published USGS band values | 4 % |
| Camera noise | The design figure of the HYPSO-1 satellite | 1 %. A design figure, not a measurement in orbit |
| Camera blur | An exact calculation | About 2 % of the contrast on average, 8 % in the worst pixel |
| The whole chain, one flat place | [Sentinel-2B over a desert](#one-real-place-seen-by-a-satellite) | 4 % too bright in the ten bands judged |
| The whole chain, a town | [Sentinel-2A over the edge of Utrecht](validation/sentinel2.md) | 56 % too bright in red; six of seven limits failed, one not computed |
| Water | A second simulation, made by a reviewer | Mid-pool sunlight: 1 to 14 % too bright. Next to walls and hulls: up to twice the true value |
| Water | A [separate light tracer](physics/water-reference.md), kept with the code | A dark patch on a bright bottom, as wide as the water is deep: 6 to 28 % too dark |
| Sky light on shaded walls, and the sky mirrored by water and glass, in the gases' absorption bands | The solver's own sky | Shaded walls mostly within 8 % of their light, up to 50 % in deep bands; the mirrored sky up to 60 % off with a low sun |
| Algae in water | [Measured lakes and rivers](../guides/water.md#how-it-compares-with-measured-water) (GLORIA) | A colour ratio of blooms: about 10 % below the measured middle value |
| Mud in water | The same | Near-infrared brightness: up to 27 % below the measured middle value |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../images/learn/known-answers-dark.svg">
  <img src="../images/learn/known-answers-light.svg" alt="A dot for each of the 27 tests on scenes with known answers, placed by how far the worst result was from the known answer, out of the largest miss allowed. All 27 dots lie left of the limit line.">
</picture>

Each dot is one test. A test renders its scene many times. The dot shows the worst miss, counted in units of the render's own noise. The limit is five of these units.

A scene with a known answer is simple: a flat plate, a shadow, a hollow ball. The tests show that ORSS does the mathematics of light correctly there. They do not show that your scene looks like the real one.

## One real place, seen by a satellite

The gravel plain at Gobabeb in Namibia is bright, flat and even. On 8 June 2022, the satellite Sentinel-2B looked at it. At the same hour, an instrument on a mast measured how the ground reflects, and another instrument measured the air. ORSS was given the ground and the air, and computed what the satellite should see.

| Bands | ORSS against Sentinel-2B |
|---|---|
| Ten bands, 443 to 865 nm and 1610 nm | 0 to 4 % brighter, 2 % on average. Within the limits set for the test (8 to 9 %) |
| 945 nm (water vapour) | 12 % brighter. Not judged: ORSS lacks the water-vapour continuum |
| 1375 nm (cirrus) | Almost no light in either. Not judged: the ground is invisible |
| 2200 nm | 16 % brighter. Not judged: the mast measures only to 1680 nm, so ORSS was given the ground's value at 1610 nm |

What this does not show:

- It is one place, one day, clear air and a flat ground. It says nothing about shadows, buildings, trees or water.
- All ten bands come out too bright. An error that all bands share, up to about 5 %, could hide in the uncertainty of the mast and the satellite.
- Which bands count, and the limits, were written down before the result was seen. Two things changed after it: the direction the mast looks was corrected, because its files state it the wrong way round, and one uncertainty was raised; the limits stayed. As the files state it, ORSS is 1 to 6 % brighter, which also passes.
- How the desert's haze scatters light was assumed, not measured.

**Whom to thank.** The picture: contains modified Copernicus Sentinel data 2022. The ground: [HYPERNETS](https://doi.org/10.5281/zenodo.8039303) (De Vis, P., Bialek, A., Sinclair, M., 2023). The air: [AERONET](https://aeronet.gsfc.nasa.gov/); we thank the principal investigators of the Gobabeb site, Stuart Piketh and Gillian Maggs-Kölling, and their staff. None of them has checked or endorsed this comparison.

[How it was done, and how to repeat it](https://github.com/null-jones/open-remote-sensing-simulator/blob/main/validation/README.md#level-l5-a-real-sentinel-2-image).

## One town, seen by a satellite

ORSS built a square of 2.44 km at the edge of Utrecht from OpenStreetMap, before anyone looked at Sentinel-2A's image of it. **Six of the seven limits set beforehand failed, and the seventh could not be computed.** Red light came out 56 % too bright and near infrared 21 % too dark: A later estimate blames mainly grass drawn too dry, paving, roofs and soil too bright, and greenery missing in town. [The pictures, every limit and the causes](validation/sentinel2.md).

The two satellite comparisons above were computed before ORSS gave the light that the ground and the air pass back and forth its own direction, and have not been recomputed: no change is expected for the desert, which is uniform level ground, and a small change is expected in the town, not computed.

## Which wavelengths can I trust?

Gases absorb some colours of light. A band there is less exact. The *air mass* is how much air the light crosses, 1 straight down.

| Around | What absorbs | What was found |
|---|---|---|
| 760 nm | Oxygen | A band about 1 nm wide at this line can be 37 % off; 10 nm wide, 0.2 % ([atmosphere](physics/atmosphere.md)). ASTM G173 agrees within the test's limit of 0.035 in transmittance ([test](https://github.com/null-jones/open-remote-sensing-simulator/blob/main/tests/atmosphere/gas_build/test_real_table.py)) |
| 940 nm | Water vapour | ASTM G173 agrees within 0.04 in transmittance (same test) |
| 1130 nm | Water vapour | A 10 nm band is 1.1 % off at air mass 1, and 6 % off in very wet air on a long path ([gas table](physics/gas-table-build.md#limits-of-the-method)) |
| 1380 nm | Water vapour | Almost no light reaches the ground. A 3 nm band at 1345 nm is 5.9 % off ([gas table](physics/gas-table-build.md)). Not compared with an outside source |
| 1900 nm | Water vapour | Almost no light reaches the ground (under 0.1 of it at air mass 1, [test](https://github.com/null-jones/open-remote-sensing-simulator/blob/main/tests/atmosphere/gas_build/test_real_table.py)). Not compared with an outside source |
| 2000 nm | Carbon dioxide | **Disagrees with ASTM G173**: 0.299 against 0.356 transmitted, not explained ([gas table](physics/gas-table-build.md#open)) |
| 2200 nm | Methane and water, weakly | With measured haze that stops at 1020 or 1640 nm, the haze here can be 30 to 50 % too low or too high ([atmosphere](physics/atmosphere.md)). ASTM G173 agrees within 0.025 at 2290 to 2350 nm (same test) |

At 940, 1130, 1380 and 1900 nm, and in all humid air, one thing is missing: the **water-vapour continuum**, a weak absorption between the lines. So the clear gaps between the water bands come out too clear, more so in moist air ([gas table](physics/gas-table-build.md#what-the-table-does-not-hold)). Its data may be used for research only, so ORSS does not bundle it.

The details of each comparison are in the physics pages: [atmosphere](physics/atmosphere.md), [gas table](physics/gas-table-build.md), [instrument](physics/instrument.md), [water](physics/water.md).

## What was never tested, or not shown

- No agreement has been shown for a place with buildings, trees and shadows. The [one comparison over a town](validation/sentinel2.md) failed.
- The whole chain, from scene to file, as one. A hand check of radiance against reflectance on one car park agreed within 0.45 %. No test repeats it.
- A complex scene against another renderer.
- Whether the invented surfaces (wear, cracks, stains) have the statistics of real ones.
- The camera's digital numbers against a real camera.

## What is not modelled

- Clouds, thermal infrared, LiDAR, radar, line-scanning cameras.
- The water-vapour continuum (see [the wavelengths](#which-wavelengths-can-i-trust)).
- Polarisation. In blue light the air's own light can be up to 4.5 % too low.
- Stray light, smile, keystone and darkening towards the corners.
- One quantum efficiency (the share of photons counted) is used for all bands.
- Surfaces are matt, apart from [glass and bare metal](../guides/specs.md#glass-and-bare-metal). Paint shines only with a [`coat`](../guides/specs.md#coated-paint), which recipes leave off unless asked (`car_paint: coated`): its roughness is a choice, not a measurement of a car, metallic flakes and colour that changes with angle are missing, and no coated picture has been compared with a real one.
- One reflectance for the land around the picture.
- Water has no waves; the light on a pool's walls is approximate ([water](../guides/water.md)).

## What limits your picture most

1. **What you put in.** Spectra named `illustrative_` were drawn by hand. All matt surfaces reflect the same in every direction. A real car or road does not.
2. **The air and the light.** A preset is a typical day, not your day, and has no clouds.
3. **Noise.** A quick run is grainy. See [noise](../learn/noise.md).

## Read the run's own warnings

At the end of a run, ORSS prints **Before you rely on this picture**. These are the few limits that matter most for that run: for example an invented spectrum, or a missing gas table. `--verbose` prints all of them, and `summary.json` keeps them. Read them before you use a number.

## Try it

Run `orss run examples/flat_site_sentinel2.run.yaml --verbose` and read the last lines.

**Next:** [How ORSS computes an image](README.md)
