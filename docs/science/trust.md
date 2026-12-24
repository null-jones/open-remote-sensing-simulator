# Can I trust the numbers?

**At the end:** you know what was tested, how close it came, and what was never tested.

The short answer: the parts are tested, the whole is not. **No simulated image has ever been compared with a picture from a real camera, in the field, from an aircraft or from a satellite.** The one comparison with measurements made outdoors is of the colour of water, not of a picture. Do not use ORSS output as a measurement.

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
| Water | A second simulation, made by a reviewer | Mid-pool sunlight: 1 to 14 % too bright. Next to walls and hulls: up to twice the true value |
| Water | A [separate light tracer](physics/water-reference.md), kept with the code | A dark patch on a bright bottom, as wide as the water is deep: 6 to 28 % too dark |
| Algae in water | [Measured lakes and rivers](../guides/water.md#how-it-compares-with-measured-water) (GLORIA) | A colour ratio of blooms: about 10 % below the measured middle value |
| Mud in water | The same | Near-infrared brightness: up to 27 % below the measured middle value |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../images/learn/known-answers-dark.svg">
  <img src="../images/learn/known-answers-light.svg" alt="A dot for each of the 27 tests on scenes with known answers, placed by how far the worst result was from the known answer, out of the largest miss allowed. All 27 dots lie left of the limit line.">
</picture>

Each dot is one test. A test renders its scene many times. The dot shows the worst miss, counted in units of the render's own noise. The limit is five of these units.

A scene with a known answer is simple: a flat plate, a shadow, a hollow ball. The tests show that ORSS does the mathematics of light correctly there. They do not show that your scene looks like the real one.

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

## What was never tested

- A simulated image against a real one. A comparison with Sentinel-2 is planned. It is not done.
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
- Surfaces are matt, apart from [glass and bare metal](../guides/specs.md#glass-and-bare-metal). Glossy paint cannot be written.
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
