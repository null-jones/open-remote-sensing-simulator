# Utrecht: a simulated picture against a real Sentinel-2 image

ORSS drew a satellite picture of the edge of Utrecht from a map, without seeing the real one. **Compared with the real Sentinel-2 image, it failed six of seven limits set beforehand; the seventh could not be computed.** Red came out 56 % too bright, near infrared 21 % too dark. Do not use ORSS output as a measurement.

The place is a square of 2.44 km with houses, roads, water, woods and fields. The satellite, Sentinel-2A, looked at it on 12 June 2025. ORSS built the same square from OpenStreetMap, with the sun and the view of that moment and the air measured 22 km away. It was given no aerial photograph and no pixel of the satellite's image.

![Two pictures of the same square side by side, real on the left and simulated on the right: the streets, water and fields lie in the same places, the real fields are green and the simulated ones brown, and the simulated streets are brighter.](../../images/utrecht/true-colour.png)

*Left: real, contains modified Copernicus Sentinel data 2025. Right: **simulated**, © OpenStreetMap contributors. Both halves use the same limits per colour (red 0.035–0.20, green 0.06–0.20, blue 0.085–0.20), chosen for display after the result was known. This also hides most of the haze.*

Both pictures were computed before ORSS gave the light that the ground and the air pass back and forth its own direction (brighter towards the horizon), and have not been recomputed; a small change is expected in this town, and it was not computed.

## Every limit, and what was measured

Two simulated pictures were made and both judged. The **second**, made with the newer ORSS, is the headline: this was decided before the image was opened. The measured values are its own.

| Limit | What it asks | Limit set beforehand | Measured, second picture | Second picture | First picture |
|---|---|---|---|---|---|
| B1 | Each band's average is close to the real one | Within 15 % or 0.015 in reflectance, whichever is more, in all ten bands | 0 of 10 bands within. Red 0.121 against 0.078: 56 % too bright. Near infrared (842 nm) 0.211 against 0.267: 21 % too dark | Failed | Failed |
| B2 | Each surface's middle spectrum lies within the real spread | In 8 of 10 bands, for each surface with at least 50 pure pixels | 3 of 5 surfaces judged. Grass 10 of 10 bands, yet its middle value in near infrared is 29 % too low; water 5 of 10, woods 1 of 10. Asphalt (7 pixels) and roofs (32) not judged: under 50 pure pixels | Failed | Failed |
| B3 | Each surface's spectrum has the right shape | Spectral angle at most 0.10 rad for plants, 0.15 for built surfaces | 2 of 5 surfaces judged. Grass 0.168, woods 0.291. Water 0.269, which has no limit. Asphalt and roofs not judged: under 50 pure pixels | Failed | Failed |
| B4 | Contrast is right | Standard deviation, simulated over real, 0.67 to 1.5 in red, near infrared and 1610 nm | Red 1.22, near infrared 0.63, 1610 nm 1.13 | Failed | Failed |
| B5 | As much detail at each size | Slope of the power spectrum from 40 to 800 m within 0.3, in red and near infrared | Red -1.78 against -2.21, apart by 0.43. Near infrared -1.49 against -1.70, apart by 0.21 | Failed | Failed |
| B6 | Things lie where they are | Correlation at least 0.5, and above 99 % of shifted copies, in red, near infrared and NDVI | Red 0.496 (under 0.5), near infrared 0.65, NDVI 0.71. All three are above the shifted copies | Failed | Failed |
| B7 | As sharp as the real one | MTF at Nyquist within 0.10, on at least 5 field edges | Only 4 edges usable in both pictures, of 140 on the map. On three of these the simulation was sharper, on one blunter: too few to judge | Not computed | Not computed |

*Red is the band at 665 nm. NDVI is a measure of how green a pixel is. A spectral angle of 0 means the same shape. A pure pixel is at least 90 % one surface, and so are its eight neighbours. The power spectrum says how strong the detail of each size is. MTF at Nyquist says how much contrast survives in the finest stripes the pixels can show; higher is sharper.*

Two failures are narrow: B5 in red (0.43 ± 0.31, limit 0.3) and B6 in red (0.496 ± 0.033, limit 0.5). The ± is the spread over the area. It changes no verdict.

The simulated picture was moved by 0.9 m to lie on the real one, so an overall offset does not explain the misses.

In blue (B02) much of the light comes from the air, not the ground, so B1 and B2 say little about the scene there.

### All ten bands

Average reflectance at the top of the air, second picture.

| Band | Wavelength, nm | Real | Simulated | Simulated less real |
|---|---|---|---|---|
| B02 | 490 | 0.111 | 0.130 | +0.020 |
| B03 | 560 | 0.101 | 0.123 | +0.022 |
| B04 | 665 | 0.078 | 0.121 | +0.043 |
| B05 | 705 | 0.110 | 0.141 | +0.030 |
| B06 | 740 | 0.229 | 0.194 | -0.035 |
| B07 | 783 | 0.275 | 0.215 | -0.060 |
| B08 | 842 | 0.267 | 0.211 | -0.056 |
| B8A | 865 | 0.298 | 0.231 | -0.067 |
| B11 | 1610 | 0.177 | 0.208 | +0.031 |
| B12 | 2190 | 0.106 | 0.148 | +0.041 |

## Where the differences are

![The same two pictures in near infrared, red and green, real on the left: plants show red, and the real picture's red is far stronger than the simulated one's.](../../images/utrecht/near-infrared.png)

*Near infrared shown as red. Left: real, contains modified Copernicus Sentinel data 2025. Right: **simulated**, © OpenStreetMap contributors. Both halves use one linear stretch, from zero to white at the 98th percentile of the real picture's near infrared, red and green taken together, then gamma 2.2.*

![A map of simulated less real: roads and built areas are red where the simulation is brighter, fields are blue where it is darker.](../../images/utrecht/differences.png)

*Simulated less real, the average of ten bands; full colour at 0.070. Contains modified Copernicus Sentinel data 2025; © OpenStreetMap contributors. The three squares that differ most lie on one group of large buildings in the north-east, which the simulation draws as one solid bright roof and the satellite sees as a mixture. Industrial buildings get a light metal roof by rule; that this is the cause was not checked.*

![Spectra of grass, woods, water, asphalt and roofs: for each, the real middle value and range beside the simulated middle value.](../../images/utrecht/spectra.svg)

*Contains modified Copernicus Sentinel data 2025; © OpenStreetMap contributors. Asphalt and roofs have too few pure pixels to be judged. Water has a limit in B2, none in B3.*

![Two charts, red and near infrared, of how much detail each picture has at sizes from 800 m down to 40 m.](../../images/utrecht/detail.svg)

*Contains modified Copernicus Sentinel data 2025; © OpenStreetMap contributors.*

## Why it misses

This account was made **after** the result was known, by an independent review. It changes nothing in the result. The totals are measured. **Every share of a total is an estimate**; a range is given where one was worked out: the causes were assigned by the simulated land cover, by taking ORSS's own atmosphere off both pictures.

| Cause, average over the picture, simulated less real | Red | Near infrared |
|---|---|---|
| **Total (measured)** | **+0.043** | **-0.056** |
| Grass spectra too dry (estimate) | +0.009 (0.007 to 0.012) | -0.030 (-0.032 to -0.027) |
| Paving, roofs and soil too bright (estimate) | +0.013 (0.010 to 0.017) | +0.005 (0 to 0.013) |
| Greenery missing in town: 16 % in the scene, 30 to 40 % in reality (estimate) | +0.007 (0.004 to 0.010) | -0.016 (-0.023 to -0.010) |
| Woods: sunlit litter between the crowns, and crowns too dark in near infrared (estimate) | +0.004 | -0.004 |
| Water: too bright in red, too dark in near infrared (estimate) | +0.001 | -0.004 |
| Light from surroundings that are wrong for the same reasons (estimate) | +0.008 | -0.005 |
| Not explained | about +0.001 | about -0.002 |

- The small remainder proves nothing. The split between paving and missing greenery is the weakest.
- The real image is read rightly: two other decoders give the same values.
- Too much haze in ORSS is unlikely to be the cause: over black ground it gives 0.081 in blue (B02), below the darkest real pixel, 0.087. This checks one band, from one side. How much the haze absorbs was assumed, not measured.
- A fault of ORSS of the size seen [in the desert](../trust.md#one-real-place-seen-by-a-satellite) (0 to 4 % too bright) could hide in these rows.
- Not looked at: shadows and heights, surfaces that reflect differently by direction, and why B5 and B7 came out as they did.

## What was fixed before the image was opened

- The seven limits, in the [design of the comparison](../../development/design/sentinel2-comparison.md).
- The choices for the scene, before the first render, and that the second picture is the headline ([choices](https://github.com/null-jones/open-remote-sensing-simulator/blob/main/validation/l5/stored/utrecht_choices.md)). Some were changed after a first render and after a review, all before the image was opened; the file names them.
- How each limit is computed, written and tested on made-up pictures, then reviewed ([measures](https://github.com/null-jones/open-remote-sensing-simulator/blob/main/validation/l5/stored/utrecht_measures.md)).
- Which pixels count as grass, woods, water, asphalt and roofs: from the simulation, never from the real image.
- That asphalt and roofs had too few pure pixels to be judged. Roofs were expected to fail.
- Two departures from the design: the pictures are aligned by the shift that correlates them best, not by phase correlation and a second render; and "woods" and "asphalt" include litter and road wear.
- The image was then opened and measured in one run, on 24 December 2026. It was read again only to check the reading, to find the causes and to redraw a figure. No limit or measure was changed afterwards, and [the results file](https://github.com/null-jones/open-remote-sensing-simulator/blob/main/validation/l5/stored/utrecht_results.json) is that run's output.

One thing had been seen before: the desert work had already opened a small part of the same satellite image, a lake 4 km away, as a check on dark water. It showed water brighter than ORSS predicted. That prediction was for black water, so it was a floor. Nothing was corrected for it.

## What follows

Three pieces of work are planned, none done yet ([work packages](../../development/WORK_PACKAGES.md)):

- **WP-2.10o**: grass by season and care, with measured spectra of dense green grass beside dry grass. A rule for any place, not fitted to Utrecht, to be judged on another place. Built since ([the rule](../physics/grass-by-season.md)), not yet judged on another place; the numbers of this page are from before it.
- **WP-2.10p**: greenery where there is some: closed woods in leaf season, and trees in streets and gardens.
- **WP-2.10q**: road surfaces as measured, then darker water that mirrors the sky.

## How to repeat it

The render, in a copy of the repository that you can throw away:

```bash
mise exec -- uv run python -m validation.l5.fetch --out data/sentinel2          # satellite and air data
mise exec -- uv run python -m validation.l5.synthetic --out <run> first         # the surroundings
mise exec -- uv run python -m validation.l5.synthetic --out <run> main          # 36 tiles; hours
rm validation/l5/stored/utrecht_synthetic_2.json                                # or join refuses
mise exec -- uv run python -m validation.l5.synthetic --out <run> join          # the simulated picture
```

It needs a local model library (`ORSS_ASSET_LIBRARY`), the gas table, the measured sun and the material spectra, and an OpenStreetMap extract of the square as of 2025-06-12T10:46Z, saved as `data/sentinel2/osm/utrecht_20250612.osm`; the grid is in the choices file.

The comparison, which runs only on the two original pictures:

```bash
mise exec -- uv run python -m validation.l5.utrecht --abundance <run> --synthetic <first.npz> \
  --second <run>/synthetic_utrecht.npz --real data/sentinel2/utrecht --out <folder> --unseal
```

**You cannot get these exact numbers from a new render.** The comparison is tied by checksums to two simulated pictures that are not in the repository, and refuses others. The first was made with an older ORSS, and the model library used is a local one. What you can check from the repository: the code, the limits, the results file, and the tests of each measure on made-up pictures.

## Whom to thank

- The satellite image: contains modified Copernicus Sentinel data 2025.
- The map: © OpenStreetMap contributors, [ODbL 1.0](https://www.openstreetmap.org/copyright).
- The air: [AERONET](https://aeronet.gsfc.nasa.gov/), site Cabauw; we thank its principal investigators and their staff.

None of them has checked or endorsed this comparison.
