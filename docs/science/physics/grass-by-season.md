# Grass by season and care

How green a field of grass is, for any place and month. Code:
`orss.scene.recipes.grass_season` and `orss.services.osm_scene.grass`.

## The rule

Each field (a mapped area of grass) is in one of three states:

| State | What it is |
|---|---|
| green | a dense growing sward |
| mixed | thin, part dead: green and dead matter together |
| dry | dormant, cured or burnt |

`grass_season(latitude_deg, month, care)` gives the probability of each, and each field draws
its own state from them, so two fields differ. South of the equator the calendar is six months
on. The calendar is given at 0, 15, 30, 45, 55 and 70 degrees from the equator and is linear in
between; above 70 degrees the last row holds. The numbers are in the code, one row of twelve months
for each latitude.

Care changes the shares: sports turf (watered) has half of its non-green part turned green and
0.3 of the dry share; a verge has 0.85 of the green and 1.25 of the dry share; a meadow 0.9 of
the green; pasture 0.8 of the green.

The shares are a **judgment from the sources below, not a climatology**. They were written down
and committed before any scene was compared with a satellite picture, and are fitted to none.

Shares in per cent, green / mixed / dry (from the code):

| Latitude, care | Jan | Apr | Jun | Aug | Oct |
|---|---|---|---|---|---|
| 0°, lawn | 85 / 12 / 3 | 85 / 12 / 3 | 85 / 12 / 3 | 85 / 12 / 3 | 85 / 12 / 3 |
| 30°, lawn | 20 / 35 / 45 | 65 / 25 / 10 | 55 / 25 / 20 | 40 / 25 / 35 | 50 / 30 / 20 |
| 45°, lawn | 25 / 55 / 20 | 70 / 25 / 5 | 75 / 20 / 5 | 45 / 25 / 30 | 60 / 30 / 10 |
| 52°, lawn | 22 / 58 / 20 | 66 / 26 / 7 | 78 / 17 / 4 | 59 / 22 / 20 | 64 / 29 / 8 |
| 52°, meadow | 19 / 61 / 20 | 60 / 33 / 7 | 71 / 25 / 4 | 53 / 27 / 20 | 57 / 35 / 8 |
| 60°, lawn | 14 / 48 / 38 | 44 / 26 / 30 | 78 / 17 / 4 | 68 / 20 / 12 | 48 / 32 / 20 |

At 52° in June one field in 25 is dry (a drought, a cut hay field): possible and rare. A place
with ten fields then has one among them about one time in three.

## Within one field

A field is a short stretch of the ramp, so it keeps near its own state: drift over tens of
metres, patches of metres and tufts below one, with soft passages. What is mown often is more
even (sports, then lawns) than what is not (pasture, meadow); a dry sward is less even. These
sizes and the evenness are **assumed**; they are set so that a mown field varies in green by
about 0.02 to 0.04 of its mean at 1 m, as the mapped grass did before, and no source was used
for that figure.

## What the sources say

- Cool-season turf grows best at air temperatures of about 16 to 24 °C (60 to 75 °F) and
  warm-season turf at 27 to 35 °C (80 to 95 °F); cool-season grass keeps some green in mild
  winters and may stop in summer heat, warm-season grass turns brown below about 10 °C and is
  dormant in winter (Beard, *Turfgrass: Science and Culture*, Prentice Hall, 1973;
  University of California IPM, "Seasonal growth of turfgrass"; University of Illinois
  Extension, "Warm season vs cool season grasses").
- Grass grows while the air is above about 5 °C, the usual definition of the thermal growing
  season (Carter, *Agricultural and Food Science in Finland* 7, 161-179, 1998).
- Spring comes about 4 days later per degree of latitude in North America (Hopkins'
  bioclimatic law), less and more variably in Europe; in grassland, rain explains more of the
  season's length than latitude does.
- Latitude zones of climate: equatorial rain all year, savanna with a dry winter, temperate
  and subarctic (Peel, Finlayson and McMahon, *Hydrol. Earth Syst. Sci.* 11, 1633-1644, 2007,
  [doi:10.5194/hess-11-1633-2007](https://doi.org/10.5194/hess-11-1633-2007)).
- Turf measured: a fully watered Kentucky bluegrass has NDVI 0.88, an upper limit; near
  infrared falls from 0.38 at 74 % of the water it needs to 0.28 at 38 %, while visible
  reflectance about doubles (Taghvaeian et al., *Remote Sens.* 5, 2327, 2013,
  [doi:10.3390/rs5052327](https://doi.org/10.3390/rs5052327)). Tall fescue under deficit
  irrigation in summer has NDVI 0.51 to 0.65 as a mean, 0.23 to 0.80 as a range (Haghverdi et
  al., *Agronomy* 11, 1733, 2021,
  [doi:10.3390/agronomy11091733](https://doi.org/10.3390/agronomy11091733)).

## Spectra

Measured field spectra of the starter pack, 400 to 2450 nm (the water-vapour bands left
missing). A sward is a canopy, so no leaf spectrum is used as a whole sward. The greenest
are field canopy spectra of tropical grasses (Dennison and Gardner, Hawaii 2000, EcoSIS,
ODC-By), which stand in for temperate swards; none of the pack was measured on a temperate
managed lawn. The dry ones are USGS grass samples.

| Sward | NDVI | Red | Near infrared | Spectrum |
|---|---|---|---|---|
| dense | 0.85 | 0.037 | 0.45 | EcoSIS Hawaii 2000 grass |
| dense | 0.78 | 0.056 | 0.44 | guineagrass |
| thin | 0.57 | 0.097 | 0.35 | EcoSIS Hawaii 2000 |
| thin | 0.54 | 0.091 | 0.29 | EcoSIS Hawaii 2000 |
| dry, golden | 0.15 | 0.23 | 0.31 | USGS golden dry grass |
| dry, straw | 0.18 | 0.26 | 0.37 | USGS meadow, dead grass |
| dry, brown | 0.14 | 0.16 | 0.21 | USGS *Aetr* dead grass |
| bare | | 0.22 | 0.33 | dark grassland soil |

A field of each state takes a short part of one ramp over these (`grass` module): a green
field lies among the dense swards, a mixed one among the thin and pale ones, a dry one among
the dead grass and soil.

Grass that is no single mapped area (gardens, yards, rough ground) takes one spectrum per care
for the whole scene, of the likeliest state for the place and month.

The map builder's `climate` (grassland, desert) multiplies the share of green fields by 0.8 or
0.5, the factor that thins town vegetation ([urban greenery](../research/urban-greenery.md));
what green loses is dry. Watered sports turf is unchanged (chosen).

## Limits

- Latitude stands for climate: a wet coast and a dry interior at one latitude read the same, as
  do an irrigated park and an unwatered one (except sports turf).
- Snow, hay cutting dates, grazing rotation and single warm or dry years are not modelled.
- The states are per field. Within one, only the sward's small variation above is drawn; mowing
  stripes, wheel tracks and bare goal mouths are not.
