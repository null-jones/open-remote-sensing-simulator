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

A field of each state takes a part of one ramp over these (`grass` module): the green part
holds the dense and some thin swards, the mixed part the dense to golden, the dry part the dry
swards and soil.

Grass that is no single mapped area (gardens, yards, rough ground) takes one spectrum per care
for the whole scene, of the likeliest state for the place and month.

## Limits

- Latitude stands for climate: a wet coast and a dry interior at one latitude read the same, as
  do an irrigated park and an unwatered one (except sports turf).
- Snow, hay cutting dates, grazing rotation and single warm or dry years are not modelled.
- Below about 10 m the sward differs within a field as `open_ground` draws it; the states are
  per field, not per metre.
