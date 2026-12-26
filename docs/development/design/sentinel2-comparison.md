# Comparing ORSS with a real Sentinel-2 image (WP-2.16)

Design, 2026-12-23, written before any comparison. Carried out on 2026-12-24: see
[the desert](../../science/trust.md#one-real-place-seen-by-a-satellite) and
[Utrecht](../../science/validation/sentinel2.md). This study does it in two steps that separate causes, with limits fixed before anyone
looks at a result. It is the first case of level L5 of the
[plan](../DEVELOPMENT_PLAN.md#8-verification-and-validation).

## In short

| Step | Place | Question | Independent of the image |
|---|---|---|---|
| **A. Radiometry** | Gobabeb gravel plain, Namibia, 2022-06-08 | With the ground and the air *measured*, does ORSS give the right brightness in each band? | Everything ORSS is given |
| **B. Scene** | North-east Utrecht, 2.52 km square, 2025-06-12 | Does a scene built from a map and library spectra look like the place, in numbers? | Map, spectra and air. Only a shift of the grid is taken from the image |
| **C. Labels** (optional) | The same | Does a simple classifier trained on one work on the other? | As B |

Utrecht alone is not enough: nobody measured its ground, so a difference could be the atmosphere,
the sensor or a wrong guess about a roof. Step A removes the guess.

**Not used as truth:** Sentinel-2's own surface reflectance (L2A). It is computed from the same
image, so that comparison would mostly test whether two atmospheric codes agree.

## Step A: a desert with instruments

An instrument on a mast, HYPERNETS, measures the reflectance of the gravel every half hour, and an
AERONET sun photometer about 10 km away measures the air. Sentinel-2B passed at 09:17 UTC with 0 %
cloud, between the mast's measurements at 09:02 and 09:32.

| Input | Value | Source |
|---|---|---|
| Surface reflectance, 380 to 1680 nm | mean of the two sequences, at the view nearest the satellite's | HYPERNETS |
| Aerosol optical depth, exponent | 0.053 at 500 nm, 0.89 | AERONET level 2.0, 09:20 |
| Water vapour | 0.93 cm | the same |
| Ozone | 257 DU | the same file (a climatology, not measured that day) |
| Aerosol absorption and asymmetry | 0.945, 0.70 | assumed: ORSS's desert values |
| Band responses, sun and view angles | per band | the product's metadata |

The comparison is of **reflectance at the top of the atmosphere**, on the 3 by 3 pixels of 60 m
round the mast. Reflectance, not radiance: the band irradiances in the product differ from ORSS's
measured sun (TSIS-1) by +2.5 % in B03 to −4.8 % in B12 (calculated with the preset's nominal
bands). In reflectance the sun cancels, except for its shape within a band.

De Vis et al. (2024, doi:10.3389/frsen.2024.1323998) did this for the same day with libRadtran and
report a bias below 4 % over much of the range: a published result to stand beside.

### What to expect

Calculated with ORSS for a typical gravel (illustrative reflectance, view angles assumed). One
standard uncertainty, in % of the top-of-atmosphere reflectance:

| | B01 | B02 | B03 | B04 | B08 | B8A | B09 | B11 |
|---|---|---|---|---|---|---|---|---|
| Ground reflectance, 3 % assumed | 1.5 | 2.0 | 2.5 | 2.8 | 2.9 | 2.9 | 3.0 | 3.0 |
| Sentinel-2 calibration (3 %, as De Vis) | 3.0 | 3.0 | 3.0 | 3.0 | 3.0 | 3.0 | 3.0 | 3.0 |
| Mast to pixel, viewing cone (assumed) | 1.5 | 1.5 | 1.5 | 1.5 | 1.5 | 1.5 | 1.5 | 1.5 |
| Aerosol amount and kind | 0.9 | 0.8 | 0.7 | 0.6 | 0.5 | 0.5 | 0.5 | 0.3 |
| Ozone and water vapour, 10 % each | 0.0 | 0.2 | 0.7 | 0.4 | 0.3 | 0.0 | 5.1 | 0.1 |
| Polarisation, ignored by ORSS | 1.1 | 0.7 | 0.3 | 0.1 | 0.0 | 0.0 | 0.0 | 0.0 |
| **Together** | **3.9** | **4.0** | **4.3** | **4.4** | **4.5** | **4.5** | **6.9** | **4.5** |

"Together" includes pressure and band shape (small). ESA requires 5 % of Sentinel-2 and aims at 3 %.
Before the comparison, the ground's figure is replaced by the one in the HYPERNETS files.

**Predicted sign:** ORSS will be low in the blue, by about 2 % in B01 and 1 % in B02, because it
ignores polarisation ([atmosphere](../../science/physics/atmosphere.md)).

### Limits, fixed now

Judged: B01 to B8A and B11. Reported only: B09 (water vapour, and ORSS lacks the continuum), B10
(the ground is invisible) and B12 (the mast measures only to 1680 nm).

- **A1.** Every judged band agrees within twice its combined uncertainty (about 8 to 9 %).
- **A2.** The mean absolute difference over the judged bands is at most 5 %.
- **A3.** With the bands' common factor removed, each agrees within 4 %. This should be the sharper
  test: part of the ground's and the satellite's error is shared by all bands. How much is assumed.
- **A4, does the test see anything?** Without gases B03 changes by about 8 % and B05, B08 and B11 by
  about 5 %, so A3 must get worse. If it does not, the test is too blunt, and the page says so.

### A side check: dark water

For a black lake at Utrecht that day ORSS gives 0.105 in B01, 0.072 in B02 and 0.001 in B12.
It is **reported, not judged**. ORSS spreads its surroundings evenly, so with grass all round the
same lake gives 0.054 instead of 0.012 in B08. A real lake lies between; the Maarsseveense Plassen
(former sand pits) show where.

## Step B: a piece of Utrecht

**Area.** UTM 31N, east 644760 to 647280, north 5775000 to 5777520: 42 by 42 pixels of 60 m, on the
product's own grid. Motorway, railway, a fort, houses, offices and fields.

**Air.** AERONET at Cabauw, 22 km away (level 1.5), at 10:43 and 10:53: 0.235 at 500 nm (0.207 at
550), exponent 1.36, water vapour 1.39 cm. The product's own weather files (ECMWF, CAMS) are models,
and reading them would take a new library: not used.

**Map.** OpenStreetMap *as it was at the image's time*, through Overpass's `date` setting. What was
mapped late stays missing.

**How it is built.** The importer's practical limit is about 0.5 km, so 36 tiles of 420 m, each
from the same extract. One tile over the local extract (398 objects) took 12 s to build and 3
minutes to render at 1024 samples on a busy computer, with 1.4 to 1.8 % noise per pixel. All 36:
about 2 hours. Five things to get right:

- **Margin.** Build each scene 480 m wide for a 420 m picture: the frame is turned, and neighbours
  cast shadows into it.
- **Rotation.** The product's grid is turned 1.68 degrees from true north here:
  `image_top_azimuth_deg`.
- **Pixel size.** At 8 degrees off nadir ORSS's "10 m" pixel is 10.19 by 10.09 m on the ground; the
  product is orthorectified. Set `gsd_m` to 9.86, which leaves under 1 m at a tile's edge.
- **Seams.** Each tile would use its own mean as its surroundings. All tiles get one stated
  spectrum: the mean surface reflectance of the 36 *simulated* tiles, from a first quick pass.
- **Blur** crosses tile edges. Render without `optics.blur`, join, then apply the blur once.

**Registration.** The shift between the images is measured once, by phase correlation in B04 and
B08. The simulation is rendered again with that shift; the real image is never resampled. A shift
above 15 m stops the study until it is explained.

### The rule against fooling ourselves

The synthetic image is made and its numbers committed **before** the real Utrecht crop is opened.
Nothing is tuned to it: no material, height or aerosol. A later, improved result is shown beside the
first and marked "after seeing the image".

### What is compared, and the limits

Ten bands: all but B01, B09 and B10. "Pure" pixels are those where the simulation's `abundance`
gives one land cover at least 90 %, one pixel away from any border. The limits are judgements: no
theory says how well a map and library spectra should do.

| | Compared | Limit |
|---|---|---|
| **B1** | Mean of the whole area, per band | within 15 % or 0.015, whichever is larger |
| **B2** | Median spectrum of grass, trees, asphalt, roofs and water, where there are 50 pure pixels | inside the real 5 to 95 % range in 8 of 10 bands |
| **B3** | Spectral angle between those medians | 0.10 rad for plants, 0.15 for built surfaces |
| **B4** | Contrast (ratio of standard deviations) in B04, B08 and B11 | 0.67 to 1.5 |
| **B5** | Slope of the power spectrum between 40 and 800 m | within 0.3 |
| **B6** | Pixel by pixel correlation in B04, B08 and NDVI | at least 0.5, and above 99 % of the values after shifts of 200 m or more |
| **B7** | Sharpness of straight field edges: MTF at Nyquist | within 0.10, from at least 5 edges |

In the blue most of the light comes from the air, not the ground (0.105 of about 0.13 over grass in
B01), so B1 and B2 say little about the scene there; the page says so. Variograms, histograms and
band ratios are shown without a limit.

### What will probably fail, said in advance

- **Roofs.** The map rarely gives their material. In the test tile the largest roof was drawn as
  light metal, the brightest thing in the picture, on a guess.
- **Heights.** All 111 buildings of the test tile had assumed heights, so shadows are guesses.
- **Fields.** In June a field may be tall grass, just mown or bare. The map does not know.
- **Trees.** Thin crowns at an assumed density: probably too bright in the red.
- **Water.** Ours does not scatter: too dark in the green.
- **Direction.** Surfaces are matt; real ones look brighter with the sun behind the viewer.

## Step C: labels, only if B is done

A nearest-class classifier in NumPy on the ten bands, five classes from the map: synthetic to real,
the reverse, and real to real on separate blocks as the ceiling. No limit: one place and date are
no evidence for level L6. Labels and scene come from the same map, so mapping errors hit both.

## Files to fetch

All without a login. Sizes are from the catalogues, read 2026-12-23. **1.15 GB of transfer** (the
aim was 1 GB); each band is cropped and deleted before the next, so at most 0.13 GB is on disk.
Leaving out B08 at Gobabeb would bring it to 1.05 GB.

Sentinel-2 base: `https://storage.googleapis.com/gcp-public-data-sentinel-2/tiles/`

| File | Size | Licence |
|---|---|---|
| `31/U/FT/S2A_MSIL1C_20250612T103701_N0511_R008_T31UFT_20250612T110330.SAFE`: the 13 `IMG_DATA/*_B??.jp2`, not `TCI` | 620.1 MB | Copernicus |
| Its `MTD_MSIL1C.xml`, `MTD_TL.xml` and 13 `MSK_DETFOO` | 46 kB, 460 kB, 0.5 MB | Copernicus |
| `33/K/WP/S2B_MSIL1C_20220608T084559_N0510_R107_T33KWP_20240611T082336.SAFE`: the same 13 bands | 526.2 MB | Copernicus |
| Its two metadata files and 13 masks | 46 kB, 377 kB, about 0.5 MB (masks not listed) | Copernicus |
| `HYPERNETS_L_GHNA_L2A_REF_20220608T0900_20230422T2234_v1.0.nc`, from [Zenodo 8039303](https://zenodo.org/records/8039303) | 981,124 bytes | CC BY 4.0 |
| `HYPERNETS_L_GHNA_L2A_REF_20220608T0930_20230424T1035_v1.0.nc`, the same record | 1,115,640 bytes | CC BY 4.0 |
| AERONET version 3, one day each: Gobabeb 2022-06-08 level 2.0, Cabauw 2025-06-12 level 1.5, from `https://aeronet.gsfc.nasa.gov/cgi-bin/print_web_data_v3` | about 0.1 MB each | public domain; the site asks users to consult and thank the investigators |
| OpenStreetMap, `https://overpass-api.de/api/interpreter`, box 52.1036, 5.1100, 52.1315, 5.1554, `[date:"2025-06-12T10:46:00Z"]` | 10 to 27 MB (scaled from the local extract) | ODbL 1.0 |
| The same for the water of the Maarsseveense Plassen | under 1 MB | ODbL 1.0 |

The HYPERNETS licences disagree (the record says CC BY 4.0, both files say CC BY-NC-ND), so values derived from them are not committed. The owner decided on 2026-12-24 to publish the desert result in whole percent, with the air measurements and credit to both sources.

The newer version 2.1 of the HYPERNETS data is one archive of 4.67 GB, so version 1.0 is used.
RadCalNet, the usual network for this, needs a login.

**What may enter the repository.** The Sentinel-2 crops (about 0.7 MB for Utrecht), with
"contains modified Copernicus Sentinel data" and the year; the HYPERNETS band values (not committed, see above), with their
citation; the few AERONET numbers used, with thanks to the investigators. **Not** the map extract, the scenes or a
raster of the labels, which may count as a derived database under the ODbL. The synthetic picture
may be shown with "© OpenStreetMap contributors".

## Reading the product

- **JPEG 2000: no new dependency.** Pillow, which ORSS already uses, contains OpenJPEG. Rasterio's
  packages are thought to bundle GEOS (LGPL, not inspected), glymur needs a separate library, and
  the licences of imagecodecs' many codecs would need checking.
- **A trap.** The files are believed to hold 15 bits (values reach 2¹⁵ − 1). Pillow stretches such a
  file to 16, so **every value comes out doubled** (tested on a made-up file). The reader takes the
  depth from the file's header and undoes it. No real band has been read yet.
- **Offset.** Reflectance is `(DN − 1000) / 10000` since baseline 04.00. DN 0 is "no data". The
  offset is read from the metadata, never assumed.
- **Responses.** `MTD_MSIL1C.xml` holds every band's measured response at 1 nm. Both steps use them,
  not the preset's nominal shapes, and report the difference.
- **Angles** come per band and detector on a 5 km grid. The detector masks say which detector saw
  the area; if its edge crosses the area, the page says so.

## Findings that would change ORSS

| If we see | Then |
|---|---|
| B01 and B02 low by 1 to 3 % at Gobabeb | a polarisation correction |
| Lakes brighter in the near infrared than their own light allows | a neighbourhood term by distance |
| Bands off with nominal responses but not with measured ones | measured responses in the presets |
| Roofs or heights dominate B2 and B4 | building heights and roof colours from open data (in the Netherlands 3D BAG and aerial photographs) |
| Grass and trees fail B3 | denser crowns; reflectance that depends on direction |

An atmosphere document takes measured optical depths (`aod_measured`) with the albedo and
asymmetry; step A calls the Python interface to the same fields. Writing an image on a map grid, the other gap
this design found, is `acquisition.map_grid` since WP-2.10d, which also turns and scales the camera:
it replaces the `image_top_azimuth_deg` and `gsd_m` settings of step B above.

## What comes out

A page, `docs/science/validation/sentinel2.md`, for someone who has never seen a satellite band:

1. The two images side by side, true colour, same stretch.
2. The same in near infrared, where plants are bright.
3. Gobabeb: measured and simulated reflectance per band, with uncertainty bars.
4. What makes up the light at the satellite: air, ground, gases.
5. Spectra of grass, trees, asphalt and roofs, real and synthetic.
6. A map of the differences, with the three largest explained by aerial photographs.
7. Contrast at each size: the two power spectra.
8. The table of limits, passed and failed.

The README gets figure 1 with one sentence. Both images use one stretch, computed from the real one.

**Wording.** Say "agrees within 4 % in nine of ten bands at one desert site on one day" (if it does),
never "validated" or "photorealistic". Every number says what it is independent of. Failures stand
in the same table as passes, and the README names the largest. Place and date are not changed after
seeing a result. [The science overview](../../science/README.md) then says exactly what was compared.

## Work packages

Code goes to `validation/l5/`, not to the library. Each is under a day for one developer.

| Package | Content | Done when |
|---|---|---|
| **2.16a** Data | Script that fetches by list with sizes and checksums, crops and deletes; the reader | A made-up 15-bit file with an offset reads exactly; a wrong checksum is refused; crops stored; the script says that the Utrecht crop is sealed and prints no statistics of it |
| **2.16b** Desert | Step A and the dark-water check | A1 to A4 computed from stored arrays by a test without network; the uncertainty table remade with the file's own values; the dark-water range shown |
| **2.16c** Synthetic Utrecht | 36 tiles, joined and blurred, blind | Committed before the crop is opened (the history shows it); no seam above the noise (\|z\| < 5); a made-up scene with four corner markers lands within 0.1 pixel on the product's grid |
| **2.16d** Comparison | Registration, B1 to B7 | Each measure tested on made-up images with a known answer (known shift, slope and blur); an image compared with itself passes all; one shifted by 200 m fails B6 |
| **2.16e** Page | Figures, page, README, overview | Every number on the page comes from one results file, checked by a test; credits under every picture; a newcomer's review |
| **2.16f** Labels | Step C, optional | Both directions and the ceiling, with a spread over blocks |

Order: a; then b and c side by side; then d, e and f. If A1 fails, stop before d and find the
cause: step B cannot be read while the radiometry is in doubt.

## Risks

- **A blunt test.** Step A sees errors above about 8 % in one band, or 4 % between bands, on one
  day. Smaller ones stay hidden, and the page must say so.
- **The mast sees a point**, and its version 1.0 data are an early processing.
- **Overpass** may refuse a query about the past. Fallback: today's map, with the date stated.
- **Utrecht will fail in places.** That shows what to build next.
