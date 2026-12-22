# Surface variation: spectra, amounts and presets

Evidence for the car park and lawn recipes (WP-1.13b, ADR-0002). Release: OpenSpecLib v0.3.0.
Web pages read 2026-12-21; nothing was downloaded. **[A]** marks an assumption (the author's
choice), which a recipe must report as such.

## 0. What matters

- **No measured source** exists for road-marking paint, thermoplastic, pavement crack sealant or
  oil on pavement, and no spectrum is labelled new road asphalt or compacted soil.
- **No spectrum records an age.** The spread within asphalt cannot be called ageing.
- **Vary asphalt brightness, not shape.** In 339 airborne asphalt pixels one principal component
  holds 99 % of the variance and is close to a brightness factor.
- **Lawn varies in shape.** Mix green and dry spectra by area; do not scale one green spectrum.
- **Names mislead.** USGS `LawnGrass GDS91b` `-shiftd`, `+1shf/unshf`, `+1shft_3nm` and
  `+const_1.0` are not lawn reflectance (they read 0.6 to 1.0 where lawn reads 0.04): never use them. `Asphalt Tar GDS346` and the
  `tar paper` spectra are roofing. `Asphaltic concrete` (ECOSTRESS `...0425uuuasp`) is paving filed
  under concrete. USGS `Sand_*` and `Oiled_sand_*` are Gulf of Mexico beach sand.

## 1. Spectra in the release

Columns are reflectance at 450, 550, 650, 850, 1650 and 2200 nm, interpolated.
**Geometry differs between sources** and values must not be compared to better than that allows:
SLUM biconical; ECOSTRESS directional-hemispherical; MADLib and EcoSIS hemispherical-conical;
USGS mostly not recorded; DLR airborne pixels (hemispherical-directional, one HyMap pixel each,
so mixtures with illumination and atmospheric-correction effects).
Licences: SLUM MPL-2.0; USGS public domain; ECOSTRESS `LicenseRef-ECOSTRESS-Terms`; MADLib and DLR
CC BY 4.0; EcoSIS as stated per row. Ranges in nm.

Short ids: `U:x` = `usgs_splib07:splib07a_x_ASDFRa_AREF` (`BECKa` where noted); `E-road:n` =
`ecostress:manmade.road.pavingasphalt.solid.all.{n}uuuasp.jhu.becknic`.

### Asphalt

| Id | Range | Source says | 450 | 550 | 650 | 850 | 1650 | 2200 |
|---|---|---|---|---|---|---|---|---|
| `slum:A009_sw` | 348–2506 | tarmac, weathered | .064 | .072 | .078 | .088 | .109 | .106 |
| `E-road:0674` | 300–12500 | runway asphalt, weathered, black, little aggregate | .070 | .076 | .079 | .083 | .084 | .080 |
| `U:Asphalt_GDS376_Blck_Road_old` | 350–2500 | old black road | .069 | .086 | .103 | .126 | .199 | .208 |
| `madlib:11_1` | 350–2399 | dry, naturally weathered | .086 | .104 | .111 | .123 | .188 | .189 |
| `slum:A006_sw` | 348–2506 | stone aggregate, weathered | .083 | .102 | .120 | .132 | .156 | .157 |
| `slum:A002_sw` | 348–2506 | stone aggregate, weathered | .146 | .176 | .189 | .197 | .201 | .178 |
| `slum:A001_sw` | 348–2506 | stone aggregate, weathered | .151 | .196 | .219 | .240 | .259 | .251 |

Also `slum:A003`–`A005`, `A008`, `A010` (`_sw`; .10–.21 at 650) and `E-road:0095`, `0096`
(420–14000, soiled and weathered; .08–.09 at 650). ECOSIS "Urban Materials Spectral Library" has
32 asphalt spectra at 450–950 nm, licence `NOASSERTION`: do not use.

**Starter pack: no spectrum added.** None of the unused candidates meets its rules (400–2500 nm
without holes). `E-road:0674` is sampled every 20 nm beyond 800 nm and leaves gaps after resampling
(checked by building it); `madlib:11_1` and `11_3` stop at 2399 nm; `0095` and `0096` start at
420 nm. A recipe can still name them by id if it tolerates that. `pavement.asphalt_new` is now
listed in the pack's gaps; `pavement.gravel` already was.

**Spread.** Nine SLUM samples from one instrument, all "Weathered", run from .08 to .22 at 650 nm:
a factor of 2.8 from sample alone (aggregate, binder, wear; the source does not say which).
DLR, 339 pixels, 5th–95th percentile: .054–.165 at 650 nm, .079–.193 at 1650 nm; coefficient of
variation .32, falling to .08 after dividing each pixel by its mean. Sample, age, wear and
illumination cannot be separated, and between-instrument offsets were not measured (no surface was
measured twice).

### Concrete

| Id | Range | Source says | 450 | 550 | 650 | 850 | 1650 | 2200 |
|---|---|---|---|---|---|---|---|---|
| `slum:C002_sw` | 348–2506 | small aggregate, **new** | .138 | .185 | .216 | .224 | .272 | .237 |
| `slum:C008_sw` | 348–2506 | weathered, rough | .168 | .212 | .229 | .268 | .365 | .375 |
| `U:Concrete_GDS375_Lt_Gry_Road` | 350–2500 | light grey road | .224 | .286 | .314 | .313 | .341 | .335 |
| `slum:C004_sw` | 348–2506 | weathered | .315 | .371 | .390 | .394 | .393 | .359 |
| `madlib:11_3` | 350–2399 | dry, naturally weathered | .104 | .139 | .165 | .205 | .273 | .249 |
| `ecostress:manmade.concrete.constructionconcrete.solid.all.0598uuucnc.jhu.becknic` | 300–15000 | runway, about 30 years old | .189 | .254 | .299 | .316 | .395 | .382 |

Also `slum:C006_sw` (weathered, white, .43 at 650) and ECOSTRESS `pavingconcrete` `0092`, `0397`,
`0424` (from 420 nm; weathered, clean, slightly soiled; .31–.35). DLR `Concrete (pavement)`, 167
pixels: .151–.193 at 650, .200–.314 at 1650. **No concrete spectrum is described as stained.**
`C002` is one block: new concrete is a single sample.

### Markings, tar and sealant, oil, dirt and gravel

| Need | Best available (all **illustrative**) | 450 | 550 | 650 | 850 | 1650 | 2200 |
|---|---|---|---|---|---|---|---|
| White paint | `slum:B012_sw` (brick with white paint; red substrate shows) | .374 | .511 | .600 | .633 | .644 | .485 |
| Sealant, tar | `ecostress:manmade.roofingmaterial.roofingpaper.solid.all.0523uuutar.jhu.becknic` (roofing paper, unweathered) | .042 | .042 | .042 | .043 | .060 | .074 |
| Oil stain | `U:Oiled_sand_dark_GrndIsle` (crude on beach sand) | .046 | .059 | .078 | .116 | .198 | .177 |
| Sand, grit | `U:Sand_GrndIsle1_no_oil` | .181 | .244 | .271 | .305 | .429 | .438 |

Yellow paint and thermoplastic: none at all (`slum:B010_sw` is beige and grey paint on brick).
ECOSTRESS paints are alkyd and spray paints on metal and wood, not traffic paint. **Gravel:** only
DLR `Gravel (pavement)`, 161 pixels, `dlr_german_urban:prlc_*` (455–2449; .17–.25 at 650, strongly
reddened, so not a general grey gravel). **Dirt on pavement:** use the `soil.dry.loam` and
`soil.dry.sandy_loam` pack spectra (ECOSTRESS, 400–14011 or longer; .15–.28 at 650) **[A]** as a proxy
for kerb dirt. USGS `WTC_Dust_Debris` is building debris; do not use it.

### Lawn, soil and litter

| Id | Range | Source says | 450 | 550 | 650 | 850 | 1650 | 2200 |
|---|---|---|---|---|---|---|---|---|
| `ecosis:5b9931c0a78fc802388fd418` | 352–2476 | grass, Hawaii canopy (ODC-By) | .025 | .073 | .036 | .398 | .217 | .099 |
| `ecosis:5b9931cea78fc802388fd576` | 352–2476 | kikuyugrass, Hawaii canopy (ODC-By) | .036 | .105 | .105 | .318 | .289 | .173 |
| `U:Lawn_Grass_GDS91_green` (BECKa) | 205–2976 | green lawn grass, lab sample | .036 | .097 | .045 | .708 | .342 | .165 |
| `U:Grass_dry.4+.6green_AMX27` (BECKa) | 205–2976 | prepared mixture, 40 % dry | .075 | .152 | .148 | .568 | .328 | .188 |
| `U:Grass_dry.9+.1green_AMX32` (BECKa) | 205–2976 | prepared mixture, 90 % dry | .124 | .221 | .277 | .392 | .310 | .216 |
| `U:Grass_CA01-TACA-1_meadow_NPV` | 350–2500 | senesced meadow canopy | .069 | .157 | .252 | .376 | .415 | .257 |
| `U:Grass_Golden_Dry_GDS480` | 350–2500 | dry grass (thatch proxy **[A]**) | .089 | .162 | .226 | .312 | .341 | .250 |

(The mixture ids read `Grass_dry.4_.6green_AMX27`.) Use `surface.lawn` for healthy turf,
`surface.dry_grassland` for dormant or dry turf, `vegetation.dry_litter` for thatch and litter.
None is a dormant mown lawn, and "stressed" has no measured canopy: it is an area mix of green and
dry. The Hawaii grasses are tropical. DLR `Lawn` (434 pixels, `vlaw_*`): median .040 at 650 and .48
at 850; 5th–95th .029–.059 and .41–.54; red and near-infrared are anticorrelated (r = −0.72).

**Bare soil:** the `soil.dry.*` pack classes (ECOSTRESS). DLR `Bare Soil`, 96 pixels: .122–.180 at
650, almost entirely a brightness factor. **Compacted soil has no spectrum**; compaction mainly
changes roughness and moisture, so use dry soil **[A]**. **Moss:** nothing on pavement; EcoSIS moss
spectra are vegetation samples, not checked here. **Car park litter:** `madlib:13_4`, `13_77` (caps),
`13_114` (can), `12_40` (cup), 401–2299 nm.

## 2. Missing spectra: candidates

Using any of these needs a download that **the owner must approve**.

| Candidate | Licence | Range, content | Verdict |
|---|---|---|---|
| [Santa Barbara asphalt road library](https://www.wur.nl/web/show/id=2207084/langid=43) (Herold, 2004; also an EcoSIS package "Urban Reflectance Spectra from Santa Barbara, CA") | **not found** | 350–2400 nm field spectra of roads; may hold aged asphalt and street paint (the 2004 paper plots paint) | **Best lead.** Ask the authors or read the package page for the licence |
| [Existing Urban Hyperspectral Reference Data](https://zenodo.org/records/10963442) | record says CC BY 4.0 | re-packaging of 9–10 libraries, includes Santa Barbara; 55 MB | Not as it stands: includes KLUM (excluded); a re-packager's licence may not cover the originals |
| [Brazilian high-reflectance coatings](https://doi.org/10.1016/j.dib.2020.105445) | article CC BY 4.0; data licence unconfirmed | 250–2500 nm, white and black acrylic, fresh | White-paint proxy, better than painted brick |
| LBNL Cool Colors pigment database | not found | roof and wall coatings | Ask LBNL; architectural, not traffic paint |
| [Brussels urban materials](https://zenodo.org/records/6472398) | CC BY-NC 4.0 | 1274 pixels of 2 m APEX imagery, 1.2 MB | Excluded: non-commercial |
| [Mei et al. 2014](https://www.mdpi.com/2072-4292/6/4/2765) | article CC BY 3.0 | asphalt 1–5 years old; no data release found | Ask the authors |

No open measured set of traffic paint, thermoplastic, sealant or oil-on-pavement was found (searches,
not exhaustive). KLUM is GPL and excluded. Cheapest real fix: one field-spectrometer session on a
car park (new and worn asphalt, sealant, paint, a stain, each dated), published to OpenSpecLib.

## 3. Amounts and sizes

| Quantity | Value | Source |
|---|---|---|
| Bay, UK | 2.4 × 4.8 m; newer advice 2.6 × 5.0 m | [RAC](https://www.rac.co.uk/drive/advice/know-how/parking-space-sizes); [BPA on IStructE](https://bpa-newsroom.prgloo.com/news/car-park-design-guidance) (search summary) |
| Aisle, UK 90° | 6.0 m | [Nottinghamshire guide](https://www.nottinghamshire.gov.uk/media/lohcxccr/42-commercial-parking-1.pdf) (search summary) |
| Bay, US 90° | 2.74 × 5.49 m (9 × 18 ft); aisle 7.3 m (24 ft) | [Los Altos](https://www.losaltosca.gov/sites/default/files/fileattachments/Public%20Works/page/210/guidance_technical_specification_-_section_18.pdf), [North Salt Lake](https://codelibrary.amlegal.com/codes/northsaltlakeut/latest/northsaltlake_ut/0-0-0-18261) (search summaries) |
| Bay line width | UK 50–100 mm; US 100 mm **[A]** | [supplier guide](https://startsafety.uk/blogs/blog/parking-bay-marking-regulations) |
| Road lane and edge lines | US normal 100–150 mm; Europe 100–150 mm **[A]** | [MUTCD 11th, Indiana](https://www.in.gov/dA/687d4913e7/IMUTCD-Part-3-11th-ed.pdf?language_id=1) (search summary) |
| Crossing stripes | UK zebra 500–715 mm, gap equal; US bars 300–600 mm **[A]** | [SI 1997/2400](https://www.legislation.gov.uk/uksi/1997/2400/schedules/made) (since revoked; search summary) |
| Asphalt with age | brightens at all wavelengths, roughly logarithmically in years | [Herold & Roberts](https://www.isprs.org/proceedings/XXXVI/8-W27/herold_roberts.pdf), [Mei 2014](https://www.mdpi.com/2072-4292/6/4/2765), [NCAT](https://www.eng.auburn.edu/research/centers/ncat/newsroom/2016-fall/pavement-albedo.html) |
| Concrete with age | darkens; asphalt and concrete converge after 10–15 years | NCAT, above |
| Asphalt per wavelength with age | **not obtained.** Scale factor on one aged spectrum: new 0.7, worn 1.0, neglected 1.4 **[A]** | the factor form follows DLR (section 1) |
| Crack width | low ≤ 6 mm, moderate 6–19 mm, high > 19 mm | [FHWA LTPP manual](https://www.fhwa.dot.gov/publications/research/infrastructure/pavements/ltpp/13092/) (search summary) |
| Crack spacing | thermal, Alaska roads: mean 23.6 m. Car park: transverse 8 m, block cells 1–3 m **[A]** | [Alaska report](https://dot.alaska.gov/stwddes/research/assets/pdf/ak_rd_86_26.pdf) (search summary) |
| Concrete joint spacing | at most 4.6 m (15 ft); use 3–4.5 m **[A]** | [ASCC FAQ on ACI](https://ascconline.org/Portals/ASCC/FAQ_About_Concrete_Parking_Lot_2018.pdf) (search summary) |
| Patches | 0.5–3 m rectangles **[A]** | — |
| Marking wear | paint lasts under 3 years on roads; restriped every 1–2 years. No area-loss rate found | [InTrans](https://www.intrans.iastate.edu/wp-content/uploads/2019/11/TSIS_faq5l.pdf) (search summary) |
| Oil stains | diameter 0.1–0.8 m, centred 1.0 m from the end of the bay where the engine stands **[A]**; old stains dull, new ones shiny for 2–3 days | [Heliyon 2024](https://doaj.org/article/263e475aea054370a1f6835402ade452) (search summary) |
| Kerb dirt | most street dirt lies near the kerb: 90 % within 0.3 m; other studies 58–73 % within 0.6 m, 75 % within 0.9 m (mass, not cover) | [summary of Sartor & Boyd, Pitt](https://stormwater.com/bmps/article/13026099/street-sweeping-101), [USGS](https://www3.epa.gov/region1/npdes/stormwater/research/usgs-street-cleaning.pdf) (search summaries) |
| Lawn bare soil | turf ratings treat up to 25 % as the best band, so it is a lenient ceiling | [NE IPM rating](https://www.northeastipm.org/neipm/assets/File/Schools/Outdoors/Sports-Turf-Rating-System.pdf) (search summary) |
| Worn path, patch size | path 0.6 m wide (0.3–1.2); patches 0.2–2 m **[A]** | — |

"Search summary" means the figure was read from a search tool's summary of the page, not the page
itself: check it before quoting it outside the project.

## 4. Presets

All amounts are area fractions or metres. Everything not marked with a section 3 row is **[A]**.
Geometry (bay 2.4 × 4.8 m, aisle 6 m, line 0.1 m; kerb; crack widths) comes from section 3.

### Car park

| Layer (ADR type) | New | Worn | Neglected |
|---|---|---|---|
| base asphalt | `slum:A009_sw` | `U:Asphalt_GDS376` | `slum:A002_sw` |
| `blend` brightness, scales 2 and 15 m, coefficient of variation | 0.08 | 0.15 | 0.25 |
| `patches` share of area, 0.5–3 m | 0 | 0.03 | 0.10 |
| `patches` spectrum | — | `E-road:0674` | `E-road:0674`, `slum:A009_sw` |
| `cracks` spacing / width | none | 8 m / 6 mm, 50 % sealed | 2 m / 19 mm, 20 % sealed |
| `markings` fraction of paint left | 0.98 | 0.70 | 0.30 |
| `spots` oil: share of bays / diameter | 0.05 / 0.15 m | 0.40 / 0.35 m | 0.70 / 0.6 m |
| `paths` tyre tracks in aisles, strength | 0 | 0.2 | 0.3 |
| `noise` kerb dirt cover within 0.3 m / elsewhere | 0.02 / 0 | 0.30 / 0.02 | 0.70 / 0.08 |
| `spots` litter per 100 m² | 0 | 0.2 | 1.0 |

"New" is the darkest **weathered** asphalt, not new asphalt: the run must say so. The brightness
factor of section 3 is the alternative when one spectrum is wanted. The coefficient of variation .08
to .32 brackets DLR; those figures include effects the renderer adds itself (slope, shadow,
sub-pixel mixing), so they are upper bounds for the material field.

### Lawn

| Layer (ADR type) | New | Worn | Neglected |
|---|---|---|---|
| base | `surface.lawn` | `surface.lawn` | `surface.lawn` |
| `blend` among lawn spectra, scales 1 and 8 m | on | on | on |
| `noise` dry grass (`surface.dry_grassland`) | 0.03 | 0.20 | 0.45 |
| `noise` thatch and litter (`vegetation.dry_litter`) | 0 | 0.05 | 0.10 |
| `noise` bare soil (`soil.dry.*`), patches 0.2–2 m | 0 | 0.05 | 0.20 |
| `paths` desire line width / bare soil cover | none | 0.6 m / 0.5 | 1.0 m / 0.9 |

Blend only within one of `grass (Hawaii)` or `kikuyugrass` unless a species change is intended:
the two differ by about 2× in red reflectance.

## 5. Testing realism

Open imagery to compare against. **None downloaded; each needs the owner's approval.** Tile sizes in
bytes were not verified.

| Data | GSD, bands | Licence | Notes |
|---|---|---|---|
| [PDOK Luchtfoto](https://data.overheid.nl/dataset/77581-luchtfoto-beeldmateriaal-2026-5cm---8cm-rgb-open-data) (NL) | 8 cm RGB, also infrared | CC BY 4.0 (catalogue; search summary) | **First choice**: fine, four bands with the infrared set |
| [SWISSIMAGE](https://www.swisstopo.admin.ch/en/orthoimage-swissimage-10) (CH) | 10 cm RGB, 1 km tiles | free geodata terms, not read | |
| [NAIP](https://registry.opendata.aws/naip/index.html) (US) | 0.3–1 m, RGB + NIR | public domain | coarse for lines and cracks |
| [ISPRS Potsdam](https://www.isprs.org/resources/datasets/benchmarks/UrbanSemLab/semantic-labeling.aspx) | 5 cm, RGB + IR, labelled | terms not read | labels make per-class statistics easy |

These are radiometrically uncalibrated orthophotos (assumed for all four **[A]**): compare
normalised quantities (coefficient of variation, variogram shape and range, NDVI distribution),
not reflectance. **No published semivariogram range for asphalt or lawn was found.** One study of
[built environments](https://www.mdpi.com/2072-4292/17/21/3642) reports 15–30 m for whole urban
cores, which is a different quantity. So compute both sides with one program: semivariogram and
coefficient of variation inside hand-drawn asphalt and lawn polygons, real and rendered at the same
GSD. The DLR pixel statistics in section 1 are a within-class target that needs no new data.
