# Paving, concrete, stone, soil and roof spectra: what a map scene draws

WP-2.10q. A rule for any place, taken from what the spectral libraries measured and from
published measurements of surfaces in use. It was written and committed before its effect on any
scene was looked at, and no image of a real place was used to set it. The values in the tables
are recomputed from the pack by `tests/services/osm_scene/test_paving_external.py`.

## Sources on surfaces in use

| Source | What it says |
|---|---|
| Lawrence Berkeley National Laboratory, Heat Island Group, [Cool Pavements](https://heatisland.lbl.gov/node/21) | solar reflectance of asphalt: new about 0.05, aged 0.10 to 0.20; cement concrete: new 0.30 to 0.50, aged 0.20 to 0.35 |
| NCAT and Iowa State for the FHWA, [Quantifying pavement albedo](https://www.eng.auburn.edu/research/centers/ncat/newsroom/2016-fall/pavement-albedo.html) (2016) | asphalt brightens with age, concrete darkens; the two converge after 10 to 15 years; aggregate colour drives the asphalt |
| Herold and Roberts, *Applied Optics* 44 (2005) 4327 (abstract read) | asphalt goes from hydrocarbon to mineral absorption and gets brighter with age |
| DLR German urban library (Heiden et al. 2007; Jilge et al. 2017; CC BY 4.0, in the OpenSpecLib release) | airborne HyMap pixels of sunlit surfaces in use in Dresden, Potsdam and Munich. The asphalt shares were chosen to match its mean, so it is **no independent check of asphalt**: LBNL's range is the only one |

DLR pixels, reflectance (mean; 5th to 95th percentile at 650 nm). They cannot be in the pack (no
value below 455 nm), so they are only the yardstick.

| Surface | Pixels | 460 | 550 | 650 | 850 | 1650 | 2200 | 650 nm, 5 to 95 % |
|---|---|---|---|---|---|---|---|---|
| Asphalt | 339 | 0.102 | 0.110 | 0.118 | 0.127 | 0.140 | 0.134 | 0.054 to 0.165 |
| Concrete | 519 | 0.117 | 0.137 | 0.186 | 0.214 | 0.283 | 0.262 | 0.136 to 0.249 |
| Gravel | 161 | 0.081 | 0.109 | 0.199 | 0.241 | 0.385 | 0.366 | 0.170 to 0.252 |
| Bare soil | 96 | 0.073 | 0.110 | 0.146 | 0.183 | 0.249 | 0.226 | 0.122 to 0.180 |

## What is drawn

One spectrum per road (by its name, else its way), per mapped area and per layer of assumed
ground, from the scene seed. Every draw is stated in the scene's materials and the report says
they were drawn. A person can name a surface instead (`materials` option of the builder, such as
`{"asphalt": "slum:A002_sw"}`). OpenStreetMap `surface` picks the family; without one, footways,
pedestrian ways and pavements are paving stones, other roads and car parks are asphalt, paths and
tracks are soil. No pale stone is a default.

| Family | Shares | Mean at 650 nm (spread) | Solar-weighted mean |
|---|---|---|---|
| asphalt | new 15 % (A009), worn 65 % (A006, A008, A010, USGS old black road), old 20 % (A002, A004, A005) | 0.123 (0.037) | 0.128 |
| concrete | new (C002) and weathered rough (C008), equally | 0.222 (0.006) | 0.232 |
| paving stones | concrete slabs 50 % (C008, C002), weathered red block 20 %, dark paving bricks 30 % | 0.183 (0.054) | 0.184 |
| bricks | the four USGS paving bricks, equally | 0.137 (0.037) | 0.121 |
| setts | two grey granites and two grey limestones, 80 % stone and 20 % joint dirt | 0.16 stone only (0.031) | 0.17 stone only |
| soil | the darkest ECOSTRESS soil of the pack (a brown gravelly loam): the only one near the DLR pixels | 0.148 | 0.19 |
| loam (farmland) | two ECOSTRESS soils | 0.198 (0.019) | 0.266 |
| gravel | one hand-drawn spectrum, unchanged: close to the DLR mean | 0.21 | - |

The car park and terminal recipes draw their asphalt from the same measured spectra by the
`condition` they are given (between A009 and A002) and are unchanged.

Limits:

- No spectrum of new road asphalt or of compacted soil exists in the release; the darkest
  asphalt (0.08 at 650 nm, against about 0.05 for fresh) stands in.
- No spectrum records an age in years: "new", "worn" and "old" are ORSS's reading of the
  descriptions and brightness, and the asphalt shares are chosen to match the DLR mean.
- Misses that no spectrum of the pack mends: concrete is 0.22 at 650 nm against 0.19 in the DLR
  pixels (the pale runway concrete is left out for this reason), and soil is 0.34 and 0.32 at 1650
  and 2200 nm against 0.25 and 0.23 (dry laboratory soil against soil in use).
- Laboratory samples of soil are oven dry; the darkest is used (at 850 nm still 0.04 above the DLR
  mean), not a moisture model.
- No open in-use measurement of setts was found: their shares are a choice.
- No regional rule (bricks in the Netherlands, setts in old towns): no source was read that
  gives shares by region. OpenStreetMap's `surface` tag says it where mapped.
- Spectra are Lambertian; wet surfaces, markings on roads and directional effects are not
  modelled here.

## Roofs

Wall and roof colours have their own rules ([buildings in map scenes](../development/design/buildings-in-map-scenes.md))
and are unchanged. Checked for plainly wrong defaults: flat stock roofs are 80 % black bitumen,
house roofs red or brown clay and concrete tile, metal roofs light painted aluminium with mineral
dust. None is plainly wrong for a place where nothing is known, so nothing was changed. The pack's
pale new shingle and bright concrete tile (R008) stay possible as class draws.

## Water in map scenes

Canals, rivers and lakes are a painted surface with the median of the 183 DLR `Lake/pond` pixels
(above; 0.023, 0.044, 0.024 and 0.016 at 450, 550, 650 and 850 nm, 0.009 and 0.005 at 1650 and
2200 nm; 350 and 2600 nm assumed). Before, drawn by hand: 0.025, 0.045, 0.035, 0.012 at the first
four. The pixels hold the sky in the surface and whatever the atmospheric correction left, so the
infrared is above what pure water gives. The DLR stream pixels are brighter in red (0.065) and are
not used. A pond's darker edge is 0.7 of the spectrum (assumed). A `water` block
([water guide](../guides/water.md)) is not used: it renders in Python, much slower, and needs a
bottom under every body. No sun glint, waves or clouds in the mirror.

## Fitting the layers of the ground

A surface holds at most 64 layers, and each variant of a family is its own layer. A map that
would pass the limit has its least painted variants merged into the most painted of their family,
until it fits; the report says how many. Ways of one kind and surface that only continue one
another draw one surface, so a street split by the map does not change colour.

## The spectra surveyed

All the pack's paving, concrete, brick, stone, soil, roof and painted-metal spectra. All are
laboratory measurements of samples. Geometry differs between sources (SLUM biconical, ECOSTRESS
directional-hemispherical), see [surface variation](research/surface-variation.md). Solar:
weighted by a 5772 K blackbody over 400 to 2500 nm, a stand-in for the solar reflectance.
"Field or lab" for the DLR yardstick above: airborne, in use.

| Spectrum | Class | State, colour (as recorded) | Sample | 450 | 550 | 650 | 850 | 1650 | 2200 | Solar |
|---|---|---|---|---|---|---|---|---|---|---|
| `ecostress:soil.alfisol.haplustalf.none.all.87p3468.jhu.becknic` | dry.sandy | - | laboratory | 0.082 | 0.140 | 0.205 | 0.314 | 0.461 | 0.416 | 0.265 |
| `ecostress:soil.aridisol.camborthid.none.all.89p1772.jhu.becknic` | dry.sandy | - | laboratory | 0.122 | 0.243 | 0.339 | 0.411 | 0.558 | 0.506 | 0.351 |
| `ecostress:soil.aridisol.torripsamment.none.all.90p0142.jhu.becknic` | dry.sandy | - | laboratory | 0.056 | 0.118 | 0.188 | 0.298 | 0.457 | 0.411 | 0.249 |
| `ecostress:soil.alfisol.haplustalf.none.all.87p3665.jhu.becknic` | dry.sandy_loam | - | laboratory | 0.080 | 0.165 | 0.275 | 0.360 | 0.455 | 0.427 | 0.295 |
| `ecostress:soil.alfisol.haplustalf.none.all.87p3671.jhu.becknic` | dry.sandy_loam | - | laboratory | 0.100 | 0.160 | 0.232 | 0.335 | 0.477 | 0.422 | 0.287 |
| `ecostress:soil.alfisol.paleustalf.none.all.87p1087.jhu.becknic` | dry.sandy_loam | - | laboratory | 0.146 | 0.199 | 0.268 | 0.357 | 0.484 | 0.443 | 0.315 |
| `ecostress:soil.alfisol.paleustalf.none.all.87p473.jhu.becknic` | dry.sandy_loam | - | laboratory | 0.092 | 0.145 | 0.269 | 0.360 | 0.520 | 0.481 | 0.310 |
| `ecostress:soil.aridisol.haplargid.none.all.89p1793.jhu.becknic` | dry.sandy_loam | - | laboratory | 0.081 | 0.187 | 0.287 | 0.358 | 0.466 | 0.402 | 0.297 |
| `ecostress:soil.inceptisol.xerumbrept.none.all.87p325.jhu.becknic` | dry.sandy_loam | - | laboratory | 0.053 | 0.097 | 0.148 | 0.225 | 0.342 | 0.321 | 0.191 |
| `ecostress:soil.aridisol.calciorthid.none.all.79p1536.jhu.becknic` | dry.loam | - | laboratory | 0.074 | 0.178 | 0.283 | 0.348 | 0.458 | 0.440 | 0.290 |
| `ecostress:soil.inceptisol.plaggept.none.all.85p3707.jhu.becknic` | dry.loam | - | laboratory | 0.081 | 0.152 | 0.225 | 0.367 | 0.530 | 0.494 | 0.302 |
| `ecostress:soil.mollisol.argiustoll.none.all.90p128s.jhu.becknic` | dry.loam | - | laboratory | 0.103 | 0.159 | 0.219 | 0.328 | 0.496 | 0.446 | 0.284 |
| `ecostress:soil.mollisol.haplustall.none.all.85p4569.jhu.becknic` | dry.loam | - | laboratory | 0.066 | 0.121 | 0.177 | 0.298 | 0.459 | 0.415 | 0.247 |
| `ecostress:rock.igneous.felsic.solid.all.granite_h1.jhu.becknic` | rock.granite | - | laboratory | 0.154 | 0.170 | 0.164 | 0.160 | 0.149 | 0.139 | 0.158 |
| `ecostress:rock.igneous.felsic.solid.all.granite_h2.jhu.becknic` | rock.granite | - | laboratory | 0.147 | 0.188 | 0.247 | 0.266 | 0.251 | 0.216 | 0.232 |
| `ecostress:rock.igneous.felsic.solid.all.granite_h3.jhu.becknic` | rock.granite | - | laboratory | 0.192 | 0.214 | 0.223 | 0.226 | 0.186 | 0.163 | 0.208 |
| `ecostress:rock.igneous.felsic.solid.all.granite_h5.jhu.becknic` | rock.granite | - | laboratory | 0.237 | 0.276 | 0.323 | 0.319 | 0.269 | 0.215 | 0.290 |
| `ecostress:rock.igneous.felsic.solid.vswir.ward10.jpl.perkin` | rock.granite | - | laboratory | 0.328 | 0.357 | 0.367 | 0.379 | 0.368 | 0.362 | 0.361 |
| `ecostress:rock.igneous.felsic.solid.vswir.ward12.jpl.perkin` | rock.granite | - | laboratory | 0.253 | 0.270 | 0.280 | 0.287 | 0.308 | 0.244 | 0.275 |
| `ecostress:rock.igneous.felsic.solid.vswir.ward13.jpl.perkin` | rock.granite | - | laboratory | 0.184 | 0.201 | 0.201 | 0.228 | 0.370 | 0.345 | 0.239 |
| `ecostress:rock.igneous.felsic.solid.vswir.ward14.jpl.perkin` | rock.granite | - | laboratory | 0.232 | 0.260 | 0.272 | 0.314 | 0.412 | 0.439 | 0.301 |
| `slum:G001_sw` | rock.granite | New, rough, White/black | laboratory | 0.403 | 0.460 | 0.492 | 0.515 | 0.503 | 0.483 | 0.482 |
| `slum:G005_sw` | rock.granite | New, Red/black | laboratory | 0.135 | 0.183 | 0.229 | 0.260 | 0.276 | 0.255 | 0.225 |
| `ecostress:rock.sedimentary.limestone.solid.all.ro337.usgs.perknic` | rock.limestone | - | laboratory | 0.254 | 0.285 | 0.326 | 0.411 | 0.561 | 0.523 | 0.381 |
| `ecostress:rock.sedimentary.limestone.solid.all.ro350b.usgs.perknic` | rock.limestone | - | laboratory | 0.368 | 0.378 | 0.382 | 0.394 | 0.376 | 0.309 | 0.380 |
| `ecostress:rock.sedimentary.limestone.solid.all.ro353.usgs.perknic` | rock.limestone | - | laboratory | 0.432 | 0.477 | 0.501 | 0.513 | 0.516 | 0.427 | 0.487 |
| `ecostress:rock.sedimentary.limestone.solid.all.ro354.usgs.perknic` | rock.limestone | - | laboratory | 0.591 | 0.630 | 0.644 | 0.656 | 0.659 | 0.536 | 0.633 |
| `ecostress:rock.sedimentary.limestone.solid.all.ro359.usgs.perknic` | rock.limestone | - | laboratory | 0.589 | 0.640 | 0.663 | 0.708 | 0.665 | 0.546 | 0.651 |
| `ecostress:rock.sedimentary.limestone.solid.all.ro360.usgs.perknic` | rock.limestone | - | laboratory | 0.503 | 0.521 | 0.520 | 0.537 | 0.511 | 0.417 | 0.517 |
| `ecostress:rock.sedimentary.limestone.solid.all.ro363.usgs.perknic` | rock.limestone | - | laboratory | 0.595 | 0.603 | 0.606 | 0.613 | 0.602 | 0.473 | 0.599 |
| `ecostress:rock.sedimentary.limestone.solid.all.ro367.usgs.perknic` | rock.limestone | - | laboratory | 0.491 | 0.544 | 0.558 | 0.585 | 0.580 | 0.428 | 0.549 |
| `ecostress:rock.sedimentary.limestone.solid.vswir.ward66.jpl.perkin` | rock.limestone | - | laboratory | 0.197 | 0.260 | 0.304 | 0.358 | 0.496 | 0.445 | 0.330 |
| `ecostress:rock.sedimentary.limestone.solid.vswir.ward69.jpl.perkin` | rock.limestone | - | laboratory | 0.092 | 0.104 | 0.113 | 0.127 | 0.150 | 0.146 | 0.120 |
| `ecostress:rock.sedimentary.limestone.solid.vswir.ward70.jpl.perkin` | rock.limestone | - | laboratory | 0.102 | 0.116 | 0.129 | 0.152 | 0.209 | 0.197 | 0.148 |
| `ecostress:rock.sedimentary.limestone.solid.vswir.ward71.jpl.perkin` | rock.limestone | - | laboratory | 0.132 | 0.147 | 0.161 | 0.186 | 0.233 | 0.207 | 0.175 |
| `ecostress:rock.sedimentary.limestone.solid.vswir.ward72.jpl.perkin` | rock.limestone | - | laboratory | 0.291 | 0.366 | 0.433 | 0.538 | 0.717 | 0.673 | 0.492 |
| `slum:S004_sw` | rock.limestone | Weathered, Beige | laboratory | 0.439 | 0.596 | 0.693 | 0.780 | 0.872 | 0.771 | 0.699 |
| `slum:A001_sw` | asphalt_aged | Weathered, Black/grey | laboratory | 0.151 | 0.196 | 0.219 | 0.240 | 0.259 | 0.251 | 0.219 |
| `slum:A002_sw` | asphalt_aged | Weathered, Black/grey | laboratory | 0.146 | 0.176 | 0.189 | 0.197 | 0.201 | 0.178 | 0.183 |
| `slum:A003_sw` | asphalt_aged | Weathered, Black/grey | laboratory | 0.135 | 0.180 | 0.210 | 0.229 | 0.258 | 0.251 | 0.210 |
| `slum:A004_sw` | asphalt_aged | Weathered, Black/grey | laboratory | 0.124 | 0.161 | 0.183 | 0.203 | 0.245 | 0.234 | 0.188 |
| `slum:A005_sw` | asphalt_aged | Weathered, Black/grey | laboratory | 0.128 | 0.168 | 0.194 | 0.215 | 0.238 | 0.225 | 0.195 |
| `slum:A006_sw` | asphalt_aged | Weathered, Black/grey | laboratory | 0.083 | 0.102 | 0.120 | 0.132 | 0.156 | 0.157 | 0.122 |
| `slum:A008_sw` | asphalt_aged | Weathered, Black | laboratory | 0.111 | 0.125 | 0.134 | 0.140 | 0.148 | 0.156 | 0.134 |
| `slum:A009_sw` | asphalt_aged | Weathered, Black | laboratory | 0.064 | 0.072 | 0.078 | 0.088 | 0.109 | 0.106 | 0.085 |
| `slum:A010_sw` | asphalt_aged | Weathered, Black | laboratory | 0.072 | 0.084 | 0.096 | 0.109 | 0.129 | 0.122 | 0.101 |
| `usgs_splib07:splib07a_Asphalt_GDS376_Blck_Road_old_ASDFRa_AREF` | asphalt_aged | old, black | laboratory | 0.069 | 0.086 | 0.103 | 0.126 | 0.199 | 0.208 | 0.121 |
| `ecostress:manmade.concrete.constructionconcrete.solid.all.0598uuucnc.jhu.becknic` | concrete | weathered, light grey | laboratory | 0.189 | 0.254 | 0.299 | 0.316 | 0.395 | 0.382 | 0.297 |
| `slum:C002_sw` | concrete | New, Grey/white | laboratory | 0.138 | 0.185 | 0.216 | 0.224 | 0.272 | 0.237 | 0.209 |
| `slum:C004_sw` | concrete | Weathered, Grey | laboratory | 0.315 | 0.371 | 0.390 | 0.394 | 0.393 | 0.359 | 0.375 |
| `slum:C006_sw` | concrete | Weathered, White | laboratory | 0.290 | 0.376 | 0.434 | 0.471 | 0.518 | 0.435 | 0.428 |
| `slum:C008_sw` | concrete | Weathered/rough, Grey | laboratory | 0.168 | 0.212 | 0.229 | 0.269 | 0.365 | 0.375 | 0.254 |
| `usgs_splib07:splib07a_Concrete_GDS375_Lt_Gry_Road_ASDFRa_AREF` | concrete | light grey | laboratory | 0.224 | 0.286 | 0.314 | 0.313 | 0.341 | 0.335 | 0.297 |
| `slum:B001_sw` | concrete_paver | New, Yellow | laboratory | 0.149 | 0.291 | 0.333 | 0.336 | 0.381 | 0.326 | 0.303 |
| `slum:B003_sw` | concrete_paver | New, Black | laboratory | 0.065 | 0.068 | 0.075 | 0.103 | 0.135 | 0.137 | 0.095 |
| `slum:B005_sw` | concrete_paver | Weathered, Red | laboratory | 0.097 | 0.119 | 0.196 | 0.192 | 0.226 | 0.222 | 0.174 |
| `slum:B007_sw` | concrete_paver | New, Light red | laboratory | 0.134 | 0.177 | 0.260 | 0.267 | 0.232 | 0.213 | 0.225 |
| `usgs_splib07:splib07a_Brick_GDS347_Paving_Tan_ASDFRa_AREF` | brick_paver | tan | laboratory | 0.061 | 0.101 | 0.166 | 0.168 | 0.183 | 0.172 | 0.144 |
| `usgs_splib07:splib07a_Brick_GDS348_Pave_DkBrwngrey_ASDFRa_AREF` | brick_paver | dark brown-grey | laboratory | 0.093 | 0.107 | 0.133 | 0.139 | 0.097 | 0.088 | 0.117 |
| `usgs_splib07:splib07a_Brick_GDS349_Paving_Red_ASDFRa_AREF` | brick_paver | red | laboratory | 0.056 | 0.071 | 0.171 | 0.174 | 0.199 | 0.172 | 0.148 |
| `usgs_splib07:splib07a_Brick_GDS355_Paving_Dk_Gry_ASDFRa_AREF` | brick_paver | dark grey | laboratory | 0.069 | 0.074 | 0.079 | 0.084 | 0.062 | 0.059 | 0.074 |
| `ecostress:manmade.roofingmaterial.tile.solid.all.0484uuupot.jhu.becknic` | clay_tile | weathered, red | laboratory | 0.088 | 0.111 | 0.141 | 0.163 | 0.183 | 0.176 | 0.145 |
| `slum:R002_sw` | clay_tile | New, Brown | laboratory | 0.062 | 0.083 | 0.114 | 0.201 | 0.506 | 0.549 | 0.215 |
| `slum:R004_sw` | clay_tile | New, Burnt red | laboratory | 0.069 | 0.093 | 0.186 | 0.276 | 0.469 | 0.529 | 0.255 |
| `slum:R007_sw` | clay_tile | New, Black | laboratory | 0.075 | 0.074 | 0.078 | 0.119 | 0.490 | 0.618 | 0.180 |
| `slum:R010_sw` | clay_tile | Weathered, Red | laboratory | 0.078 | 0.109 | 0.165 | 0.221 | 0.333 | 0.373 | 0.200 |
| `slum:R012_sw` | clay_tile | Weathered, Red | laboratory | 0.069 | 0.085 | 0.117 | 0.137 | 0.210 | 0.205 | 0.134 |
| `slum:R013_sw` | clay_tile | Weathered, Red | laboratory | 0.060 | 0.071 | 0.104 | 0.126 | 0.212 | 0.230 | 0.125 |
| `slum:R006_sw` | concrete_tile | New, Slate grey | laboratory | 0.108 | 0.120 | 0.129 | 0.147 | 0.104 | 0.101 | 0.124 |
| `slum:R008_sw` | concrete_tile | New, Rustic red | laboratory | 0.103 | 0.124 | 0.301 | 0.326 | 0.363 | 0.321 | 0.271 |
| `slum:R009_sw` | concrete_tile | New/rough, Autumn red | laboratory | 0.051 | 0.080 | 0.160 | 0.230 | 0.355 | 0.319 | 0.196 |
| `slum:A007_sw` | asphalt_shingle | New, Grey | laboratory | 0.065 | 0.067 | 0.071 | 0.074 | 0.063 | 0.058 | 0.069 |
| `usgs_splib07:splib07a_Asphalt_Shingle_GDS366_Tan_ASDFRa_AREF` | asphalt_shingle | tan | laboratory | 0.063 | 0.099 | 0.145 | 0.138 | 0.126 | 0.120 | 0.118 |
| `usgs_splib07:splib07a_Asphalt_Shingle_GDS367_DkGry_ASDFRa_AREF` | asphalt_shingle | dark grey | laboratory | 0.093 | 0.101 | 0.100 | 0.101 | 0.085 | 0.075 | 0.096 |
| `usgs_splib07:splib07a_Asphalt_Shingle_GDS368_Lgray_ASDFRa_AREF` | asphalt_shingle | light grey | laboratory | 0.189 | 0.206 | 0.201 | 0.199 | 0.158 | 0.129 | 0.189 |
| `usgs_splib07:splib07a_Roofing_Felt_GDS377_Black_ASDFRa_AREF` | bitumen_membrane | black | laboratory | 0.038 | 0.039 | 0.042 | 0.052 | 0.125 | 0.135 | 0.059 |
| `usgs_splib07:splib07a_Tar_Paper_GDS285A_New_Blk_ASDFRa_AREF` | bitumen_membrane | new, black | laboratory | 0.037 | 0.037 | 0.038 | 0.042 | 0.083 | 0.092 | 0.047 |
| `usgs_splib07:splib07a_Tar_Paper_GDS285B_Weath_Blk_ASDFRa_AREF` | bitumen_membrane | weathered, black | laboratory | 0.041 | 0.048 | 0.056 | 0.079 | 0.201 | 0.188 | 0.086 |
| `slum:Z003_sw` | metal.painted | New, Dark green | laboratory | 0.043 | 0.088 | 0.077 | 0.106 | 0.221 | 0.178 | 0.110 |
| `slum:Z005_sw` | metal.painted | New, Slate grey | laboratory | 0.139 | 0.122 | 0.106 | 0.102 | 0.186 | 0.128 | 0.125 |
| `usgs_splib07:splib07a_Painted_Aluminum_GDS333_LgGr_ASDFRa_AREF` | metal.painted | light grey | laboratory | 0.465 | 0.524 | 0.516 | 0.458 | 0.299 | 0.286 | 0.439 |
