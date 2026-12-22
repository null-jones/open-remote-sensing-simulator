# Showcase scenes (WP-2.13f)

Six large scenes, each a generator with a seed and a few numbers, run with several sensors.
The best pictures go to the README and the site (WP-2.13g).

## Rules for every scene

- Written by a recipe (`orss scene new ...`), never by hand. The same seed gives the same bytes.
- Placed by rules that read as real: lanes and clearances, gaps in rows, mixed colours and
  models, no overlaps (tested), wear that varies over the site.
- Library models, no stand-in boxes for things that the library has. No company names, logos,
  lettering or national marks. Military content only as generic classes without markings.
- Judged against aerial photographs seen on public web pages (none saved), then by the
  orchestrator. A picture that only an expert would forgive does not ship.

## The six scenes

"Placed" counts every copy; "stored" is what the instanced tracer holds (each mesh once, one
per copy; limit 20 million). Object limit on main: 5,000 (large-scenes work raises it).

| # | Scene | Ground size | Objects | Triangles placed / stored | On main today |
|---|---|---|---|---|---|
| 1 | Container terminal with quay | 360 x 240 m | about 2,800 | 100 M / under 1 M | **yes**, ship missing |
| 2 | Airfield apron and hangars | 420 x 300 m | about 250 | 5 M / 1 M | no: no aircraft |
| 3 | Town quarter from map-like streets on hills | 500 x 500 m | about 3,000 | 300 M / 5 M | no |
| 4 | Industrial site | 320 x 240 m | about 900 | 20 M / 2 M | partly |
| 5 | Farmland, village, forest edge | 800 x 600 m | about 5,000 (more with 1.17) | 1,000 M / 3 M | no |
| 6 | Large shopping car park | 220 x 170 m | about 1,400 | 15 M / 2 M | partly (400 bays) |

Counts and triangles are planning figures, not measurements.

### 1. Container terminal

Quay along one side with water, mobile harbour cranes, yard blocks of stacked 20 ft and 40 ft
containers (1 to 5 high, gaps, weathered mix of paint colours), driving lanes, portal crane,
trucks queueing at a gate, fork-lifts in the depot corner, lamp masts, fence, office cabins,
a warehouse, a staff car park.

- Have: `iso_container_20ft`, `iso_container_40ft`, `harbour_crane_mobile`,
  `portal_crane_yard`, `forklift_counterbalance`, trucks, vans, cars, `street_lamp_two_arm`,
  `fence_chainlink_*`, `road_barrier_concrete`, `office_cabin_portable`, warehouses, boats.
- Missing: a container ship, terminal tractors with chassis, a reach stacker, quay gantry
  cranes. Without a ship the quay holds only small craft.
- Needs: nothing for the first version; 1.13h (warehouse doors and windows), 1.15d (gloss).

### 2. Airfield apron

Concrete apron with joints, stains and taxi lines; hangars; parked light aircraft and a few
airliners at stands; catering trucks, service vehicles, ground equipment; fence and lamps.

- Have: `hangar_open_industrial`, `truck_airport_catering`, service trucks, vans, fences.
- Missing: every aircraft, tugs, stairs, fuel bowsers, ground power units.
- Needs: aircraft models (owner's approval), 1.13h, 1.15d.

### 3. Town quarter

Streets from the OpenStreetMap builder (or a made-up extract of the same form), buildings with
roofs, gardens, parked cars, street furniture and trees, on real terrain.

- Have: 24 buildings, vehicles, `bench_street`, bins, signs, `utility_pole_wood_transformer`,
  two broadleaf trees and shrubs.
- Missing: more European houses and roofs, a church or hall, garden sheds.
- Needs: 2.10b, 1.13h, 1.13j, 1.13m; terrain is on main.

### 4. Industrial site

Halls, tank farm with pipe racks, transformers and pylons, stockpiles, yards with pallets and
containers, lorries at loading bays, rough verges.

- Have: factory and warehouse halls, `storage_tank_flat_roof`, `gas_holder_framed`,
  `water_tower_steel`, `electricity_pylon_hv`, `transformer_oil_distribution`,
  `radio_tower_lattice`, `tower_crane_rail`, pallets, containers, vehicles.
- Missing: pipe racks, silos, chimneys, stockpiles, lorry trailers.
- Needs: 1.13h (the halls are blank without it), 1.13j (yards).

### 5. Farmland, village and forest edge

Fields of several crops and stages with tramlines, hedges, a village of a few dozen houses,
a forest edge with real crowns, farm yards.

- Have: farmhouse, bungalows, two-storey and stilt houses, Quonset hut, three trees, shrubs,
  grass tufts, caravans.
- Missing: crops as ground types or meshes, barns, silos, tractors and implements, round
  bales, more tree species. Candidate: tractor MTZ-80 below.
- Needs: 1.13j, 1.13m, 2.10b (hedges and lanes), 1.17 for the full size.

### 6. Shopping car park

Several hundred to a thousand cars with a big-box store, trolley shelters, islands, lamps,
loading yard behind the store. Extends the `car_park` recipe's layouts.

- Have: about 40 vehicle models, lamps, trees, bins, planters, bicycle stands, halls.
- Missing: a retail store with entrance and roof plant, trolleys and shelters.
- Needs: 1.13h, 1.13j, 1.15d.

## Sensors, pixels and what a run costs

| Sensor | Pixel | Suits | State |
|---|---|---|---|
| 5 band drone camera (`examples/sensors/uav_multispectral.yaml`) | 5 to 10 cm | 1, 2, 6: crops and hero views | on main |
| 10 nm spectrometer (`generic_vnir_swir_10nm`) | 0.5 to 2 m | all: whole scene in one frame | on main |
| Sentinel-2A (`sentinel2a_msi`) | 10 m | 5, 3 (too coarse to see objects in 1, 6) | on main |
| Dragonette, WorldView Legion, Safran presets | from their documents | all; Legion class for 1, 2, 6 | wp/2.13e-sensors |

`estimate_run` for one clear-sky frame at 64 samples, radiance and class mask, on a flat
scene without meshes (large meshes add memory; vegetation adds time):

| Frame | Sensor | Time, low to high | Memory at most | Scratch disk |
|---|---|---|---|---|
| 1280 x 960 | drone, 5 bands | 2.5 to 11 min | 2.8 GB | 6 GB |
| 3840 x 2560 | drone, 5 bands | 19 to 83 min | 3.2 GB | 44 GB |
| 400 x 300 | 5 nm, 421 bands | 0.5 to 2.4 min | 2.7 GB | 3 GB |
| 640 x 640 | 5 nm, 421 bands | 1.6 to 7 min | 2.8 GB | 9 GB |
| 256 x 256 | Sentinel-2A or 10 nm | under 2 min | 2.7 GB | 1 GB |

So hero pictures are drone frames up to about 1280 x 960, or a grid of them; a whole scene at
8 cm in one frame is not practical. Each scene's figures are replaced by measured ones when it
is run.

## Models that would help (none downloaded; the owner approves)

Sizes are the GLB archive Sketchfab lists. All are offered as CC BY 4.0. Listing is not
clearance: origin and textures must be checked before approval.

| For | Model | Size | Check first |
|---|---|---|---|
| 1 | [Container Ship](https://sketchfab.com/3d-models/none-aaa41cca946b4a08bc08cf692b7757be), RM02, 189 k faces | 36 MB | no length stated; lettering on hull and boxes |
| 2 | [Cessna 172SP](https://sketchfab.com/3d-models/none-c9cadc2f026946da8cf9715a683739e9), NLM, 187 k | 29 MB | registration lettering; promotional uploader |
| 2 | [Boeing 777-300ER](https://sketchfab.com/3d-models/none-322e7961d2024bba834887878d2d49a2), hakai315, 2.2 M | 68 MB | page credits another person as the modeller: likely a re-upload, do not use until cleared |
| 2 | [Cessna 421](https://sketchfab.com/3d-models/none-3d933b6fd5b447dfbc65d05228bbe902), helijah, 35 k | 4 MB | this author also models for a GPL flight simulator: origin must be cleared |
| 5 | [MTZ-80 tractor](https://sketchfab.com/3d-models/none-6c1da5c5d3aa424cb5ac35d4833af047), Vebis_V_stolb_GT, 11 k | 2 MB | low detail for drone pixels; brand marks |

No usable reach stacker, terminal tractor or quay gantry crane turned up in a short search.
Aircraft are the largest gap: without a cleared source, scene 2 waits, or gets generic
airliners built from published dimensions in the asset repository.

## Order

1. Scene 1 now (`container_terminal` recipe).
2. Scene 6 when 1.13h and 1.13j are on main, then 4.
3. Scenes 3 and 5 after 2.10b and 1.13m; scene 2 when aircraft exist.
