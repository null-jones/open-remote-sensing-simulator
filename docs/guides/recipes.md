# Recipes: a car park, a lawn or a pool from a few numbers

`orss.scene.recipes.car_park`, `lawn` and `pool` ([water over sand](water.md)) write an ordinary scene document: the same thing a
person would write by hand, to be read and edited afterwards. The same seed and parameters give
the same bytes.

![A street seen at a slant in evening sun: parked cars in bays and a row of houses with pitched roofs, porches and paths](../images/car-park-street.webp)

*The car park recipe's `roadside` layout, simulated: 7 cm pixels ([credits](../images/CREDITS.md)).*

The recipes place real 3D models, from the [published set](#published-models) that ORSS knows of.
With `ORSS_PUBLISHED_MODELS=off` everything on this page works with simple shapes instead: cars are
boxes and trees are spheres.

```bash
orss scene new car-park --bays 60 --condition 0.6 --seed 3 --out car_park.yaml
orss scene new lawn --width-m 30 --depth-m 22 --set bare_soil=0.15 --project demo --name turf
orss scene new pool --out pool.yaml
```

The MCP tool `new_scene` does the same ([MCP server](mcp.md)). From Python:
`orss.services.recipes.recipe_document("car_park", {...})`.

`condition` runs from 0 (new: paint whole, no cracks, stains, dirt or worn ground) to 1
(neglected). Single effects can be set with `--set NAME=VALUE`; a wrong name is answered with
the list. The curves and where each number comes from are in the docstrings of the two modules;
amounts with no published source are marked "chosen".

`--spectra natural` (the default) binds soil and vegetation to measured material classes of the
pack and draws the rest by hand; materials whose id starts with `illustrative_` are not
measurements. `measured` uses measured asphalt and concrete too; `illustrative` uses none.

**Car paint.** With `car_paint: coated` the body paint of vehicles shines under a clear coat ([coated paint](specs.md#coated-paint)): the materials end in `_coated`. Trim, containers, hulls and roofs stay matt. It is off by default, and the documents are then as before. The coat's 0.04 is that of a clear resin; its roughness 0.03 is a choice.

**Glossy.** By default everything is matte. With `glossy: true` the recipes use physical glass for windows and car glass ([glass and bare metal](specs.md#glass-and-bare-metal)); a role you name in `classes` keeps your choice.

| Role | Becomes | Roughness (GGX alpha) | Where the roughness comes from |
|---|---|---|---|
| Building windows | clear glass, 4 mm | 0.01 | Float glass is flat to about 1 mrad (Sandia report CSP-1598 on solar-mirror glass, seen only in a search summary). 0.01 is the smallest rough value, rougher than that: a choice |
| Windscreens | clear glass, 5 mm | 0.01 | As above |
| Car side windows | green glass, 4 mm | 0.01 | As above |

The roughness 0.01 is a choice, probably rougher than flat window glass, so a flat window larger than a pixel glints several times too dim, over a wider range of angles; in a scene document `roughness` can be set. The thicknesses and the green tint are assumptions. Metal roofs, lamp posts, guard rails and other galvanised or painted metal keep their spectra: their oxide and carbonate layer or paint scatters light diffusely, which a bare metal does not.

**What glossy costs**, measured on a car park at 10 cm (360 × 360 pixels, 64 samples per pixel, Python tracer):

- CPU time: about 5 % more (from −3 to +9 % over five pairs of runs on a busy machine).
- Noise: the root-mean-square sampling noise of sunlit pixels at 560 nm rises from 0.9 % to 1.2 % of radiance, from isolated bright specks that glass throws on the ground. The median (0.35 %) does not change.

The hand-drawn spectra of green vegetation (`grass_lush`, `grass_thin`, `needles`, `weeds`,
`leaves`) now have the red absorption and the red edge; before, red came out brighter than green
and conifers and weeds looked brown. Images and documents of recipes with conifers or weeds, and
of any recipe with `spectra="illustrative"`, differ from earlier versions. They are drawn after
green samples of the USGS Spectral Library Version 7 and are still not measurements.

The leaves and needles of modelled trees and shrubs are measured (`natural` and `measured`): each
plant takes, by the run's seed, one of six broadleaf or six conifer spectra of the pack (CABO
2018-2019; reflectance and transmittance of the same leaf; *Betula papyrifera*, *Acer rubrum*,
*Populus tremuloides*; *Abies balsamea*, *Picea abies*). Needle values are per needle area as
published and go unconverted on the models' needle-shaped triangles. There is no Scots pine.

A mobile home's roof and walls are one of a few measured light or neutral paints and plastics;
dark green has a 1 in 20 share.

In the car park layouts other than `rows`, a broadleaf tree is four times as likely as a conifer,
and the ground under a crown in the grass has shaded grass, a little bare soil and single dead leaves,
densest at the trunk and gone before the edge of the crown.

## Real vehicles and plants

The asset library's repository (Open Remote Sensing Assets) is not public yet; its models are
published as a release of this one ([below](#published-models)), and the recipes use them by
default. With `ORSS_PUBLISHED_MODELS=off` and no library of your own they place simple shapes:
boxes for cars and spheres for trees.

With an asset library (the `assets` directory of Open Remote Sensing Assets, its third-party
files fetched) the recipes place real models instead of boxes and balls:

```bash
export ORSS_ASSET_LIBRARY=/path/to/open-remote-sensing-assets/assets   # or --assets DIR
orss scene new car-park --bays 40 --set pixel_m=0.1 --out site/car_park.yaml
```

* Several libraries can be used at once, for example private ones of your own:
  `ORSS_ASSET_LIBRARY` takes several folders joined by `:` (`;` on Windows), and `--assets` may
  be repeated. Two folders that give one id to **different** models are refused, with both
  places named; the same model twice (same manifest and `ATTRIBUTION.md`) is one model.
  Against a published model of the same id, yours wins.
* A library of yours may hold further category folders, and a `library.yaml` at its top says
  what the recipes may use each for. Without the file those folders are not read.

  ```yaml
  schema_version: 1
  categories:
    army_vehicles: {role: parked_vehicle, kind: truck}
    shelters: {role: building}                  # beside a car park; kind: house for streets
    bushes: {role: plant, kind: shrub}          # tree, conifer or shrub
    floodlights: {role: street_object, kind: street_lamp}   # street_lamp or bench
  ```

  A parked vehicle's `kind` is one of hatchback, saloon, estate, suv, mpv, van, pickup, coupe
  and truck: it is parked as often as that kind is (a truck rarely), it must fit a bay, and a
  dataset can hold it out. Adding a mark changes what a seed draws from that library.
* Published models that are not on this computer are fetched by the web app's `POST
  /models/fetch`, by the MCP tool `fetch_models`, or on the command line:
  `orss data get models --scene site/car_park.yaml`, or `orss data get models ID...`.
  `orss dataset plan` names the ones a dataset needs, and `dataset build` refuses to start
  without them.
* A scene names a mesh by a path beside itself, so the files used are copied to
  `assets/<category>/<id>.<tag>/` next to the document (`documents/scenes/assets/` in a
  project), once each, checked against the manifest's SHA-256, with each asset's `asset.yaml`
  and `ATTRIBUTION.md`. The tag is a hash of those two, so an updated asset lies beside the
  older copy. A file that is there and differs is not overwritten, no link is followed, each
  file appears whole or not at all, and nothing is copied for a save that is refused.
  `--assets` or `ORSS_ASSET_LIBRARY` is the only way to name a library; the MCP server reads
  its own environment, and a document that is only returned (no project) has the simple shapes.
* A library is refused, with the asset and the field named, if a manifest cannot be read, has
  no `ATTRIBUTION.md`, or states a licence other than CC0, public domain (CC-PDDC, CC-PDM) or
  CC BY 3.0 or 4.0. A model without an
  author is accepted only if it is the asset repository's own (`kind: generated`, no
  `source_url`).
* Each slot takes the material of the class in the manifest; slots that allow any car paint get
  the car's colour. The document's `references` name every asset with author and licence, and a
  run carries the credits on (see `docs/guides/running.md`).
* `pixel_m` is the ground pixel the scene is meant for. It chooses the level of detail of
  vehicles and other models (L1 up to 0.15 m, else L0); plants are always L1, because their L0
  covers more ground at every pixel size (on a grove, 6 % more tree pixels and 2 to 4 % more
  shadow). An asset is used down to 0.75 of its `finest_pixel_m`, which is a judgement and no
  cliff; the description names those used below it. Finer than that it is left out.
  With `maps` on, a building that gives `finest_pixel_maps_m` is judged by that instead,
  unless `map_max_side` scales its maps down.
* Every footprint stays within its bay's width; long vehicles may stick up to 0.7 m into the
  aisle. Models that cannot are not parked (on the 2.4 m `uk` bay that leaves out the widest
  vans, whose width includes the mirrors). Kinds
  are mixed differently for `uk` and `us`; the shares are chosen, and no model is expected to be
  more than a fifth of the cars when five or more qualify. Where the models that qualify cannot
  give the stated mix, the description says what the mix is instead. Paint colours follow the Axalta
  Global Automotive Color Popularity Report 2025 (see `car_park._PAINTS`).
* Island crowns and lamp heads are set toward the aisle so that they do not reach over parked
  cars, and island trees are scaled to fit; an island with a lamp has shrubs only where they
  clear it.
* The manifests' surface detail maps are written into the scene's `details`, one set for each
  model, and the objects name it (`detail: <model>`). `detail: none` on an object, or
  `details: none` for the scene, draws without them; `maps=false` writes none, and
  `map_max_side=N` scales them down (the renderer takes 268 million map pixels in a scene).
  Leaf slots are never mapped. Map files that a user fetches separately and that are not there
  are refused, by name and with what to run; `maps=false` draws without them.
* A library building's roof slot without a map is drawn procedurally (`recipes/_roofs.py`):
  a bitumen membrane with faint roll seams along the longest side, few end laps, ponding, silt
  and three to five repairs; a metal-sheet roof with ribs down the slope, sheet ends, sheets of
  slightly different brightness, streaks and rust at the eaves. Parapets, cornices and narrow
  strips stay plain. The patterns move a roof's mean reflectance a little: a membrane roof is
  1 to 2 % darker than its spectrum (up to 5 % on a small one), a metal roof within 2 % of it
  (measured on three sizes, six seeds each). With measured spectra the seams, ponds and dark
  patches of a membrane are the roof's own spectrum made darker, silt is measured soil laid
  thinly, and an old repair is the roof a little darker.
* Of the layouts other than `rows`, only `roadside` places library buildings (its houses),
  with their maps.
* A car park gets a library building beside it that fits (chosen by the seed), or the one named
  by `building=<id>`; `building=box` keeps the plain box.

## Published models

ORSS carries the index of the 118 third-party models of the release `models-v1` (their
manifests, credits, sizes and SHA-256 sums, and no model's geometry but the roof triangles of
buildings). The recipes choose from it, together with your own libraries, whether
a model has been fetched or not: **the same seed gives the same scene before and after**, and a
complete local library gives the same scene and the same hashes as before.
`ORSS_PUBLISHED_MODELS=off` (or `false`, `no`; `on`, `true`, `yes`; anything else is refused)
leaves it out: then only your own libraries count, and without one there are simple shapes.

After writing such a scene, `orss scene new` says in one line what is missing and how large,
with the command that gets it (`orss data get models --scene FILE`). The MCP tool `new_scene` and
the HTTP car park example answer with the same as fields (`missing_models`). In the Studio one
button, **Get models**, fetches them; if the site cannot be reached, **Use simple shapes** beside
**Try again** writes the car park example again from the same recipe and seed without published
models, with **Undo**. It is offered only for the example as it was written; a scene that was
changed, or written by `new_scene` or the command line, is written again with
`ORSS_PUBLISHED_MODELS=off`.

A scene drawn with published models that are not here yet can be saved, checked and changed, but
not simulated: the run is refused when it is submitted, with the ids and the size
(`missing_models`). Models fetched by id already are on the computer but not beside the scene:
the refusal says so, and the same command copies them without a download. That holds for the car park example too. A model counts as there only when
its meshes, its manifest, its credit and its maps are all beside the scene. A dataset build is
refused before it writes anything, and stops, rather than leaving chips out, if a model goes
missing while it runs. A fetch reads every file already on the computer and replaces a damaged
one. `orss data get models --scene FILE` does the same as the API, after asking.

* Saving a scene into a project copies the models that are on your computer and says how many
  still have to be fetched. `GET /api/v1/models/needed?project=P&scene=S` lists them with their
  size and licence (and, as `unknown_paths`, mesh files that no fetch can bring); `POST /api/v1/models/fetch` with `{"project": "P", "scene": "S"}` (or
  `{"models": [...]}`) fetches them as a job and copies them beside the scene. Only published
  models are listed, never yours.
* The finer level of a model (L1) is fetched where the scene names it: at a `pixel_m` of 0.15 or
  finer, and for plants at any pixel size.
* Fetched models lie in the data folder, `models/models-v1/<category>/<id>/`, laid out as a
  library. An archive is used only if it has the stated size and SHA-256 and holds exactly the
  listed files; a model appears whole or not at all.
* Where a building's roof has no map, or with `maps: false`, the recipe draws the roof from its
  mesh. The index carries the little it needs of that; two buildings are too large for it
  (`apartment_block_panel_9`, `office_wedge_block`, used only when named), and like maps scaled
  by `map_max_side` they ask you to fetch the model first.

The four calibration targets of our own are in the asset repository only; no recipe uses them,
and a local library that holds them works as before.

Against a model of the same id in a library of yours, yours is drawn; a scene written without
that library still gets the published one. Answers of the HTTP API and the MCP server name no
folder of your computer.

The release is made by `scripts/build_models_release.py LIBRARY --out FOLDER --index-out
src/orss/scene/recipes/models_index.json.gz`, which publishes only the categories it
lists (a new one is added in the script) and refuses a model marked with `publish: false` or a
`DO_NOT_PUBLISH` file, one without author, links, licence (CC0 or CC BY 4.0, with that licence's
link) or credit, with a file its manifest's SHA-256 does not match, or with private data in a
text, a glTF or an image. The same input gives the same
bytes. A published release never changes: a correction is `models-v2`.

## Pictures without the renderer

`orss.scene.recipes.preview.render(spec, (west, south, east, north), pixel_m=0.08)` draws a
quick top-down colour picture from the compiled weights (flat shading, box shadows, no
atmosphere). It is for looking at a layout, not for measurement. For a real picture use
`orss run`.

```python
from orss.scene.recipes import car_park
from orss.scene.recipes.preview import render, save_png
from orss.services.specs.documents import check_text
from orss.services.specs.serialization import dump_yaml

spec = check_text(dump_yaml(car_park(bays=60, seed=3)), kind="scene").spec
for pixel_m, name in ((0.05, "fine.png"), (0.3, "coarse.png")):
    save_png(render(spec, (-30.0, -25.0, 30.0, 25.0), pixel_m=pixel_m, supersample=2), name)
```

## Grass

The lawn's turf and the grass of a car park are **open ground**
(`orss.scene.recipes.ground.open_ground`, [design](../development/design/open-ground.md)): one
`ramp` from green grass through thin and dry grass to bare soil, with single green leaves over it.

* The spectra come as a **matched set** (lush, thin, two dry, soil) from the starter pack, chosen
  by the seed from three for each kind and season, so that "thin" is never greener than "lush".
  With a material pack that lacks one of them the scene is refused, naming the spectrum.
* `condition` sets how much is thin, dry and bare. For a lawn, up to about 0.3 is a kept one,
  0.5 (the default) a tired one, and 0.8 and more visibly damaged. A meadow and a verge are
  grazed or cut ground and vary more at the same condition. The lawn also takes `season`
  (`spring`, `summer`, `drought`, `autumn`) and `wetness` (0 dry to 1 wet ground).
* The vivid sets are single canopies, greener than turf seen from above: only a spring lawn at
  condition below 0.15 takes them; an otherwise spring lawn takes a summer set.
* The largest patches are a quarter of the lawn's shorter side, so that a small garden has the
  shares that were asked for.
* The mower leaves fine lines about 0.6 m apart along its direction, wider in every second pass,
  and short pale blades of the last cut lie on the turf. The lines wander by a few centimetres,
  differ in width and stop in places.
* A lawn that is used has one broad worn area, its edge ragged and fading: dead grass, and bare
  earth in its middle. A new lawn has none.
* Rough grass (meadow, verge) is mostly light and shade of one hue from 0.15 to 0.8 m, so that
  red and near infrared rise and fall together. Over it lie soft broad bands of straw, soft on
  one side, patches of another mix of species with their own density, streaks and swathes, soft
  tussocks with a shaded side away from a southern sun (flat: tone, not height) and a few pale
  stems.

## The ground round a car park, mowing and spectra

* Outside the lot the grass is broad, soft patches of 5 to 25 m with little contrast at a metre,
  a greener band along kerbs and the building, thinner soil beside the paving and one walked
  strip (`_surroundings.surroundings` draws all but the strip, for any paved site).
* The lawn's `mowing_direction_deg` (0 to 180, anticlockwise from east) sets which way the
  mower ran; by default it ran along the longer side. The passes vary in width and bow a little.
* There is no clover: the material pack has no measured clover spectrum.
* Illustrative asphalt is .071/.063 at 550/450 nm when dark and .173/.152 when aged, among the
  pack's weathered asphalts (.07 to .20 at 550 nm). It stops weathering paler at condition 0.6;
  beyond that cracks, patches and stains carry the age. Footways darken with age.
* The asphalt and concrete spectra and the turf changed, so documents differ from those of
  earlier versions for the same parameters.

## What was measured on aerial photographs

Source: "Luchtfoto: Beeldmateriaal Nederland / PDOK, CC BY 4.0", 8 cm pixels, a few sites of one
region in spring light. These are JPEG display images, not reflectance: the figures are
contrasts within one image (standard deviation over mean of linearised brightness). The recipe
figures come from the documents' weights on flat ground, through the same blur and JPEG. The
photographs are not in the repository. Run `validation/surface_contrast.py` (asphalt) and
`validation/turf_contrast.py` (turf) with the photograph directory to repeat them.

| Open asphalt | 8 cm | 32 cm | 96 cm |
|---|---|---|---|
| Photographs, the two sites used to set the recipe | 0.047 | 0.044 | 0.039 |
| Photographs, two sites held out | 0.057 | 0.054 | 0.049 |
| Photographs, lowest to highest site | 0.044 to 0.070 | 0.041 to 0.068 | 0.034 to 0.064 |
| Recipe, condition 0.1 | 0.048 | 0.045 | 0.037 |
| Recipe, condition 0.3 | 0.047 | 0.043 | 0.036 |
| Recipe, condition 0.5 | 0.051 | 0.046 | 0.037 |
| Recipe, condition 0.9 (unverified) | 0.062 | 0.058 | 0.046 |

Asphalt by distance (root mean square difference of two pixels that far apart, over the mean):

| Open asphalt | 0.1 m | 0.2 m | 0.5 m | 1 m | 2 m |
|---|---|---|---|---|---|
| Photographs, tuning sites | 0.014 | 0.021 | 0.038 | 0.050 | 0.064 |
| Photographs, held-out sites | 0.013 | 0.020 | 0.038 | 0.059 | 0.089 |
| Recipe, condition 0.3 | 0.014 | 0.020 | 0.038 | 0.053 | 0.064 |
| Recipe, condition 0.5 | 0.014 | 0.021 | 0.045 | 0.058 | 0.069 |
| Recipe, condition 0.9 (unverified) | 0.021 | 0.034 | 0.059 | 0.079 | 0.088 |

Turf by distance, green band, the same measure:

| Turf | 0.1 m | 0.2 m | 0.5 m | 1 m | 2 m | 5 m | 10 m |
|---|---|---|---|---|---|---|---|
| Photographs, lowest | 0.041 | 0.061 | 0.083 | 0.091 | 0.095 | 0.099 | 0.116 |
| Photographs, middle | 0.052 | 0.085 | 0.131 | 0.143 | 0.153 | 0.165 | 0.163 |
| Photographs, highest | 0.103 | 0.159 | 0.196 | 0.208 | 0.220 | 0.231 | 0.247 |
| Lawn, condition 0.3 | 0.037 | 0.058 | 0.074 | 0.080 | 0.091 | 0.109 | 0.109 |
| Lawn, condition 0.5 | 0.038 | 0.060 | 0.076 | 0.084 | 0.099 | 0.119 | 0.122 |
| Lawn, condition 0.9 (unverified) | 0.039 | 0.062 | 0.082 | 0.098 | 0.121 | 0.162 | 0.170 |
| Verge, condition 0.3 | 0.074 | 0.129 | 0.215 | 0.222 | 0.217 | 0.226 | 0.230 |
| Verge, condition 0.5 | 0.082 | 0.143 | 0.237 | 0.239 | 0.236 | 0.244 | 0.248 |
| Verge, condition 0.9 (unverified) | 0.092 | 0.161 | 0.271 | 0.267 | 0.264 | 0.272 | 0.273 |

These come from the documents' weights, so they hold no sampling noise; a render at few samples
per pixel adds grain of its own.

By band (standard deviation over mean at 8 cm, 1 m and 4 m pixels; red / green / blue / near
infrared / red over green):

| Turf | 8 cm | 1 m | 4 m |
|---|---|---|---|
| Photograph pitch_1 | .134 / .115 / .138 / .045 / .041 | .093 / .070 / .085 / .020 / .035 | .055 / .038 / .046 / .009 / .023 |
| Photograph lawn_1 | .116 / .078 / .089 / .080 / .064 | .094 / .054 / .058 / .059 / .058 | .065 / .033 / .034 / .046 / .036 |
| Photograph lawn_2 | .201 / .168 / .192 / .137 / .068 | .122 / .092 / .091 / .089 / .062 | .093 / .070 / .070 / .074 / .044 |
| Lawn, condition 0.3 | .103 / .082 / .113 / .078 / .079 | .085 / .060 / .081 / .060 / .061 | .068 / .048 / .063 / .045 / .038 |
| Lawn, condition 0.5 | .127 / .090 / .130 / .084 / .085 | .111 / .073 / .104 / .068 / .074 | .088 / .059 / .081 / .052 / .050 |

At 8 cm, 25 cm, 1 m and 4 m every figure of the lawn at condition 0.1 to 0.8 is within a factor
of 1.5 of that of the nearest photograph, but for blue at 1 m and 4 m at condition 0.8, which is
up to 1.8 times higher. The windows are taken without the broad worn area. The photographs are
display images, so this is indicative.

| Turf, luminance | 8 cm | 32 cm | 96 cm | 2.9 m |
|---|---|---|---|---|
| Photographs, three sites | 0.084 to 0.178 | 0.073 to 0.139 | 0.061 to 0.095 | 0.044 to 0.064 |
| Recipe, condition 0.1 | 0.072 | 0.059 | 0.050 | 0.041 |
| Recipe, condition 0.5 | 0.097 | 0.089 | 0.082 | 0.067 |
| Recipe, condition 0.8 (unverified) | 0.138 | 0.131 | 0.123 | 0.101 |

| Turf, red over green | 8 cm | 32 cm | 96 cm | 2.9 m |
|---|---|---|---|---|
| Photographs, three sites | 0.041 to 0.068 | 0.040 to 0.067 | 0.035 to 0.062 | 0.027 to 0.056 |
| Recipe, condition 0.1 | 0.089 | 0.082 | 0.056 | 0.029 |
| Recipe, condition 0.3 | 0.079 | 0.076 | 0.061 | 0.042 |
| Recipe, condition 0.5 | 0.085 | 0.083 | 0.074 | 0.054 |
| Recipe, condition 0.8 (unverified) | 0.090 | 0.088 | 0.080 | 0.067 |

Turf is measured with the default spectra and without the worn lines people walk, which the
photographed lawns do not have. No photograph shows ground as neglected as condition 0.8 or
more, so nothing checks it. The photographs show car parks mostly as broad, soft changes of tone
with faint thin lines and hardly any sharp cracks. At condition 0.9 the recipe's asphalt varies
more than the photographs' at 10 cm (0.021 against 0.013 to 0.014 by distance); that is kept,
since no photograph shows a lot so neglected.

What the figures hold for, and what they do not:

* **Asphalt:** the tables are for the hand-drawn spectra (the default). With `spectra=measured`
  the tones are measured asphalts graded by brightness, and at 550 nm the contrast is about the
  same (without camera, 10 cm / 30 cm / 1 m at condition 0.5: 0.051 / 0.046 / 0.037 against
  0.051 / 0.046 / 0.036); at 450 and 850 nm it differs by up to a fifth, because measured
  asphalts differ in colour.
* **Near infrared:** the grain of single leaves changes green and red and hardly near infrared,
  but the turf's shade between tufts is one grey factor, the same at every wavelength. At 8 cm the
  contrast at 850 nm is about 0.08 (table above); the colour-infrared photographs show 0.045 to
  0.137. No asphalt figure has been checked outside the visible.

## Car park layouts

`--set layout=NAME` (default `rows`) draws the car park from the seed. `rows` is the straight
layout this page's photograph figures were fitted to. Version 2 of the material
pack also lets a class draw pick another spectrum, in about half of the seeds, without changing
the document or its hash.

Every layout takes its asphalt wear (paving passes, tracks, cracks), its dirt and its grass from
the same functions as `rows`; the photograph figures above were measured for `rows` only. The
scene checker bounds what a surface may cost to evaluate. A layout close to that bound (in
practice one of several hundred bays) gives up, in this order and only as far as needed: every
second paving strip, the weeds on the footways, the greener band beside paving, the grime on the
footways, and last the dark paving bands, without which the asphalt's contrast at 96 cm falls
from 0.037 to 0.024. The scene's description says what was left out. Lots of up to 60 bays leave
nothing out. Because size, condition and overrides all move the estimate, changing one setting
of a large lot can bring back something another setting left out.

| `layout` | What it looks like | Bays | Weight in `any` |
|---|---|---|---|
| `blocks` | Rows back to back on several aisles, sometimes a second direction | 24 to 400 | 0.35 |
| `angled` | 45 or 60 degree bays on one-way aisles | 8 to 400 | 0.15 |
| `l_shape` | An L-shaped lot beside a building, its door in a wall facing the bays | 30 to 400 | 0.12 |
| `ring` | A loop aisle with bays round the edge and rows in the middle, a building outside it | 30 to 400 | 0.15 |
| `strip` | A long narrow lot, one aisle | 4 to 100 | 0.13 |
| `roadside` | Parallel bays along a street with houses and drives | 4 to 60 | 0.10 |

`large` is not in `any`, and `bays` is ignored with it (it holds as many bays as fit): give `lot_width_m` and `lot_depth_m` (32 to 260 m)
and it holds what fits. A store stands beyond one edge with a road and a footway before it,
drive-throughs run from the street with planted strips, cross aisles part the lot into sections
with their own row direction, occupancy, paint and surface (a section surfaced again has a
sealed joint and newer lines), lots of 58 m and more have a loop round the edge. Rows stand back to back with lanes of ordinary width (angled rows have at least five bays),
about 36 m² of lot a bay in the median. A walkway runs
from the store to the street with a zebra crossing over every lane it meets; there are trolley
shelters, charging posts, yellow-marked bays near the door and 1 to 3 % as many cars under way in
the lanes as are parked. A lot of some hundred bays gives up, after the list above and only as needed,
footway cracks and darker slabs, the drip line, leaves under trees and the paving strips. It is
what a dataset uses with [`fill_image`](datasets.md#car-parks-that-fill-the-image).

All but `roadside` and `large` lie beside a street (5.5 to 7 m wide) that crosses the scene, with entrance
roads, kerbs and a footway; half are mirrored, and **the whole site is turned by an angle drawn
from the seed**, so that the street lies on any side. `--set heading_deg=0` states the turn
(anticlockwise from the type's own frame); it is not for `rows`. A building stands across the
lot from the way in, beside the lot, or beside the way in on the street's side, with a paved
yard round it and a footpath to the lot through an opening in the planting. The number of bays
is exactly the one asked for: surplus places become planted islands, mostly at row ends.
Islands closer together than a bay are one island. Bays near the door fill first, 90 degree
bays are entered nose in or out, angled bays nose in along the one-way aisle, and about one car
in 25 stands over its line, never onto an island. `standard` may also be `nl` (bays 2.5 x
5.13 m); `rows` is only the number of rows of `layout=rows`.

**Turning places** (our rule, not a code's): a two-way aisle that runs more than about 30 m
past its last junction has a hatched bay and a half kept free on both sides of its end.
Cut corners never come within an aisle's width of a cross aisle or road.

Aisle drains are dark grates at drawn places; street lamps stand on the street's footway only,
their arms towards the street, at a spacing drawn per scene; give-way lines are only where a
road meets the street. Line cracks are spaced wider on very large scenes so that the surface
stays within its shape limit, and models are swapped for their coarser level if a scene would
pass 20 million triangles. A scene that does not validate is not written.

A layout is plain data (`orss.scene.recipes.parking.site.Site`); `fill()` places bays along
aisle runs inside any outline and `propose_aisles()` suggests aisles for one, so that mapped
car parks can use the same code. Each type draws its bay sizes a little above the minimum.

| Size | Value | Source |
|---|---|---|
| UK bay, parallel, accessible | 2.4 x 4.8 m, 2.0 x 6.0 m, 2.8 m and 1.2 m shared | Surrey County Council, Healthy Streets for Surrey, 10.4 (bay and parallel); the accessible sizes are **chosen**: Surrey asks at least 2.7 x 6.6 m |
| UK one-way aisle, 45 and 60 degrees | 3.6 and 4.2 m | Nottinghamshire parking guidance, **read only as a search summary** |
| NL bay, parallel, accessible, aisle | 2.5 x 5.13 m, 2 x 6 m, 3.5 m, 6.0 m (angled 4.0 m) | ASVV 2021 as quoted in [CVDR740425/2](https://lokaleregelgeving.overheid.nl/CVDR740425/2) |
| US one-way aisle, 45, 60, 90 degrees | 3.96, 5.49, 7.32 m | town codes such as Forest Lake MN, **read only as search summaries** |
| Accessible share | as for `rows` | see `car_park.accessible_bays` |
| Weights, deviations, occupancy pattern, planting, houses | | chosen |

Around the lot: grass with trees (crowns of 3 to 10 m, 2.5 to 4.5 m in islands), at most 16
library trees in all because the renderer's default tracer copies every mesh and holds 20
million triangles; further places take a shrub. Footways stain, crack and grow weeds with
`condition`, and have joints and some darker slabs. Buildings have flat roofs of gravel, light membrane, bitumen or
metal sheet with a parapet and roof units. Roofs are even; stains lie at the drains, along
the drain sides and round the units, and patches lie on seams. Beside `roadside` streets stand houses with a terrace, a patio
and a drive that reaches the wall: some are models of the asset library (those whose shape
passes at `pixel_m`; at 0.1 m only the farmhouse and the mobile home, the library's other
dwellings are judged unfit below 0.22 m), the rest are built of boxes with a pitched roof and a
chimney, of drawn size, roof and wall material. Gable ends are open in the simple ones: seen
from well off nadir that shows. Bitumen and metal
roofs, shingles, tiles and brick are bound to measured classes; gravel, membrane, render and
timber are drawn by hand (the pack has none).

What a house roof may draw its spectrum from:

| Roof | Spectra |
|---|---|
| Clay tile | `slum:R010_sw`, `R012_sw`, `R013_sw` (weathered red) and ECOSTRESS `0484uuupot` (weathered); 0.10 to 0.17 at 650 nm |
| Concrete tile | `slum:R006_sw` (slate grey) and `R009_sw` (autumn red); the pack has these new only |
| Asphalt shingle | the class `roof.asphalt_shingle`, drawn once per scene |
| Metal | the class `metal.painted`, drawn once per scene |
| Bitumen | the class `roof.bitumen_membrane`, drawn once per scene |

The bright new rustic red concrete tile (`R008_sw`, 0.30 at 650 nm) is not used on houses: in the
quicklook a sunlit slope of it shows salmon-pink. No tiled roof takes the same spectrum as the
tiled roof before it, and each box-built one has its own soot, pale patches and course lines, more of
them the older it is drawn.

Not drawn: family, motorcycle and loading bays, trolley shelters, zebra crossings.

**How far layouts differ.** With the bay size drawn per seed, none of the 9 held-out lots of
the default splits has more than 32 % of its bays on those of one training lot (UK, US and NL;
`tests/factory/test_layouts.py`). Much of that margin is centimetres: with every lot's bay size
and aisle width fixed at the standard's, 3 of 9 (UK) and 4 of 9 (US, NL) exceed half, the worst
0.76, because straight rows share their structure. The default datasets do not draw these
layouts yet.

## Container terminal

`container_terminal` writes a small port about 420 m by 260 m: a quay with two mobile cranes, a
yard of 20 and 40 ft containers stacked up to four high with driving aisles, a perimeter road, a
gate with a queue, a warehouse, offices, staff parking and a fence. About 2,200 to 2,700 objects,
2,750 to 3,350 with the ship.

```bash
orss scene new container-terminal --seed 1 --set pixel_m=0.1 --out terminal.yaml
```

By default the plan is fixed (`layout=standard`). `--set layout=varied` draws it from the seed:
block columns and lengths, aisles, the ship (container, general cargo or tanker, where the library
has it), its place and heading, the cranes and the side of the warehouse and car park. `site`
(0 to 71) fixes the grid of blocks alone, so that a dataset can give each split its own. `sea_m`
(0 to 20000) extends the water south and sideways beyond the usual sea. With a library, only the
vehicle models it has are placed.

`--fill` is the share of bays in use, `--max-tiers` the highest stack and `--traffic` the number
of vehicles. With a library that has the models, containers, cranes, vehicles and
buildings are real models; without one they are boxes. The layout is chosen, not surveyed.

A library with `ship_container_panamax` moors that ship at the quay with containers on its
hatches, and one with `trailer_semi_reefer` parks trailers east of the gate; neither moves
anything else, and without them the places stay empty. There are no terminal tractors or reach
stackers, for want of models. The water is an opaque surface with a drawn spectrum, level with
the quay: no quay wall stands above it, and depth, glint and the bed are not simulated.

`--set surroundings_m=600` (0, or 200 to 700) continues the scene far enough to fill the frame of
a 5 m satellite sensor: a shore that bends, fields that share their borders with tracks and
hedges between them, works in paved yards behind the road, roads that leave the picture, two
small woods and up to 260 trees. The shore, fields, works and roads differ with the seed. Hedges
are low solids of uneven height; lush fields have tramlines every 24 m, ploughed ones furrows and
stubble straw rows, which show from about 0.5 m pixels; at 0.3 m the yards' cars, containers
and pallets show too. Field spectra are single measured samples (dry grass lacks 925 to 950 nm,
which a run estimates and reports; `strict_spectra` refuses it). Buildings come from the asset
library (without it the yards have no buildings, and the other things are boxes). The place is
invented.

## Limits

* Hand-drawn spectra reach 2600 nm, past every shipped sensor. Measured vegetation classes end
  earlier: grass at 2420 to 2445 nm, leaves at 2400 nm, and dry grassland also lacks 925 to
  950 nm. With `spectra` `natural` or `measured` a run estimates those stretches and says so
  ([gap filling](../science/physics/gap-filling.md)); with `strict_spectra: true` it cannot take
  the grass or leaf classes with `generic_vnir_swir_10nm`, or dry grassland with Sentinel-2.
* With `ORSS_PUBLISHED_MODELS=off` and no library of your own, cars are boxes, trees are spheres
  and the building is a box.
* The preview below only marks mesh objects.
* Repairs are rectangles, grouped where the surface failed. Spots can be clustered and paths can
  fade at their ends ([layered surfaces](specs.md#layered-surfaces)); not every recipe mark uses it.
* `crack_m_per_m2` is the cracked area over the crack width. The crack field's cracks taper, so
  their length on the ground is somewhat more than that figure.
