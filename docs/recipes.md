# Recipes: a car park or a lawn from a few numbers

`orss.scene.recipes.car_park` and `lawn` write an ordinary scene document: the same thing a
person would write by hand, to be read and edited afterwards. The same seed and parameters give
the same bytes.

```bash
orss scene new car-park --bays 60 --condition 0.6 --seed 3 --out car_park.yaml
orss scene new lawn --width-m 30 --depth-m 22 --set bare_soil=0.15 --project demo --name turf
```

The MCP tool `new_scene` does the same ([mcp.md](mcp.md)). From Python:
`orss.services.recipes.recipe_document("car_park", {...})`.

`condition` runs from 0 (new: paint whole, no cracks, stains, dirt or worn ground) to 1
(neglected). Single effects can be set with `--set NAME=VALUE`; a wrong name is answered with
the list. The curves and where each number comes from are in the docstrings of the two modules;
amounts with no published source are marked "chosen".

`--spectra natural` (the default) binds soil and vegetation to measured material classes of the
pack and draws the rest by hand; materials whose id starts with `illustrative_` are not
measurements. `measured` uses measured asphalt and concrete too; `illustrative` uses none.

The hand-drawn spectra of green vegetation (`grass_lush`, `grass_thin`, `needles`, `weeds`,
`leaves`) now have the red absorption and the red edge; before, red came out brighter than green
and conifers and weeds looked brown. Images and documents of recipes with conifers or weeds, and
of any recipe with `spectra="illustrative"`, differ from earlier versions. They are drawn after
green samples of the USGS Spectral Library Version 7 and are still not measurements; a measured
needle spectrum can follow when OpenSpecLib releases one.

## Real vehicles and plants

With an asset library (the `assets` directory of Open Remote Sensing Assets, its third-party
files fetched) the recipes place real models instead of boxes and balls:

```bash
export ORSS_ASSET_LIBRARY=/path/to/open-remote-sensing-assets/assets   # or --assets DIR
orss scene new car-park --bays 40 --set pixel_m=0.1 --out site/car_park.yaml
```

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
  run carries the credits on (see `docs/running.md`).
* `pixel_m` is the ground pixel the scene is meant for. It chooses the level of detail (L1 up to
  0.15 m, else L0). An asset is used down to 0.75 of its `finest_pixel_m`, which is a judgement
  and no cliff; the description names those used below it. Finer than that it is left out.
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
* The manifests' surface detail maps are not used: the scene format has no place for them.
  Buildings are not placed, because the brick buildings carry their windows in such maps.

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

## The ground round a car park, mowing and spectra

* Outside the lot the grass is broad, soft patches of 5 to 25 m with little contrast at a metre,
  a greener band along kerbs and the building, thinner soil beside the paving and one walked
  strip (`_surroundings.surroundings` draws all but the strip, for any paved site).
* The lawn's `mowing_direction_deg` (0 to 180, anticlockwise from east) sets which way the
  mower ran; by default it ran along the longer side. The passes vary in width and bow a little.
* There is no clover: the material pack has no measured clover spectrum.
* Illustrative asphalt is .072/.063 at 550/450 nm when dark and .173/.152 when aged, among the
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
| Recipe, condition 0.1 | 0.048 | 0.044 | 0.036 |
| Recipe, condition 0.3 | 0.046 | 0.043 | 0.035 |
| Recipe, condition 0.5 | 0.050 | 0.045 | 0.037 |
| Recipe, condition 0.9 (unverified) | 0.060 | 0.056 | 0.043 |

| Turf, luminance | 8 cm | 32 cm | 96 cm | 2.9 m |
|---|---|---|---|---|
| Photographs, three sites | 0.084 to 0.178 | 0.073 to 0.139 | 0.061 to 0.095 | 0.044 to 0.064 |
| Recipe, condition 0.1 | 0.081 | 0.067 | 0.051 | 0.029 |
| Recipe, condition 0.5 | 0.105 | 0.096 | 0.077 | 0.042 |
| Recipe, condition 0.9 (unverified) | 0.110 | 0.102 | 0.084 | 0.046 |

| Turf, red over green | 8 cm | 32 cm | 96 cm | 2.9 m |
|---|---|---|---|---|
| Photographs, three sites | 0.041 to 0.068 | 0.040 to 0.067 | 0.035 to 0.062 | 0.027 to 0.056 |
| Recipe, condition 0.1 | 0.046 | 0.045 | 0.037 | 0.021 |
| Recipe, condition 0.3 | 0.085 | 0.083 | 0.069 | 0.039 |
| Recipe, condition 0.5 | 0.113 | 0.110 | 0.092 | 0.053 |
| Recipe, condition 0.9 (unverified) | 0.101 | 0.099 | 0.085 | 0.046 |

From condition 0.3 up, turf varies more in colour than the photographed grass. No photograph
shows ground as neglected as condition 0.9, so nothing checks it. The photographs show car parks
mostly as broad, soft changes of tone with faint thin lines and hardly any sharp cracks.

## Limits

* Hand-drawn spectra reach 2600 nm, past every shipped sensor. Measured vegetation classes end
  earlier: grass at 2420 to 2445 nm, leaves at 2400 nm, and dry grassland also lacks 925 to
  950 nm. With `spectra` `natural` or `measured` a run estimates those stretches and says so
  ([physics/gap-filling.md](physics/gap-filling.md)); with `strict_spectra: true` it cannot take
  the grass or leaf classes with `generic_vnir_swir_10nm`, or dry grassland with Sentinel-2.
* Without an asset library cars are boxes and trees are spheres. The building is always a box.
* The preview below only marks mesh objects.
* Repairs are rectangles, grouped where the surface failed; nothing yet clusters spots or cracks
  or fades a path at its ends.
* `crack_m_per_m2` is the cracked area over the crack width. The crack field's cracks taper, so
  their length on the ground is somewhat more than that figure.
