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

## What was measured on aerial photographs

Source: "Luchtfoto: Beeldmateriaal Nederland / PDOK, CC BY 4.0", 8 cm pixels, a few sites of one
region in spring light. These are JPEG display images, not reflectance: the figures are
relative contrasts within one image (standard deviation over mean of linearised brightness,
rough), and set the defaults for conditions 0.3 to 0.7 only loosely. The photographs are not in
the repository.

| Quantity | Photographs | Recipe at condition 0.3 to 0.7 (preview) |
|---|---|---|
| Car park asphalt, at 8 cm | 0.085 (small clear patches 0.04 to 0.06) | 0.07 to 0.10 |
| The same averaged to 0.3 / 1 / 3 m | 0.078 / 0.070 / 0.056 | 0.06 to 0.08 / 0.05 to 0.07 / 0.045 to 0.055 |
| Faint old bay line against asphalt | +0.07 to +0.10 (a fresh one about +1.2) | fainter and thinner with condition |
| Turf, at 8 cm | 0.10 to 0.16 | about 0.10 |
| Turf averaged to 1 / 3 m | about 0.07 / 0.05 | 0.06 / 0.044 |
| Sharp edge of mown turf to soil (10 to 90 %) | 0.7 to 1.1 m | soft edges of 0.4 to 1 m |
| Wear fading out on a sports field | 14 to 19 m | not reproduced |

The photographs show car parks mostly as broad, soft changes of tone (paler aisles, darker
where cars stand) with faint thin lines and hardly any sharp cracks; the recipes follow that.

## Limits

* The photograph figures are compared with renders that have no haze or camera blur, both of
  which lower the contrast of a real image, most at the finest scale.
* Cars are single boxes, trees are spheres, the building is a box.
* Repairs are rectangles, grouped where the surface failed; nothing yet clusters spots or cracks
  or fades a path at its ends.
* `crack_m_per_m2` is the cracked area over the crack width. The crack field's cracks taper, so
  their length on the ground is somewhat more than that figure.
