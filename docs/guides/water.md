# Water: what it can do today

**At the end:** you have a pool or a pond in a scene, and you know what the water cannot do yet.

A scene may hold one body of level water, pure or with sediment, algae, cyanobacteria and dissolved matter in it.

```bash
orss scene new pool --out pool.yaml
orss run examples/pool.run.yaml
```

The second command simulates the shipped example, "Pool over sand": a 12 m square of water over
sand, 1 m, 3 m and 10 m deep, with a deck round it, seen by the drone camera. Its walls show
in a slanted view.

![A wooden jetty with cabin cruisers, a yacht and small boats moored off a sandy beach over shallows that darken with depth](../images/marina.webp)

*Boats over a sandy bed that falls to 4.5 m, simulated from straight above: 5 cm pixels ([credits](../images/CREDITS.md)).*

## A green pool, 2 m deep

`--deep-m` is the depth of the deepest third, from 2 to 40 m. `--set water=green_lake` puts a lake
rich in algae in it; the other [kinds of water](#what-is-in-the-water) work the same way.

```bash
orss scene new pool --deep-m 2 --set water=green_lake --out green-pool.yaml
```

Save this as `green.yaml` in the folder of ORSS, beside the scene, and run it with
`orss run green.yaml --preview`:

```yaml
kind: run
schema_version: 0
seed: 5
scene: {path: green-pool.yaml}
sensor: {path: examples/sensors/uav_multispectral.yaml}
atmosphere: {preset: midlatitude_summer_clear}
acquisition: {sensor_altitude_m: 30}
```

The west third is 1 m deep, the rest 2 m.

## How far to trust it

Two limits matter most.

- **The water is solved without walls.** The walls are drawn, but compared with a second
  simulation of a pool that has walls, the sunlight in the middle of the water comes out 1 to
  14 % too bright, and on walls the light can be far off ([below](#walls-and-slopes)).
- **Polarisation is ignored.** The reflected sky can be wrong by tens of per cent.

A run says both, with the others, under its warnings.

<details markdown="1">
<summary>The other limits of the water, with figures</summary>

What the whole simulator does not model is in [Can I trust the numbers?](../science/trust.md#what-is-not-modelled). For
water: it is solved as level layers without end, so:

- **Light does not spread sideways.** A dark patch on a bright bottom, as wide as the water is
  deep, comes out about 6 to 28 % too dark in the picture. In the light from the bottom alone,
  which is what mapping a bottom uses, it is 1 to 62 %: least in pure water, most in coastal
  water. Edges and depth steps are too sharp. This matters for
  mapping a patchy bottom at pixels of 1 to 5 m and for depth near a step; an even bottom is not
  affected.
- **The sky lights the water as an even sky would.** At most about 5 % of the light from below
  off nadir and 1.5 % at nadir, if the sky gives 40 % of the light (a blue band under a low sun).
- **The sky's reflection** is mostly within 3 % of the sky it mirrors to 60° from straight up
  outside the gases' absorption bands, up to 14 % at 2200 to 2400 nm with a low sun, where the sky
  is faint (before this version, up to 140 % at 2200 nm). Inside the water vapour bands near 940, 1130, 1400
  and 1900 nm its pattern can be off by 60 % (more where the sky is all but black), worst with a
  low sun.
  Light the ground around throws back into the sky is spread evenly, so over bright ground the
  reflection can be off by much more: about 30 % over soil and 40 % over vegetation at 865 nm.
- **Shadows** on the light scattered in the water are tested at the surface only: all of it or
  none. In truth a narrow shadow dims turbid water less.

[The physics notes](../science/physics/water.md) give the figures.

</details>

## Writing water

```yaml
water:
  preset: pure_water        # see What is in the water
  level_m: 0.0              # with an outline it must be 0, the ground's height
  outline:                  # leave out for water everywhere
    areas:
      - outer_m: [[-6, -6], [6, -6], [6, 6], [-6, 6]]
  bottom:
    depth: 10.0             # m, everywhere no zone says otherwise; or a slope, below
    material: sand          # default: the ground's material
    wall_material: tiles    # optional: one material for every wall
    zones:                  # other depths, or bottoms, in named areas
      - depth_m: 1.0
        areas:
          - outer_m: [[-6, -6], [-2, -6], [-2, 6], [-6, 6]]
```

A bottom material is any material of the scene that is matt: a constant, a table, a class or a
name of the material pack, or a layered material. A zone deeper than a constant rest, zones that
overlap or lie wholly outside the outline, an outline without area, a depth of 0 or less and a
level that is not below the sensor are refused with the field's path. A depth under 1 mm is
warned of: depths are in metres.

`pure_water` means the optics of real, pure fresh water: it absorbs light, and its own molecules
scatter it (Morel, 1974), mostly in the blue. Below 700 nm its absorption is still
**illustrative**: it is not measured.

## Walls and slopes

A pool has upright walls at the water's outline and wherever the depth changes, and a slanted
view shows them. The bottom may also slope:

```yaml
  bottom:
    depth: {type: slope, depth_m: 2.0, at_m: [0, 0], slope_deg: 8, down_toward_deg: 90}
```

The light on walls is **approximate**: on a wall that faces the sun, typically within about
10 %, but up to 40 % too dark near its foot. Do not rely on a wall turned from the sun or nearly
edge-on to it: it is typically 25 % too dark, and up to 57 % in well-lit water.

<details markdown="1">
<summary>How walls are lit, and all about slopes</summary>

A slanted line of sight stops at the first of bottom or wall, so the depth picture shows a wall
as a band of depths from the top of the shallower part to the bottom of the deeper one. Each wall
has the bottom material of the shallower part beside it (at the outline, of the part it borders);
`wall_material` sets one for all.

The light on a wall is worked out from water in level layers: the sky and the sun that reach it
from above, and what the floor in front of it sends up. A run says how many of its pixels with
water show a wall. Against a Monte Carlo with the wall in it, walls to 20 m, half of the cases
are within 10 % under a clear sky (8 % under an overcast one) and nine in ten within 36 %
(25 %). The worst go from 97 % too dark, on a wall turned from the sun or where next to no light
is left, to 69 % too bright. A second wall close opposite, as in a narrow channel, adds errors
([sizes](../science/physics/water.md)).

A slope is a plane: `depth_m` deep at the place `at_m` (metres east and north), at `slope_deg`
from level (0 to 45), deeper towards `down_toward_deg` (compass, clockwise from north). It needs
an outline, inside which it may reach the surface but not rise above it; a document that does is
refused with the corner and the values that would do. Above 20 degrees a check warns. Zones stay
level and may lie over a slope.

</details>

## Boats

Water fills everything below its level, also the inside of an open boat. Say that a boat floats
and the water stays out of its hull:

```yaml
objects:
  dinghy:
    geometry: {type: mesh, path: dinghy.glb}
    transform: {translation_m: [0, 0, 0]}   # library boats have their waterline at z = 0
    floating: true
    material: hull
    semantic_class: boat
    instance_id: 1
```

It does not move the boat: set its height so that its waterline is at the water's level. A box
open at the top, or a group of parts that close round a space, works too. A run warns when a
hull lets water in (a hole, a rim under water) or does not reach the water. Scatter choices take
`floating` too.

## What is in the water

Choose a preset, say what is in the water, or both. What you write stays; a preset only fills
what you leave out.

```yaml
water:
  preset: green_lake
  content:
    minerals_mg_l: 8        # the rest is green_lake's
  bottom: {depth: 3}
```

| Preset | salinity | minerals mg/L | algae chl. mg/m³ | cyanobacteria chl. mg/m³ | dissolved at 440 nm 1/m | Secchi m | Kd(490) 1/m |
|---|---|---|---|---|---|---|---|
| `pure_water` | fresh | | | | | over 50 | 0.026 |
| `clear_sea` | sea | | 0.1 | | 0.01 | 32 | 0.036 |
| `coastal` | sea | 1 | 1 | | 0.1 | 6.9 | 0.16 |
| `river_mouth` | fresh | 50 | 5 | | 1 | 0.53 | 3.1 |
| `green_lake` | fresh | 8 | 25 | | 0.8 | 1.5 | 1.4 |
| `cyanobacteria_bloom` | fresh | 5 | | 100 | 1 | 0.38 | 4.0 |
| `bog_lake` | fresh | 1 | 3 | | 8 | 1.4 | 3.7 |

<details markdown="1">
<summary>Where the presets come from, and all fields</summary>

The amounts are chosen by ORSS as typical of such waters; no preset is one measured water. The
Secchi depth and `Kd(490)` are for a sun 30° from the zenith. A Secchi depth over 50 m is only
said to be over 50 m. `river_mouth` is yellow-brown. `green_lake` is on the clear side of measured
lakes like it: in GLORIA, records with 25 mg/m³ of chlorophyll (within a factor 1.5) and as much
suspended matter (within 1.5) have a Secchi depth of 0.5 to 1.3 m in 80 % of cases, median 0.9 m,
and its `Rrs` at 560 and 665 nm is near their 35th and 23rd percentile.

| Field of `water.content` | Unit | Range | Warned above |
|---|---|---|---|
| `minerals_mg_l` (sediment) | mg/L | 0 to 1000 | 100 |
| `minerals_backscatter_fraction` | share | 0.002 to 0.05, default 0.018 | |
| `chlorophyll_mg_m3` (algae) | mg/m³ | 0 to 1000 | 25 |
| `cyanobacteria.chlorophyll_mg_m3` | mg/m³ | 0 to 2000 | 500 |
| `cyanobacteria.phycocyanin_mg_m3` | mg/m³ | 0 to 5000; default about 1.5 × their chlorophyll; warned above 5 × | |
| `dissolved_440_per_m` | 1/m | 0 to 100 | 20 |

`water.salinity` is `fresh` (default) or `sea`. Everything is the same at every depth.

</details>

- **Minerals** brighten the water, above all in the red and near infrared, and colour it brown.
- **Algae** absorb blue and red light, so the water turns green.
- **Cyanobacteria** have a second pigment, phycocyanin, which leaves a dip near 625 nm, and gas
  vacuoles that scatter strongly: a dense bloom is bright, with a peak near 700 to 710 nm.
  **The bloom here is a bright surface bloom of vacuolate cyanobacteria**, mixed evenly through
  the water: its `Rrs(705)` at 5, 20, 50 and 100 mg/m³ of chlorophyll is 3.8, 10.1, 20.3 and
  32.5 × 10⁻³ sr⁻¹, where GLORIA's medians at such chlorophyll are 2.0, 5.8, 9.4 and 12.8 (90th
  percentiles 9.2, 17.8, 28.1 and 32.9). Its absorption is that of a species without vacuoles
  (*Synechococcus*), which stands in for blooming ones.
- **Dissolved matter** absorbs blue light and scatters nothing: a bog lake is brown and dark.

A run, `orss check` and the 3D view say the **Secchi depth** (how deep a white disk can be seen)
and **`Kd(490)`** (how fast light fades with depth at 490 nm), so that you can compare your water
with one you know. Both are for endlessly deep water and the run's sun; the run's provenance
(`water_body`) says the method. The Secchi formula's constants are not yet checked against the
paper.
## What is modelled

- A flat surface that reflects and refracts (Fresnel), so that the bottom looks shallower and
  moves with the viewing angle, and the sun is mirrored in it.
- Water that absorbs light on the way down and back up. Red goes first: at a metre it has already
  lost about half; at 750 nm and longer the water is nearly black.
- Water that scatters light back up, so that deep water has a faint blue glow of its own.
- Objects in or above the water.
- Walls and sloping bottoms (above). A zone drawn past the outline changes nothing.
- Depths from half a millimetre to about 325 m. A deeper bottom is not seen, and a run says so.

Dark strips beside the pool's edges and at steps in a picture are no fault: they are the edge's
or the step's shadow on the bottom (on the side the sun comes from, wider the deeper it is), and
walls turned from the sun.

## What is not there yet

Asked for, each of these is refused with "not there yet" and is never silently ignored:

- **Waves, wind, ripples.** The surface is a mirror.
- **Layers in depth, a turbidity in NTU or a Secchi depth as input, tides.** The water has one content from top to bottom.
- **Surface scum, fluorescence and Raman scattering.** The 685 nm peak that real water with chlorophyll shows is missing; a run warns when a band lies there.
- **Gridded depths** (from a survey or chart), datums and shores on terrain.
- **Water on terrain**, and glass or bare metal on the bottom.
- **Objects wholly under water** are refused: the renderer would not show them. `orss check`
  says so too (`under_water`). It judges by the object's footprint, and by the water's level.

<details markdown="1">
<summary>Where the optics come from</summary>

The absorption from 700 nm and the refractive index of water are Segelstein's (1981), and the
pigments are measured cultures (Clementson and Wojtasiewicz, 2019). A run says so, and what is
illustrative, in its notes and its `ATTRIBUTION.md`. Beyond 900 nm water absorbs nearly
everything: pigments are taken as 0 beyond 800 nm, and the laws of particles and dissolved matter
are carried on.

</details>

<details markdown="1">
<summary>How it compares with measured water</summary>

### How it compares with measured water

Against GLORIA (M. K. Lehmann et al., Sci. Data 10, 100, 2023, CC BY 4.0), a collection of
measured lake, river and coast spectra, with its flagged records left out:

| | ORSS | GLORIA |
|---|---|---|
| Rrs(705)/Rrs(665) at 5, 20, 50, 100 mg/m³ of cyanobacteria chlorophyll | 0.64, 0.90, 1.34, 1.84 | medians 0.71, 0.99, 1.39, 1.87; 80 % between 0.59–0.84, 0.84–1.23, 1.09–1.91, 1.37–2.61 |
| Rrs(865) at 1, 10, 50 mg/L of minerals, 1/sr | 0.00006, 0.0006, 0.0032 | medians 0.00007, 0.0008, 0.0044 |

Neither row was used to set a value of the model. (A first version set the strength of the
cyanobacteria's absorption with the first row in view; it was replaced by measured cultures,
see the physics notes.)

</details>

<details markdown="1">
<summary>In the Studio</summary>

## In the Studio

The 3D view draws the water at its level inside the outline, over its bottom, one colour per part
of the bottom: the colour of that bottom seen through that much water. It is worked out from the same
water as a run, under an even sky seen from straight above (no sun, shadow or ripple): a colour to
look at, not the simulation. Clicking it says how deep
it is there. Walls are drawn in the colour of the shallower part beside them, and a sloping
bottom is drawn tilted. Set up has a **Water** group (below; a slope's depth at its point, not the slope). In Look, the
`water_depth` layer is in metres, and a picked pixel of water says its depth.

In **Set up**, the Water group starts with what is in the water:

- **Seven squares**, one for each preset; hover for the name, or pick it from the list under them.
  A click saves the preset in the scene document, drops what the last one had in it, and can be
  undone. A square shows endlessly deep water of the kind from above, all seven brightened alike.
- **Visibility** is the Secchi depth of the chosen water under the run's sun.
- **Adjust** (the sliders button) opens sediment, algae, cyanobacteria and brown matter
  (`minerals_mg_l`, `chlorophyll_mg_m3`, `cyanobacteria.chlorophyll_mg_m3`,
  `dissolved_440_per_m`). A changed preset is called, for example, "Coastal, adjusted", and
  **Set back** returns to the preset. A value outside the document's range is refused at its field.
  Salinity, phycocyanin and the minerals' backscatter share are set in the document.

Below are the depth of each part of the bottom and the bottom's material.

</details>

<details markdown="1">
<summary>The true values a run can write</summary>

## Truth

With water in the scene a run can write `water_depth` (depth in metres where the ray from the
camera, refracted at the surface, meets the bottom or a wall) and `water_depth_below` (depth
straight below the point where the view meets the surface). Both are NaN outside water; a pixel
that is partly water or lies over a step holds the mean over its water. Under a slanted view
they differ beside a step, at walls and on a slope. Water pixels have the class `water` in `class_mask`; their height is
the water's level and they have no `surface_reflectance`. `shadow_fraction` on water is the
shadow on the **water's surface**, not on the bottom seen through it.

</details>

**Next:** [A real place from OpenStreetMap](osm.md)
