# Water: what it can do today

**At the end:** you have a pool or a pond in a scene, and you know what the water cannot do yet.

A scene may hold one body of level, clear water.

```bash
orss scene new pool --out pool.yaml
orss run examples/pool.run.yaml
```

The second command simulates the shipped example, "Pool over sand": a 12 m square of water over
sand, 1 m, 3 m and 10 m deep, with a deck round it, seen by the drone camera.

## Writing water

```yaml
water:
  preset: pure_water        # the only one so far
  level_m: 0.0              # with an outline it must be 0, the ground's height
  outline:                  # leave out for water everywhere
    areas:
      - outer_m: [[-6, -6], [6, -6], [6, 6], [-6, 6]]
  bottom:
    depth: 10.0             # m, everywhere no zone says otherwise
    material: sand          # default: the ground's material
    zones:                  # other depths, or bottoms, in named areas
      - depth_m: 1.0
        areas:
          - outer_m: [[-6, -6], [-2, -6], [-2, 6], [-6, 6]]
```

A bottom material is any material of the scene that is matt: a constant, a table, a class or a
name of the material pack, or a layered material. A zone deeper than the rest, zones that
overlap or lie wholly outside the outline, an outline without area, a depth of 0 or less and a
level that is not below the sensor are refused with the field's path. A depth under 1 mm is
warned of: depths are in metres.

`pure_water` means the optics of real, pure fresh water: it absorbs light, and its own molecules
scatter it (Morel, 1974), mostly in the blue. Below 700 nm its absorption is still
**illustrative**: it is not measured.

## What is modelled

- A flat surface that reflects and refracts (Fresnel), so that the bottom looks shallower and
  moves with the viewing angle, and the sun is mirrored in it.
- Water that absorbs light on the way down and back up. Red goes first: at a metre it has already
  lost about half; at 750 nm and longer the water is nearly black.
- Water that scatters light back up, so that deep water has a faint blue glow of its own.
- Objects in or above the water.
- Beside an outline, under the bank, the bottom goes on as it is at the nearest point of the
  outline: same depth, same material. A zone drawn past the outline changes nothing.
- Depths from half a millimetre to about 325 m. A deeper bottom is not seen, and a run says so.

Dark strips beside the pool's edges and at steps in a picture are no fault: they are the edge's
shadow on the bottom (on the side the sun comes from, wider the deeper it is) and the step seen
without a wall.

<details>
<summary>How far to trust the values</summary>

## How far to trust it

The water is solved as level layers without end, so:

- **Light does not spread sideways.** A dark patch on a bright bottom, as wide as the water is
  deep, comes out 1 to 62 % too dark (1 % in pure water, 26 to 35 % in clear water 5 to 10 m
  deep, 49 to 62 % in coastal water). Edges and depth steps are too sharp. This matters for
  mapping a patchy bottom at pixels of 1 to 5 m and for depth near a step; an even bottom is not
  affected.
- **The sky lights the water as an even sky would.** At most about 5 % of the light from below
  off nadir and 1.5 % at nadir, if the sky gives 40 % of the light (a blue band under a low sun).
- **Shadows** on the light scattered in the water are tested at the surface only: all of it or
  none. In truth a narrow shadow dims turbid water less.

[The physics notes](../science/physics/water.md) give the figures.

</details>

<details>
<summary>A pool has no walls yet</summary>

## A pool has no walls yet

Nothing stands between the water and the ground beside it. A slanted view looks under the far
edge of a pool, where a real pool shows its wall. Here it shows a band of bottom, about as wide
as `depth × tan(refracted angle)` (0.33 m at 1 m deep seen 25 degrees from straight down, more
for deeper water and flatter views), which gets **no direct sunlight** unless the sun slants in
under the edge from the water's side. It keeps the light of the sky, as open water. So the band
is darker than the bottom beside it, and it is not what a wall would look like. Walls come later.

</details>

## What is not there yet

Asked for, each of these is refused with "not there yet" and is never silently ignored:

- **Waves, wind, ripples.** The surface is a mirror.
- **Turbidity, sediment, algae, chlorophyll, salinity, tides.** The water is pure.
- **Sloping or gridded bottoms.** A bottom is flat, stepped by zones; there are no walls down the
  step or round the water, so neither shows a side. At a step, a slanted view that passes the
  edge of the shallower part and reaches the next depth only beyond the next zone lands on the
  deepest bottom: a narrow strip, darker than both sides, where a real step shows its face.
- **Water on terrain**, and glass or bare metal on the bottom.
- **Objects wholly under water** are refused: the renderer would not show them. `orss check`
  says so too (`under_water`). It judges by the object's footprint, and by the water's level.

The absorption from 700 nm and the refractive index are Segelstein's (1981). A run says so, and
that the rest is illustrative, in its notes and its `ATTRIBUTION.md`.

## In the Studio

The 3D view draws the water at its level inside the outline, over its bottom, one colour per part
of the bottom: the colour of that bottom seen through that much water. It is worked out from the same
water as a run, under an even sky seen from straight above (no sun, shadow or ripple): a colour to
look at, not the simulation. Clicking it says how deep
it is there. No walls are
drawn: beside the water the bottom goes on under the bank, as it is simulated. Set up has a **Water** group for the depths and the bottom's material. In Look, the
`water_depth` layer is in metres, and a picked pixel of water says its depth.

<details>
<summary>The true values a run can write</summary>

## Truth

With water in the scene a run can write `water_depth` (depth in metres where the ray from the
camera, refracted at the surface, meets the bottom) and `water_depth_below` (depth straight below
the point where the view meets the surface). Both are NaN outside water; a pixel that is partly water or lies over a step holds the mean
over its water. Under a slanted view
they differ beside a step. Water pixels have the class `water` in `class_mask`; their height is
the water's level and they have no `surface_reflectance`. `shadow_fraction` on water is the
shadow on the **water's surface**, not on the bottom seen through it.

</details>

**Next:** [A real place from OpenStreetMap](osm.md)
