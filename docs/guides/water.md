# Water: what it can do today

A scene may hold one body of level, clear water. This page says what that is and what it is not.

```bash
orss scene new pool --out pool.yaml
orss run examples/pool.run.yaml
```

The second command simulates the shipped example, "Pool over sand": a 12 m square of water over
sand, 1 m, 3 m and 10 m deep, with a deck round it, seen by the drone camera. Its walls show
in a slanted view.

## Writing water

```yaml
water:
  preset: pure_water        # the only one so far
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

## Walls

An upright wall stands at the water's outline and wherever the depth changes between parts. A
slanted line of sight stops at the first of bottom or wall, so the depth picture shows the wall
as a band of depths from the top of the shallower part to the bottom of the deeper one, never a
line of the deepest water. Each wall has the bottom material of the shallower part beside it (at
the outline, of the part it borders); `wall_material` sets one for all.

The light on a wall is **approximate**: the water is solved as level layers, and a wall is
given what an upright face would get from them. The sun comes from the side, so a wall turned
from it, or shaded by another wall, is dark but for the sky. Of the sky it gets half of what a
level bottom gets from above and half what the bed sends up (with the wall's own reflectance for
the bed's). Walls do not hide the sky from the bottom. A run says how many of its pixels with
water show a wall.

## A sloping bottom

```yaml
  bottom:
    depth: {type: slope, depth_m: 2.0, at_m: [0, 0], slope_deg: 8, down_toward_deg: 90}
```

The bottom is a plane: `depth_m` deep at the place `at_m` (metres east and north), at
`slope_deg` from level (0 to 45), deeper towards `down_toward_deg` (compass, clockwise from
north). It needs an outline, inside which it may reach the surface but not rise above it; a
document that does is refused with the corner and the values that would do. Above 20 degrees a
check warns: the light on a steep bottom is less sure. Zones stay level and may lie over a slope.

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

## What is not there yet

Asked for, each of these is refused with "not there yet" and is never silently ignored:

- **Waves, wind, ripples.** The surface is a mirror.
- **Turbidity, sediment, algae, chlorophyll, salinity, tides.** The water is pure.
- **Gridded depths** (from a survey or chart), tides, datums and shores on terrain.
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
it is there. Walls are drawn in the colour of the shallower part beside them, and a sloping
bottom is drawn tilted. Set up changes a slope's depth at its point, not its slope. Set up has a **Water** group for the depths and the bottom's material. In Look, the
`water_depth` layer is in metres, and a picked pixel of water says its depth.

## Truth

With water in the scene a run can write `water_depth` (depth in metres where the ray from the
camera, refracted at the surface, meets the bottom or a wall) and `water_depth_below` (depth
straight below the point where the view meets the surface). Both are NaN outside water; a pixel
that is partly water or lies over a step holds the mean over its water. Under a slanted view
they differ beside a step, at walls and on a slope. Water pixels have the class `water` in `class_mask`; their height is
the water's level and they have no `surface_reflectance`. `shadow_fraction` on water is the
shadow on the **water's surface**, not on the bottom seen through it.
