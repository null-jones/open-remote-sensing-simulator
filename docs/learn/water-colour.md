# Water depth and colour

**At the end:** you know why shallow water over sand is turquoise, and why deep water is dark.

Sand is pale yellow. Put a few metres of clear water over it and it turns turquoise. Put much
more and it looks dark blue. Why?

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../images/learn/water-depth-dark.svg">
  <img src="../images/learn/water-depth-light.svg" alt="Above, the share of light given back from 400 to 800 nanometres by dry sand and by the same sand under 1, 3 and 10 metres of clear water. The deeper it is, the lower the curve, and the red end goes first. Below, the colours: sandy, pale greenish, turquoise and deep blue as the water gets deeper. Then the same sand 3 metres down in a clear sea, a green lake, a bog lake and a river mouth: turquoise, green, nearly black and brown.">
</picture>

Sand under water, seen from straight above, with the sun 30 degrees from overhead. The light
that the surface mirrors is left out. The colour patches are shown brighter than life.

<sub>Sand: USGS Spectral Library 7, public domain. Water computed by ORSS; below 700 nm the absorption of clear water is a rough stand-in, not a measurement.</sub>

## Water takes red light first

Light goes down to the sand and back up. All the way, water absorbs some
of it. It takes red light much faster than blue or green.

Look at the curves at 700 nm, deep red. Dry sand gives back about half. Under 1 m of water it
gives back under a tenth. Under 3 m, less than 1 percent.

With the red gone, what comes back is blue and green: turquoise. Go deeper and green fades too.
Then only blue is left, and less of it. So deep water looks dark.

## The loss grows fast

Each metre takes the same share of what is left:

```text
left = exp(-a × path)
```

`a` is the absorption of the water, per metre: a larger number for red than for blue. `path` is
how far the light travels in the water, down and back, about twice the depth. `exp(-x)` shrinks
fast: every extra metre multiplies what is left by the same number below one.

## What else is in the water

Real water is rarely clear. The lower row shows the same sand, 3 m down, in four of ORSS's
waters.

- A **green lake** holds algae. They take blue and red, so green is left.
- A **bog lake** holds matter dissolved from plants. It takes blue, and the water looks almost
  black.
- A **river mouth** carries fine mud. The mud throws light back, so the water looks brown, and
  you do not see the sand.

So the colour of water tells you about its depth *and* about what is in it. That is why reading
depth from a picture is hard.

## What ORSS leaves out here

ORSS does not move light sideways in water, so a dark patch on bright sand comes out too dark.
[Can I trust the numbers?](../science/trust.md) says by how much.

## Try it

Run `orss run examples/pool.run.yaml`. The pool is 1 m, 3 m and 10 m deep: find the three in
the picture. Then copy the scene, set `preset: green_lake` under `water`, and run it again. All
fields are in the [water guide](../guides/water.md).

**Next:** [Labels](labels.md)
