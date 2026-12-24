# Cover that follows terrain

`follow` draws a ramp's pattern towards the shape of the ground: wet hollows greener, steep or high ground barer. A `terrain` mask puts a layer where the ground is steep, high or wet. Both work on a `terrain` ground only, from the posts of its elevation file.

```yaml
materials:
  hillside:
    type: layered
    base:
      type: ramp
      stops:                       # greenest first
        - {material: lush, share: 0.5}
        - {material: thin, share: 0.3}
        - {material: dry,  share: 0.2}
      follow: {type: terrain, quantity: wetness, strength: 0.45}
    layers:
      - type: noise                # scree on the steep faces
        material: rock
        coverage: 1
        masks: [{type: terrain, quantity: slope, from_deg: 30, to_deg: 40}]
ground: {type: terrain, material: hillside, elevation: {path: dem.tif, sha256: "..."}}
```

## The grid

The elevation file (or `elevation.extent_m` of it, with 500 m round it as far as the file reaches, so that water comes from uphill) is resampled bilinearly onto square cells of the scene's frame, as large as the geometric mean of the post spacings. Where that would be more than 4 million cells they are made larger (blocks of posts are averaged first from twice the spacing on). The grid does not depend on the camera or the pixel, so the cover stays where it is from run to run. Graded areas are not seen: what is levelled is painted by the layers above.

| Quantity | On each cell |
|---|---|
| `slope` | `atan(hypot(dz/dx, dz/dy))`, degrees, central differences |
| `height` | metres above the file's vertical datum |
| `wetness` | `ln(a / tan beta)` |

**Wetness index** (Beven and Kirkby, Hydrological Sciences Bulletin 24, 43-69, 1979, [doi:10.1080/02626667909491834](https://doi.org/10.1080/02626667909491834); seen as a bibliographic record and summary). `a` is the area draining through a unit length of contour, `tan beta` the slope above, at least 0.001. Each cell passes its area to all lower neighbours in proportion to `drop / distance`: the multiple flow direction of Quinn, Beven, Chevallier and Planchon (Hydrological Processes 5, 59-79, 1991) and of Freeman (Computers & Geosciences 17, 413-422, 1991) with exponent 1, as [RichDEM describes them](https://richdem.readthedocs.io/en/stable/flow_metrics.html). Quinn's paper is also cited for a weighting by contour length, which ORSS leaves out. The cells are solved from the highest down as one sparse triangular system, so the work grows with the number of cells.

Checked: exact on a plane that falls along an axis; on a cone `a` is within 20 % of `r / 2` from 15 cells off the apex (2 to 15 % high, falling with distance). Flow to the single steepest neighbour fails the cone.

## Pits, level ground, missing posts, edges

- A **closed hollow** (all eight neighbours there and higher) holds its water and takes the largest index of the grid. Hollows are not filled and flow is not led out of them.
- **Level ground** passes nothing between its cells; its index follows from its area and the floor on the slope.
- A **missing post** passes and receives nothing; slopes beside it are one-sided. Within a cell of it `follow` leaves the noise as it was and a mask is 0 (1 when inverted).
- **Edges.** At the grid's edge, and beside missing posts, a neighbour that is not there is taken to lie as far below as the opposite one lies above, and that share of the water leaves. Water from **beyond the model** is still not known: `a` is too small just inside an upstream edge, and along a side the flow runs beside. On a plane aligned with such a side the outermost row has a fifth of the interior's area, and the deficit fades over about ten cells. A file that reaches 500 m beyond `extent_m` keeps this out of the ground that is ranked.
- **Outside the grid** there is no value: `follow` leaves the noise as it was and a mask is 0. A render cannot reach past the elevation file. With `extent_m`, ground more than 500 m beyond it is outside the grid: there the terrain's weight in `follow` falls to nothing over the last 4 cells, so there is no seam. The shares there are still the stops', but the terrain no longer draws them.
- **Level ground** of 1 ha or more, exactly level (all neighbours the same height over at least 9 cells: the sea and lakes of a flattened elevation file), is left out of the ranks. There `follow` leaves the noise as it was and a `wetness` mask is 0, and the weight of the terrain grows over the one cell at the shore. So a coast does not use up the ranks of the land. Slope and height masks still see it. Smaller patches, and level ground with any noise in its heights, are ranked like the rest.
- A model on which the quantity is the same everywhere (level ground, or one plane for `slope`) is an error that says so.

## Mixing with the noise

`r` is the rank of the point's value: the fraction of the ranked ground (of the grid, or of `elevation.extent_m`, without level areas) below it, turned round for wetness, so that 0 is greenest. `u` is the ramp's noise, uniform on [0, 1] and independent of the terrain. Where much ground has one value, its ranks are shared out by a second noise. With `w = t r + (1 - t) u`, the place on the ramp is `F(w)`, `F` the (trapezoidal) distribution function of `w`, so it is uniform again and **each stop keeps its share over the ranked ground**. In words: the shares you ask for are those of the whole elevation file (or of `elevation.extent_m`), so a picture that shows only a valley or only a ridge can have much more or much less of a stop than its share.

`strength` is the Pearson correlation of `F(w)` with `r`. With `L = min(t, 1-t) / max(t, 1-t)`:

- `t <= 1/2`: `strength = L - 3 L^2 / 10`;
- `t > 1/2`: `strength = 1 - L^2 / 2 + L^3 / 5`.

Both follow from `corr = 12 E[F(w) (r - 1/2)] = 6 E[r (1 - r) dG/dr]`, `G(r)` the mean of `F(w)` over `u`. They meet at `strength` 0.7, `t` 1/2. The default, 0.45, is near what terrain indices explain of soil moisture in dry periods (22 %, Western et al. 1999), 0.8 near wet ones.

Where much of the ground has one value (whole-metre elevation files, small level patches), the second noise that shares out its ranks has no part in the terrain, and the correlation falls short of `strength`.

`areas` take their parts after the mixing, so terrain moves cover only within a field's part.

## Scattered copies

`on` and `not_on` see `terrain` masks and `follow`: the elevation file is read when the scatter is expanded. A check of the scene document alone opens no file, so it does not judge the ground of such entries, and "region too full" can then appear only when the run is loaded.

## Cost

Measured on one core of a busy laptop, a model of 4 million cells: the wetness grid takes about 4 s and slope or height under 0.2 s, once per compile; ranking adds 0.7 s; a lookup 0.5 to 0.7 microseconds per point. Reading a 2000 x 2000 GeoTIFF and working out its wetness grid raised the process's peak memory by 0.92 GB. The run's memory estimate counts this (120 MB and 230 bytes a cell, and the limit of 4 million cells where the file has not been read).

The Rust tracing loop traces neither ramps nor terrain yet, so these scenes are traced by the Python tracer.
