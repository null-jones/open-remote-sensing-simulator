# Make very large images

**At the end:** you know how large a picture your computer can make, and how to make it smaller if it cannot.

You do not need a setting for large images. ORSS writes them piece by piece as it works, so an image can be larger than your computer's memory. It does need the disk space.

## Set the size

The sensor file says how large the picture is. In a `gsd` camera it is the width of ground (`swath_m`) divided by the pixel size (`gsd_m`). A `framing` camera states its `columns` and `rows` ([Describe your own sensor](own-sensor.md)).

```yaml
camera: {type: gsd, gsd_m: 0.1, swath_m: 500}   # 5000 x 5000 pixels
```

## Ask before you run

`check` renders nothing. It says the image size, and warns when there is less free disk than the run needs:

```bash
orss check run.yaml
```

A run starts by saying what to expect: a range of time, the most memory and the disk. It refuses before it renders if it would need more than 80 % of your computer's memory, or more disk than is free. The message says what to change.

The command `orss` works after `source .venv/bin/activate` in the folder of ORSS ([Install ORSS](install.md)).

## The limits

| Limit | Value |
|---|---|
| Pixels in one image | 16384 by 16384 |
| One layer (pixels × bands × 4 bytes) | 32 GiB: 32 bands at the largest image |
| Pieces written as the run goes | from 8 GB of temporary files, for runs that write `radiance` |

## If it is too large

Try these, in this order:

1. `--preview`: a small picture, to see that the scene is right.
2. Fewer `outputs` in the run file, and `noise_estimate: false`.
3. Fewer bands in the sensor.
4. Fewer pixels: a narrower `swath_m`, or larger pixels.

`ORSS_MEMORY_BUDGET_GB` sets the memory limit, in GB. Set it higher than 80 % of the machine
only if you know the computer can take it. Where a run does not fit the limit (that 80 %, or the
one you set) with all tiles at once, ORSS works on fewer. Set it lower to leave memory for other programs: ORSS
then works on fewer tiles at once, which takes longer (about a third to two thirds longer in the
runs measured) and gives the same pictures and values. If even one tile at a time does not fit,
the run is refused and the message names the smallest limit that would do.

<details markdown="1">
<summary>What is different in a very large run</summary>

A large run is lit by a first, smaller pass over the image, unless the run states its `surroundings`. Its values then differ a little from those of a run that fits in memory, mostly by a few parts in 10 000 and more with very few samples. `summary.json` says how much, and `"streamed": true`. Details are in [Running a simulation](running.md#time-memory-and-disk).

</details>

**Next:** [Read the results in Python](read-results.md)
