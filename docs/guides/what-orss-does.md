# What ORSS does

**At the end:** you can say what goes into ORSS, what comes out, and what it cannot do.

ORSS makes pictures of places that exist only in a computer. The pictures are what a camera on a drone or a satellite would record. Such a camera is called a **sensor**.

It is for people who design sensors, who train image-recognition programs, and who want to understand what a sensor sees.

## What goes in

| You choose | Meaning | Examples |
|---|---|---|
| A **scene** | what is on the ground | a car park, a lawn, a pool, a container terminal, a place from OpenStreetMap |
| A **sensor** | the camera | a drone camera, Sentinel-2, Landsat 8, one you describe yourself |
| The **air** | what the light passes through | clear, hazy, winter, tropics, or none |
| The **time and place** | where the sun stands | 21 June, 10:30 UTC, London |

You can choose all four in the **Studio**, the part of ORSS that you use in a web browser. You can also write them as small text files. A **run** is the text file that names the four together.

## What comes out

- **An image with more than colours.** A sensor records light in several **bands**. A band is one slice of colour, or of light that your eye cannot see. Each pixel holds one number for each band.
- **A normal picture** to look at.
- **Labels**, which say the truth about each pixel: which object is there, what it is made of, how much of each material, and whether it is in shadow. A real photograph cannot tell you this. That makes ORSS useful for training programs.
- **A list of doubts** about each picture, and a record of what went in, so that you can make it again.

## What it cannot do

- **It is not a measurement.** Against a satellite it agreed at [one flat desert site](../science/trust.md#one-real-place-seen-by-a-satellite) and failed over [a town](../science/validation/sentinel2.md). It is in an early stage (pre-alpha).
- Not yet: cameras that scan line by line, heat images (thermal infrared), LiDAR, radar, clouds, and rendering on a graphics card (GPU): ORSS uses the processor.
- Water is flat: no waves. It may be pure or hold mud, algae or brown matter. The light on a pool's walls is approximate ([Water](water.md)).

The longer list is in [the limits of a run](running.md#limits), and what has been tested is in [Can I trust the numbers?](../science/trust.md).

**Next:** [Install ORSS](install.md)
