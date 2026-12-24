# Noise

**At the end:** you know the two kinds of grain in a picture, and what removes each.

Why is my picture grainy?

There are two answers, because two things are grainy: the camera, and the simulator.

## The camera's noise

A real camera never gives the same number twice. The light arrives as a random stream of particles. Reading the detector adds a little error. Rounding to a whole number adds a little more.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../images/learn/sensor-noise-dark.svg">
  <img src="../images/learn/sensor-noise-light.svg" alt="The noise of a made-up camera as a share of its signal, against brightness. All noise falls as the scene gets brighter. In the dark the noise of reading the detector is the largest part. In bright light the noise of the light itself is the largest. Rounding to whole numbers is always smaller than the noise of reading.">
</picture>

The noise of a made-up camera, as a share of its signal. Both scales are logarithmic: each step is ten times.

<sub>The camera is made up: the one of the first page, with 20 electrons of read noise.</sub>

Read the chart from left to right: from dark to bright. In the dark the reading error is largest. In bright light the noise of the light itself is largest. Its size grows as the square root of the light, so as a share it shrinks. The ratio of signal to noise is the [SNR](glossary.md#snr).

This noise is part of the picture. ORSS adds it to the [digital numbers](glossary.md#digital-number), as a real camera would.

## The simulator's noise

ORSS follows random paths of light. A [sample](glossary.md#samples-per-pixel) is one such path for one pixel. With few samples, neighbouring pixels of the same surface differ by chance.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../images/learn/samples-dark.svg">
  <img src="../images/learn/samples-light.svg" alt="The edge of a car's shadow on a car park, four times, with 8, 32, 128 and 512 samples per pixel. With 8 samples the shadow is grainy; with 512 it is smooth. A line below shows the noise in the shadow falling by more than half each time the samples are multiplied by four.">
</picture>

The edge of a car's shadow. The picture is shown brighter than it is, so that you can see the grain. The line shows the noise measured in the shadow.

<sub>3D model: Daniel Zhabotinsky, CC BY 4.0, changed.</sub>

More samples, less grain. For paths chosen purely by chance, four times as many samples give half the noise:

```
noise ∝ 1 / √N
```

`N` is the number of samples per pixel, and `∝` means "changes in step with". ORSS spreads its paths more evenly than chance would, so in this figure the noise falls by more than half at each step.

Shadows are grainier than sunlit ground. A shadow gets light only from the sky and the surroundings, so fewer paths find it.

## Which noise is which

The camera's noise is real: a sharper simulation keeps it. The simulator's noise is not: a real camera does not have it. So use enough samples that it is much smaller than the camera's noise. [Running](../guides/running.md#sampling-noise) says how ORSS reports it.

## Try it

In the Studio, simulate a scene at **Quick**, then at **Full**. Zoom into a shadow each time.

**Next:** [Water depth and colour](water-colour.md)
