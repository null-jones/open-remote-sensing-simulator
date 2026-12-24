# Glossary

**At the end:** you know what a word on this site means, in one or two sentences.

## Abundance

The share of one surface in a pixel, from 0 to 1. Half paint and half asphalt is 0.5 of each.

## Aerosol optical depth

A number for how much haze there is: how much dust and droplets dim the light through the whole depth of the air, usually given at 550 nm. Zero is none.

## Albedo

The share of sunlight a surface gives back, averaged over wavelengths. Snow is high, asphalt low.

## Aperture

The opening through which a camera collects light.

## At-sensor

Measured at the sensor, not on the ground, so it still includes what the air did.

## At-sensor reflectance

See [TOA reflectance](#toa-reflectance).

## Band

One range of wavelengths that a sensor records as one number.

## Chip

A small square image with its labels, for training a program.

## Digital number

The whole number a camera stores for a pixel and band. A 10-bit camera stores 0 to 1023.

## FWHM

Full width at half maximum: the width of a band, measured at half the height of its response.

## GSD

Ground sample distance: the distance on the ground between the centres of neighbouring pixels. Smaller means finer detail.

## Instance mask

A label layer that gives each object its own number, so that two cars next to each other stay two cars.

## Irradiance

The light that arrives on a surface, from all directions together, per square metre and per nanometre.

## Job

A long task, such as a simulation, that runs in the background.

## Layer

One image in a product, such as radiance or a class mask. Also: one coat on a surface in a scene, such as paint or a stain.

## MCP

Model Context Protocol, the way a language model can call the tools of a program such as ORSS.

## Mixed pixel

A pixel that covers more than one surface. Its number is a blend of them.

## MTF

Modulation transfer function: how much contrast of fine stripes a camera keeps. Higher is sharper.

## Nadir

The direction straight down from the sensor. A nadir view looks at the ground from directly above.

## Nanometre

A billionth of a metre, written nm. Visible light runs from about 400 to 700 nm.

## Off-nadir

Looking to the side instead of straight down. The angle from straight down is the off-nadir angle.

## Panchromatic

One wide band over most visible light, often with smaller pixels than the colour bands.

## Path radiance

Light that the air scatters into the sensor without it ever reaching the ground. It makes dark things look brighter.

## Preset

A ready-made description of a sensor or an atmosphere that ships with ORSS.

## Project

A folder that holds the scenes, sensors, runs and results of one piece of work.

## Quick and Full

The two qualities of a simulation in the Studio. Quick is smaller and noisier and faster. Full uses the sensor's own pixels and samples.

## Radiance

The light travelling in one direction, per square metre, per steradian and per nanometre. It is what a camera responds to.

## Rayleigh scattering

Scattering of light by the molecules of the air. It is much stronger for blue light than for red.

## Reflectance

The share of the arriving light that a surface sends back, from 0 to 1.

## Render

To compute a picture from a description of a scene.

## Run

One simulation: a scene, a sensor, an atmosphere, a time and a place, plus what to write out.

## Samples per pixel

How many light paths the renderer follows for each pixel. More paths mean less noise from the simulator and a longer run.

## Scene

What is on the ground: its shapes, surfaces and materials.

## Seed

A number that fixes the random choices of a run. The same inputs and the same seed give the same result.

## Semantic class

The kind of thing a pixel shows, such as vehicle or ship. A class mask stores it for every pixel.

## SNR

Signal-to-noise ratio: how many times larger the wanted value is than the random scatter around it. Higher is cleaner.

## Spectrum

A value for each wavelength, such as the reflectance of a leaf from 400 to 2500 nm.

## SWIR

Short-wave infrared: light from about 1000 to 2500 nm, beyond what eyes see and beyond the near infrared.

## TOA reflectance

Top-of-atmosphere reflectance: the radiance at the sensor divided by the sunlight above the air, so that 1 is a perfectly white, level surface with no air. It is also called at-sensor reflectance.

## Transmittance

The share of light that gets through, here through the air, from 0 to 1.

## VNIR

Visible and near-infrared: light from about 400 to 1000 nm.

## Wavelength

The length of one wave of light. It sets the colour, for colours we see and ones we do not.

## Workspace

A folder that holds your projects.

## Zenith angle

The angle between a direction and straight up. A sun at 0 degrees zenith is overhead; at 90 it is on the horizon.

## Try it

In the Studio, on the **Set up** stage, open **Air**, **Light** and **Sensor** and find words from this page.

**Next:** [How to, task by task](../guides/README.md)
