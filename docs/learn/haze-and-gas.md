# Haze and gas: the atmosphere

**At the end:** you know what the air takes from the light and what it adds.

What does the air do to the light on its way to a satellite?

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../images/learn/air-dark.svg">
  <img src="../images/learn/air-light.svg" alt="Two charts from 400 to 2500 nanometres, each for clear and for hazy air. Above, the share of light that passes straight down and up again: about 60 percent of green light in clear air and 25 percent in hazy air, more at longer wavelengths, and almost nothing in the water vapour bands near 1400 and 1900 nanometres. Below, the light the air adds, as reflectance: about 14 percent at 400 nanometres, falling to about 1 percent at 900.">
</picture>

Above, the share of light that passes straight down and up again, for clear and hazy summer air. Below, the light the air adds, written as the reflectance that would look as bright.

<sub>Sun: TSIS-1 HSRS (LASP), CC BY 4.0. Gases: calculated by ORSS from HITRAN.</sub>

## The air takes

Sunlight goes down to the ground and up to the satellite, so it crosses the air twice. On the way, some of it is lost.

- **Gases absorb** certain wavelengths. In the upper chart, oxygen and water vapour cut narrow gaps. Near 1400 and 1900 nm almost nothing gets through.
- **Molecules and dust scatter** light into other directions. [Molecules](glossary.md#rayleigh-scattering) scatter blue light most, which is why the sky is blue. Dust and droplets, called [aerosol](glossary.md#aerosol-optical-depth), make haze.

The share that passes is the [transmittance](glossary.md#transmittance). In the upper chart, at 550 nm (green) about 60 percent passes in clear air and about 25 percent in hazy air. Hazy air is the dashed line.

The thickness of the haze is given by the aerosol optical depth: a bigger number means more haze.

## The air adds

Some sunlight is scattered straight into the camera before it reaches the ground. This is [path radiance](glossary.md#path-radiance). It makes dark things look brighter and washes out contrast.

The lower chart shows it as a reflectance. At 400 nm (violet) it is about 14 percent in clear air, as much as a dark surface itself. At 900 nm it is under 1 percent. This is why blue images look pale and infrared images look crisp.

## What ORSS computes, and what not

ORSS treats the air as flat layers. Gas absorption comes from a table computed from measured line data, and the run says so if the table is not there ([gas absorption](../science/physics/gas-absorption.md)). Clouds are not simulated.

## Try it

In the Studio, open the **Set up** stage. Under **Air**, choose **Clear**, simulate, then choose **Hazy** and simulate again. On the **Look** stage, click the same dark pixel in both pictures and compare the **At-sensor reflectance**.

**Next:** [Pixel size, mixed pixels and blur](pixels.md)
