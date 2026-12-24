# Labels

**At the end:** you know what ORSS can tell you about each pixel, and which label suits which job.

A real picture does not say what is in it. A simulated one can, because ORSS built the scene.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../images/learn/labels-dark.svg">
  <img src="../images/learn/labels-light.svg" alt="A simulated car park seen from above, four times. First the picture as a camera sees it. Then the same picture with one flat colour for each class: cars, paving, plants, kerbs. Then a grey picture that is white where the pixel is asphalt. Then one that is white where the pixel lies in shadow.">
</picture>

One simulated car park and three of its labels, on the same pixels.

<sub>3D models: Comrade1280, Daniel Zhabotinsky and Sebastian ramirez muñoz, CC BY 4.0, changed; others CC0.</sub>

## What you can ask for

Each label is an extra picture of the same size. You list them in the run file as `outputs`.

| You want to | Ask for | What one pixel holds |
|---|---|---|
| find kinds of thing | `class_mask` | a number for its [class](glossary.md#semantic-class): car, tree, road |
| count and separate things | `instance_mask` | the number of the object in it |
| find what a surface is made of | `material_id` | the material that covers most of it |
| unmix pixels | `abundance` | the share of each material |
| handle shade | `shadow_fraction` | the share of the pixel in shadow |
| measure height | `height` | the height of what is seen, in metres |

See [products](../guides/products.md) for how to read them.

## One class, or shares

A pixel on the edge of a car holds car and road. `class_mask` must pick one. `abundance` keeps both, for example 0.6 and 0.4. That is the [abundance](glossary.md#abundance) of a [mixed pixel](glossary.md#mixed-pixel). Use shares when you train a model to unmix. Use classes to train one that names things.

## Labels are not blurred

The camera blurs the picture. The labels stay sharp, because they describe the ground. So at an edge the picture is soft and the label jumps.

## For training sets

ORSS can cut many such pictures and labels into a [dataset](../guides/datasets.md), with boxes and outlines for vehicles. Each [chip](glossary.md#chip) is one small picture with its labels.

## Try it

Add `class_mask` and `abundance` to `outputs` in a run file, run it, and open `product.zarr`.

**Next:** [Glossary](glossary.md)
