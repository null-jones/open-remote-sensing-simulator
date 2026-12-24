---
title: Open Remote Sensing Simulator
hide:
  - navigation
  - toc
---

<div class="home-hero" markdown>

<img class="only-light" src="assets/brand/logo-light.svg" alt="ORSS" width="246" height="64">
<img class="only-dark" src="assets/brand/logo-dark.svg" alt="ORSS" width="246" height="64">

# Spectral images of 3D scenes, as a sensor would record them

<p class="home-lead">The Open Remote Sensing Simulator turns a scene, an atmosphere and a sensor
description into labelled imagery, for sensor design and machine-learning training data.</p>

<div class="downloads" markdown>
[Download for Windows](https://github.com/null-jones/open-remote-sensing-simulator/releases){ .md-button .md-button--primary }
[Download for macOS](https://github.com/null-jones/open-remote-sensing-simulator/releases){ .md-button .md-button--primary }
[Download for Linux](https://github.com/null-jones/open-remote-sensing-simulator/releases){ .md-button .md-button--primary }
</div>

<p class="home-note">The first release is being prepared, so there is nothing to download yet (the
releases page holds only data files, which ORSS fetches itself). The Mac download will not be signed or
notarised at first: [how to open it](https://github.com/null-jones/open-remote-sensing-simulator#opening-orss-on-a-mac).
Today ORSS runs from source: it is developed on macOS and tested on Ubuntu, not yet on Windows.</p>

[Run from source](getting-started.md){ .md-button }

</div>

<figure class="home-picture" markdown>
![A container ship loading at a quay in low sun: two mobile cranes, lorries, rows of coloured containers and their long shadows](images/terminal-hero.webp)
<figcaption>A made-up container terminal, simulated by ORSS. Pre-alpha: no image has been compared
with field or satellite measurements. <a href="images/CREDITS/">Credits</a>.</figcaption>
</figure>

<div class="home-gallery" markdown>

<figure markdown>
![The same terminal and ship in near infrared false colour, with the grass corner in red](images/terminal-nir.webp)
<figcaption>Near infrared false colour, simulated.</figcaption>
</figure>

<figure markdown>
![The same view as flat colours: containers orange, ship dark blue, cranes light blue, water olive](images/terminal-classes.webp)
<figcaption>The class label of each pixel.</figcaption>
</figure>

</div>

## Four ways in

<div class="home-ways" markdown>

<div markdown>

### Simulate a sensor

Write your own bands, ground pixel size, blur and noise as a YAML file, or start from a preset.

[Describe a sensor and a scene](specs.md)

</div>

<div markdown>

### Make training images

Image chips with per-pixel labels: class, instance, material abundance, shadow and height.

[Datasets and image chips](datasets.md)

</div>

<div markdown>

### Use it from a language model

An MCP server lets a model write the documents, check them and run a simulation.

[The MCP server](mcp.md)

</div>

<div markdown>

### Understand the science

What is computed, with its equations, references and limits, and the tests behind it.

[How an image is computed](science/README.md)

</div>

</div>
