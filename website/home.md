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

<p class="home-lead">ORSS shows what a camera on a drone or a satellite would record of a place that exists
only in a computer. Each pixel comes with the truth about what is there.
<a href="what-orss-does/">What it does, and cannot do</a>.</p>

<div class="downloads" markdown>
[Download for Windows](https://github.com/null-jones/open-remote-sensing-simulator/releases){ .md-button .md-button--primary }
[Download for macOS](https://github.com/null-jones/open-remote-sensing-simulator/releases){ .md-button .md-button--primary }
[Download for Linux](https://github.com/null-jones/open-remote-sensing-simulator/releases){ .md-button .md-button--primary }
</div>

<p class="home-note">The first release is being prepared, so there is nothing to download yet (the
releases page holds only data files, which ORSS fetches itself). The Mac download will not be signed or
notarised at first: [how to open it](https://github.com/null-jones/open-remote-sensing-simulator#opening-orss-on-a-mac).
Today ORSS runs from source: it is developed on macOS and tested on Ubuntu. On Windows the tests pass,
but no person has tried it there yet.</p>

[Install ORSS](install.md){ .md-button }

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
![The same view as class labels with a legend: containers orange, ship navy, cranes pink, vehicles yellow, water blue, ground grey](images/terminal-classes.webp)
<figcaption>The class label of each pixel.</figcaption>
</figure>

</div>

## Four ways in

<div class="home-ways" markdown>

<div markdown>

### Make your first image

A simulated car park and the colours of its grass, in your web browser.

[Your first image](getting-started.md)

</div>

<div markdown>

### Understand what it computes

What happens to the light from the sun to the sensor, with references and limits.

[How an image is computed](science/README.md)

</div>

<div markdown>

### Make training images

Small images that each come with the truth per pixel: object, material, shadow and height.

[Make training images](training-images.md)

</div>

<div markdown>

### Can I trust it?

What has been tested and against what. No image has been compared with a real one.

[What is checked](science/README.md#validation-and-what-is-not-validated)

</div>

</div>
