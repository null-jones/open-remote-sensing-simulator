<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/brand/logo-dark.svg">
    <img src="docs/assets/brand/logo-light.svg" width="290" alt="ORSS">
  </picture>
  <br>
  Open Remote Sensing Simulator
</h1>

<p align="center">ORSS turns a 3D scene, an atmosphere and a sensor into the spectral image that the sensor would record from the air or from space.<br>Each pixel can carry labels: what is there, how much of it, and whether it is in shadow.</p>

<p align="center">
  <a href="https://github.com/null-jones/open-remote-sensing-simulator/releases"><img src="docs/assets/download/windows.svg" width="260" alt="Download for Windows"></a>
  <a href="https://github.com/null-jones/open-remote-sensing-simulator/releases"><img src="docs/assets/download/macos.svg" width="260" alt="Download for macOS"></a>
  <a href="https://github.com/null-jones/open-remote-sensing-simulator/releases"><img src="docs/assets/download/linux.svg" width="260" alt="Download for Linux"></a>
</p>

<p align="center"><b>There is no release yet.</b> Today ORSS <a href="#run-it-from-source">runs from source</a>. The buttons lead to a page that holds only data files so far.</p>

![A container ship loading at a quay in low sun: two mobile cranes, lorries, rows of coloured containers and their long shadows](docs/images/terminal-hero.webp)

*A made-up container terminal, simulated: four bands, 12 cm pixels at the centre.*

<table>
  <tr>
    <td width="50%"><img src="docs/images/terminal-nir.webp" alt="The same terminal and ship in near infrared false colour, with the grass corner in red"><br><em>Near infrared false colour, simulated.</em></td>
    <td width="50%"><img src="docs/images/terminal-classes.webp" alt="The same view as flat colours: containers orange, ship dark blue, cranes light blue, vehicles dark red, water olive"><br><em>The class label of each pixel: containers orange, ship dark blue, cranes light blue, vehicles dark red.</em></td>
  </tr>
</table>

The same ground from high up, three ways:

<table>
  <tr>
    <td width="33%"><img src="docs/images/terminal-aerial.webp" alt="The quay and ship seen at a slight slant, with sharp containers, cranes and lorries"><br><em>Aerial camera, 28 cm pixels, simulated.</em></td>
    <td width="33%"><img src="docs/images/terminal-legion.webp" alt="The same ground with softer detail: the ship, the stacks and the cranes are still told apart"><br><em>WorldView Legion, 0.34 m pan and 1.36 m colour, simulated.</em></td>
    <td width="33%"><img src="docs/images/terminal-sentinel2.webp" alt="The same ground as a few large blocks of colour: water dark, quay and stacks mottled"><br><em>Sentinel-2A, 10 m pixels, simulated.</em></td>
  </tr>
</table>

![Mean spectra of red and blue containers, the quay and the water in eight WorldView Legion bands; red rises above 600 nm](docs/images/terminal-spectra.svg)

*Mean spectra as WorldView Legion's bands record them, simulated.*

Every picture here and in the guides is what ORSS computes, from published 3D models ([credits](docs/images/CREDITS.md)), stretched for display only: white is the 99th percentile of apparent reflectance (at least 0.4), gamma 2.2. Nothing is retouched or sharpened. [`scripts/pictures.py`](scripts/pictures.py) makes them again.

**Pre-alpha.** No image has been compared with field or satellite measurements. Do not use the results as measurements.

## What you can do

| To | Start with |
|---|---|
| Know what it does, and cannot | [What ORSS does](docs/guides/what-orss-does.md) |
| Install it | [Install ORSS](docs/guides/install.md) |
| Make a first image | [First image](docs/guides/getting-started.md) |
| Learn the ideas: bands, pixels, atmosphere, noise | [All documentation](docs/README.md) |
| Imitate a satellite: Sentinel-2, Landsat 8, WorldView Legion, Wyvern Dragonette | [Sensor presets](docs/guides/sensors.md) |
| Describe your own sensor, 400 to 2500 nm | [Your own sensor](docs/guides/own-sensor.md), [all fields](docs/guides/specs.md) |
| Generate a car park, a lawn, a pool or a container terminal | [Make a scene](docs/guides/make-a-scene.md), [your own 3D model](docs/guides/own-model.md), [recipes](docs/guides/recipes.md) |
| Rebuild a real place | [OpenStreetMap](docs/guides/osm.md), [terrain](docs/guides/terrain.md) |
| Make labelled training images | [Training images](docs/guides/training-images.md), [datasets](docs/guides/datasets.md) |
| Work in Python, over HTTP or in a script | [Read the results](docs/guides/read-results.md), [command line](docs/guides/command-line.md), [HTTP API](docs/guides/http-api.md) |

Not possible yet: line-scanning cameras, thermal infrared, LiDAR, radar, clouds, and rendering on a graphics card.

## Run it from source

You need [git](https://git-scm.com) and [mise](https://mise.jdx.dev), which installs everything else. Type these into a terminal:

<!-- getting-started:begin -->
```bash
git clone https://github.com/null-jones/open-remote-sensing-simulator.git
cd open-remote-sensing-simulator
mise trust            # allow this repository's mise.toml
mise run setup
mise run studio-setup
mise run studio-build
mise exec -- uv run orss studio
```

The last command opens ORSS in your browser. Choose **Car park example**, press **Get data** (143 MB, once), then **Simulate**. [Step by step](docs/guides/getting-started.md).

If something is missing, `mise run doctor` says what; `mise run check` runs the tests.
<!-- getting-started:end -->

| System | From source today |
|---|---|
| macOS | Developed here |
| Linux | Tested on Ubuntu |
| Windows | [Tests pass](docs/guides/running.md#windows); no person has tried it yet |

## Can I trust it?

Each part is tested against published numbers, exact solutions or a second program. The whole chain is not: no simulated image has been compared with a real one. Every run lists its own doubts and records its inputs. [What is computed, and how it is tested](docs/science/README.md).

## Use it from a language model

ORSS has an [MCP server](docs/guides/mcp.md). [How to connect one](docs/guides/language-model.md). A model can write the scene, check it, run it and look at the picture, without access to your other files.

## Opening ORSS on a Mac

<details>
<summary>macOS will refuse the first release. What to do, and why.</summary>

ORSS is **not signed with an Apple Developer ID and not notarised**: the project does not pay for an Apple membership.

1. Open `ORSS-macos-arm64.dmg`, drag ORSS to Applications and double-click it there. Choose **Done**, not Move to Trash.
2. Within about an hour, open System Settings, **Privacy & Security**, choose **Open Anyway** and confirm with your password (on a managed Mac an administrator may be needed).

We have not tried these steps with a downloaded copy. [More](docs/guides/mac-app.md).

</details>

## Contributing

Start with [CONTRIBUTING.md](CONTRIBUTING.md); [how the project is run](docs/development/README.md) has the plan and the decisions.

## Licence and data

The code is under [Apache-2.0](LICENSE). Spectra, the measured sun, the gas table and the 3D models [keep their own terms](docs/guides/data.md#what-comes-with-orss). Every output names the ones it used, in `ATTRIBUTION.md`: keep that file with the images.

<details>
<summary>Credits</summary>

- **Material spectra**: a selection from [OpenSpecLib](https://github.com/null-jones/openspeclib): public domain, CC BY, ODC-By and CC0. SLUM spectra are under MPL-2.0, and so is a pack that holds them. ECOSTRESS spectra are from the ECOSTRESS Spectral Library, by courtesy of the Jet Propulsion Laboratory.
- **Measured sun**: TSIS-1 HSRS (LASP), CC BY 4.0.
- **Gas table**: calculated by ORSS from HITRAN line lists and ozone cross-sections (CC BY 4.0). HITRAN states no terms for calculated tables; cite it if you publish results.
- **3D models**: each names its author and licence, CC0 or CC BY 4.0 ([asset library](docs/development/ASSET_LIBRARY.md)).

</details>
