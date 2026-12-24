<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/brand/logo-dark.svg">
    <img src="docs/assets/brand/logo-light.svg" width="290" alt="ORSS">
  </picture>
  <br>
  Open Remote Sensing Simulator
</h1>

<p align="center">ORSS simulates the spectral images that an airborne or satellite camera would record of a 3D scene, with per-pixel labels.</p>

<p align="center">
  <a href="https://github.com/null-jones/open-remote-sensing-simulator/releases"><img src="docs/assets/download/windows.svg" width="260" alt="Download for Windows"></a>
  <a href="https://github.com/null-jones/open-remote-sensing-simulator/releases"><img src="docs/assets/download/macos.svg" width="260" alt="Download for macOS"></a>
  <a href="https://github.com/null-jones/open-remote-sensing-simulator/releases"><img src="docs/assets/download/linux.svg" width="260" alt="Download for Linux"></a>
</p>

<p align="center">There is no release yet: <a href="#run-it-from-source">run it from source</a>. The releases page holds only data files, which ORSS fetches itself.</p>

<p align="center"><sub>When there is one: the Mac download, <code>ORSS-macos-arm64.dmg</code>, holds an application (Apple silicon, macOS 14 or later). It is not signed or notarised, so macOS will refuse it the first time; <a href="#opening-orss-on-a-mac">what to do, and why</a>.</sub></p>

![A container ship loading at a quay in low sun: two mobile cranes, lorries, rows of coloured containers and their long shadows](docs/images/terminal-hero.webp)

*A made-up container terminal, simulated: four bands, 12 cm pixels at the centre.*

<table>
  <tr>
    <td width="50%"><img src="docs/images/terminal-nir.webp" alt="The same terminal and ship in near infrared false colour, with the grass corner in red"><br><em>Near infrared false colour, simulated.</em></td>
    <td width="50%"><img src="docs/images/terminal-classes.webp" alt="The same view as flat colours: containers orange, ship dark blue, cranes light blue, cars and lorries red, water olive"><br><em>The class label of each pixel: containers orange, ship dark blue, cranes light blue, cars maroon.</em></td>
  </tr>
</table>

The same ground from high up, three ways:

<table>
  <tr>
    <td width="33%"><img src="docs/images/terminal-aerial.webp" alt="The quay and ship seen at a slight slant, with sharp containers, cranes and lorries"><br><em>Aerial camera, 25 cm pixels, simulated.</em></td>
    <td width="33%"><img src="docs/images/terminal-legion.webp" alt="The same ground with softer detail: the ship, the stacks and the cranes are still told apart"><br><em>WorldView Legion, 0.34 m pan and 1.36 m colour, simulated.</em></td>
    <td width="33%"><img src="docs/images/terminal-sentinel2.webp" alt="The same ground as a few large blocks of colour: water dark, quay and stacks mottled"><br><em>Sentinel-2A, 10 m pixels, simulated.</em></td>
  </tr>
</table>

![Mean spectra of red, blue and green containers, the quay and the water, from the WorldView Legion bands](docs/images/terminal-spectra.svg)

*Mean spectra as WorldView Legion's bands record them, simulated.*

Every picture here and in the guides is what ORSS computes, from published 3D models ([credits](docs/images/CREDITS.md)), stretched for display only: white is the 99th percentile of apparent reflectance (at least 0.4), gamma 2.2. Nothing is retouched or sharpened. [`scripts/pictures.py`](scripts/pictures.py) makes them again.

**Pre-alpha.** No image has been compared with field or satellite measurements. Do not use the results as measurements.

## What it does

- **Takes a sensor, a scene and an atmosphere as YAML files.** Sensors have your own bands between 400 and 2500 nm, with optical blur and detector noise; presets cover Sentinel-2A, 2B, 2C, Landsat 8 and a 10 nm spectrometer. Scenes are shapes and meshes on flat ground or terrain, with worn and patched surfaces.
- **Writes spectral radiance, digital numbers and reflectance**, with labels such as class, instance, material abundance, shadow and height.
- **Works from** a browser Studio, the command line, an HTTP API, and an MCP server for language models.

It does not yet do: pushbroom cameras, thermal, LiDAR, SAR, glossy surfaces or GPU rendering, and there is no single command that builds a training dataset. A download brings the spectra, the measured sun and the gas table it needs; a source checkout fetches them with one command. [What is computed, and what is validated](docs/science/README.md).

## Opening ORSS on a Mac

No release is out yet; this is what the first one needs. ORSS is **not signed with an Apple Developer ID and not notarised**, because the project does not pay for an Apple developer membership, so macOS refuses it the first time:

1. Open `ORSS-macos-arm64.dmg`, drag ORSS to Applications and double-click it there. Choose **Done**, not Move to Trash.
2. Within about an hour, open System Settings, **Privacy & Security**, choose **Open Anyway**, then confirm again with your password (on a managed Mac an administrator may be needed).

We have not tried these steps with a downloaded copy. [Why this happens, and what ORSS does on a Mac](docs/guides/mac-app.md).

## Run it from source

You need git and [mise](https://mise.jdx.dev); mise installs the rest (Python, uv, ruff, Node, pnpm). It is developed on macOS and tested on Ubuntu in CI.

<!-- getting-started:begin -->
```bash
git clone https://github.com/null-jones/open-remote-sensing-simulator.git
cd open-remote-sensing-simulator
mise trust          # allow this repository's mise.toml, once per clone
mise run setup
mise run studio-setup
mise run studio-build
```

The car park example needs measured material spectra, which are not part of this repository. Fetch them, with the measured sun and the gas table (22 MB, [data on request](docs/guides/data.md)), then start the server:

```bash
mise exec -- uv run orss data get
```

```bash
mise exec -- uv run orss serve --workspace ~/orss-workspace
```

Open <http://127.0.0.1:8000/>. Without the spectra, choose **Flat site example**. The server finds the spectra by itself, and the asset library if its repository is checked out beside this one, and says what it found ([details](docs/guides/running.md#data-orss-serve-finds-by-itself)).

`mise run doctor` reports what is installed, `mise run check` runs the tests, and `mise exec -- uv run orss --help` lists the commands.
<!-- getting-started:end -->

The [getting-started page](docs/guides/getting-started.md) walks from here to a picture and a spectrum, in the Studio and on the command line.

## Links

- [Getting started](docs/guides/getting-started.md): a picture with a spectrum, step by step
- [Guides](docs/guides/README.md): sensors and scenes, datasets, language models, APIs
- [Science](docs/science/README.md): how an image is computed
- [Development](docs/development/README.md): how the project is run
- [Contributing](CONTRIBUTING.md)

## Licence and data

The code is under [Apache-2.0](LICENSE). Data keeps its source's licence, and every output records the spectra it used and their licences.

A download of ORSS brings three data sets, each under its own terms ([details](docs/guides/data.md#what-comes-with-orss); the full notices are in `THIRD-PARTY-NOTICES.txt` and behind About, Licences):

- **Material spectra**, a selection from [OpenSpecLib](https://github.com/null-jones/openspeclib): public domain, CC BY, ODC-By and CC0; SLUM spectra under MPL-2.0, in a file of their own; ECOSTRESS spectra under the ECOSTRESS Spectral Library's own terms, which ask for a citation and a credit ("from the ECOSTRESS Spectral Library, by courtesy of the Jet Propulsion Laboratory"). A pack that holds SLUM spectra is itself covered by MPL-2.0. See [materials](docs/science/physics/materials.md).
- **The TSIS-1 HSRS measured solar spectrum** (LASP), CC BY 4.0.
- **A gas absorption table** that ORSS calculated from HITRAN line lists and ozone cross-sections (CC BY 4.0). HITRAN states no terms for calculated tables; cite HITRAN if you publish results. ORSS passes on no HITRAN line list.

- **3D models** (cars, trees, buildings) are fetched when a scene needs them: the Studio has a button, the command line `orss data get models`. Each states its author and licence (CC0 or CC BY 4.0), and images that use them carry the credits in `ATTRIBUTION.md`. How they are made: [asset library](docs/development/ASSET_LIBRARY.md).
