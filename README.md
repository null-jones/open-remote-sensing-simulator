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

<p align="center">There is no release yet: <a href="#run-it-from-source">run it from source</a>.</p>

![A car park seen from above, simulated by ORSS: parked box-shaped cars, worn asphalt, grass, trees and shadows](docs/images/car-park-simulated.png)

*Simulated by ORSS from a car park that it generates. The cars are simple shapes.*

<!-- Showcase picture: change only the file name, alt text and caption above. If it shows CC BY models, add one credit line here:
<sub>3D models: TITLE by AUTHOR, CC BY 4.0.</sub>
-->

**Pre-alpha.** No image has been compared with field or satellite measurements. Do not use the results as measurements.

## What it does

- **Takes a sensor, a scene and an atmosphere as YAML files.** Sensors have your own bands between 400 and 2500 nm, with optical blur and detector noise; presets cover Sentinel-2A, 2B, 2C, Landsat 8 and a 10 nm spectrometer. Scenes are shapes and meshes on flat ground or terrain, with worn and patched surfaces.
- **Writes spectral radiance, digital numbers and reflectance**, with labels such as class, instance, material abundance, shadow and height.
- **Works from** a browser Studio, the command line, an HTTP API, and an MCP server for language models.

It does not yet do: pushbroom cameras, thermal, LiDAR, SAR, glossy surfaces or GPU rendering, and there is no single command that builds a training dataset. Gas absorption and a measured solar spectrum need data that you fetch yourself. [What is computed, and what is validated](docs/science/README.md).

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

The car park example needs measured material spectra, about 150 MB that are not part of this repository. Fetch them with `mise exec -- uv run orss data get openspeclib` ([data on request](docs/guides/data.md)), or put [the five files](docs/guides/getting-started.md#2-get-the-spectra) in `data/openspeclib/v0.3.0/` yourself, then:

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

- **Spectra** come from [OpenSpecLib](https://github.com/null-jones/openspeclib), which you download. The material packs ORSS builds from it include spectra under the ECOSTRESS Spectral Library's own terms of use, which ask for a citation, and SLUM spectra under MPL-2.0. A pack records both notices; keep them if you pass a pack on. A pack that holds SLUM spectra is itself a file covered by MPL-2.0. See [materials](docs/science/physics/materials.md).
- **ORSS bundles no HITRAN lines and no TSIS-1 HSRS solar spectrum.** Each user fetches those.
- **3D models** are in a separate [asset library](docs/development/ASSET_LIBRARY.md), not public yet. Models built by this project are licensed CC BY 4.0. Images that use them carry the credits in `ATTRIBUTION.md`.
