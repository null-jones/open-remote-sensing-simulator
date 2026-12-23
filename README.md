# Open Remote Sensing Simulator (ORSS)

ORSS computes the spectral images that an airborne or satellite camera would record of a 3D scene, from descriptions of the scene, the atmosphere and the sensor. Each image comes with per-pixel labels, for sensor design studies and machine-learning training data.

![A car park seen from above, simulated by ORSS: parked box-shaped cars, worn asphalt, grass, trees and shadows](docs/images/car-park-simulated.png)

![Spectra of four pixels, 450 to 900 nm: grass, concrete, asphalt and a blue car](docs/images/car-park-spectra.svg)

Both pictures are simulated, from the car park that ORSS generates. The spectra are from [the getting-started path](docs/guides/getting-started.md); the grass uses a measured spectrum, the other three use typed-in curves.

**Pre-alpha.** No image has been compared with field or satellite measurements. Do not use the results as measurements.

## What works today

- **Sensors** as a YAML file: your own bands (400 to 2500 nm), a frame camera or a ground pixel size, optical blur and detector noise. Presets for Sentinel-2A, 2B, 2C, Landsat 8 and a generic 10 nm spectrometer.
- **Scenes** as a YAML file: shapes and meshes on flat ground or an elevation file, with worn and patched surfaces. Recipes write a car park or a lawn from a few numbers.
- **Atmosphere** with multiple scattering.
- **Outputs**: radiance, digital numbers, reflectance, and labels such as class, instance, material abundance, shadow and height.
- **Interfaces**: command line, Web Studio, HTTP API, and an MCP server for language models.

The renderer is ORSS's own path tracer on Intel Embree. It passes [27 tests on scenes whose answers are known](docs/science/validation/l1-report.md); that tests the arithmetic, not realism.

## What does not work yet

- Gas absorption (water vapour, oxygen, ozone) is missing unless you build a table from HITRAN lines yourself.
- The sun is a black body unless you fetch a measured solar spectrum.
- Surfaces are matte; there is no gloss.
- Car paint has no measured spectra; vehicle colours are typed-in curves.
- One command that builds a whole training dataset.
- Pushbroom cameras, thermal, LiDAR, SAR, and GPU rendering.

[running.md](docs/guides/running.md#limits) says more about what limits an image.

## Install and start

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

The car park example needs measured material spectra, about 150 MB that are not part of this repository. Put [these five files](docs/guides/getting-started.md#2-get-the-spectra) in `data/openspeclib/v0.3.0/`, then:

```bash
mise exec -- uv run orss serve --workspace ~/orss-workspace
```

Open <http://127.0.0.1:8000/>. Without the spectra, choose **Flat site example**. The server finds the spectra by itself, and the asset library if its repository is checked out beside this one, and says what it found ([details](docs/guides/running.md#data-orss-serve-finds-by-itself)).

`mise run doctor` reports what is installed, `mise run check` runs the tests, and `mise exec -- uv run orss --help` lists the commands.
<!-- getting-started:end -->

The [getting-started page](docs/guides/getting-started.md) walks from here to a picture and a spectrum, in the Studio and on the command line.

## Where to go next

| You are | Start with |
|---|---|
| A remote-sensing scientist who wants to simulate a sensor | [Describing sensors, scenes and atmospheres](docs/guides/specs.md) |
| A machine-learning engineer who wants labelled images | [Datasets and image chips](docs/guides/datasets.md) |
| Using a language model | [The MCP server](docs/guides/mcp.md) |
| Contributing | [CONTRIBUTING.md](CONTRIBUTING.md) |

Every page is listed in the [documentation index](docs/README.md).

## Licence and data

The code is under [Apache-2.0](LICENSE). Data keeps its source's licence, and every output records the spectra it used and their licences.

- **Spectra** come from [OpenSpecLib](https://github.com/null-jones/openspeclib), which you download. The material packs ORSS builds from it include spectra under the ECOSTRESS Spectral Library's own terms of use, which ask for a citation, and SLUM spectra under MPL-2.0. A pack records both notices; keep them if you pass a pack on. A pack that holds SLUM spectra is itself a file covered by MPL-2.0. See [materials](docs/science/physics/materials.md).
- **ORSS bundles no HITRAN lines and no TSIS-1 HSRS solar spectrum.** Each user fetches those.
- **3D models** are in a separate [asset library](docs/development/ASSET_LIBRARY.md), private at present. Models built by this project are licensed CC BY 4.0. Images that use them carry the credits in `ATTRIBUTION.md`.

## How this project is developed

ORSS is built by AI development agents working on small work packages, reviewed independently before they merge. See [ORCHESTRATION.md](docs/development/ORCHESTRATION.md).
