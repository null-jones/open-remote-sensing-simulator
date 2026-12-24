# Get the data

**At the end:** you have everything a scene needs: measured spectra, the sun, the gas table and 3D models.

## What comes with ORSS

A download of ORSS brings the data a run uses, so it needs no network:

| Data | Gives | Size | Terms |
|---|---|---|---|
| `spectra` | the material spectra of the car park and other library materials, and leaf transmittances | 0.6 MB | by file: public domain, CC BY, ODC-By and CC0; SLUM under MPL-2.0; ECOSTRESS under the library's own terms |
| `solar` | the measured sun (TSIS-1 HSRS v2, 0.1 nm). Without it the sun is a black body | 2.4 MB | CC BY 4.0 |
| `gas-table` | gas absorption, a table ORSS calculated from HITRAN lines and ozone cross-sections. Without it there is none | 18.8 MB | HITRAN states no terms for calculated tables; published with its citation. The ozone part is CC BY 4.0 |

Each file has a notice beside it with the citations and what was changed; the same texts are in `THIRD-PARTY-NOTICES.txt` and behind **About, Licences** in the Studio. ORSS's Apache-2.0 licence does not cover the data. A run that used the sun or the table names it in its provenance and in `ATTRIBUTION.md`.

## Get what is missing

A source checkout and a `pip` install do not bring the data (and a file can be deleted). One command fetches what is missing from the release `data-v1` of ORSS, 22 MB (in a checkout, put `mise exec -- uv run` before it):

```bash
orss data get
```

It lists what, how large, from where and under what terms, gives the total, asks once, and shows one progress line. What is there already is not fetched again. If one thing fails the others go on; the summary says what failed, and the same command goes on with it. The Studio server offers the same over HTTP (`/data`), and a running server uses new data at once.

Extras are fetched only by name:

| Data | Gives |
|---|---|
| `openspeclib` | all of OpenSpecLib 0.3.0 (148 MB), to build packs of your own |
| `ozone` | the ozone cross-sections (12.5 MB), only to build a gas table of your own |

| Command | Does |
|---|---|
| `orss data list` | one line each: name, state, size, what for; `--long` adds folders, licences, notices and what is in use |
| `orss data get NAME` | fetches one; `--yes` does not ask |
| `orss data import NAME FOLDER` | installs files you fetched on another computer, with the same checks |
| `orss data remove NAME` | deletes what ORSS installed, for `gas-table` also the downloaded lines; asks first |

Add `--json` for machines.

## 3D models

Cars, trees and buildings in scenes are [published 3D models](recipes.md#published-models). ORSS fetches the ones a scene needs, when you ask. In the Studio press **Get data and models** (or **Get models**). On the command line:

```bash
orss data get models --scene scene.yaml       # or --dataset dataset.yaml
```

It lists them with their size, authors and licences, and asks. Without a network, `ORSS_PUBLISHED_MODELS=off` uses simple shapes instead.

<details markdown="1">
<summary>A gas table of your own</summary>

You do not need one: ORSS brings its table. To build one anyway you need the `gas-table` extra and your own HITRAN account: register (free) at <https://hitran.org>, copy the key from your profile page into `~/.config/orss/hitran_api_key`, and `chmod 600` that file (or set `HITRAN_API_KEY`). Then:

```bash
orss data get gas-table --build
```

It fetches the ozone file and the line lists (about 140 MB), builds for about 30 minutes, checks the table and puts it in `hitran/` in the data folder, where it is used before the one ORSS brings. Interrupted, it goes on from where it was. The key is sent to hitran.org only. What a table is derived from is in [building the gas table](../science/physics/gas-table-build.md).

</details>

## Which data a run uses

ORSS finds what you fetched by itself, and says which sun and gas table it took. The order it looks in, and how to choose another file, are in [Running a simulation](running.md#data-orss-finds-by-itself). An empty variable, such as `ORSS_GAS_TABLE=`, means none.

## Good to know

- **Cut off?** Run the command again: it goes on where it stopped.
- **No internet on this computer?** Download the files from their publisher on another one, copy them here, then `orss data import NAME FOLDER`.
- **Checked:** https from the listed hosts only; size and SHA-256 are compared before a file is used.
- **Terms differ** by data set and file, and `get` shows them; citations are in `orss data list --json`. In `ecosis.parquet` a third of the datasets state no licence and some are share-alike or non-commercial; the default material pack holds none of those.

The data folder is in [Running a simulation](running.md#an-installed-orss).

**Next:** [Fix a problem](troubleshooting.md)
