# Get the data

ORSS gets the data it uses itself. One command fetches everything that is missing and that ORSS can fetch (in a checkout, put `mise exec -- uv run` before it):

```bash
orss data get
```

It lists what, how large, from where and under what terms, gives the total (about 150 MB the first time), asks once, and shows one progress line. What is there already is not fetched again. If one thing fails the others go on; the summary says what failed, and the same command goes on with it. The Studio server offers the same over HTTP (`/data`), and a running server uses new data at once.

| Data | Gives |
|---|---|
| `openspeclib` | the material spectra of the car park and other library materials |
| `solar` | the measured sun (TSIS-1 HSRS), from LASP. Without it the sun is a black body |
| `gas-table` | gas absorption. It comes with ORSS where a release includes it; see below |
| `ozone` | only goes into building the gas table |

| Command | Does |
|---|---|
| `orss data list` | what is there, what is missing, size, licence |
| `orss data get NAME` | fetches one; `--yes` does not ask |
| `orss data import NAME FOLDER` | installs files you fetched on another computer, with the same checks |
| `orss data remove NAME` | deletes what ORSS installed, for `gas-table` also the downloaded lines; asks first |

Add `--json` for machines.

## The gas table

If your copy of ORSS has no gas table, you can build one. It needs the `gas-table` extra and your own HITRAN account: register (free) at <https://hitran.org>, copy the key from your profile page into `~/.config/orss/hitran_api_key`, and `chmod 600` that file (or set `HITRAN_API_KEY`). Then:

```bash
orss data get gas-table
```

It fetches the ozone file and the line lists (about 140 MB), builds for about 30 minutes, checks the table and puts it in the data folder. Interrupted, it goes on from where it was. The key is sent to hitran.org only. What the table is derived from, and how it may be used, is in [gas-table-build.md](../science/physics/gas-table-build.md).

## Which data a run uses

`orss run`, `check`, `serve` and `mcp` look in the same order, and say which sun and gas table they took: the variable (`ORSS_SOLAR_SPECTRUM`, `ORSS_GAS_TABLE`, `ORSS_MATERIAL_PACK`, `ORSS_OPENSPECLIB_DIR`), a checkout's `data/`, the data folder, then what came with ORSS. An empty variable means none. **If you had a measured sun or a gas table in place but no variable set, `run` and `check` now use it, so their results differ from before.**

## Good to know

- **Cut off?** Run the command again: it goes on where it stopped.
- **No internet on this computer?** Download the files from their publisher on another one, copy them here, then `orss data import NAME FOLDER`.
- **Checked:** https from the listed hosts only; size and SHA-256 are compared before a file is used.
- **Terms differ** by data set and file, and `get` shows them; citations are in `orss data list --json`. In `ecosis.parquet` a third of the datasets state no licence and some are share-alike or non-commercial; the default material pack holds none of those.

The data folder is in [running.md](running.md#an-installed-orss).
