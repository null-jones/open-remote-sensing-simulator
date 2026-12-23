# Data on request

The car park and other library materials need measured spectra, which ORSS does not ship. It fetches them when you ask, about 150 MB:

```bash
mise exec -- uv run orss data get openspeclib
```

It says where from, how much, under what licence and where to, and asks before it downloads. After that `orss run` and `orss serve` find the spectra with no setting; restart a server that is running. With an installed ORSS the command is `orss data get openspeclib`.

```text
$ orss data list
Fetched by `orss data get NAME`
  openspeclib  missing  147.9 MB  OpenSpecLib 0.3.0 material spectra
      for: measured reflectances; the car park and other library materials need them
      licence: mixed, by file (public domain, CC BY, MPL-2.0, ECOSTRESS terms, EcoSIS per dataset)
      in: ~/Library/Application Support/ORSS/openspeclib/v0.3.0
Fetch these yourself
  solar  missing  TSIS-1 HSRS measured solar spectrum (2.4 MB)
  ...
```

| Command | Does |
|---|---|
| `orss data list` | what is there, what is missing, size, licence |
| `orss data get NAME` | downloads; `--yes` does not ask |
| `orss data import NAME FOLDER` | installs files you fetched on another computer, with the same checks |
| `orss data remove NAME` | deletes what was fetched; asks first |

Add `--json` for machines.

- **Cut off?** Run the command again: it goes on where it stopped.
- **No internet on this computer?** Download the five `.parquet` files from the [release page](https://github.com/null-jones/openspeclib/releases/tag/v0.3.0) on another one, copy them here, then `orss data import openspeclib FOLDER`.
- **Checked:** https only, from GitHub only; each file's size and SHA-256 are compared before it is used. Nothing about you or your computer is sent.
- **Licences differ** by file, some ask for a citation, and some EcoSIS datasets are non-commercial or state no licence. `get` lists each one.

The data folder is in [running.md](running.md#an-installed-orss). A checkout's own `data/openspeclib/` and the variables `ORSS_OPENSPECLIB_DIR` and `ORSS_MATERIAL_PACK` win over it.
