# Releases and the release folder

A download of ORSS will be a folder with its own Python and the locked packages, so that its user needs nothing installed ([ADR-0008](adr/0008-releases.md)). **No download is published yet.** This page is for building the folder yourself and for [the release workflow](#the-release-workflow).

```bash
mise run studio-setup
mise run release-folder
```

The result is in `build/release/`: the folder `orss/`, the archive `ORSS-<system>.tar.gz` (Windows: `.zip`) and its `.sha256`. It runs where it is put. It can be moved, renamed or made read-only.

| Command | Does |
|---|---|
| `orss/orss-studio` | opens the Studio in the browser, starting ORSS if it is not running (`orss/orss studio`) |
| `orss/orss run …`, `orss/orss serve` | the command line |
| `orss/orss data list` | what data ORSS can use, and the user's data folder, where `orss data get` puts it |

The folder holds no data: nothing is written into it, and the workspace (`~/ORSS`), data, caches and logs are in the user's own folders ([ADR-0008, 6.4](adr/0008-releases.md#64-where-things-live)).

## What the first download shows on macOS

Nothing is published yet. The folder is **not signed or notarised**, so on a Mac that received the archive through a browser, mail or AirDrop, expect macOS to say that Apple cannot check it for malicious software, and to refuse it. The way past is System Settings, Privacy & Security, **Open Anyway**, after a first try. We have **not tried a downloaded copy**: what exactly macOS shows for a folder of this kind, and whether it asks once or for each of its programs and libraries, is not known. A folder built on the same Mac is not affected. Signing is a later package (WP-2.14g), and until then a download should say this beside its link. Do not turn a protection of the system off.

| | |
|---|---|
| Systems | macOS on Apple silicon (14 or later), Linux x86_64 (glibc 2.28 or later), Windows x64. It is built for the system the command runs on. On Windows the launchers are `orss.cmd` and `orss-studio.cmd`; **no Windows folder has been built yet** |
| Needs | the pinned [Rust toolchain](rust.md), a network for the first build |
| Python | [python-build-standalone](https://github.com/astral-sh/python-build-standalone), at the version and SHA-256 written in `scripts/build_release.py` |
| Packages | those of `uv.lock` for the `solar` extra, without development packages, each with its hash checked; `orss` and `orss-core` built from the checkout |
| Left out | Tk, pip, the C headers, the standard library's tests, and pyarrow's Flight and S3 parts. Its Substrait part stays, because pyarrow's core links it. Whole files only: no binary is changed |
| Notices | `THIRD-PARTY-NOTICES.txt`, from what is in the folder. A package without a licence text, with a licence that is not allowed, or with a bundled library that no text names stops the build, except for the known gaps listed in `scripts/notices.py`. The points that [ADR-0008, section 4](adr/0008-releases.md#4-licences) leaves open are still open |
| Limits | the build fails if the folder or the archive grows past the sizes in `scripts/build_release.py` |

The archive has fixed times, owners and modes: two builds of one commit on one computer differ only if a tool or a package does. Signing and the installers are later packages (WP-2.14g to i).

**Updating the private Python.** Change `PYTHON_VERSION` (with `mise.toml`) and `PYTHON_RELEASE`, and copy the SHA-256 of each archive from the release's `SHA256SUMS`.

**Test.** `tests/test_release_folder.py` builds the folder, unpacks it at another path, makes it read-only and uses it with an empty environment: a run, `orss studio` with a job and a quit, and `orss data list`. It takes some minutes:

```bash
mise exec -- uv run pytest -m external --no-cov tests/test_release_folder.py
```

With `ORSS_RELEASE_ARCHIVE` set to the path of an archive, it tests that file and builds nothing.

**Linux.** `orss-core` is built for `manylinux_2_28`, which the build of a wheel refuses on a system with a newer C library: build in a `manylinux_2_28` container, as the workflow does. No Linux build has been run yet.

## The release workflow

`.github/workflows/release.yml` is **started by hand**, never by a push or a tag ([ADR-0008, 6.1](adr/0008-releases.md#61-the-workflow)). It asks for the version, which must equal `__version__` in `src/orss/__init__.py`, and has two switches, both on: `dry_run`, and `windows`.

```bash
gh workflow run release.yml -f version=0.1.0.dev0                  # rehearsal: builds and tests, creates nothing
gh workflow run release.yml -f version=0.1.0 -f dry_run=false      # a draft release, from main only
```

With `windows` on, a failure of the Windows build or smoke test means no draft. With `-f windows=false` the two Windows jobs are skipped, the release has two downloads, and its text says that there is no Windows file.

A release that is drafted also needs a version without `.dev` and an entry `## 0.1.0` in `CHANGELOG.md` (rename `Unreleased` then), which becomes the text of the release page. The workflow creates a **draft**; publishing is a click by the owner. Leave "Set as the latest release" ticked then.

| Job | What it does | Limit (min) | Guess (min) |
|---|---|---|---|
| version | the input against the code, and the rules above | 5 | 1 |
| check | `mise run check`, as CI | 45 | 25 to 31 |
| build, one each for macOS arm64, Linux x64 (in `manylinux_2_28`), Windows x64 | the Studio, `orss-core`, the folder, the archive and its `.sha256` | 30, 30, 40 | 8 to 12, 8 to 12, 12 to 18 |
| smoke, one for each | [the smoke test](#the-smoke-test) on a machine that built nothing (`macos-15`, `ubuntu-22.04`, `windows-2025`) | 15 | 3 to 6 |
| assemble | the three sums, `SHA256SUMS`, a CycloneDX list of the Python packages, the text of the page | 10 | 2 |
| draft release | only with `dry_run` off, from main: sums compared again, attestation, draft | 10 | 1 |

A rehearsal is about **30 to 40 minutes** from start to end (the check and the builds run side by side; runners may queue) and **about 75 runner minutes**. These are guesses from the steps; no run has been made. On a public repository GitHub's standard runners cost nothing. In a private one Windows minutes count twice and macOS minutes ten times.

**What it may do.** It reads the repository; only the draft job may write (contents, and the two permissions an attestation needs), and that job checks out nothing and runs none of the repository's code. No secrets. No cache is read or written, so a pull request cannot put anything into a download. The inputs reach shell lines only as environment variables. Actions are pinned by commit, the Linux image by digest, `rustup-init` and the private Python by SHA-256.

### The smoke test

```bash
python scripts/smoke_release.py build/release/ORSS-macos-arm64.tar.gz --expect-version 0.1.0.dev0
```

It compares the archive with its `.sha256`, unpacks it into a path with spaces and an accent, checks that `LICENSE`, `NOTICE` and `THIRD-PARTY-NOTICES.txt` are there, cuts the network, and then, with an empty home and the folder read-only (macOS and Linux): `orss --version`; a preview of the car park, with the data of the folder, its mean radiance in each band against `scripts/smoke_reference.json`; `orss studio`, its page, and a quit. Nothing in the folder may have changed.

**The network** is cut by `sandbox-exec` (macOS), a network namespace (Linux, needs `sudo`) or a firewall rule for the folder's `python.exe` (Windows, needs an administrator), and a probe checks that nothing outside is reached. `--isolate none` leaves it as it is.

**The tolerance is 1 % of each band.** The seed of the run is fixed, and a second run, also with the Python core instead of the Rust one, gave the same bits on macOS. Other systems may round differently; by how much is not yet measured. A different random stream moves these means by 7 to 11 % (standard deviation over 8 seeds, which also draw other cars), so 1 % allows rounding and catches a changed stream, missing data or a wrong unit. The reference is what ORSS itself computed: it is a regression test, not a validation. When the physics or the data change on purpose, build the folder and write it again with `--write-reference`.

It does not try: cancelling a job, a browser, `orss doctor`, a second system version (`macos-26`, Windows on ARM, Rocky 8) or removing the download ([ADR-0008, 6.2](adr/0008-releases.md#62-the-smoke-test) lists these).

## Open points of ADR-0008

| Point | Now |
|---|---|
| What starts a release (6.1) | a manual start, not a tag. The tag `v<version>` is made when the draft is published, on the commit that was built |
| Rehearsals (6.1) | `dry_run`, not an `rc` tag |
| PyPI (6.1, step 7; question 5) | not in the workflow |
| Signing (question 3) | not done: the downloads are unsigned, and the release page says so |
| SBOM and attestation (section 5) | a CycloneDX file from the lock (the Python packages only, not the Rust crates or the Studio's) and a build attestation of the three archives |
| Windows form (section 1) | a `.zip` with `.cmd` launchers, until the installer of WP-2.14i |

**`releases/latest`.** GitHub's latest release is the newest one that is neither a draft nor a pre-release, whatever it holds. On 2026-12-23 it is `models-v1` (the web address and the API both), because the data releases are ordinary releases. So **no page may link to `releases/latest` yet**; the download buttons open the list of releases. To make `latest` mean the program: publish the first ORSS release with "Set as the latest release", and create every later data release with that box unticked (`gh release create … --latest=false`). Marking data releases as pre-releases also works and does not break their downloads, which go by tag.

**Until the first release** the README and the first page of the site say that there is no download, that the releases page holds data files which ORSS fetches itself, and how to run from source. When the first release is out, they should also say that it is unsigned and what macOS and Windows then show.
