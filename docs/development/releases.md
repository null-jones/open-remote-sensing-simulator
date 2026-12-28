# Releases and the release folder

A download of ORSS will be a folder with its own Python and the locked packages, so that its user needs nothing installed ([ADR-0008](adr/0008-releases.md)). **No download is published yet.** This page is for building the folder yourself and for [the release workflow](#the-release-workflow).

```bash
mise run studio-setup
mise run release-folder
```

The result is in `build/release/`: the folder `orss/`, the download `ORSS-<system>.tar.gz` (Windows: `.zip`; macOS: `.dmg`, and `ORSS.app` beside it) and its `.sha256`. It runs where it is put. It can be moved, renamed or made read-only.

| Command | Does |
|---|---|
| `orss/orss-studio` | opens the Studio in the browser, starting ORSS if it is not running (`orss/orss studio`) |
| `orss/orss run …`, `orss/orss serve` | the command line |
| `orss/orss data list` | what data ORSS can use, and the user's data folder, where `orss data get` puts it |

The folder holds no data: nothing is written into it, and the workspace (`~/ORSS`), data, caches and logs are in the user's own folders ([ADR-0008, 6.4](adr/0008-releases.md#64-where-things-live)).

## The macOS application

`ORSS-macos-arm64.dmg` holds `ORSS.app`, a link to Applications, a `Licences` folder (`LICENSE`, `NOTICE`, `THIRD-PARTY-NOTICES.txt`) and, while it is unsigned, `Read me first.txt`. The application is the release folder under `Contents/Resources/orss` (nothing twice), a small compiled program (`packaging/macos/stub.c`), a start script (`packaging/macos/launch.py`), the icon made from the logo and `Info.plist`. `scripts/mac_app.py` puts it together.

| | |
|---|---|
| Double-click | the program runs `orss studio` in a process of its own, waits for the browser to be opened and ends. A second double-click opens the running Studio. **Quit ORSS** in the Studio ends it |
| Another version running | after an update the old Studio may still run, also with its files exchanged under it. A dialog names both versions, says that running work will stop, and offers **Quit the old one** or **Cancel**. The same version is just opened |
| Dock | no icon (`LSUIElement`): nothing bounces and nothing can be "not responding". The browser is the window |
| Where it runs | from Applications or any folder that stays, also with spaces and accents. From the disk image, or from the copy macOS makes of a quarantined download ("translocation"), it says to move it to Applications (or, if it is there, to the Desktop and back with Finder) and starts nothing, because jobs need a path that stays |
| If it cannot start | a macOS dialog with a sentence and the log. Each start has its own, `~/Library/Logs/ORSS/app-<time>-<…>.log` (the last 10 are kept; beside it `studio.log`). Silent if it was ended on purpose (logout, Activity Monitor) |
| What it needs | nothing: no Python, git or developer tools. The smoke test forbids starting any of them |
| macOS | 14 or later, measured from every binary in the application; the build fails if one needs a newer system than the pages say |

**Format.** LZFSE (ULFO) on an HFS+ volume, chosen by the time of the first start and not by size alone. For the application of 2026-12-23 (about 10,000 files), in MB:

| | zlib (UDZO) | LZFSE (ULFO) | LZMA (ULMO) |
|---|---|---|---|
| HFS+ volume | 165 | **146** | 117 |
| APFS volume | 211 | 194 | 173 |

LZMA is the smallest, but the first double-click inside such an image showed nothing for **187 s**, and **6.5 s** with LZFSE (both with programs the Mac had never seen, on Apple silicon with macOS 26). The time goes before the program's first instruction: macOS checks a new application, and reading it out of an LZMA image is slow (inferred from the processor time of the disk image helper; not confirmed by a log). The limit of the download is 160 MB, and the smoke test fails if that first start takes more than 60 s. A `zip` was 155 and a `tar.gz` 145. The 187 MB of an earlier try with LZMA was the volume's format: the same files on an APFS volume came out 47 to 66 MB larger at every compression (why was not looked into). A disk image was chosen over a zip also because a zip is unpacked where it was downloaded, and macOS runs a quarantined application from a temporary copy there. The image is not reproducible byte for byte, unlike the other archives.

**Unsigned, and what that means for a user.** The application is signed *ad hoc*: `codesign --verify --deep --strict` passes, which shows the files are the ones that were signed, not who made them. `spctl --assess` answers `rejected`. On a downloaded copy macOS says it cannot check it for malicious software; the way past is System Settings, Privacy & Security, **Open Anyway**, within about an hour of a first try, and then the password ([the guide](../guides/mac-app.md) has the steps). This has **not been tried with a downloaded copy**. Do not turn a protection off.

**Signing and notarisation, when the owner decides on the cost** (99 USD a year, [ADR-0008, section 5](adr/0008-releases.md#5-trust)). Everything comes from variables; no secret is in the repository:

| Variable | What |
|---|---|
| `ORSS_SIGN_IDENTITY` | the "Developer ID Application: …" identity in the keychain. Every binary is signed with it, then the application, with the hardened runtime and `packaging/macos/entitlements.plist` |
| `ORSS_NOTARY_PROFILE` | a profile stored with `xcrun notarytool store-credentials`. The image is then sent for notarisation and stapled |

In the workflow this needs a step that imports the certificate into a temporary keychain from repository secrets, which is not written. None of it has been tried with a real identity, so the entitlements may need more.

| | |
|---|---|
| Systems | macOS on Apple silicon (14 or later, as an application), Linux x86_64 (glibc 2.28 or later), Windows x64. It is built for the system the command runs on. On Windows the launchers are `orss.cmd` and `orss-studio.cmd`. A Windows and a Linux folder were built on GitHub and passed the smoke test on 2026-12-26 |
| Needs | the pinned [Rust toolchain](rust.md), a network for the first build |
| Python | [python-build-standalone](https://github.com/astral-sh/python-build-standalone), at the version and SHA-256 written in `scripts/build_release.py` |
| Packages | those of `uv.lock` for the `solar` extra, without development packages, each with its hash checked; `orss` and `orss-core` built from the checkout |
| Left out | Tk, pip, the C headers, the standard library's tests, pyarrow's Flight and S3 parts, Python's `_dbm` (Berkeley DB), and, on Windows, the parts of pywin32 that nothing imports: `adodbapi` (which is LGPL-2.1: the build fails if it is there), `pythonwin`, `isapi`, `win32comext` and `pythonservice.exe`. pyarrow's Substrait part stays, because its core links it. Whole files only: no binary is changed |
| Notices | `THIRD-PARTY-NOTICES.txt`, from what is in the folder. A package without a licence text, with a licence that is not allowed, or with a bundled library that no text names stops the build. The texts of libaec, libcrc32c and the LGPL are added from `third_party/licences/`, and a notice for Microsoft's runtime files ([below](#open-licence-points)) |
| Limits | the build fails if the folder or the archive grows past the sizes in `scripts/build_release.py` |

`COMMIT.txt` in the folder names the commit it was built from, and says if the checkout had changes. A file of the folder that names the checkout or the output folder stops the build, and so does one that names the home folder. On GitHub's machines only our own files are searched for the home folder, because wheels from PyPI name the same one.

The archive has fixed times, owners and modes: two builds of one commit on one computer differ only if a tool or a package does. Signing and the installers are later packages (WP-2.14g to i).

**Updating the private Python.** Change `PYTHON_VERSION` (with `mise.toml`) and `PYTHON_RELEASE`, and copy the SHA-256 of each archive from the release's `SHA256SUMS`.

**Test.** `tests/test_release_folder.py` builds the folder, unpacks it at another path, makes it read-only and uses it with an empty environment: a run, `orss studio` with a job and a quit, and `orss data list`. It takes some minutes:

```bash
mise exec -- uv run pytest -m external --no-cov tests/test_release_folder.py
```

With `ORSS_RELEASE_ARCHIVE` set to the path of an archive, it tests that file and builds nothing.

**Linux.** `orss-core` is built for `manylinux_2_28`, which the build of a wheel refuses on a system with a newer C library: build in a `manylinux_2_28` container, as the workflow does. 

## The release workflow

`.github/workflows/release.yml` is **started by hand**, never by a push or a tag ([ADR-0008, 6.1](adr/0008-releases.md#61-the-workflow)). It asks for the version, which must equal `__version__` in `src/orss/__init__.py`, and has two switches, both on: `dry_run`, and `windows`. A change to any workflow is checked with `mise run lint-workflows` (actionlint, without shellcheck).

```bash
gh workflow run release.yml -f version=0.1.0.dev0                  # rehearsal: builds and tests, creates nothing
gh workflow run release.yml -f version=0.1.0 -f dry_run=false      # a draft release, from main only
```

With `windows` on, a failure of the Windows build or smoke test means no draft. With `-f windows=false` the two Windows jobs are skipped, the release has two downloads, and its text says that there is no Windows file.

A release that is drafted also needs a version without `.dev`, an entry `## 0.1.0` in `CHANGELOG.md` (rename `Unreleased` then), which becomes the text of the release page, no [open licence point](#open-licence-points) in `KNOWN_GAPS`, and no tag, release or draft of that version. The workflow creates a **draft**; publishing is a click by the owner. Leave "Set as the latest release" ticked then.

| Job | What it does | Limit (min) | Guess (min) |
|---|---|---|---|
| version | the input against the code, and the rules above | 5 | 1 |
| check | `mise run check`, as CI | 90 | 21 to 60, depending on the machine |
| build, one each for macOS arm64, Linux x64 (in `manylinux_2_28`), Windows x64 | the Studio, `orss-core`, the folder, the archive and its `.sha256` | 30, 30, 40 | 8 to 12, 8 to 12, 12 to 18 |
| smoke, one for each | [the smoke test](#the-smoke-test) on a machine that built nothing (`macos-15`, `ubuntu-22.04`, `windows-2025`) | 15 | 3 to 6 |
| libquadmath source | `scripts/libquadmath_source.py`: the source archive and its sum | 30 | 3 |
| assemble | a CycloneDX list of the Python packages; each archive, the source among them, against the sum its job stated; `SHA256SUMS` of the archives and the list; the text of the page | 10 | 2 |
| draft release | only with `dry_run` off, from main, in the environment `release`: sums compared again, the version still free, attestation, draft | 10 | 1 |

A rehearsal is about **30 to 40 minutes** from start to end (the check and the builds run side by side; runners may queue) and **about 75 runner minutes**. On 2026-12-26 a Linux or Windows build took 2 minutes and its smoke test 1 to 2; the Mac runner may queue for much longer than it works. On a public repository GitHub's standard runners cost nothing. In a private one Windows minutes count twice and macOS minutes ten times.

**What it may do.** It reads the repository; only the draft job may write (contents, and the two permissions an attestation needs), and that job checks out nothing and runs none of the repository's code. No secrets. Each build states the SHA-256 of its archive as a job output, and the smoke test, the assembling and the draft compare with it, so a file exchanged between jobs is noticed. The uploaded files are kept for one day. No cache is read or written, so a pull request cannot put anything into a download. The inputs reach shell lines only as environment variables. Actions are pinned by commit, the Linux image by digest, `rustup-init` and the private Python by SHA-256.

### The smoke test

```bash
python scripts/smoke_release.py build/release/ORSS-macos-arm64.dmg --expect-version 0.1.0.dev0
```

It needs Python 3.10 or later (the system's Python of macOS is older). It compares the archive with its `.sha256` (and, in the workflow, the sum of the build), unpacks it into a path with spaces and an accent, refuses links that leave the folder, and checks that `LICENSE`, `NOTICE`, `COMMIT.txt` and `THIRD-PARTY-NOTICES.txt` are there and that the last one names every installed package. Then it cuts the network, and with an empty home and the folder read-only (macOS and Linux): `orss --version`; a preview of the car park, with the data of the folder, its mean radiance in each band against `scripts/smoke_reference.json`; `orss-studio`, its page, and a quit. Nothing in the folder may have changed. The run has `ORSS_CORE=rust`, so a folder whose compiled core does not load fails instead of falling back to Python. A program that takes longer than 300 s is ended with everything it started. The largest offset of each band is printed every time.

**On macOS** the archive is the disk image: the smoke test mounts it and copies `ORSS.app` out as a drag does. Before anything of it runs, it starts the application inside the image, which must show the sentence to move it within 60 s. Then it runs all of the above on the folder inside the copy, and checks the application: `codesign --verify --deep --strict` (before and after), what `spctl` answers, two starts by its program (the second opens the running Studio), Quit and no process left, and a sentence for a missing start script, a missing Python and a workspace that is a file. No developer tool can be started during the test (`sandbox-exec` refuses them). It does not click anything: a real double-click and the look of the dialog are for a person.

**The network** is cut by `sandbox-exec` (macOS), a network namespace (Linux, needs `sudo`) or a firewall rule for the folder's `python.exe` (Windows, needs an administrator). A probe first reaches an outside address without the isolation, so that a machine that reaches nothing cannot pass, and then fails to reach it inside. `--isolate none` leaves the network as it is.

**The tolerance is 1 % of each band.** The seed of the run is fixed, and a second run, also with the Python core instead of the Rust one, gave the same bits on macOS. Other systems may round differently; by how much is not yet measured. A different random stream moves these means by 7 to 11 % (standard deviation over 8 seeds, which also draw other cars), so 1 % allows rounding and catches a changed stream, missing data or a wrong unit. The reference is what ORSS itself computed: it is a regression test, not a validation. When the physics or the data change on purpose, build the folder and write it again with `--write-reference`.

A glibc newer than the build's is not the oldest one the folder claims: the Linux smoke test runs on `ubuntu-22.04`, whose runners GitHub is expected to remove in April 2027 (from a third party's notice, not checked with GitHub). The next step then is to run it in a container with glibc 2.28.

It does not try: cancelling a job, a browser, `orss doctor`, a second system version (`macos-26`, Windows on ARM, Rocky 8) or removing the download ([ADR-0008, 6.2](adr/0008-releases.md#62-the-smoke-test) lists these).

## Before a release is published

The smoke test never opens a downloaded copy, so a person does, with the draft's `ORSS-macos-arm64.dmg`, on **macOS 14, 15 and 26**:

1. Download it with a browser (so that macOS marks it as downloaded).
2. Follow the README, word for word; note where macOS says something else.
3. Start ORSS and run a preview of the car park.
4. Restart the Mac, and start ORSS again.

Check that no message asks to move ORSS that was already moved with Finder, and that one **Open Anyway** is enough for the programs inside. None of this has been done yet.

## What the owner sets up before the first draft

Two settings of the repository that the workflow relies on and cannot set itself (**neither is set yet**):

| Setting | What to set |
|---|---|
| Settings, Environments | an environment named `release`, with the owner as required reviewer and deployment restricted to `main`. GitHub **creates a missing environment without any protection** when a run names it, so set it before the first run with `dry_run` off |
| Settings, Rules, Rulesets | a tag ruleset for `v*` that lets only the owner create, move or delete such tags |

The text of each release page says how to check a download: `gh attestation verify ORSS-… --repo <owner>/<repo> --signer-workflow <owner>/<repo>/.github/workflows/release.yml --source-ref refs/heads/main`.

## Open licence points

A release is drafted only when no entry of `KNOWN_GAPS` in `scripts/notices.py` is open; a new entry is
a decision, recorded here and in the ADR. A bundled library that no text names still fails the build.

**Closed by the build: pyarrow's `msvcp140_atomic_wait`.** pyarrow's wheel holds a copy that its repair tool changed, and
Microsoft allows passing on only unmodified files. A Windows build now takes the original from Visual
Studio's redistributable folder (with `msvcp140.dll`, which the original imports), checks every Microsoft
file it ships with `Get-AuthenticodeSignature`, and checks that pyarrow loads. In the release workflow it
fails if it cannot. The rehearsal of 2026-12-28 did so: all seven Microsoft files had a valid signature,
and the smoke test passed. The entry is therefore in `GAPS_CLOSED_BY_BUILD`. A build on a computer
without that folder keeps the changed file, says so, and lists the gap.

### The libraries in the private Python

The notices of each download name the libraries built into its Python and hold their texts, taken unchanged
from the `full` archives of python-build-standalone 20261215 (`third_party/licences/python/ORIGIN.txt`).
The list per system is `PYTHON_COMPONENTS` in `scripts/notices.py`. **When the Python release changes**,
update the texts, that list and `tests/fixtures/python_components.json` from the new `PYTHON.json`.

### The source of libquadmath

Every release carries `ORSS-libquadmath-source.tar.xz` (0.8 MB) beside the downloads; `release.py
assemble` refuses to go on without it and the release workflow makes it in its own job. By hand:
`mise run libquadmath-source` (fetches three official GCC releases, 240 MB, into `build/cache/gcc` once;
`--offline` uses only that). A local release folder builds without it and says that it is missing.

**When SciPy is upgraded** the build stops: the libquadmath files are traced for one SciPy version
(`QUADMATH_SCIPY` and `QUADMATH_BUILDS` in `scripts/notices.py`). Find which GCC built the new files
(ADR-0008, 4 says how each was found), update the table and `SOURCES` in
`scripts/libquadmath_source.py`.

### For the owner

A developer's reading, not legal advice.

| Point | What is open |
|---|---|
| Exact sources of the Linux and macOS libquadmath | The archive holds the official GCC releases, not the patched packages the builders used. Homebrew's patch changes build files only; the AlmaLinux and CentOS source packages (66 and 79 MB, addresses in `ORIGIN.txt`) are not fetched |
| Microsoft's other conditions | The terms ask that users and distributors **agree** to terms that protect the files (a notice says it but cannot collect agreement), that the distributor **indemnifies** Microsoft, and allow distribution to licensed Visual Studio users; the files reach ORSS inside wheels |
| Embree and oneTBB | ORSS adds the Apache-2.0 text; their copyright notices and Embree's third-party notices are in neither wheel and are not fetched |
| The AlmaLinux, CentOS and Homebrew files | The patched source packages and formula that the builders used are not fetched (see the first row) |
| `CLAUDE.md` | Its SciPy exception says ORSS does not redistribute libquadmath; a download does |

## Open points of ADR-0008

| Point | Now |
|---|---|
| What starts a release (6.1) | a manual start, not a tag. The tag `v<version>` is made when the draft is published, on the commit that was built |
| Rehearsals (6.1) | `dry_run`, not an `rc` tag |
| PyPI (6.1, step 7; question 5) | not in the workflow |
| Signing (question 3) | not done: the downloads are unsigned, and the release page says so |
| SBOM and attestation (section 5) | a CycloneDX file from the lock (the Python packages only, not the Rust crates or the Studio's) and a build attestation of the three archives and the source archive |
| Windows form (section 1) | a `.zip` with `.cmd` launchers, until the installer of WP-2.14i |

**`releases/latest`.** GitHub's latest release is the newest one that is neither a draft nor a pre-release, whatever it holds. On 2026-12-23 it is `models-v1` (the web address and the API both), because the data releases are ordinary releases. So **no page may link to `releases/latest` yet**; the download buttons open the list of releases. To make `latest` mean the program: publish the first ORSS release with "Set as the latest release", and create every later data release with that box unticked (`gh release create … --latest=false`). Marking data releases as pre-releases also works and does not break their downloads, which go by tag.

**Until the first release** the README and the first page of the site say that there is no download, that the releases page holds data files which ORSS fetches itself, and how to run from source. When the first release is out, they should also say that it is unsigned and what macOS and Windows then show.
