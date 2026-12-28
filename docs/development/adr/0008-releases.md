# ADR-0008: Releases for Windows, macOS and Linux

| | |
|---|---|
| Status | Proposed, 2026-12-22 (WP-2.13c). Plan only: nothing is built, published or reserved |
| For | A scientist without Python: one click, one file, the Studio in the browser, a first picture |
| Affects | packaging, the command line, data lookup, the job runner, CI, README |
| Read against | `326e6e5`; file and line numbers refer to it |
| Marks | **Measured**: tried for this record on an Apple M2, macOS 26, load average 240 to 320, so CPU seconds count and clock times are far too long. **Read**: from a page read on 2026-12-22 (section 9). **Guess**: not measured. **Memory**: stated without a source read |

## Decision in short

1. A download is **a folder with its own Python** and the locked packages, wrapped in what each system expects: an
   installer on Windows, a disk image on macOS, an archive on Linux. No frozen application, no download of packages at
   first start.
2. Three files, one for each button. The names carry no version, so the README's links never change:

   | Button | File | What the user does |
   |---|---|---|
   | Windows | `ORSS-windows-x64.exe` | Double-click, Next, ORSS starts. No administrator needed |
   | macOS | `ORSS-macos-arm64.dmg` | Open, drag ORSS to Applications, double-click |
   | Linux | `ORSS-linux-x64.tar.gz` | `tar xzf ORSS-linux-x64.tar.gz && ./orss/orss-studio` |

   Each links to `https://github.com/null-jones/open-remote-sensing-simulator/releases/latest/download/<file>`.
3. **On Windows ORSS does not start today.** Neither `orss serve`, `orss run` nor `orss mcp` gets past its imports.
   The port is the longest piece of work here (section 2.2).
4. So **0.1.0 is macOS and Linux; Windows follows in 0.2.0.** Until then the Windows button says "planned" and leads
   to the guide for WSL. A button never leads to a file that does not exist.
5. The two starter packs (0.43 MB of measured spectra) go **into the download**, if the owner agrees. The car park
   then works offline at the first click, without the 148 MB of source files.
6. Python users get `orss` and `orss-core` from PyPI. Both names were free on 2026-12-22.
7. Pushing a version tag builds, tests and drafts a release. The owner publishes it by hand.

## 1. Form of the download

| Form | Verdict |
|---|---|
| **Private Python in a folder, inside an installer** | **Chosen.** The same interpreter and wheels as in development. Child processes work unchanged. A user can replace one library, which the LGPL wants (section 4) |
| Frozen application (PyInstaller) | Rejected. ORSS starts its own interpreter in six places (`_store.py:946`, `_worker.py:71`, `output.py:222`, `find_data.py:309`, `renderer_state.py:76`, `material_library.py:111`). In a frozen application `sys.executable` is the application, so each would start ORSS again instead of its helper |
| uv bootstrap: a small file that fetches Python and the wheels at first start | Rejected as the button: needs a network that allows PyPI and GitHub at first start, and nothing can be tested as one piece. It is what `uv tool install` gives Python users |
| Native window around the pages | Not now. It adds a browser component on each system and no function. The user's browser is enough |
| AppImage for Linux | Rejected. It mounts itself while it runs. A job outlives the server by design (`_store.py:977`) and would lose its files when the server stops (Memory) |
| Container | Later, for servers only (WP-2.14j): `ghcr.io/null-jones/orss`, linux/amd64 |

### 1.1 Measured

Python 3.12.16 (the relocatable build mise installs), the packages of `uv.lock` without Mitsuba, plus embreex, h5py,
`orss` and `orss-core`. Tk, pip, tests and headers were removed and the bytecode was compiled.

| | Private Python | Frozen (PyInstaller 6.22.3) |
|---|---|---|
| On disk | 373 MB (316 MB before all bytecode was compiled) | 271 MB |
| Compressed (tar.gz) | 120 MB | 102 MB |
| CPU until the page answers | 2.1 to 2.7 s | 2.6 to 2.9 s |
| Clock until the page answers, at load 240 to 290 | 5 to 13 s | 9 to 10 s |
| Finds its renderer (`orss doctor`) | yes | **no**: the check starts "its interpreter", which is ORSS itself |

- The very first start of a fresh copy took 43 to 44 s on the clock with either form. Say "starting" at once.
- **Compile the bytecode when building.** Without it the same start took 4.1 to 5.4 s of CPU, and Python would write
  into a signed application.
- The flat site preview ran from the moved folder in 22 s of CPU, with an empty atmosphere cache.
- The same folder as a macOS disk image with LZMA came to 187 MB, more than the plain archive. Unexplained; WP-2.14g
  compares the formats and takes the smallest. (It did: the volume's format was the cause,
  [releases.md](../releases.md#the-macos-application).)
- pyarrow is 126 MB of the total. WP-2.14c leaves out its Flight and S3 parts, each a library that only its own binding
  links. Its Substrait part stays: pyarrow's core links it, and without it pyarrow does not import.
- **Built by WP-2.14c** (macOS arm64): 386 MB unpacked, 121 MB as tar.gz. The build fails above 135 MB compressed or
  430 MB unpacked on macOS, and above 180 and 600 MB on Linux, where nothing has been measured yet.
- **Guess** for the other systems, scaled by the wheels in the lock (89 MB macOS, 123 MB Windows, 149 MB Linux):
  downloads of about 150 MB for Windows and 180 MB for Linux.

### 1.2 What starts

A new command, `orss studio`, is what the icon runs. It:

- opens the running ORSS if there is one, else starts the server on a free port, preferring 8000, and opens the
  browser when the page answers. On failure it shows the reason and the log's path, never nothing;
- uses the workspace `~/ORSS` and makes it if missing. Not Documents: macOS asks for permission there, and on Windows
  OneDrive often syncs it, which fights with atomic renames;
- always uses the access token that other interfaces already need (`main.py`, `serve`). On a shared Linux machine
  every user can reach 127.0.0.1;
- keeps running until **Quit ORSS** in the Studio, which says so if a job is still running.

On macOS the application has no Dock icon, and refuses to run from the disk image or a translocated path, asking to be
moved to Applications first: the running jobs need a path that stays. (Built in WP-2.14g, unsigned:
[releases.md](../releases.md#the-macos-application).)

The server finds the Studio's pages only in a checkout (`app.py:68`). The pages (1.5 MB) go into the `orss` wheel as
`orss/studio_dist`, so PyPI users get them too.

### 1.3 The Python route

Not before both names on PyPI are ours: install `orss` with the extras `core` and `solar`, using uv or pip, then:

```bash
orss studio
```

- **embreex becomes a normal dependency** on the platforms that have a wheel. Today it is in the `render` extra
  together with 45 to 63 MB of Mitsuba, so the plain package has no renderer. Mitsuba stays in `render`.
- `orss-core` is published first, `orss` second, at the same version (ADR-0006).
- Publishing uses PyPI's trusted publishing, without a stored key.
- Both names are free: `pypi.org/pypi/orss/json` and `.../orss-core/json` answered 404. Registering the publisher in
  advance **does not reserve a name** (Read), and PyPI may still refuse one that is too close to another.

## 2. Platforms

### 2.1 Wheels in the lock

From the 67 packages that `orss` and its extras bring in `uv.lock`, for CPython 3.12. 45 are pure Python. In the
table, "yes" is a wheel in the lock.

| Package | Windows x64 | Windows arm64 | macOS arm64 | macOS x64 | Linux x64 | Linux arm64 |
|---|---|---|---|---|---|---|
| embreex 4.4.0 (the renderer) | yes | **no** | yes, 13+ | yes | yes | **no** |
| pyarrow 26.0.1 | yes | **no** | yes, 12+ | yes | yes | yes |
| numcodecs, google-crc32c (for zarr) | yes | **no** | yes | yes | yes | yes |
| cryptography 51.0.1 (through mcp) | yes | yes | yes | **no** | yes | yes |
| numpy, SciPy, h5py, pillow, pydantic-core, cffi, msgspec, PyYAML, rpds-py | yes | yes | yes | yes | yes | yes |
| pywin32 (through mcp) | yes | yes | not needed | not needed | not needed | not needed |
| Mitsuba 3.9.1, Dr.Jit 1.5.0 (`render`) | yes | **no** | yes | **no** | yes | yes |
| sasktran2 (`gas-table`) | yes | **no** | yes, 15+ | yes | yes | yes |
| netCDF4, cftime, pandas (`gas-table`) | yes | yes | yes | yes | yes | yes |
| `orss-core` (ours) | to build | to build | built in CI | to build | built, but only for new systems | to build |
| **Download** | **0.2.0** | runs the x64 one | **0.1.0** | none | **0.1.0** | none |

The newest releases on PyPI have no Windows arm64 wheel of embreex, pyarrow, numcodecs or google-crc32c, and no Linux
arm64 wheel of embreex either (checked with `pip download`).

- **Windows arm64**: the x64 installer under Windows' own emulation. Not tried; the smoke test runs it on GitHub's
  `windows-11-arm` machine before we claim it.
- **macOS x64**: no download. macOS 26 is the last system for Intel Macs (seen in search summaries), and cryptography
  has stopped building for them.
- **Linux arm64**: no download. From PyPI, `orss[render]` runs with Mitsuba if LLVM is installed.
- **Oldest systems**: macOS 14, because SciPy's small wheel needs it (macOS 13 would take the larger one). Linux with
  glibc 2.28 (RHEL 8, Ubuntu 20.04). Windows 10 22H2 and 11.
- **`orss-core` for Linux must be built as `manylinux_2_28`.** ADR-0006 settled for a plain build, and one made on
  Ubuntu 24.04 may not load on older systems.

### 2.2 Windows: what fails

Found by reading, and by importing every module on macOS with the POSIX-only parts of the standard library removed. In
that trial **10 modules did not import**, among them `orss.api`, `orss.mcp.server`, `orss.services.jobs` and
`orss.services.run.pipeline`. Nothing was run on Windows.

**36 places fail.** They sit in five files of the job runner and four others:

| What | Places | Count |
|---|---|---|
| Stops at import: `import fcntl`, `os.O_DIRECTORY` | `services/jobs/_files.py:8`, `_store.py:28`, `_worker.py:15`, `_safedir.py:30` | 4 |
| `flock` | `_files.py:94, 108`, `_store.py:926`, `_worker.py:64` | 4 |
| Starting and stopping processes: `pass_fds`, process groups, `SIGKILL` | `_store.py:962, 170, 178, 181, 822, 823, 826`, `_worker.py:85, 36, 103, 113` | 11 |
| Files opened relative to an open directory (`dir_fd`), or a directory opened as a file | `_safedir.py:41, 62, 71, 96, 126, 132, 135`, `context.py:232, 332, 333`, `io/zarr_io.py:702, 706, 765` | 13 |
| `os.pread`, `os.pwrite` while a pack is built | `services/pack_cache.py:163, 179` | 2 |
| A file that is still open is removed or replaced | `services/run/pipeline.py:417` (scratch files still mapped), `_fsutil.py:336` (a state file a reader has open; fails now and then) | 2 |

**10 more places run but do the wrong thing:** locks that are silently not taken (`_fsutil.py:102`, `output.py:194`),
memory assumed to be 8 GB (`estimate.py:216`, `renderer.py:241`), caches in `~/.cache` (`_array_cache.py:49`,
`pack_cache.py:77`, `table_cache.py:70`), models never found (`find_data.py:458`), and line ends that differ
(`factory/chip.py:214`, `cli/main.py:623`).

What is fine: symbolic links are only refused, never made. File names are already checked against Windows' device
names. The Windows wheel of embreex holds `embreex.libs/embree4.dll`, where `embree_c.py:173` looks (checked).

**Decision for the port:** one small module, `orss._os`, with a POSIX and a Windows version of four things: lock a
file, start a worker that outlives us, stop a worker and its children, replace a file with a few retries. On Windows
these use `msvcrt.locking` and a job object through `ctypes`; no new dependency. The parent cannot pass a locked file
to its child there, so the worker takes the lock itself and reports that before the job counts as running. Protection
against a directory being swapped during a write is weaker on Windows: paths are checked before use, as
`specs/files.py:153` already does. By the trust model the user's own files are trusted, so this is accepted and
documented.

Also to test on Windows: paths over 260 characters (chunks of a product inside a project), a user name with a space or
an accent, and no console (`pythonw` has no standard output).

## 3. Data

| Data | In the download | At first start | Offline |
|---|---|---|---|
| Starter packs: 208 reflectances and 32 leaf transmittances, 0.33 and 0.10 MB (**Measured**) | **Yes**, with notices, if the owner agrees | nothing | works |
| OpenSpecLib v0.3.0, five files, 148 MB | No | nothing. "Get all spectra" in Settings, for people who build their own packs | copy the files in by hand |
| Measured sun, TSIS-1 HSRS, 2.4 MB | Superseded 2026-12-23: its publisher states CC BY 4.0, and it is in `data-v1` ([data-setup](../design/data-setup.md)) | nothing in 0.1; then offered once, with its source | black body sun, and the run says so |
| Gas table (HITRAN) | Superseded 2026-12-23: the owner decided to package it with a clear citation ([data-setup](../design/data-setup.md)) | nothing. The guide says how to build one with one's own HITRAN account | no gas bands, and the run says so |
| 3D models | No: the library is private | nothing in 0.1. Offered once the library is public | simple shapes, and the scene says so |

**The packs are the main finding here.** The Studio's car park needs only the two packs, not the 148 MB they are built
from (**Measured**: its preview ran from the moved folder with the two files alone, in 24 s of CPU). Most of its
materials are typed-in curves in either case. Bundling the packs removes the largest obstacle of the first start. What
has to be right:

- Of the 208 spectra 53 are under the ECOSTRESS library's own terms, which ask for a citation, and 43 (SLUM) under
  MPL-2.0; the rest are public domain, CC0, CC BY or ODC-By. The pack records all of this.
- A pack with SLUM spectra is itself a file under MPL-2.0. That covers the pack, not ORSS.
- ECOSTRESS states no standard licence. Whether its terms allow passing the spectra on needs the owner's yes.
- If the answer is no, WP-2.14h comes before 0.1.0: the first start offers the 148 MB, and **Flat site example** works
  without.

**Fetching**, for everything in the "No" rows that we offer:

- Never without a click. The dialog names the source, size, licence and what works without it.
- Addresses, sizes and SHA-256 sums are in the ORSS code, not read from the net. Download to a temporary file,
  compare, then rename. A wrong sum deletes the file and says so. An interrupted download can go on.
- `orss data list | get <name> | import <name> <folder> | remove <name>` does the same without a browser. `import` is the
  offline way: fetch on another computer, compare the same sums.
- An installed ORSS looks in its data folder (section 6.4). Today it looks nowhere (`find_data.py`).

## 4. Licences

The rule in CLAUDE.md allows SciPy because ORSS does not redistribute it. **A download redistributes it, so this needs
a new decision by the owner.**

- `libquadmath` (LGPL-2.1-or-later) is a separate file in SciPy's macOS and Linux wheels: `scipy/.dylibs/` and
  `scipy.libs/`. CLAUDE.md names macOS only. The Windows wheel contains no such file, SciPy's licence file there does
  not name it, and no trace was found in its libraries (**Measured** by a text search, which is not proof).
- `libgfortran` and `libgcc` are GPL with GCC's runtime exception, which allows this use.
- With `libquadmath` we must: say prominently that it is used, include the LGPL's text, offer its source from the same
  place as the download, and let the user replace it. The folder form serves the last point: it is one file. On macOS,
  replacing it breaks our signature, so the notice says how to sign it again locally. **Decision:** every release
  carries `ORSS-third-party-sources.tar.xz` with the matching source. (A developer's reading of the licence, not legal
  advice.)
- If the owner says no, SciPy is fetched from PyPI by checksum at first start, and "works offline" is lost. Replacing
  SciPy is not an option: 16 modules use it.

No other GPL or LGPL code was found among the installed packages, going by their own statements. That does not show
what their binaries contain; WP-2.14d looks inside them.

`THIRD-PARTY-NOTICES.txt` is **generated at build time from what is in the folder**, not only from the lock: every
package's own licence files, Python's, the crates of `orss-core`, the Studio's npm packages, and a short hand-written
list for binaries within wheels. The build fails for a package without a licence text and for a licence that is not on
a list kept in the repository. The Studio shows it under About.

**Settled by WP-2.14q** (28 December 2026; the owner approved fetching the LGPL's text, the text of
libcrc32c and the source of libquadmath, and shipping Microsoft's runtime with a notice):

- `libquadmath`: the LGPL-2.1's text and a notice go into the notices of the macOS and Linux downloads.
  The source is `ORSS-libquadmath-source.tar.xz`, released beside the downloads and made from official
  GCC releases by `scripts/libquadmath_source.py` (no LGPL code in the repository). It replaces the name
  `ORSS-third-party-sources.tar.xz` of the decision above.
- `libcrc32c`: its BSD-3-Clause text, from tag 1.1.2 (the commit google-crc32c builds), is in
  `third_party/licences/`.
- Microsoft's runtime files (`msvcp140*`, `vcruntime140*`): a notice in ORSS's words names them, the
  package that brought each and Microsoft's list and terms. Conditions of those terms that a notice may
  not meet are in [releases.md](../releases.md#open-licence-points). pyarrow's changed
  `msvcp140_atomic_wait` **stays an open gap** until a Windows build has shown that it puts Microsoft's
  original in its place and that every shipped Microsoft file has a valid signature.
- The private Python's libraries: their texts, from the `full` archives of python-build-standalone
  20261215, are in `third_party/licences/python/` and in the notices of each platform.
- Python's `_dbm` module, which holds Berkeley DB (copyleft) on Linux, is left out of the folder.

| Where | GCC | How it is known |
|---|---|---|
| Linux `libquadmath-2284e583` | 8.5.0 (AlmaLinux 8, `8.5.0-28.el8_10.alma.1`) | **certain**: the file's debug link names that package |
| Linux `libquadmath-96973f99-934c22de` | 4.8.5 (CentOS 7, `4.8.5-44.el7`) | **very likely, not proven**: it comes from [scipy-openblas32 0.3.31.22.0](https://github.com/MacPython/openblas-libs/tree/v0.3.31.22.0), built on [manylinux2014](https://github.com/MacPython/openblas-libs/blob/v0.3.31.22.0/.github/workflows/posix.yml) (CentOS 7); its debug link has el7's form, and it lacks `logbq`, which GCC added after 4.8 |
| macOS `libquadmath.0.dylib` | 13.4.0 (Homebrew `gcc@13`) | **certain up to Homebrew's patches**: SciPy's [own build record](https://github.com/scipy/scipy/blob/v1.18.1/.github/workflows/wheels.yml) says gfortran 13.4.0, [the formula](https://github.com/Homebrew/homebrew-core/blob/HEAD/Formula/g/gcc@13.rb) builds from the official 13.4.0 with a patch that changes only libquadmath's build files |

The official `libquadmath` folders of 4.8.5, 8.5.0 and 13.4.0 differ from each other, so all three are in the
source archive (4.8.4 differs from 4.8.5 too). Windows has no `libquadmath` file. NumPy's and
SciPy's OpenBLAS there are built [without it](https://github.com/MacPython/openblas-libs/blob/v0.3.31.22.0/tools/build_steps_windows.sh)
(the build fails if it is linked in); for SciPy's own extension modules this rests on their licence
file not naming it, not on a proof.

Still open: pyarrow's Microsoft file (above) until a Windows build passes, the Embree and oneTBB
copyright notices, and the AlmaLinux, CentOS and Homebrew source packages
([releases.md](../releases.md#open-licence-points)).

## 5. Trust

| | macOS | Windows |
|---|---|---|
| Without signing | "Apple cannot check it for malicious software". The user must open System Settings, Privacy & Security, **Open Anyway** (Read) | "Windows protected your PC", then **Run anyway**. Company policy can forbid it, and Smart App Control on Windows 11 can block it entirely (Read) |
| With signing | Opens after one ordinary question | The warning stays until enough people have downloaded it: weeks and hundreds of installs. It shows the publisher's name, and trust carries over to later versions (Read) |
| How | Developer ID certificate and Apple's notarisation. All 306 libraries in the folder are signed with ours, so that library validation can stay on | Azure Artifact Signing, called from the workflow. Installer and every unsigned `.exe`, `.dll` and `.pyd` |
| Cost | 99 USD a year | 9.99 USD a month, up to 5,000 signatures (Read), enough for about 10 releases a month (Guess) |
| Only the owner can | Join the Apple Developer Program, make the certificate, store it in GitHub | Open a paid Azure subscription, pass the identity check (up to 30 working days for organisations) |

- **Both certificates carry a legal name that anyone can read.** For a private person that is the person's own name
  (on Windows with the city: Read; on macOS: Memory). An organisation's shows the organisation. Azure takes private
  persons only in the United States and Canada (Read). This is a privacy decision and only the owner can make it.
- Apple waives the fee for non-profits, schools and public bodies, not for individuals. An EV certificate no longer
  helps on Windows. SignPath signs open-source projects free of charge under its foundation's name, once they have
  been released in that form: the way out if the owner does not want their name on Windows. (All Read.)
- **Decision:** sign macOS from 0.1.0 and Windows from 0.2.0. If the certificates are not there, release anyway, and
  put the exact steps past the warning, with a picture, beside the button. Never tell users to turn a protection off.

For every release, signed or not, at no cost: `SHA256SUMS`, GitHub's build attestation (checked with `gh attestation
verify`), a list of contents (SBOM) from `uv export --format cyclonedx1.5` completed with Python, the crates and the
Studio's packages, and GitHub's immutable releases, so that a published file cannot be swapped.

## 6. Building, testing, updating

### 6.1 The workflow

`.github/workflows/release.yml` runs **only when a tag `v*` is pushed**. No schedule. All actions are pinned to a
commit, as in `ci.yml`.

**Changed by WP-2.14f:** the workflow is started by hand, with a version and a dry-run switch, and no tag starts it.
What it does in fact is in [releases.md](../releases.md#the-release-workflow).

| Step | Machines | Minutes (Guess) |
|---|---|---|
| 1. Check: the tag equals the four versions, the changelog has an entry, `mise run check` | ubuntu-24.04 | 30 |
| 2. `orss-core` wheels | windows-2025, macos-15, ubuntu-24.04 (manylinux_2_28) | 10 |
| 3. Studio and the `orss` wheel, once, for all | ubuntu-24.04 | 5 |
| 4. Assemble the folder, notices, sign, wrap | windows-2025, macos-15, ubuntu-24.04 | 15; Apple's check adds 5 to 60 |
| 5. Smoke test of the finished file | windows-2025, windows-11-arm, macos-15, macos-26, ubuntu-22.04, and a Rocky Linux 8 container (over HTTP, without a browser) | 10 |
| 6. Sums, SBOM, attestation, draft release | ubuntu-24.04 | 2 |
| 7. PyPI. Waits in the same run until the owner has published the draft and approves | ubuntu-24.04 | 2 |

- The standard machines are free for public repositories (Read), arm64 ones included. In a private repository macOS
  minutes count tenfold, so **the first tag is pushed after the repository is public.**
- Only step 4 sees signing secrets, and only in a protected environment. A pull request can never reach them.
- A tag such as `v0.1.0rc1` runs steps 1 to 6 as a rehearsal. Its draft is deleted.
- Windows also needs a job in the ordinary `ci.yml`, from WP-2.14e on. Otherwise a change that breaks Windows is
  noticed only at the next tag.

### 6.2 The smoke test

It uses the finished file on a machine without a checkout, Python packages or network access for ORSS:

1. Install as a user would (Windows: silently; macOS: copy out of the image; Linux: unpack), into a path with a space
   and an accent.
2. Start by the icon's command. The page answers within 60 s, and `orss doctor` finds a renderer.
3. In a real browser: **Flat site example**, **Simulate**, wait for the picture. Then the car park as a preview.
4. Compare the flat site's radiance with a stored reference: mean of each band and material. The bound is
   |z| < 5 against the standard error from independent renders (seeds from `SeedSequence`), plus 0.1 % for
   different math libraries. Not equal bytes: those are promised only on one machine.
5. The reference is itself checked against the closed form for a flat matt surface, so a wrong renderer cannot approve
   itself.
6. Cancel a job; quit; no process is left. Uninstall; the program is gone and the workspace is still there.
   Any failure stops the draft.

### 6.3 Versions, changelog, updates

- One version for all parts, from `src/orss/__init__.py`, with the three copies ADR-0006 needs. Before 1.0 a middle
  number may break files; the changelog then says what to do.
- `CHANGELOG.md` is written by hand, in words for users. Each release repeats at the top that results are not
  validated against measurements, and lists the L1 report.
- A release is published as a normal one, titled "pre-alpha". GitHub's "latest" link, which the buttons use, passes
  over releases marked as pre-release (Memory; WP-2.14f checks it).
- **No telemetry and no request by itself, ever.** About shows the version, its age, and **Check for updates**, which
  opens the release page in the browser. Updating is installing the new file over the old.

### 6.4 Where things live

| | Windows | macOS | Linux |
|---|---|---|---|
| Program | `%LOCALAPPDATA%\Programs\ORSS` | `/Applications/ORSS.app` | where unpacked |
| Fetched data | `%LOCALAPPDATA%\ORSS\data` | `~/Library/Application Support/ORSS` | `~/.local/share/orss` |
| Caches (up to about 1 GB) | `%LOCALAPPDATA%\ORSS\cache` | `~/Library/Caches/orss` | `~/.cache/orss` |
| Logs | `%LOCALAPPDATA%\ORSS\logs` | `~/Library/Logs/ORSS` | `~/.local/state/orss` |
| Workspace | `~\ORSS` | `~/ORSS` | `~/ORSS` |

**Uninstall.** Windows: Settings, Apps; it asks whether to remove data and caches too. macOS: move to the Trash.
Linux: delete the folder. For these two the guide lists the folders above. **The workspace is never removed.**

## 7. Stages and packages

**0.1.0, macOS arm64 and Linux x64.** It must be true before it that:

1. the audit (WP-2.13d) is done and the repository is public;
2. the owner has decided questions 1 to 4 below;
3. the smoke test passes on both systems from the finished file, and one person who does not know ORSS gets from the
   button to a picture without help;
4. README, first page and release notes say: pre-alpha, not compared with measurements, no gas bands, black body sun,
   simple shapes, and what changes each of these.

**0.2.0** adds Windows and data on request. **0.3.0** adds models, if their library is public, and the container.

| Package | Outcome and test | Needs | Review |
|---|---|---|---|
| WP-2.14a An `orss` that works when installed | Studio pages in the wheel; embreex a normal dependency; per-system folders; packs found when installed. Test: the wheel in an empty environment simulates the flat site | none | C |
| WP-2.14b `orss studio` | The start command of 1.2, Quit and About in the Studio. Test: second start, taken port, no browser, job running at quit | a | B |
| WP-2.14c The folder | A script builds the folder from the lock on macOS or Linux, and the archive; Windows comes with WP-2.14e. Test: moved to another path it simulates the flat site; size limit | a; `orss-core` as manylinux_2_28 | C |
| WP-2.14d Notices and sources | Notices, licence list, look inside binaries, source archive, SBOM. Test: a package without a licence stops the build | c, question 2 | C, and the owner reads the text |
| WP-2.14e Windows port | `orss._os`, the 36 and the 10 places, a Windows job in `ci.yml`. Test: the default suite passes on Windows; cancelling leaves no process; two processes, one lock | none: start now | B, with a session on Windows |
| WP-2.14f Workflow and smoke test | `release.yml`, steps 1 to 6, reference values, rehearsal tag | b, c, d, public repository | B for security, A for the reference values |
| WP-2.14g macOS application | `.app`, `.dmg`, signing, notarisation. Test: the smoke test, and Gatekeeper's own check (`spctl`) | b, c, question 3 | B, by hand on a Mac without tools |
| **Release 0.1.0** | with PyPI (step 7) | a to d, f, g | the owner publishes |
| WP-2.14h Data on request | `orss data`, the dialog, sums, import. Test: cut-off, changed file, full disk, no network | a | B |
| WP-2.14i Windows installer | Inno Setup (already on GitHub's machine, free for non-commercial use), start menu, uninstall, signing. Test: the smoke test on x64 and arm64 | b, c, e, f, question 3 | B, by hand on Windows 11 |
| **Release 0.2.0** | | h, i | the owner publishes |
| WP-2.14j Container | Server image with a token required. Test: the smoke test over HTTP | f | C |
| WP-2.14k Models on request | The asset library as a release that `orss data` fetches | h, library public | B |

## 8. Questions for the owner

| | Question | Recommendation | Cost |
|---|---|---|---|
| 1 | Release macOS and Linux first, or wait for Windows? | macOS and Linux first; begin the Windows port at once | A README with one of three buttons marked "planned" for a while |
| 2 | May the download contain SciPy with the LGPL library `libquadmath`, with notice, licence text and source? | Yes. It widens the exception in CLAUDE.md, which must then be changed | none |
| 3 | Sign, and under whose name? | Yes on both. As an organisation if there is one, otherwise decide whether your own name may show | 99 USD a year, and about 120 USD a year |
| 4 | May the download contain the starter packs (ECOSTRESS terms, SLUM under MPL-2.0)? | Yes, with both notices, after asking the ECOSTRESS team in writing | none |
| 5 | Publish `orss` and `orss-core` on PyPI, under which account? | Yes, with 0.1.0. The names are not safe before then | none; needs your account |
| 6 | Make the asset library public? | Not needed for 0.1.0; it makes the biggest difference to the first picture | none known |

## 9. Sources and what is unverified

Read on 2026-12-22: PyPI's project addresses and its trusted-publisher page; GitHub's pages on runners, limits,
attestations and release links; Microsoft's pages on SmartScreen and Artifact Signing (quickstart, FAQ, product page
for the price); Apple's pages on membership, fee waivers and opening unnotarised applications; SignPath's terms; Inno
Setup's order page; the runner image's list of software; the LGPL 2.1. Immutable releases, signing of nested libraries
and the end of Intel Macs were seen only in search summaries.

Not verified: anything on a real Windows or Linux computer; the x64 build under emulation on Windows arm64; start
times on an idle computer; notarisation of this folder; which GCC version the wheels' `libquadmath` comes from, which
decides the source we must offer; the ECOSTRESS terms (their documents page states none); sizes for Windows and Linux;
all times of the workflow.
