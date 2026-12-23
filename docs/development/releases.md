# Building the release folder

A download of ORSS will be a folder with its own Python and the locked packages, so that its user needs nothing installed ([ADR-0008](adr/0008-releases.md)). **No download is published.** This page is for building the folder yourself.

```bash
mise run studio-setup
mise run release-folder
```

The result is in `build/release/`: the folder `orss/` and the archive `ORSS-<system>.tar.gz`. It runs where it is put. It can be moved, renamed or made read-only.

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
| Systems | macOS on Apple silicon (14 or later), Linux x86_64 (glibc 2.28 or later). It is built for the system the command runs on. Windows waits for its port (WP-2.14e) |
| Needs | the pinned [Rust toolchain](rust.md), a network for the first build |
| Python | [python-build-standalone](https://github.com/astral-sh/python-build-standalone), at the version and SHA-256 written in `scripts/build_release.py` |
| Packages | those of `uv.lock` for the `solar` extra, without development packages, each with its hash checked; `orss` and `orss-core` built from the checkout |
| Left out | Tk, pip, the C headers, the standard library's tests, and pyarrow's Flight and S3 parts. Its Substrait part stays, because pyarrow's core links it. Whole files only: no binary is changed |
| Notices | `THIRD-PARTY-NOTICES.txt`, from what is in the folder. A package without a licence text, with a licence that is not allowed, or with a bundled library that no text names stops the build, except for the known gaps listed in `scripts/notices.py`. The points that [ADR-0008, section 4](adr/0008-releases.md#4-licences) leaves open are still open |
| Limits | the build fails if the folder or the archive grows past the sizes in `scripts/build_release.py` |

The archive has fixed times, owners and modes: two builds of one commit on one computer differ only if a tool or a package does. A tag, signing and publishing are later packages (WP-2.14f, g).

**Updating the private Python.** Change `PYTHON_VERSION` (with `mise.toml`) and `PYTHON_RELEASE`, and copy the SHA-256 of each archive from the release's `SHA256SUMS`.

**Test.** `tests/test_release_folder.py` builds the folder, unpacks it at another path, makes it read-only and uses it with an empty environment: a run, `orss studio` with a job and a quit, and `orss data list`. It takes some minutes:

```bash
mise exec -- uv run pytest -m external --no-cov tests/test_release_folder.py
```

With `ORSS_RELEASE_ARCHIVE` set to the path of an archive, it tests that file and builds nothing.

**Linux.** `orss-core` is built for `manylinux_2_28`, which the build of a wheel refuses on a system with a newer C library: build in a `manylinux_2_28` container. No Linux build has been run yet.
