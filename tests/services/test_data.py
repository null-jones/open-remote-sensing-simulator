"""WP-2.14h: data on request, against a server on the loopback interface (no network)."""

import errno
import os
import re
import shutil
from collections.abc import Iterator
from pathlib import Path

import pytest
from tests.services.dataserver import CONTENT, Script, catalogue, serving

import orss
from orss import _os
from orss._fsutil import try_lock
from orss.errors import (
    DataBusyError,
    DataCancelledError,
    DataDownloadError,
    DataError,
    DataSpaceError,
    DataVerificationError,
    UnknownDataError,
)
from orss.materials.starter import load_starter_definition
from orss.services import data
from orss.services.data import (
    Catalogue,
    DataProgress,
    get_data,
    import_data,
    list_data,
    load_catalogue,
    plan_install,
    plan_removal,
    remove_data,
)

TOTAL = sum(len(c) for c in CONTENT.values())


@pytest.fixture
def server() -> Iterator[Script]:
    with serving() as script:
        yield script


@pytest.fixture
def root(tmp_path: Path) -> Path:
    return tmp_path / "data"


def folder(root: Path) -> Path:
    return root / "sets" / "v1.0.0"


def installed(root: Path) -> bool:
    return all((folder(root) / n).read_bytes() == c for n, c in CONTENT.items())


def get(server: Script, root: Path, **options: object) -> data.DataStatus:
    return get_data("tiny", catalogue(server), root=root, **options)  # type: ignore[arg-type]


def test_shipped_catalogue() -> None:
    """WP-2.14h AC1: the shipped catalogue has the starter pack's release with sizes, sums,
    licences and citations over https. WP-2.14l AC2: the sun and the ozone file too.
    WP-2.14n2 AC1: the spectra, sun and gas table of data release data-v1."""
    shipped = load_catalogue()
    release = shipped.get("openspeclib")
    assert shipped.schemes == {"https"}
    assert release.folder == "openspeclib/v0.3.0"
    names = sorted(f"{n}.parquet" for n in load_starter_definition().collections)
    assert sorted(f.file for f in release.files) == names
    assert release.bytes == 147_894_133  # the v0.3.0 files (ADR-0008, "148 MB")
    for file in release.files:
        assert file.url.endswith(f"/releases/download/v0.3.0/{file.file}")
        assert shipped.allows(file.url)
        assert file.licence
        assert file.citation
    assert shipped.names() == ("spectra", "solar", "openspeclib", "ozone", "gas-table")
    assert shipped.manual == []
    table = shipped.get("gas-table")
    assert table.folder == "data-v1/hitran"
    assert [f.file for f in table.files] == ["gas_table.npz", "gas_table.NOTICE.txt"]
    assert [d.name for d in shipped.datasets if d.optional] == ["openspeclib", "ozone"]
    # the files of 2026-12, by size and sum
    sun, ozone = shipped.get("solar").files[0], shipped.get("ozone").files[0]
    assert (sun.bytes, sun.sha256[:8]) == (2_442_585, "7255573e")
    assert (ozone.bytes, ozone.sha256[:8]) == (12_536_239, "b5001c30")
    assert shipped.hosts >= {"lasp.colorado.edu", "zenodo.org"}
    assert all(shipped.allows(f.url) for f in (sun, ozone))
    with pytest.raises(UnknownDataError, match="openspeclib"):
        shipped.get("nonsense")


@pytest.mark.parametrize(
    "url",
    [
        "http://github.com/x",
        "https://evil.example/x",
        "https://github.com.evil.example/x",
        "https://user:secret@github.com/x",
        "https://github.com:8443/x",
        "https://github.com:bad/x",
        "file:///etc/passwd",
        "https://evilgithub.com/x",
        "https://github.com./x",
    ],
)
def test_only_https_and_listed_hosts(url: str) -> None:
    """WP-2.14h AC5: https only, listed hosts only, no credentials in an address."""
    assert not load_catalogue().allows(url)


def test_the_file_cannot_widen_schemes_or_leave_the_data_folder(
    monkeypatch: pytest.MonkeyPatch, server: Script
) -> None:
    """WP-2.14h AC5: paths in a catalogue stay inside the data folder, and the shipped file
    cannot allow another scheme."""
    raw = catalogue(server).model_dump()
    for part, key, value in (("datasets", "folder", "../x"), ("datasets", "folder", "/x")):
        bad = {**raw, part: [{**raw[part][0], key: value}]}
        with pytest.raises(ValueError, match="plain names"):
            Catalogue.model_validate(bad)
    bad_file = {**raw["datasets"][0]["files"][0], "file": "../a"}
    with pytest.raises(ValueError, match="plain file name"):
        Catalogue.model_validate({**raw, "datasets": [{**raw["datasets"][0], "files": [bad_file]}]})
    for text, match in (
        ('schema_version: "1.0.0"\nhosts: []\ndatasets: []\nschemes: [http]\n', "cannot set"),
        (
            'schema_version: "1.0.0"\nhosts: []\ndatasets:\n- {name: a, title: a, purpose: a, '
            "folder: a, page: a, licence: a, files: [{file: a, url: 'https://x/a', bytes: 1, "
            f"sha256: '{'0' * 64}', licence: a, citation: a}}]}}\n",
            "outside its hosts",
        ),
    ):

        class Text:
            def __truediv__(self, _: str) -> "Text":
                return self

            def read_text(self, encoding: str, text: str = text) -> str:
                return text

        monkeypatch.setattr(data, "files", lambda _: Text())
        load_catalogue.cache_clear()
        with pytest.raises(ValueError, match=match):
            load_catalogue()
    monkeypatch.undo()
    load_catalogue.cache_clear()


def test_get_installs_and_sends_nothing_personal(server: Script, root: Path) -> None:
    """WP-2.14h AC2: get fetches, checks and installs; progress ends at the total.
    WP-2.14h AC5: the only headers that say anything are the version's User-Agent."""
    seen: list[DataProgress] = []
    status = get(server, root, progress=seen.append)
    assert status.state == "installed"
    assert installed(root)
    assert sorted(p.name for p in folder(root).iterdir()) == sorted(CONTENT)
    assert not (folder(root).parent / ".v1.0.0.partial").exists()
    assert seen[-1].done_bytes == TOTAL == seen[-1].total_bytes
    for _, headers in server.requests:
        assert headers["User-Agent"] == f"orss/{orss.__version__}"
        assert set(headers) <= {"User-Agent", "Host", "Accept-Encoding", "Connection"}
    asked = len(server.requests)
    assert get(server, root).state == "installed"
    assert len(server.requests) == asked


def test_redirect_to_a_listed_host_is_followed(server: Script, root: Path) -> None:
    """WP-2.14h AC5: a redirect within the list is followed."""
    server.plan["a.bin"] = ["redirect:/other"]
    server.plan["other"] = [f"redirect:{server.url('a.bin')}"]
    assert get(server, root).state == "installed"


@pytest.mark.parametrize(
    "target", ["http://localhost:1/a", "https://127.0.0.1:1/a", "file:///etc/passwd"]
)
def test_redirect_elsewhere_is_refused(server: Script, root: Path, target: str) -> None:
    """WP-2.14h AC3: a redirect to a host or scheme not on the list is refused."""
    server.plan["a.bin"] = [f"redirect:{target}"]
    with pytest.raises(DataDownloadError, match="not an address ORSS downloads from"):
        get(server, root)
    assert not folder(root).exists()


def test_redirects_in_a_circle(server: Script, root: Path) -> None:
    """WP-2.14h AC3: redirects without end stop."""
    server.plan["a.bin"] = ["redirect:/a.bin"] * 10
    with pytest.raises(DataDownloadError, match="redirects"):
        get(server, root)


def test_interrupted_twice_then_goes_on(server: Script, root: Path) -> None:
    """WP-2.14h AC3: two cut-offs keep what arrived; the third call asks for the rest only and
    nothing is visible before."""
    server.plan["a.bin"] = ["cut:100000", "cut:50000"]
    for kept in (100_000, 150_000):
        with pytest.raises(DataDownloadError, match="run again to go on"):
            get(server, root)
        assert not folder(root).exists()
        (status, _) = list_data(catalogue(server), root=root)
        assert (status.state, status.present_bytes) == ("partial", kept)
    assert get(server, root).state == "installed"
    assert installed(root)
    ranges = [h.get("Range") for n, h in server.requests if n == "a.bin"]
    assert ranges == [None, "bytes=100000-", "bytes=150000-"]


@pytest.mark.parametrize("answer", ["norange", "status:416"])
def test_a_server_that_does_not_go_on(server: Script, root: Path, answer: str) -> None:
    """WP-2.14h AC2: a server that ignores or refuses the asked byte sends the whole file."""
    server.plan["a.bin"] = ["cut:1000", answer]
    with pytest.raises(DataDownloadError):
        get(server, root)
    assert get(server, root).state == "installed"
    assert installed(root)


@pytest.mark.parametrize("answer", ["badrange", "starrange"])
def test_wrong_range(server: Script, root: Path, answer: str) -> None:
    """WP-2.14h AC3: a wrong or unstated range is not used; the whole file is asked for once."""
    server.plan["a.bin"] = ["cut:1000", answer]
    with pytest.raises(DataDownloadError, match="cut off"):
        get(server, root)
    assert get(server, root).state == "installed"
    assert installed(root)
    ranges = [h.get("Range") for n, h in server.requests if n == "a.bin"]
    assert ranges == [None, "bytes=1000-", None]


def test_a_206_nobody_asked_for(server: Script, root: Path) -> None:
    """WP-2.14h AC3: part of a file when the whole was asked for is refused."""
    server.plan["a.bin"] = ["badrange"]
    with pytest.raises(DataDownloadError, match="another part"):
        get(server, root)


def test_resumed_bytes_are_checked(server: Script, root: Path) -> None:
    """WP-2.14h AC3: a rest with wrong bytes fails the checksum; the file is asked for again,
    whole (WP-2.14l AC2), and if that is wrong too nothing is shown and no part kept."""
    server.plan["a.bin"] = ["cut:1000", "wrongrest", "changed"]
    with pytest.raises(DataDownloadError):
        get(server, root)
    with pytest.raises(DataVerificationError, match="SHA-256"):
        get(server, root)
    assert not folder(root).exists()
    assert not list((folder(root).parent / ".v1.0.0.partial").glob("a.bin*"))


def test_a_poisoned_part_costs_no_failed_run(server: Script, root: Path) -> None:
    """WP-2.14l AC2."""
    server.plan["a.bin"] = ["cut:1000", "wrongrest"]
    with pytest.raises(DataDownloadError):
        get(server, root)
    get(server, root)
    assert (folder(root) / "a.bin").read_bytes() == CONTENT["a.bin"]


@pytest.mark.parametrize("target", ["http://[::1/x", "/caf\xe9", "http://ev\x1b]0;x\x07il/x"])
def test_an_unreadable_redirect(server: Script, root: Path, target: str) -> None:
    """WP-2.14h AC3: a malformed address is an error, not a traceback, and no control
    character of the server's reaches the message (review S4)."""
    server.plan["a.bin"] = [f"redirect:{target}"]
    with pytest.raises(DataDownloadError) as raised:
        get(server, root)
    assert "\x1b" not in str(raised.value)


@pytest.mark.parametrize(
    ("answer", "error", "match"),
    [
        ("changed", DataVerificationError, "wrong SHA-256"),
        ("html", DataDownloadError, "web page"),
        ("status:503", DataDownloadError, "error 503"),
        ("status:204", DataDownloadError, "status 204"),
        ("shorter", DataVerificationError, "expects"),
        ("endless", DataVerificationError, "larger than"),
    ],
)
def test_bad_answers(
    server: Script, root: Path, answer: str, error: type[Exception], match: str
) -> None:
    """WP-2.14h AC3: wrong checksum, a web page, an error, a wrong or too large size: said,
    nothing visible, and the next call starts clean."""
    server.plan["a.bin"] = [answer]
    with pytest.raises(error, match=match):
        get(server, root)
    assert not folder(root).exists()
    assert not list((folder(root).parent / ".v1.0.0.partial").glob("a.bin*"))
    assert get(server, root).state == "installed"


def test_slow_server(server: Script, root: Path) -> None:
    """WP-2.14h AC3: a silent server is given up on."""
    server.plan["a.bin"] = ["slow:1.0"]
    with pytest.raises(DataDownloadError, match="did not answer in time"):
        get(server, root, timeout_s=0.2)


def test_no_network(server: Script, root: Path) -> None:
    """WP-2.14h AC3: no network is said with what to do."""
    unused = catalogue(server).model_copy()
    with serving() as closed:
        gone = catalogue(closed)
    with pytest.raises(DataDownloadError, match=r"cannot reach|answered with error|no secure"):
        get_data("tiny", gone, root=root)
    assert unused.get("tiny")


@pytest.mark.parametrize(
    ("reason", "match"),
    [
        (__import__("socket").gaierror(8, "x"), "cannot be looked up"),
        (__import__("ssl").SSLError("bad"), "no secure connection"),
    ],
)
def test_network_reasons(
    monkeypatch: pytest.MonkeyPatch, root: Path, reason: Exception, match: str
) -> None:
    """WP-2.14h AC3: name lookup and certificate failures are told apart."""

    class Opener:
        def open(self, *_: object, **__: object) -> None:
            raise data.urllib.error.URLError(reason)

    monkeypatch.setattr(data.urllib.request, "build_opener", lambda *_: Opener())
    with pytest.raises(DataDownloadError, match=match):
        get_data("openspeclib", root=root)


def test_disk_full(server: Script, root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """WP-2.14h AC3: free space is checked before anything is asked of the server."""
    monkeypatch.setattr(shutil, "disk_usage", lambda _: shutil._ntuple_diskusage(10, 10, 0))
    with pytest.raises(DataSpaceError, match="MB free"):
        get(server, root)
    assert not server.requests


@pytest.mark.parametrize(
    ("code", "error", "match"),
    [(errno.ENOSPC, DataSpaceError, "disk is full"), (errno.EACCES, DataError, "cannot write")],
)
def test_write_fails(
    server: Script,
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
    code: int,
    error: type[Exception],
    match: str,
) -> None:
    """WP-2.14h AC3: a disk that fills during a download is said, and nothing is visible."""
    real = os.open

    def full(path: object, flags: int, *args: int) -> int:
        if str(path).endswith(".part"):
            raise OSError(code, "no")
        return real(path, flags, *args)  # type: ignore[arg-type]

    monkeypatch.setattr(os, "open", full)
    with pytest.raises(error, match=match):
        get(server, root)
    assert not folder(root).exists()


def test_two_processes(server: Script, root: Path) -> None:
    """WP-2.14h AC3: a second process is told to wait, for get, import and remove."""
    folder(root).parent.mkdir(parents=True)
    held = try_lock(folder(root).parent / ".v1.0.0.lock")
    assert held is not None
    try:
        with pytest.raises(DataBusyError, match="wait"):
            get(server, root)
        with pytest.raises(DataBusyError):
            remove_data("tiny", catalogue(server), root=root)
    finally:
        os.close(held)
    assert not server.requests


def test_cancel_keeps_what_arrived(server: Script, root: Path) -> None:
    """WP-2.14h AC6: a caller can stop between pieces and go on later."""
    seen: list[DataProgress] = []
    with pytest.raises(DataCancelledError):
        get(
            server, root, progress=seen.append, cancelled=lambda: bool(seen and seen[-1].done_bytes)
        )
    assert not folder(root).exists()
    part = folder(root).parent / ".v1.0.0.partial" / "a.bin.part"
    assert 0 < part.stat().st_size < len(CONTENT["a.bin"])
    assert get(server, root).state == "installed"


def test_a_part_too_long_or_already_whole(server: Script, root: Path) -> None:
    """WP-2.14h AC2: a kept part longer than the file is dropped; a whole one is not asked for
    again."""
    staged = folder(root).parent / ".v1.0.0.partial"
    staged.mkdir(parents=True)
    (staged / "a.bin.part").write_bytes(CONTENT["a.bin"] + b"x")
    (staged / "b.bin.part").write_bytes(CONTENT["b.bin"])
    assert get(server, root).state == "installed"
    assert [n for n, _ in server.requests] == ["a.bin"]


def test_repair_and_keeping_other_files(server: Script, root: Path) -> None:
    """WP-2.14h AC2: a damaged file in an existing folder is replaced, others are left, and
    remove deletes only the set's own."""
    folder(root).mkdir(parents=True)
    (folder(root) / "a.bin").write_bytes(bytes(len(CONTENT["a.bin"])))
    (folder(root) / "b.bin").write_bytes(CONTENT["b.bin"])
    (folder(root) / "mine.txt").write_text("keep")
    plan = plan_install("tiny", catalogue(server), root=root)
    assert (plan.needed, plan.replaces) == (True, ("a.bin",))
    assert get(server, root).state == "installed"
    assert installed(root)
    assert [n for n, _ in server.requests] == ["a.bin"]
    done = remove_data("tiny", catalogue(server), root=root)
    assert sorted(done.removed) == sorted(CONTENT)
    assert [p.name for p in folder(root).iterdir()] == ["mine.txt"]
    assert remove_data("tiny", catalogue(server), root=root).removed == ()


def test_remove_keeps_what_it_did_not_install(server: Script, root: Path, tmp_path: Path) -> None:
    """WP-2.14h AC2: a file under a set's name with other content, or a link, is kept and
    named (review S2)."""
    folder(root).mkdir(parents=True)
    (folder(root) / "a.bin").write_bytes(b"my own")
    right = tmp_path / "right"
    right.write_bytes(CONTENT["b.bin"])
    (folder(root) / "b.bin").symlink_to(right)
    plan = plan_removal("tiny", catalogue(server), root=root)
    done = remove_data("tiny", catalogue(server), root=root)
    assert plan.removed == done.removed == ()
    assert sorted(done.kept) == ["a.bin", "b.bin"]
    assert (folder(root) / "a.bin").read_bytes() == b"my own"
    assert (folder(root) / "b.bin").is_symlink()


def test_remove_refuses_a_linked_folder(server: Script, root: Path, tmp_path: Path) -> None:
    """WP-2.14h AC5: nothing is removed through a link in place of the set's folder."""
    get(server, root)
    moved = tmp_path / "moved"
    folder(root).rename(moved)
    folder(root).symlink_to(moved)
    with pytest.raises(DataError, match="symbolic link"):
        remove_data("tiny", catalogue(server), root=root)
    assert sorted(p.name for p in moved.iterdir()) == sorted(CONTENT)


@pytest.mark.parametrize(
    "make",
    [
        "link",
        pytest.param(
            "fifo",
            marks=pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="Windows has no FIFOs"),
        ),
        "folder",
    ],
)
@pytest.mark.parametrize("name", ["a.bin.part", "a.bin"])
def test_only_plain_files_are_written_or_published(
    server: Script, root: Path, tmp_path: Path, make: str, name: str
) -> None:
    """WP-2.14h AC5: a link, FIFO or folder where a download is kept is refused, at once
    (review S3)."""
    staged = folder(root).parent / ".v1.0.0.partial"
    staged.mkdir(parents=True)
    victim = tmp_path / "victim"
    victim.write_bytes(CONTENT["a.bin"])
    if make == "link":
        (staged / name).symlink_to(victim)
    elif make == "fifo":
        os.mkfifo(staged / name)
    else:
        (staged / name).mkdir()
    with pytest.raises(DataError, match="delete it"):
        get(server, root)
    assert not folder(root).exists()
    assert victim.read_bytes() == CONTENT["a.bin"]


@pytest.mark.parametrize("where", ["final", "import"])
def test_a_folder_in_the_way(server: Script, root: Path, where: str) -> None:
    """WP-2.14h AC3: a folder where a file goes is named."""
    path = (
        folder(root) / "a.bin"
        if where == "final"
        else folder(root).parent / ".v1.0.0.partial" / "a.bin.import"
    )
    path.mkdir(parents=True)
    with pytest.raises(DataError, match="in the way"):
        get(server, root)


def test_an_import_link_is_not_written_through(server: Script, root: Path, tmp_path: Path) -> None:
    """WP-2.14h AC5: a link left where an import copies is replaced, its target untouched
    (review S3)."""
    source = tmp_path / "usb"
    source.mkdir()
    for name, content in CONTENT.items():
        (source / name).write_bytes(content)
    victim = tmp_path / "victim"
    victim.write_bytes(b"keep")
    staged = folder(root).parent / ".v1.0.0.partial"
    staged.mkdir(parents=True)
    (staged / "a.bin.import").symlink_to(victim)
    assert import_data("tiny", source, catalogue(server), root=root).state == "installed"
    assert victim.read_bytes() == b"keep"


def test_a_linked_parent_is_followed_and_shown(server: Script, root: Path, tmp_path: Path) -> None:
    """WP-2.14h AC5: a linked folder above the set's is resolved, and the real path is given."""
    elsewhere = tmp_path / "disk"
    elsewhere.mkdir()
    root.mkdir()
    (root / "sets").symlink_to(elsewhere)
    real = elsewhere.resolve() / "v1.0.0"
    assert plan_install("tiny", catalogue(server), root=root).path == real
    assert get(server, root).path == str(real)
    assert (real / "a.bin").is_file()


@pytest.mark.parametrize("failing", ["open", "read"])
def test_import_blames_the_source(
    server: Script,
    root: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failing: str,
) -> None:
    """WP-2.14h AC3: a source that cannot be read is named as the source."""
    for name, content in CONTENT.items():
        (tmp_path / name).write_bytes(content)
    real = Path.open

    class Broken:
        def __enter__(self) -> "Broken":
            return self

        def __exit__(self, *_: object) -> None:
            pass

        def read(self, _: int) -> bytes:
            raise OSError(errno.EIO, "bad sector")

    def opened(self: Path, mode: str = "r", *args: object, **kwargs: object) -> object:
        if self.parent == tmp_path and self.name == "a.bin":
            if failing == "read":
                return Broken()
            raise PermissionError(errno.EACCES, "Permission denied")
        return real(self, mode, *args, **kwargs)  # type: ignore[call-overload]

    monkeypatch.setattr(Path, "open", opened)
    with pytest.raises(DataError, match=re.escape(f"cannot read {tmp_path / 'a.bin'}")):
        import_data("tiny", tmp_path, catalogue(server), root=root)


def test_remove(server: Script, root: Path) -> None:
    """WP-2.14h AC2: remove deletes the files, an unfinished download and the empty folder."""
    assert remove_data("tiny", catalogue(server), root=root).removed == ()
    server.plan["b.bin"] = ["cut:10"]
    with pytest.raises(DataDownloadError):
        get(server, root)
    assert remove_data("tiny", catalogue(server), root=root).removed
    assert list_data(catalogue(server), root=root)[0].state == "missing"
    assert not folder(root).parent.joinpath(".v1.0.0.partial").exists()


def test_remove_fails(server: Script, root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """WP-2.14h AC3: a file that cannot be deleted is named."""
    get(server, root)

    def refuse(path: Path, *, missing_ok: bool = False) -> None:
        raise PermissionError(errno.EACCES, "Permission denied")

    monkeypatch.setattr(_os, "remove_file", refuse)
    with pytest.raises(DataError, match="cannot remove"):
        remove_data("tiny", catalogue(server), root=root)


def test_symlink_and_file_in_the_way(server: Script, root: Path, tmp_path: Path) -> None:
    """WP-2.14h AC5: ORSS does not write or delete through a symbolic link."""
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    folder(root).parent.mkdir(parents=True)
    folder(root).symlink_to(elsewhere)
    with pytest.raises(DataError, match="symbolic link"):
        get(server, root)
    folder(root).unlink()
    folder(root).write_text("")
    with pytest.raises(DataError, match="not a folder"):
        remove_data("tiny", catalogue(server), root=root)


def test_import(server: Script, root: Path, tmp_path: Path) -> None:
    """WP-2.14h AC2: import installs from a folder with the same checks and no request."""
    source = tmp_path / "usb"
    source.mkdir()
    for name, content in CONTENT.items():
        (source / name).write_bytes(content)
    seen: list[DataProgress] = []
    status = import_data("tiny", source, catalogue(server), root=root, progress=seen.append)
    assert status.state == "installed"
    assert installed(root)
    assert seen[-1].done_bytes == TOTAL
    assert not server.requests
    again = import_data("tiny", source, catalogue(server), root=root)
    assert again.state == "installed"


@pytest.mark.parametrize(
    ("make", "error", "match"),
    [
        (lambda c: c + b"x", DataVerificationError, "expected"),
        (lambda c: bytes(len(c)), DataVerificationError, "SHA-256"),
        (None, DataError, "lacks b.bin"),
    ],
)
def test_import_refuses(
    server: Script,
    root: Path,
    tmp_path: Path,
    make: object,
    error: type[Exception],
    match: str,
) -> None:
    """WP-2.14h AC3: a wrong or missing file installs nothing."""
    (tmp_path / "a.bin").write_bytes(CONTENT["a.bin"])
    if make is not None:
        (tmp_path / "b.bin").write_bytes(make(CONTENT["b.bin"]))  # type: ignore[operator]
    with pytest.raises(error, match=match):
        import_data("tiny", tmp_path, catalogue(server), root=root)
    assert not folder(root).exists()


def test_import_needs_a_folder(server: Script, root: Path, tmp_path: Path) -> None:
    """WP-2.14h AC3: a path that is not a folder is said."""
    with pytest.raises(DataError, match="not a folder"):
        import_data("tiny", tmp_path / "none", catalogue(server), root=root)


def test_manual_entries_and_no_home(
    server: Script, root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WP-2.14h AC2: data to fetch by hand is listed with its page and terms, and seen when it
    is there; without a home directory that is said."""
    status = list_data(catalogue(server), root=root)[1]
    assert (status.kind, status.state, status.page) == (
        "manual",
        "missing",
        "https://example.invalid/hand",
    )
    (root / "hand").mkdir(parents=True)
    (root / "hand" / "file.dat").write_text("x")
    assert list_data(catalogue(server), root=root)[1].state == "installed"
    monkeypatch.setattr(data, "data_dir", lambda: None)
    with pytest.raises(DataError, match="home directory"):
        list_data()


def test_plan_install(server: Script, root: Path) -> None:
    """WP-2.14h AC2: what installing would do counts what is kept and reads no network; a
    partly installed set still needs a yes."""
    plan = plan_install("tiny", catalogue(server), root=root)
    assert (plan.fetch_bytes, plan.needed, plan.replaces) == (TOTAL, True, ())
    server.plan["b.bin"] = ["cut:100"]
    with pytest.raises(DataDownloadError):
        get(server, root)
    rest = len(CONTENT["b.bin"]) - 100
    assert plan_install("tiny", catalogue(server), root=root).fetch_bytes == rest
    get(server, root)
    assert not plan_install("tiny", catalogue(server), root=root).needed
    (folder(root) / "b.bin").unlink()
    plan = plan_install("tiny", catalogue(server), root=root)
    assert (plan.needed, plan.fetch_bytes) == (True, len(CONTENT["b.bin"]))


def test_an_empty_hidden_folder_left_behind_goes(server: Script, root: Path) -> None:
    """WP-2.14h AC2: what a killed repair leaves empty is removed by the next get."""
    get(server, root)
    left = folder(root).parent / ".v1.0.0.partial"
    left.mkdir()
    get(server, root)
    assert not left.exists()
