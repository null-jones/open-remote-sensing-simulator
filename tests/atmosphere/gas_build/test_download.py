"""The HITRAN client and the one-time download: key handling, requests, manifest."""

from __future__ import annotations

import io
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from orss.atmosphere.gas_build import __main__ as command
from orss.atmosphere.gas_build import hitran, lines
from orss.errors import GasBuildError

KEY = "test-test-test-test-1234"


def test_key_comes_from_the_environment_or_a_private_file(key_file: Path) -> None:
    assert hitran.read_api_key({}, key_file) == KEY
    assert hitran.read_api_key({"HITRAN_API_KEY": "env-env-env-env-env"}, key_file).startswith(
        "env"
    )


def test_a_missing_key_says_how_to_make_the_file(tmp_path: Path) -> None:
    with pytest.raises(GasBuildError, match=r"save it in .*absent.*chmod 600"):
        hitran.read_api_key({}, tmp_path / "absent")


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no mode to open to others")
def test_a_key_file_others_can_read_is_refused(key_file: Path) -> None:
    key_file.chmod(0o644)
    with pytest.raises(GasBuildError, match="other users"):
        hitran.read_api_key({}, key_file)


def test_a_malformed_key_is_not_echoed(key_file: Path) -> None:
    key_file.write_text("secret value with spaces")
    with pytest.raises(GasBuildError) as caught:
        hitran.read_api_key({}, key_file)
    assert "secret" not in str(caught.value)


def test_default_key_file_is_under_the_home_folder() -> None:
    assert hitran.key_file_path().parts[-3:] == (".config", "orss", "hitran_api_key")


class Server:
    """Answers like HITRAN's API v2; records the URLs asked for."""

    def __init__(self, data: bytes = b"") -> None:
        self.urls: list[str] = []
        self.data = data

    def __call__(self, url: str) -> io.BytesIO:
        self.urls.append(url)
        if url.endswith("/info"):
            return io.BytesIO(_answer({"data": {"results_dir": "results"}}))
        if "/transitions?" in url:
            return io.BytesIO(_answer({"data": "abc.out"}))
        return io.BytesIO(self.data)


def _answer(content: object) -> bytes:
    return json.dumps({"status": "OK", "content": content}).encode()


def test_the_key_goes_only_to_hitran_over_https(tmp_path: Path) -> None:
    server = Server(b"rows")
    client = hitran.HitranClient(lambda: KEY, server)
    client.transitions((1, 2), 4000, 4100, client.results_dir(), tmp_path / "x.data")
    client.cia_file("O2-air_2024.cia", tmp_path / "a.cia")
    assert client.requests_made == 4
    assert all(url.startswith("https://hitran.org/") for url in server.urls)
    keyed = [url for url in server.urls if KEY in url]
    assert keyed == server.urls[:2]  # not the result file, not the CIA file
    assert (tmp_path / "x.data").read_bytes() == b"rows"
    assert not list(tmp_path.glob("*.part"))


@pytest.mark.parametrize(
    "failure",
    [
        lambda url: urllib.error.HTTPError(url, 403, url, {}, io.BytesIO(url.encode())),
        lambda url: urllib.error.URLError(url),
        lambda url: ValueError(f"bad url {url}"),
    ],
)
def test_no_failure_carries_the_key(failure) -> None:
    def refuse(url: str) -> io.BytesIO:
        raise failure(url)

    with pytest.raises(GasBuildError) as caught:
        hitran.HitranClient(lambda: KEY, refuse).results_dir()
    assert KEY not in str(caught.value)
    assert caught.value.__context__ is None
    assert "Not retried" in str(caught.value)


def test_redirects_are_not_followed() -> None:
    assert hitran._NoRedirect().redirect_request(None, None, 302, "", {}, "http://x") is None


@pytest.mark.parametrize(
    ("body", "message"),
    [
        (b"not json", "expected JSON"),
        (_answer({"data": {}}), "results_dir"),
        (_answer({"data": {"results_dir": "../up"}}), "plain path"),
        (b'{"status": "ERROR", "content": {}}', "expected JSON"),
    ],
)
def test_unexpected_answers_are_refused(body: bytes, message: str) -> None:
    client = hitran.HitranClient(lambda: KEY, lambda url: io.BytesIO(body))
    with pytest.raises(GasBuildError, match=message):
        client.results_dir()


def test_unsafe_file_names_are_refused(tmp_path: Path) -> None:
    client = hitran.HitranClient(lambda: KEY, lambda url: io.BytesIO(_answer({"data": "../x"})))
    with pytest.raises(GasBuildError, match="result file"):
        client.transitions((1,), 1, 2, "results", tmp_path / "x")
    with pytest.raises(GasBuildError, match="CIA"):
        client.cia_file("../x.cia", tmp_path / "x")


CIA_TEXT = f"{'O2-Air':>20}{1000:10}{2000:10}{2:7}{296:7}\n1000.0 1.0e-46\n2000.0 1.0e-46\n"


class FakeClient:
    def __init__(self, records) -> None:
        self.records = records
        self.calls: list[str] = []

    def results_dir(self) -> str:
        self.calls.append("info")
        return "results"

    def transitions(self, ids, low, high, folder, target: Path) -> None:
        molecule = next(m for m in lines.MOLECULES if m.iso_ids == ids)
        self.calls.append(molecule.name)
        rows = [self.records.par_line(molecule.number, "1", nu, 1e-25) for nu in (5000.0, 7000.0)]
        target.write_text("\n".join(rows) + "\n")

    def cia_file(self, name: str, target: Path) -> None:
        self.calls.append(name)
        target.write_text(CIA_TEXT)


@pytest.mark.usefixtures("fake_hapi")
def test_each_file_is_requested_once_and_recorded(tmp_path: Path, records) -> None:
    client = FakeClient(records)
    said: list[str] = []
    manifest = lines.download_all(tmp_path, client, said.append)
    assert len(client.calls) == 1 + len(lines.MOLECULES) + len(lines.CIA_FILES)
    entry = manifest["files"]["H2O.data"]
    assert entry["rows"] == 2
    assert entry["found_cm1"] == [5000.0, 7000.0]
    assert len(entry["sha256"]) == 64
    assert json.loads((tmp_path / "H2O.header").read_text())["number_of_rows"] == 2
    assert "do not commit" in said[0]
    assert "do not commit" in lines.read_manifest(tmp_path)["notice"]

    again = FakeClient(records)
    lines.download_all(tmp_path, again, said.append)
    assert again.calls == []

    (tmp_path / "H2O.data").write_text("changed")
    with pytest.raises(GasBuildError, match="checksum"):
        lines.download_all(tmp_path, FakeClient(records), said.append)


@pytest.mark.parametrize("content", ["", "short\n", "x" * 160 + "\n"])
@pytest.mark.usefixtures("fake_hapi")
def test_an_unusable_result_file_stops_the_run(tmp_path: Path, records, content: str) -> None:
    (tmp_path / "H2O.data").write_text(content)
    with pytest.raises(GasBuildError, match="H2O"):
        lines.download_all(tmp_path, FakeClient(records), lambda text: None)


class Extending(FakeClient):
    """Gives one new line and one already held for water, and nothing for oxygen."""

    def transitions(self, ids, low, high, folder, target: Path) -> None:
        molecule = next(m for m in lines.MOLECULES if m.iso_ids == ids)
        self.calls.append((molecule.name, low, high))
        if molecule.name == "O2":
            raise hitran.NoLinesError("HITRAN request for lines failed: HTTP 404")
        rows = [self.records.par_line(molecule.number, "1", nu, 1e-25) for nu in (low + 1, 5000.0)]
        target.write_text("\n".join(rows[: 1 if high < 5000 else 2]) + "\n")


@pytest.mark.usefixtures("fake_hapi")
def test_an_existing_folder_is_extended_not_downloaded_again(tmp_path: Path, records) -> None:
    lines.download_all(tmp_path, FakeClient(records), lambda text: None, numin_cm1=3965.0)
    before = (tmp_path / "H2O.data").read_text().splitlines()

    client = Extending(records)
    said: list[str] = []
    manifest = lines.download_all(tmp_path, client, said.append, numin_cm1=3928.0)
    asked = {call[1:] for call in client.calls if isinstance(call, tuple)}
    assert asked == {(3928.0, 3965.0)}
    after = (tmp_path / "H2O.data").read_text().splitlines()
    assert len(after) == len(before) + 1
    assert float(after[0][3:15]) == pytest.approx(3929.0)
    water = manifest["files"]["H2O.data"]
    assert water["rows"] == 3
    assert water["requested_cm1"] == [3928.0, lines.NUMAX_CM1]
    assert json.loads((tmp_path / "H2O.header").read_text())["number_of_rows"] == 3
    # Oxygen has no lines there: its file stands, and is not asked for again.
    assert manifest["files"]["O2.data"]["rows"] == 2
    assert any("no lines" in text for text in said)
    again = Extending(records)
    lines.download_all(tmp_path, again, said.append, numin_cm1=3928.0)
    assert again.calls == []


def test_a_404_to_a_query_for_lines_is_told_apart(tmp_path: Path) -> None:
    def missing(url: str) -> io.BytesIO:
        raise urllib.error.HTTPError(url, 404, "no", {}, io.BytesIO(b""))

    client = hitran.HitranClient(lambda: KEY, missing)
    with pytest.raises(hitran.NoLinesError):
        client.transitions((36,), 3928, 3965, "results", tmp_path / "x")
    with pytest.raises(GasBuildError) as caught:
        client.cia_file("O2-air_2024.cia", tmp_path / "x")
    assert not isinstance(caught.value, hitran.NoLinesError)


def test_the_requests_name_no_project(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = {}

    class Opener:
        def open(self, request, timeout):
            seen.update(request.headers)
            return io.BytesIO(b"")

    monkeypatch.setattr(urllib.request, "build_opener", lambda *a: Opener())
    hitran._default_open("https://hitran.org/x")
    assert "orss" not in str(seen).lower()


def test_a_damaged_manifest_is_reported(tmp_path: Path) -> None:
    (tmp_path / "manifest.json").write_text("{")
    with pytest.raises(GasBuildError, match="damaged"):
        lines.read_manifest(tmp_path)


def test_the_command_reports_a_missing_key_and_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("HITRAN_API_KEY", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    assert command.main(["--data-dir", str(tmp_path / "data")]) == 1
    assert "no HITRAN API key" in capsys.readouterr().err


class Response(io.BytesIO):
    """A body with the headers a server sends."""

    def __init__(self, body: bytes, **headers: str) -> None:
        super().__init__(body)
        self.headers = {k.replace("_", "-"): v for k, v in headers.items()}


@pytest.mark.parametrize(
    ("body", "headers", "said"),
    [
        (b"x" * 40, {"Content_Length": "100"}, "cut off"),
        (b"<html>sign in</html>", {"Content_Type": "text/html"}, "web page"),
        (b"  <!DOCTYPE html>", {}, "web page"),
    ],
    ids=["cut", "page-by-type", "page-by-content"],
)
def test_a_cut_off_file_or_a_web_page_is_refused(
    tmp_path: Path, body: bytes, headers: dict[str, str], said: str
) -> None:
    """WP-2.14l AC3: nothing is left under the name."""
    client = hitran.HitranClient(lambda: KEY, lambda url: Response(body, **headers))
    with pytest.raises(GasBuildError, match=said):
        client.cia_file("O2-air_2024.cia", tmp_path / "a.cia")
    assert not list(tmp_path.iterdir())


def test_a_file_above_the_size_limit_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WP-2.14l AC3: a file as long as announced but larger than any HITRAN sends."""
    monkeypatch.setattr(hitran, "MAX_DOWNLOAD_BYTES", 10)
    client = hitran.HitranClient(lambda: KEY, lambda url: io.BytesIO(b"x" * 11))
    with pytest.raises(GasBuildError, match="larger than"):
        client.cia_file("O2-air_2024.cia", tmp_path / "a.cia")
    assert not list(tmp_path.iterdir())


@pytest.mark.usefixtures("fake_hapi")
@pytest.mark.parametrize("name", ["H2O.data", "O2-air_2024.cia"])
def test_a_bad_file_is_deleted_and_not_recorded(tmp_path: Path, records, name: str) -> None:
    """WP-2.14l AC3: the next run asks for it again."""

    class Bad(FakeClient):
        def transitions(self, iso_ids, low, high, results_dir, target):  # type: ignore[no-untyped-def]
            super().transitions(iso_ids, low, high, results_dir, target)
            if target.name == name:
                target.write_text("cut short\n")

        def cia_file(self, wanted: str, target: Path) -> None:
            super().cia_file(wanted, target)
            if wanted == name:
                target.write_text("")

    with pytest.raises(GasBuildError):
        lines.download_all(tmp_path, Bad(records), lambda _: None)
    assert not (tmp_path / name).exists()
    assert name not in lines.read_manifest(tmp_path)["files"]
    lines.download_all(tmp_path, FakeClient(records), lambda _: None)
    assert name in lines.read_manifest(tmp_path)["files"]
