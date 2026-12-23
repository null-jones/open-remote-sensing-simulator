"""``orss studio``: the one running Studio of a workspace, its port, proof and tickets."""

import http.server
import json
import os
import socket
import stat
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest

from orss.services.jobs import JobRunner, OperationRegistry
from orss.services.studio import (
    Claim,
    Instance,
    Record,
    StudioError,
    StudioSession,
    answers,
    listening_socket,
    opening_url,
    running_jobs,
    stop_jobs,
)

TOKEN = "a-token-that-must-not-be-sent"  # noqa: S105


@contextmanager
def listener(body: bytes, status: int = 200) -> Iterator[tuple[int, list[str]]]:
    """Some other program on a port, keeping everything that is sent to it."""
    seen: list[str] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            seen.append(f"{self.requestline}\n{self.headers}")
            self.send_response(status)
            self.send_header("Location", "http://example.invalid/")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args: object) -> None:
            pass

    with http.server.HTTPServer(("127.0.0.1", 0), Handler) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            yield server.server_address[1], seen
        finally:
            server.shutdown()


@pytest.mark.parametrize(
    ("body", "status"),
    [
        (b'{"proof": "' + b"0" * 64 + b'"}', 200),
        (b'{"proof": "\\u00e9"}', 200),
        (b'{"proof": 1}', 200),
        (b"[]", 200),
        (b"<html>", 200),
        (b"", 302),
    ],
)
def test_a_listener_is_not_taken_for_orss_and_never_sees_the_token(
    body: bytes, status: int
) -> None:
    with listener(body, status) as (port, seen):
        assert not answers(Record(port, TOKEN))
    assert len(seen) == 1
    assert TOKEN not in seen[0]


def test_nothing_listening_does_not_answer() -> None:
    with socket.socket() as taken:
        taken.bind(("127.0.0.1", 0))  # bound and not listening: connections are refused
        assert not answers(Record(taken.getsockname()[1], TOKEN))


def test_a_proof_is_only_good_for_its_own_port() -> None:
    nonce = "0" * 32
    assert StudioSession(Record(1, TOKEN)).proof(nonce) != StudioSession(Record(2, TOKEN)).proof(
        nonce
    )


def test_a_ticket_opens_once_before_it_expires() -> None:
    now = [1000.0]
    session = StudioSession(Record(8000, TOKEN), clock=lambda: now[0])
    url = opening_url(session.record, good_for_s=60, clock=lambda: now[0])
    assert url.startswith("http://127.0.0.1:8000/?token=")
    assert TOKEN not in url
    ticket = url.partition("token=")[2]
    assert session.redeem(ticket)
    assert not session.redeem(ticket)

    late = opening_url(session.record, good_for_s=60, clock=lambda: now[0]).partition("=")[2]
    now[0] += 61
    assert not session.redeem(late)


@pytest.mark.parametrize("change", ["", "x", "1.2.3", "é.é.é", "9" * 5000 + ".a.b", "-1.a.b"])
def test_a_made_up_ticket_opens_nothing(change: str) -> None:
    assert not StudioSession(Record(8000, TOKEN)).redeem(change)


def test_a_ticket_with_a_later_expiry_or_of_another_run_is_refused() -> None:
    session = StudioSession(Record(8000, TOKEN))
    expires, nonce, mac = opening_url(session.record).partition("=")[2].split(".")
    assert not session.redeem(f"{int(expires) + 1}.{nonce}.{mac}")
    other = opening_url(Record(8000, "another-token")).partition("=")[2]
    assert not session.redeem(other)


def test_the_lock_and_record_are_of_one_workspace(tmp_path: Path) -> None:
    first = Instance(tmp_path / "a", folder=tmp_path / "state")
    second = Instance(tmp_path / "b", folder=tmp_path / "state")
    claims = [first.claim(), second.claim()]
    assert all(isinstance(claim, Claim) for claim in claims)
    for claim in claims:
        assert isinstance(claim, Claim)
        claim.release()


def test_the_record_and_its_folder_are_for_their_user_only(tmp_path: Path) -> None:
    instance = Instance(tmp_path / "w", folder=tmp_path / "state")
    claim = instance.claim()
    assert isinstance(claim, Claim)
    instance.write(Record(8000, TOKEN))
    assert instance.read() == Record(8000, TOKEN)
    if os.name == "posix":
        assert stat.S_IMODE(instance.folder.stat().st_mode) == 0o700
        assert stat.S_IMODE(instance.record_path.stat().st_mode) == 0o600
    claim.release()


@pytest.mark.parametrize(
    "text", ["", "[]", '{"port": 1}', '{"port": "1", "token": "t"}', '{"port": 0, "token": "t"}']
)
def test_an_unusable_record_is_none(tmp_path: Path, text: str) -> None:
    instance = Instance(tmp_path / "w", folder=tmp_path)
    instance.record_path.write_text(text)
    assert instance.read() is None


def test_a_holder_that_does_not_answer_is_not_opened_and_is_reported(tmp_path: Path) -> None:
    """Something else listens on the recorded port while another process holds the lock."""
    instance = Instance(tmp_path / "w", folder=tmp_path / "state")
    held = instance.claim()
    assert isinstance(held, Claim)
    clock = iter(range(100))
    with listener(b"{}") as (port, seen):
        instance.write(Record(port, TOKEN))
        with pytest.raises(StudioError, match="does not answer"):
            instance.claim(wait_s=3, sleep=lambda _: None, monotonic=lambda: float(next(clock)))
    assert seen
    assert all(TOKEN not in request for request in seen)
    held.release()


def test_a_record_left_by_a_killed_studio_is_dropped(tmp_path: Path) -> None:
    instance = Instance(tmp_path / "w", folder=tmp_path / "state")
    instance.folder.mkdir()
    instance.write(Record(9, TOKEN))
    claim = instance.claim()
    assert isinstance(claim, Claim)
    assert instance.read() is None
    claim.release()


def test_a_taken_port_gives_another_one() -> None:
    with listening_socket(0) as first:
        taken = first.getsockname()[1]
        with listening_socket(taken) as second:
            assert second.getsockname()[0] == "127.0.0.1"
            assert second.getsockname()[1] not in (0, taken)
    with listening_socket(taken) as again:
        assert again.getsockname()[1] == taken


def test_a_port_another_program_listens_on_everywhere_counts_as_taken() -> None:
    with socket.create_server(("0.0.0.0", 0)) as other:  # noqa: S104
        taken = other.getsockname()[1]
        with listening_socket(taken) as ours:
            assert ours.getsockname()[1] != taken


def test_a_state_folder_others_could_read_is_tightened(tmp_path: Path) -> None:
    folder = tmp_path / "state"
    folder.mkdir()
    folder.chmod(0o755)
    claim = Instance(tmp_path / "w", folder=folder).claim()
    assert isinstance(claim, Claim)
    if os.name == "posix":
        assert stat.S_IMODE(folder.stat().st_mode) == 0o700
    claim.release()


def test_a_workspace_is_one_however_it_is_written(tmp_path: Path) -> None:
    folder = tmp_path / "state"
    first = Instance(tmp_path / "MyWork", folder=folder)  # makes it
    (tmp_path / "link").symlink_to(tmp_path / "MyWork", target_is_directory=True)
    assert Instance(tmp_path / "link", folder=folder).lock_path == first.lock_path
    other_case = tmp_path / "mywork"
    if not other_case.exists():
        pytest.skip("this file system tells the two spellings apart")
    assert Instance(other_case, folder=folder).lock_path == first.lock_path


class _Proving(http.server.BaseHTTPRequestHandler):
    session: StudioSession

    def do_GET(self) -> None:
        nonce = self.path.partition("nonce=")[2]
        body = json.dumps({"proof": self.session.proof(nonce)}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args: object) -> None:
        pass


def test_a_second_start_waits_for_one_that_is_still_starting(tmp_path: Path) -> None:
    """The first holds the lock and writes its record, and answers, only after a while."""
    first = Instance(tmp_path / "w", folder=tmp_path / "state")
    held = first.claim()
    assert isinstance(held, Claim)
    now = [0.0]
    said: list[str] = []
    with http.server.HTTPServer(("127.0.0.1", 0), _Proving) as server:
        record = Record(server.server_address[1], TOKEN)
        _Proving.session = StudioSession(record)
        threading.Thread(target=server.serve_forever, daemon=True).start()

        def sleep(seconds: float) -> None:
            now[0] += 1.0
            if now[0] == 10:
                first.write(record)

        try:
            found = first.claim(sleep=sleep, monotonic=lambda: now[0], waiting=said.append)
        finally:
            server.shutdown()
    held.release()
    assert found == record
    assert len(said) == 1
    assert f"process {os.getpid()}" in said[0]


def test_a_holder_that_never_answers_is_named(tmp_path: Path) -> None:
    instance = Instance(tmp_path / "w", folder=tmp_path / "state")
    held = instance.claim()
    assert isinstance(held, Claim)
    now = [0.0]
    said: list[float] = []

    def sleep(seconds: float) -> None:
        now[0] += 0.5

    with pytest.raises(StudioError, match=f"process {os.getpid()}"):
        instance.claim(
            wait_s=10,
            sleep=sleep,
            monotonic=lambda: now[0],
            waiting=lambda line: said.append(now[0]),
        )
    assert said == [3.0]
    held.release()


def test_forwarding_pages_are_private_and_go_when_used_or_expired(tmp_path: Path) -> None:
    instance = Instance(tmp_path / "w", folder=tmp_path / "state")
    claim = instance.claim()
    assert isinstance(claim, Claim)
    record = Record(8000, TOKEN)
    session = StudioSession(record)
    session.on_redeemed = lambda nonce: instance.sweep(used=nonce)
    used_url = opening_url(record)
    used = instance.forwarding_page(used_url)
    waiting = instance.forwarding_page(opening_url(record))
    expired = instance.forwarding_page(opening_url(record, good_for_s=-1))
    if os.name == "posix":
        assert stat.S_IMODE(used.stat().st_mode) == 0o600
    assert used_url in used.read_text()
    assert TOKEN not in used.read_text()
    instance.sweep()
    assert (used.exists(), waiting.exists(), expired.exists()) == (True, True, False)
    assert session.redeem(used_url.partition("token=")[2])
    assert (used.exists(), waiting.exists()) == (False, True)
    claim.release()
    again = instance.claim()  # a new run drops what the last one left
    assert isinstance(again, Claim)
    assert not waiting.exists()
    again.release()


def test_stopping_cancels_the_waiting_jobs_too(tmp_path: Path) -> None:
    runner = JobRunner(
        tmp_path / "jobs", max_concurrent=1, registry=OperationRegistry.with_builtins()
    )
    ids = [
        runner.submit("test.sleep_count", {"steps": 600, "step_interval_s": 0.1}).job_id
        for _ in range(3)
    ]
    assert running_jobs(runner) == 3
    stop_jobs(runner)
    states = [runner.wait(job, timeout_s=60).status.state for job in ids]
    assert states == ["cancelled"] * 3
    assert running_jobs(runner) == 0
