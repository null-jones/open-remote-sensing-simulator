"""``orss studio``: one running Studio per person and workspace, and how it is ended.

A running Studio holds a lock and keeps a record, both in a folder only its user can read: the
port it listens on and its access token. A second start trusts neither the port nor whoever
answers on it. It sends a fresh nonce and accepts only an answer keyed with the token from the
record (:func:`answers`), so the token itself is never sent; then it opens the browser with a
one-time stand-in for the token (:func:`opening_url`), so that the token is not in the
command line of the browser, which other users of the machine can read.
"""

from __future__ import annotations

import hashlib
import hmac
import http.client
import json
import os
import secrets
import socket
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from orss._folders import data_dir
from orss._fsutil import try_lock
from orss.errors import JobError, OrssError
from orss.services.jobs import JobRunner

__all__ = [
    "HELLO_PATH",
    "HOST",
    "PREFERRED_PORT",
    "Claim",
    "Instance",
    "Record",
    "StudioError",
    "StudioSession",
    "answers",
    "listening_socket",
    "opening_url",
    "running_jobs",
    "stop_jobs",
]

HOST = "127.0.0.1"
PREFERRED_PORT = 8000
HELLO_PATH = "/api/v1/studio/hello"

_TICKET_S = 120.0
"""How long a browser has to use the address it was opened with."""
PRINTED_TICKET_S = 3600.0
"""How long an address printed for a person to open stays good."""

_UNFINISHED: tuple[Literal["queued", "starting", "running"], ...] = (
    "queued",
    "starting",
    "running",
)


class StudioError(OrssError):
    """``orss studio`` can neither open a running ORSS nor start one."""

    code = "studio_unavailable"


@dataclass(frozen=True)
class Record:
    """What a running Studio leaves for the next start."""

    port: int
    token: str


@dataclass(frozen=True)
class Claim:
    """The lock of the one Studio of a workspace, held by this process until closed."""

    descriptor: int

    def release(self) -> None:
        os.close(self.descriptor)


class Instance:
    """The lock and record of the Studio of one workspace.

    Args:
        workspace: the workspace served; two workspaces have two Studios.
        folder: where to keep the files; by default in the user's data folder.

    Raises:
        StudioError: no folder is given and there is no home directory.
    """

    def __init__(self, workspace: Path, *, folder: Path | None = None) -> None:
        if folder is None:
            base = data_dir()
            if base is None:
                raise StudioError("There is no home directory to keep the running ORSS in.")
            folder = base / "studio"
        key = hashlib.sha256(os.fsencode(os.path.realpath(workspace))).hexdigest()[:16]
        self.folder = folder
        self.lock_path = folder / f"{key}.lock"
        self.record_path = folder / f"{key}.json"

    def claim(
        self,
        *,
        wait_s: float = 60.0,
        sleep: Callable[[float], None] = time.sleep,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> Claim | Record:
        """The lock, if no Studio holds it; else the record of the one that does, once it has
        proved itself. One that is still starting or quitting is waited for.

        Raises:
            StudioError: the holder did not answer within ``wait_s``.
        """
        self.folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.folder.chmod(0o700)
        deadline = monotonic() + wait_s
        while True:
            descriptor = try_lock(self.lock_path)
            if descriptor is not None:
                self.forget()  # left by a Studio that was killed
                return Claim(descriptor)
            record = self.read()
            if record is not None and answers(record):
                return record
            if monotonic() >= deadline:
                raise StudioError(
                    "ORSS is already running but does not answer. End its process and try again."
                )
            sleep(0.2)

    def write(self, record: Record) -> None:
        """Keep the record, readable by its user only (call with the lock held)."""
        part = self.record_path.with_suffix(".part")
        part.unlink(missing_ok=True)
        descriptor = os.open(part, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump({"port": record.port, "token": record.token}, stream)
        part.replace(self.record_path)

    def read(self) -> Record | None:
        """The record, or ``None`` if there is none that can be used."""
        try:
            data = json.loads(self.record_path.read_text(encoding="utf-8"))
            port, token = data["port"], data["token"]
        except (OSError, ValueError, KeyError, TypeError):
            return None
        if not (isinstance(port, int) and 0 < port < 65536 and isinstance(token, str) and token):
            return None
        return Record(port, token)

    def forget(self) -> None:
        self.record_path.unlink(missing_ok=True)


def _mac(token: str, *parts: object) -> str:
    message = ":".join(str(part) for part in parts).encode()
    return hmac.new(token.encode(), message, hashlib.sha256).hexdigest()


def answers(record: Record, *, timeout_s: float = 2.0) -> bool:
    """Whether the server on the record's port knows the record's token. Nothing secret is
    sent, no proxy is used, and a redirect is not followed."""
    nonce = secrets.token_hex(16)
    connection = http.client.HTTPConnection(HOST, record.port, timeout=timeout_s)
    try:
        connection.request("GET", f"{HELLO_PATH}?nonce={nonce}")
        response = connection.getresponse()
        if response.status != 200:
            return False
        proof = json.loads(response.read(1024))["proof"]
    except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError):
        return False
    finally:
        connection.close()
    expected = _mac(record.token, "hello", record.port, nonce)
    return isinstance(proof, str) and hmac.compare_digest(proof.encode(), expected.encode())


def opening_url(
    record: Record, *, good_for_s: float = _TICKET_S, clock: Callable[[], float] = time.time
) -> str:
    """The address that opens the Studio once: it holds a one-time ticket, not the token."""
    expires = int(clock() + good_for_s)
    nonce = secrets.token_hex(16)
    ticket = f"{expires}.{nonce}.{_mac(record.token, 'ticket', record.port, expires, nonce)}"
    return f"http://{HOST}:{record.port}/?token={ticket}"


class StudioSession:
    """The server's side of one run of ``orss studio``.

    Args:
        record: the port listened on and the token required.
        clock: the time in seconds since 1970, to expire tickets.
    """

    def __init__(self, record: Record, *, clock: Callable[[], float] = time.time) -> None:
        self.record = record
        self.on_quit: Callable[[], None] = lambda: None
        """Ends the server; set by whoever runs it."""
        self._clock = clock
        self._used: set[str] = set()
        self._lock = threading.Lock()

    def proof(self, nonce: str) -> str:
        return _mac(self.record.token, "hello", self.record.port, nonce)

    def redeem(self, ticket: str) -> bool:
        """True once for each ticket of this run that has not expired."""
        expires, _, rest = ticket.partition(".")
        nonce, _, mac = rest.partition(".")
        if not (expires.isascii() and expires.isdigit() and len(expires) <= 12):
            return False
        expected = _mac(self.record.token, "ticket", self.record.port, int(expires), nonce)
        if not hmac.compare_digest(mac.encode("utf-8", "replace"), expected.encode()):
            return False
        with self._lock:
            if int(expires) < self._clock() or nonce in self._used:
                return False
            self._used.add(nonce)
        return True


def _listened_to(port: int) -> bool:
    with socket.socket() as probe:
        probe.settimeout(0.5)
        return probe.connect_ex((HOST, port)) == 0


def listening_socket(preferred: int = PREFERRED_PORT) -> socket.socket:
    """A listening loopback socket on ``preferred``, or on a free port if that one is taken.

    Some systems let a bind on 127.0.0.1 succeed beside a listener on every interface, which
    would take its local requests from it; so a port that anything answers on counts as taken.
    """
    if preferred and not _listened_to(preferred):
        try:
            return socket.create_server((HOST, preferred), backlog=2048)
        except OSError:
            pass
    return socket.create_server((HOST, 0), backlog=2048)


def _unfinished(runner: JobRunner, state: Literal["queued", "starting", "running"]) -> list[str]:
    ids: list[str] = []
    cursor = None
    while True:
        page = runner.list_jobs(states=(state,), limit=1000, cursor=cursor)
        ids += [job.job_id for job in page.jobs]
        cursor = page.next_cursor
        if cursor is None:
            return ids


def running_jobs(runner: JobRunner) -> int:
    """The jobs that have not ended: queued, starting or running."""
    return sum(len(_unfinished(runner, state)) for state in _UNFINISHED)


def stop_jobs(runner: JobRunner) -> None:
    """Cancel every job that has not ended, the waiting ones first so that none starts in the
    place of a stopped one. A running job stops in its own process, also after the server."""
    for state in _UNFINISHED:
        for job_id in _unfinished(runner, state):
            try:
                runner.cancel(job_id)
            except JobError:
                continue  # an unreadable job must not keep ORSS from quitting
