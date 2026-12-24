"""``orss studio``: one running Studio per person and workspace, and how it is ended.

A running Studio holds a lock and keeps a record, both in a folder only its user can read: the
port it listens on and its access token. A second start trusts neither the port nor whoever
answers on it. It sends a fresh nonce and accepts only an answer keyed with the token from the
record (:func:`answers`), so the token itself is never sent; then it opens the browser with a
one-time stand-in for the token (:func:`opening_url`). A command line can be read by other
users of the machine, who could use even that stand-in before the browser does, so where the
browser is given its address as an argument it gets a private file that forwards to it
(:meth:`Instance.forwarding_page`).
"""

from __future__ import annotations

import contextlib
import errno
import hashlib
import hmac
import html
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

from orss import _os
from orss._folders import data_dir
from orss._fsutil import try_lock
from orss.errors import OrssError, StudioError
from orss.services.jobs import JobRunner

__all__ = [
    "HELLO_PATH",
    "HOST",
    "PREFERRED_PORT",
    "PRINTED_TICKET_S",
    "QUIT_PATH",
    "Claim",
    "Instance",
    "Record",
    "StudioError",
    "StudioSession",
    "answers",
    "listening_socket",
    "opening_url",
    "quit_running",
    "running_jobs",
    "running_jobs_of",
    "stop_jobs",
]

HOST = "127.0.0.1"
PREFERRED_PORT = 8000
HELLO_PATH = "/api/v1/studio/hello"
QUIT_PATH = "/api/v1/studio/quit"

_TICKET_S = 120.0
"""How long a browser has to use the address it was opened with."""
PRINTED_TICKET_S = 3600.0
"""How long an address printed for a person to open stays good."""

_WAIT_SAID_S = 3.0
"""A second start that has waited this long says what it waits for."""

_UNFINISHED: tuple[Literal["queued", "starting", "running"], ...] = (
    "queued",
    "starting",
    "running",
)


@dataclass(frozen=True)
class Record:
    """What a running Studio leaves for the next start."""

    port: int
    token: str
    version: str = ""
    """The ORSS version that runs; empty if it did not say."""


@dataclass(frozen=True)
class Claim:
    """The lock of the one Studio of a workspace, held by this process until closed."""

    descriptor: int

    def release(self) -> None:
        os.close(self.descriptor)


class Instance:
    """The lock and record of the Studio of one workspace.

    Args:
        workspace: the workspace served, made if it is missing; two workspaces have two
            Studios. It is told apart by its folder on disk, not by how it was typed.
        folder: where to keep the files; by default in the user's data folder.

    Raises:
        StudioError: no folder is given and there is no home directory.
        OSError: the workspace cannot be made.
    """

    def __init__(self, workspace: Path, *, folder: Path | None = None) -> None:
        if folder is None:
            base = data_dir()
            if base is None:
                raise StudioError("There is no home directory to keep the running ORSS in.")
            folder = base / "studio"
        workspace.mkdir(parents=True, exist_ok=True)
        found = workspace.stat()
        folder_is = f"{found.st_dev}:{found.st_ino}"
        if not found.st_ino:  # a file system that numbers no files: every folder would be one
            folder_is = os.path.normcase(workspace.resolve())
        key = hashlib.sha256(folder_is.encode()).hexdigest()[:16]
        self._key = key
        self.folder = folder
        self.lock_path = folder / f"{key}.lock"
        self.record_path = folder / f"{key}.json"

    def claim(
        self,
        *,
        wait_s: float = 60.0,
        sleep: Callable[[float], None] = time.sleep,
        monotonic: Callable[[], float] = time.monotonic,
        waiting: Callable[[str], None] = lambda line: None,
    ) -> Claim | Record:
        """The lock, if no Studio holds it; else the record of the one that does, once it has
        proved itself. One that is still starting or quitting is waited for, and ``waiting`` is
        told once if that takes a while.

        Raises:
            StudioError: the holder did not answer within ``wait_s``.
        """
        self.folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.folder.chmod(0o700)
        start = monotonic()
        said = False
        while True:
            descriptor = try_lock(self.lock_path)
            if descriptor is not None:
                os.ftruncate(descriptor, 0)
                os.write(descriptor, str(os.getpid()).encode())
                self.forget()  # left by a Studio that was killed
                self.sweep(every=True)
                return Claim(descriptor)
            record = self.read()
            if record is not None and answers(record):
                return record
            waited = monotonic() - start
            if waited >= wait_s:
                raise StudioError(
                    f"ORSS is already running ({self._holder()}) but does not answer. End that "
                    "process and try again."
                )
            if waited >= _WAIT_SAID_S and not said:
                said = True
                waiting(f"Waiting for ORSS, which is already running ({self._holder()}) …")
            sleep(0.2)

    def _holder(self) -> str:
        try:
            text = self.lock_path.read_text(encoding="ascii").strip()
        except (OSError, ValueError):
            text = ""
        return f"process {text}" if text.isdigit() else "its process id is unknown"

    def forwarding_page(self, url: str) -> Path:
        """A file only its user can read that sends a browser to ``url``, an address of
        :func:`opening_url`. It is removed when the ticket in the address is used or expires.
        """
        expires, nonce = url.partition("token=")[2].split(".")[:2]
        path = self.folder / f"{self._key}.open-{expires}-{nonce}.html"
        address = html.escape(url, quote=True)
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(
                '<!doctype html><meta charset="utf-8"><meta name="referrer" content="no-referrer">'
                f'<meta http-equiv="refresh" content="0;url={address}"><title>ORSS</title>'
                f'<a href="{address}">Open ORSS Studio</a>\n'
            )
        return path

    def sweep(
        self, *, used: str | None = None, every: bool = False, now: float | None = None
    ) -> None:
        """Remove forwarding pages: those of expired tickets, the one of the ticket ``used``
        and, with ``every``, all of them."""
        now = time.time() if now is None else now
        for path in self.folder.glob(f"{self._key}.open-*.html"):
            expires, _, nonce = path.stem.partition(".open-")[2].partition("-")
            if every or nonce == used or not expires.isdigit() or int(expires) < now:
                with contextlib.suppress(OSError):
                    path.unlink()

    def write(self, record: Record) -> None:
        """Keep the record, readable by its user only (call with the lock held)."""
        part = self.record_path.with_suffix(".part")
        _os.remove_file(part, missing_ok=True)
        descriptor = os.open(part, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(
                {"port": record.port, "token": record.token, "version": record.version}, stream
            )
        _os.replace(part, self.record_path)  # waits out a reader on Windows

    def read(self) -> Record | None:
        """The record, or ``None`` if there is none that can be used."""
        try:
            data = json.loads(self.record_path.read_text(encoding="utf-8"))
            port, token = data["port"], data["token"]
            version = str(data.get("version", ""))
        except (OSError, ValueError, KeyError, TypeError):
            return None
        if not (isinstance(port, int) and 0 < port < 65536 and isinstance(token, str) and token):
            return None
        return Record(port, token, version)

    def forget(self) -> None:
        _os.remove_file(self.record_path, missing_ok=True)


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
        self.on_redeemed: Callable[[str], None] = lambda nonce: None
        """Told the nonce of each ticket that was used."""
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
        self.on_redeemed(nonce)
        return True


def _listened_to(port: int) -> bool:
    with socket.socket() as probe:
        probe.settimeout(0.5)
        return probe.connect_ex((HOST, port)) == 0


def port_in_use(host: str, port: int) -> bool:
    """Whether something already listens where a server is about to (``port`` 0: never).
    Anything else that would stop it, such as a name that does not resolve, is left to the
    server to say."""
    if not port:
        return False
    try:
        found = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM, flags=socket.AI_PASSIVE)
    except OSError:
        return False
    for family, kind, protocol, _, address in found:
        with socket.socket(family, kind, protocol) as probe:
            if os.name == "posix":  # as the server binds: a port just closed is free
                probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                probe.bind(address)
            except OSError as exc:
                if exc.errno == errno.EADDRINUSE:
                    return True
    return False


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


def running_jobs(runner: JobRunner) -> int | None:
    """The jobs that have not ended: queued, starting or running. ``None`` if that cannot be
    told, for example because the workspace was removed or is read-only."""
    try:
        return sum(len(_unfinished(runner, state)) for state in _UNFINISHED)
    except (OrssError, OSError):
        return None


def stop_jobs(runner: JobRunner) -> None:
    """Cancel every job that has not ended, the waiting ones first so that none starts in the
    place of a stopped one. A running job stops in its own process, also after the server.
    Jobs that cannot be read or cancelled are left: they must not keep ORSS from quitting."""
    for state in _UNFINISHED:
        try:
            ids = _unfinished(runner, state)
        except (OrssError, OSError):
            continue
        for job_id in ids:
            with contextlib.suppress(OrssError, OSError):
                runner.cancel(job_id)


def running_jobs_of(record: Record, *, timeout_s: float = 10.0) -> int | None:
    """The jobs of a running Studio that have not ended, asked over its HTTP API, also of an
    older version; ``None`` if it cannot be told. At most 1000 are counted. The token is sent
    (see :func:`quit_running`)."""
    query = "&".join(f"state={state}" for state in _UNFINISHED)
    connection = http.client.HTTPConnection(HOST, record.port, timeout=timeout_s)
    try:
        connection.request(
            "GET",
            f"/api/v1/jobs?{query}&limit=1000",
            headers={"Authorization": f"Bearer {record.token}"},
        )
        response = connection.getresponse()
        if response.status != 200:
            return None
        jobs = json.loads(response.read())["jobs"]
    except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError):
        return None
    finally:
        connection.close()
    return len(jobs) if isinstance(jobs, list) else None


def quit_running(
    record: Record, *, jobs: Literal["stop", "keep"] = "keep", timeout_s: float = 30.0
) -> bool:
    """Ask a running Studio to quit, its running jobs going on (``keep``) or stopped
    (``stop``). The token is sent, so only call this for a record that has just proved itself
    (:func:`answers`, :meth:`Instance.claim`)."""
    connection = http.client.HTTPConnection(HOST, record.port, timeout=timeout_s)
    try:
        connection.request(
            "POST",
            QUIT_PATH,
            body=json.dumps({"jobs": jobs}),
            headers={
                "Authorization": f"Bearer {record.token}",
                "Content-Type": "application/json",
            },
        )
        response = connection.getresponse()
        return response.status == 200
    except (OSError, http.client.HTTPException):
        return False
    finally:
        connection.close()
