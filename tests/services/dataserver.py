"""A scripted HTTP server on the loopback interface and a catalogue that points at it."""

import contextlib
import hashlib
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from orss.services.data import Catalogue

CONTENT = {"a.bin": bytes(range(256)) * 1200, "b.bin": b"second file\n" * 5000}


@dataclass
class Script:
    """What the server does; each entry of ``plan[name]`` is used once, then the file is served
    whole (from the asked byte)."""

    plan: dict[str, list[str]] = field(default_factory=dict)
    requests: list[tuple[str, dict[str, str]]] = field(default_factory=list)
    port: int = 0

    def url(self, name: str) -> str:
        return f"http://127.0.0.1:{self.port}/{name}"


class _Handler(BaseHTTPRequestHandler):
    script: Script

    def log_message(self, *args: object) -> None:
        pass

    def do_GET(self) -> None:
        name = self.path.lstrip("/")
        self.script.requests.append((name, dict(self.headers)))
        steps = self.script.plan.get(name)
        step = steps.pop(0) if steps else "ok"
        kind, _, value = step.partition(":")
        data = CONTENT.get(name, b"")
        asked = self.headers.get("Range")
        start = int(asked.removeprefix("bytes=").rstrip("-")) if asked else 0
        if kind == "redirect":
            self._send(302, {"Location": value}, b"")
        elif kind == "status":
            self._send(int(value), {}, b"no")
        elif kind == "html":
            self._send(200, {"Content-Type": "text/html; charset=utf-8"}, b"<html>sign in</html>")
        elif kind == "changed":
            self._send(200, {}, bytes(len(data)))
        elif kind == "shorter":
            self._send(200, {}, data[:-1])
        elif kind == "endless":  # no length, and more than the file
            self.send_response(200)
            self.end_headers()
            self.wfile.write(data + b"x" * 10)
        elif kind == "slow":
            time.sleep(float(value))
        elif kind == "wrongrest":  # a valid answer to Range with the wrong bytes
            rest = bytes(len(data) - start)
            self._send(206, {"Content-Range": f"bytes {start}-{len(data) - 1}/{len(data)}"}, rest)
        elif kind == "starrange":
            self._send(206, {"Content-Range": f"bytes {start}-{len(data) - 1}/*"}, data[start:])
        elif kind == "badrange":
            self._send(206, {"Content-Range": "bytes 0-1/2"}, b"ab")
        else:
            body = data[start:]
            headers = {}
            if asked and kind != "norange":
                headers["Content-Range"] = f"bytes {start}-{len(data) - 1}/{len(data)}"
            else:
                body = data
            status = 206 if headers else 200
            cut = int(value) if kind == "cut" else None
            self._send(status, headers, body, sent=body[:cut])

    def _send(
        self, status: int, headers: dict[str, str], body: bytes, sent: bytes | None = None
    ) -> None:
        self.send_response(status)
        for name, value in headers.items():
            self.send_header(name, value)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body if sent is None else sent)


@contextlib.contextmanager
def serving() -> Iterator[Script]:
    script = Script()
    handler = type("Handler", (_Handler,), {"script": script})
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    script.port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True)
    thread.start()
    try:
        yield script
    finally:
        server.shutdown()
        server.server_close()


def catalogue(script: Script) -> Catalogue:
    files = [
        {
            "file": name,
            "url": script.url(name),
            "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
            "licence": f"licence of {name}",
            "citation": f"citation of {name}",
        }
        for name, data in CONTENT.items()
    ]
    return Catalogue.model_validate(
        {
            "schema_version": "1.0.0",
            "hosts": ["127.0.0.1"],
            "schemes": ["http"],
            "datasets": [
                {
                    "name": "tiny",
                    "title": "Two small files",
                    "purpose": "testing",
                    "folder": "sets/v1.0.0",
                    "page": "https://example.invalid/page",
                    "licence": "made up",
                    "files": files,
                }
            ],
            "manual": [
                {
                    "name": "byhand",
                    "title": "Something by hand",
                    "purpose": "testing",
                    "page": "https://example.invalid/hand",
                    "terms": "their terms",
                    "put": "hand/file.dat",
                }
            ],
        }
    )
