"""A small file server on the loopback interface for the data journeys.

    python studio/e2e/downloads.py FOLDER

FOLDER holds the files, and `control.json`, read at every request: {name or "*": {"mode":
"ok" | "offline" | "status" | "cut", "after": bytes sent before the cut, "rate": bytes/s}}.
Each request is appended to `requests.log`. Prints its port.
"""

import json
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

folder = Path(sys.argv[1])


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args: object) -> None:
        pass

    def do_GET(self) -> None:
        name = self.path.lstrip("/")
        control = json.loads((folder / "control.json").read_text(encoding="utf-8"))
        how = control.get(name) or control.get("*") or {}
        asked = self.headers.get("Range")
        with (folder / "requests.log").open("a", encoding="utf-8") as log:
            log.write(f"{name} {asked or ''}\n")
        mode = how.get("mode", "ok")
        if mode == "offline":
            self.close_connection = True
            return
        if mode == "status":
            self.send_error(503)
            return
        data = (folder / name).read_bytes()
        start = int(asked.removeprefix("bytes=").rstrip("-")) if asked else 0
        self.send_response(206 if start else 200)
        if start:
            self.send_header("Content-Range", f"bytes {start}-{len(data) - 1}/{len(data)}")
        self.send_header("Content-Length", str(len(data) - start))
        self.end_headers()
        end = how["after"] if mode == "cut" else len(data)
        rate = how.get("rate")
        piece = max(int(rate / 20), 1) if rate else 1 << 16
        for at in range(start, end, piece):
            try:
                self.wfile.write(data[at : min(at + piece, end)])
                self.wfile.flush()
            except OSError:
                return
            if rate:
                time.sleep(0.05)
        self.close_connection = True


server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
sys.stdout.write(f"{server.server_address[1]}\n")
sys.stdout.flush()
server.serve_forever()
