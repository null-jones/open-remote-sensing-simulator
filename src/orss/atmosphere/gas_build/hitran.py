"""A small HTTPS client for HITRAN: line lists (API v2, needs a key) and collision files.

The key is personal. It is read only when a request is made, sent only to
``https://hitran.org``, and never written, logged or put in an error: request URLs contain it,
so no exception raised here carries a URL, a server body with the key in it, or a chained
exception. Redirects are refused, because following one would send the URL elsewhere.
"""

from __future__ import annotations

import json
import os
import re
import stat
import sys
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import IO, Any

from orss.errors import GasBuildError

__all__ = [
    "HOST",
    "MAX_DOWNLOAD_BYTES",
    "HitranClient",
    "NoLinesError",
    "key_file_path",
    "read_api_key",
]

HOST = "https://hitran.org"
_ENV = "HITRAN_API_KEY"
_KEY_PATTERN = re.compile(r"[A-Za-z0-9-]{16,128}")
#: far above the largest line list (about 50 MB)
MAX_DOWNLOAD_BYTES = 500_000_000
_SAFE_NAME = re.compile(r"[A-Za-z0-9_+.-]+")
_CHUNK = 1 << 20

Opener = Callable[[str], IO[bytes]]


class NoLinesError(GasBuildError):
    """HITRAN answered 404 to a query for lines: the range holds none for these isotopologues."""


def key_file_path() -> Path:
    """Where the key is looked for when the environment does not hold it."""
    return Path.home() / ".config" / "orss" / "hitran_api_key"


def read_api_key(environ: Mapping[str, str] | None = None, path: Path | None = None) -> str:
    """The HITRAN API key from ``HITRAN_API_KEY`` or the key file.

    Raises:
        GasBuildError: there is no key, the file is readable by others, or the value does not
            look like a key. The value itself is never part of the message.
    """
    value = (os.environ if environ is None else environ).get(_ENV, "").strip()
    source = _ENV
    if not value:
        file = key_file_path() if path is None else path
        try:
            mode = file.stat().st_mode
            source = str(file)
            if not stat.S_ISREG(mode):  # a pipe would be waited on for ever
                raise GasBuildError(f"{file} is not a plain file; save the key in one")
            # Windows has no such mode; the file lies in the user's own profile there
            if sys.platform != "win32" and stat.S_IMODE(mode) & 0o077:
                raise GasBuildError(
                    f"{file} can be read by other users; run: chmod 600 {file}"
                )  # fmt: skip
            value = file.read_text(encoding="utf-8-sig", errors="replace").strip()
        except OSError:
            raise GasBuildError(
                "no HITRAN API key. Register at https://hitran.org, copy the key from your "
                f"profile page, save it in {file} and run: chmod 600 {file} "
                f"(or set {_ENV})"
            ) from None
    if not _KEY_PATTERN.fullmatch(value):
        raise GasBuildError(f"the HITRAN API key in {source} has characters or a length no key has")
    return value


def _short(length: str | None, size: int) -> str:
    """Why ``size`` bytes are not what the server said it would send, or ``""``."""
    if length is None or str(length).strip() == str(size):
        return ""
    return f"the transfer was cut off: {size} bytes arrived, not the {str(length)[:20]} announced"


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args: Any, **kwargs: Any) -> None:
        return None


def _default_open(url: str) -> IO[bytes]:
    opener = urllib.request.build_opener(_NoRedirect)
    request = urllib.request.Request(url, headers={"User-Agent": "gas-table-build"})  # noqa: S310
    return opener.open(request, timeout=600)  # type: ignore[no-any-return]


class HitranClient:
    """Requests to HITRAN. Each call makes exactly one request and never retries."""

    def __init__(
        self, key_reader: Callable[[], str] = read_api_key, opener: Opener = _default_open
    ) -> None:
        self._key_reader = key_reader
        self._open = opener
        self.requests_made = 0

    def _fetch(self, path: str, target: Path | None, what: str, *, keyed: bool) -> bytes:
        """``GET HOST + path``; ``{key}`` in ``path`` is replaced for keyed requests. The body
        is returned, or written to ``target`` (atomically) and ``b""`` returned."""
        key = self._key_reader() if keyed else ""
        self.requests_made += 1
        body, problem = self._try(path.replace("{key}", key), target, key)
        if problem:
            empty = keyed and problem.startswith("HTTP 404")
            kind = NoLinesError if empty else GasBuildError
            raise kind(f"HITRAN request for {what} failed: {problem}. Not retried.")
        return body

    def _try(self, path: str, target: Path | None, key: str) -> tuple[bytes, str]:
        """Never raises: an exception from the network stack may carry the URL."""

        def clean(text: str) -> str:
            return (text.replace(key, "<key>") if key else text)[:500]

        part = None if target is None else target.with_name(target.name + ".part")
        try:
            with self._open(HOST + path) as response:
                headers = getattr(response, "headers", None)
                length = None if headers is None else headers.get("Content-Length")
                kind = "" if headers is None else str(headers.get("Content-Type", ""))
                if part is None:
                    body = response.read(MAX_DOWNLOAD_BYTES + 1)
                    if len(body) > MAX_DOWNLOAD_BYTES:
                        return b"", "the answer is larger than any HITRAN sends"
                    return body, _short(length, len(body))
                size, problem = 0, ""
                with part.open("wb") as out:
                    while chunk := response.read(_CHUNK):
                        if size == 0 and ("html" in kind.lower() or chunk.lstrip()[:1] == b"<"):
                            problem = "a web page was sent instead of the file"
                        size += len(chunk)
                        if size > MAX_DOWNLOAD_BYTES:
                            problem = "the file is larger than any HITRAN sends"
                        if problem:
                            break
                        out.write(chunk)
                problem = problem or _short(length, size)
                if problem:
                    part.unlink()
                    return b"", problem
            part.replace(target)  # type: ignore[arg-type]
            return b"", ""
        except urllib.error.HTTPError as exc:
            try:
                detail = exc.read().decode("utf-8", "replace")
            except Exception:
                detail = ""
            hint = " (the daily request limit, or the key was refused)" if exc.code == 403 else ""
            return b"", clean(f"HTTP {exc.code}{hint}: {detail}")
        except Exception as exc:
            return b"", clean(f"{type(exc).__name__} while connecting or reading")

    def _json(self, path: str, what: str) -> dict[str, Any]:
        body = self._fetch(path, None, what, keyed=True)
        try:
            document = json.loads(body)
            content = document["content"]
            if str(document.get("status", "OK")).upper() != "OK" or not isinstance(content, dict):
                raise ValueError
        except (ValueError, KeyError, TypeError, AttributeError):
            raise GasBuildError(f"HITRAN's answer for {what} was not the expected JSON") from None
        return content

    def results_dir(self) -> str:
        """The server folder of query results (one request)."""
        content = self._json("/api/v2/{key}/info", "server information")
        try:
            folder = str(content["data"]["results_dir"]).strip("/")
        except (KeyError, TypeError):
            raise GasBuildError("HITRAN's server information lacks results_dir") from None
        parts = folder.split("/")
        if not all(_SAFE_NAME.fullmatch(p) and p != ".." for p in parts):
            raise GasBuildError("HITRAN's results_dir is not a plain path")
        return folder

    def transitions(
        self,
        iso_ids: tuple[int, ...],
        numin_cm1: float,
        numax_cm1: float,
        results_dir: str,
        target: Path,
    ) -> None:
        """Save the ``.par`` lines of the isotopologues (HITRAN global ids) in a wavenumber
        range to ``target``. Two requests: the query and the result file."""
        ids = ",".join(str(i) for i in iso_ids)
        content = self._json(
            "/api/v2/{key}/transitions"
            f"?iso_ids_list={ids}&numin={numin_cm1:g}&numax={numax_cm1:g}"
            "&head=False&fixwidth=0&request_params=par_line",
            f"lines of isotopologues {ids}",
        )
        name = str(content.get("data", ""))
        if not _SAFE_NAME.fullmatch(name) or ".." in name:
            raise GasBuildError("HITRAN's answer names no plain result file")
        self._fetch(f"/{results_dir}/{name}", target, f"result file for {ids}", keyed=False)

    def cia_file(self, name: str, target: Path) -> None:
        """Save one collision-induced absorption file (no key needed)."""
        if not _SAFE_NAME.fullmatch(name) or not name.endswith(".cia"):
            raise GasBuildError(f"not a CIA file name: {name!r}")
        self._fetch(f"/data/CIA/main/{name}", target, name, keyed=False)
