"""Keeping a server on a personal machine from being driven by web pages elsewhere.

A loopback server has no authentication: anything that reaches it may read and change the
workspace (a server on another interface requires a token). So it listens on the loopback
interface by default, refuses requests whose ``Host`` is not one of its own
names (DNS rebinding), refuses a foreign ``Origin`` or a cross-site browser request (CSRF), sends
no CORS headers, requires JSON bodies (which a cross-site form cannot send) and bounds their
size.
"""

import base64
import hashlib
import hmac
import json
from collections.abc import Callable, Collection
from urllib.parse import parse_qsl, quote, urlencode

from starlette.datastructures import Headers, MutableHeaders
from starlette.requests import cookie_parser
from starlette.responses import HTMLResponse, RedirectResponse, Response
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from orss.api.errors import error_response
from orss.services.errors_info import ServiceErrorInfo

__all__ = ["CONTENT_SECURITY_POLICY", "LOOPBACK_HOSTS", "MAX_BODY_BYTES", "SecurityMiddleware"]

_TOKEN_COOKIE = "orss_token"  # noqa: S105 - the cookie's name
CONTENT_SECURITY_POLICY = (
    "default-src 'self'; img-src 'self' data: blob:; style-src 'self' 'unsafe-inline'; "
    "worker-src 'self' blob:; object-src 'none'; base-uri 'none'; frame-ancestors 'none'"
)
"""Set on HTML pages: nothing is loaded from anywhere but this server."""

LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
MAX_BODY_BYTES = 8 * 1024 * 1024
"""A document is at most 4 MiB; JSON escaping makes its request somewhat larger."""


_SIGN_IN_HINT = (
    "Open the address with ?token= that the server printed when it started, or "
    "send Authorization: Bearer <token>."
)


def _forwarding_page(target: str) -> HTMLResponse:
    """A page of this server that goes on to ``target``, replacing its own address in the
    history. A redirect would not do: a ticket may arrive by a navigation that a local file
    started, and a ``SameSite=Strict`` cookie is then not sent along the redirect."""
    script = f"location.replace({json.dumps(target)})"
    digest = base64.b64encode(hashlib.sha256(script.encode()).digest()).decode()
    return HTMLResponse(
        f'<!doctype html><meta charset="utf-8"><title>ORSS</title><script>{script}</script>',
        headers={
            "Content-Security-Policy": (
                f"default-src 'none'; script-src 'sha256-{digest}'; base-uri 'none'; "
                "frame-ancestors 'none'"
            ),
            "Cache-Control": "no-store",
            "Referrer-Policy": "no-referrer",
            "X-Content-Type-Options": "nosniff",
        },
    )


def _hostname(host: str) -> str:
    if host.startswith("["):
        return host[1:].partition("]")[0].lower()
    return host.partition(":")[0].lower()


class SecurityMiddleware:
    def __init__(
        self,
        app: ASGIApp,
        *,
        allowed_hosts: Collection[str],
        allowed_origins: Collection[str],
        max_body_bytes: int = MAX_BODY_BYTES,
        token: str | None = None,
        cookie_name: str = _TOKEN_COOKIE,
        redeem: Callable[[str], bool] | None = None,
        open_paths: Collection[str] = (),
        unauthorized: str = _SIGN_IN_HINT,
    ) -> None:
        """``redeem`` accepts a one-time stand-in for the token in ``?token=``; ``open_paths``
        are served without a token (they are still subject to the Host and Origin rules)."""
        self.app = app
        self.cookie_name = cookie_name
        self.redeem = redeem
        self.open_paths = frozenset(open_paths)
        self.unauthorized = unauthorized
        self.token = None if token is None else token.encode()
        self.hosts = LOOPBACK_HOSTS | {h.lower() for h in allowed_hosts}
        self.origins = {o.rstrip("/").lower() for o in allowed_origins}
        self.max_body_bytes = max_body_bytes

    def _refusal(self, scope: Scope, headers: Headers) -> tuple[int, str, str] | None:
        host = headers.get("host", "")
        if _hostname(host) not in self.hosts:
            return 403, "forbidden_host", "The Host header does not name this server."
        origin = headers.get("origin")
        listed = origin is not None and origin.lower() in self.origins
        own = f"{scope.get('scheme', 'http')}://{host}".lower()
        if origin is not None and not listed and origin.lower() != own:
            return 403, "forbidden_origin", "Requests from this web origin are not allowed."
        site = headers.get("sec-fetch-site")
        if scope["path"].startswith("/api") and site in ("cross-site", "same-site") and not listed:
            return 403, "forbidden_origin", "Requests from other sites are not allowed."
        return None

    def _matches(self, presented: str | None) -> bool:
        assert self.token is not None  # noqa: S101 - only asked with a token
        return presented is not None and hmac.compare_digest(
            presented.encode("utf-8", "replace"), self.token
        )

    def _authenticate(self, scope: Scope, headers: Headers) -> tuple[bool, Response | None]:
        """Whether the request may go on, or the answer that swaps ``?token=`` for a cookie.
        The token is removed from the scope first, so that no log or route ever sees it."""
        assert self.token is not None  # noqa: S101 - only asked with a token
        pairs = parse_qsl(scope["query_string"].decode("latin-1"), keep_blank_values=True)
        offered = [value for key, value in pairs if key == "token"]
        rest = urlencode([(k, v) for k, v in pairs if k != "token"])
        if offered:
            scope["query_string"] = rest.encode("ascii")
            if scope["method"] == "GET":
                # One leading slash: "//host" would send the browser elsewhere.
                target = "/" + quote(scope["path"].lstrip("/"))
                target += f"?{rest}" if rest else ""
                response: Response | None = None
                if self._matches(offered[0]):
                    response = RedirectResponse(target, 303)
                    response.headers["Referrer-Policy"] = "no-referrer"
                elif self.redeem is not None and self.redeem(offered[0]):
                    response = _forwarding_page(target)
                if response is not None:
                    response.set_cookie(
                        self.cookie_name,
                        self.token.decode(),
                        httponly=True,
                        samesite="strict",
                        path="/",
                    )
                    return False, response
        scheme, _, bearer = headers.get("authorization", "").partition(" ")
        if scheme.lower() == "bearer" and self._matches(bearer.strip()):
            return True, None
        cookie = cookie_parser(headers.get("cookie", "")).get(self.cookie_name)
        return self._matches(cookie), None

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "lifespan":
            await self.app(scope, receive, send)
            return
        if scope["type"] != "http":  # no websockets
            await send({"type": "websocket.close", "code": 1008})
            return

        async def refuse(status: int, code: str, message: str) -> None:
            info = ServiceErrorInfo(code=code, message=message, error_type="ApiError")
            await error_response(status, info)(scope, receive, send)

        headers = Headers(scope=scope)
        refusal = self._refusal(scope, headers)
        if refusal is not None:
            scope["query_string"] = b""  # it may hold a token, and this request is logged
            await refuse(*refusal)
            return
        if self.token is not None and scope["path"] not in self.open_paths:
            allowed, answer = self._authenticate(scope, headers)
            if answer is not None:
                await answer(scope, receive, send)
                return
            if not allowed:
                await refuse(401, "unauthorized", self.unauthorized)
                return

        too_large = f"The request body is over {self.max_body_bytes} bytes."
        length = headers.get("content-length", "0")
        if length.isdigit() and int(length) > self.max_body_bytes:
            await refuse(413, "request_too_large", too_large)
            return
        body = bytearray()
        more = True
        while more:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            body += message.get("body", b"")
            more = message.get("more_body", False)
            if len(body) > self.max_body_bytes:
                await refuse(413, "request_too_large", too_large)
                return
        media = headers.get("content-type", "").partition(";")[0].strip().lower()
        if body and not (media == "application/json" or media.endswith("+json")):
            await refuse(415, "unsupported_media_type", "Send the body as application/json.")
            return

        replayed = False

        async def replay() -> Message:
            nonlocal replayed
            if replayed:
                return await receive()
            replayed = True
            return {"type": "http.request", "body": bytes(body), "more_body": False}

        async def guarded_send(message: Message) -> None:
            if message["type"] == "http.response.start":
                out = MutableHeaders(scope=message)
                out.setdefault("X-Content-Type-Options", "nosniff")
                out.setdefault("X-Frame-Options", "DENY")
                out.setdefault("Cross-Origin-Resource-Policy", "same-origin")
                out.setdefault("Referrer-Policy", "no-referrer")
                if out.get("content-type", "").startswith("text/html"):
                    out.setdefault("Content-Security-Policy", CONTENT_SECURITY_POLICY)
                if scope["path"].startswith("/api"):
                    out.setdefault("Cache-Control", "no-store")
            await send(message)

        await self.app(scope, replay, guarded_send)
