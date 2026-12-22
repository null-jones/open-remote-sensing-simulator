"""``If-None-Match``, for the routes that give a picture or a view with an ``ETag``."""

from starlette.requests import Request

__all__ = ["unchanged"]


def unchanged(request: Request, etag: str) -> bool:
    """Whether the client's copy of the representation tagged ``etag``, which exists, is
    current: ``If-None-Match`` lists it, weak or not, or is ``*`` (RFC 9110, 13.1.2)."""
    wanted = request.headers.get("if-none-match", "")
    tags = (tag.strip() for tag in wanted.split(","))
    return any(tag == "*" or tag.removeprefix("W/") == etag for tag in tags)
