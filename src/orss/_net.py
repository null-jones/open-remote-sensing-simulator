"""One rule for every download: with :data:`LOCAL_ONLY` set, only this computer is asked."""

from __future__ import annotations

import os
import urllib.request
from urllib.parse import urlsplit

from orss.errors import DataDownloadError

__all__ = ["LOCAL_ONLY", "LocalOnly"]

#: set (by the tests) to refuse every download from another computer
LOCAL_ONLY = "ORSS_DOWNLOADS_LOCAL_ONLY"


class LocalOnly(urllib.request.BaseHandler):
    """Refuses, before anything is sent, a request to another computer while
    :data:`LOCAL_ONLY` is set. Give it to :func:`urllib.request.build_opener`."""

    def http_request(self, request: urllib.request.Request) -> urllib.request.Request:
        host = urlsplit(request.full_url).hostname
        if os.environ.get(LOCAL_ONLY) and host not in ("127.0.0.1", "localhost", "::1"):
            raise DataDownloadError(f"{LOCAL_ONLY} is set: only this computer is downloaded from")
        return request

    https_request = http_request
