"""Retries the downloads of the notebooks when a server is busy; `conf.py` runs it before every notebook."""

import time
import urllib.request
from email.message import Message
from http.client import HTTPResponse
from typing import IO

ATTEMPTS = 6
"""How many times to try a download, waiting 1, 2, 4, 8, and 16 seconds in between."""


class Retries(urllib.request.BaseHandler):
    """The handler of the errors that pass by themselves; pandas and the standard library open URLs with it."""

    def http_error_503(
        self,
        request: urllib.request.Request,
        response: IO[bytes],  # noqa: ARG002
        code: int,  # noqa: ARG002
        message: str,  # noqa: ARG002
        headers: Message,  # noqa: ARG002
    ) -> HTTPResponse | None:
        """Open the URL again after a pause, or give up."""
        attempt = getattr(request, "attempt", 1)

        if attempt == ATTEMPTS:
            return None

        time.sleep(2 ** (attempt - 1))
        request.attempt = attempt + 1  # type: ignore[attr-defined]  # ty: ignore[missing-attribute]
        retried: HTTPResponse = self.parent.open(request, timeout=request.timeout)
        return retried

    http_error_429 = http_error_500 = http_error_502 = http_error_504 = http_error_503


urllib.request.install_opener(urllib.request.build_opener(Retries))
