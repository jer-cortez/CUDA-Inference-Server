"""Limits for the public demo, the one route that runs inference without a key.

A key embedded in a web page is public, so the demo is bounded by how often it
may be used instead: per visitor, in total, and by how much of the server it can
occupy at once. It is off unless an allowed page origin is configured.

The origin check stops other websites from using the demo through their
visitors' browsers. It is not authentication: anything but a browser can send
whatever Origin it likes, which is why the limits below do not depend on it.
"""

from __future__ import annotations

import ipaddress
import math
import time
from collections import deque
from typing import Any, Callable

from .admission import DEMO_PATH, ASGIApp, _content_length, _json_response

DEMO_STATUS_PATH = "/demo/status"
# The page shrinks photos before sending them, so this is generous.
MAX_DEMO_BYTES = 2 * 1024 * 1024
# Keeps most admission slots free for callers with a key.
MAX_DEMO_INFLIGHT = 2
WINDOW_SECONDS = 60.0


class DemoRateLimiter:
    """Sliding one-minute limits, per visitor and for everyone together.

    Only accepted requests are remembered, so memory is bounded by the total
    limit no matter how many addresses try.
    """

    def __init__(
        self, per_visitor: int, total: int, clock: Callable[[], float] = time.monotonic
    ) -> None:
        self.per_visitor = per_visitor
        self.total = total
        self._clock = clock
        self._accepted: deque[tuple[float, str]] = deque()

    def retry_after(self, visitor: str) -> int:
        """Record a request and return 0, or return the seconds to wait."""
        now = self._clock()
        while self._accepted and self._accepted[0][0] <= now - WINDOW_SECONDS:
            self._accepted.popleft()
        own = [at for at, who in self._accepted if who == visitor]
        blocking = []
        if len(own) >= self.per_visitor:
            blocking.append(own[0])
        if len(self._accepted) >= self.total:
            blocking.append(self._accepted[0][0])
        if blocking:
            return max(1, math.ceil(max(blocking) + WINDOW_SECONDS - now))
        self._accepted.append((now, visitor))
        return 0


class DemoMiddleware:
    """Origin rules and limits for /demo/, applied before any body is read."""

    def __init__(
        self,
        app: ASGIApp,
        *,
        origins: tuple[str, ...],
        client_header: str,
        limiter: DemoRateLimiter,
    ) -> None:
        self.app = app
        self.origins = {origin.encode("ascii") for origin in origins}
        self.client_header = client_header.lower().encode("ascii")
        self.limiter = limiter
        self._inflight = 0

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        path = scope.get("path", "")
        if scope["type"] != "http" or not path.startswith("/demo"):
            await self.app(scope, receive, send)
            return
        allowed = {DEMO_PATH: "POST", DEMO_STATUS_PATH: "GET"}.get(path)
        if not self.origins or allowed is None:
            await _json_response(send, 404, {"detail": "not found"})
            return
        origins = _values(scope, b"origin")
        if len(origins) != 1 or origins[0] not in self.origins:
            await _json_response(send, 403, {"detail": "this page may not use the demo"})
            return

        cors = [
            (b"access-control-allow-origin", origins[0]),
            (b"access-control-expose-headers", b"retry-after"),
            (b"vary", b"origin"),
        ]

        async def cors_send(message: dict[str, Any]) -> None:
            if message["type"] == "http.response.start":
                message = {**message, "headers": [*message.get("headers", []), *cors]}
            await send(message)

        method = scope.get("method")
        if method == "OPTIONS":
            headers = [
                (b"access-control-allow-methods", allowed.encode("ascii")),
                (b"access-control-allow-headers", b"content-type"),
                (b"access-control-max-age", b"600"),
            ]
            await cors_send({"type": "http.response.start", "status": 204, "headers": headers})
            await cors_send({"type": "http.response.body", "body": b""})
            return
        if method != allowed:
            await _json_response(cors_send, 405, {"detail": "method not allowed"})
            return
        if path == DEMO_STATUS_PATH:
            await self.app(scope, receive, cors_send)
            return

        length = _content_length(scope)
        if length is None:
            await _json_response(cors_send, 411, {"detail": "a content length is required"})
            return
        if length > MAX_DEMO_BYTES:
            await _json_response(cors_send, 413, {"detail": "the photo is too large"})
            return
        if self._inflight >= MAX_DEMO_INFLIGHT:
            await _json_response(
                cors_send, 503, {"detail": "the demo is busy"}, headers=[(b"retry-after", b"1")]
            )
            return
        wait = self.limiter.retry_after(self._visitor(scope))
        if wait:
            await _json_response(
                cors_send,
                429,
                {"detail": "too many demo requests"},
                headers=[(b"retry-after", str(wait).encode("ascii"))],
            )
            return
        self._inflight += 1
        try:
            await self.app(scope, receive, cors_send)
        finally:
            self._inflight -= 1

    def _visitor(self, scope: dict[str, Any]) -> str:
        """Who to count this against. Unidentifiable visitors share one allowance."""
        if self.client_header:
            values = _values(scope, self.client_header)
            raw = values[0].decode("latin-1") if len(values) == 1 else ""
        else:
            client = scope.get("client")
            raw = client[0] if client else ""
        try:
            address = ipaddress.ip_address(raw)
        except ValueError:
            return "unknown"
        if address.version == 6:
            if address.ipv4_mapped:
                return str(address.ipv4_mapped)
            # One home or phone usually controls a whole /64.
            return str(ipaddress.ip_network((address, 64), strict=False))
        return str(address)


def _values(scope: dict[str, Any], name: bytes) -> list[bytes]:
    return [value for key, value in scope.get("headers", []) if key.lower() == name]
