"""Custom ASGI middleware."""

from __future__ import annotations

import functools
import ipaddress
from typing import Awaitable, Callable, Iterable, MutableMapping
from urllib.parse import urlsplit

from .exceptions import envelope

ALLOWED_HOSTS_ENV = "OCDKIT_VIEWER_ALLOWED_HOSTS"
ALLOWED_ORIGINS_ENV = "OCDKIT_VIEWER_ALLOWED_ORIGINS"


def _host_name(host: str) -> str:
    """The name in a ``Host`` header in lower case, without port, brackets, or final dot."""
    try:
        return (urlsplit(f"//{host}").hostname or "").rstrip(".")
    except ValueError:  # malformed, such as a bracket that is never closed
        return ""


def _is_ip_address(name: str) -> bool:
    try:
        ipaddress.ip_address(name)
    except ValueError:
        return False
    return True


class OriginGuardMiddleware:
    """ASGI middleware that keeps other websites out of the viewer.

    The viewer has no login, and any page open in a browser on this computer can
    send requests to it. Two checks stop a page that is not the viewer's own:

    - ``Host`` must name this computer. A website can point its own name at a
      private address after it has loaded, and the browser then treats the viewer
      as a part of that website. An IP address in ``Host`` cannot be such a name.
    - ``/api``, which reads and writes files, answers only to the viewer's own
      page, to ``allowed_origins``, and to programs that are not browsers.
      Browsers say where a request comes from in ``Sec-Fetch-Site``. They leave it
      out for plain HTTP to another computer, and then ``Origin`` has to match
      ``Host``.
    """

    def __init__(self, app, *, allowed_hosts: Iterable[str] = (),
                 allowed_origins: Iterable[str] = ()) -> None:
        self.app = app
        self.allowed_hosts = {name for name in map(_host_name, allowed_hosts) if name}
        self.allowed_origins = set(allowed_origins)

    @functools.cached_property
    def _own_names(self) -> set[str]:
        from ..tls.hostnames import _autodetect_names
        return set(map(_host_name, _autodetect_names()))

    def _names_this_computer(self, name: str) -> bool:
        return (name == "localhost" or name.endswith(".localhost") or _is_ip_address(name)
                or name in self.allowed_hosts or name in self._own_names)

    def _is_welcome(self, headers: dict[bytes, str]) -> bool:
        origin = headers.get(b"origin")
        if origin in self.allowed_origins:
            return True
        site = headers.get(b"sec-fetch-site")
        if site is not None:
            return site in ("same-origin", "none")
        return origin is None or origin.partition("://")[2] == headers.get(b"host")

    async def __call__(self, scope: MutableMapping, receive: Callable[[], Awaitable[MutableMapping]], send: Callable[[MutableMapping], Awaitable[None]]) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = {k: v.decode("latin-1") for k, v in scope["headers"]}
        host = headers.get(b"host")
        name = _host_name(host) if host else "localhost"  # browsers always send it
        path = scope["path"].removeprefix(scope.get("root_path", ""))
        app = self.app
        if not self._names_this_computer(name):
            app = envelope(
                "unknown host name",
                detail=f"The viewer does not answer to the name {name!r}, because a website "
                f"could point its own name at this computer. If the name is yours, add it to "
                f"{ALLOWED_HOSTS_ENV} and start the viewer again.",
                status_code=400,
            )
        elif path.startswith("/api/") and not self._is_welcome(headers):
            app = envelope(
                "request from another website",
                detail=f"Only the viewer's own page may use it. To let another website in, add "
                f"its origin (such as https://notebooks.example) to {ALLOWED_ORIGINS_ENV} and "
                f"start the viewer again.",
                status_code=403,
            )
        await app(scope, receive, send)

# These bodies have size limits of their own: the space for saved edits (state_store.py),
# and the size of the image.
_OWN_LIMIT = ("/api/state/", "/api/save_labels/")


class _BodyTooLarge(Exception):
    def __init__(self, size: int) -> None:
        self.size = size


class BodySizeLimitMiddleware:
    """ASGI middleware rejecting POST/PUT/PATCH bodies above ``max_bytes``.

    Prefer this over framework body limits because it short-circuits **before**
    FastAPI/Pydantic try to parse the body. Without it, a 1 GB JSON upload
    would be fully buffered + decoded before validation reports the error.
    """

    def __init__(self, app, max_bytes: int) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: MutableMapping, receive: Callable[[], Awaitable[MutableMapping]], send: Callable[[MutableMapping], Awaitable[None]]) -> None:
        if (scope["type"] != "http" or scope["method"] not in ("POST", "PUT", "PATCH")
                or scope["path"].removeprefix(scope.get("root_path", "")).startswith(_OWN_LIMIT)):
            await self.app(scope, receive, send)
            return

        # Fast path: trust Content-Length when present.
        content_length: int | None = None
        for k, v in scope.get("headers", []):
            if k == b"content-length":
                try:
                    content_length = int(v.decode("ascii"))
                except (ValueError, UnicodeDecodeError):
                    content_length = None
                break
        if content_length is not None and content_length > self.max_bytes:
            await self._refuse(content_length)(scope, receive, send)
            return

        # Streaming path: count bytes as they arrive (handles chunked uploads).
        total = 0

        async def _wrapped_receive() -> MutableMapping:
            nonlocal total
            message = await receive()
            if message["type"] == "http.request":
                body = message.get("body", b"") or b""
                total += len(body)
                if total > self.max_bytes:
                    raise _BodyTooLarge(total)
            return message

        try:
            await self.app(scope, _wrapped_receive, send)
        except _BodyTooLarge as exc:
            await self._refuse(exc.size)(scope, receive, send)

    def _refuse(self, size: int):
        return envelope("payload too large", detail={"size": size, "limit": self.max_bytes},
                        status_code=413)
