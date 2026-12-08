"""Security middleware, admin API key guard, filename sanitization, and concurrency semaphore."""
from __future__ import annotations

import asyncio
import re
import secrets

from fastapi import Header, HTTPException, status
from fastapi.responses import JSONResponse

from src.config import ADMIN_API_KEY

MAX_PAYLOAD_BYTES: int = 1_048_576  # 1 MB
compute_semaphore: asyncio.Semaphore = asyncio.Semaphore(2)


class PayloadSizeLimitMiddleware:
    """Pure ASGI middleware rejecting request bodies > 1 MB with 413 Payload Too Large."""

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http" or scope.get("method", "GET") not in {"POST", "PUT", "PATCH"}:
            await self.app(scope, receive, send)
            return

        headers = dict(scope.get("headers", []))
        content_length = headers.get(b"content-length")
        if content_length is not None:
            try:
                if int(content_length.decode()) > MAX_PAYLOAD_BYTES:
                    resp = JSONResponse(
                        status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                        content={"detail": "Payload too large (max 1 MB)."},
                    )
                    await resp(scope, receive, send)
                    return
            except ValueError:
                resp = JSONResponse(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    content={"detail": "Invalid Content-Length header."},
                )
                await resp(scope, receive, send)
                return

        total_bytes = 0
        chunks: list[bytes] = []
        more_body = True
        while more_body:
            message = await receive()
            if message["type"] == "http.request":
                body = message.get("body", b"")
                total_bytes += len(body)
                if total_bytes > MAX_PAYLOAD_BYTES:
                    resp = JSONResponse(
                        status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                        content={"detail": "Payload too large (max 1 MB)."},
                    )
                    await resp(scope, receive, send)
                    return
                chunks.append(body)
                more_body = message.get("more_body", False)
            else:
                more_body = False

        full_body = b"".join(chunks)
        body_sent = False

        async def replay_receive():
            nonlocal body_sent
            if not body_sent:
                body_sent = True
                return {"type": "http.request", "body": full_body, "more_body": False}
            return {"type": "http.disconnect"}

        await self.app(scope, replay_receive, send)


class SecurityHeadersMiddleware:
    """Pure ASGI middleware injecting standard security headers and no-store on admin routes."""

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        path = scope.get("path", "")
        raw_headers = dict(scope.get("headers", []))
        forwarded_proto = raw_headers.get(b"x-forwarded-proto", b"").decode("latin1").split(",")[0].strip().lower()
        is_https = scope.get("scheme") == "https" or forwarded_proto == "https"

        async def send_with_headers(message) -> None:
            if message["type"] == "http.response.start":
                headers = list(message.get("headers", []))
                headers.extend(
                    [
                        (b"x-content-type-options", b"nosniff"),
                        (b"x-frame-options", b"DENY"),
                        (b"referrer-policy", b"strict-origin-when-cross-origin"),
                    ]
                )
                if is_https:
                    headers.append(
                        (
                            b"strict-transport-security",
                            b"max-age=31536000; includeSubDomains",
                        )
                    )
                if not path.startswith(("/docs", "/redoc", "/openapi.json")):
                    headers.append(
                        (
                            b"content-security-policy",
                            b"default-src 'none'; frame-ancestors 'none'",
                        )
                    )
                if path.startswith(("/pipeline", "/api/v1/jobs")):
                    headers.append((b"cache-control", b"no-store"))
                message["headers"] = headers
            await send(message)

        await self.app(scope, receive, send_with_headers)


def require_admin_key(
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> str:
    """Validate X-API-Key header using constant-time comparison."""
    if not x_api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing X-API-Key header.",
        )
    if not secrets.compare_digest(x_api_key, ADMIN_API_KEY):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid X-API-Key.",
        )
    return x_api_key


def sanitize_filename(filename: str) -> str:
    """Strip path traversal sequences and restrict filename to safe ASCII characters."""
    base = filename.replace("\\", "/").split("/")[-1]
    base = base.replace("..", "")
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", base).strip("._")
    if not cleaned:
        raise ValueError("Filename is empty after sanitization.")
    return cleaned
