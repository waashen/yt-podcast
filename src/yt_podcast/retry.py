"""Retry helpers with exponential backoff, jitter, and transient-error classification."""

from __future__ import annotations

import asyncio
import http.client
import logging
import random
import socket
import sqlite3
import ssl
import time
from typing import Awaitable, Callable, TypeVar
import urllib.error

logger = logging.getLogger(__name__)

T = TypeVar("T")

RETRYABLE_HTTP_STATUS_CODES = frozenset({408, 425, 429, 500, 502, 503, 504})

_TRANSIENT_CLASS_NAMES = frozenset(
    {
        "NoAudioReceived",
        "WebSocketError",
        "WebSocketException",
        "ServerDisconnectedError",
        "ClientConnectorError",
        "ClientOSError",
        "ClientPayloadError",
        "ServerTimeoutError",
        "ConnectionClosed",
        "ConnectionClosedError",
        "ConnectionClosedOK",
        "RemoteProtocolError",
        "ConnectTimeout",
        "ReadTimeout",
        "WriteTimeout",
        "PoolTimeout",
        "ChunkedEncodingError",
        "ContentDecodingError",
        "RequestException",
        "DownloadError",
        "ExtractorError",
        "ResourceExhausted",
        "ServiceUnavailable",
        "DeadlineExceeded",
        "InternalServerError",
        "TooManyRequests",
        "BadGateway",
        "GatewayTimeout",
    }
)

_TRANSIENT_MESSAGE_MARKERS = (
    "tts returned empty audio",
    "timed out",
    "timeout",
    "temporarily unavailable",
    "temporary failure",
    "connection reset",
    "connection aborted",
    "connection closed",
    "broken pipe",
    "eof occurred",
    "remote end closed",
    "rate limit",
    "too many requests",
    "resource_exhausted",
    "service unavailable",
    "bad gateway",
    "gateway timeout",
    "internal server error",
    "server busy",
    "qps",
    "code=3003",
    "status_code=1002",
    "http error 429",
    "http error 500",
    "http error 502",
    "http error 503",
    "http error 504",
    "429",
    "502",
    "503",
    "504",
)

_PERMANENT_MESSAGE_MARKERS = (
    "certificate_verify_failed",
    "invalid token",
    "invalid key",
    "unauthorized",
    "code=3001",
    "status_code=1004",
)


def is_transient_exception(exc: BaseException) -> bool:
    """Return True when an exception looks transient and safe to retry."""
    if isinstance(
        exc,
        (
            ImportError,
            ValueError,
            TypeError,
            KeyError,
            FileNotFoundError,
            PermissionError,
        ),
    ):
        return False

    if isinstance(exc, urllib.error.HTTPError):
        return exc.code in RETRYABLE_HTTP_STATUS_CODES

    if isinstance(exc, ssl.SSLError):
        return "certificate_verify_failed" not in str(exc).lower()

    if isinstance(
        exc,
        (
            urllib.error.URLError,
            TimeoutError,
            socket.timeout,
            ConnectionError,
            http.client.HTTPException,
            asyncio.TimeoutError,
        ),
    ):
        if isinstance(exc, urllib.error.URLError) and isinstance(
            exc.reason, ssl.SSLError
        ):
            return "certificate_verify_failed" not in str(exc.reason).lower()
        return True

    if isinstance(exc, sqlite3.OperationalError):
        msg = str(exc).lower()
        return "locked" in msg or "busy" in msg

    msg_lower = str(exc).lower()
    if any(marker in msg_lower for marker in _PERMANENT_MESSAGE_MARKERS):
        return False

    cls_name = type(exc).__name__
    if cls_name in _TRANSIENT_CLASS_NAMES:
        # For generic RuntimeError-like wrappers (e.g. yt-dlp DownloadError),
        # only skip retry on clearly permanent errors like private/deleted video.
        if cls_name in {"DownloadError", "ExtractorError"} and any(
            perm in msg_lower
            for perm in (
                "video unavailable",
                "private video",
                "has been removed",
                "not a valid url",
            )
        ):
            return False
        return True

    if any(marker in msg_lower for marker in _TRANSIENT_MESSAGE_MARKERS):
        return True

    # Check common HTTP/SDK status_code or code attributes when present.
    status_code = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    if isinstance(status_code, int) and status_code in RETRYABLE_HTTP_STATUS_CODES:
        return True

    return False


def extract_retry_after_seconds(exc: BaseException) -> float | None:
    """Extract numeric Retry-After seconds from an HTTPError if present (capped at 60s)."""
    if not isinstance(exc, urllib.error.HTTPError) or exc.headers is None:
        return None
    raw = exc.headers.get("Retry-After")
    if not raw:
        return None
    try:
        seconds = float(str(raw).strip())
    except ValueError:
        return None
    if seconds < 0:
        return None
    return min(seconds, 60.0)


def compute_backoff_delay(
    attempt: int,
    base_delay: float = 1.0,
    max_delay: float = 20.0,
    jitter: float = 0.2,
    retry_after: float | None = None,
) -> float:
    """Compute exponential backoff delay (1-indexed attempt) with optional jitter."""
    delay = min(max_delay, base_delay * (2 ** max(0, attempt - 1)))
    if jitter > 0:
        delay *= random.uniform(1.0 - jitter, 1.0 + jitter)
    if retry_after is not None:
        delay = max(delay, min(retry_after, max_delay))
    return max(0.0, delay)


def retry_sync(
    fn: Callable[[], T],
    *,
    max_attempts: int = 3,
    base_delay: float = 1.0,
    max_delay: float = 20.0,
    jitter: float = 0.2,
    is_retryable: Callable[[BaseException], bool] = is_transient_exception,
    operation_name: str = "operation",
    sleep_fn: Callable[[float], None] | None = None,
) -> T:
    """Execute a synchronous callable, retrying on transient errors with backoff."""
    sleeper = sleep_fn or time.sleep
    attempts = max(1, max_attempts)
    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except Exception as exc:
            if attempt >= attempts or not is_retryable(exc):
                raise
            delay = compute_backoff_delay(
                attempt=attempt,
                base_delay=base_delay,
                max_delay=max_delay,
                jitter=jitter,
                retry_after=extract_retry_after_seconds(exc),
            )
            logger.warning(
                "Transient error during %s (attempt %d/%d): %s. Retrying in %.2fs.",
                operation_name,
                attempt,
                attempts,
                exc,
                delay,
            )
            sleeper(delay)
    raise AssertionError("unreachable")


async def retry_async(
    fn: Callable[[], Awaitable[T]],
    *,
    max_attempts: int = 3,
    base_delay: float = 1.0,
    max_delay: float = 20.0,
    jitter: float = 0.2,
    is_retryable: Callable[[BaseException], bool] = is_transient_exception,
    operation_name: str = "operation",
    sleep_fn: Callable[[float], Awaitable[None]] | None = None,
) -> T:
    """Execute an async callable, retrying on transient errors with backoff."""
    sleeper = sleep_fn or asyncio.sleep
    attempts = max(1, max_attempts)
    for attempt in range(1, attempts + 1):
        try:
            return await fn()
        except Exception as exc:
            if attempt >= attempts or not is_retryable(exc):
                raise
            delay = compute_backoff_delay(
                attempt=attempt,
                base_delay=base_delay,
                max_delay=max_delay,
                jitter=jitter,
                retry_after=extract_retry_after_seconds(exc),
            )
            logger.warning(
                "Transient error during %s (attempt %d/%d): %s. Retrying in %.2fs.",
                operation_name,
                attempt,
                attempts,
                exc,
                delay,
            )
            await sleeper(delay)
    raise AssertionError("unreachable")
