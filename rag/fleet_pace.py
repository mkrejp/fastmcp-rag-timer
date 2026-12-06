"""Fleet pace from acp-hub ``GET /pace`` for the RAG ingester and reader.

The Fleet Throttle panel rings a pace; acp-hub stores it and serves
``GET /pace``. With ``HUB_PACE_URL`` + ``HUB_PACE_READ_KEY`` set, this module
reads it behind a stale-while-revalidate cache (``PACE_CACHE_SECONDS``,
default 240, clamped 30-300): callers never wait on the hub, a background
thread refreshes, and a ring lands within the fleet's 5-minute budget.

Levers this service owns (contract: acp-hub ``docs/fleet-pace.md``):

* ``ingest``  - ingest concurrency; ``0`` refuses new ingests (busy / 429).
* ``query``   - query-embedding provider, applied only when that provider is
  usable here (fastembed installed / Novita key present). Both are BGE-M3
  1024-dim, so the index is unaffected.
* ``rerank`` / ``chat`` - reader helper switches (daily caps still apply).
* ``figure``  - figure-summary LLM backend.

Only a pace someone actually rang (``setBy`` set) overrides env. Unset URL,
an unreachable hub or a malformed doc keep the last good pace, else env -
pace never makes RAG fail.
"""

from __future__ import annotations

import importlib.util
import logging
import os
import threading
import time
from typing import Any
from urllib.parse import urlparse

import requests

logger = logging.getLogger(__name__)

DEFAULT_CACHE_SECONDS = 240
RETRY_AFTER_FAILURE_SECONDS = 60.0
FETCH_TIMEOUT_SECONDS = 5.0
MAX_INGEST_CONCURRENCY = 4
QUERY_PROVIDERS = ("novita", "fastembed")
FIGURE_MODES = ("off", "novita", "openrouter")

_lock = threading.Lock()
_levers: dict[str, Any] = {}
_next_fetch_at: float = 0.0
_refreshing = False


def _config() -> tuple[str, str] | None:
    """Return ``(url, key)`` when pace reading is configured and safe."""
    url = os.getenv("HUB_PACE_URL", "").strip().rstrip("/")
    key = os.getenv("HUB_PACE_READ_KEY", "").strip()
    if not url or len(key) < 32:
        return None
    parsed = urlparse(url)
    local = parsed.hostname in {"127.0.0.1", "localhost"}
    if parsed.scheme != "https" and not (parsed.scheme == "http" and local):
        return None
    if not parsed.netloc or parsed.username or parsed.password:
        return None
    return url, key


def cache_seconds() -> int:
    """Return the pace cache TTL in seconds (default 240, clamped 30-300)."""
    raw = os.getenv("PACE_CACHE_SECONDS", "").strip()
    try:
        value = int(raw) if raw else DEFAULT_CACHE_SECONDS
    except ValueError:
        value = DEFAULT_CACHE_SECONDS
    return min(300, max(30, value))


def _apply(doc: Any) -> bool:
    """Store the levers of a rung pace; an unrung pace (``setBy`` null) clears."""
    global _levers
    if not isinstance(doc, dict) or not isinstance(doc.get("levers"), dict):
        return False
    levers = dict(doc["levers"]) if doc.get("setBy") else {}
    with _lock:
        _levers = levers
    return True


def refresh() -> bool:
    """Fetch ``/pace`` once (blocking) and apply it. Returns True when applied."""
    global _next_fetch_at, _refreshing
    ok = False
    cfg = _config()
    try:
        if cfg is not None:
            url, key = cfg
            response = requests.get(
                url,
                headers={
                    "Authorization": f"Bearer {key}",
                    "Accept": "application/json",
                },
                timeout=FETCH_TIMEOUT_SECONDS,
                allow_redirects=False,
            )
            if response.status_code == 200:
                ok = _apply(response.json())
            else:
                logger.warning("fleet pace fetch status %s", response.status_code)
    except (requests.RequestException, ValueError) as exc:
        logger.warning("fleet pace fetch failed: %s", type(exc).__name__)
    finally:
        delay = cache_seconds() if ok else RETRY_AFTER_FAILURE_SECONDS
        with _lock:
            _next_fetch_at = time.monotonic() + delay
            _refreshing = False
    return ok


def levers() -> dict[str, Any]:
    """Return the current rung levers (``{}`` = env). Never blocks on the hub."""
    global _refreshing
    if _config() is None:
        return {}
    start = False
    with _lock:
        if not _refreshing and time.monotonic() >= _next_fetch_at:
            _refreshing = True
            start = True
        current = dict(_levers)
    if start:
        threading.Thread(target=refresh, name="fleet-pace", daemon=True).start()
    return current


def reset() -> None:
    """Forget the cached pace (tests only)."""
    global _levers, _next_fetch_at, _refreshing
    with _lock:
        _levers = {}
        _next_fetch_at = 0.0
        _refreshing = False


def lever_bool(name: str) -> bool | None:
    """Return a boolean lever, or ``None`` to keep env."""
    value = levers().get(name)
    return value if isinstance(value, bool) else None


def ingest_override() -> int | None:
    """Return the ingest concurrency lever (``0`` = paused), or ``None``."""
    value = levers().get("ingest")
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    if value < 0 or value > MAX_INGEST_CONCURRENCY:
        return None
    return value


def _provider_ready(provider: str) -> bool:
    """Return whether ``provider`` can embed queries in this process."""
    if provider == "fastembed":
        return importlib.util.find_spec("fastembed") is not None
    from rag.embeddings import resolve_api_key

    return bool(resolve_api_key())


def query_override() -> str | None:
    """Return the query-embedding provider lever when usable here, or ``None``."""
    value = levers().get("query")
    if value not in QUERY_PROVIDERS or not _provider_ready(value):
        return None
    return str(value)


def figure_override() -> str | None:
    """Return the figure-summary LLM lever, or ``None`` to keep env."""
    value = levers().get("figure")
    return str(value) if value in FIGURE_MODES else None
