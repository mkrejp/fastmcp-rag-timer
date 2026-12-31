"""The ship's monthly AI budget, kept by acp-hub (``docs/ai-budget.md`` there).

With ``HUB_BUDGET_URL`` set, every paid call asks the hub first whether its
estimated price still fits this month's limit, and reports the real price
afterwards. The limit is one total for all apps of the ship. Unset: no check.

Unlike the fleet pace this fails closed: without the hub's yes there is no paid
call, because a limit that lapses when the hub is away is no limit.
"""

from __future__ import annotations

import os
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any
from urllib.parse import urlparse

import requests

from rag.logging_setup import get_logger

ATTEMPTS = 3
TIMEOUT_SECONDS = 5.0
EUR_USD = 1.25  # rounded up on purpose
# USD per million tokens (input, output).
PRICES = {
    "baai/bge-m3": (0.01, 0.0),
    "baai/bge-reranker-v2-m3": (0.01, 0.0),
    "zai-org/glm-5.3-flash": (0.15, 0.50),
}
UNKNOWN_PRICE = (1.0, 5.0)  # deliberately high for the small models used here

logger = get_logger("rag.ship_budget")


class ShipBudgetError(RuntimeError):
    """The month's AI budget does not cover this call, or the hub did not answer."""


def enabled() -> bool:
    """Return whether paid calls must ask the hub."""
    return bool(os.getenv("HUB_BUDGET_URL", "").strip())


def price_usd(model: str, tokens_in: int, tokens_out: int = 0) -> float:
    """Return the price of a call in USD; an unknown model is counted high."""
    price = PRICES.get(model.strip().lower(), UNKNOWN_PRICE)
    return (tokens_in * price[0] + tokens_out * price[1]) / 1_000_000


def estimate_tokens(chars: int) -> int:
    """Return a deliberately high token estimate for a text of ``chars``."""
    return chars // 2 + 8


def usage_usd(model: str, body: Any) -> float | None:
    """Return the price of an OpenAI-style reply, or ``None`` without usage."""
    usage = body.get("usage") if isinstance(body, dict) else None
    if not isinstance(usage, dict):
        return None
    try:
        tokens_in = int(usage.get("prompt_tokens") or 0)
        total = int(usage.get("total_tokens") or 0)
        tokens_out = max(int(usage.get("completion_tokens") or 0), total - tokens_in)
    except (TypeError, ValueError):
        return None
    if tokens_in + tokens_out <= 0:
        return None
    return price_usd(model, tokens_in, tokens_out)


def _ask(path: str, body: dict[str, Any]) -> dict[str, Any]:
    """POST to the hub, or raise :class:`ShipBudgetError`."""
    url = os.getenv("HUB_BUDGET_URL", "").strip().rstrip("/")
    key = os.getenv("HUB_PACE_READ_KEY", "").strip()
    parsed = urlparse(url)
    local = parsed.hostname in {"127.0.0.1", "localhost"}
    if not key or not (parsed.scheme == "https" or (parsed.scheme == "http" and local)):
        raise ShipBudgetError("ship_budget_not_configured")
    for attempt in range(ATTEMPTS):
        if attempt:
            time.sleep(attempt)
        try:
            response = requests.post(
                url + path,
                json=body,
                headers={"Authorization": f"Bearer {key}"},
                timeout=TIMEOUT_SECONDS,
                allow_redirects=False,
            )
            if response.status_code == 200:
                reply = response.json()
                if isinstance(reply, dict):
                    return reply
            elif 400 <= response.status_code < 500:
                break  # a wrong key or request does not get better
        except (requests.RequestException, ValueError):
            pass
    raise ShipBudgetError("ship_budget_unreachable")


class PaidCall:
    """One reserved call; without :meth:`settle` the estimate stays charged."""

    def __init__(self, ident: str | None) -> None:
        """Keep the reservation id; ``None`` when no budget is kept."""
        self._ident = ident

    def settle(self, usd: float | None) -> None:
        """Report the real price once; ``None`` keeps the estimate."""
        if self._ident is None or usd is None:
            return
        ident, self._ident = self._ident, None
        try:
            _ask("/settle", {"id": ident, "usd": usd})
        except ShipBudgetError as exc:
            logger.warning("budget settle failed, estimate stays charged: %s", exc)


@contextmanager
def paid_call(app: str, usd: float, *, essential: bool = False) -> Iterator[PaidCall]:
    """Reserve ``usd`` for the paid call in the block, or raise ShipBudgetError.

    ``essential`` calls (search) may use the last part of the month's money. A
    call that the provider refused (HTTP 4xx) costs nothing; after any other
    failure the estimate stays charged, because it may have been billed.
    """
    if not enabled():
        yield PaidCall(None)
        return
    ident = uuid.uuid4().hex
    body = {"id": ident, "app": app, "usd": usd, "essential": essential}
    if _ask("/reserve", body).get("granted") is not True:
        raise ShipBudgetError("ship_budget_spent")
    call = PaidCall(ident)
    try:
        yield call
    except requests.HTTPError as exc:
        status = getattr(exc.response, "status_code", 0) or 0
        if 400 <= status < 500:
            call.settle(0.0)
        raise
