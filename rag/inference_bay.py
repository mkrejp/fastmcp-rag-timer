"""InferenceBay: one entry point for the ingester's paid and local inference.

A *provider* is a registry entry, not a client module: every remote backend
speaks the OpenAI wire format. A *chain* is an ordered provider list per role:

* ``INFERENCE_EMBED_CHAIN`` (for example ``hetzner,novita``) - ingest vectors.
  Only BGE-M3 1024-dim backends are allowed, because the index holds that
  vector space. Gemini embeddings are a different space and are refused.
* ``INFERENCE_CHAT_CHAIN`` (for example ``hetzner,novita,gemini``) - figure
  captions when ``FIGURE_SUMMARY_LLM=bay``.

Both are unset by default and the previous code paths then run unchanged.
Reader query embeddings and rerank never go through this module.

Rate windows, monthly spend and cooldowns live in :mod:`rag.inference_ledger`,
shared by all ingest worker processes on one data volume. Keys are read from
the environment, sent in a header, and never logged or put in an error.
"""

from __future__ import annotations

import json
import math
import os
import random
import re
import time
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Literal, Mapping, Sequence
from urllib.parse import urlsplit

import requests

from rag import ship_budget
from rag.accounting import get_global_store
from rag.inference_ledger import BayError, Ledger, Ticket, default_ledger
from rag.logging_setup import get_logger

logger = get_logger("rag.inference_bay")

Role = Literal["embed", "chat"]
EMBED_CHAIN_ENV = "INFERENCE_EMBED_CHAIN"
CHAT_CHAIN_ENV = "INFERENCE_CHAT_CHAIN"
CUSTOM_PROVIDERS_ENV = "INFERENCE_PROVIDERS"
BGE_M3_DIM = 1024

MAX_ATTEMPTS = 4
TIMEOUT_SECONDS = 120
MAX_BACKOFF_SECONDS = 60.0
AUTH_COOLDOWN_SECONDS = 600.0
CAP_COOLDOWN_SECONDS = 3600.0
OUTAGE_COOLDOWN_SECONDS = 60.0

_ID = re.compile(r"^[a-z][a-z0-9_]{1,30}$")
_sleep: Callable[[float], None] = time.sleep


@dataclass(frozen=True)
class Provider:
    """One inference backend. ``prices`` are per 1M tokens, in ``currency``."""

    id: str
    base_url: str = ""
    key_envs: tuple[str, ...] = ()
    embed_model: str = ""
    chat_model: str = ""
    currency: str = "USD"
    prices: Mapping[str, tuple[float, float]] = field(default_factory=dict)
    rpm: int | None = None  # requests/minute/model; None = rely on HTTP 429
    monthly_cap: float | None = None  # in ``currency``; None = no local cap
    chat_extra: Mapping[str, Any] = field(default_factory=dict)
    min_output_tokens: int = 0  # reasoning models spend output tokens thinking
    confirm_env: str = ""  # must be true before the provider may be used
    local: bool = False

    def key(self) -> str | None:
        """Return the API key from the first non-empty variable."""
        for name in self.key_envs:
            value = os.getenv(name, "").strip()
            if value:
                return value
        return None

    def model(self, role: Role) -> str:
        """Return the model id for ``role`` (empty when not offered)."""
        return self.embed_model if role == "embed" else self.chat_model

    def price(self, model: str) -> tuple[float, float] | None:
        """Return the ``(input, output)`` price, or ``None`` when unknown."""
        return self.prices.get(model)


# Prices and limits: provider documentation read 2026-12-18. Novita GLM and
# Gemini prices match mkrejp/novita-worker.
BUILTIN_PROVIDERS: tuple[Provider, ...] = (
    Provider(
        id="hetzner",
        base_url="https://inference.hetzner.com/v1",
        key_envs=("HETZNER_INFERENCE_TOKEN",),
        embed_model="BAAI/bge-m3",
        chat_model="zai-org/GLM-5.3-Flash",
        currency="EUR",
        prices={
            "BAAI/bge-m3": (0.01, 0.0),
            "zai-org/GLM-5.3-Flash": (0.10, 0.40),
            "zai-org/GLM-5.3": (0.63, 2.52),
            "Qwen/Qwen4-35B-A3B": (0.055, 0.33),
            "Aleph-Alpha/Bienenelfe-1": (0.07, 0.28),
        },
        rpm=90,  # documented limit: 100 per model and token
        monthly_cap=10.0,  # same as the default cap of a new Hetzner token
        # GLM reasons at "max" by default and does not reason at "low".
        chat_extra={
            "reasoning_effort": "low",
            "response_format": {"type": "json_object"},
        },
        min_output_tokens=3000,
    ),
    Provider(
        id="novita",
        base_url="https://api.novita.ai/openai/v1",
        key_envs=("BGE_M3_NOVITA_API_KEY", "NOVITA_API_KEY"),
        embed_model="baai/bge-m3",
        chat_model="zai-org/glm-5.3-flash",
        prices={
            "baai/bge-m3": (0.01, 0.0),
            "zai-org/glm-5.3-flash": (0.15, 0.50),
        },
        min_output_tokens=3000,
    ),
    Provider(
        id="gemini",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        key_envs=("GEMINI_API_KEY",),
        chat_model="gemini-3.1-flash-lite",
        prices={"gemini-3.1-flash-lite": (0.25, 1.50)},
        monthly_cap=10.0,
        chat_extra={"response_format": {"type": "json_object"}},
        min_output_tokens=3000,
        # Free-tier input may be used by Google to improve its products.
        confirm_env="GEMINI_PAID_KEY",
    ),
    Provider(
        id="openrouter",
        base_url="https://openrouter.ai/api/v1",
        key_envs=("OPENROUTER_API_KEY",),
        chat_model="z-ai/glm-4.6",
        chat_extra={"provider": {"only": ["novita"]}},
        min_output_tokens=3000,
    ),
    Provider(
        id="nim",
        base_url="https://integrate.api.nvidia.com/v1",
        key_envs=("NVIDIA_NIM_API", "NVIDIA_NIM_APU", "NVIDIA_API_KEY"),
        min_output_tokens=3000,  # no default model: set NVIDIA_NIM_MODEL
    ),
    Provider(id="fastembed", embed_model="BAAI/bge-m3", local=True),
)
_LEGACY_MODEL_ENVS = {"nim": "NVIDIA_NIM_MODEL", "openrouter": "OPENROUTER_MODEL"}
_CUSTOM_FIELDS = {
    "base_url",
    "key_env",
    "embed_model",
    "chat_model",
    "currency",
    "prices",
    "rpm",
    "monthly_cap",
    "chat_extra",
    "min_output_tokens",
}


@dataclass(frozen=True)
class BayReply:
    """One chat answer and who produced it."""

    text: str
    provider: str
    model: str


def _number(raw: Any, name: str) -> float:
    """Parse a finite non-negative number, or raise ``ValueError``."""
    try:
        value = float(raw)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number.") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be zero or more.")
    return value


def _apply_custom(base: Provider, spec: Any) -> Provider:
    """Overlay one ``INFERENCE_PROVIDERS`` entry on ``base``."""
    label = f"{CUSTOM_PROVIDERS_ENV}.{base.id}"
    if not isinstance(spec, dict) or set(spec) - _CUSTOM_FIELDS:
        raise ValueError(
            f"{label} must be an object with only: {', '.join(sorted(_CUSTOM_FIELDS))}."
        )
    changes: dict[str, Any] = {
        name: str(spec[name]).strip()
        for name in ("embed_model", "chat_model", "currency")
        if name in spec
    }
    if "base_url" in spec:
        url = str(spec["base_url"]).strip().rstrip("/")
        parts = urlsplit(url)
        if parts.scheme != "https" or not parts.hostname or parts.username:
            raise ValueError(f"{label}.base_url must be a plain https URL.")
        changes["base_url"] = url
        if base.key_envs and "key_env" not in spec:
            # Never send an existing provider's key to a different host.
            raise ValueError(f"{label}.base_url needs its own key_env.")
    if "key_env" in spec:
        changes["key_envs"] = (str(spec["key_env"]).strip(),)
    if "prices" in spec:
        if not isinstance(spec["prices"], dict):
            raise ValueError(f"{label}.prices must be an object.")
        prices = dict(base.prices)
        for model, pair in spec["prices"].items():
            if not isinstance(pair, list) or len(pair) != 2:
                raise ValueError(f"{label}.prices values must be [input, output].")
            prices[str(model)] = (
                _number(pair[0], f"{label}.prices"),
                _number(pair[1], f"{label}.prices"),
            )
        changes["prices"] = prices
    if "chat_extra" in spec:
        if not isinstance(spec["chat_extra"], dict):
            raise ValueError(f"{label}.chat_extra must be an object.")
        changes["chat_extra"] = spec["chat_extra"]
    if spec.get("monthly_cap") is not None:
        changes["monthly_cap"] = _number(spec["monthly_cap"], f"{label}.monthly_cap")
    for name in ("rpm", "min_output_tokens"):
        if spec.get(name) is not None:
            changes[name] = int(_number(spec[name], f"{label}.{name}"))
    return replace(base, **changes)


def registry() -> dict[str, Provider]:
    """Return built-in providers plus ``INFERENCE_PROVIDERS`` and env overrides."""
    providers = {item.id: item for item in BUILTIN_PROVIDERS}
    raw = os.getenv(CUSTOM_PROVIDERS_ENV, "").strip()
    if raw:
        try:
            custom = json.loads(raw)
        except json.JSONDecodeError:
            raise ValueError(f"{CUSTOM_PROVIDERS_ENV} is not valid JSON.") from None
        if not isinstance(custom, dict):
            raise ValueError(f"{CUSTOM_PROVIDERS_ENV} must be a JSON object.")
        for name, spec in custom.items():
            if not _ID.match(name):
                raise ValueError(f"{CUSTOM_PROVIDERS_ENV}: bad provider id {name!r}.")
            provider = _apply_custom(providers.get(name, Provider(id=name)), spec)
            if not provider.local and not (provider.base_url and provider.key_envs):
                raise ValueError(
                    f"{CUSTOM_PROVIDERS_ENV}.{name} needs base_url and key_env."
                )
            providers[name] = provider
    for name, provider in list(providers.items()):
        prefix = f"INFERENCE_{name.upper()}"
        model = os.getenv(f"{prefix}_CHAT_MODEL", "").strip()
        if not model and name in _LEGACY_MODEL_ENVS:
            model = os.getenv(_LEGACY_MODEL_ENVS[name], "").strip()
        if model:
            provider = replace(provider, chat_model=model)
        cap = os.getenv(f"{prefix}_MONTHLY_CAP", "").strip()
        if cap:
            provider = replace(
                provider, monthly_cap=_number(cap, f"{prefix}_MONTHLY_CAP")
            )
        rpm = os.getenv(f"{prefix}_RPM", "").strip()
        if rpm:
            provider = replace(provider, rpm=int(_number(rpm, f"{prefix}_RPM")))
        providers[name] = provider
    return providers


def chain(role: Role) -> list[Provider]:
    """Return the configured providers for ``role`` in order (``[]`` = unset)."""
    env = EMBED_CHAIN_ENV if role == "embed" else CHAT_CHAIN_ENV
    names = [n.strip().lower() for n in os.getenv(env, "").split(",") if n.strip()]
    if not names:
        return []
    providers = registry()
    out: list[Provider] = []
    for name in dict.fromkeys(names):
        provider = providers.get(name)
        if provider is None:
            raise ValueError(
                f"{env}: unknown provider {name!r}. Known: {', '.join(providers)}."
            )
        if role == "embed" and "bge-m3" not in provider.embed_model.lower():
            raise ValueError(
                f"{env}: {name!r} has no BGE-M3 embeddings. The index holds BGE-M3 "
                "1024-dim vectors; another model needs a new, fully re-embedded index."
            )
        if role == "chat" and provider.local:
            raise ValueError(f"{env}: {name!r} has no chat model.")
        out.append(provider)
    return out


def blocked_reason(provider: Provider, role: Role) -> str | None:
    """Return why ``provider`` cannot be called now, or ``None`` when ready."""
    if provider.local:
        return None
    if not provider.key():
        return "no_key"
    if provider.confirm_env and os.getenv(
        provider.confirm_env, ""
    ).strip().lower() not in {"1", "true", "yes", "on"}:
        return f"needs_{provider.confirm_env}"
    model = provider.model(role)
    if not model:
        return "no_model"
    if provider.monthly_cap is not None and provider.price(model) is None:
        return "no_price_for_cap"  # a cap that cannot be computed is no cap
    return None


def validate() -> None:
    """Raise ``ValueError`` when a chain is set but can never work."""
    for role in ("embed", "chat"):
        providers = chain(role)  # type: ignore[arg-type]
        if not providers:
            continue
        reasons = {
            p.id: blocked_reason(p, role) for p in providers  # type: ignore[arg-type]
        }
        for name, reason in reasons.items():
            if reason:
                logger.warning("InferenceBay %s: %s skipped (%s)", role, name, reason)
        if role == "embed" and all(reasons.values()):
            raise ValueError(f"{EMBED_CHAIN_ENV}: no usable provider: {reasons}.")


def estimate_tokens(text: str) -> int:
    """Return a deliberately high token estimate (Czech is about 3 chars/token)."""
    return len(text) // 3 + 1


def cost(provider: Provider, model: str, tokens_in: int, tokens_out: int) -> float:
    """Return the price of one call in the provider's currency (0 if unknown)."""
    price = provider.price(model) or (0.0, 0.0)
    return (tokens_in * price[0] + tokens_out * price[1]) / 1_000_000


def _ship_usd(
    provider: Provider, model: str, tokens_in: int, tokens_out: int
) -> float:
    """Return the price in USD for the ship's budget; an unknown one counts high."""
    if provider.price(model) is None:
        return ship_budget.price_usd(model, tokens_in, tokens_out)
    rate = 1.0 if provider.currency == "USD" else ship_budget.EUR_USD
    return cost(provider, model, tokens_in, tokens_out) * rate


def _reply_usd(
    provider: Provider, model: str, response: requests.Response
) -> float | None:
    """Return the real price of a reply in USD, or ``None`` when not reported."""
    try:
        body = response.json()
    except ValueError:
        return None
    used = _usage(body) if isinstance(body, dict) else None
    return None if used is None else _ship_usd(provider, model, *used)


def _retry_after(response: requests.Response, attempt: int) -> float:
    """Return the wait before a retry: ``Retry-After`` or jittered backoff."""
    try:
        wait = float(response.headers.get("Retry-After", ""))
        if not math.isfinite(wait) or wait < 0:
            raise ValueError
    except (TypeError, ValueError):
        return _backoff(attempt)
    return min(wait, MAX_BACKOFF_SECONDS)


def _backoff(attempt: int) -> float:
    """Return exponential backoff with jitter, so workers do not retry in step."""
    return float(2**attempt) * 2.0 * random.uniform(0.75, 1.25)  # noqa: S311


def _usage(body: Mapping[str, Any]) -> tuple[int, int] | None:
    """Return ``(input, output)`` tokens, or ``None`` when not reported."""
    usage = body.get("usage")
    if not isinstance(usage, dict):
        return None
    try:
        tokens_in = int(usage.get("prompt_tokens") or 0)
        # total - prompt also covers thinking tokens left out of completion_tokens
        tokens_out = max(
            int(usage.get("completion_tokens") or 0),
            int(usage.get("total_tokens") or 0) - tokens_in,
        )
    except (TypeError, ValueError):
        return None
    return (tokens_in, tokens_out) if tokens_in > 0 else None


def _post(
    provider: Provider,
    path: str,
    body: dict[str, Any],
    *,
    estimate: tuple[int, int],
    ledger: Ledger,
) -> tuple[dict[str, Any], tuple[int, int] | None]:
    """POST with shared limits and retries; raise :class:`BayError` on failure.

    Spend is reserved before each attempt and then corrected from the reported
    usage. A timeout or 5xx keeps its reservation, as it may have been billed.
    """
    model = str(body["model"])
    reserve = cost(provider, model, *estimate)
    last = "unreachable"
    for attempt in range(MAX_ATTEMPTS):
        ticket = ledger.acquire(
            provider.id,
            model,
            rpm=provider.rpm,
            reserve=reserve,
            cap=provider.monthly_cap,
            sleep=_sleep,
        )
        wait = _backoff(attempt)
        try:
            with ship_budget.paid_call(
                "rag-loader", _ship_usd(provider, model, *estimate)
            ) as call:
                response = requests.post(
                    f"{provider.base_url}{path}",
                    json=body,
                    headers={"Authorization": f"Bearer {provider.key()}"},
                    timeout=TIMEOUT_SECONDS,
                    allow_redirects=False,
                )
                if response.status_code == 200:
                    call.settle(_reply_usd(provider, model, response))
                elif response.status_code < 500:
                    call.settle(0.0)
        except ship_budget.ShipBudgetError as exc:
            ledger.settle(ticket, 0.0)
            raise BayError(str(exc)) from None
        except requests.ConnectTimeout:
            ledger.settle(ticket, 0.0)
            last = "unreachable"
        except requests.Timeout:
            last = "timeout"
        except requests.RequestException:
            last = "connection"
        else:
            status = response.status_code
            if status == 200:
                return _read_success(provider, model, response, ticket, ledger)
            last = f"http_{status}"
            if status < 500:
                ledger.settle(ticket, 0.0)
            if status == 429:
                if "token limit" in response.text[:2000].lower():
                    # Hetzner: the token's own monthly cap. Retrying cannot help.
                    ledger.cool_down(
                        provider.id, CAP_COOLDOWN_SECONDS, "provider_cap_reached"
                    )
                    raise BayError("provider_cap_reached")
                wait = _retry_after(response, attempt)
            elif status in (401, 402, 403):
                ledger.cool_down(provider.id, AUTH_COOLDOWN_SECONDS, last)
                raise BayError(last)
            elif status < 500 and status != 408:
                raise BayError(last)  # this request is wrong; others may be fine
        if attempt + 1 < MAX_ATTEMPTS:
            _sleep(wait)
    ledger.cool_down(provider.id, OUTAGE_COOLDOWN_SECONDS, last)
    raise BayError(last)


def _read_success(
    provider: Provider,
    model: str,
    response: requests.Response,
    ticket: Ticket,
    ledger: Ledger,
) -> tuple[dict[str, Any], tuple[int, int] | None]:
    """Decode a 200 reply and replace the reservation with the real cost."""
    try:
        body = response.json()
    except ValueError:
        raise BayError("bad_json") from None
    if not isinstance(body, dict):
        raise BayError("bad_json")
    used = _usage(body)
    if used is not None:
        ledger.settle(ticket, cost(provider, model, *used), *used)
    return body, used


def _vectors(body: Mapping[str, Any], count: int) -> list[list[float]]:
    """Return ``count`` checked 1024-dim vectors in input order."""
    rows = body.get("data")
    if not isinstance(rows, list) or len(rows) != count:
        raise BayError("bad_vector_count")
    try:
        by_index = {int(row["index"]): row["embedding"] for row in rows}
        vectors = [[float(x) for x in by_index[i]] for i in range(count)]
    except (KeyError, TypeError, ValueError):
        raise BayError("bad_vectors") from None
    for vector in vectors:
        if len(vector) != BGE_M3_DIM:
            raise BayError("bad_vector_dim")
        if not all(math.isfinite(x) for x in vector) or not any(vector):
            raise BayError("bad_vectors")
    return vectors


def _record_embed(
    provider: Provider, texts: Sequence[str], used: tuple[int, int] | None, ms: int
) -> None:
    """Add one embedding batch to the per-day accounting rollup."""
    store = get_global_store()
    if store is None:
        return
    tokens = used[0] if used else 0
    store.record_embedding(
        ok=True,
        input_chars=sum(len(text) for text in texts),
        prompt_tokens=tokens,
        total_tokens=tokens,
        tokens_from_api=used is not None,
        latency_ms=ms,
        model=provider.embed_model,
        provider=provider.id,
    )


def embed_batch(
    provider: Provider, texts: Sequence[str], *, ledger: Ledger | None = None
) -> list[list[float]]:
    """Embed one batch on one provider."""
    if provider.local:
        from rag.embeddings import _get_fastembed_embeddings

        try:
            return _get_fastembed_embeddings(texts)
        except Exception as exc:  # noqa: BLE001 - try the next provider
            raise BayError(f"local_{type(exc).__name__}") from exc
    started = time.perf_counter()
    body, used = _post(
        provider,
        "/embeddings",
        {"model": provider.embed_model, "input": list(texts)},
        estimate=(sum(estimate_tokens(text) for text in texts), 0),
        ledger=ledger or default_ledger(),
    )
    vectors = _vectors(body, len(texts))
    _record_embed(provider, texts, used, int((time.perf_counter() - started) * 1000))
    return vectors


def embed_document(texts: Sequence[str], *, batch: int) -> list[list[float]]:
    """Embed all ``texts`` of one document with a single provider.

    BGE-M3 runtimes differ slightly, so one document never mixes providers: if
    a provider fails midway, the next one starts the document again.
    """
    failures: dict[str, str] = {}
    for provider in chain("embed"):
        reason = blocked_reason(provider, "embed")
        if reason is None:
            try:
                vectors: list[list[float]] = []
                for start in range(0, len(texts), batch):
                    vectors.extend(embed_batch(provider, texts[start : start + batch]))
                return vectors
            except BayError as exc:
                reason = exc.code
        failures[provider.id] = reason
        logger.warning("InferenceBay embed: %s failed (%s)", provider.id, reason)
    raise RuntimeError(f"InferenceBay: no embedding provider available: {failures}")


def chat_once(
    provider: Provider,
    messages: Sequence[Mapping[str, Any]],
    *,
    max_tokens: int,
    ledger: Ledger | None = None,
) -> BayReply:
    """Run one JSON chat completion on one provider."""
    limit = max(max_tokens, provider.min_output_tokens)
    prompt = sum(estimate_tokens(str(m.get("content") or "")) for m in messages)
    started = time.perf_counter()
    ok = False
    used: tuple[int, int] | None = None
    try:
        body, used = _post(
            provider,
            "/chat/completions",
            {
                "temperature": 0.2,
                **provider.chat_extra,
                "model": provider.chat_model,
                "messages": list(messages),
                "max_tokens": limit,
            },
            estimate=(prompt, limit),
            ledger=ledger or default_ledger(),
        )
        try:
            choice = body["choices"][0]
            text = choice["message"]["content"]
        except (KeyError, IndexError, TypeError):
            raise BayError("bad_reply") from None
        if choice.get("finish_reason") == "length":
            raise BayError("truncated")
        if not isinstance(text, str) or not text.strip():
            raise BayError("empty_reply")
        ok = True
        return BayReply(text.strip(), provider.id, provider.chat_model)
    finally:
        store = get_global_store()
        if store is not None:
            store.record_outbound(
                target=f"bay_{provider.id}_chat",
                ok=ok,
                latency_ms=int((time.perf_counter() - started) * 1000),
                prompt_tokens=used[0] if used else 0,
                total_tokens=sum(used) if used else 0,
            )


def chat(messages: Sequence[Mapping[str, Any]], *, max_tokens: int) -> BayReply | None:
    """Return the first successful answer in the chat chain, or ``None``."""
    for provider in chain("chat"):
        reason = blocked_reason(provider, "chat")
        if reason is None:
            try:
                return chat_once(provider, messages, max_tokens=max_tokens)
            except BayError as exc:
                reason = exc.code
        logger.warning("InferenceBay chat: %s failed (%s)", provider.id, reason)
    return None


def status() -> dict[str, Any]:
    """Summarize chains for health (no secrets, never raises)."""
    out: dict[str, Any] = {}
    try:
        for role in ("embed", "chat"):
            out[role] = [
                {
                    "provider": p.id,
                    "model": p.model(role),  # type: ignore[arg-type]
                    "blocked": blocked_reason(p, role),  # type: ignore[arg-type]
                }
                for p in chain(role)  # type: ignore[arg-type]
            ]
    except ValueError:
        return {"error": "invalid_configuration"}
    return out


def usage() -> list[dict[str, Any]]:
    """Return this month's spend and cooldown for every provider used."""
    providers = registry()
    rows = default_ledger().report()
    for row in rows:
        provider = providers.get(row["provider"])
        row["currency"] = provider.currency if provider else None
        row["monthly_cap"] = provider.monthly_cap if provider else None
    return rows
