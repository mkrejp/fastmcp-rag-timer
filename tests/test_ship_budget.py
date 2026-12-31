"""Paid calls ask the hub whether the ship's monthly AI budget covers them."""

from __future__ import annotations

from typing import Any

import pytest
import requests

from rag import embeddings, gateway_chat, inference_bay, novita_rerank, ship_budget
from rag.openrouter import openrouter_chat_completion

HUB = "https://hub.example.test/budget"
VECTOR = [0.1] * 1024


class Reply:
    """A minimal ``requests`` response."""

    def __init__(self, body: Any, status: int = 200) -> None:
        """Keep the body and the status."""
        self._body, self.status_code, self.text = body, status, ""
        self.headers: dict[str, str] = {}

    def json(self) -> Any:
        """Return the body."""
        return self._body

    def raise_for_status(self) -> None:
        """Raise like ``requests`` does."""
        if self.status_code >= 400:
            raise requests.HTTPError("refused", response=self)  # type: ignore[arg-type]


class Net:
    """Answers for the hub and the provider, and records both."""

    def __init__(self) -> None:
        """Grant everything by default."""
        self.hub: list[tuple[str, dict[str, Any]]] = []
        self.paid: list[str] = []
        self.granted: Any = True
        self.hub_status = 200
        self.provider: Any = Reply({})
        self.error: Exception | None = None

    def post(self, url: str, **kwargs: Any) -> Reply:
        """Stand in for ``requests.post``."""
        if url.startswith(HUB):
            self.hub.append((url[len(HUB) :], kwargs["json"]))
            return Reply({"granted": self.granted, "settled": True}, self.hub_status)
        self.paid.append(url)
        if self.error is not None:
            raise self.error
        return self.provider


@pytest.fixture()
def net(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> Net:
    """Configure every paid path and a hub that keeps a budget."""
    fake = Net()
    monkeypatch.setattr(requests, "post", fake.post)
    monkeypatch.setattr(ship_budget.time, "sleep", lambda _s: None)
    monkeypatch.setattr(inference_bay, "_sleep", lambda _s: None)
    for name, value in {
        "HUB_BUDGET_URL": HUB,
        "HUB_PACE_READ_KEY": "p" * 40,
        "BGE_M3_NOVITA_API_KEY": "n" * 20,
        "NOVITA_API_KEY": "n" * 20,
        "OPENROUTER_API_KEY": "o" * 20,
        "AI_GATEWAY_API_KEY": "g" * 20,
        "HETZNER_INFERENCE_TOKEN": "h" * 20,
        "CHAT_HELPER_RERANK": "1",
        "RAG_DATA_ROOT": str(tmp_path),
    }.items():
        monkeypatch.setenv(name, value)
    return fake


def _embedding(tokens: int = 1_000_000) -> Reply:
    usage = {"prompt_tokens": tokens, "total_tokens": tokens}
    return Reply({"data": [{"index": 0, "embedding": VECTOR}], "usage": usage})


def test_embedding_reserves_first_and_reports_the_real_price(net: Net) -> None:
    """The estimate goes out before the call, the price from the usage after it."""
    net.provider = _embedding()
    embeddings._get_novita_embeddings_batch(["text"])
    (reserve, asked), (settle, told) = net.hub
    assert (reserve, settle) == ("/reserve", "/settle")
    assert asked["app"] == "rag-loader" and asked["essential"] is False
    assert asked["usd"] == pytest.approx(10 * 0.01 / 1_000_000)
    assert told == {"id": asked["id"], "usd": pytest.approx(0.01)}


def test_a_search_may_use_the_last_part_of_the_money(net: Net) -> None:
    """Queries are marked essential."""
    net.provider = _embedding(5)
    embeddings._get_novita_embedding("query")
    assert net.hub[0][1]["essential"] is True


@pytest.mark.parametrize(
    ("granted", "status"), [(False, 200), (None, 200), (True, 401), (True, 503)]
)
def test_no_paid_call_without_a_yes(net: Net, granted: Any, status: int) -> None:
    """A spent budget, a strange answer and a silent hub all stop the call."""
    net.granted, net.hub_status = granted, status
    messages = [{"role": "user", "content": "hello"}]
    with pytest.raises(ship_budget.ShipBudgetError):
        embeddings._get_novita_embeddings_batch(["text"])
    with pytest.raises(RuntimeError, match="skipped_budget"):
        novita_rerank.rerank_texts("q", ["a", "b"])
    with pytest.raises(RuntimeError, match="skipped_budget"):
        gateway_chat.complete_chat(messages)
    assert openrouter_chat_completion(messages, model="x/y") is None
    with pytest.raises(inference_bay.BayError, match="ship_budget"):
        inference_bay.embed_batch(inference_bay.registry()["hetzner"], ["text"])
    assert net.paid == []


def test_bay_counts_euros_as_dollars(net: Net) -> None:
    """The hub gets USD, rounded up from a price in EUR."""
    net.provider = _embedding()
    inference_bay.embed_batch(inference_bay.registry()["hetzner"], ["text"])
    assert net.hub[-1] == (
        "/settle",
        {"id": net.hub[0][1]["id"], "usd": pytest.approx(0.0125)},
    )


def test_refused_call_costs_nothing_and_a_timeout_stays_charged(net: Net) -> None:
    """Only an HTTP 4xx proves that nothing was billed."""
    net.provider = Reply({}, 429)
    with pytest.raises(requests.HTTPError):
        embeddings._get_novita_embeddings_batch(["text"])
    assert net.hub[-1][1]["usd"] == 0.0
    net.hub.clear()
    net.error = requests.Timeout("slow")
    with pytest.raises(requests.Timeout):
        embeddings._get_novita_embeddings_batch(["text"])
    assert [path for path, _ in net.hub] == ["/reserve"]


def test_a_lost_answer_is_asked_again_with_the_same_id(net: Net) -> None:
    """A retry cannot reserve twice."""
    net.hub_status = 503
    with pytest.raises(ship_budget.ShipBudgetError, match="unreachable"):
        ship_budget._ask("/reserve", {"id": "x"})
    assert [body["id"] for _, body in net.hub] == ["x"] * 3


def test_no_budget_url_means_no_check(
    net: Net, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ships without a limit work as before."""
    monkeypatch.delenv("HUB_BUDGET_URL")
    net.provider = _embedding()
    embeddings._get_novita_embeddings_batch(["text"])
    assert net.hub == [] and len(net.paid) == 1


def test_unknown_model_counts_high() -> None:
    """A model without a known price is never free."""
    assert ship_budget.price_usd("new/model", 1_000_000, 0) == 1.0
