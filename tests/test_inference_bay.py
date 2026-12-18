"""InferenceBay: chains, failover, shared limits, spend and wiring."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable

import pytest
import requests

from rag import inference_bay as bay
from rag.accounting import AccountingStore, set_global_store, utc_today
from rag.embeddings import get_ingest_embeddings, validate_embedding_configuration
from rag.inference_ledger import BayError, Ledger, default_ledger

KEY = "hetzner-key-must-never-leak"
Handler = Callable[[str, dict[str, Any]], Any]


def _response(
    status: int, body: Any = None, headers: dict[str, str] | None = None
) -> requests.Response:
    """Build a real ``requests.Response``."""
    response = requests.Response()
    response.status_code = status
    raw = body if isinstance(body, str) else json.dumps(body or {})
    response._content = raw.encode()
    response.headers.update(headers or {})
    return response


def _embedding_body(payload: dict[str, Any], fill: float) -> dict[str, Any]:
    """Return vectors in reverse order; ``index`` carries the real order."""
    rows = [
        {"index": i, "embedding": [fill, float(i + 1)] + [0.0] * 1022}
        for i in range(len(payload["input"]))
    ]
    return {"data": rows[::-1], "usage": {"prompt_tokens": 1000, "total_tokens": 1000}}


def _chat_body(text: str, finish: str = "stop") -> dict[str, Any]:
    """Return an OpenAI-shaped chat reply."""
    return {
        "choices": [{"message": {"content": text}, "finish_reason": finish}],
        "usage": {"prompt_tokens": 1000, "completion_tokens": 500},
    }


@pytest.fixture(name="http")
def _http(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> Callable[[Handler], list[str]]:
    """Set keys and a temporary ledger; return a transport installer."""
    monkeypatch.setenv("RAG_DATA_ROOT", str(tmp_path / "rag"))
    monkeypatch.setenv("HETZNER_INFERENCE_TOKEN", KEY)
    monkeypatch.setenv("NOVITA_API_KEY", "novita-key")
    for name in (
        "BGE_M3_NOVITA_API_KEY",
        "GEMINI_API_KEY",
        "GEMINI_PAID_KEY",
        "INFERENCE_PROVIDERS",
        "INFERENCE_EMBED_CHAIN",
        "INFERENCE_CHAT_CHAIN",
        "FIGURE_SUMMARY_LLM",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(bay, "_sleep", lambda _seconds: None)

    def install(handler: Handler) -> list[str]:
        """Route POSTs to ``handler`` and log the hosts called."""
        hosts: list[str] = []

        def post(url: str, **kwargs: Any) -> requests.Response:
            """Answer one request."""
            host = url.split("/")[2]
            hosts.append(host)
            assert kwargs["allow_redirects"] is False
            result = handler(host, kwargs["json"])
            if isinstance(result, Exception):
                raise result
            return result

        monkeypatch.setattr(bay.requests, "post", post)
        return hosts

    return install


def test_unset_chain_keeps_the_previous_path(
    http: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without a chain, ingest still uses the original Novita call."""
    hosts = http(lambda _h, _p: pytest.fail("bay must not be used"))
    monkeypatch.setattr(
        "rag.embeddings._get_novita_embeddings_batch",
        lambda texts, **_k: [[1.0] * 1024 for _ in texts],
    )
    assert len(get_ingest_embeddings(["a", "b"])) == 2
    assert hosts == []


def test_embeds_in_order_and_records_spend(
    http: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Vectors follow ``index``; spend and accounting use the right provider."""
    monkeypatch.setenv("INFERENCE_EMBED_CHAIN", "hetzner,novita")
    monkeypatch.setenv("RAG_EMBED_BATCH", "2")
    http(lambda _h, p: _response(200, _embedding_body(p, 0.5)))
    store = AccountingStore(tmp_path / "accnt")
    set_global_store(store)
    try:
        vectors = get_ingest_embeddings(["a", "b", "c"])
    finally:
        set_global_store(None)
    assert [v[1] for v in vectors] == [1.0, 2.0, 1.0]
    row = bay.usage()[0]
    assert (row["provider"], row["calls"], row["currency"]) == ("hetzner", 2, "EUR")
    assert row["spent"] == pytest.approx(2 * 1000 * 0.01 / 1e6)
    outbound = store.read_day(utc_today())["outbound"]
    assert outbound["bay_hetzner_embeddings"]["calls"] == 2
    assert outbound["novita_embeddings"]["calls"] == 0


def test_failover_midway_never_mixes_providers(
    http: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failure in batch 2 restarts the document on the next provider."""
    monkeypatch.setenv("INFERENCE_EMBED_CHAIN", "hetzner,novita")
    seen = {"hetzner": 0}

    def handler(host: str, payload: dict[str, Any]) -> requests.Response:
        """Serve one Hetzner batch, then fail."""
        if "hetzner" in host:
            seen["hetzner"] += 1
            if seen["hetzner"] > 1:
                return _response(503)
            return _response(200, _embedding_body(payload, 0.1))
        return _response(200, _embedding_body(payload, 0.9))

    http(handler)
    vectors = bay.embed_document(["a", "b", "c"], batch=1)
    assert {v[0] for v in vectors} == {0.9}


def test_provider_cap_cools_down_without_retry(
    http: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Hetzner's monthly-cap 429 is not retried, and later documents skip it."""
    monkeypatch.setenv("INFERENCE_EMBED_CHAIN", "hetzner,novita")

    def handler(host: str, payload: dict[str, Any]) -> requests.Response:
        """Report the cap on Hetzner."""
        if "hetzner" in host:
            return _response(429, "ResourceExhausted - token limit exceeded")
        return _response(200, _embedding_body(payload, 0.9))

    hosts = http(handler)
    bay.embed_document(["a"], batch=8)
    bay.embed_document(["b"], batch=8)
    assert [h.split(".")[-2] for h in hosts] == ["hetzner", "novita", "novita"]


def test_rate_limit_waits_for_retry_after(
    http: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An ordinary 429 is retried on the same provider after Retry-After."""
    monkeypatch.setenv("INFERENCE_EMBED_CHAIN", "hetzner")
    waits: list[float] = []
    monkeypatch.setattr(bay, "_sleep", waits.append)
    replies = [_response(429, "rate limit exceeded", {"Retry-After": "7"})]
    http(
        lambda _h, p: (
            replies.pop() if replies else _response(200, _embedding_body(p, 0.5))
        )
    )
    assert len(bay.embed_document(["a"], batch=8)) == 1
    assert waits == [7.0]


def test_local_monthly_cap_blocks_before_sending(
    http: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A call that could pass the cap is never sent."""
    monkeypatch.setenv("INFERENCE_CHAT_CHAIN", "hetzner")
    monkeypatch.setenv("INFERENCE_HETZNER_MONTHLY_CAP", "0.0001")
    hosts = http(lambda _h, _p: _response(200, _chat_body("{}")))
    assert bay.chat([{"role": "user", "content": "x"}], max_tokens=10) is None
    assert hosts == []


def test_timeout_keeps_its_reservation(
    http: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A timed-out call may have been billed, so it stays counted."""
    monkeypatch.setenv("INFERENCE_CHAT_CHAIN", "hetzner")
    http(lambda _h, _p: requests.ReadTimeout())
    assert bay.chat([{"role": "user", "content": "x"}], max_tokens=10) is None
    row = bay.usage()[0]
    assert row["calls"] == bay.MAX_ATTEMPTS
    assert row["spent"] >= bay.MAX_ATTEMPTS * 3000 * 0.40 / 1e6
    assert row["cooldown"] == "timeout"


@pytest.mark.parametrize(
    ("body", "code"),
    [
        (_chat_body("", "length"), "truncated"),
        (_chat_body('{"caption": "half', "length"), "truncated"),
        (_chat_body("  "), "empty_reply"),
        ({"choices": []}, "bad_reply"),
    ],
)
def test_unusable_chat_replies_fail(http: Any, body: dict[str, Any], code: str) -> None:
    """Reasoning that ate the output limit must not count as an answer."""
    http(lambda _h, _p: _response(200, body))
    with pytest.raises(BayError) as caught:
        bay.chat_once(
            bay.registry()["hetzner"],
            [{"role": "user", "content": "x"}],
            max_tokens=10,
        )
    assert caught.value.code == code


def test_bad_vectors_are_rejected(http: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """Wrong dimensions never reach the index; the error holds no key."""
    monkeypatch.setenv("INFERENCE_EMBED_CHAIN", "hetzner")
    http(
        lambda _h, _p: _response(200, {"data": [{"index": 0, "embedding": [1.0] * 8}]})
    )
    with pytest.raises(RuntimeError) as caught:
        bay.embed_document(["a"], batch=8)
    assert "bad_vector_dim" in str(caught.value)
    assert KEY not in str(caught.value)


def test_chain_configuration_is_checked(
    http: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Gemini vectors, unknown names and keyless chains stop the start."""
    http(lambda _h, _p: pytest.fail("no call expected"))
    monkeypatch.setenv("INFERENCE_EMBED_CHAIN", "gemini")
    with pytest.raises(ValueError, match="no BGE-M3"):
        validate_embedding_configuration()
    monkeypatch.setenv("INFERENCE_EMBED_CHAIN", "nope")
    with pytest.raises(ValueError, match="unknown provider"):
        validate_embedding_configuration()
    monkeypatch.setenv("INFERENCE_EMBED_CHAIN", "hetzner")
    monkeypatch.delenv("HETZNER_INFERENCE_TOKEN")
    with pytest.raises(ValueError, match="no usable provider"):
        validate_embedding_configuration()


def test_gemini_needs_paid_confirmation(
    http: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A Gemini key alone is not enough: free-tier input may be reused."""
    http(lambda _h, _p: _response(200, _chat_body('{"caption": "ok"}')))
    monkeypatch.setenv("INFERENCE_CHAT_CHAIN", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "g")
    messages = [{"role": "user", "content": "x"}]
    assert bay.chat(messages, max_tokens=10) is None
    monkeypatch.setenv("GEMINI_PAID_KEY", "true")
    reply = bay.chat(messages, max_tokens=10)
    assert reply is not None and reply.provider == "gemini"


def test_custom_provider_needs_only_configuration(
    http: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A new OpenAI-compatible provider is one JSON entry."""
    spec = {
        "acme": {
            "base_url": "https://api.acme.test/v1",
            "key_env": "ACME_KEY",
            "embed_model": "BAAI/bge-m3",
        }
    }
    monkeypatch.setenv("INFERENCE_PROVIDERS", json.dumps(spec))
    monkeypatch.setenv("ACME_KEY", "k")
    monkeypatch.setenv("INFERENCE_EMBED_CHAIN", "acme")
    hosts = http(lambda _h, p: _response(200, _embedding_body(p, 0.5)))
    bay.embed_document(["a"], batch=8)
    assert hosts == ["api.acme.test"]


@pytest.mark.parametrize(
    "spec",
    [
        {"hetzner": {"base_url": "https://evil.test/v1"}},
        {"acme": {"base_url": "http://api.acme.test", "key_env": "K"}},
        {"acme": {"embed_model": "BAAI/bge-m3"}},
        {"acme": {"surprise": 1}},
    ],
)
def test_unsafe_custom_providers_are_refused(
    monkeypatch: pytest.MonkeyPatch, spec: dict[str, Any]
) -> None:
    """An existing key is never sent to another host; https is required."""
    monkeypatch.setenv("INFERENCE_PROVIDERS", json.dumps(spec))
    with pytest.raises(ValueError):
        bay.registry()


def test_figure_caption_uses_chain_and_is_cached(
    http: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``FIGURE_SUMMARY_LLM=bay`` captions through the chain, once per figure."""
    from rag.figure_summary import FigureLlmBudget, build_figure_summary

    span = "Štuková výzdoba s rostlinnými motivy nad hlavním vchodem domu."
    answer = json.dumps({"caption": span, "sentences": [{"text": span, "ref": 0}]})
    monkeypatch.setenv("FIGURE_SUMMARY_LLM", "bay")
    monkeypatch.setenv("INFERENCE_CHAT_CHAIN", "hetzner,novita")
    hosts = http(lambda _h, _p: _response(200, _chat_body(answer)))
    for _ in range(2):
        summary, _sentences, method, model = build_figure_summary(
            caption="Obr. 12",
            related_text_refs=[{"kind": "same_page", "score": 1.0}],
            span_texts=[span],
            ocr_text=None,
            image_sha256="ab" * 32,
            llm_budget=FigureLlmBudget(),
        )
        assert method == "llm" and "Štuková" in summary
        assert model == "hetzner:zai-org/GLM-5.3-Flash"
    assert len(hosts) == 1


@pytest.mark.parametrize(
    ("lever", "expected"), [("off", "off"), ("novita", "bay"), (None, "bay")]
)
def test_pace_switches_bay_off_but_not_to_another_backend(
    monkeypatch: pytest.MonkeyPatch, lever: str | None, expected: str
) -> None:
    """The helm decides whether captions run; the chain decides where."""
    from rag.config import resolve_figure_summary_llm

    monkeypatch.setenv("FIGURE_SUMMARY_LLM", "bay")
    monkeypatch.setattr("rag.fleet_pace.figure_override", lambda: lever)
    assert resolve_figure_summary_llm() == expected


_WORKER = """
import sys
from rag.inference_ledger import BayError, Ledger
def stop(_seconds):
    raise BayError("would_wait")
ledger, granted = Ledger(sys.argv[1]), 0
for _ in range(20):
    try:
        ledger.acquire("p", "m", rpm=int(sys.argv[2]), reserve=1.0,
                       cap=float(sys.argv[3]), sleep=stop)
        granted += 1
    except BayError as exc:
        assert exc.code in ("would_wait", "monthly_cap"), exc.code
print(granted)
"""


@pytest.mark.parametrize(("rpm", "cap", "total"), [(25, 1000, 25), (1000, 30, 30)])
def test_limits_hold_across_processes(
    tmp_path: Path, rpm: int, cap: int, total: int
) -> None:
    """Four workers asking for 80 slots share one rate window and one cap."""
    path = tmp_path / "ledger.sqlite3"
    workers = [
        subprocess.Popen(
            [sys.executable, "-c", _WORKER, str(path), str(rpm), str(cap)],
            stdout=subprocess.PIPE,
            text=True,
            cwd=Path(__file__).resolve().parents[1],
        )
        for _ in range(4)
    ]
    outputs = [worker.communicate(timeout=120)[0] for worker in workers]
    assert [worker.returncode for worker in workers] == [0] * 4
    assert sum(int(out) for out in outputs) == total


def test_unwritable_ledger_blocks_spending(tmp_path: Path) -> None:
    """Without a working counter no paid call is allowed."""
    blocker = tmp_path / "file"
    blocker.write_text("x")
    with pytest.raises(BayError, match="ledger_unavailable"):
        Ledger(blocker / "ledger.sqlite3").acquire(
            "p", "m", rpm=None, reserve=0.0, cap=None
        )


def test_status_has_no_secrets(http: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """Health shows chains and blocks, never keys."""
    http(lambda _h, _p: pytest.fail("no call expected"))
    monkeypatch.setenv("INFERENCE_EMBED_CHAIN", "hetzner,novita")
    monkeypatch.setenv("INFERENCE_CHAT_CHAIN", "gemini")
    text = json.dumps(bay.status())
    assert "no_key" in text and KEY not in text
    assert default_ledger().report() == []
