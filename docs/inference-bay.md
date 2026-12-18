# InferenceBay: inference providers for the ingester

InferenceBay (`rag/inference_bay.py`) lets the ingester use several inference providers through one interface, with failover, shared rate limits and spend caps. It is **off until a chain is set**; without one the ingester behaves as before. The reader (query embeddings, rerank) never uses it.

**Status:** proposed. The live probe passed on 2026-12-18 for `novita` and `hetzner` (embeddings and captions; lowest cosine 0.9999 on six Czech and German sentences). No book has been loaded through it yet. It extends the split in [inference roles](./adr/inference-roles.md), so it needs Marek's decision before a chain is set in production.

## Which provider can do what

| Provider | Ingest embeddings (BGE-M3) | Captions (chat) | Key | Price per 1M tokens (in / out) |
| --- | --- | --- | --- | --- |
| `hetzner` | `BAAI/bge-m3`, EUR 0.01 | `zai-org/GLM-5.3-Flash` | `HETZNER_INFERENCE_TOKEN` | EUR 0.10 / 0.40 |
| `novita` | `baai/bge-m3`, USD 0.01 | `zai-org/glm-5.3-flash` | `BGE_M3_NOVITA_API_KEY`, `NOVITA_API_KEY` | USD 0.15 / 0.50 |
| `gemini` | **no**: a different vector space | `gemini-3.1-flash-lite` | `GEMINI_API_KEY` and `GEMINI_PAID_KEY=true` | USD 0.25 / 1.50 |
| `openrouter` | no | `z-ai/glm-4.6` through Novita | `OPENROUTER_API_KEY` | not recorded |
| `nim` | no | set `NVIDIA_NIM_MODEL` | `NVIDIA_NIM_API` | not recorded |
| `fastembed` | local `BAAI/bge-m3` | no | none | free, about 4 GB RAM |

Prices were read on 2026-12-18 without VAT. Rerank stays with Novita or the private BGE service: Hetzner has no reranker. Page OCR is a job for `novitaworker` or `hetznerworker`, not for this module.

## Configuration

| Variable | Example | Meaning |
| --- | --- | --- |
| `INFERENCE_EMBED_CHAIN` | `hetzner,novita` | Ingest embedding providers, in order. Replaces `EMBEDDING_PROVIDER_INGEST` while set |
| `INFERENCE_CHAT_CHAIN` | `hetzner,novita,gemini` | Caption providers, in order. Also needs `FIGURE_SUMMARY_LLM=bay` |
| `INFERENCE_<ID>_MONTHLY_CAP` | `INFERENCE_HETZNER_MONTHLY_CAP=20` | Local monthly cap in the provider's currency. Default 10 for `hetzner` and `gemini`, none for the others |
| `INFERENCE_<ID>_RPM` | `INFERENCE_HETZNER_RPM=45` | Requests per minute and model. Default 90 for `hetzner` (its limit is 100) |
| `INFERENCE_<ID>_CHAT_MODEL` | `INFERENCE_HETZNER_CHAT_MODEL=zai-org/GLM-5.3` | Another chat model. With a cap, the model needs a known price |
| `INFERENCE_PROVIDERS` | see below | Add a provider, or change one |

A new OpenAI-compatible provider needs no code:

```json
{"acme": {"base_url": "https://api.acme.example/v1", "key_env": "ACME_API_KEY",
          "embed_model": "BAAI/bge-m3", "rpm": 60, "monthly_cap": 10,
          "prices": {"BAAI/bge-m3": [0.01, 0]}}}
```

A provider with another wire format or another embedding model does need code; another embedding model also needs a new, fully re-embedded index.

## Behaviour under load

- **Shared by all ingest workers.** Rate windows, spend and cooldowns are in `{RAG_DATA_ROOT}/inference/ledger.sqlite3`, so parallel worker processes cannot exceed a limit together. It covers one data volume: give a second ingester host its own provider token.
- **One document, one provider.** If a provider fails midway, the next one embeds the whole document again. Vectors from two providers are never mixed in a document. Figure vectors are a separate step and may come from the next provider.
- **Failures.** 429 and 5xx are retried with `Retry-After` or backoff. A rejected key pauses that provider for 10 minutes, a reached provider cap for an hour, an outage for a minute, for every worker. If the whole embedding chain fails, the ingest fails and can be repeated; captions fall back to extractive text.
- **Spend is reserved before each call** and corrected from the reported usage. A timeout stays counted, because it may have been billed. If the ledger cannot be written, paid calls stop.
- **Fleet pace still decides whether captions run.** With `FIGURE_SUMMARY_LLM=bay`, a pace whose `figure` lever is `off` stops them. Today only `FULL` switches the lever on.

## Planning a load of hundreds of books

```bash
python scripts/inference-bay.py plan --books 300 --pages 250 --figures 40
```

With the default assumptions (900 tokens a page, 2 parallel ingests, 8 s a caption) this gives about 67.5M embedding tokens and 12,000 captions:

| Provider | Embeddings | Captions | Caption time |
| --- | --- | --- | --- |
| `hetzner` | EUR 0.68 | EUR 5.64 | 13 h |
| `novita` | USD 0.68 | USD 7.50 | 13 h |
| `gemini` | not possible | USD 18.90 (over the default cap) | 13 h |

These are estimates. Measure one real book and pass its values (`--page-tokens`, `--caption-in`, `--caption-out`, `--chat-seconds`). Caption time depends on parallel ingests and not on the API limit: captions in one book run one after another.

## Before the first live use

1. Create the Hetzner token with its own cap, and set `HETZNER_INFERENCE_TOKEN` on the ingester only.
2. Run `python scripts/inference-bay.py probe --providers novita,hetzner`. It makes a few tiny paid calls, and fails if the BGE-M3 vectors differ (cosine below 0.99). **Do not set the embedding chain if it fails**: the reader searches with Novita vectors.
3. Set the chain, load one book, and run `scripts/golden_recall_smoke.py`.
4. Watch `python scripts/inference-bay.py usage` and `inference_bay` in `GET /health`.

To go back, remove the chain variable. Nothing has to be re-indexed if step 2 passed.
