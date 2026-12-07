# Agent guide — fastmcp-rag-timer

## Cursor Cloud

This environment is for **TrailsAssemblage + RAG** developers. Prefer **live proving** over large local stacks.

| Live target | URL |
| --- | --- |
| Trails app | `https://trail.animarium.ai` |
| RAG reader (ČTENÍ) | `https://art-nouveau-rag.animarium.ai` |
| RAG ingester (ZÁPIS) | `https://art-nouveau-rag-ingest.animarium.ai` |

On boot, `start` writes `/tmp/cursor/live-prove.env` and `/tmp/cursor/live-prove.status`. Source aliases with:

```bash
set -a && source /tmp/cursor/live-prove.env && set +a
```

That maps `GEO_DB_URL` → `DATABASE_URL` and `NVIDIA_NIM_APU` → `NVIDIA_NIM_API` when the documented names are empty.

### Do

- Prove changes against live `/health`, catalog reads, and MCP **read** tools.
- Use Bearer `RAG_API_TOKEN` / `MCP_READ_TOKEN` for authenticated reads; never paste secret values into chat or commits.
- Keep local RAG data under `/data/rag` only.
- Run focused pytest for the code you touch; do not treat a full local suite as the default gate.

### Don’t

- Point local Trails at production `DATABASE_URL` / `GEO_DB_URL` unless Marek explicitly asked.
- Load FastEmbed/CLIP ONNX (~GB) just to smoke-test; live reader uses Novita.
- Mutate production data during proving without an explicit request (prefer dry-run / read-only).
- Use the ingester URL for Trails catalogue search.

Sibling repository (when checked out): `/agent/repos/TrailsAssemblage` — see its `AGENTS.md` and `docs/agent-bootstrap.md`.

## Repository docs

- Architecture / connectivity: `docs/ARCHITECTURE.md`, `docs/CONNECTIVITY.md`
- Split deploy: `docs/SPLIT_DEPLOY.md`
- Agent roles: `docs/AI_AGENTS.md`
