#!/usr/bin/env bash
# Boot helpers for Trails+RAG cloud agents. Prefer live proving over local servers.
# Does NOT bind local APIs to production PostGIS / live RAG volumes.
set -euo pipefail

mkdir -p /tmp/cursor
if [[ ! -f /tmp/cursor/live-prove.env ]]; then
  cat > /tmp/cursor/live-prove.env <<'ENV'
export TRAILS_LIVE_URL="${TRAILS_LIVE_URL:-https://trail.animarium.ai}"
export RAG_READER_URL="${RAG_READER_URL:-https://art-nouveau-rag.animarium.ai}"
export RAG_INGESTER_URL="${RAG_INGESTER_URL:-https://rag-timer-00001-production.up.railway.app}"
if [ -z "${DATABASE_URL:-}" ] && [ -n "${GEO_DB_URL:-}" ]; then
  export DATABASE_URL="$GEO_DB_URL"
fi
if [ -z "${NVIDIA_NIM_API:-}" ] && [ -n "${NVIDIA_NIM_APU:-}" ]; then
  export NVIDIA_NIM_API="$NVIDIA_NIM_APU"
fi
ENV
fi

# Refresh aliases into the helper file's evaluation log (values never printed)
set -a
# shellcheck disable=SC1091
source /tmp/cursor/live-prove.env
set +a

{
  echo "live_prove=1"
  echo "trails_live_url=${TRAILS_LIVE_URL}"
  echo "rag_reader_url=${RAG_READER_URL}"
  echo "rag_ingester_url=${RAG_INGESTER_URL}"
  echo "database_url_set=$([ -n "${DATABASE_URL:-}" ] && echo yes || echo no)"
  echo "rag_api_token_set=$([ -n "${RAG_API_TOKEN:-}" ] && echo yes || echo no)"
  echo "novita_key_set=$([ -n "${BGE_M3_NOVITA_API_KEY:-}" ] && echo yes || echo no)"
  echo "note=Most testing is live proving against TRAILS_LIVE_URL / RAG_READER_URL / RAG_INGESTER_URL."
  echo "note=Do not start local Trails with production DATABASE_URL unless Marek asked."
  echo "note=Local RAG smoke uses /data/rag only; never point at production volumes."
} > /tmp/cursor/live-prove.status

echo "Live-proving defaults ready (see /tmp/cursor/live-prove.status)."
exit 0
