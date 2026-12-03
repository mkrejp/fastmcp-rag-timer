#!/usr/bin/env bash
# Dual Trails + RAG Cloud Agent install. Idempotent. Live proving preferred over local stacks.
set -euo pipefail

ROOT="${AGENT_ROOT:-/agent}"
RAG_DIR=""
TRAILS_DIR=""

for cand in "$ROOT/repos/fastmcp-rag-timer" "$ROOT/repos/Fastmcp-rag-timer"; do
  if [[ -d "$cand" ]]; then RAG_DIR="$cand"; break; fi
done
for cand in "$ROOT/repos/TrailsAssemblage" "$ROOT/repos/trailsassemblage" "$ROOT/repos/Trailsassemblage"; do
  if [[ -d "$cand" ]]; then TRAILS_DIR="$cand"; break; fi
done

if ! command -v uv >/dev/null 2>&1; then
  curl -fsSL https://astral.sh/uv/install.sh | sh
fi
if [[ -x "${HOME}/.local/bin/uv" ]]; then
  sudo ln -sfn "${HOME}/.local/bin/uv" /usr/local/bin/uv
fi
if [[ -x "${HOME}/.local/bin/uvx" ]]; then
  sudo ln -sfn "${HOME}/.local/bin/uvx" /usr/local/bin/uvx
fi

if ! command -v tesseract >/dev/null 2>&1; then
  sudo apt-get update
  sudo apt-get install -y --no-install-recommends \
    tesseract-ocr tesseract-ocr-ces tesseract-ocr-eng
fi

sudo mkdir -p /data/rag /data/accnt
sudo chown -R "$(id -un):$(id -gn)" /data/rag /data/accnt || true

if [[ -n "$RAG_DIR" ]]; then
  (
    cd "$RAG_DIR"
    if [[ ! -d .venv ]]; then uv venv --python 3.12 .venv; fi
    # shellcheck disable=SC1091
    source .venv/bin/activate
    uv pip install \
      fastapi uvicorn "mcp[cli]<2" pypdf pymupdf pillow pytesseract \
      "qdrant-client>=1.12,<2" requests python-multipart itsdangerous fastembed \
      pytest pytest-mock
  )
fi

if [[ -n "$TRAILS_DIR" ]]; then
  if [[ -f "$TRAILS_DIR/.cursor/install.sh" ]]; then
    (cd "$TRAILS_DIR" && bash .cursor/install.sh)
  elif [[ -f "$TRAILS_DIR/pyproject.toml" ]]; then
    (
      cd "$TRAILS_DIR"
      if [[ -f uv.lock ]] && [[ "$(wc -c < uv.lock)" -gt 1000 ]]; then
        uv sync --group dev --frozen
      else
        uv sync --group dev
      fi
      if [[ -f frontend/package-lock.json ]] && [[ "$(wc -c < frontend/package-lock.json)" -gt 1000 ]]; then
        npm ci --prefix frontend
        npm run build --prefix frontend
      elif [[ -f frontend/package.json ]]; then
        npm install --prefix frontend
        npm run build --prefix frontend
      fi
    )
  fi
fi

mkdir -p /tmp/cursor
cat > /tmp/cursor/live-prove.env <<'ENV'
# Sourced by agents for live proving. Do not put secrets here.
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

echo "trails-rag install complete (RAG=${RAG_DIR:-missing} Trails=${TRAILS_DIR:-missing})"
