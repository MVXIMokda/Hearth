#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT_DIR"

export PYTORCH_ENABLE_MPS_FALLBACK=1

# Ensure native Ollama is listening
if ! curl -sf http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then
  echo "Starting Ollama..."
  nohup /opt/homebrew/bin/ollama serve >/tmp/ollama_fitrag.log 2>&1 &
  sleep 3
fi

# Index knowledge base if vector store is empty
CHUNKS=$(.venv/bin/python -c "from backend.db.vector_store import VectorStore; print(VectorStore().count_chunks())" 2>/dev/null || echo "0")
if [ "$CHUNKS" = "0" ]; then
  echo "Indexing knowledge base..."
  .venv/bin/python scripts/index_kb.py
fi

echo "Starting Hearth on http://127.0.0.1:8000 ..."
exec .venv/bin/uvicorn backend.app:app --host 127.0.0.1 --port 8000
