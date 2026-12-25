#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

HOST="${VIDSTUDIO_HOST:-127.0.0.1}"
PORT="${VIDSTUDIO_PORT:-7860}"
MODE="prod"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dev) MODE="dev"; shift ;;
    --port) PORT="$2"; shift 2 ;;
    --host) HOST="$2"; shift 2 ;;
    *) echo "Unknown flag: $1"; exit 1 ;;
  esac
done

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false

if [[ ! -d ".venv" ]]; then
  echo "Error: .venv not found. Run setup first." >&2
  exit 1
fi

echo "============================================"
echo "  VidStudio — Local AI Film Studio"
echo "  URL: http://${HOST}:${PORT}"
echo "  Mode: ${MODE}"
echo "============================================"

if [[ "$MODE" == "dev" ]]; then
  "$ROOT_DIR/.venv/bin/uvicorn" backend.app.main:app --host "$HOST" --port "$PORT" --reload &
  API_PID=$!
  trap "kill $API_PID 2>/dev/null || true" EXIT
  cd "$ROOT_DIR/frontend" && npm run dev
else
  exec "$ROOT_DIR/.venv/bin/uvicorn" backend.app.main:app --host "$HOST" --port "$PORT"
fi
