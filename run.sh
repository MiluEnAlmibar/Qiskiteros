#!/usr/bin/env bash
# Run the backend (FastAPI) and frontend (Vite) together.
# Usage: ./run.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

cleanup() {
  trap - INT TERM EXIT
  kill 0 2>/dev/null || true
}
trap cleanup INT TERM EXIT

echo "Starting backend on http://127.0.0.1:8000 ..."
(cd "$ROOT/backend" && exec uv run uvicorn app.main:app --host 127.0.0.1 --port 8000) &

echo "Starting frontend on http://localhost:5173 ..."
(cd "$ROOT/web" && exec npm run dev) &

wait
