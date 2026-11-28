#!/usr/bin/env bash
# Run the backend (FastAPI) and frontend (Vite) together.
# Usage: ./run.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

for command in uv node npm; do
  if ! command -v "$command" >/dev/null 2>&1; then
    echo "Error: '$command' is required to run the demo." >&2
    exit 1
  fi
done

node_major="$(node -p 'Number(process.versions.node.split(".")[0])')"
if (( node_major < 18 )); then
  echo "Error: Node.js 18 or newer is required by the frontend." >&2
  exit 1
fi

if [[ ! -f "$ROOT/web/package-lock.json" ]]; then
  echo "Error: web/package-lock.json is missing; restore it before running npm ci." >&2
  exit 1
fi

if ! (cd "$ROOT/web" && npm ls --depth=0 >/dev/null 2>&1); then
  echo "Installing frontend dependencies from package-lock.json ..."
  (cd "$ROOT/web" && npm ci)
fi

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
