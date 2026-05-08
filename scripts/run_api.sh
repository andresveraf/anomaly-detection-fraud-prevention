#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

if [ -d .venv ]; then
  # shellcheck source=/dev/null
  source .venv/bin/activate
fi

export MLFLOW_TRACKING_URI="$(pwd)/mlruns"

exec uvicorn src.api.app:app --host 0.0.0.0 --port 8000

