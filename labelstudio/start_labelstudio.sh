#!/usr/bin/env bash
# Start Label Studio so it can play the WAVs from this project folder.
#   bash labelstudio/start_labelstudio.sh            (then open http://localhost:8080 in the Windows browser)
# Label Studio must be installed in its own venv (its pinned packages clash with NeMo), e.g.
#   python3 -m venv ~/venvs/labelstudio && ~/venvs/labelstudio/bin/pip install label-studio
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LS_BIN="${LS_BIN:-$HOME/venvs/labelstudio/bin/label-studio}"
command -v "$LS_BIN" >/dev/null 2>&1 || LS_BIN="$(command -v label-studio || true)"
if [ -z "$LS_BIN" ]; then
  echo "label-studio not found. Install it first:"
  echo "  python3 -m venv ~/venvs/labelstudio && ~/venvs/labelstudio/bin/pip install label-studio"
  exit 1
fi

export LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED=true
export LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT="$ROOT"   # must match labelstudio.document_root in config.yaml
echo "Document root: $ROOT"
echo "In the project: Settings > Cloud Storage > Add Source Storage > Local files"
echo "  Absolute local path: $ROOT/data/audio   (save it; no need to Sync - tasks come from the import JSON)"
exec "$LS_BIN" start --port "${PORT:-8080}" "$@"
