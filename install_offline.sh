#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-python3}"
MANIFEST="${1:-$ROOT/models_manifest.json}"
"$PYTHON" "$ROOT/check_offline.py" --root "$ROOT" --manifest "$MANIFEST"
"$PYTHON" -m pip install --no-index --disable-pip-version-check --find-links "$ROOT/wheelhouse" -r "$ROOT/requirements.lock"
echo "Python-пакеты установлены. Ollama/OCR и модели проверьте отдельно по OFFLINE_INSTALL.md."
