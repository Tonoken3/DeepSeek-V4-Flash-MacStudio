#!/bin/zsh
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$PROJECT_DIR"

PYTHON_BIN="${PYTHON_BIN:-python3.11}"
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  PYTHON_BIN="python3"
fi

if command -v uv >/dev/null 2>&1; then
  uv venv --clear --python "$PYTHON_BIN" venv
  PYTHON="venv/bin/python"
  uv pip install --python "$PYTHON" gradio httpx huggingface-hub transformers
  uv pip install --python "$PYTHON" --reinstall \
    'git+https://github.com/Blaizzy/mlx-lm@pc/add-deepseekv4flash-model'
else
  "$PYTHON_BIN" -m venv venv
  PYTHON="venv/bin/python"
  "$PYTHON" -m pip install --upgrade pip
  "$PYTHON" -m pip install gradio httpx huggingface-hub transformers
  "$PYTHON" -m pip install --force-reinstall \
    'git+https://github.com/Blaizzy/mlx-lm@pc/add-deepseekv4flash-model'
fi

curl -fsSL \
  'https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731/raw/main/encoding/encoding_dsv4.py' \
  -o encoding_dsv4.py

echo "setup complete"
