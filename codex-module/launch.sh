#!/bin/zsh
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
export MODEL_PATH="${MODEL_PATH:-$HOME/.lmstudio/models/Vontra/DeepSeek-V4-Flash-0731-MXFP4-MLX}"
export PORT="${PORT:-7777}"

cd "$PROJECT_DIR"
if [[ ! -x venv/bin/python ]]; then
  echo "Run ./setup.sh first" >&2
  exit 1
fi

exec venv/bin/python server.py
