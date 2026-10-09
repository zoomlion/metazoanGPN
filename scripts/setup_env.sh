#!/usr/bin/env bash
# Create the project virtual environment and install dependencies.
#
# Rebuild this on every machine; the venv is not relocatable and is never
# committed. Override the target with GPN_VENV=/path/to/venv.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

VENV="${GPN_VENV:-$ROOT/.venv}"
PYTHON_BIN="${PYTHON:-python3}"

if [[ ! -d "$VENV" ]]; then
  echo "== creating venv at $VENV ($($PYTHON_BIN --version))"
  "$PYTHON_BIN" -m venv "$VENV"
fi

echo "== upgrading pip"
"$VENV/bin/python" -m pip install --upgrade pip

echo "== installing runtime + training dependencies (requirements.lock)"
"$VENV/bin/python" -m pip install -r "$ROOT/requirements.lock"

echo "== installing gpn (editable) from repo/ submodule"
if [[ ! -f "$ROOT/repo/pyproject.toml" ]]; then
  echo "ERROR: repo/ submodule is not initialized. Run:" >&2
  echo "  git submodule update --init --recursive" >&2
  exit 1
fi
"$VENV/bin/python" -m pip install -e "$ROOT/repo"

echo
echo "== done: $VENV"
echo 'verify:'
echo "  $VENV/bin/python -c \"import torch, gpn; print(torch.__version__, torch.cuda.is_available())\""
