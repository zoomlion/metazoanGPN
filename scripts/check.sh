#!/usr/bin/env bash
# Fast local checks: Python syntax + CPU smoke tests. No data or GPU needed.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

PY="${GPN_VENV:-$ROOT/.pixi/envs/default}/bin/python"
if [[ ! -x "$PY" ]]; then
  PY="python3"
fi

echo "== py_compile: src/ + benchmark/scripts/ =="
"$PY" -m py_compile $(find src -name '*.py') benchmark/scripts/*.py
echo "  ok"

echo "== bash -n: shell entry points =="
for script in scripts/*.sh .githooks/pre-commit; do
  [ -f "$script" ] || continue
  bash -n "$script"
  echo "  ok $script"
done

if "$PY" -c "import pytest" 2>/dev/null; then
  echo "== pytest =="
  "$PY" -m pytest -q tests
fi

echo "all checks passed"
