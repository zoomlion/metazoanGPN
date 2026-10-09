#!/usr/bin/env bash
# Fast local checks: Python syntax + shell syntax. No data or GPU needed.
#
# Usage: scripts/check.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PY="${GPN_VENV:-$ROOT/.venv}/bin/python"
if [[ ! -x "$PY" ]]; then
  PY="python3"
fi

echo "== py_compile: scripts/ + benchmark/scripts/ =="
"$PY" -m py_compile scripts/*.py benchmark/scripts/*.py
echo "  ok"

echo "== bash -n: shell entry points =="
for script in scripts/*.sh run_3gpu.sh .githooks/pre-commit; do
  [ -f "$script" ] || continue
  bash -n "$script"
  echo "  ok $script"
done

echo "all checks passed"
