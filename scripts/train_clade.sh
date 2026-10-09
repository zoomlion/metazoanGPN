#!/usr/bin/env bash
# Render a training profile for one clade and launch multi-GPU training.
#
# Usage:
#   scripts/train_clade.sh <clade> [profile-template] [extra gpn args...]
#
# Example:
#   scripts/train_clade.sh Gnathostomata
#   scripts/train_clade.sh Gnathostomata configs/profiles/star-25m-smoke.yaml.tmpl
#
# GPU list and venv come from config.local.yaml / environment (see scripts/paths.py).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

CLADE="${1:?usage: train_clade.sh <clade> [profile-template] [extra gpn args...]}"
if [[ $# -ge 2 && "$2" != -* ]]; then
  PROFILE="$2"
  shift 2
else
  PROFILE="configs/profiles/star-25m.yaml.tmpl"
  shift 1
fi

VENV="${GPN_VENV:-$ROOT/.venv}"
PY="$VENV/bin/python"
TORCHRUN="$VENV/bin/torchrun"
if [[ ! -x "$PY" || ! -x "$TORCHRUN" ]]; then
  echo "ERROR: venv not found at $VENV. Run scripts/setup_env.sh first." >&2
  exit 1
fi

GPUS="$("$PY" "$ROOT/scripts/paths.py" gpus)"
NPROC="$("$PY" "$ROOT/scripts/paths.py" nproc)"
export CUDA_VISIBLE_DEVICES="$GPUS"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

CONFIG="$("$PY" "$ROOT/scripts/render_config.py" "$PROFILE" --clade "$CLADE")"
echo "== clade=$CLADE  gpus=$GPUS  profile=$PROFILE"
echo "== rendered: $CONFIG"

exec "$TORCHRUN" --standalone --nproc-per-node="$NPROC" \
  --module gpn.cli star train "$CONFIG" "$@"
