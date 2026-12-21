#!/usr/bin/env bash
# Launch multi-panel Axial training on the GPUs from GPN_GPUS/config.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
PY="${GPN_VENV:-$ROOT/.venv}/bin/python"
if [[ ! -x "$PY" ]]; then PY="python3"; fi
GPUS="${GPN_GPUS:-0,1,2,3}"
NPROC="${GPN_NPROC:-$(awk -F, '{print NF}' <<< "$GPUS")}"
export CUDA_VISIBLE_DEVICES="$GPUS"
exec "$PY" -m torch.distributed.run --nproc_per_node="$NPROC" --standalone \
  -m metazoangpn.training.train_multi "$@"
