#!/usr/bin/env bash
# Portable multi-GPU training launcher (wrapper over scripts/train_clade.sh).
#
# Usage:
#   ./run_3gpu.sh [clade] [profile-template] [extra gpn args...]
#
# The number of GPUs comes from config.local.yaml (`gpus`), not from this file.
# Legacy form `./run_3gpu.sh configs/<profile>.yaml` is also accepted: the first
# argument ending in .yaml/.tmpl is treated as the profile.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

CLADE="${GPN_CLADE:-Gnathostomata}"
PROFILE="${GPN_PROFILE:-configs/profiles/star-25m.yaml.tmpl}"

if [[ $# -gt 0 && ( "$1" == *.yaml || "$1" == *.tmpl ) ]]; then
  PROFILE="$1"
  shift
  if [[ $# -gt 0 && "$1" != -* ]]; then
    CLADE="$1"
    shift
  fi
elif [[ $# -gt 0 ]]; then
  CLADE="$1"
  shift
fi

exec "$ROOT/scripts/train_clade.sh" "$CLADE" "$PROFILE" "$@"
