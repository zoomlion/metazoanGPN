#!/usr/bin/env bash
# Build all prepared assets for one clade from its manifest.
#
# Usage:
#   scripts/prepare_clade.sh <clade> [--element-zip PATH] [--tree PATH]
#
# Reads configs/clades/<clade>.yaml for the input alignment zip and tree, then
# runs: cne_to_zarr -> build_windows -> tree_to_phylo_dist -> validate, writing
# under ${data_root}/ (see config.local.yaml).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

CLADE="${1:?usage: prepare_clade.sh <clade> [--element-zip PATH] [--tree PATH]}"
shift

ELEMENT_ZIP=""
TREE=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --element-zip) ELEMENT_ZIP="$2"; shift 2 ;;
    --tree) TREE="$2"; shift 2 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

VENV="${GPN_VENV:-$ROOT/.venv}"
PY="${VENV}/bin/python"
if [[ ! -x "$PY" ]]; then
  PY="python3"
  echo "WARNING: $VENV/bin/python not found; using python3" >&2
fi

DATA_ROOT="$("$PY" "$ROOT/scripts/paths.py" data_root)"
THRES="$("$PY" "$ROOT/scripts/paths.py" clade_thres --clade "$CLADE")"
N="$("$PY" -c "import sys; sys.path.insert(0, '$ROOT/scripts'); from common import N_SPECIES; print(N_SPECIES)")"

if [[ -z "$ELEMENT_ZIP" ]]; then
  ELEMENT_ZIP="$("$PY" "$ROOT/scripts/paths.py" element_zip --clade "$CLADE")"
fi
if [[ -z "$TREE" ]]; then
  TREE="$("$PY" "$ROOT/scripts/paths.py" tree --clade "$CLADE")"
fi

MSA_ROOT="$DATA_ROOT/prepared-msa/$CLADE"
MSA="$MSA_ROOT/$N.zarr"
DATASET="$DATA_ROOT/prepared-dataset/$CLADE"
PHYLO="$DATA_ROOT/prepared-phylo-dist/$CLADE"

echo "== clade=$CLADE  N_species=$N  clade_thres=$THRES"
echo "   element_zip = $ELEMENT_ZIP"
echo "   tree        = $TREE"
echo "   data_root   = $DATA_ROOT"

echo "== [1/4] element FASTA -> MSA zarr"
"$PY" "$ROOT/scripts/cne_to_zarr.py" "$ELEMENT_ZIP" "$MSA" --force
mkdir -p "$MSA_ROOT/$N"
ln -sfn "../$N.zarr" "$MSA_ROOT/$N/all.zarr"

echo "== [2/4] element FASTA -> interval dataset"
"$PY" "$ROOT/scripts/build_windows.py" "$ELEMENT_ZIP" "$DATASET" --force

echo "== [3/4] tree -> phylogenetic distances"
"$PY" "$ROOT/scripts/tree_to_phylo_dist.py" "$TREE" "$PHYLO" --clade-thres "$THRES"

echo "== [4/4] validate"
"$PY" "$ROOT/scripts/validate.py" \
  --msa-root "$MSA_ROOT" \
  --dataset "$DATASET" \
  --phylo-dist "$PHYLO"

echo "== prepared $CLADE at $DATA_ROOT"
