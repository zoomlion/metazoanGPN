#!/usr/bin/env bash
# Build all prepared assets for one clade from its element-level CNE alignment.
#
# Reference-free layout: the alignment's ``ref`` skeleton defines the frame and
# is pruned from the stored species matrix; species come from a CladeSpec
# (``configs/specs/<clade>.json``), auto-detected on first run.
#
# Usage:
#   scripts/prepare_clade.sh <clade> [--spec PATH] [--limit N]
#                            [--tree PATH] [--tree-source timetree|treefile]
#                            [--rate SUBS_PER_SITE_PER_MYR] [--blocks N]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

CLADE="${1:?usage: prepare_clade.sh <clade> [options]}"
shift

SPEC=""
ELEMENT=""
LIMIT=""
TREE=""
TREE_SOURCE=""
RATE=""
BLOCKS=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --spec) SPEC="$2"; shift 2 ;;
    --element) ELEMENT="$2"; shift 2 ;;
    --limit) LIMIT="$2"; shift 2 ;;
    --tree) TREE="$2"; shift 2 ;;
    --tree-source) TREE_SOURCE="$2"; shift 2 ;;
    --rate) RATE="$2"; shift 2 ;;
    --blocks) BLOCKS="$2"; shift 2 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

VENV="${GPN_VENV:-$ROOT/.pixi/envs/default}"
PY="${VENV}/bin/python"
if [[ ! -x "$PY" ]]; then
  PY="python3"
  echo "WARNING: $VENV/bin/python not found; using python3" >&2
fi

DATA_ROOT="$("$PY" -m metazoangpn.config.paths data_root)"

# 1) CladeSpec: detect on first use.
if [[ -z "$SPEC" ]]; then
  SPEC="$ROOT/configs/specs/${CLADE}.json"
fi
if [[ ! -f "$SPEC" ]]; then
  echo "== [spec] detecting $CLADE (blocks=${BLOCKS:-3000})"
  DETECT_ARGS=(--blocks "${BLOCKS:-3000}" --force)
  "$PY" -m metazoangpn.data.detect_spec "$CLADE" "${DETECT_ARGS[@]}"
fi

N="$("$PY" -c "from metazoangpn.data.specs import resolve_spec; print(resolve_spec('$CLADE','$SPEC').n_species)")"
ANCHOR="$("$PY" -c "from metazoangpn.data.specs import resolve_spec; print(resolve_spec('$CLADE','$SPEC').anchor)")"

if [[ -z "$ELEMENT" ]]; then
  ELEMENT="$("$PY" -m metazoangpn.config.paths element_fas --clade "$CLADE" 2>/dev/null || true)"
fi
if [[ -z "$ELEMENT" ]]; then
  ELEMENT="$DATA_ROOT/raw/${CLADE}/element_cne.fas"
fi
if [[ ! -f "$ELEMENT" ]]; then
  echo "ERROR: element alignment not found: $ELEMENT" >&2
  exit 1
fi
if [[ ! -s "$ELEMENT" ]]; then
  echo "ERROR: element alignment is empty: $ELEMENT" >&2
  exit 1
fi

# 2) Tree selection.
if [[ -z "$TREE" ]]; then
  TREE="$("$PY" -m metazoangpn.config.paths tree --clade "$CLADE" 2>/dev/null || true)"
fi
if [[ -z "$TREE_SOURCE" ]]; then
  if [[ -n "$TREE" && -f "$TREE" ]]; then TREE_SOURCE="treefile"; else TREE_SOURCE="timetree"; fi
fi

MSA_ROOT="$DATA_ROOT/prepared-msa/$CLADE"
MSA="$MSA_ROOT/${N}.zarr"
DATASET="$DATA_ROOT/prepared-dataset/$CLADE"
PHYLO="$DATA_ROOT/prepared-phylo-dist/$CLADE"

echo "== clade=$CLADE  N_species=$N  anchor=$ANCHOR  spec=$SPEC"
echo "   element = $ELEMENT"
echo "   tree    = ${TREE:-<none>}  source=$TREE_SOURCE"
echo "   data_root = $DATA_ROOT"

LIMIT_ARGS=()
if [[ -n "$LIMIT" ]]; then LIMIT_ARGS=(--limit "$LIMIT"); fi

echo "== [1/4] element FASTA -> alignment zarr"
"$PY" -m metazoangpn.data.cne_to_zarr "$ELEMENT" "$MSA" \
  --clade "$CLADE" --spec "$SPEC" --force ${LIMIT_ARGS[@]+"${LIMIT_ARGS[@]}"}
mkdir -p "$MSA_ROOT/$N"
ln -sfn "../${N}.zarr" "$MSA_ROOT/$N/all.zarr"

echo "== [2/4] element FASTA -> interval dataset"
"$PY" -m metazoangpn.data.build_windows "$ELEMENT" "$DATASET" \
  --clade "$CLADE" --spec "$SPEC" --force ${LIMIT_ARGS[@]+"${LIMIT_ARGS[@]}"}

echo "== [3/4] phylogenetic distances ($TREE_SOURCE)"
if [[ "$TREE_SOURCE" == "treefile" ]]; then
  if [[ -z "$TREE" || ! -f "$TREE" ]]; then
    echo "ERROR: tree file not found: ${TREE:-<empty>}" >&2
    exit 1
  fi
  "$PY" -m metazoangpn.phylo.tree_to_phylo_dist "$TREE" "$PHYLO" --spec "$SPEC"
else
  RATE_ARGS=()
  if [[ -n "$RATE" ]]; then RATE_ARGS=(--rate "$RATE"); fi
  "$PY" -m metazoangpn.phylo.timetree_to_phylo_dist "$PHYLO" \
    --spec "$SPEC" ${RATE_ARGS[@]+"${RATE_ARGS[@]}"}
fi

echo "== [4/4] validate"
"$PY" -m metazoangpn.data.validate \
  --clade "$CLADE" --spec "$SPEC" \
  --msa-root "$MSA_ROOT" \
  --dataset "$DATASET" \
  --phylo-dist "$PHYLO"

echo "== prepared $CLADE at $DATA_ROOT"
