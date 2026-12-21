#!/usr/bin/env bash
# Evaluate one checkpoint on every benchmark and tag the outputs with $2.
#
#   bash benchmark/scripts/eval_checkpoint.sh outputs/axial-mix64-full-80k/checkpoint-40000.pt full40k
#
# Results land in benchmark/results/axial as <benchmark>__<tag>.parquet / .json,
# which summarize_results.py picks up automatically.
set -euo pipefail

MODEL=${1:?usage: eval_checkpoint.sh <model.pt> <tag>}
TAG=${2:?usage: eval_checkpoint.sh <model.pt> <tag>}

cd "$(dirname "$0")/../.."
PY=${PY:-.venv/bin/python}
R=benchmark/results/axial
PH=data-root/prepared-phylo-dist/Amniota_ext64_new
SP_EXON=data-root/prepared-phylo-dist/Amniota_exon64/species.txt
PH_EXON=data-root/prepared-phylo-dist/Amniota_exon64
VEPS=benchmark/data/processed/Gnathostomata/vep_inputs

echo "[$(date +%H:%M:%S)] $TAG gnomAD (in-CNE + holdout subset)"
PYTHONPATH=src "$PY" -u -m metazoangpn.evaluation.vep \
  --model "$MODEL" --phylo "$PH" --elements data-root/raw/Amniota_genome \
  --variants "$VEPS/gnomad_balanced.parquet" --species-order "$PH/species.txt" \
  --query-species Homo_sapiens --out "$R/gnomad_balanced__${TAG}.parquet" | tail -1

PYTHONPATH=src "$PY" -u -m metazoangpn.evaluation.vep \
  --model "$MODEL" --phylo "$PH" --elements data-root/raw/Amniota_genome \
  --variants "$VEPS/gnomad_holdout.parquet" --species-order "$PH/species.txt" \
  --query-species Homo_sapiens --out "$R/gnomad_holdout__${TAG}.parquet" | tail -1

echo "[$(date +%H:%M:%S)] $TAG coding VEP"
for ds in clinvar_vs_benign cosmic ukb_finemapped_coding; do
  PYTHONPATH=src "$PY" -u benchmark/scripts/vep_exon.py \
    --model "$MODEL" \
    --elements data-root/raw/Amniota_exon64/elements.fas \
    --index benchmark/data/scaffolds/exon64_index.parquet \
    --species-order "$SP_EXON" --phylo "$PH_EXON" \
    --variants "benchmark/data/curated/$ds/variants.parquet" \
    --batch 64 --out "$R/${ds}__${TAG}.parquet" | tail -1
done

echo "[$(date +%H:%M:%S)] $TAG splice sensitivity"
PYTHONPATH=src "$PY" -u scripts/splice_sensitivity.py \
  --elements data-root/raw/Amniota_exon64/elements.fas \
  --model "$MODEL" --phylo "$PH_EXON" --species-order "$SP_EXON" \
  --query-species Homo_sapiens --limit 200000 --stride 60 --n-random 4 \
  --holdout-chroms chr19,chr20,chr21,chr22,chrX --batch 32 \
  --out "$R/splice_axial-${TAG}.json" | grep auc_canonical

echo "[$(date +%H:%M:%S)] $TAG exon Jacobian (one donor window)"
PYTHONPATH=src "$PY" -u scripts/exon_dependency.py \
  --model "$MODEL" \
  --elements data-root/raw/Amniota_exon64/elements.fas \
  --species-order "$SP_EXON" --phylo "$PH_EXON" \
  --anchor donor --n-elements 1 --stride 200 \
  --holdout-chroms chr19,chr20,chr21,chr22,chrX \
  --batch-size 128 --band 12 --dtype bf16 \
  --out-dir "benchmark/results/axial/exon_dep_${TAG}" | grep -E "s for|mean_offdiag"

echo "[$(date +%H:%M:%S)] $TAG done"
