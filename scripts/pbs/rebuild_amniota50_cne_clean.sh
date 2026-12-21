#!/usr/bin/env bash
#PBS -N gpn_amn50_cne2
#PBS -q batch
#PBS -l nodes=1:ppn=32
#PBS -l mem=64gb
#PBS -l walltime=6:00:00
#PBS -r y
#PBS -j oe
#PBS -o /public/home/zhengjiangmin/project/GPN/logs/amniota50_cne_clean.log

# Rebuild clean Amniota50 CNE dataset (removes old 79%-gap store first):
#   1. Remove bad raw/Amniota50_ext64 & windows/Amniota50_ext64
#   2. Run upgraded cnex_to_elements.py (outlier contig cap + post-MSA sparse-col trim)
#   3. Run upgraded elements_to_windows.py (drop sparse cols + max_gap_frac=0.70)
set -euo pipefail

cd /public/home/zhengjiangmin/project/GPN
export PYTHONPATH=src
export PATH="/public/home/zhengjiangmin/miniconda3/envs/of3_env/bin:$HOME/.pixi/bin:$PATH"
PY=.pixi/envs/default/bin/python
FAMSA=/public/home/zhengjiangmin/miniconda3/envs/of3_env/bin/famsa

C=Amniota50
WORK="data-root/work/${C}"

echo "[$(date)] START clean ${C} CNE rebuild (host=$(hostname))"
rm -rf "data-root/raw/${C}_ext64" "data-root/windows/${C}_ext64" /dev/shm/gpn_cnex_aln
mkdir -p "data-root/raw/${C}_ext64" "data-root/windows"

echo "[$(date)] --- step 1: cnex_to_elements.py (min_species=12, max_len_ratio=3.0, min_col=max(4,0.25*N))"
"$PY" scripts/cnex_to_elements.py \
  --assemble "$WORK/cnex_out/assemble" \
  --species "$WORK/species.txt" \
  --out "data-root/raw/${C}_ext64/elements.fas" \
  --min-species 12 \
  --min-col-species 4 \
  --min-col-frac 0.25 \
  --max-len-ratio 3.0 \
  --max-len 2000 \
  --workers 32 \
  --famsa-bin "$FAMSA" \
  --tmp-dir /dev/shm/gpn_cnex_aln
rm -rf /dev/shm/gpn_cnex_aln

echo "[$(date)] --- step 2: elements_to_windows.py (drop_sparse_cols, max_gap_frac=0.70)"
"$PY" scripts/elements_to_windows.py \
  --elements "data-root/raw/${C}_ext64/elements.fas" \
  --spec "configs/specs/${C}_ext64.json" \
  --out "data-root/windows/${C}_ext64" \
  --min-col-species 4 \
  --min-col-frac 0.25 \
  --drop-sparse-cols \
  --max-gap-frac 0.70 \
  --force

echo "[$(date)] --- manifest:"
cat "data-root/windows/${C}_ext64/manifest.json"
ls -lh "data-root/windows/${C}_ext64/"
echo "[$(date)] DONE clean ${C} CNE rebuild"
