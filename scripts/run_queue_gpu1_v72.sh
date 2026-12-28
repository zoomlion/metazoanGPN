#!/usr/bin/env bash
# Sequential v7.2 upgrade queue on gpu1 (3x RTX 3090, eff_b=192 = 16x4x3, T=16):
#   1) Drosophila50 v7.2    (18,000 steps, 0.50/0.50, ~5.1 h)
#   2) Mammalia50 v7.2      (18,000 steps, 0.55/0.45, ~5.1 h)
#   3) Gnathostomata50 v7.2 (16,000 steps, 0.65/0.35, ~4.6 h)
set -euo pipefail

cd /public/home/zhengjiangmin/project/GPN
mkdir -p logs checkpoints

TORCHRUN=".venv/bin/torchrun"
export PYTHONPATH="src"
export OMP_NUM_THREADS=4

run_clade () {
  local name="$1"
  local ex_dir="$2"
  local ex_w="$3"
  local cne_dir="$4"
  local cne_w="$5"
  local phylo_dir="$6"
  local out_dir="$7"
  local steps="$8"
  local warmup="$9"
  local log_f="${10}"

  echo "================================================================"
  echo "[$(date '+%F %T')] START ${name} v7.2 (gpu1 3x3090, eff_b=192, T=16, ${steps} steps)"
  echo "================================================================"
  CUDA_VISIBLE_DEVICES=0,1,2 "$TORCHRUN" --standalone --nproc_per_node=3 \
    -m metazoangpn.training.train_clade_axial \
    --track "exon64:${ex_dir}:${ex_w}" \
    --track "cne64:${cne_dir}:${cne_w}" \
    --phylo "${phylo_dir}" \
    --out "${out_dir}" \
    --clade-mode auto_phys \
    --clade-thres 0.05 \
    --clade-max-thres 0.28 \
    --clade-min-clade-frac 0.30 \
    --clade-n-levels 5 \
    --evo-ctx-version 4 \
    --batch 16 \
    --grad-accum 4 \
    --steps "${steps}" \
    --lr 2.5e-4 \
    --schedule wsd \
    --warmup "${warmup}" \
    --val-every 3000 \
    --save-every 6000 \
    --compile \
    2>&1 | tee "${log_f}"
  echo "[$(date '+%F %T')] DONE ${name} v7.2 (${steps} steps)"
}

run_clade "Drosophila50" \
  "data-root/windows/Drosophila50_exon64" 0.50 \
  "data-root/windows/Drosophila50_cne64"  0.50 \
  "data-root/prepared-phylo-dist/Drosophila50_exon64" \
  "checkpoints/drosophila50_phylo_axial_v72" \
  18000 1200 "logs/train_drosophila50_phylo_axial_v72_18k.log"

run_clade "Mammalia50" \
  "data-root/windows/Mammalia50_exon64" 0.55 \
  "data-root/windows/Mammalia50_cne64"  0.45 \
  "data-root/prepared-phylo-dist/Mammalia50_exon64" \
  "checkpoints/mammalia50_phylo_axial_v72" \
  18000 1200 "logs/train_mammalia50_phylo_axial_v72_18k.log"

run_clade "Gnathostomata50" \
  "data-root/windows/Gnathostomata50_exon64" 0.65 \
  "data-root/windows/Gnathostomata50_cne64"  0.35 \
  "data-root/prepared-phylo-dist/Gnathostomata50_exon64" \
  "checkpoints/gnathostomata50_phylo_axial_v72" \
  16000 1050 "logs/train_gnathostomata50_phylo_axial_v72_16k.log"

echo "[$(date '+%F %T')] ALL GPU1 v7.2 QUEUE COMPLETED!"
