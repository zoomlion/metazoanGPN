#!/usr/bin/env bash
# Canonical 14h training queue on gpu0 (4x RTX 3090, eff_b=256 = 16x4x4, T=16):
# All model/loss/anti-leak/schedule hyperparameters come from train_clade_axial.py defaults
# (auto_phys, evo_ctx_v=3, linear16, anti_leak_max_pid=0.95, wsd, batch=16, grad_accum=4, val_every=3000).
#   1) Amniota50  (32,000 steps = 8.19M wins, 0.60/0.40, save every 8k, ~8.8 h)
#   2) Mammalia50 (20,000 steps = 5.12M wins, 0.65/0.35, save every 5k, ~5.5 h)
set -euo pipefail

cd /public/home/zhengjiangmin/project/GPN
mkdir -p logs checkpoints

TORCHRUN=".venv/bin/torchrun"
export PYTHONPATH="src"
export OMP_NUM_THREADS=4

run_clade () {
  local name="$1"
  local ex_track="$2"
  local cne_track="$3"
  local phylo_dir="$4"
  local out_dir="$5"
  local steps="$6"
  local warmup="$7"
  local save_every="$8"
  local log_f="$9"

  echo "================================================================"
  echo "[$(date '+%F %T')] START ${name} (gpu0 4x3090, eff_b=256, ${steps} steps, save=${save_every})"
  echo "================================================================"
  CUDA_VISIBLE_DEVICES=0,1,2,3 "$TORCHRUN" --standalone --nproc_per_node=4 \
    -m metazoangpn.training.train_clade_axial \
    --track "${ex_track}" \
    --track "${cne_track}" \
    --phylo "${phylo_dir}" \
    --out "${out_dir}" \
    --steps "${steps}" \
    --warmup "${warmup}" \
    --save-every "${save_every}" \
    --compile \
    2>&1 | tee "${log_f}"
  echo "[$(date '+%F %T')] DONE ${name} (${steps} steps)"
}

run_clade "Amniota50" \
  "exon160:data-root/windows/Amniota50_exon160:0.60" \
  "cne160:data-root/windows/Amniota50_cne160:0.40" \
  "data-root/prepared-phylo-dist/Amniota50_exon64" \
  "checkpoints/amniota50_phylo_axial_32k" \
  32000 2000 8000 "logs/train_amniota50_phylo_axial_32k.log"

run_clade "Mammalia50" \
  "exon64:data-root/windows/Mammalia50_exon64:0.65" \
  "cne64:data-root/windows/Mammalia50_cne64:0.35" \
  "data-root/prepared-phylo-dist/Mammalia50_exon64" \
  "checkpoints/mammalia50_phylo_axial_20k" \
  20000 1400 5000 "logs/train_mammalia50_phylo_axial_20k.log"

echo "[$(date '+%F %T')] ALL GPU0 CORE QUEUE COMPLETED!"
