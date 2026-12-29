#!/usr/bin/env bash
# Canonical 14h training queue on gpu1 (3x RTX 3090, eff_b=192 = 16x4x3, T=16):
# All model/loss/anti-leak/schedule hyperparameters come from train_clade_axial.py defaults
# (auto_phys, evo_ctx_v=3, linear16, anti_leak_max_pid=0.95, wsd, batch=16, grad_accum=4, val_every=3000).
#   1) Gnathostomata50 (32,000 steps = 6.14M wins, 0.65/0.35, save every 8k, ~9.0 h)
#   2) Drosophila50    (18,000 steps = 3.46M wins, 0.55/0.45, save every 6k, ~5.1 h)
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
  echo "[$(date '+%F %T')] START ${name} (gpu1 3x3090, eff_b=192, ${steps} steps, save=${save_every})"
  echo "================================================================"
  CUDA_VISIBLE_DEVICES=0,1,2 "$TORCHRUN" --standalone --nproc_per_node=3 \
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

run_clade "Gnathostomata50" \
  "exon64:data-root/windows/Gnathostomata50_exon64:0.65" \
  "cne64:data-root/windows/Gnathostomata50_cne64:0.35" \
  "data-root/prepared-phylo-dist/Gnathostomata50_exon64" \
  "checkpoints/gnathostomata50_phylo_axial_32k" \
  32000 2000 8000 "logs/train_gnathostomata50_phylo_axial_32k.log"

run_clade "Drosophila50" \
  "exon64:data-root/windows/Drosophila50_exon64:0.55" \
  "cne64:data-root/windows/Drosophila50_cne64:0.45" \
  "data-root/prepared-phylo-dist/Drosophila50_exon64" \
  "checkpoints/drosophila50_phylo_axial_18k" \
  18000 1200 6000 "logs/train_drosophila50_phylo_axial_18k.log"

echo "[$(date '+%F %T')] ALL GPU1 CORE QUEUE COMPLETED!"
