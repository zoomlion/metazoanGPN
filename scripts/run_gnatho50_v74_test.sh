#!/usr/bin/env bash
# Single-variable v7.4 A/B test on Gnathostomata50 (gpu1, 3x RTX 3090, eff_b=192, T=16, 16k steps, ~4.6 h).
# Matches Gnathostomata50 v7.3 (0.4770 / 0.7842, p99=30.59) identically EXCEPT:
#   --fels-weight-mode linear16 (0.25x->16x, 64x)  -->  log1p5 (0.50x->5.0x, 10x, k=5.0)
set -euo pipefail

cd /public/home/zhengjiangmin/project/GPN
mkdir -p logs checkpoints

export PYTHONPATH="src"
export OMP_NUM_THREADS=4

echo "================================================================"
echo "[$(date '+%F %T')] START Gnathostomata50 v7.4 log1p5 (gpu1 3x3090, eff_b=192, T=16, 16000 steps)"
echo "================================================================"
CUDA_VISIBLE_DEVICES=0,1,2 .venv/bin/torchrun --standalone --nproc_per_node=3 \
  -m metazoangpn.training.train_clade_axial \
  --track "exon64:data-root/windows/Gnathostomata50_exon64:0.65" \
  --track "cne64:data-root/windows/Gnathostomata50_cne64:0.35" \
  --phylo "data-root/prepared-phylo-dist/Gnathostomata50_exon64" \
  --out "checkpoints/gnathostomata50_phylo_axial_v74" \
  --clade-mode auto_phys \
  --clade-thres 0.05 \
  --clade-max-thres 0.28 \
  --clade-min-clade-frac 0.30 \
  --clade-n-levels 5 \
  --evo-ctx-version 3 \
  --fels-weight-mode log1p5 \
  --fels-log1p-k 5.0 \
  --batch 16 \
  --grad-accum 4 \
  --steps 16000 \
  --lr 2.5e-4 \
  --schedule wsd \
  --warmup 1050 \
  --val-every 3000 \
  --save-every 8000 \
  --compile \
  2>&1 | tee "logs/train_gnathostomata50_phylo_axial_v74_16k.log"
echo "[$(date '+%F %T')] DONE Gnathostomata50 v7.4 log1p5"
