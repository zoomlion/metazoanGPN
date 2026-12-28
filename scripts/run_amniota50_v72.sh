#!/usr/bin/env bash
# 4-GPU Amniota50 PhyloAxial v7.2 training:
#   - clade_mode=auto_phys (log-uniform [0.070, 0.280], multiplicity weights [0.40, 0.20, 0.20, 0.20])
#   - evo_ctx_version=4 (+3 hollow outgroup-only bounded p_slow env15/env31/hicons31 -> 18 dims)
#   - clean 2-track mix: exon160 (0.55) + cne160 (0.45) (drops noisy prom5utr/utr3)
#   - eff_b=256 (16x4x4), T=16, 22,500 steps (= 5.76M win / 92.16M target seqs, EXACT match to Amn50 v7.1!)
set -euo pipefail

cd /public/home/zhengjiangmin/project/GPN
mkdir -p logs checkpoints

TORCHRUN=".venv/bin/torchrun"
export PYTHONPATH="src"
export OMP_NUM_THREADS=4

echo "================================================================"
echo "[$(date '+%F %T')] Start Amniota50 PhyloAxial v7.2 (auto_phys+w + evo_v4_pslow + exon55/cne45, 22.5k steps, 4 GPUs)"
echo "================================================================"

CUDA_VISIBLE_DEVICES=0,1,2,3 "$TORCHRUN" --standalone --nproc_per_node=4 \
  -m metazoangpn.training.train_clade_axial \
  --track exon160:data-root/windows/Amniota50_exon160:0.55 \
  --track cne160:data-root/windows/Amniota50_cne160:0.45 \
  --phylo data-root/prepared-phylo-dist/Amniota50_exon64 \
  --out checkpoints/amniota50_phylo_axial_v72 \
  --clade-mode auto_phys \
  --clade-thres 0.05 \
  --clade-max-thres 0.28 \
  --clade-min-clade-frac 0.30 \
  --clade-n-levels 5 \
  --evo-ctx-version 4 \
  --batch 16 \
  --grad-accum 4 \
  --steps 22500 \
  --lr 2.5e-4 \
  --schedule wsd \
  --warmup 1500 \
  --val-every 3000 \
  --save-every 7500 \
  --compile \
  2>&1 | tee logs/train_amniota50_phylo_axial_v72_22k5.log

echo "[$(date '+%F %T')] DONE Amniota50 PhyloAxial v7.2 (22,500 steps)"
