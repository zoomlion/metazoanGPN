#!/usr/bin/env bash
# Gnathostomata50 v8 (gpu1, 3x RTX 3090, eff_b=192, T=16, 16k steps, ~4.6 h).
# Anti-shortcut grammar-first redesign targeting the 8-model syn autopsy findings:
#   1) --evo-ctx-version 5: permanently removes log_p4_feat(4) -> 11-dim evo_ctx
#   2) --full-col-blackout-prob 0.40 (8-16 bp): all N source species masked to GAP +
#      evo_ctx/z_fels/flank_agree zeroed; real outgroup fels_lrt/p_slow preserved for loss/aux
#   3) --fels-res-drop-prob 0.50: decoupled β·z_fels weaning (keeps CrossAttn + rate_post ON)
#   4) --keep-unmasked-prob 0.0: 100% [MASK] aligned with VEP inference
#   5) --msa-drop-prob 0.20 + --pslow-aux (0.5): DNA -> (p_slow, demeaned Δp_slow) on N=1/blackout
#   6) --neutral-prior-decouple (warmup 1000): stop_grad(centered neutral log_softmax) additive prior
#      -> native inference heads: selection_llr (α=1.0), +0.5*n (α=0.5), +1.0*n (α=0.0)
#   7) --fels-weight-mode log1p5 (0.5x->5.0x, k=5.0)
set -euo pipefail

cd /public/home/zhengjiangmin/project/GPN
mkdir -p logs checkpoints

export PYTHONPATH="src"
export OMP_NUM_THREADS=4

echo "================================================================"
echo "[$(date '+%F %T')] START Gnathostomata50 v8 anti-shortcut (gpu1 3x3090, eff_b=192, T=16, 16000 steps)"
echo "================================================================"
CUDA_VISIBLE_DEVICES=0,1,2 .venv/bin/torchrun --standalone --nproc_per_node=3 \
  -m metazoangpn.training.train_clade_axial \
  --track "exon64:data-root/windows/Gnathostomata50_exon64:0.65" \
  --track "cne64:data-root/windows/Gnathostomata50_cne64:0.35" \
  --phylo "data-root/prepared-phylo-dist/Gnathostomata50_exon64" \
  --out "checkpoints/gnathostomata50_phylo_axial_v8" \
  --clade-mode auto_phys \
  --clade-thres 0.05 \
  --clade-max-thres 0.28 \
  --clade-min-clade-frac 0.30 \
  --clade-n-levels 5 \
  --evo-ctx-version 5 \
  --full-col-blackout-prob 0.40 \
  --blackout-min 8 \
  --blackout-max 16 \
  --keep-unmasked-prob 0.0 \
  --fels-res-drop-prob 0.50 \
  --msa-drop-prob 0.20 \
  --evo-ctx-drop-prob 0.12 \
  --neutral-prior-decouple \
  --neutral-prior-warmup 1000 \
  --pslow-aux \
  --pslow-aux-weight 0.5 \
  --fels-weight-mode log1p5 \
  --fels-log1p-k 5.0 \
  --batch 16 \
  --grad-accum 4 \
  --steps 16000 \
  --lr 2.5e-4 \
  --schedule wsd \
  --warmup 1050 \
  --val-every 2000 \
  --save-every 6000 \
  --compile \
  2>&1 | tee "logs/train_gnathostomata50_phylo_axial_v8_16k.log"
echo "[$(date '+%F %T')] DONE Gnathostomata50 v8"
