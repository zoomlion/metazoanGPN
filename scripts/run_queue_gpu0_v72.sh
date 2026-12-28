#!/usr/bin/env bash
# Sequential v7.2 queue on gpu0 (4x RTX 3090, eff_b=256 = 16x4x4, T=16):
#   0) Waits cleanly for checkpoints/amniota50_phylo_axial_v72/model.pt to finish
#   1) Teleostei50 v7.2  (21,000 steps, 0.55/0.45, ~6.0 h)
#   2) Poaceae50 v7.2    (19,000 steps, 0.55/0.45, ~5.4 h, incl. Oryza_sativa)
#   3) Aphididae25 v7.2  (19,000 steps, 0.50/0.50, ~5.4 h, CpG_OE 1.21-1.99)
set -euo pipefail

cd /public/home/zhengjiangmin/project/GPN
mkdir -p logs checkpoints

TORCHRUN=".venv/bin/torchrun"
export PYTHONPATH="src"
export OMP_NUM_THREADS=4

if [ ! -s checkpoints/amniota50_phylo_axial_v72/model.pt ]; then
  echo "[$(date '+%F %T')] Waiting for Amniota50 v7.2 (checkpoints/amniota50_phylo_axial_v72/model.pt)..."
  while [ ! -s checkpoints/amniota50_phylo_axial_v72/model.pt ]; do
    sleep 30
  done
  # Brief grace wait so final teardown releases GPU memory cleanly
  sleep 20
fi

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
  echo "[$(date '+%F %T')] START ${name} v7.2 (gpu0 4x3090, eff_b=256, T=16, ${steps} steps)"
  echo "================================================================"
  CUDA_VISIBLE_DEVICES=0,1,2,3 "$TORCHRUN" --standalone --nproc_per_node=4 \
    -m metazoangpn.training.train_clade_axial \
    --track "exon160:${ex_dir}:${ex_w}" \
    --track "cne160:${cne_dir}:${cne_w}" \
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
    --save-every 7000 \
    --compile \
    2>&1 | tee "${log_f}"
  echo "[$(date '+%F %T')] DONE ${name} v7.2 (${steps} steps)"
}

run_clade "Teleostei50" \
  "data-root/windows/Teleostei50_exon160" 0.55 \
  "data-root/windows/Teleostei50_cne160"  0.45 \
  "data-root/prepared-phylo-dist/Teleostei50_exon160" \
  "checkpoints/teleostei50_phylo_axial_v72" \
  21000 1400 "logs/train_teleostei50_phylo_axial_v72_21k.log"

run_clade "Poaceae50" \
  "data-root/windows/Poaceae50_exon160" 0.55 \
  "data-root/windows/Poaceae50_cne160"  0.45 \
  "data-root/prepared-phylo-dist/Poaceae50_exon160" \
  "checkpoints/poaceae50_phylo_axial_v72" \
  19000 1250 "logs/train_poaceae50_phylo_axial_v72_19k.log"

run_clade "Aphididae25" \
  "data-root/windows/Aphididae25_exon160" 0.50 \
  "data-root/windows/Aphididae25_cne160"  0.50 \
  "data-root/prepared-phylo-dist/Aphididae25_exon160" \
  "checkpoints/aphididae25_phylo_axial_v72" \
  19000 1250 "logs/train_aphididae25_phylo_axial_v72_19k.log"

echo "[$(date '+%F %T')] ALL GPU0 v7.2 QUEUE COMPLETED!"
