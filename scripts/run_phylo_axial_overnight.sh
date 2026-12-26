#!/usr/bin/env bash
# Sequential 4-GPU PhyloAxial overnight training + full benchmark pipeline:
#   Stage 1: Amniota50 PhyloAxial (4-track, 40,000 steps, 4x RTX 3090 DDP)
#   Stage 2: Amniota50 full benchmarks (multiz100way MSA+N1 + flybase_lethal 600My zero-shot MSA+N1)
#   Stage 3: Drosophila50 PhyloAxial (2-track, 30,000 steps, 4x RTX 3090 DDP)
#   Stage 4: Drosophila50 full benchmarks (flybase_lethal MSA+N1 + multiz100way 600My zero-shot MSA+N1)
set -euo pipefail

cd /public/home/zhengjiangmin/project/GPN
mkdir -p logs checkpoints benchmark/results/axial

PY=".venv/bin/python"
TORCHRUN=".venv/bin/torchrun"
export PYTHONPATH="src"
export OMP_NUM_THREADS=4

summarize_fly() {
  local pq="$1"
  local tag="$2"
  "$PY" - "$pq" "$tag" <<'PY'
import sys, numpy as np, pandas as pd
sys.path.insert(0, "benchmark/scripts")
from vep_100way_cached import ap_np, auroc_np

pq, tag = sys.argv[1], sys.argv[2]
df = pd.read_parquet(pq)
ok = np.isfinite(df["score"]) & df["label"].notna()
df = df[ok]
y = df["label"].to_numpy(dtype=np.int64)
s = -df["score"].to_numpy(dtype=np.float64)
print(f"  [FLY {tag}] ALL (n={len(y):,}, pos={int(y.sum()):,}): AP={ap_np(y, s):.4f} / AU={auroc_np(y, s):.4f}", flush=True)
if "neutral_score" in df.columns and np.isfinite(df["neutral_score"]).all():
    ns = df["neutral_score"].to_numpy(dtype=np.float64)
    for alpha in (0.5, 1.0):
        sc = -(df["score"].to_numpy(dtype=np.float64) - alpha * ns)
        print(f"    cLLR(a={alpha:.1f}): AP={ap_np(y, sc):.4f} / AU={auroc_np(y, sc):.4f}", flush=True)
if "consequence" in df.columns:
    for csq in ("missense", "splicing", "nonsense"):
        m = df["consequence"].astype(str).str.contains(csq, case=False, na=False).to_numpy()
        if m.sum() > 20 and y[m].sum() > 5:
            print(f"    {csq:10s} (n={int(m.sum()):,}, pos={int(y[m].sum()):,}): AP={ap_np(y[m], s[m]):.4f} / AU={auroc_np(y[m], s[m]):.4f}", flush=True)
PY
}

echo "================================================================"
echo "[$(date '+%F %T')] STAGE 1: Train Amniota50 PhyloAxial (40k steps, 4 GPUs)"
echo "================================================================"
CUDA_VISIBLE_DEVICES=0,1,2,3 "$TORCHRUN" --standalone --nproc_per_node=4 \
  -m metazoangpn.training.train_clade_axial \
  --track exon160:data-root/windows/Amniota50_exon160:0.54 \
  --track cne160:data-root/windows/Amniota50_cne160:0.34 \
  --track prom5utr:data-root/windows/Amniota50_prom5utr:0.06 \
  --track utr3:data-root/windows/Amniota50_utr3:0.06 \
  --phylo data-root/prepared-phylo-dist/Amniota50_exon64 \
  --out checkpoints/amniota50_phylo_axial \
  --batch 16 \
  --grad-accum 4 \
  --steps 30000 \
  --lr 2.5e-4 \
  --schedule wsd \
  --warmup 2000 \
  --val-every 3000 \
  --save-every 6000 \
  --compile \
  2>&1 | tee logs/train_amniota50_phylo_axial_40k.log

echo "================================================================"
echo "[$(date '+%F %T')] STAGE 2: Benchmark Amniota50 PhyloAxial (4 GPUs parallel)"
echo "================================================================"
"$PY" benchmark/scripts/vep_100way_cached.py \
  --model checkpoints/amniota50_phylo_axial/model.pt \
  --tag amn50_phylo_40k_100way \
  --batch 48 --compile --device cuda:0 \
  > logs/eval_amn50_phylo_40k_100way.log 2>&1 &
PID0=$!

"$PY" benchmark/scripts/vep_100way_cached.py \
  --model checkpoints/amniota50_phylo_axial/model.pt \
  --tag amn50_phylo_40k_n1 \
  --msa-drop --batch 64 --compile --device cuda:1 \
  > logs/eval_amn50_phylo_40k_n1.log 2>&1 &
PID1=$!

"$PY" benchmark/scripts/vep_exon.py \
  --model checkpoints/amniota50_phylo_axial/model.pt \
  --elements data-root/raw/Drosophila50_exon64/elements.fas \
  --index benchmark/data/scaffolds/exon64_drosophila50_index.parquet \
  --species-order data-root/prepared-phylo-dist/Drosophila50_exon64/species.txt \
  --phylo data-root/prepared-phylo-dist/Drosophila50_exon64 \
  --variants benchmark/data/raw/songlab/flybase_lethal/test.parquet \
  --query-species Drosophila_melanogaster --batch 128 --device cuda:2 \
  --out benchmark/results/axial/flybase_lethal__amn50_phylo_40k_on_fly.parquet \
  > logs/eval_amn50_phylo_40k_on_fly.log 2>&1 &
PID2=$!

"$PY" benchmark/scripts/vep_exon.py \
  --model checkpoints/amniota50_phylo_axial/model.pt \
  --elements data-root/raw/Drosophila50_exon64/elements.fas \
  --index benchmark/data/scaffolds/exon64_drosophila50_index.parquet \
  --species-order data-root/prepared-phylo-dist/Drosophila50_exon64/species.txt \
  --phylo data-root/prepared-phylo-dist/Drosophila50_exon64 \
  --variants benchmark/data/raw/songlab/flybase_lethal/test.parquet \
  --query-species Drosophila_melanogaster --msa-drop --batch 128 --device cuda:3 \
  --out benchmark/results/axial/flybase_lethal__amn50_phylo_40k_on_fly_n1.parquet \
  > logs/eval_amn50_phylo_40k_on_fly_n1.log 2>&1 &
PID3=$!

wait "$PID0" "$PID1" "$PID2" "$PID3"
echo "--- Amniota50 PhyloAxial 40k: multiz100way (MSA) ---"
tail -n 12 logs/eval_amn50_phylo_40k_100way.log
echo "--- Amniota50 PhyloAxial 40k: multiz100way (N=1) ---"
tail -n 12 logs/eval_amn50_phylo_40k_n1.log
echo "--- Amniota50 PhyloAxial 40k: flybase_lethal (600My zero-shot) ---"
summarize_fly benchmark/results/axial/flybase_lethal__amn50_phylo_40k_on_fly.parquet "amn50_phylo_40k_on_fly"
summarize_fly benchmark/results/axial/flybase_lethal__amn50_phylo_40k_on_fly_n1.parquet "amn50_phylo_40k_on_fly_n1"

echo "================================================================"
echo "[$(date '+%F %T')] STAGE 3: Train Drosophila50 PhyloAxial (30k steps, 4 GPUs)"
echo "================================================================"
CUDA_VISIBLE_DEVICES=0,1,2,3 "$TORCHRUN" --standalone --nproc_per_node=4 \
  -m metazoangpn.training.train_clade_axial \
  --track exon64:data-root/windows/Drosophila50_exon64:0.50 \
  --track cne64:data-root/windows/Drosophila50_cne64:0.50 \
  --phylo data-root/prepared-phylo-dist/Drosophila50_exon64 \
  --out checkpoints/drosophila50_phylo_axial \
  --batch 16 \
  --grad-accum 4 \
  --steps 30000 \
  --lr 2.5e-4 \
  --schedule wsd \
  --warmup 1500 \
  --val-every 3000 \
  --save-every 6000 \
  --compile \
  2>&1 | tee logs/train_drosophila50_phylo_axial_30k.log

echo "================================================================"
echo "[$(date '+%F %T')] STAGE 4: Benchmark Drosophila50 PhyloAxial (4 GPUs parallel)"
echo "================================================================"
"$PY" benchmark/scripts/vep_exon.py \
  --model checkpoints/drosophila50_phylo_axial/model.pt \
  --elements data-root/raw/Drosophila50_exon64/elements.fas \
  --index benchmark/data/scaffolds/exon64_drosophila50_index.parquet \
  --species-order data-root/prepared-phylo-dist/Drosophila50_exon64/species.txt \
  --phylo data-root/prepared-phylo-dist/Drosophila50_exon64 \
  --variants benchmark/data/raw/songlab/flybase_lethal/test.parquet \
  --query-species Drosophila_melanogaster --batch 128 --device cuda:0 \
  --out benchmark/results/axial/flybase_lethal__dros50_phylo_30k.parquet \
  > logs/eval_dros50_phylo_30k_fly.log 2>&1 &
PID0=$!

"$PY" benchmark/scripts/vep_exon.py \
  --model checkpoints/drosophila50_phylo_axial/model.pt \
  --elements data-root/raw/Drosophila50_exon64/elements.fas \
  --index benchmark/data/scaffolds/exon64_drosophila50_index.parquet \
  --species-order data-root/prepared-phylo-dist/Drosophila50_exon64/species.txt \
  --phylo data-root/prepared-phylo-dist/Drosophila50_exon64 \
  --variants benchmark/data/raw/songlab/flybase_lethal/test.parquet \
  --query-species Drosophila_melanogaster --msa-drop --batch 128 --device cuda:1 \
  --out benchmark/results/axial/flybase_lethal__dros50_phylo_30k_n1.parquet \
  > logs/eval_dros50_phylo_30k_fly_n1.log 2>&1 &
PID1=$!

"$PY" benchmark/scripts/vep_100way_cached.py \
  --model checkpoints/drosophila50_phylo_axial/model.pt \
  --tag dros50_phylo_30k_on_human100way \
  --batch 48 --compile --device cuda:2 \
  > logs/eval_dros50_phylo_30k_on_human100way.log 2>&1 &
PID2=$!

"$PY" benchmark/scripts/vep_100way_cached.py \
  --model checkpoints/drosophila50_phylo_axial/model.pt \
  --tag dros50_phylo_30k_on_human_n1 \
  --msa-drop --batch 64 --compile --device cuda:3 \
  > logs/eval_dros50_phylo_30k_on_human_n1.log 2>&1 &
PID3=$!

wait "$PID0" "$PID1" "$PID2" "$PID3"
echo "--- Drosophila50 PhyloAxial 30k: flybase_lethal (native) ---"
summarize_fly benchmark/results/axial/flybase_lethal__dros50_phylo_30k.parquet "dros50_phylo_30k"
summarize_fly benchmark/results/axial/flybase_lethal__dros50_phylo_30k_n1.parquet "dros50_phylo_30k_n1"
echo "--- Drosophila50 PhyloAxial 30k: multiz100way (600My zero-shot on human) ---"
tail -n 12 logs/eval_dros50_phylo_30k_on_human100way.log
echo "--- Drosophila50 PhyloAxial 30k: multiz100way N=1 ---"
tail -n 12 logs/eval_dros50_phylo_30k_on_human_n1.log

echo "================================================================"
echo "[$(date '+%F %T')] ALL 4 STAGES COMPLETED!"
echo "================================================================"
