#!/usr/bin/env bash
#PBS -N gpn_amn50_fin
#PBS -q batch
#PBS -l nodes=1:ppn=32
#PBS -l mem=96gb
#PBS -l walltime=12:00:00
#PBS -r y
#PBS -j oe
#PBS -o /public/home/zhengjiangmin/project/GPN/logs/amniota50_finish.log

# Finish Amniota50 steps 6-8 (exon64 elements.fas already complete):
#   6. 4-fold degenerate neutral tree (FastTreeMP)
#   7. Convert CNEX 50-sp contigs.fa -> aligned CNE elements (FAMSA in /dev/shm)
#   8. Stream both Amniota50_exon64 and Amniota50_ext64 into training windows
set -euo pipefail

cd /public/home/zhengjiangmin/project/GPN
export PYTHONPATH=src
export PATH="/public/home/zhengjiangmin/miniconda3/envs/of3_env/bin:$HOME/.pixi/bin:$PATH"
PY=.pixi/envs/default/bin/python
FAMSA=/public/home/zhengjiangmin/miniconda3/envs/of3_env/bin/famsa
FASTTREE=/public/home/zhengjiangmin/miniconda3/envs/of3_env/bin/FastTreeMP

C=Amniota50
WORK="data-root/work/${C}"
WORKERS=32
export OMP_NUM_THREADS=16

echo "[$(date)] START ${C} steps 6-8 (host=$(hostname))"
ls -lh "data-root/raw/${C}_exon/elements_exon.fas" "data-root/raw/${C}_exon64/elements.fas"

# ---- 6. 4-fold degenerate neutral tree (FastTreeMP)
if [ ! -s "$WORK/tree_4d_v2/pairwise_4d.npy" ]; then
  echo "[$(date)] --- step 6: 4d neutral tree (FastTreeMP)"
  "$PY" scripts/build_4d_tree.py \
    --elements "data-root/raw/${C}_exon/elements_exon.fas" \
    --species "$WORK/species.txt" \
    --out-dir "$WORK/tree_4d_v2" \
    --fasttree "$FASTTREE" \
    --max-sites 200000
fi

# ---- 7. Convert CNEX 50-sp contigs.fa -> aligned CNE elements
if [ ! -s "data-root/raw/${C}_ext64/elements.fas" ]; then
  echo "[$(date)] --- step 7: CNEX contigs -> aligned CNE elements (FAMSA)"
  rm -rf /dev/shm/gpn_cnex_aln
  "$PY" scripts/cnex_to_elements.py \
    --assemble "$WORK/cnex_out/assemble" \
    --species "$WORK/species.txt" \
    --out "data-root/raw/${C}_ext64/elements.fas" \
    --min-species 4 \
    --workers "$WORKERS" \
    --famsa-bin "$FAMSA" \
    --tmp-dir /dev/shm/gpn_cnex_aln
  rm -rf /dev/shm/gpn_cnex_aln
fi

# ---- 8. Write CladeSpecs + phylo-dist + stream both window stores
echo "[$(date)] --- step 8: streaming elements_to_windows (exon64 + ext64)"
mkdir -p "configs/specs" "data-root/prepared-phylo-dist/${C}_exon64" "data-root/windows"
"$PY" -c "
import json
sps = [l.strip() for l in open('$WORK/species.txt') if l.strip()]
for name in ('${C}_exon64', '${C}_ext64'):
    spec = {'name': name, 'anchor': 'Homo_sapiens', 'species': sps, 'layout': 'packed'}
    json.dump(spec, open(f'configs/specs/{name}.json', 'w'), indent=2)
"
cp -f "$WORK/species.txt" "data-root/prepared-phylo-dist/${C}_exon64/species.txt"
cp -f "$WORK/tree_4d_v2/4d_tree.nwk" "data-root/prepared-phylo-dist/${C}_exon64/4d_tree.nwk"
cp -f "$WORK/tree_4d_v2/pairwise_4d.npy" "data-root/prepared-phylo-dist/${C}_exon64/pairwise.npy"

"$PY" scripts/elements_to_windows.py \
  --elements "data-root/raw/${C}_exon64/elements.fas" \
  --spec "configs/specs/${C}_exon64.json" \
  --out "data-root/windows/${C}_exon64" \
  --force

"$PY" scripts/elements_to_windows.py \
  --elements "data-root/raw/${C}_ext64/elements.fas" \
  --spec "configs/specs/${C}_ext64.json" \
  --out "data-root/windows/${C}_ext64" \
  --force

echo "[$(date)] DONE ${C} steps 6-8"
