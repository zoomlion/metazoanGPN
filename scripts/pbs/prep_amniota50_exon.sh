#!/usr/bin/env bash
# Accelerated Amniota50 Exon + 4d-tree + streaming window export pipeline.
#
# Uses:
#   - mmseqs all-vs-all with --max-seqs 150 (3*N) and -e 1e-5
#   - build_orthogroups_graph.py with auto max-component (1.5*N = 75)
#   - build_exon_elements.py with FAMSA (--aligner famsa, /dev/shm scratch)
#   - build_exon_genomic_elements.py (+64 bp intronic flanks, FAMSA)
#   - build_4d_tree.py with FastTreeMP (zero prior topology, neutral DNA distances)
#   - elements_to_windows.py (streaming .npy, >11x faster than zarr/export_windows)
#
# Usage (on Eco 12.12.12.153):
#   nohup bash scripts/pbs/prep_amniota50_exon.sh > logs/amniota50_exon.log 2>&1 &
set -euo pipefail

cd /public/home/zhengjiangmin/project/GPN
export PYTHONPATH=src
export PATH="/public/home/zhengjiangmin/miniconda3/envs/of3_env/bin:$HOME/.pixi/bin:$PATH"
PY=.pixi/envs/default/bin/python
FAMSA=/public/home/zhengjiangmin/miniconda3/envs/of3_env/bin/famsa
FASTTREE=/public/home/zhengjiangmin/miniconda3/envs/of3_env/bin/FastTreeMP
MMSEQS="${MMSEQS:-mmseqs}"

C=Amniota50
WORK="data-root/work/${C}"
DATA="${WORK}/data"
PEP="${DATA}/Pep"
SPEC="configs/specs/${C}_exon64.json"
WORKERS="${WORKERS:-48}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-16}"

echo "[$(date)] START ${C} exon prep (workers=$WORKERS host=$(hostname))"
mkdir -p "$WORK/exon" "$WORK/align" "$WORK/genomic" "$WORK/tree_4d" \
  "data-root/raw/${C}_exon" "data-root/raw/${C}_exon64" logs

N_SP=$(wc -l < "$WORK/species.txt")
MAX_SEQS=$(( N_SP * 3 > 30 ? N_SP * 3 : 30 ))
echo "species: $N_SP  mmseqs max-seqs: $MAX_SEQS"

# ---- 1. mmseqs all-vs-all -> RBH orthogroups
if [ ! -s "$WORK/exon/orthogroups.tsv" ]; then
  echo "[$(date)] --- step 1: mmseqs all-vs-all -> orthogroups"
  : > "$WORK/exon/all_proteomes.fa"
  while read -r sp; do
    [ -s "$PEP/${sp}.pep" ] || continue
    awk -v sp="$sp" '/^>/{print ">" sp "|" substr($1,2); next} {print}' "$PEP/${sp}.pep" >> "$WORK/exon/all_proteomes.fa"
  done < "$WORK/species.txt"

  "$MMSEQS" createdb "$WORK/exon/all_proteomes.fa" "$WORK/exon/allDB" --threads 16
  "$MMSEQS" search "$WORK/exon/allDB" "$WORK/exon/allDB" "$WORK/exon/res" "$WORK/exon/tmp" \
    --threads "$WORKERS" -s 2 --max-seqs "$MAX_SEQS" --min-seq-id 0.4 -c 0.6 --cov-mode 1 -e 1e-5
  "$MMSEQS" convertalis "$WORK/exon/allDB" "$WORK/exon/allDB" "$WORK/exon/res" "$WORK/exon/hits.m8" \
    --format-output "query,target,pident,qcov,tcov,bits,evalue" --threads 16

  "$PY" scripts/build_orthogroups_graph.py \
    --hits "$WORK/exon/hits.m8" \
    --out "$WORK/exon/orthogroups.tsv" \
    --report "$WORK/exon/orthogroups_report.json" \
    --pep "$PEP" --species "$WORK/species.txt"
fi

# ---- 2. codon-aligned exon elements (FAMSA in /dev/shm)
if [ ! -s "data-root/raw/${C}_exon/elements_exon.fas" ]; then
  echo "[$(date)] --- step 2: codon alignment (FAMSA)"
  "$PY" scripts/build_exon_elements.py \
    --data "$DATA" --species "$WORK/species.txt" \
    --groups "$WORK/exon/orthogroups.tsv" \
    --work "$WORK/align" \
    --aligner famsa --famsa-bin "$FAMSA" \
    --tmp-dir /dev/shm/gpn_amniota50_aln \
    --out "data-root/raw/${C}_exon/elements_exon.fas" \
    --workers "$WORKERS"
  rm -rf /dev/shm/gpn_amniota50_aln
fi

# ---- 3. genomic exon elements (+64 bp intronic flanks, FAMSA)
if [ ! -s "data-root/raw/${C}_exon64/elements.fas" ]; then
  echo "[$(date)] --- step 3: genomic exon elements (+64 bp flanks)"
  cp -f "$WORK/align/genes.pkl" "$WORK/genomic/genes.pkl"
  "$PY" scripts/build_exon_genomic_elements.py \
    --data "$DATA" \
    --elements "data-root/raw/${C}_exon/elements_exon.fas" \
    --species "$WORK/species.txt" \
    --work "$WORK/genomic" \
    --workers "$WORKERS" \
    --out "data-root/raw/${C}_exon64/elements.fas"
fi

# ---- 4. 4-fold degenerate neutral tree (zero prior topology)
if [ ! -s "$WORK/tree_4d/4d_tree.nwk" ]; then
  echo "[$(date)] --- step 4: 4d neutral tree (FastTreeMP)"
  "$PY" scripts/build_4d_tree.py \
    --elements "data-root/raw/${C}_exon/elements_exon.fas" \
    --species "$WORK/species.txt" \
    --out-dir "$WORK/tree_4d" \
    --fasttree "$FASTTREE" \
    --max-sites 200000
fi

# ---- 5. write CladeSpec + phylo-dist + fast streaming windows
mkdir -p "configs/specs" "data-root/prepared-phylo-dist/${C}_exon64"
if [ ! -s "$SPEC" ]; then
  "$PY" -c "
import json
sps = [l.strip() for l in open('$WORK/species.txt') if l.strip()]
spec = {'name': '${C}_exon64', 'anchor': 'Homo_sapiens', 'species': sps, 'layout': 'packed'}
json.dump(spec, open('$SPEC', 'w'), indent=2)
"
fi
cp -f "$WORK/species.txt" "data-root/prepared-phylo-dist/${C}_exon64/species.txt"
cp -f "$WORK/tree_4d/4d_tree.nwk" "data-root/prepared-phylo-dist/${C}_exon64/4d_tree.nwk"
cp -f "$WORK/tree_4d/pairwise_4d.npy" "data-root/prepared-phylo-dist/${C}_exon64/pairwise.npy"

echo "[$(date)] --- step 5: streaming elements_to_windows"
"$PY" scripts/elements_to_windows.py \
  --elements "data-root/raw/${C}_exon64/elements.fas" \
  --spec "$SPEC" \
  --out "data-root/windows/${C}_exon64" \
  --force

echo "[$(date)] DONE ${C} exon prep"
