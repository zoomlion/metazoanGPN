#!/usr/bin/env bash
#PBS -N gpn_amn50_rebuild
#PBS -q batch
#PBS -l nodes=1:ppn=32
#PBS -l mem=128gb
#PBS -l walltime=24:00:00
#PBS -r y
#PBS -j oe
#PBS -o /public/home/zhengjiangmin/project/GPN/logs/amniota50_rebuild.log

# End-to-end Amniota50 rebuild (reusing existing hits.m8 + CNEX contigs):
#   1. Regenerate full Equus_caballus.pep & Physeter_catodon.pep from GFF + genome
#   2. Incrementally search those 2 species against existing allDB & patch hits.m8
#   3. Run bidirectional-cov + native MCL build_orthogroups_graph.py
#   4. Reference-free codon-aligned exon elements (FAMSA in /dev/shm)
#   5. Memory-safe genomic exon elements (+64 bp intronic flanks, spawn workers)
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
MCL=/public/home/zhengjiangmin/miniconda3/envs/of3_env/bin/mcl
MMSEQS="${MMSEQS:-mmseqs}"

C=Amniota50
WORK="data-root/work/${C}"
DATA="${WORK}/data"
PEP="${DATA}/Pep"
WORKERS=32
export OMP_NUM_THREADS=16

echo "[$(date)] START ${C} full rebuild (host=$(hostname) workers=$WORKERS)"
mkdir -p "$WORK/exon_v2" "$WORK/align_v2" "$WORK/genomic_v2" "$WORK/tree_4d_v2" \
  "data-root/raw/${C}_exon" "data-root/raw/${C}_exon64" "data-root/raw/${C}_ext64" \
  "configs/specs" "data-root/prepared-phylo-dist/${C}_exon64" "data-root/windows"

# ---- 1. Regenerate truncated Equus_caballus & Physeter_catodon .pep files
for sp in Equus_caballus Physeter_catodon; do
  n_now=$(grep -c '^>' "$PEP/${sp}.pep" 2>/dev/null || echo 0)
  if [ "$n_now" -lt 10000 ]; then
    echo "[$(date)] --- step 1: regenerate full ${sp}.pep (was ${n_now} seqs)"
    rm -f "$PEP/${sp}.pep"
    "$PY" scripts/extract_pep_from_gff.py \
      --genome "$DATA/rawGenomes/${sp}.fa.gz" \
      --gff "$DATA/Gff/${sp}.gff" \
      --out "$PEP/${sp}.pep"
    echo "  new ${sp}.pep seqs: $(grep -c '^>' "$PEP/${sp}.pep")"
  fi
done

# Sanity check all 50 .pep files
echo "[$(date)] --- pep sanity check (min 10000 seqs):"
while read -r sp; do
  n=$(grep -c '^>' "$PEP/${sp}.pep" 2>/dev/null || echo 0)
  if [ "$n" -lt 10000 ]; then
    echo "  WARNING: $sp has only $n seqs!"
  fi
done < "$WORK/species.txt"

# ---- 2. Incrementally patch hits.m8 with the 2 rebuilt proteomes (saves 25 min!)
HITS_V2="$WORK/exon_v2/hits.m8"
if [ ! -s "$HITS_V2" ]; then
  echo "[$(date)] --- step 2: incremental mmseqs patch for Equus_caballus & Physeter_catodon"
  PATCH_FA="$WORK/exon_v2/patch2.fa"
  : > "$PATCH_FA"
  for sp in Equus_caballus Physeter_catodon; do
    awk -v sp="$sp" '/^>/{print ">" sp "|" substr($1,2); next} {print}' "$PEP/${sp}.pep" >> "$PATCH_FA"
  done
  "$MMSEQS" createdb "$PATCH_FA" "$WORK/exon_v2/patch2DB" --threads 16
  # Build 48-species clean FASTA? Faster: search patch2 -> allDB and allDB -> patch2,
  # then filter out old Equus/Physeter rows from both old hits.m8 and new hits!
  rm -rf "$WORK/exon_v2/tmp_fwd" "$WORK/exon_v2/tmp_rev" "$WORK/exon_v2/res_fwd"* "$WORK/exon_v2/res_rev"*
  "$MMSEQS" search "$WORK/exon_v2/patch2DB" "$WORK/exon/allDB" "$WORK/exon_v2/res_fwd" "$WORK/exon_v2/tmp_fwd" \
    --threads "$WORKERS" -s 2 --max-seqs 150 --min-seq-id 0.4 -c 0.6 --cov-mode 1 -e 1e-5
  "$MMSEQS" convertalis "$WORK/exon_v2/patch2DB" "$WORK/exon/allDB" "$WORK/exon_v2/res_fwd" "$WORK/exon_v2/fwd.m8" \
    --format-output "query,target,pident,qcov,tcov,bits,evalue" --threads 16

  "$MMSEQS" search "$WORK/exon/allDB" "$WORK/exon_v2/patch2DB" "$WORK/exon_v2/res_rev" "$WORK/exon_v2/tmp_rev" \
    --threads "$WORKERS" -s 2 --max-seqs 150 --min-seq-id 0.4 -c 0.6 --cov-mode 1 -e 1e-5
  "$MMSEQS" convertalis "$WORK/exon/allDB" "$WORK/exon_v2/patch2DB" "$WORK/exon_v2/res_rev" "$WORK/exon_v2/rev.m8" \
    --format-output "query,target,pident,qcov,tcov,bits,evalue" --threads 16

  "$MMSEQS" search "$WORK/exon_v2/patch2DB" "$WORK/exon_v2/patch2DB" "$WORK/exon_v2/res_self" "$WORK/exon_v2/tmp_self" \
    --threads "$WORKERS" -s 2 --max-seqs 30 --min-seq-id 0.4 -c 0.6 --cov-mode 1 -e 1e-5
  "$MMSEQS" convertalis "$WORK/exon_v2/patch2DB" "$WORK/exon_v2/patch2DB" "$WORK/exon_v2/res_self" "$WORK/exon_v2/self.m8" \
    --format-output "query,target,pident,qcov,tcov,bits,evalue" --threads 16

  echo "  filtering old hits.m8 and merging patched hits..."
  awk -F'\t' '$1 !~ /^(Equus_caballus|Physeter_catodon)\|/ && $2 !~ /^(Equus_caballus|Physeter_catodon)\|/' \
    "$WORK/exon/hits.m8" > "$HITS_V2"
  awk -F'\t' '$2 !~ /^(Equus_caballus|Physeter_catodon)\|/' "$WORK/exon_v2/fwd.m8" >> "$HITS_V2"
  awk -F'\t' '$1 !~ /^(Equus_caballus|Physeter_catodon)\|/' "$WORK/exon_v2/rev.m8" >> "$HITS_V2"
  cat "$WORK/exon_v2/self.m8" >> "$HITS_V2"
  rm -rf "$WORK/exon_v2/tmp_"* "$WORK/exon_v2/res_"*
  ls -lh "$HITS_V2"
fi

# ---- 3. Build orthogroups with bidirectional min-cov=0.5 + native MCL splitting
echo "[$(date)] --- step 3: build_orthogroups_graph.py (min_cov=0.5, MCL)"
"$PY" scripts/build_orthogroups_graph.py \
  --hits "$HITS_V2" \
  --out "$WORK/exon_v2/orthogroups.tsv" \
  --report "$WORK/exon_v2/orthogroups_report.json" \
  --pep "$PEP" \
  --species "$WORK/species.txt" \
  --min-cov 0.5 \
  --mcl-bin "$MCL" \
  --mcl-inflation 2.0 \
  --threads 16

# ---- 4. Reference-free codon-aligned exon elements (FAMSA in /dev/shm)
echo "[$(date)] --- step 4: reference-free codon alignment (FAMSA)"
rm -rf /dev/shm/gpn_amniota50_aln_v2
"$PY" scripts/build_exon_elements.py \
  --data "$DATA" \
  --species "$WORK/species.txt" \
  --groups "$WORK/exon_v2/orthogroups.tsv" \
  --work "$WORK/align_v2" \
  --aligner famsa --famsa-bin "$FAMSA" \
  --tmp-dir /dev/shm/gpn_amniota50_aln_v2 \
  --out "data-root/raw/${C}_exon/elements_exon.fas" \
  --workers "$WORKERS"
rm -rf /dev/shm/gpn_amniota50_aln_v2

# ---- 5. Memory-safe genomic exon elements (+64 bp intronic flanks, spawn workers)
echo "[$(date)] --- step 5: genomic exon elements (+64 bp flanks)"
cp -f "$WORK/align_v2/genes.pkl" "$WORK/genomic_v2/genes.pkl"
rm -rf /dev/shm/gpn_flank_aln
"$PY" scripts/build_exon_genomic_elements.py \
  --data "$DATA" \
  --elements "data-root/raw/${C}_exon/elements_exon.fas" \
  --species "$WORK/species.txt" \
  --work "$WORK/genomic_v2" \
  --workers "$WORKERS" \
  --out "data-root/raw/${C}_exon64/elements.fas"
rm -rf /dev/shm/gpn_flank_aln

# ---- 6. 4-fold degenerate neutral tree (FastTreeMP)
echo "[$(date)] --- step 6: 4d neutral tree (FastTreeMP)"
"$PY" scripts/build_4d_tree.py \
  --elements "data-root/raw/${C}_exon/elements_exon.fas" \
  --species "$WORK/species.txt" \
  --out-dir "$WORK/tree_4d_v2" \
  --fasttree "$FASTTREE" \
  --max-sites 200000

# ---- 7. Convert CNEX 50-sp contigs.fa -> aligned CNE elements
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

# ---- 8. Write CladeSpecs + phylo-dist + stream both window stores
echo "[$(date)] --- step 8: streaming elements_to_windows (exon64 + ext64)"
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

echo "[$(date)] DONE ${C} full rebuild"
