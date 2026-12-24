#!/usr/bin/env bash
#PBS -q batch
#PBS -l nodes=1:ppn=32
#PBS -l mem=128gb
#PBS -l walltime=24:00:00
#PBS -r y
#PBS -j oe

# Universal 50-species clade builder (usable for Mammalia50, Gnathostomata50, and 100 clades).
#
#   qsub -N gpn_Mammalia50 -o logs/Mammalia50_prep.log \
#     -v CLADE=Mammalia50,SRC_CNE=/data01/.../Mammalia/element_cne.fas \
#     scripts/pbs/prep_clade50.sh
#
# Expects:
#   data-root/work/<CLADE>/species.txt
#   data-root/work/<CLADE>/data/{rawGenomes,Gff,Pep}/  (symlinks to shared_species/)
set -euo pipefail

: "${CLADE:?Pass -v CLADE=<name>}"
: "${SRC_CNE:?Pass -v SRC_CNE=<path/to/element_cne.fas>}"

cd /public/home/zhengjiangmin/project/GPN
source /public/software/profile.d/compiler_gnu-7.2.0.sh 2>/dev/null || true
export PYTHONPATH=src
export PATH="/public/home/zhengjiangmin/miniconda3/envs/of3_env/bin:$HOME/.pixi/bin:$PATH"
PY=.pixi/envs/default/bin/python
FAMSA=/public/home/zhengjiangmin/miniconda3/envs/of3_env/bin/famsa
MAFFT=/public/home/zhengjiangmin/miniconda3/envs/of3_env/bin/mafft
DISTTBFAST=/public/home/zhengjiangmin/miniconda3/envs/of3_env/libexec/mafft/disttbfast
FASTTREE=/public/home/zhengjiangmin/miniconda3/envs/of3_env/bin/FastTreeMP
MCL=/public/home/zhengjiangmin/miniconda3/envs/of3_env/bin/mcl
MMSEQS="${MMSEQS:-mmseqs}"
CNEX=/public/home/zhengjiangmin/Software/CNEX/cnex
MERTABLE_BIN=/public/home/zhengjiangmin/Software/CNEX/bin/mertable

WORK="data-root/work/${CLADE}"
DATA="${WORK}/data"
PEP="${DATA}/Pep"
SHARED="data-root/shared_species"
WORKERS="${WORKERS:-32}"
MIN_CNE_SP="${MIN_CNE_SP:-12}"
MAX_CNE_GAP="${MAX_CNE_GAP:-0.85}"
MIN_QUERY_SP="${MIN_QUERY_SP:-8}"
MIN_QUERY_LEN="${MIN_QUERY_LEN:-50}"
MAX_ASSIGN="${MAX_ASSIGN:-6}"
MIN_PEP_SEQS="${MIN_PEP_SEQS:-10000}"
CLEAN_TMP="${CLEAN_TMP:-1}"
export OMP_NUM_THREADS=16

echo "[$(date)] START ${CLADE} (host=$(hostname) workers=$WORKERS SRC_CNE=$SRC_CNE)"
mkdir -p "$WORK/exon" "$WORK/align" "$WORK/genomic" "$WORK/tree_4d" "$WORK/cnex_out" \
  "data-root/raw/${CLADE}_exon" "data-root/raw/${CLADE}_exon64" "data-root/raw/${CLADE}_cne64" \
  "configs/specs" "data-root/prepared-phylo-dist/${CLADE}_exon64" "data-root/windows" \
  "$SHARED/Pep" logs

N_SP=$(wc -l < "$WORK/species.txt")
MAX_SEQS=$(( N_SP * 8 > 400 ? N_SP * 8 : 400 ))
MMSEQS_SENS="${MMSEQS_SENS:-4.0}"
echo "species: $N_SP  mmseqs max-seqs: $MAX_SEQS  s: $MMSEQS_SENS  min_cne_sp: $MIN_CNE_SP  max_cne_gap: $MAX_CNE_GAP  min_query_sp: $MIN_QUERY_SP  max_assign: $MAX_ASSIGN"

# ---- 0. Auto-check and repair any truncated .pep directly in shared_species/
echo "[$(date)] --- step 0: pep sanity gate (min=$MIN_PEP_SEQS)"
while read -r sp; do
  [ -n "$sp" ] || continue
  n=$(grep -c '^>' "$PEP/${sp}.pep" 2>/dev/null || echo 0)
  if [ "$n" -lt "$MIN_PEP_SEQS" ]; then
    echo "  REPAIR $sp.pep (was $n seqs) -> extracting from GFF + genome into $SHARED/Pep/"
    "$PY" scripts/extract_pep_from_gff.py \
      --genome "$DATA/rawGenomes/${sp}.fa.gz" \
      --gff "$DATA/Gff/${sp}.gff" \
      --out "$SHARED/Pep/${sp}.pep.rebuilt"
    mv -f "$SHARED/Pep/${sp}.pep.rebuilt" "$SHARED/Pep/${sp}.pep"
    ln -sfn "$(pwd)/$SHARED/Pep/${sp}.pep" "$PEP/${sp}.pep"
    echo "  REPAIRED $sp.pep: $(grep -c '^>' "$PEP/${sp}.pep") seqs"
  fi
done < "$WORK/species.txt"

# ---- 1. Filter query CNE MSA + rebuild clade-specific mertable + CNEX expansion
CNEX_FILTER=/public/home/zhengjiangmin/Software/CNEX/src/00.filter_msa.py
FILTERED_CNE="$WORK/msa.filtered.fa"
MERS="$WORK/${CLADE}.mertable"
if [ ! -s "$MERS" ] && [ ! -s "$WORK/cnex_out/assemble/Homo_sapiens/contigs.fa" ]; then
  if [ ! -s "$FILTERED_CNE" ]; then
    echo "[$(date)] --- step 1a-pre: filter query CNEs (uniq_sp=$MIN_QUERY_SP, min_avg_len=$MIN_QUERY_LEN)"
    "$PY" "$CNEX_FILTER" "$SRC_CNE" --min-species "$MIN_QUERY_SP" --min-avg-len "$MIN_QUERY_LEN" -o "${FILTERED_CNE}.raw"
    "$PY" - "${FILTERED_CNE}.raw" "$FILTERED_CNE" "$MIN_QUERY_SP" << 'PY'
import sys
src, dst, min_sp = sys.argv[1], sys.argv[2], int(sys.argv[3])
tot = kept = 0
buf = []
sps = set()
with open(src) as fin, open(dst, "w") as fout:
    def flush():
        global tot, kept
        if not buf:
            return
        tot += 1
        if len(sps) >= min_sp:
            fout.writelines(buf)
            fout.write("###\n")
            kept += 1
        buf.clear()
        sps.clear()
    for line in fin:
        if line.startswith("###"):
            flush()
        else:
            if line.startswith(">"):
                sps.add(line[1:].split(".", 1)[0].split("|")[0].strip())
            buf.append(line)
    flush()
print(f"unique_species>={min_sp}: kept {kept:,} / {tot:,} ({100*kept/max(1,tot):.2f}%) -> {dst}", flush=True)
PY
    rm -f "${FILTERED_CNE}.raw"
  fi
  echo "[$(date)] --- step 1a: build ${CLADE}.mertable (k=13, c=4, threads=32)"
  "$MERTABLE_BIN" "$FILTERED_CNE" -k 13 -c 4 --min-entropy 1.2 -t 32 -o "$MERS"
  ls -lh "$MERS"
fi

if [ ! -s "data-root/raw/${CLADE}_cne64/elements.fas" ]; then
  if [ ! -s "$WORK/cnex_done" ]; then
    echo "[$(date)] --- step 1b: CNEX pipeline (max-assign=$MAX_ASSIGN)"
    LIST="$WORK/cnex_genomes.txt"
    : > "$LIST"
    while read -r sp; do
      [ -n "$sp" ] || continue
      f=$(ls "$DATA/rawGenomes/${sp}".* 2>/dev/null | head -n 1 || true)
      [ -n "$f" ] || { echo "ERROR: missing genome for $sp"; exit 1; }
      echo "$f" >> "$LIST"
    done < "$WORK/species.txt"
    $CNEX pipeline $(cat "$LIST") --mers "$MERS" --max-assign "$MAX_ASSIGN" --type genome -t 4 -j 8 -o "$WORK/cnex_out" --trim
    touch "$WORK/cnex_done"
  else
    echo "[$(date)] --- step 1b: CNEX already done ($WORK/cnex_done), skipping"
  fi

  echo "[$(date)] --- step 1c: cnex_to_elements.py (lossless MSA + exact ref coords)"
  TMP_CNEX="/dev/shm/gpn_${CLADE}_cnex"
  rm -rf "$TMP_CNEX"
  REF_ARGS=()
  if grep -qx "Homo_sapiens" "$WORK/species.txt" && [ -e "$SHARED/rawGenomes/Homo_sapiens.fa.gz" ]; then
    REF_ARGS=(--ref-genome "$SHARED/rawGenomes/Homo_sapiens.fa.gz" --ref-species Homo_sapiens)
  fi
  "$PY" scripts/cnex_to_elements.py \
    --assemble "$WORK/cnex_out/assemble" \
    --species "$WORK/species.txt" \
    --out "data-root/raw/${CLADE}_cne64/elements.fas" \
    --genome-dir "$SHARED/rawGenomes" \
    --min-species "$MIN_CNE_SP" \
    --min-col-species 0 \
    --min-col-frac 0.0 \
    --max-len-ratio 2.0 \
    --min-len-ratio 0.5 \
    --min-4mer-ratio 0.25 \
    --homolog-k 11 \
    --homolog-min-shared 3 \
    --max-len 2000 \
    --workers "$WORKERS" \
    --aligner disttbfast --disttbfast-bin "$DISTTBFAST" \
    --tmp-dir "$TMP_CNEX" \
    "${REF_ARGS[@]}"
  rm -rf "$TMP_CNEX"
fi

# ---- 2. mmseqs all-vs-all + bidirectional-cov + native MCL orthogroups
if [ ! -s "$WORK/exon/orthogroups.tsv" ]; then
  echo "[$(date)] --- step 2a: mmseqs all-vs-all"
  : > "$WORK/exon/all_proteomes.fa"
  while read -r sp; do
    [ -s "$PEP/${sp}.pep" ] || continue
    awk -v sp="$sp" '/^>/{print ">" sp "|" substr($1,2); next} {print}' "$PEP/${sp}.pep" >> "$WORK/exon/all_proteomes.fa"
  done < "$WORK/species.txt"

  rm -rf "$WORK/exon/tmp" "$WORK/exon/res"* "$WORK/exon/allDB"*
  "$MMSEQS" createdb "$WORK/exon/all_proteomes.fa" "$WORK/exon/allDB" --threads 16
  "$MMSEQS" search "$WORK/exon/allDB" "$WORK/exon/allDB" "$WORK/exon/res" "$WORK/exon/tmp" \
    --threads "$WORKERS" -s "$MMSEQS_SENS" --max-seqs "$MAX_SEQS" --min-seq-id 0.35 -c 0.5 --cov-mode 1 -e 1e-5
  "$MMSEQS" convertalis "$WORK/exon/allDB" "$WORK/exon/allDB" "$WORK/exon/res" "$WORK/exon/hits.m8" \
    --format-output "query,target,pident,qcov,tcov,bits,evalue" --threads 16

  echo "[$(date)] --- step 2b: build_orthogroups_graph.py (min_cov=0.5, MCL I=1.4, paralog_ratio=1.25)"
  "$PY" scripts/build_orthogroups_graph.py \
    --hits "$WORK/exon/hits.m8" \
    --out "$WORK/exon/orthogroups.tsv" \
    --report "$WORK/exon/orthogroups_report.json" \
    --pep "$PEP" \
    --species "$WORK/species.txt" \
    --min-cov 0.5 \
    --mcl-bin "$MCL" \
    --mcl-inflation 1.4 \
    --mcl-paralog-ratio 1.25 \
    --threads 16
fi

# ---- 3. Reference-free codon-aligned exon elements (FAMSA in /dev/shm)
if [ ! -s "data-root/raw/${CLADE}_exon/elements_exon.fas" ]; then
  echo "[$(date)] --- step 3: reference-free codon alignment (FAMSA)"
  TMP_ALN="/dev/shm/gpn_${CLADE}_aln"
  rm -rf "$TMP_ALN"
  "$PY" scripts/build_exon_elements.py \
    --data "$DATA" \
    --species "$WORK/species.txt" \
    --groups "$WORK/exon/orthogroups.tsv" \
    --work "$WORK/align" \
    --aligner famsa --famsa-bin "$FAMSA" \
    --min-ident 0.30 \
    --min-cov 0.50 \
    --tmp-dir "$TMP_ALN" \
    --out "data-root/raw/${CLADE}_exon/elements_exon.fas" \
    --workers "$WORKERS"
  rm -rf "$TMP_ALN"
fi

# ---- 4. Memory-safe genomic exon elements (+64 bp intronic flanks, spawn)
if [ ! -s "data-root/raw/${CLADE}_exon64/elements.fas" ]; then
  echo "[$(date)] --- step 4: genomic exon elements (+64 bp flanks)"
  cp -f "$WORK/align/genes.pkl" "$WORK/genomic/genes.pkl"
  rm -rf /dev/shm/gpn_flank_aln*
  "$PY" scripts/build_exon_genomic_elements.py \
    --data "$DATA" \
    --elements "data-root/raw/${CLADE}_exon/elements_exon.fas" \
    --species "$WORK/species.txt" \
    --work "$WORK/genomic" \
    --workers "$WORKERS" \
    --aligner disttbfast --disttbfast-bin "$DISTTBFAST" \
    --anchor-bp 9 \
    --min-core-ident 0.50 \
    --min-core-cov 0.50 \
    --max-core-len-diff 0 \
    --flank-trim-thr 0.45 \
    --protect-proximal 14 \
    --out "data-root/raw/${CLADE}_exon64/elements.fas"
  rm -rf /dev/shm/gpn_flank_aln*
fi

# ---- 5. 4-fold degenerate neutral tree (FastTreeMP)
if [ ! -s "$WORK/tree_4d/pairwise_4d.npy" ]; then
  echo "[$(date)] --- step 5: 4d neutral tree (FastTreeMP)"
  "$PY" scripts/build_4d_tree.py \
    --elements "data-root/raw/${CLADE}_exon/elements_exon.fas" \
    --species "$WORK/species.txt" \
    --out-dir "$WORK/tree_4d" \
    --fasttree "$FASTTREE" \
    --max-sites 200000
fi

# ---- 6. Specs + phylo-dist + streaming window export (both exon64 and cne64)
echo "[$(date)] --- step 6: specs + phylo-dist + elements_to_windows"
"$PY" -c "
import json
sps = [l.strip() for l in open('$WORK/species.txt') if l.strip()]
for name in ('${CLADE}_exon64', '${CLADE}_cne64'):
    spec = {'name': name, 'anchor': 'Homo_sapiens', 'species': sps, 'layout': 'packed'}
    json.dump(spec, open(f'configs/specs/{name}.json', 'w'), indent=2)
"
cp -f "$WORK/species.txt" "data-root/prepared-phylo-dist/${CLADE}_exon64/species.txt"
cp -f "$WORK/tree_4d/4d_tree.nwk" "data-root/prepared-phylo-dist/${CLADE}_exon64/4d_tree.nwk"
cp -f "$WORK/tree_4d/pairwise_4d.npy" "data-root/prepared-phylo-dist/${CLADE}_exon64/pairwise.npy"

"$PY" scripts/elements_to_windows.py \
  --elements "data-root/raw/${CLADE}_exon64/elements.fas" \
  --spec "configs/specs/${CLADE}_exon64.json" \
  --out "data-root/windows/${CLADE}_exon64" \
  --drop-empty-cols \
  --max-gap-frac 0.85 \
  --force

"$PY" scripts/elements_to_windows.py \
  --elements "data-root/raw/${CLADE}_cne64/elements.fas" \
  --spec "configs/specs/${CLADE}_cne64.json" \
  --out "data-root/windows/${CLADE}_cne64" \
  --drop-empty-cols \
  --min-elem-len 64 \
  --max-gap-frac "$MAX_CNE_GAP" \
  --force

# ---- 7. Summary QA report + optional scratch cleanup
"$PY" - <<PY
import json
from pathlib import Path
og = json.loads(Path("$WORK/exon/orthogroups_report.json").read_text())
t4 = json.loads(Path("$WORK/tree_4d/4d_sanity.json").read_text())
ex = json.loads(Path("data-root/windows/${CLADE}_exon64/manifest.json").read_text())
cn = json.loads(Path("data-root/windows/${CLADE}_cne64/manifest.json").read_text())
qa = {
    "clade": "${CLADE}",
    "n_species": $N_SP,
    "orthogroups_kept": og.get("groups_kept"),
    "human_groups": og.get("human_groups"),
    "dropped_too_large": og.get("dropped_too_large"),
    "dist_min": t4.get("dist_min"),
    "dist_max": t4.get("dist_max"),
    "exon64": {"train_win": ex["splits"]["train"]["windows"], "mean_gap": ex["mean_gap_frac"], "mean_sp": ex["mean_species_per_col"]},
    "cne64": {"train_win": cn["splits"]["train"]["windows"], "mean_gap": cn["mean_gap_frac"], "mean_sp": cn["mean_species_per_col"]},
}
Path("$WORK/qa.json").write_text(json.dumps(qa, indent=2) + "\n")
print(json.dumps(qa, indent=2))
PY

if [ "$CLEAN_TMP" = "1" ]; then
  echo "[$(date)] --- cleanup scratch (mertable, mmseqs DB, hits.m8, genes.pkl)"
  rm -rf "$MERS" "$WORK/exon/allDB"* "$WORK/exon/res"* "$WORK/exon/tmp" "$WORK/exon/all_proteomes.fa" "$WORK/exon/hits.m8" \
         "$WORK/align/genes.pkl" "$WORK/genomic/genes.pkl"
fi

echo "[$(date)] DONE ${CLADE}"
