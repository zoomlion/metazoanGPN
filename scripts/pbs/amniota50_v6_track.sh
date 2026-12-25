#!/usr/bin/env bash
#PBS -q batch
#PBS -l nodes=1:ppn=32
#PBS -l mem=128gb
#PBS -l walltime=24:00:00
#PBS -r y
#PBS -j oe

# Parallel 4-track Amniota50 v6 data builder:
#   qsub -N amn_exon160  -o logs/amn_v6_exon160.log  -v TRACK=exon160   scripts/pbs/amniota50_v6_track.sh
#   qsub -N amn_genereg  -o logs/amn_v6_genereg.log  -v TRACK=genereg   scripts/pbs/amniota50_v6_track.sh
#   qsub -N amn_cne160   -o logs/amn_v6_cne160.log   -v TRACK=cne160    scripts/pbs/amniota50_v6_track.sh
#   qsub -N amn_theria160 -o logs/amn_v6_theria160.log -v TRACK=theria160 scripts/pbs/amniota50_v6_track.sh
set -euo pipefail

: "${TRACK:?Pass -v TRACK=exon160|genereg|cne160|theria160}"

cd /public/home/zhengjiangmin/project/GPN
source /public/software/profile.d/compiler_gnu-7.2.0.sh 2>/dev/null || true
export PYTHONPATH=src:scripts
export PATH="/public/home/zhengjiangmin/miniconda3/envs/of3_env/bin:$HOME/.pixi/bin:$PATH"
PY=.pixi/envs/default/bin/python
DISTTBFAST=/public/home/zhengjiangmin/miniconda3/envs/of3_env/libexec/mafft/disttbfast
CNEX=/public/home/zhengjiangmin/Software/CNEX/cnex
MERTABLE_BIN=/public/home/zhengjiangmin/Software/CNEX/bin/mertable

CLADE=Amniota50
WORK="data-root/work/${CLADE}"
DATA="${WORK}/data"
SHARED="data-root/shared_species"
WORKERS=32
mkdir -p logs configs/specs data-root/windows

make_spec() {
  local name="$1"
  "$PY" -c "
import json
sps = [l.strip() for l in open('$WORK/species.txt') if l.strip()]
spec = {'name': '$name', 'anchor': 'Homo_sapiens', 'species': sps, 'layout': 'packed'}
json.dump(spec, open('configs/specs/${name}.json', 'w'), indent=2)
"
}

echo "[$(date)] START Amniota50 v6 TRACK=$TRACK on $(hostname)"

case "$TRACK" in
  exon160)
    TWORK="$WORK/v6_exon160"
    mkdir -p "$TWORK" "data-root/raw/Amniota50_exon160"
    "$PY" scripts/build_exon_genomic_elements.py \
      --data "$DATA" \
      --elements "data-root/raw/Amniota50_exon/elements_exon.fas" \
      --species "$WORK/species.txt" \
      --work "$TWORK" \
      --workers "$WORKERS" \
      --extend 160 \
      --aligner disttbfast --disttbfast-bin "$DISTTBFAST" \
      --anchor-bp 9 \
      --min-core-ident 0.50 \
      --min-core-cov 0.50 \
      --max-core-len-diff 0 \
      --flank-trim-thr 0.45 \
      --protect-proximal 14 \
      --realign-trimmed \
      --out "data-root/raw/Amniota50_exon160/elements.fas"
    make_spec Amniota50_exon160
    "$PY" scripts/elements_to_windows.py \
      --elements "data-root/raw/Amniota50_exon160/elements.fas" \
      --spec "configs/specs/Amniota50_exon160.json" \
      --out "data-root/windows/Amniota50_exon160" \
      --drop-empty-cols \
      --max-gap-frac 0.85 \
      --force
    rm -f "$TWORK/genes.pkl"
    ;;

  genereg)
    TWORK="$WORK/v6_genereg"
    mkdir -p "$TWORK" "data-root/raw/Amniota50_prom5utr" "data-root/raw/Amniota50_utr3"
    "$PY" scripts/build_gene_regulatory_elements.py \
      --data "$DATA" \
      --elements "data-root/raw/Amniota50_exon/elements_exon.fas" \
      --species "$WORK/species.txt" \
      --work "$TWORK" \
      --out-prom "data-root/raw/Amniota50_prom5utr/elements.fas" \
      --out-utr3 "data-root/raw/Amniota50_utr3/elements.fas" \
      --up-atg 256 \
      --down-stop 320 \
      --core-bp 64 \
      --tss-up 256 \
      --tss-down 96 \
      --min-utr5-span 256 \
      --min-species 8 \
      --min-tss-species 8 \
      --anchor-bp 12 \
      --flank-trim-thr 0.45 \
      --protect-proximal 16 \
      --max-len-ratio 2.0 \
      --min-4mer-ratio 0.25 \
      --aligner disttbfast --disttbfast-bin "$DISTTBFAST" \
      --workers "$WORKERS"
    make_spec Amniota50_prom5utr
    make_spec Amniota50_utr3
    "$PY" scripts/elements_to_windows.py \
      --elements "data-root/raw/Amniota50_prom5utr/elements.fas" \
      --spec "configs/specs/Amniota50_prom5utr.json" \
      --out "data-root/windows/Amniota50_prom5utr" \
      --drop-empty-cols \
      --min-elem-len 64 \
      --max-gap-frac 0.85 \
      --force
    "$PY" scripts/elements_to_windows.py \
      --elements "data-root/raw/Amniota50_utr3/elements.fas" \
      --spec "configs/specs/Amniota50_utr3.json" \
      --out "data-root/windows/Amniota50_utr3" \
      --drop-empty-cols \
      --min-elem-len 64 \
      --max-gap-frac 0.85 \
      --force
    rm -f "$TWORK/genes.pkl"
    ;;

  cne160)
    mkdir -p "data-root/raw/Amniota50_cne160"
    "$PY" scripts/expand_cne_flanks.py \
      --elements "data-root/raw/Amniota50_cne64/elements.fas" \
      --genome-dir "$SHARED/rawGenomes" \
      --out "data-root/raw/Amniota50_cne160/elements.fas" \
      --extend 160 \
      --anchor-bp 9 \
      --flank-trim-thr 0.45 \
      --protect-proximal 14 \
      --max-flank-ratio 2.0 \
      --aligner disttbfast --disttbfast-bin "$DISTTBFAST" \
      --workers "$WORKERS"
    make_spec Amniota50_cne160
    "$PY" scripts/elements_to_windows.py \
      --elements "data-root/raw/Amniota50_cne160/elements.fas" \
      --spec "configs/specs/Amniota50_cne160.json" \
      --out "data-root/windows/Amniota50_cne160" \
      --drop-empty-cols \
      --min-elem-len 64 \
      --max-gap-frac 0.85 \
      --force
    ;;

  theria160)
    TWORK="$WORK/v6_theria160"
    mkdir -p "$TWORK/cnex_out" "data-root/raw/Amniota50_theria160"
    QFA="$TWORK/theria.uniq16.fa"
    MERS="$TWORK/theria16.mertable"
    if [ ! -s "$QFA" ]; then
      "$PY" - "data-root/work/Theria/msa.filtered.fa" "$QFA" 16 << 'PY'
import sys
src, dst, min_sp = sys.argv[1], sys.argv[2], int(sys.argv[3])
tot = kept = 0
buf = []; sps = set()
with open(src) as fin, open(dst, "w") as fout:
    def flush():
        global tot, kept
        if not buf: return
        tot += 1
        if len(sps) >= min_sp:
            fout.writelines(buf); fout.write("###\n"); kept += 1
        buf.clear(); sps.clear()
    for line in fin:
        if line.startswith("###"): flush()
        else:
            if line.startswith(">"):
                sp = line[1:].split(".", 1)[0].strip()
                if sp != "ref": sps.add(sp)
            buf.append(line)
    flush()
print(f"Theria uniq_sp>={min_sp}: kept {kept:,}/{tot:,}", flush=True)
PY
    fi
    if [ ! -s "$MERS" ] && [ ! -s "$TWORK/cnex_done" ]; then
      "$MERTABLE_BIN" "$QFA" -k 13 -c 4 --min-entropy 1.2 -t 32 -o "$MERS"
    fi
    if [ ! -s "$TWORK/cnex_done" ]; then
      LIST="$TWORK/cnex_genomes.txt"
      : > "$LIST"
      while read -r sp; do
        [ -n "$sp" ] || continue
        f=$(ls "$DATA/rawGenomes/${sp}".* 2>/dev/null | head -n 1 || true)
        [ -n "$f" ] || { echo "ERROR: missing genome $sp"; exit 1; }
        echo "$f" >> "$LIST"
      done < "$WORK/species.txt"
      $CNEX pipeline $(cat "$LIST") --mers "$MERS" --max-assign 6 --type genome -t 4 -j 8 -o "$TWORK/cnex_out" --trim
      touch "$TWORK/cnex_done"
    fi
    TMP_CNEX="/dev/shm/gpn_amn_theria_cnex"
    rm -rf "$TMP_CNEX"
    "$PY" scripts/cnex_to_elements.py \
      --assemble "$TWORK/cnex_out/assemble" \
      --species "$WORK/species.txt" \
      --out "$TWORK/theria_core_all.fas" \
      --genome-dir "$SHARED/rawGenomes" \
      --ref-genome "$SHARED/rawGenomes/Homo_sapiens.fa.gz" \
      --ref-species Homo_sapiens \
      --min-species 10 \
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
      --tmp-dir "$TMP_CNEX"
    rm -rf "$TMP_CNEX"

    # Keep genuine mammal/therian-specific CNEs (<4 sauropsids) to avoid duplicating deep Amniota50 CNEs.
    "$PY" - "$TWORK/theria_core_all.fas" "$TWORK/theria_core_mamonly.fas" << 'PY'
import sys
src, dst = sys.argv[1], sys.argv[2]
SAUROPSIDS = {
    "Gallus_gallus", "Aythya_fuligula", "Apus_apus", "Falco_peregrinus",
    "Melopsittacus_undulatus", "Apteryx_rowi", "Podocnemis_expansa",
    "Pelodiscus_sinensis", "Chelonia_mydas", "Gopherus_evgoodei",
    "Gekko_japonicus", "Eublepharis_macularius", "Lacerta_agilis",
    "Shinisaurus_crocodilurus", "Anolis_carolinensis", "Varanus_komodoensis",
    "Python_bivittatus",
}
tot = kept = 0
buf = []; n_saur = 0
with open(src) as fin, open(dst, "w") as fout:
    def flush():
        global tot, kept, n_saur
        if not buf: return
        tot += 1
        if n_saur < 4:
            fout.write("###\n"); fout.writelines(buf); kept += 1
        buf.clear(); n_saur = 0
    for line in fin:
        if line.startswith("###"): flush()
        else:
            if line.startswith(">"):
                sp = line[1:].split(".", 1)[0].strip()
                if sp in SAUROPSIDS: n_saur += 1
            buf.append(line)
    flush()
print(f"Theria mammal-specific (<4 sauropsids): kept {kept:,}/{tot:,}", flush=True)
PY

    "$PY" scripts/expand_cne_flanks.py \
      --elements "$TWORK/theria_core_mamonly.fas" \
      --genome-dir "$SHARED/rawGenomes" \
      --out "data-root/raw/Amniota50_theria160/elements.fas" \
      --extend 160 \
      --anchor-bp 9 \
      --flank-trim-thr 0.45 \
      --protect-proximal 14 \
      --max-flank-ratio 2.0 \
      --aligner disttbfast --disttbfast-bin "$DISTTBFAST" \
      --workers "$WORKERS"

    make_spec Amniota50_theria160
    "$PY" scripts/elements_to_windows.py \
      --elements "data-root/raw/Amniota50_theria160/elements.fas" \
      --spec "configs/specs/Amniota50_theria160.json" \
      --out "data-root/windows/Amniota50_theria160" \
      --drop-empty-cols \
      --min-elem-len 64 \
      --max-gap-frac 0.85 \
      --force
    rm -rf "$MERS" "$QFA" "$TWORK/theria_core_all.fas" "$TWORK/theria_core_mamonly.fas"
    ;;

  *)
    echo "Unknown TRACK=$TRACK"
    exit 1
    ;;
esac

echo "[$(date)] DONE Amniota50 v6 TRACK=$TRACK"
