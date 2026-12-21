#!/usr/bin/env bash
#PBS -N gpn_amniota50_cnex
#PBS -q batch
#PBS -l nodes=1:ppn=32
#PBS -l mem=96gb
#PBS -l walltime=48:00:00
#PBS -r y
#PBS -j oe
#PBS -o /public/home/zhengjiangmin/project/GPN/logs/amniota50_cnex.log

# Build Amniota-specific mertable and run CNEX expansion for Amniota50.
#
#   qsub scripts/pbs/prep_amniota50_cnex.sh
set -euo pipefail

cd /public/home/zhengjiangmin/project/GPN
source /public/software/profile.d/compiler_gnu-7.2.0.sh 2>/dev/null || true
export PATH="/public/home/zhengjiangmin/miniconda3/bin:$PATH"

CNEX=/public/home/zhengjiangmin/Software/CNEX/cnex
MERTABLE_BIN=/public/home/zhengjiangmin/Software/CNEX/bin/mertable
SRC_CNE="${SRC_CNE:-/data01/wangkun/projects/macroevolution/all_cnes_filter_20251021/filtered_results/Amniota/element_cne.fas}"
W=data-root/work/Amniota50
MERS="$W/Amniota.mertable"
OUT="$W/cnex_out"
GENOMES="$W/data/rawGenomes"

THREADS="${THREADS:-4}"
JOBS="${JOBS:-8}"

echo "[$(date)] START Amniota50 CNEX (threads=$THREADS jobs=$JOBS host=$(hostname))"
mkdir -p "$OUT" logs

# ---- 1. Rebuild Amniota-specific mertable from Amniota's own CNE MSA
if [ ! -s "$MERS" ]; then
  echo "[$(date)] --- step 1: build Amniota.mertable from $SRC_CNE (threads=32)"
  "$MERTABLE_BIN" "$SRC_CNE" -k 13 -c 4 --min-entropy 1.2 -t 32 -o "$MERS"
  ls -lh "$MERS"
fi

# ---- 2. Build explicit genome list following species.txt order
LIST="$W/cnex_genomes.txt"
: > "$LIST"
while read -r sp; do
  [ -n "$sp" ] || continue
  f=$(ls "$GENOMES/${sp}".* 2>/dev/null | head -n 1 || true)
  [ -n "$f" ] || { echo "ERROR: missing genome for $sp in $GENOMES"; exit 1; }
  echo "$f" >> "$LIST"
done < "$W/species.txt"
echo "genomes queued: $(wc -l < "$LIST")"

echo "[$(date)] --- step 2: CNEX pipeline"
$CNEX pipeline $(cat "$LIST") \
  --mers "$MERS" \
  --type genome \
  -t "$THREADS" -j "$JOBS" \
  -o "$OUT" \
  --trim

echo "[$(date)] DONE Amniota50 CNEX"
