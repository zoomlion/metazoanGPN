#!/usr/bin/env bash
# Run CNEX expansion for Amniota50 using the Amniota-specific mertable.
#
# Usage (on Eco 12.12.12.153):
#   nohup bash scripts/pbs/prep_amniota50_cnex.sh > logs/amniota50_cnex.log 2>&1 &
set -euo pipefail

cd /public/home/zhengjiangmin/project/GPN
source /public/software/profile.d/compiler_gnu-7.2.0.sh 2>/dev/null || true
export PATH="/public/home/zhengjiangmin/miniconda3/bin:$PATH"

CNEX=/public/home/zhengjiangmin/Software/CNEX/cnex
W=data-root/work/Amniota50
MERS="$W/Amniota.mertable"
OUT="$W/cnex_out"
GENOMES="$W/data/rawGenomes"

THREADS="${THREADS:-8}"
JOBS="${JOBS:-8}"

echo "[$(date)] START Amniota50 CNEX (threads=$THREADS jobs=$JOBS host=$(hostname))"
[ -s "$MERS" ] || { echo "ERROR: missing $MERS (build it from Amniota element_cne.fas first)"; exit 1; }
mkdir -p "$OUT" logs

# Build explicit genome list following species.txt order
LIST="$W/cnex_genomes.txt"
: > "$LIST"
while read -r sp; do
  [ -n "$sp" ] || continue
  f=$(ls "$GENOMES/${sp}".* 2>/dev/null | head -n 1 || true)
  [ -n "$f" ] || { echo "ERROR: missing genome for $sp in $GENOMES"; exit 1; }
  echo "$f" >> "$LIST"
done < "$W/species.txt"
echo "genomes queued: $(wc -l < "$LIST")"

$CNEX pipeline $(cat "$LIST") \
  --mers "$MERS" \
  --type genome \
  -t "$THREADS" -j "$JOBS" \
  -o "$OUT" \
  --trim

echo "[$(date)] DONE Amniota50 CNEX"
