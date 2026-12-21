import pandas as pd, numpy as np, sys
sys.path.insert(0, "benchmark/scripts")
from vep_exon import read_block, column_for
from pathlib import Path
els = Path("data-root/raw/Amniota_exon64/elements.fas")
idx = pd.read_parquet("benchmark/data/scaffolds/exon64_index.parquet")
by = {c: g.sort_values("start").reset_index(drop=True) for c, g in idx.groupby("chrom")}
v = pd.read_parquet("benchmark/data/curated/clinvar_vs_benign/variants.parquet").head(200)
ok = 0; checked = 0
for _, r in v.iterrows():
    c = str(r.chrom); c = c if c.startswith("chr") else "chr"+c
    t = by.get(c)
    if t is None: continue
    starts = t["start"].to_numpy(); j = int(np.searchsorted(starts, r.pos, side="right"))-1
    for k in range(max(j,0), min(j+3, len(t))):
        b = t.iloc[k]
        if not (b.start <= r.pos <= b.end): continue
        rows = read_block(els, int(b.offset), int(b.nbytes))
        h = rows.get("Homo_sapiens")
        if not h: continue
        bi = (r.pos - b.start) if b.strand == "+" else (b.end - r.pos)
        col = column_for(h, bi)
        if col is None: continue
        checked += 1
        if h[col].upper() == str(r.ref).upper(): ok += 1
        break
print("checked", checked, "ref_match", ok, "rate", round(ok/max(checked,1),3))
