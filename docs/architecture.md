# Architecture: GPN-Star vs GPN-Axial

This project is a redesign of the GPN-Star MSA transformer, not a small patch.
The upstream GPN-Star implementation is available through the pinned `repo/`
submodule (MIT).  The table below summarises the differences.

| component | GPN-Star | this project |
|---|---|---|
| species roles | target + source | **symmetric; every species is a query** |
| source representation | static token embedding + clade pooling | **contextualised per species in every layer** |
| row attention | target query/key only | **per-species query/key/value** |
| column attention | target → clade cross-attention | **all species × all species** |
| species structure | discrete clades (threshold 0.2) | **continuous pairwise tree distance** |
| time bias | FIRETimeBias, clade level, shared across heads | **per-pair, per-head MLP on `[d, d², log(1+10d)]`** |
| position | RoFormer positions on target columns | **ungapped per-species RoPE** |
| objective | target-only MLM | **all-species MLM, presence-normalised** |
| masking | target token mask | **3.5% full-column + 12% token mask** |
| output | target logits | **all-species logits, shared head** |
| parameters | 25M / 85M / 200M | **33.6M** (d=512, 8 layers, 8 heads, FFN 2048) |

## Why it is competitive

- One MSA block supplies supervision for every present species, not just the
  target: the number of masked tokens per block is ~N times larger.
- Full-column masking forces the model to infer a base from orthologs, which is
  the VEP question.
- Every species row is contextualised, unlike GPN-Star's static source/clade
  embeddings.
- Ungapped RoPE gives orthologous bases the same positional phase across
  species.
- CNE-only training matches the CNE-internal evaluation distribution.

## Scope

The model is trained on CNE alignments and evaluated on CNE-internal variants.
It is not a genome-wide model; 5-mer neutral calibration was tested and is not
used (see `calibration.md`).  GPN-Star's genome-wide, 100-way, calibrated model
remains the stronger baseline on broad genome-wide tasks.
