# 5-mer neutral-mean calibration (tested, not used)

The Axial VEP scores in `benchmark/results/` are **raw** scores.  A 5-mer
(pentanucleotide) neutral-mean correction was implemented and evaluated, but it
consistently degraded human VEP AUROC on this CNE-trained model; it is disabled.

## Method tested

For each CNE flanking site, mask the query species' centre base, score the three
alternates, and take the per-`(5-mer, ref>alt)` median:

```
cLLR = raw_LLR - mu(5-mer, ref>alt)
```

The table was built from 401k/600k records on full 64 bp flanks and 229k records
on the outermost 20 bp only.

## Result

| score | AUROC all-CNE | held-out |
|---|---|---|
| raw | **0.7437** | **0.7427** |
| calibrated, full flanks (401k) | 0.7223 | 0.7082 |
| calibrated, full flanks (600k) | 0.7226 | 0.7081 |
| calibrated, outer flanks (229k) | 0.7261 | 0.7123 |

A scaling grid (`raw - lambda * mu`) was monotone: `lambda=0` (raw) was best.

## Why

The CNE flanks are not truly neutral.  `mu` is more negative for pathogenic
variants than for benign ones:

```
mu(benign)     ~ -2.19
mu(pathogenic) ~ -2.57
```

so subtracting it removes part of the selection signal and compresses the
benign-pathogenic gap.  This is a property of the neutral-site proxy, not of the
model.  Official GPN-Star uses genome-wide high-confidence neutral sites from a
genome-wide-trained model; that setting is different.

## If revisited

Use truly neutral, label-independent sites (genome-wide low-conservation
windows, 4-fold degenerate sites, or external common variants) and a model whose
training distribution matches the calibration distribution.  A mutation-aware
training objective is the alternative to post-hoc calibration.
