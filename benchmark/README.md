# GPN-Star CNE benchmark

Benchmarks for the custom **GPN-Star 25M Gnathostomata-CNE model** (`outputs/gpn-star-cne-25m`).

## Scope

The model only covers **human GRCh38 CNE positions present in the MSA store**
(`prepared-msa/Gnathostomata/20.zarr`, ~4.75 Mbp, 0.15% of the genome). All
benchmarks therefore restrict variants to positions covered by that store, and
all primary metrics use **held-out (validation) CNE elements**; results over all
CNE elements are reported as a secondary, potentially optimistic view.

## Benchmarks

| ID | Benchmark | Data | Metric |
|----|-----------|------|--------|
| B1 | Self-consistency sanity (native vs shuffled, masked recovery, LLR vs MSA conservation) | none | AUROC / accuracy / Spearman |
| B2 | gnomAD rare vs common inside CNEs (+ head-to-head vs official GPN-Star-V100) | `songlab/gnomad_balanced` | AUROC / AUPRC |
| B3 | Noncoding clinical/regulatory inside CNEs (OMIM, UKB finemapped noncoding) | `songlab/omim_traitgym`, `songlab/ukb_finemapped_nc_traitgym` | AUROC / AUPRC |
| B4 | Agreement with official genome-wide scores on chr22 CNEs | `songlab/gpn-star-scores` (`llr_chr22.parquet`) | Spearman |
| B5 | Negative control: coding variant sets should barely overlap CNEs | `songlab/clinvar_vs_benign`, `songlab/cosmic`, `songlab/ukb_finemapped_coding` | overlap counts |
| baselines | phyloP / phastCons at the same variants | bundled `predictions/*` | AUROC / AUPRC |

## Layout

```
benchmark/
├── data/raw/       downloaded originals (verified, never edited)
├── data/interim/   derived tables (CNE intervals/positions, CNE-filtered variants)
├── data/processed/ VEP input tables
├── scripts/        00..06 pipeline (run in order)
├── results/        scores/, metrics/, figures/
└── logs/
```

## Pipeline

```bash
.venv/bin/python benchmark/scripts/00_make_cne_intervals.py
.venv/bin/python benchmark/scripts/01_fetch_benchmarks.py
.venv/bin/python benchmark/scripts/02_intersect_variants.py
.venv/bin/python benchmark/scripts/03_run_vep.py --dataset <name>
.venv/bin/python benchmark/scripts/04_eval_metrics.py --dataset <name>
.venv/bin/python benchmark/scripts/06_sanity_checks.py
```

## Results

![Benchmark summary](results/figures/benchmark_summary.png)

PDF: [benchmark_summary.pdf](results/figures/benchmark_summary.pdf)

### B2 — gnomAD rare vs common inside CNEs (n = 14,083, held-out 662)

| predictor | held-out AUROC | all-CNE AUROC | held-out AUPRC |
|---|---|---|---|
| **ours (25M CNE)** | **0.704** [0.660, 0.749] | **0.709** [0.700, 0.718] | 0.811 |
| official GPN-Star V100 200M | 0.760 [0.717, 0.801] | 0.764 [0.755, 0.772] | 0.851 |
| phyloP100 | 0.669 [0.626, 0.712] | 0.661 [0.651, 0.671] | 0.804 |
| phastCons100 | 0.603 [0.564, 0.642] | 0.602 [0.593, 0.611] | 0.741 |

Score sign: LLR predictors enter as `-score`. Held-out and all-CNE numbers are
nearly identical, i.e. no sign of leakage from training elements.

Agreement with the official V100 scores on the same variants:
Spearman 0.778 (held-out), 0.760 (all-CNE).

### B1 — self-consistency (held-out, 400 windows)

| check | value | control |
|---|---|---|
| native vs per-species shuffled masked loss | 0.389 vs 1.407, AUROC **1.00** | 0.5 |
| single-position masked recovery | **86.3%** (n = 2,000) | 25% |
| conservation vs predictability Spearman | 0.21 | 0 |

### B3 — OMIM / UKB noncoding inside CNEs

Only 28 / 34 variants fall inside CNE coverage (0 / 3 held-out), too few for
AUROC. Agreement with official scores: Spearman 0.81 (OMIM, n = 28) and 0.44
(UKB, n = 34); reported as anecdotal evidence only.

### B5 — negative controls (coding sets)

| dataset | in-CNE / total | fraction |
|---|---|---|
| ClinVar missense | 8 / 50,164 | 0.016% |
| COSMIC | 8 / 18,903 | 0.04% |
| UKB finemapped coding | 1 / 2,221 | 0.05% |

Coding variants are essentially absent from CNEs, consistent with the model's
noncoding scope.

## Local nucleotide dependency (Jacobian)

Official-style `nuc_dep` analysis (archived
`analysis/gpn-star/interpretation/workflow/scripts/nuc_dep.py`) for our model
only. For each held-out CNE element (window = the **full element span** by
default, `--window element`; pass an integer for a fixed centered window), the
human target sequence is substituted with every base at every position (source
MSA fixed) and the resulting 4D categorical Jacobian
(`jac[i,a,j,b] = Δ log p_j(b) | mutation i→a`) is aggregated with the infinity
norm over the 16 `(a,b)` pairs, zero diagonal, then symmetrized into an
`L × L` nucleotide-dependency matrix, where `L` is the window length. The lower
track shows per-position conservation (fraction of species matching the human
base).

The three example loci have `L = 192 / 270 / 392` bp. Note that the model was
trained on 128 bp windows, so windows longer than 128 bp are an extrapolation;
windows are capped at the model limit of 1536 bp.

Loci are picked automatically from held-out elements (different chromosomes and
spans); matrices and metadata are stored under `results/nuc_dep/`.

![Local nucleotide dependency](results/figures/nuc_dep_local.png)

PDF: [nuc_dep_local.pdf](results/figures/nuc_dep_local.pdf)

Strong off-diagonal blocks/rows mark positions whose substitution reorganizes
predictions at distant sites (e.g. the bright hub lines on chr19 and chr6),
i.e. the model's learned coupling structure inside CNEs. The official models
cannot be compared on these loci without the 42 GB hg38 100-way alignment
(deferred).

### B4 — agreement with official genome-wide scores (chr22)

Pending `llr_chr22.parquet` (747 MB) download; see `scripts/` for the planned
per-position Spearman check.

