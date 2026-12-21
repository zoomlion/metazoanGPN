# GPN-Star CNE benchmark

Benchmarks for the custom **GPN-Star 25M Gnathostomata-CNE model**
(`${output_root}/gpn-star-25m-Gnathostomata`, see `config.local.yaml`).

## Scope

The model only covers **human GRCh38 CNE positions present in the MSA store**
(`${data_root}/prepared-msa/Gnathostomata/20.zarr`, ~4.86 Mbp, 0.15% of the
genome). All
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
├── data/raw/                  downloaded originals (shared, verified, never edited)
├── data/interim/<clade>/      CNE intervals/positions, CNE-filtered variants
├── data/processed/<clade>/    VEP input tables
├── scripts/                   pipeline stages (run in order; see below)
├── results/<clade>/           scores/, metrics/, nuc_dep/, figures/
├── logs/
└── Makefile                   ordered targets around the scripts
```

## Pipeline

Scripts are numbered `01..09` in execution order (so `ls` reveals the order);
the Makefile adds semantic targets on top. Every stage reads and writes
clade-namespaced paths (`data/*/<clade>/`, `results/<clade>/`); pick the clade
with `CLADE=<name>` (default `Gnathostomata`, exported to the scripts as
`GPN_CLADE`).

| order | script | role |
|---|---|---|
| 1 | `01_make_cne_intervals.py` | export CNE intervals/positions from the MSA zarr |
| 2 | `02_fetch_benchmark_data.py` | download + verify benchmark datasets |
| 3 | `03_filter_variants_to_cne.py` | keep variants inside stored CNE coverage |
| 4 | `04_run_vep_scoring.py` | score variants with the trained model (multi-GPU) |
| 5 | `05_evaluate_metrics.py` | AUROC / AUPRC and baseline comparisons |
| 6 | `06_compare_with_official.py` | head-to-head with official GPN-Star scores |
| 7 | `07_run_sanity_checks.py` | self-consistency / negative controls |
| 8 | `08_plot_benchmark_summary.py` | assemble the summary figure |
| 9 | `09_analyze_nucleotide_dependency.py` | local Jacobian / nucleotide coupling |

```bash
make -C benchmark intervals
make -C benchmark fetch
make -C benchmark filter
make -C benchmark score                 # DATASET=<name> for a single set
make -C benchmark evaluate
make -C benchmark compare
make -C benchmark sanity
make -C benchmark figure
make -C benchmark nucdep                # optional (heavier)
```

`make -C benchmark CLADE=<clade> all` runs 01..06 + sanity + figure for the
selected clade. Equivalent direct invocations:

```bash
export GPN_CLADE=Gnathostomata
.venv/bin/python benchmark/scripts/01_make_cne_intervals.py
.venv/bin/python benchmark/scripts/02_fetch_benchmark_data.py
.venv/bin/python benchmark/scripts/03_filter_variants_to_cne.py
.venv/bin/python benchmark/scripts/04_run_vep_scoring.py --dataset <name>
.venv/bin/python benchmark/scripts/05_evaluate_metrics.py --dataset <name>
.venv/bin/python benchmark/scripts/06_compare_with_official.py
.venv/bin/python benchmark/scripts/07_run_sanity_checks.py
.venv/bin/python benchmark/scripts/08_plot_benchmark_summary.py
.venv/bin/python benchmark/scripts/09_analyze_nucleotide_dependency.py
```

## Results

Numbers below are for `CLADE=Gnathostomata`; artifacts live under
`results/Gnathostomata/`.

![Benchmark summary](results/Gnathostomata/figures/benchmark_summary.png)

PDF: [benchmark_summary.pdf](results/Gnathostomata/figures/benchmark_summary.pdf)

### B2 — gnomAD rare vs common inside CNEs (n = 14,083, held-out 662)

| predictor | held-out AUROC | all-CNE AUROC | held-out AUPRC |
|---|---|---|---|
| **ours (25M CNE)** | **0.720** [0.677, 0.761] | **0.718** [0.709, 0.727] | 0.831 |
| official GPN-Star V100 200M | 0.760 [0.717, 0.801] | 0.764 [0.755, 0.772] | 0.851 |
| phyloP100 | 0.669 [0.626, 0.712] | 0.661 [0.651, 0.671] | 0.804 |
| phastCons100 | 0.603 [0.564, 0.642] | 0.602 [0.593, 0.611] | 0.741 |

Score sign: LLR predictors enter as `-score`. Held-out and all-CNE numbers are
nearly identical, i.e. no sign of leakage from training elements.

Agreement with the official V100 scores on the same variants:
Spearman 0.800 (held-out), 0.789 (all-CNE).

### B1 — self-consistency (held-out, 400 windows)

| check | value | control |
|---|---|---|
| native vs per-species shuffled masked loss | 0.356 vs 1.459, AUROC **0.997** | 0.5 |
| single-position masked recovery | **87.3%** (n = 2,000) | 25% |
| conservation vs predictability Spearman | 0.57 | 0 |

### B3 — OMIM / UKB noncoding inside CNEs

Only 28 / 34 variants fall inside CNE coverage (0 / 3 held-out), too few for
AUROC. Agreement with official scores: Spearman 0.80 (OMIM, n = 28) and 0.46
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
only. For each held-out CNE element (window = **128 bp centered by default**,
matching the trained context; `--window element` covers the full element span
with sliding 128 bp tiles), the
human target sequence is substituted with every base at every position (source
MSA fixed) and the resulting 4D categorical Jacobian
(`jac[i,a,j,b] = Δ log p_j(b) | mutation i→a`) is aggregated with the infinity
norm over the 16 `(a,b)` pairs, zero diagonal, then symmetrized into an
`L × L` nucleotide-dependency matrix, where `L` is the window length. The lower
track shows per-position conservation (fraction of species matching the human
base).

The default windows have `L = 128` bp. Longer elements (`--window element`,
here `L = 192 / 270 / 392` bp) are covered with **sliding 128 bp tiles**
(stride 32): every tile is scored in-distribution and overlapping estimates are
averaged. Feeding a longer window to the model directly does not work - coupling
collapses at absolute positions >= 128 regardless of centring or padding
(verified by a context+crop experiment), so pairs with `|i-j| >= 128` are not
measurable with this model and are left blank in the figures. The official
analysis sidestepped this by training separate 256 bp-context models
(primate/mammal) for its long loci.

Loci are picked automatically from held-out elements (different chromosomes and
spans); matrices and metadata are stored under `results/<clade>/nuc_dep/`.

![Local nucleotide dependency](results/Gnathostomata/figures/nuc_dep_local.png)

PDF: [nuc_dep_local.pdf](results/Gnathostomata/figures/nuc_dep_local.pdf)

Long-element tiled figure (`--window element`):
[nuc_dep_element_tiled.png](results/Gnathostomata/figures/nuc_dep_element_tiled.png)
· PDF: [nuc_dep_element_tiled.pdf](results/Gnathostomata/figures/nuc_dep_element_tiled.pdf)

Per-locus official-style heatmaps (`coolwarm`, robust 2-98% scaling) for the
tiled runs: `nuc_dep_<locus>_official.svg/png` in the same directory. The earlier
direct full-span figure (`nuc_dep_element_span.*`) is kept only as a record of
the extrapolation artifact.

The prominent near-diagonal band is genuine local context use, not a readout
artifact: masking the queried base (the training objective) does not reduce it,
shuffling the human row cuts it ~3x, and a coherent column permutation leaves it
unchanged. Pass `--exclude-band K` to blank `|i-j| <= K` in the rendered matrix
and expose distal couplings (the stored matrix is unchanged).

Strong off-diagonal blocks/rows mark positions whose substitution reorganizes
predictions at distant sites (e.g. the bright hub lines on chr19 and chr6),
i.e. the model's learned coupling structure inside CNEs. The official models
cannot be compared on these loci without the 42 GB hg38 100-way alignment
(deferred).

### B4 — agreement with official genome-wide scores (chr22)

Pending `llr_chr22.parquet` (747 MB) download; see `scripts/` for the planned
per-position Spearman check.

