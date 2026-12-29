# PhyloAxial Training Guide (`train_clade_axial.py`)

This document lists the **complete CLI default parameters** and copy-paste manual training / evaluation commands for **PhyloAxial `v7.3` (`CladeAxialMSA`, `34.33M` params, `--clade-mode auto_phys`, `evo_ctx_version=3`, 8-rate Felsenstein residual)**.

> All training runs use **100% reference-free, species-agnostic** inputs (`pairwise.npy` + `4d_tree.nwk` + `species.txt` + optional `species_stats.npy`). When `4d_tree.nwk` and `species.txt` are present in `--phylo`, exact multi-rate K80 Felsenstein Inside-Outside tree pruning is enabled automatically; otherwise it falls back to Neighbor-Joining on `pairwise.npy`.
>
> **Version note**: `v7.1` = `ratio + evo_ctx_version=3` (15 dims); `v7.2` (archived) = `auto_phys + evo_ctx_version=4` (18 dims, dropped after `Amniota50`/`Drosophila50` audits); **`v7.3` (default)** = `auto_phys + evo_ctx_version=3` (15 dims). For clades with promoter/UTR tracks (e.g. `Amniota50`), **keep `prom5utr` and `utr3`** — dropping them hurt `OMIM PLS/upstream/3'UTR` by `2.1–4.5 pp`.

---

## 1. Quick-Start: Manual Training (`Amniota50`, 4-Track, 4 × RTX 3090 24 GB)

### 4-GPU DDP (recommended default: `clade_row_layers=2`, no `theria160`)

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 PYTHONPATH=src .venv/bin/torchrun --standalone --nproc_per_node=4 \
  -m metazoangpn.training.train_clade_axial \
  --track exon160:data-root/windows/Amniota50_exon160:0.54 \
  --track cne160:data-root/windows/Amniota50_cne160:0.34 \
  --track prom5utr:data-root/windows/Amniota50_prom5utr:0.06 \
  --track utr3:data-root/windows/Amniota50_utr3:0.06 \
  --phylo data-root/prepared-phylo-dist/Amniota50_exon64 \
  --out checkpoints/amniota50_phylo_axial \
  --batch 16 \
  --grad-accum 4 \
  --steps 30000 \
  --lr 2.5e-4 \
  --schedule wsd \
  --warmup 2000 \
  --compile
```

- **Total training data**: `4,756,494` windows across 4 clean tracks (`exon160`, `cne160`, `prom5utr`, `utr3`; drops sparse `theria160`).
- **Effective batch**: `32 × 2 × 4 = 256` windows/step (`40,000 × 256 = 10.24M` windows ≈ **`2.15` total epochs**: `exon160 1.75 ep`, `cne160 2.63 ep`, `prom5utr 4.88 ep`, `utr3 4.07 ep`).
- **Estimated time (`4 × RTX 3090`, `--compile`)**: `~6.9 – 7.4 hours` (`~415 win/s` total; `~15.44 GB` peak VRAM).
- **Peak VRAM (`B=32, T=8, N=50 -> C=50`)**: `~19.65 GB` / 24 GB (eager); `--compile` reduces kernel overhead further.
- **Note on `--revcomp-prob`**: `Amniota50_*` window stores have `"single_strand": false` (already double-stranded), so keep the default `--revcomp-prob 0.0`. Set `--revcomp-prob 0.5` only for single-strand stores.

### Exact Resume

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 PYTHONPATH=src .venv/bin/torchrun --standalone --nproc_per_node=4 \
  -m metazoangpn.training.train_clade_axial \
  ...same flags... \
  --resume checkpoints/amniota50_phylo_axial/last.pt
```

### Faster / Lower-VRAM Alternative (`clade_row_layers=1`)

Add `--clade-row-layers 1` to save `~0.48M` params (`33.84M`) and `~12%` forward time, allowing larger `--batch`.

---

## 2. Complete Default Parameters (`train_clade_axial.py`)

### Required Flags

| Flag | Description |
|---|---|
| `--track NAME:DIR[:WEIGHT]` | Repeatable window store spec (weights auto-normalized to sum to `1.0`). Expects `train.npy` (and optional `validation.npy`). |
| `--phylo DIR` | Directory containing `pairwise.npy` (and preferred `4d_tree.nwk`, `species.txt`, optional `species_stats.npy`). |
| `--out DIR` | Output directory for `config.json`, `best.pt`, `checkpoint-<step>.pt`, `last.pt`, and `model.pt`. |

### Architecture (`34.33M` params with `stats_dim=18`)

All verified winning mechanisms are now **hardwired as defaults** (legacy ablation flags `--own-clade-mask-mode`, `--row-gate`, `--value-residual`, `--diff-cross`, `--fire-mode`, `--target-gap-proj`, `--neutral-window-comp`, `--col-prior`, `--col-exp`, `--col-floor`, `--col-cov-k` were removed from the CLI; `--evo-ctx-version` defaults to `3`, keeping `4` strictly for loading archived `v7.2` checkpoints):
- `own_clade_mask_mode="all_pos"` (zero-leak clean sources), `row_gate=True`, `value_residual=True`, `diff_cross=True`, `fire_mode="log"`, `target_gap_proj=False`, `clade_mode="auto_phys"`, `evo_ctx_version=3`, `neutral_window_comp=True`.

| Flag | Default | Notes |
|---|---|---|
| `--dim` | `512` | Target backbone hidden dimension. |
| `--heads` | `8` | Target RowAttention heads (`head_dim=64`). |
| `--cross-heads` | `None` (`heads // 2 = 4`) | CladeCrossAttention heads. |
| `--layers` | `8` | Target axial transformer blocks (`32.09M`). |
| `--ffn` | `1408` | SwiGLU hidden width. |
| `--d-src` | `192` | Source clade representation width. |
| `--src-conv-blocks` | `1` | Ungapped depthwise-gated conv blocks before clade pooling (`0.115M`). |
| `--tgt-conv-blocks` | `1` | Ungapped depthwise-gated conv blocks on target stream. |
| `--clade-row-layers` | `2` | `O(C)` ungapped per-clade full-sequence RowAttention blocks (`0.965M`). |
| `--pool-heads` | `4` | Attention heads in `VectorizedCladePool`. |
| `--no-stats` | `False` | If set, disables loading `species_stats.npy`. |
| `--stats-dropout` | `0.15` | Dropout probability on species genomic stats vector. |

### Phylogeny & Felsenstein Tree Context

| Flag | Default | Notes |
|---|---|---|
| `--clade-mode` | `"auto_phys"` | `auto_phys` (`v7.3` default: physically-anchored log-uniform partitions with multiplicity weights), `ratio` (`v7.1`), or `fixed`. |
| `--clade-thres` | `0.05` | Physical anti-leak floor for UPGMA (always groups twin sister species with `d < 0.05` together). |
| `--clade-max-thres` | `0.28` | Upper physical cutoff cap for `auto_phys`. |
| `--clade-min-clade-frac` | `0.30` | Shallow-tree floor (`min_clades = max(4, round(frac * N))`) for `auto_phys`. |
| `--clade-n-levels` | `5` | Number of log-uniform grid points sampled in `auto_phys`. |
| `--clade-ratio-list` | `"0.90,0.80,0.68,0.50"` | Used only when `--clade-mode ratio` (`v7.1`). |
| `--clade-auto-ratio` | `0.20` | Shallow-tree adaptive threshold cap used only when `--clade-mode fixed`. |
| `--evo-ctx-version` | `3` | `3` = `v7.1`/`v7.3` default (`K+7 = 15` dims); `4` = archived `v7.2` (`K+10 = 18` dims, kept for checkpoint compatibility). |
| `--dist-scale` | `1.0` | Physical substitution distance divisor (`DEFAULT_DIST_SCALE`). |
| `--clade-evo-ctx` / `--no-clade-evo-ctx` | `True` | Enables evolutionary context injection into target stream. |
| `--fels-rates` | `"0.001,0.003,0.01,0.04,0.12,0.35,1.0,3.0"` | 8-rate K80 grid (slow end extended down to `0.001` to avoid deep-tree saturation at `L > 3.5`). Legacy 6-rate checkpoints auto-detected on load. |
| `--fels-logit-residual` / `--no-fels-logit-residual` | `True` | Adds context-gated zero-mean Felsenstein log-prior `m_obs * softplus(beta(h_norm)) * z_fels` strictly to `logits[..., 1:5]` (`m_obs` zeroed under `msa_drop` and `evo_ctx_drop`). |
| `--evo-ctx-drop-prob` | `0.12` | Drops `evo_ctx` and output `z_fels` residual on this fraction of steps so CrossAttention stays active. |

> **DDP + `torch.compile` note**: When `len(ct_list) > 1` and `--compile` is set, `train_clade_axial.py` raises `torch._dynamo.config.cache_size_limit >= 16` and sets `torch._dynamo.config.optimize_ddp = False` to avoid a PyTorch 2.6 `DDPOptimizer` subgraph-split crash (`AttributeError: 'int' object has no attribute 'meta'`) when clade dimension `C` varies across steps.

### Built-in Neutral Calibration (`NeutralLocalHead`, `0.076M` disjoint params)

| Flag | Default | Notes |
|---|---|---|
| `--neutral-head` / `--no-neutral-head` | `True` | Hollow `[-3,-2,-1,+1,+2,+3]` ungapped 7-mer mutability head (0% center leak) with built-in 2-dim hollow window `GC%` & `CpG O/E`. |
| `--neutral-entropy-min` | `0.45` | Minimum hollow `±flank` clade-balanced Shannon entropy (`0` radius falls back to center col). |
| `--neutral-min-clades` | `4` | Minimum observed clades per column for neutral supervision. |
| `--neutral-flank-radius` | `6` | Hollow flanking window radius (`±6 bp`, strictly excludes center col to prevent CpG ascertainment bias). |
| `--neutral-loss-weight` | `1.0` | Loss multiplier (gradients are 100% disjoint from main backbone). |

### Masking & Regularization

| Flag | Default | Notes |
|---|---|---|
| `--num-targets` | `16` | Distinct clade target species supervised per window (source KV computed once). |
| `--mlm-prob` | `0.15` | Independent per-token mask probability. |
| `--span-prob` | `0.012` | Contiguous micro-span mask start probability per `(b, t)` row. |
| `--span-min` / `--span-max` | `3` / `4` | Micro-span length range (breaks codon/motif core lookup). |
| `--keep-unmasked-prob` | `0.05` | BERT keep-original probability (still blocked in sources & cross-attn). |
| `--source-drop-prob` | `0.15` | Probability of dropping random non-target source species in a window. |
| `--source-drop-max-frac` | `0.35` | Max fraction of non-target species dropped when active. |
| `--msa-drop-prob` | `0.10` | Pure `N=1` single-sequence training probability (with full-MSA `col_weight`). |
| `--revcomp-prob` | `0.0` | On-the-fly random revcomp (`0.0` for double-strand stores, `0.5` for single-strand). |

### Loss Weighting

| Flag | Default | Notes |
|---|---|---|
| `--col-weight` / `--no-col-weight` | `True` | Tree-depth-adaptive reference-free outgroup-only Felsenstein-LRT (`phyloP_free`) conservation weighting. Auto-calibrates the clade's own empirical `LRT_p99` in `< 1s` at startup (DDP-broadcast, saved in `config.json`/checkpoints): `0.25×` distant neutral, `1.0×` flank next to conserved core, `16.0×` at `LRT_p99` (with `LRT >= 1.0` noise gate). Retained on `msa_drop`/`evo_ctx_drop` rows (zero forward leak; free `MSA → N=1` distillation). |

### Optimization, Logging & Checkpointing

| Flag | Default | Notes |
|---|---|---|
| `--steps` | `0` | Explicit optimizer steps (`>0` overrides `--epochs`). |
| `--epochs` | `2.0` | Effective epochs over total train windows when `--steps 0`. |
| `--batch` | `12` | Per-GPU microbatch size (use `16` with `--grad-accum 4` for default `T=16` on RTX 3090 24 GB; `batch=32, T=16` OOMs at `23.5 GiB`). |
| `--grad-accum` | `2` | Gradient accumulation steps. |
| `--lr` | `2.5e-4` | Peak learning rate. |
| `--min-lr-frac` | `0.1` | Final LR fraction of peak LR. |
| `--schedule` | `cosine` | `cosine` or `wsd` (warmup-stable-decay). |
| `--decay-frac` | `0.15` | Decay phase fraction for `wsd`. |
| `--warmup` | `2000` | Linear warmup steps. |
| `--weight-decay` | `0.01` | AdamW decoupled weight decay (disabled on biases & norms). |
| `--grad-clip` | `1.0` | Global gradient norm clip. |
| `--workers` | `4` | DataLoader workers per track. |
| `--val-every` | `4000` | Validation interval (steps). |
| `--val-batches` | `48` | Validation batches per track per GPU. |
| `--save-every` | `8000` | Full checkpoint interval (`checkpoint-<step>.pt` & `last.pt`). |
| `--log-every` | `200` | Training log interval (steps). |
| `--compile` | `False` | Enable `torch.compile` on `model.forward_hidden`. |
| `--resume` | `None` | Resume full state (model, optimizer, track cursors) from `.pt`. |
| `--init-from` | `None` | Initialize model weights only from `.pt`. |
| `--seed` | `0` | Random seed. |

---

## 3. Post-Training Evaluation (`multiz100way`)

```bash
PYTHONPATH=src .venv/bin/python benchmark/scripts/vep_100way_cached.py \
  --model checkpoints/amniota50_phylo_axial/model.pt \
  --tag amn50_phylo_axial_100way \
  --batch 48 --compile --device cuda:0
```

- Automatically loads `data-root/prepared-phylo-dist/multiz100way/{4d_tree.nwk,species.txt,pairwise.npy}` and saves both raw `score` and single-pass reference-free `neutral_score`.
- Pass `--neutral-alpha 1.0` (or tune on the saved parquet) to evaluate calibrated `cLLR = LLR_main - alpha * LLR_neutral`.
- For `128 × 128` Jacobian / nucleotide-dependency maps, call `model.encode_source_context(...)` once per window and reuse the cache via `model.forward_with_source_cache(...)` across all `384` single-base target perturbations (**`4.10×` faster**, **`405.2 ms/win`** on RTX 3090 `bf16` at `N=100`).

---

## 4. Verified GPU Benchmark (`0bd264f` vs `74fd987` + DDP Fix)

Tested cleanly on idle `gpu1` (`12.12.12.51`, `3 × RTX 3090 24 GB`, PyTorch `2.6.0+cu124`) using real `Gnathostomata50` windows (`exon64:0.6` + `cne64:0.4`, `49` species, `34.33M` params, `--batch 32 --grad-accum 2 --num-targets 8 --compile --seed 42`):

| Run | GPUs | Clade Partitions (`ct -> C`) | Wall Time (incl. compile & val) | Peak VRAM | Steady Throughput (`win/s`) | Final Val Weighted | `exon64` / `cne64` / `neutral7` |
|---|---:|---|---:|---:|---:|---:|---|
| `old_0bd264f` (6-rate, no residual) | 1 | `0.05 -> 47` | 339 s (200 steps) | 17,130 MiB | 108.4–109.3 | 0.4417 | 0.5240 / 0.3183 / 1.6086 |
| `new_74fd987_single_ct` (8-rate + 3D GAP + residual) | 1 | `0.05 -> 47` | 310 s (200 steps) | 17,268 MiB | 107.7–108.5 | **0.3530** | 0.4355 / 0.2291 / 1.5614 |
| `new_74fd987_multi_ct` (new defaults) | 1 | `[47, 44, 41, 34]` | 451 s (200 steps) | 17,290 MiB | **109.1–111.8** | **0.3523** | 0.4335 / 0.2306 / 1.5616 |
| `ddp3_new_74fd987_multi_ct` (`optimize_ddp=False`) | 3 | `[47, 44, 41, 34]` | 518 s (120 steps) | — | **281.3–314.0** | 0.3544 | 0.4352 / 0.2333 / 1.6875 |

Key takeaways:
- **Throughput**: 8-rate + 3D single-column GAP masking + gated Felsenstein residual adds `< 1%` steady-state overhead; multi-`ct` (`C=47/44/41/34`) is **~1% faster** at steady state (`109.1–111.8` vs `108.4–109.3 win/s`) with a one-time ~140 s extra compile for the 3 additional clade shapes (`< 1%` of a 40k-step run).
- **VRAM**: `+160 MiB` (`< 1%`).
- **Early convergence**: Step-200 val loss drops **`-0.0894` (`-20.2%`)** primarily from the exact Felsenstein logit prior; full 40k–80k training is still required to measure converged VEP/AUPRC gains.
- **DDP stability**: 3-GPU DDP (`find_unused_parameters=False`) with `optimize_ddp=False` completes cleanly with zero hangs/NaNs at `281.3–314.0 win/s` (`~94–105 win/s/GPU`, scaling linearly with `4 × RTX 3090 ≈ ~415 win/s`).
