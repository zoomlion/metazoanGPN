# PhyloAxial Training Guide (`train_clade_axial.py`)

This document lists the **complete CLI default parameters** and copy-paste manual training / evaluation commands for **PhyloAxial (`CladeAxialMSA`, `34.32M` params, `evo_ctx_version=3`)** as of commit `c8321ea`.

> All training runs use **100% reference-free, species-agnostic** inputs (`pairwise.npy` + `4d_tree.nwk` + `species.txt` + optional `species_stats.npy`). When `4d_tree.nwk` and `species.txt` are present in `--phylo`, exact multi-rate K80 Felsenstein Inside-Outside tree pruning is enabled automatically; otherwise it falls back to Neighbor-Joining on `pairwise.npy`.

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
  --batch 32 \
  --grad-accum 2 \
  --steps 40000 \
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

### Architecture (`34.32M` params with `stats_dim=18`)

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
| `--own-clade-mask-mode` | `all_pos` | `all_pos` (zero-leak clean sources), `masked_pos`, or `hybrid`. |
| `--row-gate` / `--no-row-gate` | `True` | Qwen G1 output gate in `TargetRowAttention`. |
| `--value-residual` / `--no-value-residual` | `True` | Layer-0 V0 residual connection across layers. |
| `--diff-cross` / `--no-diff-cross` | `True` | DIFF V2 differential noise cancellation in `CladeCrossAttention`. |
| `--fire-mode` | `log` | Pure multi-scale `log1p` distance bias (`linear_log` for legacy v6 compat). |
| `--target-gap-proj` / `--no-target-gap-proj` | `False` | Disabled for exact symmetric → `multiz100way` gap-insertion invariance. |
| `--no-stats` | `False` | If set, disables loading `species_stats.npy`. |
| `--stats-dropout` | `0.15` | Dropout probability on species genomic stats vector. |

### Phylogeny & Felsenstein Tree Context

| Flag | Default | Notes |
|---|---|---|
| `--clade-thres` | `0.05` | UPGMA clade merge threshold (safe with exact Felsenstein pruning). |
| `--clade-auto-ratio` | `0.20` | Shallow-tree adaptive threshold cap (`min(clade_thres, auto_ratio * median_d)`). |
| `--dist-scale` | `1.0` | Physical substitution distance divisor (`DEFAULT_DIST_SCALE`). |
| `--clade-evo-ctx` / `--no-clade-evo-ctx` | `True` | Enables evolutionary context injection into target stream. |
| `--evo-ctx-version` | `3` | `3`: 13-dim exact multi-rate K80 Felsenstein Inside-Outside; `2`: 17-dim star-tree; `1`: legacy 9-dim. |
| `--col-prior` | `0.10` | Uniform Dirichlet prior used by legacy `evo_ctx_version` `1/2`. |
| `--evo-ctx-drop-prob` | `0.08` | Drops `evo_ctx` to uniform prior on this fraction of steps so CrossAttention stays active. |

### Built-in Neutral Calibration (`NeutralLocalHead`, `0.076M` disjoint params)

| Flag | Default | Notes |
|---|---|---|
| `--neutral-head` / `--no-neutral-head` | `True` | Hollow `[-3,-2,-1,+1,+2,+3]` ungapped 7-mer mutability head (0% center leak). |
| `--neutral-window-comp` / `--no-neutral-window-comp` | `True` | Appends 2-dim hollow window `GC%` & `CpG O/E` (distinguishes methylated DNA vs CpG islands). |
| `--neutral-entropy-min` | `0.45` | Minimum hollow `±flank` clade-balanced Shannon entropy (`0` radius falls back to center col). |
| `--neutral-min-clades` | `4` | Minimum observed clades per column for neutral supervision. |
| `--neutral-flank-radius` | `6` | Hollow flanking window radius (`±6 bp`, strictly excludes center col to prevent CpG ascertainment bias). |
| `--neutral-loss-weight` | `1.0` | Loss multiplier (gradients are 100% disjoint from main backbone). |

### Masking & Regularization

| Flag | Default | Notes |
|---|---|---|
| `--num-targets` | `8` | Distinct clade target species supervised per window. |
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
| `--col-weight` / `--no-col-weight` | `True` | Unbiased outgroup-only conservation weighting (excludes target's own clade -> 0.0 Bayes LLR bias). |
| `--col-exp` | `1.0` | Exponent on `(1 - ent_out)`. |
| `--col-floor` | `1.5` | Flattened weight floor (`~1.47×` conserved:neutral ratio on pre-enriched functional tracks). |
| `--col-cov-k` | `4.0` | Coverage confidence smoothing constant `out_ceff / (out_ceff + k)`. |

### Optimization, Logging & Checkpointing

| Flag | Default | Notes |
|---|---|---|
| `--steps` | `0` | Explicit optimizer steps (`>0` overrides `--epochs`). |
| `--epochs` | `2.0` | Effective epochs over total train windows when `--steps 0`. |
| `--batch` | `12` | Per-GPU microbatch size (use `32` on RTX 3090 24 GB). |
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
