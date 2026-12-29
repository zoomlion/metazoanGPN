# PhyloAxial Training Registry (All 16 Clades)

Canonical tracking table for all `PhyloAxial` (`CladeAxialMSA`, `34.33M` params) clade models across `gpu0` (4× RTX 3090, `eff_b=256`, `~250 win/s` at `T=16`) and `gpu1` (3× RTX 3090, `eff_b=192`, `~187 win/s` at `T=16`).

> [!WARNING]
> **2026-12-29 Data Integrity Audit & Cleanup**: `CladeSpec.__post_init__` silently moved `anchor` to column 0 when `elements_to_windows.py` exported `train.npy`, while `scripts/pbs/prep_clade50.sh` copied un-reordered `species.txt` / `pairwise.npy` (and `species_stats.npy` followed `species.txt`). That corrupted **all 3 clades where `anchor` was not line 1**: `Amniota50` (`Homo_sapiens` 14→0), `Mammalia50` (`Homo_sapiens` 14→0), and `Drosophila50` (`Drosophila_melanogaster` 22→0).
> - **All 13 corrupted checkpoints were deleted** (`gpu0`: 7 dirs, `gpu1`: 6 dirs).
> - **All 3 `prepared-phylo-dist/` directories were fixed in-place** (synced to `gpu1`) and verified `16/16 PASS` (`r=0.850–0.987`, `col0_jump<=0.051`, `leaks=0`).
> - **Permanent guardrails added**: `elements_to_windows.py` now writes `species_order.txt`, `prep_clade50.sh` reorders `species.txt` + `pairwise.npy` to match `CladeSpec.species`, and `train_clade_axial.py` runs a mandatory DDP-safe `verify_species_column_order()` pre-flight gate before step 1.

- **v7.3 recipe** (current clean baseline): `--clade-mode auto_phys` (`min_thres=0.05`, `max_thres=0.28`, `min_clade_frac=0.30`, `n_levels=5`, multiplicity weights), `--evo-ctx-version 3` (15-dim). Existing on-disk dirs named `*_v72_v3` correspond to `v7.3`.
- **v7.2 recipe** (archived, commit `f374c3c`): `auto_phys` + `--evo-ctx-version 4` (18-dim).
- **v7.1 recipe** (legacy pre-v7.2): `--clade-mode ratio (0.9,0.8,0.68,0.5)`, `--evo-ctx-version 3` (15-dim).
- **v8 anti-shortcut probe** (commit `8ad015c` + `ec7d785`): `evo_ctx_version=5` (11-dim, no `log_p4`), `full_col_blackout=0.40`, `fels_res_drop=0.50`, `neutral_prior_decouple=True`, `pslow_aux=True`.
- **Human 5-BM**: `multiz100way`, `n=86,068`, `ct=0.20`, `α=0.5`, unified `−LLR` (ClinVar/COSMIC/OMIM) and `abs(LLR)` (UKB_cod/UKB_nc).

## 1. Verified Clean Models (8 Clades, 4 Major Lineages)

| Clade | Lineage | N | Data | Exon / CNE train win | Track mix | Version | T / eff_b / steps | `best_val` | Checkpoint path | 5-BM Mean AP / AUROC (α=0.5) | Status |
|---|---|---:|---|---|---|---|---|---|---|---|---|
| `Gnathostomata50` | Vertebrata | 49 | `64` | 1.54M / 0.22M | 0.65/0.35 | `v7.3` | 16 / 192 / 16,000 | 0.1368 | `gpu0,gpu1:checkpoints/gnathostomata50_phylo_axial_v72_v3` | 0.4770 / 0.7842 *(CV=0.8934, COS=0.3837, UKBc=0.2438, OMIM=0.6702, UKBnc=0.1939)* | Clean, Done |
| `Gnathostomata50` | Vertebrata | 49 | `64` | 1.54M / 0.22M | 0.65/0.35 | `v8` | 16 / 192 / 16,000 | **0.2028** | `gpu1:checkpoints/gnathostomata50_phylo_axial_v8` *(+ `gpu0:*_v8_{6k,12k,16k}`)* | **0.4685 / 0.7832** *(CV=0.8896, COS=0.3826, UKBc=0.2356, OMIM=0.6462, UKBnc=0.1883; 0.5×v7.3+0.5×v8=0.4764, 0.7/0.3=0.4779)* | Done (negative ablation, −0.85 pp vs v7.3) |
| `Teleostei50` | Vertebrata | 50 | `160` | 3.12M / 1.49M | 0.55/0.45 | `v7.3` | 16 / 256 / 21,000 | 0.1496 | `gpu0,gpu1:checkpoints/teleostei50_phylo_axial_v72_v3` | 0.4669 / 0.7889 *(CV=0.8958, COS=0.3389, UKBc=0.2405, OMIM=0.6654, UKBnc=0.1936)* | Clean, Done |
| `Cephalopoda14` | Mollusca | 14 | `160` | 1.03M / 0.17M | 0.60/0.40 | `v7.1` | 14 / 240 / 15,000* | 0.2178 | `gpu0,gpu1:checkpoints/cephalopoda14_phylo_axial_v71` | — | Clean, Early-stopped @15k |
| `Hymenoptera50` | Insecta | 50 | `160` | 1.25M / 0.32M | 0.60/0.40 | `v7.1` | 16 / 240 / 30,000 | 0.1729 | `gpu0,gpu1:checkpoints/hymenoptera50_phylo_axial_v71` | 0.4650 / 0.7889 | Clean, Done |
| `Aphididae25` | Insecta | 25 | `160` | 1.37M / 1.86M | 0.50/0.50 | `v7.3` | 16 / 256 / 19,000 | 0.1713 | `gpu0:checkpoints/aphididae25_phylo_axial_v72_v3` | 0.4524 / 0.7851 *(α=0.0: 0.4557 / 0.7839)* | Clean, Done |
| `Fabaceae50` | Plantae | 50 | `160` | 2.43M / 0.64M (no `Glycine_max`) | 0.60/0.40 | `v7.1` | 16 / 256 / 30,000 | 0.1583 | `gpu0,gpu1:checkpoints/fabaceae50_phylo_axial_v71` | **0.4907 / 0.7910** | Clean, Done |
| `Brassicaceae50` | Plantae | 50 | `160` | 2.58M / 1.17M | 0.60/0.40 | `v7.1` | 16 / 256 / 30,000 | 0.1112 | `gpu0:checkpoints/brassicaceae50_phylo_axial_v71` | 0.4808 / 0.7898 | Clean, Done |
| `Poaceae50` | Plantae | 50 | `160` | 2.49M / 1.39M (incl. rice) | 0.55/0.45 | `v7.3` | 16 / 256 / 19,000 | 0.1298 | `gpu0,gpu1:checkpoints/poaceae50_phylo_axial_v72_v3` | **0.4840 / 0.7901** *(CV=0.9024, COS=0.3848, UKBc=0.2603, OMIM=0.6831, UKBnc=0.1892)* | Clean, Done |

## 2. Deleted Corrupted Clades (Data Fixed — Awaiting Clean Retrain)

| Clade | Deleted Checkpoints | Root Cause (Now Fixed) | Pre-Fix → Post-Fix `r(emp, pw)` | Pre-Fix → Post-Fix `col0_jump` / `leaks` |
|---|---|---|---|---|
| `Amniota50` | `amniota50_{v6_small,phylo_axial,phylo_axial_v71,phylo_axial_v72}` | `Homo_sapiens` shifted `14 → 0` | `0.8311 → 0.9266` | `+0.697 → +0.013` / `1 → 0` |
| `Mammalia50` | `mammalia50_phylo_axial_{v72,v72_v3}` | `Homo_sapiens` shifted `14 → 0` | `0.7532 → 0.9690` | `+1.200 → +0.007` / `8 → 0` |
| `Drosophila50` | `drosophila50_phylo_axial{,_v72}` | `Drosophila_melanogaster` shifted `22 → 0` | `0.3421 → 0.9470` | `+1.262 → +0.005` / `31 → 0` |

## 3. Ready Untrained Clades (Verified Clean `r=0.863–0.987`, `leaks=0`)

| Tier | Clade | N | Exon / CNE train win | `r(emp, pw)` | Suggested steps (@b256) | Est. `gpu0` (4c) |
|---|---|---:|---|---:|---|---|
| T2 | `Anura27` | 27 | 2.82M / 2.88M (5.70M) | 0.9116 | 24,000 | 6.8 h |
| T2 | `Araneae25` | 25 | 1.74M / 0.82M (2.56M) | 0.8625 | 16,000 | 4.6 h |
| T3 | `Nymphalidae48` | 48 | 1.76M / 1.05M (2.81M) | 0.8887 | 18,000 | 5.1 h |
| T3 | `Erebidae26` | 26 | 1.73M / 3.06M (4.79M) | 0.9001 | 21,000 | 6.0 h |
| T3 | `Rosaceae31` | 31 | 2.23M / 2.20M (4.43M) | 0.9873 | 21,000 | 6.0 h |

*(Also noted from hygiene audit: `Teleostei50_exon160` species `[28] Amissidens_hainesi` has `cov=0.002`.)*

## 4. Exact `auto_phys` Clade Partitions (`v7.2 / v7.3`, `n_levels=5`)

| Clade | `[(eff_thres, C, weight), ...]` |
|---|---|
| `Amniota50_exon64` *(post-fix = same tree, properly aligned)* | `[0.070(49):0.40, 0.140(47):0.20, 0.198(42):0.20, 0.280(30):0.20]` |
| `Gnathostomata50_exon64` | `[0.050(47):0.20, 0.077(44):0.40, 0.182(42):0.20, 0.280(34):0.20]` |
| `Mammalia50_exon64` *(post-fix = same tree, properly aligned)* | `[0.050(41):0.20, 0.077(39):0.40, 0.182(33):0.20, 0.280(22):0.20]` |
| `Drosophila50_exon64` *(post-fix = same tree, properly aligned)* | `[0.050(48):0.20, 0.077(39):0.20, 0.118(33):0.20, 0.182(27):0.20, 0.280(24):0.20]` |
| `Teleostei50_exon160` | `[0.071(49):0.20, 0.100(45):0.20, 0.141(39):0.20, 0.199(36):0.40]` |
| `Poaceae50_exon160` | `[0.050(44):0.20, 0.077(41):0.20, 0.118(36):0.20, 0.182(27):0.20, 0.280(17):0.20]` |
| `Aphididae25_exon160` | `[0.050(23):0.20, 0.077(21):0.20, 0.118(18):0.20, 0.182(16):0.20, 0.280(13):0.20]` |
| `Fabaceae50_exon160` | `[0.050(48):0.20, 0.077(46):0.20, 0.118(42):0.20, 0.182(37):0.20, 0.280(26):0.20]` |
| `Brassicaceae50_exon160` | `[0.050(47):0.20, 0.076(42):0.20, 0.116(35):0.20, 0.178(27):0.20, 0.271(16):0.20]` |
| `Hymenoptera50_exon160` | `[0.050(46):0.40, 0.118(42):0.20, 0.182(41):0.20, 0.280(36):0.20]` |
| `Cephalopoda14_exon160` | `[0.050(11):0.20, 0.077(10):0.20, 0.118(9):0.20, 0.182(8):0.20, 0.280(6):0.20]` |
| `Anura27_exon160` | `[0.050(24):0.20, 0.077(23):0.20, 0.118(21):0.20, 0.182(19):0.20, 0.280(17):0.20]` |
| `Araneae25_exon160` | `[0.076(24):0.20, 0.106(23):0.20, 0.146(22):0.20, 0.202(19):0.20, 0.280(15):0.20]` |
| `Nymphalidae48_exon160` | `[0.050(46):0.20, 0.077(43):0.20, 0.118(39):0.20, 0.182(33):0.20, 0.280(26):0.20]` |
| `Erebidae26_exon160` | `[0.182(25):0.50, 0.280(22):0.50]` |
| `Rosaceae31_exon160` | `[0.050(18):0.20, 0.059(16):0.20, 0.070(14):0.20, 0.083(12):0.20, 0.098(10):0.20]` |
