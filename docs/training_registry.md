# PhyloAxial Training Registry (All 16 Clades)

Canonical tracking table for all `PhyloAxial` (`CladeAxialMSA`, `34.33M` params) clade models across `gpu0` (4× RTX 3090, `eff_b=256`, `~250 win/s` at `T=16`) and `gpu1` (3× RTX 3090, `eff_b=192`, `~187 win/s` at `T=16`).

- **v7.2 recipe** (archived, commit `f374c3c`): `--clade-mode auto_phys` (`min_thres=0.05`, `max_thres=0.28`, `min_clade_frac=0.30`, `n_levels=5`, multiplicity weights), `--evo-ctx-version 4` (18-dim: adds hollow ungapped bounded `p_slow = P(r<=0.12)` `env15/env31/hicons31`). Archived after `Amniota50 v7.2` (`COSMIC −1.16 pp`) and `Drosophila50 v7.2` (`COSMIC −2.11 pp`) both regressed on Mean AP.
- **`v7.3` recipe** (current): keeps `--clade-mode auto_phys` (`+3.20 pp` pure backbone `head(LN(h))` gain on `Amn50`, `+0.57 pp` ClinVar & `+0.89 pp` OMIM on `Dros50`), reverts `--evo-ctx-version 3` (15-dim, matching `Fab50`/`Brass50`/`Hymen50 v7.1`). Existing on-disk dirs named `*_v72_v3` correspond to `v7.3` (kept unmoved while queues run).
- **v7.1 recipe** (legacy pre-v7.2): `--clade-mode ratio (0.9,0.8,0.68,0.5)`, `--evo-ctx-version 3` (15-dim).
- **Human 5-BM**: `multiz100way`, `n=86,068`, `ct=0.20`, `α=0.5`, unified `−LLR` (ClinVar/COSMIC/OMIM) and `abs(LLR)` (UKB_cod/UKB_nc).

## 1. Active & Completed Models

| Clade | Kingdom | N | Data | Exon / CNE train win | Track mix | Version | T / eff_b / steps | Win ep / CNE ep | `best_val` | Checkpoint path | 5-BM Mean AP / AUROC (α=0.5) | Status |
|---|---|---:|---|---|---|---|---|---|---|---|---|---|
| `Amniota50` | Vertebrata | 50 | `160` | 3.16M / 1.32M (+0.28M prom/utr) | 0.54/0.34/0.06/0.06 | `v7.1` | 16 / 192 / 30,000 | 1.21 / 1.48 | 0.1602 | `gpu1:checkpoints/amniota50_phylo_axial_v71` | 0.4831 / 0.7899 | Done (baseline) |
| **`Amniota50`** | Vertebrata | 50 | `160` | 3.16M / 1.32M | 0.55/0.45 | **`v7.2`** | 16 / 256 / 22,500 | 1.29 / 1.96 | **0.1411** | `gpu0:checkpoints/amniota50_phylo_axial_v72` | 0.4771 / 0.7881 *(ClinVar=0.8955, head(h)=0.6866 +3.2pp, but -0.60pp vs v7.1)* | Done (`v7.2` audit) |
| `Fabaceae50` | Plantae | 50 | `160` | 2.43M / 0.64M (no `Glycine_max`) | 0.60/0.40 | `v7.1` | 16 / 256 / 30,000 | 2.51 / 4.84 | 0.1583 | `gpu0:checkpoints/fabaceae50_phylo_axial_v71` | **0.4907 / 0.7910** | Done (keep) |
| `Brassicaceae50` | Plantae | 50 | `160` | 2.58M / 1.17M | 0.60/0.40 | `v7.1` | 16 / 256 / 30,000 | 2.05 / 2.62 | 0.1112 | `gpu0:checkpoints/brassicaceae50_phylo_axial_v71` | 0.4808 / 0.7898 | Done (keep) |
| `Hymenoptera50` | Insecta | 50 | `160` | 1.25M / 0.32M | 0.60/0.40 | `v7.1` | 16 / 240 / 30,000 | 4.59 / 8.94 | 0.1729 | `gpu0:checkpoints/hymenoptera50_phylo_axial_v71` | 0.4650 / 0.7889 | Done (keep) |
| `Drosophila50` | Insecta | 50 | `64` | 0.82M / 1.04M | 0.50/0.50 | `v6` | — | — | — | `gpu1:checkpoints/drosophila50_phylo_axial` | 0.4801 / 0.7898 | Done (baseline) |
| **`Drosophila50`** | Insecta | 50 | `64` | 0.82M / 1.04M | 0.50/0.50 | **`v7.2`** | 16 / 192 / 18,000 | 1.86 / 1.67 | **0.0623** | `gpu1:checkpoints/drosophila50_phylo_axial_v72` | 0.4779 / 0.7901 *(ClinVar=0.8921 +0.57pp, OMIM=0.6987 +0.89pp, COSMIC=0.3484 -2.11pp)* | Done (`v7.2` audit) |
| `Cephalopoda14` | Mollusca | 14 | `160` | 1.03M / 0.17M | 0.60/0.40 | `v7.1` | 14 / 240 / 15,000* | 2.99 / 8.36 | 0.2178 | `gpu1:checkpoints/cephalopoda14_phylo_axial_v71` | — | Early-stopped @15k (`VERSION_NOTE.txt`) |
| **`Teleostei50`** | Vertebrata | 50 | `160` | 3.12M / 1.49M | 0.55/0.45 | **`v7.3`** | 16 / 256 / 21,000 | 1.17 / 1.63 | **0.1496** | `gpu0:checkpoints/teleostei50_phylo_axial_v72_v3` *(v7.3)* | 0.4669 / 0.7889 *(CV=0.8958, COS=0.3389, UKBc=0.2405, OMIM=0.6654, UKBnc=0.1936)* | **Done & eval'd** |
| **`Mammalia50`** | Vertebrata | 50 | `64` | 1.42M / 0.46M | 0.55/0.45 | **`v7.3`** | 16 / 192 / 18,000 | 1.84 / 3.41 | **0.1044** | `gpu1:checkpoints/mammalia50_phylo_axial_v72_v3` *(v7.3)* | 0.4697 / 0.7830 *(CV=0.8942, COS=0.3753, UKBc=0.2310, OMIM=0.6570, UKBnc=0.1909)* | **Done & eval'd** |
| **`Gnathostomata50`** | Vertebrata | 49 | `64` | 1.54M / 0.22M | 0.65/0.35 | **`v7.3`** | 16 / 192 / 16,000 | 1.75 / 4.98 | **0.1368** | `gpu1:checkpoints/gnathostomata50_phylo_axial_v72_v3` *(v7.3)* | 0.4770 / 0.7842 *(CV=0.8934, COS=0.3837, UKBc=0.2438, OMIM=0.6702, UKBnc=0.1939)* | **Done & eval'd** |
| **`Poaceae50`** | Plantae | 50 | `160` | 2.49M / 1.39M (incl. rice) | 0.55/0.45 | **`v7.3`** | 16 / 256 / 19,000 | 1.25 / 1.58 | **0.1298** | `gpu0:checkpoints/poaceae50_phylo_axial_v72_v3` *(v7.3)* | **0.4840 / 0.7901** *(CV=0.9024, COS=0.3848, UKBc=0.2603 #1, OMIM=0.6831, UKBnc=0.1892)* | **Done & eval'd** |

## 2. Approved Next Batch: Plan ① + ② (6 Clades, Deadline-Optimized for Tomorrow 12:00 CST)

Following **two independent `v7.2` (`evo_v4`) audits** — `Amniota50 v7.2` (`−0.60 pp` AP, `COSMIC −1.16 pp`, `head(LN(h)) +3.20 pp`) and `Drosophila50 v7.2` (`−0.22 pp` AP, `COSMIC −2.11 pp`, `ClinVar +0.57 pp`, `OMIM +0.89 pp`) — both **`gpu0`** (`scripts/run_queue_gpu0_autophys_v3.sh`) and **`gpu1`** (`scripts/run_queue_gpu1_autophys_v3.sh`) run **`v7.3`** (`--clade-mode auto_phys --evo-ctx-version 3`; on-disk paths keep `*_v72_v3` suffix so active queues aren't disturbed):
- **`gpu0`** pivoted at `Teleostei50 step 400`.
- **`gpu1`** let `Drosophila50 v7.2` finish as the 2nd datapoint, then pivoted at `Mammalia50 step 1,200` (saving 9.2 h on `Mammalia50` + `Gnathostomata50`).

| Priority | Clade | Action | Data | Exon / CNE train win | Track mix | Node / `eff_b` | Steps / Warmup | Win ep / CNE ep | Planned window (CST) |
|---|---|---|---|---|---|---|---|---|---|
| ① | `Drosophila50` | `v6 → v7.2` (archived `evo_v4`) | `exon64/cne64` | 818,804 / 1,042,954 | 0.50 / 0.50 | `gpu1` / 192 | **18,000** / 1,200 | 1.86 / 1.67 | `20:52 → 02:03` (`DONE`) |
| ① | `Mammalia50` | `v5 → v7.3` (`auto_phys + evo_v3`) | `exon64/cne64` | 1,418,032 / 456,308 | 0.55 / 0.45 | `gpu1` / 192 | **18,000** / 1,200 | 1.84 / 3.41 | `02:30 → 07:39` (`DONE`) |
| ① | `Gnathostomata50` | `v5 → v7.3` (`auto_phys + evo_v3`) | `exon64/cne64` | 1,539,476 / 216,092 | 0.65 / 0.35 | `gpu1` / 192 | **16,000** / 1,050 | 1.75 / 4.98 | `07:40 → 12:23` (`DONE`) |
| ② | `Teleostei50` | New `v7.3` (`auto_phys + evo_v3`) | `exon160/cne160` | 3,122,432 / 1,488,208 | 0.55 / 0.45 | `gpu0` / 256 | **21,000** / 1,400 | 1.17 / 1.63 | `23:58 → 06:06` (`DONE`) |
| ② | `Poaceae50` | New `v7.3` (`auto_phys + evo_v3`, incl. rice) | `exon160/cne160` | 2,490,358 / 1,385,380 | 0.55 / 0.45 | `gpu0` / 256 | **19,000** / 1,250 | 1.25 / 1.58 | `06:07 → 11:25` (`DONE`) |
| ② | `Aphididae25` | New `v7.3` (`auto_phys + evo_v3`, CpG_OE 1.99) | `exon160/cne160` | 1,367,792 / 1,863,720 | 0.50 / 0.50 | `gpu0` / 256 | **19,000** / 1,250 | 1.51 / 1.30 | `11:26 → ~16:20` (`~4.9 h`) |

- **By `12:23 CST` today**: `Amniota50 v7.2` + `Drosophila50 v7.2` + `Mammalia50 v7.3` + `Gnathostomata50 v7.3` + `Teleostei50 v7.3` + `Poaceae50 v7.3` (**6 updated/new models complete**); `Aphididae25 v7.3` finishes ~16:20 (`gpu0` fully done!).

## 3. Deferred / Optional Clades (Ready on `gpu0`)

| Tier | Clade | N | Exon / CNE train win | `CpG_OE` range | Suggested steps (@b256) | Est. `gpu0` (4c) |
|---|---|---:|---|---|---|---|
| T2 | `Anura27` | 27 | 2.82M / 2.88M (5.70M) | 0.306–0.596 | 24,000 | 6.8 h |
| T2 | `Araneae25` | 25 | 1.74M / 0.82M (2.56M) | 0.752–0.917 | 16,000 | 4.6 h |
| T3 | `Nymphalidae48` | 48 | 1.76M / 1.05M (2.81M) | 1.009–1.247 | 18,000 | 5.1 h |
| T3 | `Erebidae26` | 26 | 1.73M / 3.06M (4.79M) | 0.964–1.098 | 21,000 | 6.0 h |
| T3 | `Rosaceae31` | 31 | 2.23M / 2.20M (4.43M) | 0.519–0.797 | 21,000 | 6.0 h |

## 4. Exact `auto_phys` Clade Partitions (`v7.2 / v7.3`, `n_levels=5`)

| Clade | `[(eff_thres, C, weight), ...]` |
|---|---|
| `Amniota50_exon64` | `[0.070(49):0.40, 0.140(47):0.20, 0.198(42):0.20, 0.280(30):0.20]` |
| `Gnathostomata50_exon64` | `[0.050(47):0.20, 0.077(44):0.40, 0.182(42):0.20, 0.280(34):0.20]` |
| `Mammalia50_exon64` | `[0.050(41):0.20, 0.077(39):0.40, 0.182(33):0.20, 0.280(22):0.20]` |
| `Drosophila50_exon64` | `[0.050(48):0.20, 0.077(39):0.20, 0.118(33):0.20, 0.182(27):0.20, 0.280(24):0.20]` |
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
