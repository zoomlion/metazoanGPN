# Infrastructure & Data Locations

Verified inventory of the two nodes and external datasets used by `metazoanGPN`.
(Last verified: 2026-12-21.)

## Nodes

| Role | Host | Repo Path | Notes |
|---|---|---|---|
| **Primary base** (code, GPU training, eval, GitHub push) | `12.12.12.50` | `/public/home/zhengjiangmin/project/GPN` | 4× RTX 3090; pushes to GitHub via HTTP proxy `http://127.0.0.1:17897` (`ssh.github.com:443` + `nc -X connect`) |
| **Eco server** (CPU/PBS data prep, large storage) | `12.12.12.153` (`admin2`) | `/public/home/zhengjiangmin/project/GPN` | PBS batch jobs (`scripts/pbs/*.pbs`), `mmseqs`, `famsa`, `CNEX`, raw genome/CNE archives |

## Primary Base (`12.12.12.50`) Local Datasets

- `data-root/raw/multiz100way/99.zarr.tar.gz` — 40 GB official 100-way vertebrate alignment archive (for fair same-species comparisons vs GPN-Star V100).
- `data-root/windows/` — pre-exported 128 bp window stores (`Gnathostomata_ext64`, `Amniota_ext64_new`, `Amniota_exon64`, `Amniota_exon64_ho`, `Amniota_mix64_all`, etc.).
- `outputs/` — curated best checkpoints (`axial-exon64-ho`, `axial-mix64-full-80k`, `axial-mix64-cladebal-80k`, `axial-amniota-colw-80k`, `axial-amniota`, `axial-gnatho`, `axial-multi4`).

## Eco Server (`12.12.12.153`) Data Directories

### 1. Per-clade Genome, GFF, Protein & Tree (used by `scripts/pbs/prep_clade_*.pbs`)

Root: `/data01/zhengjiangmin/project/CNEfinding/CNET_pbs/<CLADE>/`

| Asset | Path |
|---|---|
| Genomes | `data/Genomes/` (raw downloads in `data/rawGenomes/`) |
| Annotations (GFF) | `data/Gff/` |
| Longest-transcript GFF | `data/Longest_Gff/` |
| Proteomes (for `mmseqs` RBH) | `data/Pep/` |
| Species tree / `.mod` | `data/ref_tree.nwk` and `results/curve/10/local.mod` |

### 2. Master Genome & Annotation Pool (for expanding species)

Root: `/data01/zhengjiangmin/Source/Genomes/All_Genomes/`

- Sharded raw assemblies: `All_1_2000/`, `All_2001_4000/`, `All_4001_6000/`, `All_6001_8000/`, `All_8001_9523/`
- Curated / annotated pool: `Needed_genomes/`
  - `renamed/` (species-renamed genomes)
  - `Annotation/` (annotations & BUSCO/ASTRAL trees)
  - `miniprot_gff/` (miniprot GFFs)
  - `2CDS/` (CDS extraction)
  - `GCAGCF.list`, `clades.nwk`

### 3. CNE Libraries (177 clades)

| Version | Path | Date | Notes |
|---|---|---|---|
| Base CNEs | `/data01/wangkun/projects/macroevolution/all_cnes/filtered_results/<CLADE>/element_cne.fas` | Jul 2025 | Referenced by `scripts/pbs/prep_clade_cne.pbs` |
| Re-filtered CNEs | `/data01/wangkun/projects/macroevolution/all_cnes_filter_20251021/filtered_results/<CLADE>/` | Oct 2025 | Symlinked from `12.12.12.153:/public/home/zhengjiangmin/project/GPN/data-root/raw/<CLADE>` |

### 4. CNEX Tool & Related Runs

| Item | Path | Status (2026-12-21) |
|---|---|---|
| **CNEX installation** | `/public/home/zhengjiangmin/Software/CNEX/` | Executable `cnex`, binaries in `bin/{assemble,mertable,validate}` rebuilt **2026-12-21** with GCC 14.2.0 (`deseq2`) + `zlib-ng` (multi-threaded `mertable -t`) |
| **Git remote / HEAD** | `https://github.com/zoomlion/CNEX.git` | `005cd86` (updated in place from `d3b499e` on **2026-12-21**; includes P0–P4 acceleration suite) |
| **Example PBS pipeline** | `/public/home/zhengjiangmin/project/lifeSpan/scripts/01_cnex/pbs/` | Calls `$CNEX pipeline ... --mers <clade>.mertable --type genome -t 8 -j 8 --trim` (**rebuild `.mertable` from each clade's own CNE MSA; do not reuse across clades**) |
| **Example CNEX outputs** | `/public/home/zhengjiangmin/project/lifeSpan/results/01_cnex/` | `mammals/` (Dec 5, 2026) |
| **Other CNEX expansion dir** | `/data01/wangkun/projects/macroevolution/modeX_cnex_expansion_20261122/` | Nov 23, 2026 |

> Note: Freshness of `/public/home/zhengjiangmin/Software/CNEX` against `origin` was not verified over the network; local commit `d3b499e` is dated **2026-10-22**.
