# GPN-Star data pipeline (for a new species/clade)

Reusable scripts in `scripts/` prepare an element-level multiple alignment (e.g. CNEs)
for GPN-Star training/inference. Replace the vertebrate paths/names with your clade.

## Input contract (element FASTA)

- One `.fas.gz`/zip; blocks separated by `###`; each block = one element alignment.
- Headers: `Species.Accession<+/-:start-end>` with **1-based inclusive** coordinates.
  A placeholder `ref` row may exist and is ignored.
- **All rows are written in one common alignment orientation with homologous same
  bases at aligned columns.** The per-row `+/-` sign records provenance only; it is
  NOT the text orientation.
- Every species in a block must be unique (duplicate species rows are skipped).

## Output contract (GPN-Star)

| Artifact | Layout |
|---|---|
| MSA zarr | `prepared-msa/<clade>/<N>.zarr` + symlink `<N>/all.zarr -> ../N.zarr`; one array per `ref` scaffold named `ref_<scaffold>`, shape `(scaffold_len, N)` dtype `S1` (`A/C/G/T/-`, fill `-`); column 0 = the clade's **anchor species** (see below); arrays are sized to the highest observed coordinate and grown lazily |
| Phylo assets | `prepared-phylo-dist/<clade>/{pairwise.npy,in_clade.npy}`; species order identical to the zarr; `pairwise` (N,N) float32, `in_clade` (N,); clade_thres default 0.2 |
| Dataset | `prepared-dataset/{train,validation}.parquet`; 128 bp windows, stride 64, both strands; columns `chrom,start,end,strand,lowercase,phyloP,phastCons`; element-level 95/5 split |

## Reference-free layout (current)

The element alignments carry an ungapped `ref` skeleton row per block
(`>ref.<scaffold><strand>:start-end`). That row **defines the frame only**: it
gives the scaffold id and coordinates, and it is pruned before anything is
written — it is never part of the training matrix.

- Species = every non-`ref` species in the alignment; the union defines `N`.
- Column 0 = the **anchor species** chosen by `scripts/detect_spec.py`
  (present in the most blocks, fewest gaps). It only fixes column order; it is
  not a reference genome.
- Every alignment column is kept (the skeleton has no gaps, so nothing is
  dropped); species missing from a block become all-gap columns.
- `chrom` = `ref_<scaffold>` and `start/end` are skeleton coordinates; no
  external `.fai` or chromosome-size table is required.
- Species, anchor and phylo settings live in `configs/specs/<clade>.json`.
- Without a species tree, `scripts/timetree_to_phylo_dist.py` fills `pairwise`/
  `in_clade` from TimeTree MRCA ages (`d = 2*(T_root - t)*rate`).

The legacy human-coordinate mode (reference species row as frame, dropping
columns where it has gaps) remains available through the old API and is still
what the human VEP benchmark uses.

## Legacy reference-frame rule (human mode)

The reference row's strand decides the transform for the **whole block**:
- reference `+` → store rows as written;
- reference `-` → reverse column order **and complement every species**.
Never complement per species by its own sign (that was a bug here: ~half of all
non-reference characters became anti-sense).

Also beware the coordinate anchor: for minus-strand references the ascending
reference coordinate starts at `start - 1` (not `end - 1`).

## Run order

The portable entry point reads the per-clade inputs from
`configs/clades/<clade>.yaml` and the machine roots from `config.local.yaml`
(see `README.md`). It writes everything under `${data_root}/` and creates the
`<N>/all.zarr` symlink automatically:

```bash
scripts/prepare_clade.sh <clade>      # runs all four steps below
```

Under the hood (or to run steps individually):

```bash
python scripts/cne_to_zarr.py <elements.zip> <data_root>/prepared-msa/<clade>/<N>.zarr
mkdir -p <data_root>/prepared-msa/<clade>/<N>
ln -sfn ../<N>.zarr <data_root>/prepared-msa/<clade>/<N>/all.zarr
python scripts/build_windows.py <elements.zip> <data_root>/prepared-dataset/<clade>
python scripts/tree_to_phylo_dist.py <tree.nwk|.mod> <data_root>/prepared-phylo-dist/<clade>
python scripts/validate.py --msa-root <data_root>/prepared-msa/<clade> \
  --dataset <data_root>/prepared-dataset/<clade> \
  --phylo-dist <data_root>/prepared-phylo-dist/<clade>
```

## Sanity checks to repeat for a new clade

- Reference column: compare stored reference bases with an external variant set
  (e.g. gnomAD-style `chrom,pos,ref`); expect ~100% match.
- Orientation table: stored identity between the reference and every other species,
  grouped by `(ref_strand, species_strand)`; all four groups should be similar
  (conservation level), never ~0 for opposite-strand groups.
- `scripts/validate.py` must pass.

## Training config

Use the profile templates in `configs/profiles/` (do not hardcode absolute
paths). Render a concrete YAML for the clade, then train:

```bash
scripts/train_clade.sh <clade> configs/profiles/star-25m.yaml.tmpl
```

The template placeholders (`${DATA_ROOT}`, `${OUTPUT_ROOT}`, `${CLADE}`,
`${CLADE_THRES}`) are resolved by `scripts/render_config.py` into
`configs/_generated/`. `clade_thres` must match the value used when building the
phylo assets.
