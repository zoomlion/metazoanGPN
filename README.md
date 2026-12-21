# metazoanGPN

Species-agnostic, reference-free **Axial MSA Transformer** for predicting
functional constraint from conserved non-coding element (CNE) alignments.

The model has no target species, no anchor column and no species-ID embedding.
Every species in an MSA is a valid query; species relationships enter through a
continuous tree-distance bias, ungapped per-species RoPE, and a presence mask.
Training uses symmetric masked-language modelling with hybrid column/token
masking, so one MSA block provides supervision for every present species.

## Results

`gnomad_balanced` rare-vs-common variants inside Gnathostomata CNEs
(14,083 variants; 662 held-out; 13,139 covered by the Amniota store):

| model | held-out | all-CNE | ref_ok |
|---|---|---|---|
| official GPN-Star V100 200M (calibrated) | **0.7600** | **0.7637** | **0.7621** |
| Axial Amniota (33.6M, raw) | 0.7374 | 0.7437 | **0.7541** |
| Axial Gnathostomata (33.6M, raw) | 0.7427 | 0.7437 | 0.7426 |
| phyloP100 | 0.6693 | 0.6610 | 0.6590 |
| phastCons100 | 0.6034 | 0.6020 | 0.5974 |

`ref_ok` is the fair same-subset comparison.  Axial models use 19–20 species,
CNE-only training and 40k steps; the official model is 200M parameters,
100-way genome-wide and calibrated.  Full artifacts and provenance are in
[`benchmark/results/README.md`](benchmark/results/README.md).

## Layout

```
src/metazoangpn/         # package: config, data, phylo, models, training, evaluation
scripts/                 # prepare_clade.sh + check.sh
configs/specs/           # CladeSpec files (species, anchor, layout)
configs/clades/          # per-clade input paths
configs/trees/           # tree files
benchmark/               # CNE VEP benchmark + durable comparison results
docs/                    # architecture + calibration notes
tests/                   # CPU smoke tests
repo/                    # pinned upstream gpn submodule (Tokenizer, official baselines)
```

## Install

CPU-side data pipeline (pixi):

```bash
pixi install
pixi run gpn-install
pixi run python -m pip install -e . --no-deps
```

GPU training node:

```bash
python -m venv .venv
.venv/bin/pip install -r requirements-gpu.txt
.venv/bin/pip install -e repo --no-deps
.venv/bin/pip install -e . --no-deps
```

Copy `config.local.example.yaml` to `config.local.yaml` and set `data_root`,
`output_root`, `venv` and `gpus`.

## Data

```bash
scripts/prepare_clade.sh Gnathostomata --spec configs/specs/Gnathostomata_ext64.json
```

This builds the packed MSA, 128 bp windows and TimeTree distances under
`$DATA_ROOT`.  See `scripts/prepare_clade.sh` for the available options.

## Training

```bash
torchrun --nproc_per_node=4 --standalone -m metazoangpn.training.train_mlm \
  --store "$DATA_ROOT/windows/Gnathostomata_ext64" \
  --phylo "$DATA_ROOT/prepared-phylo-dist/Gnathostomata_ext64" \
  --out outputs/axial-gnatho --steps 40000 --batch 8
```

## Multi-panel training

One shared Axial model can be trained on several clade panels (each sample keeps
its own N and D):

```bash
torchrun --nproc_per_node=4 --standalone -m metazoangpn.training.train_multi \
  --panels configs/panels/prototype4.yaml \
  --init-model outputs/axial-gnatho/model.pt \
  --out outputs/axial-multi4 --steps 80000 --batch 8 \
  --species-dropout 0.5
```

The held-out panel in the manifest is only used for zero-shot evaluation, e.g.:

```bash
python -m metazoangpn.evaluation.recovery \
  --model outputs/axial-multi4/model.pt \
  --store data-root/windows/Chondrichthyes_ext64 \
  --phylo data-root/prepared-phylo-dist/Chondrichthyes_ext64 \
  --dist-scale <value printed by training> \
  --out outputs/axial-multi4/lopo_chondrichthyes.json
```

## Evaluation

```bash
python -m metazoangpn.evaluation.vep \
  --model outputs/axial-gnatho/model.pt \
  --phylo "$DATA_ROOT/prepared-phylo-dist/Gnathostomata_ext64" \
  --elements "$DATA_ROOT/raw/Gnathostomata_genome" \
  --variants benchmark/data/processed/Gnathostomata/vep_inputs/gnomad_balanced.parquet \
  --out /tmp/gnomad_axial.parquet

python benchmark/scripts/10_build_comparison.py
```

## Data and model availability

Benchmark inputs are downloaded from the public `songlab` Hugging Face datasets
by `benchmark/scripts/02_fetch_benchmark_data.py`; raw genomes and CNE libraries
are not redistributed.  Final model weights are published on Hugging Face Hub
and archived with the paper release.  Local `data-root/` and `outputs/` are
git-ignored.

## Attribution

This is an independent, species-agnostic redesign inspired by GPN / GPN-Star
(Song Lab, UC Berkeley).  It is **not** the official GPN-Star implementation.
The pinned `repo/` submodule provides the upstream tokenizer and official
baselines; the Axial architecture, training objective and evaluation pipeline
are ours.  See `NOTICE` and `docs/architecture.md`.

## License

MIT for this repository.  The pinned `repo/` submodule is MIT (Song Lab, UC
Berkeley); see `repo/LICENSE`.
