# GPN clade training

Portable, multi-machine setup for preparing element-level CNE alignments and
training **GPN-Star** (25M) models on arbitrary clades / reference species.

The upstream model code lives in the pinned [`repo/`](repo) submodule
(`songlab-cal/gpn`). Everything in this repository is the local data pipeline,
training profiles, and benchmark harness around it.

## Layout

```
.
├── repo/                         # git submodule: songlab-cal/gpn (pinned)
├── scripts/                      # data pipeline + portable launchers
│   ├── common.py                 # species/reference constants (Gnathostomata)
│   ├── cne_to_zarr.py            # element FASTA -> reference-indexed MSA zarr
│   ├── build_windows.py          # element FASTA -> 128bp interval dataset
│   ├── tree_to_phylo_dist.py     # tree -> pairwise.npy / in_clade.npy
│   ├── validate.py               # end-to-end sanity checks
│   ├── paths.py                  # resolve data/output/venv roots per machine
│   ├── render_config.py          # render profile template -> concrete YAML
│   ├── setup_env.sh              # create .venv and install dependencies
│   ├── prepare_clade.sh          # run the pipeline for one clade
│   └── train_clade.sh            # render config + torchrun training
├── configs/
│   ├── clades/<clade>.yaml       # per-clade inputs (element zip + tree)
│   ├── profiles/*.yaml.tmpl      # training profile templates (placeholders)
│   └── _generated/               # rendered configs (git-ignored)
├── benchmark/                    # per-clade human VEP benchmark pipeline
├── config.local.example.yaml     # copy to config.local.yaml and edit
├── requirements.in / .lock       # Python dependencies (source of truth)
├── run_3gpu.sh                   # thin wrapper over scripts/train_clade.sh
├── PIPELINE.md                   # data contract details
└── SETUP.md                      # environment notes
```

## Machine setup

```bash
# 1. Get the code + upstream model library
git clone <this-repo> GPN && cd GPN
git submodule update --init --recursive

# 2. Configure this machine (data/output roots, venv, GPUs)
cp config.local.example.yaml config.local.yaml   # edit paths

# 3. Enable the local git guards (rejects staged files > 50 MB)
git config core.hooksPath .githooks

# 4. Build the environment (rebuild per machine; never copy .venv)
scripts/setup_env.sh

# 5. Verify
.venv/bin/python -c "import torch, gpn; print(torch.__version__, torch.cuda.is_available())"
scripts/check.sh   # python + shell syntax
```

`.venv/` is **not** relocatable and is never committed — always rebuild it with
`scripts/setup_env.sh` on each machine. Paths in `config.local.yaml` are the only
machine-specific settings.

## Data and outputs

Everything large lives under the roots configured in `config.local.yaml`
(`data_root`, `output_root`) and is git-ignored:

```
${data_root}/raw/<clade>/<clade>_element_cne.fas.zip   # input alignment
${data_root}/raw/<clade>/<tree>.mod|.nwk               # input tree
${data_root}/prepared-msa/<clade>/<N>.zarr             # MSA zarr + <N>/all.zarr
${data_root}/prepared-dataset/<clade>/                 # train/validation parquet
${data_root}/prepared-phylo-dist/<clade>/              # pairwise/in_clade
${output_root}/gpn-star-25m-<clade>/                   # checkpoints + logs
```

Large checkpoints (weights, optimizer state) are never committed and are not
suitable for GitHub; host them externally when they must leave the machine
(e.g. Hugging Face Hub or internal object storage).

Which element zip and which tree are used is declared per clade in
`configs/clades/<clade>.yaml` (paths are templates over `${DATA_ROOT}`), so
switching clade never requires editing scripts.

## Pipeline (one clade)

```bash
scripts/prepare_clade.sh <clade>          # zip -> zarr + dataset + phylo + validate
scripts/train_clade.sh  <clade>           # render profile + 3-GPU training
scripts/train_clade.sh  <clade> configs/profiles/star-25m-smoke.yaml.tmpl
```

See [`PIPELINE.md`](PIPELINE.md) for the exact input/output contracts and
[`SETUP.md`](SETUP.md) for environment details.
