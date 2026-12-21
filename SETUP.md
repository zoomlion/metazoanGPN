# Environment setup (portable, multi-machine)

The virtual environment is **not** committed and is **not** relocatable: it
embeds absolute paths and is tied to one machine's Python/CUDA. Rebuild it on
every machine with `scripts/setup_env.sh`.

## Layout

```
~/project/GPN/
├── repo/                  # git submodule: songlab-cal/gpn (pinned)
├── scripts/               # data pipeline + {paths,render_config}.py + *.sh
├── configs/
│   ├── clades/            # per-clade input manifests (element zip + tree)
│   └── profiles/          # training profile templates
├── benchmark/scripts/     # VEP benchmark pipeline
├── config.local.yaml      # per-machine roots (copy from .example; git-ignored)
├── requirements.in/.lock  # single source of truth for dependencies
└── .venv/                 # created by setup_env.sh (git-ignored)
```

## First run on a machine

```bash
git submodule update --init --recursive
cp config.local.example.yaml config.local.yaml   # edit data_root/output_root/venv/gpus
scripts/setup_env.sh
```

`setup_env.sh` runs `python -m venv .venv`, installs `requirements.lock`
(includes `torch==2.6.0`, CUDA 12.4 build on Linux), then `pip install -e repo`.

### CPU-only hosts with an old glibc (e.g. CentOS 7, glibc 2.17)

Recent PyPI wheels for `numpy`/`pandas`/`pyarrow` require `manylinux_2_28`, so
`pip install -r requirements.lock` falls back to source builds and fails. Use the
conda-forge environment instead:

```bash
pixi install            # creates .pixi/envs/default from pixi.toml
pixi run gpn-install    # editable gpn + pip-only deps (CPU torch comes from conda)
pixi run verify
# config.local.yaml: venv: ./.pixi/envs/default
```

`pixi.toml` is the source of truth for the CPU pipeline environment; the GPU
node can keep using `scripts/setup_env.sh` and `.venv`.

## Verify

```bash
.venv/bin/python -c "import torch, gpn; print(torch.__version__, torch.cuda.is_available(), torch.cuda.device_count())"
.venv/bin/gpn --help
cd repo && ../.venv/bin/python -m pytest -q     # offline tests
```

Two failures are expected on a CUDA host and are **not** caused by this project:
`test_scientific_fixtures.py::test_baseline_generator_rejects_a_gpn_import_outside_the_checkout`
(needs an editable gpn install), and
`test_training_recipes.py::test_star_collator_masks_cuda_tensors`
(upstream compares `torch.device("cuda")` with `cuda:0`; skipped on CPU-only CI).
Run with `PYTHONPATH=src` from `repo/` to clear the first.

## Data and outputs

All large artifacts live under the roots in `config.local.yaml`; see
`README.md` for the directory layout. Nothing under `data_root`/`output_root`
is committed.

## GPU usage

GPU list and worker count come from `config.local.yaml` (`gpus: "1,2,3"`), not
from the launcher. GPU 0 is intentionally left free by default.

```bash
./run_3gpu.sh                       # clade Gnathostomata, default 25M profile
./run_3gpu.sh <clade>               # a specific clade
./run_3gpu.sh <clade> configs/profiles/star-25m-smoke.yaml.tmpl
# equivalent:
scripts/train_clade.sh <clade> [profile-template]
```

## Notes

- Standalone evaluation must NOT use `bf16_full_eval: true` (converts the whole
  model to bf16 and hits float32 time-encoding ops). Use `bf16: true` (autocast)
  or plain fp32. The shipped profiles already set `bf16_full_eval: false`.
- Per-device batch 32 peaks around ~20 GB on a 24 GB RTX 3090 with
  `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (set by the launcher).
