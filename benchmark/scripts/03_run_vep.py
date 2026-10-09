"""Score every VEP input table with the CNE GPN-Star model (multi-GPU CLI)."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

BENCH = Path(__file__).resolve().parents[1]
ROOT = BENCH.parent
sys.path.insert(0, str(ROOT / "scripts"))
import paths  # noqa: E402

VEP_IN = BENCH / "data/processed/vep_inputs"
SCORES = BENCH / "results/scores"
DEFAULT_DATASETS = [
    "gnomad_balanced",
    "omim_traitgym",
    "ukb_finemapped_nc_traitgym",
    "clinvar_vs_benign",
    "cosmic",
    "ukb_finemapped_coding",
]


def run(dataset: str, gpus: int) -> None:
    clade = os.environ.get("GPN_CLADE", "Gnathostomata")
    source = VEP_IN / f"{dataset}.parquet"
    target = SCORES / f"{dataset}__ours.parquet"
    if not source.exists():
        raise SystemExit(f"missing VEP input: {source}")
    SCORES.mkdir(parents=True, exist_ok=True)
    command = [
        str(paths.venv_torchrun()),
        "--standalone",
        f"--nproc-per-node={gpus}",
        "--module",
        "gpn.cli",
        "star",
        "vep",
        "--input-path",
        str(source),
        "--msa-path",
        str(paths.data_root() / "prepared-msa" / clade),
        "--window-size",
        "128",
        "--model-path",
        str(paths.output_root() / f"gpn-star-25m-{clade}"),
        "--output-path",
        str(target),
        "--per-device-eval-batch-size",
        "64",
    ]
    print(f"== scoring {dataset} -> {target.name}")
    subprocess.run(
        command,
        check=True,
        cwd=str(ROOT),
        env=paths.subprocess_env(),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="*", default=DEFAULT_DATASETS)
    parser.add_argument("--gpus", type=int, default=None)
    args = parser.parse_args()
    gpus = args.gpus if args.gpus is not None else paths.nproc()
    for dataset in args.datasets:
        run(dataset, gpus)


if __name__ == "__main__":
    main()
