"""Validate the prepared MSA, dataset, and phylogenetic assets end to end."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from datasets import load_dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import N_SPECIES, SPECIES  # noqa: E402
from gpn.star.data import GenomeMSA  # noqa: E402
from gpn.star.utils import find_directory_sum_paths  # noqa: E402

EXPECTED_COLUMNS = [
    "chrom",
    "start",
    "end",
    "strand",
    "lowercase",
    "phyloP",
    "phastCons",
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--msa-root", default="prepared-msa/Gnathostomata")
    parser.add_argument("--dataset", default="prepared-dataset")
    parser.add_argument("--phylo-dist", default="prepared-phylo-dist/Gnathostomata")
    args = parser.parse_args()

    failures: list[str] = []

    def check(condition: bool, message: str) -> None:
        if not condition:
            failures.append(message)

    species_file = Path(args.msa_root) / str(N_SPECIES) / "species.txt"
    if species_file.is_file():
        check(
            species_file.read_text().split() == SPECIES,
            "species.txt order differs from scripts/common.py",
        )

    paths = find_directory_sum_paths(args.msa_root)
    check(list(paths) == [N_SPECIES], f"unexpected MSA species counts: {list(paths)}")
    msa = GenomeMSA(paths[N_SPECIES], n_species=N_SPECIES, in_memory=False)
    chroms = set(msa.data)

    pairwise = np.load(Path(args.phylo_dist) / "pairwise.npy")
    in_clade = np.load(Path(args.phylo_dist) / "in_clade.npy")
    check(pairwise.shape == (N_SPECIES, N_SPECIES), f"pairwise shape {pairwise.shape}")
    check(in_clade.shape == (N_SPECIES,), f"in_clade shape {in_clade.shape}")
    check(np.allclose(pairwise, pairwise.T), "pairwise not symmetric")
    check(np.all(np.diag(pairwise) == 0), "pairwise diagonal not zero")
    check(np.isfinite(pairwise).all() and np.isfinite(in_clade).all(), "non-finite phylo")

    dataset = load_dataset(args.dataset)
    check(set(dataset) == {"train", "validation"}, f"splits: {list(dataset)}")
    totals = {}
    for split in dataset:
        ds = dataset[split]
        check(ds.column_names == EXPECTED_COLUMNS, f"{split} columns {ds.column_names}")
        check(
            set(ds["chrom"]) <= chroms,
            f"{split} has chromosomes missing from the MSA store",
        )
        lengths = np.asarray(ds["end"]) - np.asarray(ds["start"])
        check(bool((lengths == 128).all()), f"{split} window lengths != 128")
        totals[split] = len(ds)

    sample = dataset["train"][:16]
    msa_batch = msa.get_msa_batch(
        sample["chrom"], sample["start"], sample["end"], sample["strand"], tokenize=True
    )
    check(
        msa_batch.shape == (16, 128, N_SPECIES),
        f"MSA batch shape {msa_batch.shape}",
    )
    non_gap = float((msa_batch != 0).mean())
    check(non_gap > 0.05, f"MSA sample almost empty (non-gap {non_gap:.3f})")

    strand_map: dict[tuple[str, int], dict[str, list[bool]]] = {}
    rows = dataset["train"][:400]
    for chrom, start, strand, lower in zip(
        rows["chrom"], rows["start"], rows["strand"], rows["lowercase"], strict=True
    ):
        strand_map.setdefault((chrom, start), {})[strand] = lower
    pairs_checked = 0
    for (chrom, start), strands in list(strand_map.items())[:100]:
        if "+" in strands and "-" in strands:
            check(
                strands["-"] == list(reversed(strands["+"]))
                or strands["-"] == strands["+"][::-1],
                f"minus-strand lowercase not reversed at {chrom}:{start}",
            )
            pairs_checked += 1

    print(f"MSA chroms: {len(chroms)}, dataset: {totals}")
    print(f"sample MSA non-gap fraction: {non_gap:.3f}; strand pairs checked: {pairs_checked}")
    print(f"pairwise max: {pairwise.max():.4f}; in_clade max: {in_clade.max():.4f}")
    if failures:
        print("\nFAILURES:")
        for failure in failures:
            print("  -", failure)
        raise SystemExit(1)
    print("\nALL CHECKS PASSED")


if __name__ == "__main__":
    main()
