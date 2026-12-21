"""Validate prepared MSA, dataset, and phylogenetic assets for one clade.

Reference-free layout: species come from the clade's CladeSpec (the synthetic
``ref`` skeleton is pruned), so nothing here assumes human chromosomes.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from datasets import load_dataset

from gpn.star.data import GenomeMSA  # noqa: E402
from gpn.star.utils import find_directory_sum_paths  # noqa: E402
from metazoangpn.data.specs import resolve_spec  # noqa: E402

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
    parser.add_argument("--clade", required=True)
    parser.add_argument("--spec", type=Path)
    parser.add_argument("--msa-root", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--phylo-dist", type=Path, required=True)
    args = parser.parse_args()

    spec = resolve_spec(args.clade, args.spec)
    n_species = spec.n_species
    failures: list[str] = []

    def check(condition: bool, message: str) -> None:
        if not condition:
            failures.append(message)

    species_file = args.msa_root / str(n_species) / "species.txt"
    if not species_file.is_file():
        species_file = args.msa_root / "species.txt"
    if species_file.is_file():
        check(
            species_file.read_text().split() == spec.species,
            "species.txt order differs from the CladeSpec",
        )
    else:
        failures.append(f"missing species.txt: {species_file}")

    paths = find_directory_sum_paths(args.msa_root)
    check(list(paths) == [n_species], f"unexpected MSA species counts: {list(paths)}")
    if list(paths) != [n_species]:
        print("\nFAILURES:")
        for failure in failures:
            print("  -", failure)
        raise SystemExit(1)

    msa = GenomeMSA(paths[n_species], n_species=n_species, in_memory=False)
    chroms = set(msa.data)
    check(len(chroms) > 0, "MSA store has no arrays")

    pairwise = np.load(args.phylo_dist / "pairwise.npy")
    in_clade = np.load(args.phylo_dist / "in_clade.npy")
    check(pairwise.shape == (n_species, n_species), f"pairwise shape {pairwise.shape}")
    check(in_clade.shape == (n_species,), f"in_clade shape {in_clade.shape}")
    check(np.allclose(pairwise, pairwise.T), "pairwise not symmetric")
    check(np.all(np.diag(pairwise) == 0), "pairwise diagonal not zero")
    check(np.isfinite(pairwise).all() and np.isfinite(in_clade).all(), "non-finite phylo")

    dataset = load_dataset(str(args.dataset))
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
        check(bool((np.asarray(ds["start"]) >= 0).all()), f"{split} negative starts")
        totals[split] = len(ds)

    sample = dataset["train"][:16]
    msa_batch = msa.get_msa_batch(
        sample["chrom"], sample["start"], sample["end"], sample["strand"], tokenize=True
    )
    check(
        msa_batch.shape == (16, 128, n_species),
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

    print(f"clade: {spec.name}  anchor: {spec.anchor}  species: {n_species}")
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
