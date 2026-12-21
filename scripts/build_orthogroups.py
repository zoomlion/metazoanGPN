"""Turn an mmseqs connected-component clustering into orthogroups.

Input is the ``createtsv`` output of ``mmseqs cluster --cluster-mode 0`` run on
the concatenated proteomes (headers ``Species|transcript``).  Each cluster is a
connected component of the similarity graph, i.e. a reference-free orthogroup.

For every group we keep at most one transcript per species.  When a species has
several members (gene duplication), the member whose protein length is closest
to the group median is chosen and the ambiguity is counted in the report.

Example
-------
    PYTHONPATH=src python scripts/build_orthogroups.py \
      --clusters data-root/work/ortho/clu.tsv \
      --pep /data01/.../Amniota/data/Pep \
      --species data-root/prepared-phylo-dist/Amniota_ext64_new/species.txt \
      --out data-root/work/ortho/orthogroups.tsv \
      --report data-root/work/ortho/orthogroups_report.json
"""

from __future__ import annotations

import argparse
import json
import pickle
from collections import defaultdict
from pathlib import Path

import numpy as np


def pep_lengths(pep_dir: Path, species: list[str]) -> dict[str, int]:
    lengths: dict[str, int] = {}
    for sp in species:
        path = pep_dir / f"{sp}.pep"
        if not path.exists():
            continue
        name = None
        total = 0
        with path.open() as handle:
            for line in handle:
                if line.startswith(">"):
                    if name is not None:
                        lengths[f"{sp}|{name}"] = total
                    name = line[1:].split()[0]
                    total = 0
                else:
                    total += len(line.strip())
        if name is not None:
            lengths[f"{sp}|{name}"] = total
    return lengths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clusters", type=Path, required=True)
    parser.add_argument("--pep", type=Path, required=True)
    parser.add_argument("--species", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--min-species", type=int, default=4)
    args = parser.parse_args()

    species = [l.strip() for l in args.species.read_text().splitlines() if l.strip()]
    lengths = pep_lengths(args.pep, species)

    groups: dict[str, list[str]] = defaultdict(list)
    with args.clusters.open() as handle:
        for line in handle:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 2:
                continue
            rep, member = parts[0], parts[1]
            groups[rep].append(member)

    total_clusters = len(groups)
    kept = 0
    ambiguous_clusters = 0
    species_hist: dict[int, int] = defaultdict(int)
    per_species_present = defaultdict(int)
    rows = []

    for rep, members in groups.items():
        by_species: dict[str, list[str]] = defaultdict(list)
        for member in members:
            sp = member.split("|", 1)[0]
            by_species[sp].append(member)
        if len(by_species) < args.min_species:
            continue
        if any(len(v) > 1 for v in by_species.values()):
            ambiguous_clusters += 1
        lens = np.array([lengths.get(m, 0) for m in members], dtype=float)
        median = float(np.median(lens)) if len(lens) else 0.0
        chosen = {}
        for sp, cands in by_species.items():
            if len(cands) == 1:
                chosen[sp] = cands[0]
            else:
                chosen[sp] = min(cands, key=lambda m: abs(lengths.get(m, 0) - median))
        kept += 1
        species_hist[len(chosen)] += 1
        for sp in chosen:
            per_species_present[sp] += 1
            rows.append((rep, sp, chosen[sp].split("|", 1)[1]))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as handle:
        handle.write("group\tspecies\ttranscript\n")
        for rep, sp, ident in rows:
            handle.write(f"{rep}\t{sp}\t{ident}\n")

    report = {
        "clusters_total": total_clusters,
        "clusters_kept": kept,
        "clusters_with_paralog_ambiguity": ambiguous_clusters,
        "species_hist": {str(k): v for k, v in sorted(species_hist.items())},
        "per_species_groups": {sp: per_species_present[sp] for sp in species},
        "human_coverage": per_species_present.get("Homo_sapiens", 0),
    }
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
