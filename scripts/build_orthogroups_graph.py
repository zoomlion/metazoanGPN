"""Build orthogroups as connected components of a reciprocal-best-hit graph.

Edges come from an all-vs-all mmseqs search (``convertalis`` output).  For each
query we keep its best hit *per target species*; an edge survives only when it is
reciprocal within that species pair (RBH).  Connected components of those edges
are reference-free orthogroups.

Guards against graph explosion (chaining through promiscuous families):
  * RBH only (not any hit),
  * per-pair best hit,
  * components larger than ``--max-component`` are dropped and counted.

Example
-------
    python scripts/build_orthogroups_graph.py \
      --hits data-root/work/ortho/hits.m8 \
      --out data-root/work/ortho/orthogroups.tsv \
      --report data-root/work/ortho/orthogroups_report.json \
      --pep /data01/.../Amniota/data/Pep \
      --species data-root/prepared-phylo-dist/Amniota_ext64_new/species.txt
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


class UnionFind:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, x: str) -> str:
        self.parent.setdefault(x, x)
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:
            self.parent[x], x = root, self.parent[x]
        return root

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def pep_lengths(pep_dir: Path, species: list[str]) -> dict[str, int]:
    lengths: dict[str, int] = {}
    for sp in species:
        path = pep_dir / f"{sp}.pep"
        if not path.exists():
            continue
        name, total = None, 0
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
    parser.add_argument("--hits", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--pep", type=Path, required=True)
    parser.add_argument("--species", type=Path, required=True)
    parser.add_argument("--min-species", type=int, default=4)
    parser.add_argument("--max-component", type=int, default=None,
                        help="drop components larger than this (default: max(60, int(1.5 * n_species)))")
    args = parser.parse_args()

    species = [l.strip() for l in args.species.read_text().splitlines() if l.strip()]
    max_component = args.max_component if args.max_component is not None else max(60, int(1.5 * len(species)))
    species_of = lambda gene: gene.split("|", 1)[0]  # noqa: E731

    # best hit per (query, target species)
    best: dict[tuple[str, str], tuple[float, str]] = {}
    n_lines = 0
    with args.hits.open() as handle:
        for line in handle:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 6:
                continue
            q, t, pident, qcov, tcov, bits = parts[:6]
            if q == t:
                continue
            sp_t = species_of(t)
            if sp_t == species_of(q):
                continue
            key = (q, sp_t)
            score = float(bits)
            current = best.get(key)
            if current is None or score > current[0]:
                best[key] = (score, t)
            n_lines += 1
    print(f"hit lines: {n_lines:,}  best-pairs: {len(best):,}", flush=True)

    # reciprocal best hits
    uf = UnionFind()
    edges = 0
    for (q, sp_t), (_, t) in best.items():
        back = best.get((t, species_of(q)))
        if back is None or back[1] != q:
            continue
        uf.union(q, t)
        edges += 1
    print(f"rbh edges: {edges:,}", flush=True)

    components: dict[str, list[str]] = defaultdict(list)
    for gene in uf.parent:
        components[uf.find(gene)].append(gene)

    sizes = np.array([len(v) for v in components.values()]) if components else np.array([0])
    print(f"components: {len(components):,}  size median {np.median(sizes):.0f} "
          f"p90 {np.percentile(sizes, 90):.0f} max {sizes.max()}", flush=True)

    lengths = pep_lengths(args.pep, species)
    kept = 0
    dropped_large = 0
    ambiguous = 0
    hist: dict[int, int] = defaultdict(int)
    per_species = defaultdict(int)
    rows = []
    for members in components.values():
        if len(members) > max_component:
            dropped_large += 1
            continue
        by_species: dict[str, list[str]] = defaultdict(list)
        for gene in members:
            by_species[species_of(gene)].append(gene)
        if len(by_species) < args.min_species:
            continue
        if any(len(v) > 1 for v in by_species.values()):
            ambiguous += 1
        lens = np.array([lengths.get(g, 0) for g in members], dtype=float)
        median = float(np.median(lens)) if len(lens) else 0.0
        chosen = {}
        for sp, cands in by_species.items():
            chosen[sp] = cands[0] if len(cands) == 1 else min(
                cands, key=lambda g: abs(lengths.get(g, 0) - median))
        kept += 1
        hist[len(chosen)] += 1
        for sp, gene in chosen.items():
            per_species[sp] += 1
            rows.append((members[0], sp, gene.split("|", 1)[1]))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as handle:
        handle.write("group\tspecies\ttranscript\n")
        for group, sp, ident in rows:
            handle.write(f"{group}\t{sp}\t{ident}\n")

    report = {
        "hit_lines": n_lines,
        "best_pairs": len(best),
        "rbh_edges": edges,
        "components": len(components),
        "component_size": {"median": float(np.median(sizes)),
                           "p90": float(np.percentile(sizes, 90)),
                           "max": int(sizes.max())},
        "dropped_too_large": dropped_large,
        "groups_kept": kept,
        "groups_with_paralog_ambiguity": ambiguous,
        "species_hist": {str(k): v for k, v in sorted(hist.items())},
        "per_species_groups": {sp: per_species[sp] for sp in species},
    }
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in
                      ("groups_kept", "dropped_too_large", "groups_with_paralog_ambiguity")},
                     indent=2))


if __name__ == "__main__":
    main()
