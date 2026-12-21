"""Build GPN-Star phylogenetic-distance assets from a Newick tree.

Outputs ``pairwise.npy`` (N, N) and ``in_clade.npy`` (N,) over the 20 alignment
species in the shared species order, plus ``species.txt`` and a JSON summary.

``in_clade[i]`` is the patristic distance from species i to the MRCA of the
clade it belongs to, where clades are connected components of the graph that
joins species with pairwise distance <= ``--clade-thres`` (matching
``GPNStarPhyloInfo.cluster_clades``).
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path

import networkx as nx
import numpy as np
from Bio import Phylo

from metazoangpn.data.common import SPECIES  # noqa: E402
from metazoangpn.data.specs import resolve_spec  # noqa: E402


def load_tree(path: Path) -> Phylo.BaseTree.Tree:
    """Load a Newick tree, or the ``TREE:`` line of a PHAST ``.mod`` file."""

    if path.suffix == ".mod":
        line = next(
            (row for row in path.read_text().splitlines() if row.startswith("TREE:")),
            None,
        )
        if line is None:
            raise SystemExit(f"No TREE: line found in {path}")
        return Phylo.read(io.StringIO(line[len("TREE:") :].strip().rstrip(";")), "newick")
    return Phylo.read(str(path), "newick")


def build_graph(tree: Phylo.BaseTree.Tree) -> nx.Graph:
    graph = nx.Graph()
    for clade in tree.find_clades():
        graph.add_node(id(clade))
    for parent in tree.find_clades():
        for child in parent.clades:
            weight = child.branch_length if child.branch_length is not None else 0.0
            graph.add_edge(id(parent), id(child), weight=weight)
    return graph


def descendant_leaves(clade) -> set[str]:
    if not clade.clades:
        return {clade.name}
    result: set[str] = set()
    for child in clade.clades:
        result |= descendant_leaves(child)
    return result


def clade_mrca(tree: Phylo.BaseTree.Tree, members: set[str]):
    candidate = None
    candidate_size = None
    for clade in tree.find_clades():
        if clade.name in members and len(members) == 1:
            return clade
        leaves = descendant_leaves(clade)
        if members <= leaves:
            if candidate_size is None or len(leaves) < candidate_size:
                candidate, candidate_size = clade, len(leaves)
    return candidate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tree_path", type=Path, help="Newick file or PHAST .mod file")
    parser.add_argument(
        "out_dir", type=Path, help="e.g. prepared-phylo-dist/Gnathostomata"
    )
    parser.add_argument("--clade-thres", type=float, default=0.2)
    parser.add_argument(
        "--clade", help="clade name (uses its CladeSpec species order)"
    )
    parser.add_argument("--spec", type=Path, help="explicit CladeSpec JSON")
    parser.add_argument(
        "--species-file",
        type=Path,
        help="plain text species order (one per line); overrides CladeSpec",
    )
    parser.add_argument(
        "--allow-missing-terminal",
        action="store_true",
        help="proceed even though some leaves lack branch lengths (distances degenerate)",
    )
    args = parser.parse_args()

    if args.species_file:
        species = [
            line.strip()
            for line in args.species_file.read_text().splitlines()
            if line.strip()
        ]
    elif args.clade or args.spec:
        species = resolve_spec(args.clade or "", args.spec).species
    else:
        species = SPECIES  # legacy Gnathostomata order
    species = list(species)

    tree = load_tree(args.tree_path)
    leaves = {terminal.name for terminal in tree.get_terminals()}
    extra = sorted(leaves - set(species))
    if extra:
        print(f"NOTE: ignoring tree taxa outside the alignment: {extra}")
    missing_species = set(species) - leaves
    if missing_species:
        raise SystemExit(f"Tree is missing alignment species: {sorted(missing_species)}")
    missing = sorted(
        terminal.name
        for terminal in tree.get_terminals()
        if terminal.branch_length is None and terminal.name in set(species)
    )

    if missing:
        message = (
            f"{len(missing)} leaves have no branch length (e.g. {missing[:5]}); "
            "pairwise distances between sister species collapse to 0 and in_clade "
            "distances become 0. Provide a tree with terminal branch lengths."
        )
        if not args.allow_missing_terminal:
            raise SystemExit(message)
        print("WARNING: " + message)

    graph = build_graph(tree)
    leaf_node = {terminal.name: terminal for terminal in tree.get_terminals()}
    n = len(species)
    pairwise = np.zeros((n, n), dtype=np.float32)
    for i, a in enumerate(species):
        for j in range(i + 1, n):
            b = species[j]
            distance = nx.shortest_path_length(
                graph, id(leaf_node[a]), id(leaf_node[b]), weight="weight"
            )
            pairwise[i, j] = pairwise[j, i] = distance

    clade_graph = nx.Graph()
    clade_graph.add_nodes_from(range(n))
    for i in range(n):
        for j in range(i + 1, n):
            if pairwise[i, j] <= args.clade_thres:
                clade_graph.add_edge(i, j)
    components = [sorted(component) for component in nx.connected_components(clade_graph)]
    components.sort(key=lambda c: (0 not in c, c))

    in_clade = np.zeros(n, dtype=np.float32)
    clade_summary = []
    for component in components:
        member_names = {species[index] for index in component}
        mrca = clade_mrca(tree, member_names)
        if mrca is None:
            raise SystemExit(f"Could not find MRCA for clade {sorted(member_names)}")
        distances = {}
        for index in component:
            distance = nx.shortest_path_length(
                graph, id(leaf_node[species[index]]), id(mrca), weight="weight"
            )
            in_clade[index] = distance
            distances[species[index]] = distance
        clade_summary.append(
            {
                "members": [species[index] for index in component],
                "distances_to_mrca": distances,
            }
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    np.save(args.out_dir / "pairwise.npy", pairwise)
    np.save(args.out_dir / "in_clade.npy", in_clade)
    (args.out_dir / "species.txt").write_text("\n".join(species) + "\n")
    off_diagonal = pairwise[~np.eye(n, dtype=bool)]
    summary = {
        "reference": species[0],
        "ignored_taxa": extra,
        "clade_thres": args.clade_thres,
        "max_evol_dist": float(off_diagonal.max()),
        "min_nonzero_distance": float(off_diagonal[off_diagonal > 0].min())
        if (off_diagonal > 0).any()
        else 0.0,
        "zero_distance_pairs": int(((off_diagonal == 0).sum()) // 2),
        "leaves_missing_branch_length": missing,
        "n_clades": len(components),
        "clades": clade_summary,
    }
    (args.out_dir / "phylo_stats.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "clades"}, indent=2))
    print("clades:")
    for clade in clade_summary:
        print("  ", clade["members"])


if __name__ == "__main__":
    main()
