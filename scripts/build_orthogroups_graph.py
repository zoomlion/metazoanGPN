"""Build orthogroups from an mmseqs all-vs-all search using bidirectional coverage
filtering, reciprocal best hits (RBH), and native MCL splitting of fused families.

Improvements over the naive connected-component builder:
  * Integer gene IDs cut memory overhead several-fold on 50+ species searches.
  * Bidirectional coverage filter (``min(qcov, tcov) >= --min-cov``) prunes
    asymmetric domain/fragment bridges before RBH construction.
  * Normalized bitscore-ratio (BSR) weights feed directly into ``mcl`` (when
    installed) to split oversized or paralog-fused components cleanly instead of
    dropping entire conserved gene families.
  * Recursive inflation escalation (``I=2 -> 3 -> 4 -> 5``) handles stubborn
    superfamilies without throwing away whole clades of kinases/GPCRs/TFs.
  * Within-cluster paralog ties are broken by highest mean RBH weight to the
    cluster (tie-breaking on median protein length).

Example
-------
    python scripts/build_orthogroups_graph.py \
      --hits data-root/work/Amniota50/exon/hits.m8 \
      --out data-root/work/Amniota50/exon/orthogroups.tsv \
      --report data-root/work/Amniota50/exon/orthogroups_report.json \
      --pep data-root/work/Amniota50/data/Pep \
      --species data-root/work/Amniota50/species.txt \
      --mcl-bin /public/home/zhengjiangmin/miniconda3/envs/of3_env/bin/mcl \
      --threads 16
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import numpy as np


class UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        p = self.parent
        root = x
        while p[root] != root:
            root = p[root]
        while p[x] != root:
            nxt = p[x]
            p[x] = root
            x = nxt
        return root

    def union(self, a: int, b: int) -> None:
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


def run_mcl(
    edges: list[tuple[int, int, float]],
    inflation: float,
    threads: int,
    mcl_bin: str,
    tmpdir: Path,
    tag: str,
) -> list[list[int]]:
    if not edges:
        return []
    abc = tmpdir / f"{tag}_I{inflation:.1f}.abc"
    out = tmpdir / f"{tag}_I{inflation:.1f}.mcl"
    with abc.open("w") as fh:
        for u, v, w in edges:
            fh.write(f"{u}\t{v}\t{w:.5f}\n")
    proc = subprocess.run(
        [
            mcl_bin,
            str(abc),
            "--abc",
            "-I",
            f"{inflation:.2f}",
            "-te",
            str(max(1, threads)),
            "-V",
            "all",
            "-o",
            str(out),
        ],
        capture_output=True,
        text=True,
    )
    abc.unlink(missing_ok=True)
    if proc.returncode != 0:
        out.unlink(missing_ok=True)
        raise RuntimeError(f"mcl failed (rc={proc.returncode}): {proc.stderr[-800:]}")
    clusters: list[list[int]] = []
    with out.open() as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            clusters.append([int(x) for x in line.split("\t")])
    out.unlink(missing_ok=True)
    return clusters


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hits", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--pep", type=Path, required=True)
    parser.add_argument("--species", type=Path, required=True)
    parser.add_argument("--min-species", type=int, default=4)
    parser.add_argument("--min-cov", type=float, default=0.5,
                        help="bidirectional coverage floor: min(qcov, tcov) >= this (default: 0.5)")
    parser.add_argument("--min-pident", type=float, default=0.0,
                        help="optional minimum percent identity (0-100 scale)")
    parser.add_argument("--max-component", type=int, default=None,
                        help="split/drop clusters larger than this (default: max(80, 2 * n_species))")
    parser.add_argument("--mcl-bin", default="mcl",
                        help="path to mcl binary; disables splitting if not found")
    parser.add_argument("--mcl-inflation", type=float, default=1.4,
                        help="initial MCL inflation (1.4 preserves deep 450 Myr bridges; escalates up to 5.0 for oversized clusters)")
    parser.add_argument("--mcl-paralog-ratio", type=float, default=1.25,
                        help="only send non-oversized components to MCL when len(members) > ratio * n_species")
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()

    t0 = time.time()
    species = [l.strip() for l in args.species.read_text().splitlines() if l.strip()]
    sp_to_id = {sp: i for i, sp in enumerate(species)}
    n_sp = len(species)
    max_component = args.max_component if args.max_component is not None else max(80, 2 * n_sp)
    mcl_exe = shutil.which(args.mcl_bin) if not Path(args.mcl_bin).is_file() else args.mcl_bin

    print(
        f"species={n_sp} min_cov={args.min_cov} min_pident={args.min_pident} "
        f"max_component={max_component} mcl={mcl_exe or 'DISABLED'}",
        flush=True,
    )

    gene_to_id: dict[str, int] = {}
    id_to_gene: list[str] = []
    gene_sp: list[int] = []
    self_bits: list[float] = []
    max_inc_bits: list[float] = []

    def get_gid(name: str) -> int:
        gid = gene_to_id.get(name)
        if gid is not None:
            return gid
        gid = len(id_to_gene)
        sp_name = name.split("|", 1)[0]
        sp_id = sp_to_id.get(sp_name, -1)
        gene_to_id[name] = gid
        id_to_gene.append(name)
        gene_sp.append(sp_id)
        self_bits.append(0.0)
        max_inc_bits.append(0.0)
        return gid

    # Best hit per (query_id, target_sp_id) -> (bits, target_id).
    # Pack key into a single Python int: q_id * n_sp + sp_t (much leaner than tuples).
    best_bits: dict[int, float] = {}
    best_tgt: dict[int, int] = {}

    n_lines = 0
    n_filtered_cov = 0
    n_filtered_sp = 0
    with args.hits.open() as handle:
        for line in handle:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 6:
                continue
            q, t, pident_s, qcov_s, tcov_s, bits_s = parts[:6]
            n_lines += 1
            if q == t:
                b = float(bits_s)
                qi = get_gid(q)
                if b > self_bits[qi]:
                    self_bits[qi] = b
                continue
            q_sp = sp_to_id.get(q.split("|", 1)[0], -1)
            t_sp = sp_to_id.get(t.split("|", 1)[0], -1)
            if q_sp < 0 or t_sp < 0 or q_sp == t_sp:
                n_filtered_sp += 1
                continue
            if args.min_cov > 0.0:
                qcov = float(qcov_s)
                tcov = float(tcov_s)
                if qcov < args.min_cov or tcov < args.min_cov:
                    n_filtered_cov += 1
                    continue
            if args.min_pident > 0.0 and float(pident_s) < args.min_pident:
                continue
            b = float(bits_s)
            qi = get_gid(q)
            ti = get_gid(t)
            if b > max_inc_bits[qi]:
                max_inc_bits[qi] = b
            if b > max_inc_bits[ti]:
                max_inc_bits[ti] = b
            key = qi * n_sp + t_sp
            cur = best_bits.get(key)
            if cur is None or b > cur:
                best_bits[key] = b
                best_tgt[key] = ti

    print(
        f"hit lines={n_lines:,} filtered_cov={n_filtered_cov:,} "
        f"genes={len(id_to_gene):,} best_pairs={len(best_bits):,} ({time.time()-t0:.1f}s)",
        flush=True,
    )

    # Free lookup dict we no longer need (rebind so closure cell drops immediately)
    gene_to_id = {}

    # Build reciprocal best hit (RBH) undirected edges with symmetric BSR weights.
    n_genes = len(id_to_gene)
    uf = UnionFind(n_genes)
    edge_u: list[int] = []
    edge_v: list[int] = []
    edge_w: list[float] = []
    n_rbh_directed = 0

    for key, t in best_tgt.items():
        q = key // n_sp
        if q <= t:
            continue
        bkey = t * n_sp + gene_sp[q]
        if best_tgt.get(bkey) != q:
            continue
        b_qt = best_bits[key]
        b_tq = best_bits[bkey]
        nq = self_bits[q] if self_bits[q] > 0.0 else max(max_inc_bits[q], b_qt)
        nt = self_bits[t] if self_bits[t] > 0.0 else max(max_inc_bits[t], b_tq)
        denom = math.sqrt(max(nq * nt, 1e-9))
        w = max(0.01, min(1.0, 0.5 * (b_qt + b_tq) / denom))
        uf.union(q, t)
        edge_u.append(q)
        edge_v.append(t)
        edge_w.append(w)
        n_rbh_directed += 2
    best_bits = {}
    best_tgt = {}
    self_bits = []
    max_inc_bits = []

    print(f"rbh edges (directed equiv): {n_rbh_directed:,}  undirected: {len(edge_u):,} ({time.time()-t0:.1f}s)", flush=True)

    # Group genes with at least one RBH edge into connected components.
    seen_in_edge = np.zeros(n_genes, dtype=bool)
    for u, v in zip(edge_u, edge_v):
        seen_in_edge[u] = True
        seen_in_edge[v] = True
    components: dict[int, list[int]] = defaultdict(list)
    for g in np.flatnonzero(seen_in_edge).tolist():
        components[uf.find(g)].append(g)

    sizes = np.array([len(v) for v in components.values()]) if components else np.array([0])
    print(
        f"components: {len(components):,}  size median {np.median(sizes):.0f} "
        f"p90 {np.percentile(sizes, 90):.0f} max {int(sizes.max())}",
        flush=True,
    )

    # Partition components: clean 1:1 go straight through; oversized or paralog-bearing go to MCL.
    direct_clusters: list[list[int]] = []
    mcl_comp_ids: set[int] = set()
    for root, members in components.items():
        if len(members) < args.min_species:
            continue
        sp_set = {gene_sp[g] for g in members}
        if len(sp_set) < args.min_species:
            continue
        if mcl_exe and (
            len(members) > max_component
            or (len(members) > args.mcl_paralog_ratio * len(sp_set) and len(members) >= 8)
        ):
            mcl_comp_ids.add(root)
        else:
            direct_clusters.append(members)

    # Build edge weight lookup for tie-breaking paralogs and feeding MCL.
    mcl_edges: list[tuple[int, int, float]] = []
    adj_weight: dict[int, dict[int, float]] = defaultdict(dict)
    for u, v, w in zip(edge_u, edge_v, edge_w):
        if mcl_comp_ids:
            ru = uf.find(u)
            if ru in mcl_comp_ids:
                mcl_edges.append((u, v, w))
                adj_weight[u][v] = w
                adj_weight[v][u] = w
    del edge_u, edge_v, edge_w

    mcl_split_components = len(mcl_comp_ids)
    mcl_subclusters = 0
    final_clusters: list[list[int]] = list(direct_clusters)

    if mcl_exe and mcl_edges:
        print(
            f"running mcl on {mcl_split_components:,} components "
            f"({len(mcl_edges):,} undirected edges, I={args.mcl_inflation})...",
            flush=True,
        )
        with tempfile.TemporaryDirectory(prefix="gpn_mcl_") as td:
            tmpdir = Path(td)
            pending = run_mcl(mcl_edges, args.mcl_inflation, args.threads, mcl_exe, tmpdir, "pass0")
            mcl_subclusters = len(pending)
            # Recursively re-split any stubborn oversized cluster with higher inflation.
            for infl in (2.0, 3.0, 4.0, 5.0):
                if infl <= args.mcl_inflation:
                    continue
                next_pending: list[list[int]] = []
                oversized = [c for c in pending if len(c) > max_component]
                if not oversized:
                    break
                for c in pending:
                    if len(c) <= max_component:
                        final_clusters.append(c)
                print(
                    f"  re-splitting {len(oversized)} oversized clusters (max={max(len(c) for c in oversized)}) at I={infl}",
                    flush=True,
                )
                sub_edges: list[tuple[int, int, float]] = []
                for idx, c in enumerate(oversized):
                    cset = set(c)
                    for u in c:
                        for v, w in adj_weight[u].items():
                            if u < v and v in cset:
                                sub_edges.append((u, v, w))
                if not sub_edges:
                    next_pending.extend(oversized)
                    pending = next_pending
                    break
                res = run_mcl(sub_edges, infl, args.threads, mcl_exe, tmpdir, f"pass_{infl}")
                next_pending.extend(res)
                pending = next_pending
            final_clusters.extend(pending)
        print(f"mcl done: {mcl_split_components:,} -> {mcl_subclusters:,} initial subclusters ({time.time()-t0:.1f}s)", flush=True)
    else:
        for root in mcl_comp_ids:
            final_clusters.append(components[root])

    lengths = pep_lengths(args.pep, species)
    kept = 0
    dropped_large = 0
    ambiguous = 0
    hist: dict[int, int] = defaultdict(int)
    per_species: dict[str, int] = defaultdict(int)
    rows: list[tuple[str, str, str]] = []

    for members in final_clusters:
        if len(members) > max_component:
            dropped_large += 1
            continue
        by_species: dict[int, list[int]] = defaultdict(list)
        for gid in members:
            by_species[gene_sp[gid]].append(gid)
        if len(by_species) < args.min_species:
            continue
        if any(len(v) > 1 for v in by_species.values()):
            ambiguous += 1
        member_set = set(members)
        lens = np.array([lengths.get(id_to_gene[g], 0) for g in members], dtype=float)
        median_len = float(np.median(lens)) if len(lens) else 0.0

        chosen: dict[str, str] = {}
        for sp_id, cands in by_species.items():
            sp = species[sp_id]
            if len(cands) == 1:
                best_gid = cands[0]
            else:
                def cand_key(gid: int) -> tuple[float, float]:
                    nbrs = adj_weight.get(gid)
                    if nbrs:
                        w_sum = sum(w for v, w in nbrs.items() if v in member_set)
                    else:
                        w_sum = 0.0
                    return (w_sum, -abs(lengths.get(id_to_gene[gid], 0) - median_len))
                best_gid = max(cands, key=cand_key)
            chosen[sp] = id_to_gene[best_gid]

        kept += 1
        hist[len(chosen)] += 1
        group_name = id_to_gene[members[0]]
        for sp, full_gene in chosen.items():
            per_species[sp] += 1
            rows.append((group_name, sp, full_gene.split("|", 1)[1]))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as handle:
        handle.write("group\tspecies\ttranscript\n")
        for group, sp, ident in rows:
            handle.write(f"{group}\t{sp}\t{ident}\n")

    report = {
        "hit_lines": n_lines,
        "filtered_cov": n_filtered_cov,
        "min_cov": args.min_cov,
        "rbh_edges": n_rbh_directed,
        "components": len(components),
        "component_size": {
            "median": float(np.median(sizes)),
            "p90": float(np.percentile(sizes, 90)),
            "max": int(sizes.max()),
        },
        "mcl_used": bool(mcl_exe),
        "mcl_inflation": args.mcl_inflation,
        "mcl_paralog_ratio": args.mcl_paralog_ratio,
        "mcl_split_components": mcl_split_components,
        "mcl_subclusters": mcl_subclusters,
        "max_component": max_component,
        "dropped_too_large": dropped_large,
        "groups_kept": kept,
        "groups_with_paralog_ambiguity": ambiguous,
        "human_groups": per_species.get("Homo_sapiens", 0),
        "size_buckets": {
            "<=12": sum(v for k, v in hist.items() if k <= 12),
            "13-25": sum(v for k, v in hist.items() if 13 <= k <= 25),
            "26-39": sum(v for k, v in hist.items() if 26 <= k <= 39),
            "40+": sum(v for k, v in hist.items() if k >= 40),
        },
        "species_hist": {str(k): v for k, v in sorted(hist.items())},
        "per_species_groups": {sp: per_species[sp] for sp in species},
        "elapsed_sec": round(time.time() - t0, 2),
    }
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {k: report[k] for k in (
                "groups_kept", "human_groups", "dropped_too_large",
                "mcl_split_components", "mcl_subclusters",
                "groups_with_paralog_ambiguity", "elapsed_sec",
            )},
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
