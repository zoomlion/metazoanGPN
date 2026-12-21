"""Extract 4-fold degenerate sites from codon-aligned exons and infer a neutral tree.

Input is the ``###``-delimited codon-aligned FASTA produced by
``scripts/build_exon_elements.py`` (every block is frame-0 and gap-tripled).
Only the 8 standard 4-fold degenerate codon families (CT, GT, TC, CC, AC, GC,
CG, GG) are kept when at least ``--min-prefix-agree`` of present species share
the same first two bases and at most ``--max-missing`` of species are missing.

Outputs under ``--out-dir``:
  - ``4d_concat.fa``    concatenated neutral alignment (reusable for phyloFit / calibration)
  - ``4d_tree.nwk``     neutral GTR+Gamma tree inferred by FastTree (no prior topology needed)
  - ``4d.mod``          optional PHAST model written when ``--phylofit`` is passed
  - ``4d_sanity.json``  counts, per-species coverage, and optional correlation vs a reference tree

Example:
    python scripts/build_4d_tree.py \
      --elements data-root/raw/Mammalia_exon/elements_exon.fas \
      --species data-root/prepared-phylo-dist/Mammalia_ext64/species.txt \
      --out-dir data-root/work/tree_4d_Mammalia \
      --fasttree /public/home/zhengjiangmin/miniconda3/envs/of3_env/bin/FastTree \
      --compare-tree /data01/.../Mammalia/results/curve/10/local.mod
"""

from __future__ import annotations

import argparse
import io
import json
import subprocess
import time
from collections import Counter
from pathlib import Path

import numpy as np
from Bio import Phylo

FOUR_FOLD = {"CT", "GT", "TC", "CC", "AC", "GC", "CG", "GG"}
VALID_BASES = {"A", "C", "G", "T"}


def iter_blocks(path: Path):
    rows: dict[str, str] = {}
    header: str | None = None
    chunks: list[str] = []

    def flush_row():
        if header is not None:
            sp = header.split(".", 1)[0]
            if sp != "ref" and sp not in rows:
                rows[sp] = "".join(chunks).upper()

    with path.open() as handle:
        for line in handle:
            s = line.strip()
            if not s:
                continue
            if s.startswith("###"):
                flush_row()
                header, chunks = None, []
                if rows:
                    yield rows
                    rows = {}
            elif s.startswith(">"):
                flush_row()
                header = s[1:].split()[0]
                chunks = []
            else:
                chunks.append(s)
    flush_row()
    if rows:
        yield rows


def extract_4d_columns(
    elements_path: Path,
    species: list[str],
    min_prefix_agree: float = 0.8,
    max_missing: float = 0.3,
    max_blocks: int | None = None,
) -> tuple[np.ndarray, dict]:
    """Return uint8/bytes matrix of shape (n_species, n_4d_sites) holding A/C/G/T/-."""
    sp_idx = {sp: i for i, sp in enumerate(species)}
    n_sp = len(species)
    min_present = max(4, int(np.ceil(n_sp * (1.0 - max_missing))))

    # Store per-column bytes in chunks to keep memory small
    cols: list[bytes] = []
    n_blocks = 0
    n_codons = 0
    n_skipped_len = 0

    for block in iter_blocks(elements_path):
        n_blocks += 1
        if max_blocks is not None and n_blocks > max_blocks:
            break
        present_items = [(sp_idx[sp], seq) for sp, seq in block.items() if sp in sp_idx]
        if len(present_items) < min_present:
            continue
        aln_len = len(present_items[0][1])
        if aln_len < 3 or aln_len % 3 != 0 or any(len(seq) != aln_len for _, seq in present_items):
            n_skipped_len += 1
            continue

        n_c = aln_len // 3
        n_codons += n_c
        # Check codons column by column using fast string slicing
        for c in range(n_c):
            pos = c * 3
            prefix_counts: Counter[str] = Counter()
            n_valid_codon = 0
            third_bases: dict[int, str] = {}
            for idx, seq in present_items:
                p2 = seq[pos : pos + 2]
                b3 = seq[pos + 2]
                if p2[0] in VALID_BASES and p2[1] in VALID_BASES and b3 in VALID_BASES:
                    n_valid_codon += 1
                    prefix_counts[p2] += 1
                    third_bases[idx] = b3
            if n_valid_codon < min_present:
                continue
            top_prefix, top_count = prefix_counts.most_common(1)[0]
            if top_prefix not in FOUR_FOLD:
                continue
            if top_count / n_valid_codon < min_prefix_agree:
                continue
            # Keep only species matching the consensus 4-fold prefix
            col = bytearray(b"-" * n_sp)
            for idx, seq in present_items:
                if idx in third_bases and seq[pos : pos + 2] == top_prefix:
                    col[idx] = ord(third_bases[idx])
            n_kept = n_sp - col.count(ord("-"))
            if n_kept >= min_present:
                cols.append(bytes(col))

    if not cols:
        raise RuntimeError("No 4-fold degenerate columns passed filters")
    mat = np.frombuffer(b"".join(cols), dtype="S1").reshape(len(cols), n_sp).T
    stats = {
        "blocks_scanned": n_blocks if max_blocks is None else min(n_blocks, max_blocks),
        "blocks_skipped_len": n_skipped_len,
        "codons_scanned": n_codons,
        "sites_4d_raw": len(cols),
    }
    return mat, stats


def load_phylo_tree(path: Path) -> Phylo.BaseTree.Tree:
    text = path.read_text()
    if path.suffix == ".mod":
        for line in text.splitlines():
            if line.startswith("TREE:"):
                nwk = line.split("TREE:", 1)[1].strip().rstrip(";")
                return Phylo.read(io.StringIO(nwk), "newick")
        raise ValueError(f"No TREE: line found in {path}")
    return Phylo.read(io.StringIO(text.strip().rstrip(";")), "newick")


def pairwise_from_tree(path: Path, species: list[str]) -> np.ndarray:
    """Compute exact patristic distance matrix via Bio.Phylo."""
    tree = load_phylo_tree(path)
    n = len(species)
    mat = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            mat[i, j] = mat[j, i] = tree.distance(species[i], species[j])
    return mat


def spearman_corr(x: np.ndarray, y: np.ndarray) -> float:
    def rankdata(a: np.ndarray) -> np.ndarray:
        order = np.argsort(a)
        ranks = np.empty_like(order, dtype=np.float64)
        ranks[order] = np.arange(len(a), dtype=np.float64)
        return ranks
    rx, ry = rankdata(x), rankdata(y)
    return float(np.corrcoef(rx, ry)[0, 1])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--elements", type=Path, required=True)
    parser.add_argument("--species", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--min-prefix-agree", type=float, default=0.8)
    parser.add_argument("--max-missing", type=float, default=0.3)
    parser.add_argument("--max-sites", type=int, default=200000)
    parser.add_argument("--max-blocks", type=int, default=None)
    parser.add_argument("--fasttree", default="FastTree")
    parser.add_argument("--phylofit", default=None, help="optional phyloFit binary to emit 4d.mod")
    parser.add_argument("--compare-tree", type=Path, default=None,
                        help="optional reference .nwk or .mod to compute distance correlation")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    t0 = time.time()
    species = [line.strip() for line in args.species.read_text().splitlines() if line.strip()]
    args.out_dir.mkdir(parents=True, exist_ok=True)

    mat, stats = extract_4d_columns(
        args.elements, species,
        min_prefix_agree=args.min_prefix_agree,
        max_missing=args.max_missing,
        max_blocks=args.max_blocks,
    )
    t_ext = time.time() - t0
    print(f"extracted {mat.shape[1]:,} 4d sites from {stats['blocks_scanned']:,} blocks in {t_ext:.1f}s", flush=True)

    if args.max_sites > 0 and mat.shape[1] > args.max_sites:
        rng = np.random.default_rng(args.seed)
        keep = np.sort(rng.choice(mat.shape[1], size=args.max_sites, replace=False))
        mat = mat[:, keep]
        print(f"subsampled to {mat.shape[1]:,} 4d sites", flush=True)

    fa_path = args.out_dir / "4d_concat.fa"
    with fa_path.open("w") as handle:
        for i, sp in enumerate(species):
            handle.write(f">{sp}\n{mat[i].tobytes().decode('ascii')}\n")

    cov = {sp: round(float((mat[i] != b"-").mean()), 4) for i, sp in enumerate(species)}

    tree_path = args.out_dir / "4d_tree.nwk"
    t1 = time.time()
    proc = subprocess.run(
        [args.fasttree, "-gtr", "-gamma", "-nt", str(fa_path)],
        capture_output=True, text=True, check=True,
    )
    tree_path.write_text(proc.stdout)
    t_tree = time.time() - t1
    print(f"FastTree finished in {t_tree:.1f}s -> {tree_path}", flush=True)

    if args.phylofit:
        mod_root = args.out_dir / "4d"
        t2 = time.time()
        subprocess.run(
            [args.phylofit, "--tree", str(tree_path), "--subst-mod", "SSREV",
             "--out-root", str(mod_root), str(fa_path)],
            check=True,
        )
        print(f"phyloFit finished in {time.time() - t2:.1f}s -> {mod_root}.mod", flush=True)

    d_new = pairwise_from_tree(tree_path, species)
    np.save(args.out_dir / "pairwise_4d.npy", d_new.astype(np.float32))
    tri = np.triu_indices(len(species), k=1)
    report = {
        **stats,
        "sites_4d_used": int(mat.shape[1]),
        "n_species": len(species),
        "extract_sec": round(t_ext, 2),
        "fasttree_sec": round(t_tree, 2),
        "total_sec": round(time.time() - t0, 2),
        "dist_min": float(d_new[tri].min()),
        "dist_median": float(np.median(d_new[tri])),
        "dist_max": float(d_new[tri].max()),
        "per_species_cov": cov,
    }

    if args.compare_tree is not None and args.compare_tree.exists():
        d_ref = pairwise_from_tree(args.compare_tree, species)
        r_p = float(np.corrcoef(d_new[tri], d_ref[tri])[0, 1])
        r_s = spearman_corr(d_new[tri], d_ref[tri])
        report["compare_tree"] = str(args.compare_tree)
        report["pearson_r"] = round(r_p, 5)
        report["spearman_r"] = round(r_s, 5)
        report["ref_dist_max"] = float(d_ref[tri].max())
        report["scale_ratio_median"] = round(float(np.median(d_new[tri] / np.maximum(d_ref[tri], 1e-9))), 4)
        print(f"vs {args.compare_tree.name}: Pearson={r_p:.5f}, Spearman={r_s:.5f}, scale_ratio={report['scale_ratio_median']:.3f}", flush=True)

    (args.out_dir / "4d_sanity.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ("sites_4d_used", "extract_sec", "fasttree_sec", "total_sec", "dist_min", "dist_max")}, indent=2))


if __name__ == "__main__":
    main()
