"""Compute ID-free whole-genome composition statistics per species.

Produces an ``(N, 18)`` ``float32`` array ``species_stats.npy`` aligned with
``species.txt``:
  - col 0    : ``GC`` fraction (``(G + C) / (A + C + G + T)``)
  - col 1    : ``CpG O/E`` (``P(CG) / max(P(C) * P(G), 1e-6)``)
  - cols 2-17: 16 dinucleotide frequencies (``AA, AC, AG, AT, CA, ..., TT``)

Reads across ALL chromosomes uniformly (no first-20Mb chr1 bias) using
parallel workers and optional line-strided sampling (``--sample-every``).
Completely species-ID-free and zero-shot: any unseen species with a genome
FASTA can compute the same 18 floats cleanly.

Example:
    python scripts/compute_species_stats.py \
      --species data-root/prepared-phylo-dist/Amniota50_exon64/species.txt \
      --genomes-dir data-root/shared_species/rawGenomes \
      --out data-root/prepared-phylo-dist/Amniota50_exon64/species_stats.npy \
      --workers 16 --sample-every 10
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path
import time

import numpy as np

# A=0, C=1, G=2, T=3, other=255
_BASE_LUT = np.full(256, 255, dtype=np.uint8)
for _b, _i in ((b"A", 0), (b"a", 0), (b"C", 1), (b"c", 1), (b"G", 2), (b"g", 2), (b"T", 3), (b"t", 3)):
    _BASE_LUT[_b[0]] = _i

DINUCS = [a + b for a in "ACGT" for b in "ACGT"]


def stats_from_counts(base_counts: np.ndarray, dinuc_counts: np.ndarray) -> np.ndarray:
    """Convert 4-base and 16-dinucleotide counts into an 18-dim float32 vector."""
    b_tot = float(base_counts.sum())
    d_tot = float(dinuc_counts.sum())
    if b_tot <= 0 or d_tot <= 0:
        return np.zeros(18, dtype=np.float32)
    p_base = base_counts / b_tot
    p_dinuc = dinuc_counts / d_tot
    gc = p_base[1] + p_base[2]
    exp_cpg = max(p_base[1] * p_base[2], 1e-6)
    cpg_oe = float(np.clip(p_dinuc[6] / exp_cpg, 0.0, 5.0))  # index 6 = C(1)*4 + G(2)
    out = np.empty(18, dtype=np.float32)
    out[0] = gc
    out[1] = cpg_oe
    out[2:] = p_dinuc
    return out


def compute_fasta_stats(path: Path, sample_every: int = 10, max_bases: int = 0) -> np.ndarray:
    """Stream a genome FASTA(.gz) uniformly across all chromosomes."""
    opener = gzip.open if str(path).endswith(".gz") else open
    stride = max(1, int(sample_every))
    base_counts = np.zeros(4, dtype=np.int64)
    dinuc_counts = np.zeros(16, dtype=np.int64)
    seen = 0
    prev = 255
    line_idx = 0
    with opener(path, "rb") as fh:
        for line in fh:
            if line.startswith(b">"):
                prev = 255
                continue
            line_idx += 1
            if stride > 1 and (line_idx % stride) != 0:
                prev = 255
                continue
            arr = _BASE_LUT[np.frombuffer(line.rstrip(b"\r\n"), dtype=np.uint8)]
            if arr.size == 0:
                continue
            v = arr[arr < 4]
            if v.size == 0:
                prev = 255
                continue
            base_counts += np.bincount(v, minlength=4)
            if arr.size >= 2:
                a0, a1 = arr[:-1], arr[1:]
                ok = (a0 < 4) & (a1 < 4)
                if ok.any():
                    dinuc_counts += np.bincount(
                        a0[ok].astype(np.int64) * 4 + a1[ok].astype(np.int64),
                        minlength=16,
                    )
            if stride == 1 and prev < 4 and arr[0] < 4:
                dinuc_counts[int(prev) * 4 + int(arr[0])] += 1
            prev = int(arr[-1])
            seen += int(v.size)
            if max_bases > 0 and seen >= max_bases:
                break
    return stats_from_counts(base_counts, dinuc_counts)


def find_genome(genomes_dir: Path, species: str) -> Path | None:
    for ext in (".fa.gz", ".fna.gz", ".fasta.gz", ".fa", ".fna", ".fasta"):
        p = genomes_dir / f"{species}{ext}"
        if p.exists():
            return p
    return None


def _worker(args: tuple[str, str, int, int]) -> tuple[str, np.ndarray | None]:
    sp, path_str, sample_every, max_bases = args
    if not path_str:
        return sp, None
    return sp, compute_fasta_stats(Path(path_str), sample_every=sample_every, max_bases=max_bases)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--species", type=Path, required=True)
    parser.add_argument("--genomes-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sample-every", type=int, default=10,
                        help="sample 1 of every N sequence lines across the entire genome (1 = full exact)")
    parser.add_argument("--max-bases", type=int, default=0,
                        help="optional cap on sampled bases (0 = scan entire genome)")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--cache-dir", type=Path, default=None,
                        help="optional per-species .npy cache dir shared across clades")
    args = parser.parse_args()

    t0 = time.time()
    species = [l.strip() for l in args.species.read_text().splitlines() if l.strip()]
    stats = np.zeros((len(species), 18), dtype=np.float32)
    missing: list[str] = []
    todo: list[tuple[str, str, int, int]] = []
    pos_of = {sp: i for i, sp in enumerate(species)}

    if args.cache_dir is not None:
        args.cache_dir.mkdir(parents=True, exist_ok=True)
    for sp in species:
        if args.cache_dir is not None:
            cf = args.cache_dir / f"{sp}.npy"
            if cf.is_file():
                stats[pos_of[sp]] = np.load(cf).astype(np.float32)
                continue
        p = find_genome(args.genomes_dir, sp)
        if p is None:
            missing.append(sp)
            continue
        todo.append((sp, str(p), args.sample_every, args.max_bases))

    if todo:
        with ProcessPoolExecutor(max_workers=min(args.workers, len(todo))) as pool:
            for done, (sp, vec) in enumerate(pool.map(_worker, todo), 1):
                if vec is None:
                    missing.append(sp)
                    continue
                stats[pos_of[sp]] = vec
                if args.cache_dir is not None:
                    np.save(args.cache_dir / f"{sp}.npy", vec)
                if done % 10 == 0 or done == len(todo):
                    print(
                        f"  [{done}/{len(todo)}] {sp:28s} GC={vec[0]:.4f} CpG_OE={vec[1]:.3f} ({time.time()-t0:.1f}s)",
                        flush=True,
                    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.out, stats)
    meta = {
        "n_species": len(species),
        "dim": 18,
        "features": ["GC", "CpG_OE", *DINUCS],
        "missing": missing,
        "sample_every": args.sample_every,
        "max_bases": args.max_bases,
        "gc_range": [float(stats[:, 0].min()), float(stats[:, 0].max())],
        "cpg_oe_range": [float(stats[:, 1].min()), float(stats[:, 1].max())],
        "elapsed_sec": round(time.time() - t0, 2),
    }
    args.out.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"wrote {args.out} shape={stats.shape} missing={len(missing)} gc={meta['gc_range']} cpg={meta['cpg_oe_range']} ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
