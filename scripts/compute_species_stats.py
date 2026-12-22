"""Compute ID-free genomic composition statistics per species.

Produces an ``(N, 18)`` ``float32`` array ``species_stats.npy`` aligned with
``species.txt``:
  - col 0    : ``GC`` fraction (``(G + C) / (A + C + G + T)``)
  - col 1    : ``CpG O/E`` (``P(CG) / max(P(C) * P(G), 1e-6)``)
  - cols 2-17: 16 dinucleotide frequencies (``AA, AC, AG, AT, CA, ..., TT``)

Completely species-ID-free and zero-shot: any unseen species with a genome
FASTA can compute the same 18 floats in ~1 second.

Example:
    python scripts/compute_species_stats.py \
      --species data-root/prepared-phylo-dist/Amniota50_exon64/species.txt \
      --genomes-dir data-root/shared_species/rawGenomes \
      --out data-root/prepared-phylo-dist/Amniota50_exon64/species_stats.npy
"""

from __future__ import annotations

import argparse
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


def compute_fasta_stats(path: Path, max_bases: int = 20_000_000) -> np.ndarray:
    """Stream a genome FASTA(.gz) up to ``max_bases`` valid ACGT bases."""
    opener = gzip.open if str(path).endswith(".gz") else open
    base_counts = np.zeros(4, dtype=np.int64)
    dinuc_counts = np.zeros(16, dtype=np.int64)
    seen = 0
    prev = 255
    with opener(path, "rb") as fh:
        for line in fh:
            if line.startswith(b">"):
                prev = 255
                continue
            arr = _BASE_LUT[np.frombuffer(line.rstrip(b"\r\n"), dtype=np.uint8)]
            if arr.size == 0:
                continue
            valid = arr < 4
            v = arr[valid]
            if v.size == 0:
                prev = 255
                continue
            base_counts += np.bincount(v, minlength=4)
            # Only count contiguous valid dinucleotide pairs (no crossing N/gaps/newlines-at-header)
            if arr.size >= 2:
                a0, a1 = arr[:-1], arr[1:]
                ok = (a0 < 4) & (a1 < 4)
                if ok.any():
                    dinuc_counts += np.bincount(a0[ok].astype(np.int64) * 4 + a1[ok].astype(np.int64), minlength=16)
            if prev < 4 and arr[0] < 4:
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--species", type=Path, required=True)
    parser.add_argument("--genomes-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-bases", type=int, default=20_000_000)
    args = parser.parse_args()

    t0 = time.time()
    species = [l.strip() for l in args.species.read_text().splitlines() if l.strip()]
    stats = np.zeros((len(species), 18), dtype=np.float32)
    missing = []
    for i, sp in enumerate(species):
        p = find_genome(args.genomes_dir, sp)
        if p is None:
            missing.append(sp)
            continue
        stats[i] = compute_fasta_stats(p, max_bases=args.max_bases)
        print(f"  [{i+1}/{len(species)}] {sp:28s} GC={stats[i,0]:.4f} CpG_OE={stats[i,1]:.3f}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.out, stats)
    meta = {
        "n_species": len(species),
        "dim": 18,
        "features": ["GC", "CpG_OE", *DINUCS],
        "missing": missing,
        "max_bases": args.max_bases,
        "gc_range": [float(stats[:, 0].min()), float(stats[:, 0].max())],
        "cpg_oe_range": [float(stats[:, 1].min()), float(stats[:, 1].max())],
        "elapsed_sec": round(time.time() - t0, 2),
    }
    args.out.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"wrote {args.out} shape={stats.shape} missing={len(missing)} ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
