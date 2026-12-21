"""Categorical-Jacobian dependency map on genomic exon elements (splice grammar).

Same substitution protocol as ``nucleotide_dependency.py`` (Tomaz da Silva et
al., Nat Genet 2025): for a target column ``j`` the column is masked in *every*
species, then the query base at column ``i`` is substituted by each of the three
alternative bases and the resulting change in the query's log-probabilities at
``j`` is recorded.  ``D[i, j]`` is the maximum absolute log-odds change over the
alternative bases and the four target bases.

``nucleotide_dependency.py`` anchors on a PWM hit in CNE blocks; here the anchor
is the canonical splice site, so the map shows exon grammar: GT/AG coupling,
branch-point to acceptor contacts, and codon (period-3) structure.

Example
-------
    PYTHONPATH=src python scripts/exon_dependency.py \
      --model outputs/axial-mix64-ho-all/model.pt \
      --elements data-root/raw/Amniota_exon64/elements.fas \
      --species-order data-root/prepared-phylo-dist/Amniota_exon64/species.txt \
      --phylo data-root/prepared-phylo-dist/Amniota_exon64 \
      --anchor donor --n-elements 16 --holdout-chroms chr19,chr20,chr21,chr22,chrX \
      --out-dir benchmark/results/axial/exon_dependency_mix64_ho_all_donor
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from gpn.data import Tokenizer
from metazoangpn.data.common import chrom_from_accession
from metazoangpn.models.axial import GAP, MASK_ID, VOCAB, AxialMSA

FLANK = 64


def read_blocks(path: Path, stride: int, limit: int | None = None):
    """Yield (rows, headers) for every ``###`` block, subsampled by ``stride``."""
    with path.open("rb") as handle:
        block, header, index = [], None, 0
        for line in handle:
            if line.startswith(b"###"):
                if block:
                    if index % stride == 0:
                        yield block, header
                    index += 1
                    if limit is not None and index >= limit:
                        return
                block, header = [], {}
                continue
            if line.startswith(b">"):
                header = line[1:].decode("ascii", "replace").strip()
                block.append(">" + header)
            elif block:
                block.append(line.strip().decode("ascii", "replace"))
    if block and index % stride == 0:
        yield block, header


def parse_block(lines: list[str]) -> tuple[dict[str, str], dict[str, str]]:
    rows: dict[str, list[str]] = {}
    headers: dict[str, str] = {}
    name = None
    for entry in lines:
        if entry.startswith(">"):
            name = entry[1:].split(".")[0]
            headers[name] = entry[1:]
            rows[name] = []
        elif name is not None:
            rows[name].append(entry)
    return {k: "".join(v) for k, v in rows.items()}, headers


def core_bounds(seq: str, flank: int = FLANK) -> tuple[int, int] | None:
    """Alignment columns of the CDS core, given ``flank`` intronic bases each side."""
    nongap = np.flatnonzero(np.frombuffer(seq.encode("ascii"), dtype=np.uint8) != 45)
    if len(nongap) < 2 * flank + 4:
        return None
    return int(nongap[flank]), int(nongap[-flank - 1])


def build_matrix(rows: dict[str, str], species: list[str], vocab: dict[str, int],
                 anchor_col: int, window: int) -> tuple[np.ndarray, int] | None:
    length = len(next(iter(rows.values())))
    start = anchor_col - window // 2
    start = max(0, min(start, max(0, length - window)))
    matrix = np.full((window, len(species)), GAP, dtype=np.int64)
    for name, seq in rows.items():
        position = species.index(name) if name in species else None
        if position is None:
            continue
        ids = np.array([vocab.get(ch.upper(), 0) for ch in seq], dtype=np.int64)
        piece = ids[start:start + window]
        matrix[:len(piece), position] = piece
    return matrix, anchor_col - start


def forward_probs_array(model, tokens_np, target, query, pairwise, device, batch_size):
    """Log-probabilities at (target, query) for a batch of probe matrices."""
    out = []
    for offset in range(0, len(tokens_np), batch_size):
        chunk = torch.from_numpy(tokens_np[offset:offset + batch_size]).long().to(device)
        present = (chunk != GAP).any(dim=1)
        with torch.inference_mode():
            logits = model(chunk, pairwise, present)
        out.append(logits[:, target, query, :].float().log_softmax(dim=-1).cpu().numpy())
    return np.concatenate(out, axis=0)


def dependency_map(model, matrix, query, pairwise, device, batch_size, targets=None,
                   band=None, verbose=True):
    """Masked-target categorical Jacobian: D[i, j] for every (i, j)."""
    window = matrix.shape[0]
    ref_ids = matrix[:, query].copy()
    dep = np.zeros((window, window), dtype=np.float32)
    order = list(range(window)) if targets is None else list(targets)
    for step, target in enumerate(order, start=1):
        base = matrix.copy()
        base[target, :] = MASK_ID
        ref = forward_probs_array(model, base[None], target, query, pairwise, device, 1)[0]

        positions = np.array([q for q in range(window)
                              if q != target and (band is None or abs(q - target) <= band)])
        alts = [(q, b) for q in positions for b in range(1, 5) if b != ref_ids[q]]
        probe_pos = np.array([q for q, _ in alts])
        probe_base = np.array([b for _, b in alts])
        tokens = np.repeat(base[None], len(alts), axis=0)
        tokens[np.arange(len(alts)), probe_pos, query] = probe_base

        probs = forward_probs_array(model, tokens, target, query, pairwise, device, batch_size)
        delta = np.abs(probs - ref).max(axis=1)
        np.maximum.at(dep[:, target], probe_pos, delta.astype(np.float32))
        if verbose and step % 16 == 0:
            print(f"    target {step}/{len(order)}", flush=True)
    return dep


def plot_single(dep, matrix, query, anchor, out: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 6.2))
    im = ax.imshow(dep, cmap="magma", aspect="auto", vmin=0)
    ax.axvline(anchor, color="cyan", lw=0.8, alpha=0.8)
    ax.axhline(anchor, color="cyan", lw=0.8, alpha=0.8)
    ax.set_xlabel("target column")
    ax.set_ylabel("substituted column")
    ax.set_title(title, fontsize=9)
    fig.colorbar(im, ax=ax, label="max |Δ log p|")
    fig.tight_layout()
    fig.savefig(out, dpi=220)
    plt.close(fig)


def stats_from(dep: np.ndarray, anchor: int) -> dict:
    window = dep.shape[0]
    idx = np.arange(window)
    gap = idx[:, None] - idx[None, :]
    off = gap != 0
    by_distance = {}
    for d in (1, 2, 3, 4, 5, 6, 10, 20, 40, 60):
        mask = np.abs(gap) == d
        by_distance[str(d)] = float(dep[mask].mean()) if mask.any() else float("nan")
    period3 = {
        "same": float(dep[(np.abs(gap) % 3 == 0) & off].mean()),
        "other": float(dep[(np.abs(gap) % 3 != 0) & off].mean()),
    }
    # canonical dinucleotide coupling, both directions, without the diagonal
    dinuc = {}
    for name, pos in (("anchor_next", anchor + 1), ("anchor_prev", anchor - 1)):
        if 0 <= pos < window:
            dinuc[name] = float(dep[anchor, pos] + dep[pos, anchor]) / 2
    return {
        "mean_offdiag": float(dep[off].mean()),
        "max": float(dep.max()),
        "period3": period3,
        "period3_ratio": period3["same"] / period3["other"] if period3["other"] else float("nan"),
        "by_distance": by_distance,
        "dinucleotide": dinuc,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--elements", type=Path, required=True)
    parser.add_argument("--species-order", type=Path, required=True)
    parser.add_argument("--phylo", type=Path, required=True)
    parser.add_argument("--query-species", default="Homo_sapiens")
    parser.add_argument("--window", type=int, default=128)
    parser.add_argument("--anchor", choices=["donor", "acceptor", "mid"], default="donor")
    parser.add_argument("--n-elements", type=int, default=16)
    parser.add_argument("--stride", type=int, default=20,
                        help="take every Nth block (blocks are ordered by gene)")
    parser.add_argument("--holdout-chroms", default=None)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--dtype", choices=["fp32", "bf16"], default="fp32")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--band", type=int, default=None,
                        help="only substitute within +-band of each target (dependency decays fast)")
    parser.add_argument("--target-shard", default=None,
                        help="i/n: compute only every n-th target starting at i (4-GPU split)")
    parser.add_argument("--targets", default=None,
                        help="comma/range of target columns, e.g. 56:72 (debugging)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    species = [l.strip() for l in args.species_order.read_text().splitlines() if l.strip()]
    query = species.index(args.query_species)
    tokenizer = Tokenizer()
    vocab = {b: i for i, b in enumerate(tokenizer.vocab)}

    pairwise = torch.tensor(np.load(args.phylo / "pairwise.npy"), dtype=torch.float32,
                            device=args.device)
    model = AxialMSA(len(species), args.window, dim=512, heads=8, layers=8, ffn=2048)
    state = torch.load(args.model, map_location="cpu")
    if all(k.startswith("module.") for k in state):
        state = {k[len("module."):]: v for k, v in state.items()}
    model.load_state_dict(state)
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    model.eval().to(device=args.device, dtype=dtype)
    pairwise = pairwise.to(dtype)
    if args.compile:
        model = torch.compile(model, mode="reduce-overhead")

    holdout = ({c.strip() for c in args.holdout_chroms.split(",") if c.strip()}
               if args.holdout_chroms else None)

    maps, metas = [], []
    seen = 0
    for lines, _ in read_blocks(args.elements, args.stride):
        if len(maps) >= args.n_elements:
            break
        rows, headers = parse_block(lines)
        human = rows.get(args.query_species)
        if not human:
            continue
        if holdout is not None:
            header = headers.get(args.query_species, "")
            accession = header.split(".", 1)[1].rsplit(":", 1)[0][:-1] if "." in header else ""
            if chrom_from_accession(accession) not in holdout:
                continue
        bounds = core_bounds(human)
        if bounds is None:
            continue
        core_start, core_end = bounds
        if args.anchor == "donor":
            anchor = core_end + 2
        elif args.anchor == "acceptor":
            anchor = core_start - 1
        else:
            anchor = (core_start + core_end) // 2
        built = build_matrix(rows, species, vocab, anchor, args.window)
        if built is None:
            continue
        matrix, anchor_local = built
        if not (0 <= anchor_local < args.window):
            continue
        print(f"[{len(maps) + 1}/{args.n_elements}] {headers.get(args.query_species, '?')} "
              f"core {core_start}-{core_end} anchor {anchor_local}", flush=True)
        targets = None
        if args.targets:
            if ":" in args.targets:
                lo, hi = args.targets.split(":")
                targets = range(int(lo), int(hi))
            else:
                targets = [int(x) for x in args.targets.split(",")]
        import time
        t0 = time.time()
        if args.target_shard:
            i_shard, n_shard = (int(v) for v in args.target_shard.split("/"))
            targets = range(i_shard, args.window, n_shard)
        dep = dependency_map(model, matrix, query, pairwise, torch.device(args.device),
                             args.batch_size, targets=targets, band=args.band)
        print(f"    {time.time() - t0:.1f}s for {len(list(targets)) if targets else args.window} targets",
              flush=True)
        maps.append(dep)
        metas.append({"header": headers.get(args.query_species, ""), "core": [core_start, core_end],
                      "anchor": int(anchor_local), "anchor_genomic": int(anchor),
                      "sequence": "".join(tokenizer.vocab[int(x)] for x in matrix[:, query]
                                          if int(x) < len(tokenizer.vocab))})
        seen += 1

    if not maps:
        raise SystemExit("no usable elements")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    anchor_local = metas[0]["anchor"]
    suffix = f"_shard{args.target_shard.replace('/', 'of')}" if args.target_shard else ""
    for i, (dep, meta) in enumerate(zip(maps, metas)):
        np.save(args.out_dir / f"dependency_{i:02d}{suffix}.npy", dep)
        plot_single(dep, None, query, meta["anchor"], args.out_dir / f"dependency_{i:02d}.png",
                    f"{args.anchor} {meta['header'].split(':')[0]}")
    if args.target_shard:
        print(f"shard {args.target_shard} done", flush=True)
        return
    mean_dep = np.mean(maps, axis=0)
    np.save(args.out_dir / "dependency_mean.npy", mean_dep)
    plot_single(mean_dep, None, query, anchor_local, args.out_dir / "dependency_mean.png",
                f"exon {args.anchor} dependency (n={len(maps)}), mean over elements")

    stats = stats_from(mean_dep, anchor_local)
    stats["n_elements"] = len(maps)
    stats["anchor"] = args.anchor
    stats["anchor_column"] = int(anchor_local)
    stats["model"] = str(args.model)
    (args.out_dir / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    (args.out_dir / "meta.json").write_text(json.dumps(metas, indent=2) + "\n")

    # downstream plots
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    d = list(range(1, 41))
    axes[0].plot(d, [stats["by_distance"].get(str(x), np.nan) for x in d], marker="o", ms=2)
    axes[0].set_xlabel("|i - j|")
    axes[0].set_ylabel("mean |Δ log p|")
    axes[0].set_title("dependency vs distance")
    idx = np.arange(mean_dep.shape[0])
    gap = np.abs(idx[:, None] - idx[None, :])
    same = [mean_dep[(gap % 3 == k) & (gap != 0)].mean() for k in range(3)]
    axes[1].bar(["i-j≡0", "i-j≡1", "i-j≡2"], same, color=["#2b6cb0", "#a0aec0", "#a0aec0"])
    axes[1].set_title("codon periodicity")
    fig.tight_layout()
    fig.savefig(args.out_dir / "summary.png", dpi=200)
    plt.close(fig)
    print(json.dumps(stats, indent=2), flush=True)
    print(f"wrote {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
