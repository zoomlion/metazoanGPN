"""Extend CNE alignment blocks with genomic flanks and re-align with FAMSA.

One script, one pass per genome, parallel across species:

    element FASTA (### blocks + ungapped ``ref`` skeleton)
      -> extract +/-E bp flanks per species from genome FASTAs
      -> FAMSA align each extended block (parallel)
      -> write the same blocks with extended coordinates, ref row dropped

The original ungapped core (including soft-mask case) is preserved; only the
flanks are new.  Extensions are clamped to half the gap to the neighbouring
element on the same ``ref`` scaffold, and to contig bounds.

Example::

    scripts/extend_cne.py in.fas out_ext64.fas --clade Gnathostomata \
        --extend 64 --min-span 256 --extract-workers 16 --workers 16
"""

from __future__ import annotations

import argparse
import atexit
import gzip
import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

from metazoangpn.data.common import COMPLEMENT_TABLE, iter_blocks, parse_header  # noqa: E402
from metazoangpn.data.specs import REF_LABEL, resolve_spec  # noqa: E402

DEFAULT_GENOME_DIR = (
    "/data01/zhengjiangmin/Source/Genomes/All_Genomes/Needed_genomes/renamed"
)
TMP_ROOT = Path("/dev/shm") if Path("/dev/shm").is_dir() else Path("/tmp/opencode")

Request = tuple[int, str, int, int, str, int, int, str]
# block_id, accession(no version), start, end, strand, left, right, ungapped core


@dataclass
class Row:
    species: str
    accession: str
    strand: str
    start: int
    end: int
    seq: str


@dataclass
class Block:
    index: int
    ref_accession: str
    ref_start: int
    ref_end: int
    ref_span: int
    rows: list[Row]
    left: int = 0
    right: int = 0


def revcomp(seq: str) -> str:
    return seq.translate(COMPLEMENT_TABLE)[::-1]


def ungap(seq: str) -> str:
    return seq.replace("-", "")


def parse_blocks(path: Path, species_set: set[str], limit: int | None) -> list[Block]:
    blocks: list[Block] = []
    for rows in iter_blocks(str(path)):
        if limit is not None and len(blocks) >= limit:
            break
        ref = None
        parsed: list[Row] = []
        seen: set[str] = set()
        duplicate = False
        for header, seq in rows:
            species = header.split(".", 1)[0]
            if species == REF_LABEL:
                ref = (header, seq)
                continue
            if species not in species_set:
                continue
            if species in seen:
                duplicate = True
                break
            seen.add(species)
            try:
                sp, accession, strand, start, end = parse_header(header)
            except (ValueError, IndexError):
                continue
            parsed.append(Row(sp, accession, strand, start, end, seq))
        if ref is None or not parsed or duplicate:
            continue
        _, accession, _, start, end = parse_header(ref[0])
        span = len(ref[1])
        if span == 0 or end - start + 1 != span:
            continue
        if any(len(row.seq) != span for row in parsed):
            continue
        blocks.append(Block(len(blocks), accession, start, end, span, parsed))
    return blocks


def clamp_extensions(blocks: list[Block], extend: int, min_span: int) -> None:
    by_scaffold: dict[str, list[Block]] = defaultdict(list)
    for block in blocks:
        by_scaffold[block.ref_accession].append(block)
    for scaffold_blocks in by_scaffold.values():
        scaffold_blocks.sort(key=lambda block: block.ref_start)
        for position, block in enumerate(scaffold_blocks):
            left_gap = (
                block.ref_start - scaffold_blocks[position - 1].ref_end - 1
                if position > 0
                else 10**9
            )
            right_gap = (
                scaffold_blocks[position + 1].ref_start - block.ref_end - 1
                if position + 1 < len(scaffold_blocks)
                else 10**9
            )
            max_left = max(0, min(extend, left_gap // 2))
            max_right = max(0, min(extend, right_gap // 2))
            left, right = max_left, max_right
            while block.ref_span + left + right < min_span and (
                left < max_left or right < max_right
            ):
                if left <= right and left < max_left:
                    left += 1
                elif right < max_right:
                    right += 1
                else:
                    break
            block.left, block.right = left, right


def _open_genome_stream(path: Path):
    """Stream .gz using pigz when available (3-8x faster than stdlib gzip)."""
    pigz = shutil.which("pigz")
    if path.suffix == ".gz" and pigz:
        proc = subprocess.Popen(
            [pigz, "-dc", "-p", "2", str(path)],
            stdout=subprocess.PIPE,
            bufsize=16 << 20,
        )
        return proc.stdout, proc
    if path.suffix == ".gz":
        return gzip.open(str(path), "rb"), None
    return path.open("rb"), None


def iter_contigs(path: Path, wanted: set[str]):
    """Yield (accession_without_version, sequence) for wanted contigs only."""

    handle, proc = _open_genome_stream(path)
    try:
        buffer = b""
        header: str | None = None
        chunks: list[bytes] = []
        found: set[str] = set()
        while True:
            data = handle.read(16 << 20)
            if not data:
                if header is not None and header in wanted and header not in found:
                    yield header, b"".join(chunks)
                return
            buffer += data
            lines = buffer.split(b"\n")
            buffer = lines.pop()
            for line in lines:
                if line.startswith(b">"):
                    if header is not None and header in wanted:
                        yield header, b"".join(chunks)
                        found.add(header)
                        if len(found) == len(wanted):
                            return
                    header = line[1:].split()[0].decode().split(".")[0]
                    chunks = []
                elif header is not None and header in wanted:
                    chunks.append(line.strip())
    finally:
        handle.close()
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.kill()


def extract_species(
    species: str, genome_path: Path, requests: list[Request]
) -> tuple[str, dict[int, tuple[str, int, int, int]], dict]:
    by_accession: dict[str, list[Request]] = defaultdict(list)
    for request in requests:
        by_accession[request[1]].append(request)
    wanted = set(by_accession)
    results: dict[int, tuple[str, int, int, int]] = {}
    stats = {"requests": len(requests), "contigs_missing": 0, "clamped_left": 0,
             "clamped_right": 0, "blocks_core_mismatch": 0, "bases_missing": 0}

    processed: set[str] = set()
    for accession, seq_bytes in iter_contigs(genome_path, wanted):
        processed.add(accession)
        seq = seq_bytes.decode("ascii", errors="replace")
        for block_id, _, start, end, strand, left, right, core in by_accession[accession]:
            core_plus = seq[start - 1 : end]
            if len(core_plus) != end - start + 1:
                stats["contigs_missing"] += 1
                continue
            observed = core_plus.upper()
            expected = core.upper()
            if strand == "-":
                observed = revcomp(observed)
            if observed != expected:
                stats["blocks_core_mismatch"] += 1
                stats["bases_missing"] += sum(
                    1 for a, b in zip(expected, observed) if a != b
                )
            new_start = max(0, start - 1 - left)
            new_end = min(len(seq), end + right)
            if (start - 1) - new_start < left:
                stats["clamped_left"] += 1
            if new_end - end < right:
                stats["clamped_right"] += 1
            if strand == "+":
                extended = seq[new_start : start - 1] + core + seq[end : new_end]
            else:
                extended = (
                    revcomp(seq[end : new_end])
                    + core
                    + revcomp(seq[new_start : start - 1])
                )
            results[block_id] = (extended, new_start + 1, new_end, 0)

    stats["contigs_missing"] += len(wanted - processed)
    return species, results, stats


_WORKER_DIR: Path | None = None


def _worker_scratch() -> Path:
    """Reuse one /dev/shm scratch directory per worker process."""
    global _WORKER_DIR
    if _WORKER_DIR is None:
        TMP_ROOT.mkdir(parents=True, exist_ok=True)
        _WORKER_DIR = TMP_ROOT / f"cne_famsa_{os.getpid()}"
        _WORKER_DIR.mkdir(parents=True, exist_ok=True)
        atexit.register(lambda p=_WORKER_DIR: shutil.rmtree(p, ignore_errors=True))
    return _WORKER_DIR


def _famsa_align_one(args: tuple[list[tuple[str, str]], str]) -> tuple[list[tuple[str, str]], bool]:
    rows, famsa = args
    return famsa_align(rows, famsa)


def famsa_align(rows: list[tuple[str, str]], famsa: str) -> tuple[list[tuple[str, str]], bool]:
    workdir = _worker_scratch()
    source = workdir / "in.fa"
    target = workdir / "out.fa"
    try:
        source.write_text(
            "".join(f">{header}\n{seq}\n" for header, seq in rows), encoding="utf-8"
        )
        subprocess.run(
            [famsa, "-t", "1", str(source), str(target)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        aligned: dict[str, str] = {}
        header = None
        chunks: list[str] = []
        with target.open() as handle:
            for line in handle:
                line = line.rstrip("\n")
                if line.startswith(">"):
                    if header is not None:
                        aligned[header] = "".join(chunks)
                    header = line[1:]
                    chunks = []
                elif header is not None:
                    chunks.append(line)
            if header is not None:
                aligned[header] = "".join(chunks)
        return [(header, aligned.get(header, seq)) for header, seq in rows], True
    except Exception:
        return rows, False


def _find_genome(genome_dir: Path, species: str) -> Path | None:
    for ext in (".fna.gz", ".fa.gz", ".fasta.gz", ".fna", ".fa"):
        cand = genome_dir / f"{species}{ext}"
        if cand.exists():
            return cand
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("element_path", type=Path)
    parser.add_argument("out_path", type=Path)
    parser.add_argument("--clade", required=True)
    parser.add_argument("--spec", type=Path)
    parser.add_argument("--genome-dir", type=Path, default=Path(DEFAULT_GENOME_DIR))
    parser.add_argument("--extend", type=int, default=64)
    parser.add_argument("--min-span", type=int, default=256)
    parser.add_argument("--species", help="comma-separated subset for a smoke test")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--extract-workers", type=int, default=16)
    parser.add_argument("--workers", type=int, default=16, help="FAMSA workers")
    parser.add_argument("--famsa", default="famsa")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if args.out_path.exists() and not args.force:
        raise SystemExit(f"{args.out_path} exists; pass --force")
    spec = resolve_spec(args.clade, args.spec)
    species_set = set(spec.species)
    if args.species:
        species_set &= {name.strip() for name in args.species.split(",")}

    blocks = parse_blocks(args.element_path, species_set, args.limit)
    clamp_extensions(blocks, args.extend, args.min_span)
    print(f"blocks={len(blocks)} species={len(species_set)}", flush=True)

    requests: dict[str, list[Request]] = defaultdict(list)
    for block in blocks:
        for row in block.rows:
            if row.species not in species_set:
                continue
            requests[row.species].append(
                (
                    block.index,
                    row.accession.split(".")[0],
                    row.start,
                    row.end,
                    row.strand,
                    block.left,
                    block.right,
                    ungap(row.seq),
                )
            )

    sequences: dict[int, dict[str, tuple[str, int, int, int]]] = defaultdict(dict)
    extraction_stats: dict[str, dict] = {}
    jobs = []
    for species, items in requests.items():
        genome_path = _find_genome(args.genome_dir, species)
        if genome_path is None:
            extraction_stats[species] = {"missing_genome": True}
            continue
        jobs.append((species, genome_path, items))

    with ProcessPoolExecutor(max_workers=args.extract_workers) as pool:
        futures = {
            pool.submit(extract_species, species, path, items): species
            for species, path, items in jobs
        }
        for future in as_completed(futures):
            species, results, stats = future.result()
            extraction_stats[species] = stats
            for block_id, value in results.items():
                sequences[block_id][species] = value
            print(f"  extracted {species}: {len(results)} blocks", flush=True)

    # Free request copies before building FAMSA task list
    requests.clear()

    histogram: dict[str, int] = defaultdict(int)
    for block in blocks:
        histogram[str(block.left)] += 1
        histogram[str(block.right)] += 1

    def task_iter():
        for block in blocks:
            ext_map = sequences.pop(block.index, None) or {}
            rows = []
            for row in block.rows:
                extended = ext_map.get(row.species)
                if extended is None:
                    rows.append(
                        (
                            f"{row.species}.{row.accession}{row.strand}:{row.start}-{row.end}",
                            ungap(row.seq),
                        )
                    )
                else:
                    seq, new_start, new_end, _ = extended
                    rows.append(
                        (
                            f"{row.species}.{row.accession}{row.strand}:{new_start}-{new_end}",
                            seq,
                        )
                    )
            block.rows = []  # release raw block sequences immediately
            yield (rows, args.famsa)

    # Stream results directly to disk with chunksize to avoid 300k+ Future objects
    n_blocks = len(blocks)
    famsa_failures = 0
    args.out_path.parent.mkdir(parents=True, exist_ok=True)
    with (
        args.out_path.open("w", encoding="utf-8") as out,
        ProcessPoolExecutor(max_workers=args.workers) as pool,
    ):
        done = 0
        for rows, ok in pool.map(_famsa_align_one, task_iter(), chunksize=64):
            if not ok:
                famsa_failures += 1
            out.write("###\n")
            for header, seq in rows:
                out.write(f">{header}\n{seq}\n")
            done += 1
            if done % 25000 == 0:
                print(f"  aligned {done:,}/{n_blocks:,} blocks (failures={famsa_failures})", flush=True)

    qa = {
        "input": str(args.element_path),
        "output": str(args.out_path),
        "clade": args.clade,
        "extend": args.extend,
        "min_span": args.min_span,
        "blocks": n_blocks,
        "famsa_failures": famsa_failures,
        "extend_histogram": dict(sorted(histogram.items(), key=lambda kv: int(kv[0]))),
        "extraction": extraction_stats,
    }
    qa_path = args.out_path.with_suffix(args.out_path.suffix + ".qa.json")
    qa_path.write_text(json.dumps(qa, indent=2) + "\n")
    print(json.dumps({k: v for k, v in qa.items() if k != "extraction"}, indent=2))
    print(f"wrote {args.out_path}")


if __name__ == "__main__":
    main()
