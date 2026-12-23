"""Build codon-aligned exon (CDS) element blocks for the Axial pipeline.

Pipeline
--------
1. parse each species' longest-transcript GFF (mRNA + CDS + phase);
2. group transcripts by gene symbol (every GFF carries a complete ``gene=``
   attribute, so this is exact and ~40x faster than an mmseqs RBH search;
   ambiguous symbols are resolved by protein length);
3. concatenate each gene's CDS in transcript order and verify that the
   translation matches the annotated protein;
4. align the orthologue proteins with MAFFT and back-translate the alignment
   into codons, so every alignment column is a codon position (no frameshifts);
5. keep species whose protein identity to the human reference is >= ``--min-ident``
   and whose coverage is >= ``--min-cov``; emit blocks in the ``###`` +
   ``>Species.Accession<strand>:start-end`` format used by the CNE files.

Example
-------
    PYTHONPATH=src python scripts/build_exon_elements.py \
      --data /data01/zhengjiangmin/project/CNEfinding/CNET_pbs/Amniota/data \
      --species data-root/prepared-phylo-dist/Amniota_ext64_new/species.txt \
      --work /tmp/exon_work --out elements_exon.fas --limit 2000
"""

from __future__ import annotations

import argparse
import gzip
import json
import pickle
import subprocess
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

COMPLEMENT = str.maketrans("ACGTNacgtn", "TGCANtgcan")
CODON_TABLE = {
    "TTT": "F", "TTC": "F", "TTA": "L", "TTG": "L",
    "CTT": "L", "CTC": "L", "CTA": "L", "CTG": "L",
    "ATT": "I", "ATC": "I", "ATA": "I", "ATG": "M",
    "GTT": "V", "GTC": "V", "GTA": "V", "GTG": "V",
    "TCT": "S", "TCC": "S", "TCA": "S", "TCG": "S",
    "CCT": "P", "CCC": "P", "CCA": "P", "CCG": "P",
    "ACT": "T", "ACC": "T", "ACA": "T", "ACG": "T",
    "GCT": "A", "GCC": "A", "GCA": "A", "GCG": "A",
    "TAT": "Y", "TAC": "Y", "TAA": "*", "TAG": "*",
    "CAT": "H", "CAC": "H", "CAA": "Q", "CAG": "Q",
    "AAT": "N", "AAC": "N", "AAA": "K", "AAG": "K",
    "GAT": "D", "GAC": "D", "GAA": "E", "GAG": "E",
    "TGT": "C", "TGC": "C", "TGA": "*", "TGG": "W",
    "CGT": "R", "CGC": "R", "CGA": "R", "CGG": "R",
    "AGT": "S", "AGC": "S", "AGA": "R", "AGG": "R",
    "GGT": "G", "GGC": "G", "GGA": "G", "GGG": "G",
}


def revcomp(seq: str) -> str:
    return seq.translate(COMPLEMENT)[::-1]


def translate(seq: str) -> str:
    seq = seq.upper()
    return "".join(CODON_TABLE.get(seq[i : i + 3], "X") for i in range(0, len(seq) - 2, 3))


# ---------------------------------------------------------------- GFF / Pep


def parse_gff(path: Path) -> dict[str, dict]:
    """mRNA id -> chrom/strand/gene/cds segments (1-based inclusive)."""
    genes: dict[str, dict] = {}
    cds: dict[str, list[tuple[int, int, int]]] = defaultdict(list)
    with open(path) as handle:
        for line in handle:
            if line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 9:
                continue
            chrom, _, feature, start, end, _, strand, phase, attrs = parts[:9]
            if feature == "mRNA":
                ident = None
                gene = ""
                for field in attrs.split(";"):
                    if field.startswith("ID="):
                        ident = field[3:]
                    elif field.startswith("gene="):
                        gene = field[5:]
                if ident is None:
                    continue
                genes[ident] = {
                    "chrom": chrom,
                    "strand": strand,
                    "gene": gene,
                    "start": int(start),
                    "end": int(end),
                }
            elif feature == "CDS":
                parents = ""
                for field in attrs.split(";"):
                    if field.startswith("Parent="):
                        parents = field[7:]
                        break
                if not parents:
                    continue
                parent = parents.split(",")[0]
                ph = int(phase) if phase in {"0", "1", "2"} else 0
                cds[parent].append((int(start), int(end), ph))
    keep = {}
    for ident, entry in genes.items():
        segments = cds.get(ident)
        if not segments:
            continue
        entry["segs"] = sorted(segments, key=lambda x: x[0], reverse=entry["strand"] == "-")
        keep[ident] = entry
    return keep


def parse_pep(path: Path) -> dict[str, str]:
    seqs: dict[str, str] = {}
    name = None
    chunks: list[str] = []
    with open(path) as handle:
        for line in handle:
            if line.startswith(">"):
                if name is not None:
                    seqs[name] = "".join(chunks)
                name = line[1:].split()[0]
                chunks = []
            else:
                chunks.append(line.strip())
    if name is not None:
        seqs[name] = "".join(chunks)
    return seqs


# ---------------------------------------------------------------- genome cut


def extract_cds(genome_path: Path, genes: dict[str, dict], wanted: set[str]) -> dict[str, str]:
    """Stream a gzipped genome once; return concatenated CDS per transcript."""
    by_chrom: dict[str, list[tuple[int, int, str]]] = defaultdict(list)
    for ident in wanted:
        entry = genes.get(ident)
        if entry is None:
            continue
        for start, end, _ in entry["segs"]:
            by_chrom[entry["chrom"]].append((start - 1, end, ident))
    for chrom in by_chrom:
        by_chrom[chrom].sort()

    pieces: dict[str, list[str]] = defaultdict(list)
    opener = gzip.open if genome_path.suffix == ".gz" else open
    current: str | None = None
    buf: list[str] = []
    intervals: list[tuple[int, int, str]] = []

    def flush() -> None:
        if current is None or current not in by_chrom:
            return
        seq = "".join(buf).upper()
        for start, end, ident in intervals:
            pieces[ident].append(seq[start:end])

    with opener(genome_path, "rt") as handle:
        for line in handle:
            if line.startswith(">"):
                flush()
                buf = []
                current = line[1:].split()[0]
                intervals = by_chrom.get(current, [])
            else:
                buf.append(line.strip())
    flush()

    out: dict[str, str] = {}
    for ident, chunks in pieces.items():
        seq = "".join(chunks)
        if genes[ident]["strand"] == "-":
            seq = revcomp(seq)
        out[ident] = seq
    return out


# ---------------------------------------------------------------- grouping


def load_groups(path: Path, reference: str | None = None) -> dict[str, dict[str, str]]:
    """Read an orthogroup TSV (group, species, transcript).

    When ``reference`` is given, only groups containing that species are kept
    and keyed by its transcript ID.  When ``reference`` is ``None`` (default),
    all orthogroups are kept (reference-free), keyed by the group ID.
    """
    by_group: dict[str, dict[str, str]] = defaultdict(dict)
    with path.open() as handle:
        next(handle, None)
        for line in handle:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            group, sp, ident = parts[:3]
            by_group[group][sp] = ident
    if reference is None:
        return dict(by_group)
    groups: dict[str, dict[str, str]] = {}
    for members in by_group.values():
        ref_id = members.get(reference)
        if not ref_id:
            continue
        groups[ref_id] = {sp: ident for sp, ident in members.items() if sp != reference}
    return groups


def symbol_groups(
    genes: dict[str, dict], peps: dict[str, dict], reference: str = "Homo_sapiens"
) -> dict[str, dict[str, str]]:
    """Group transcripts by gene symbol, one transcript per species."""
    index: dict[str, dict[str, list[str]]] = {}
    for sp, table in genes.items():
        idx: dict[str, list[str]] = defaultdict(list)
        for ident, entry in table.items():
            if entry["gene"]:
                idx[entry["gene"].upper()].append(ident)
        index[sp] = idx

    groups: dict[str, dict[str, str]] = {}
    for human, entry in genes[reference].items():
        symbol = entry["gene"].upper()
        if not symbol:
            continue
        ref_len = len(peps[reference].get(human, ""))
        mapping: dict[str, str] = {}
        for sp in genes:
            if sp == reference:
                continue
            candidates = index[sp].get(symbol)
            if not candidates:
                continue
            if len(candidates) == 1:
                mapping[sp] = candidates[0]
            else:
                mapping[sp] = min(
                    candidates, key=lambda c: abs(len(peps[sp].get(c, "")) - ref_len)
                )
        if mapping:
            groups[human] = mapping
    return groups


# ---------------------------------------------------------------- alignment


def run_famsa(rows: list[tuple[str, str]], work: Path, tag: str, famsa_bin: str = "famsa") -> dict[str, str]:
    safe_tag = tag.replace("|", "_").replace("/", "_")
    src = work / f"aln_{safe_tag}.fa"
    dst = work / f"aln_{safe_tag}.out.fa"
    src.write_text("".join(f">{k}\n{v}\n" for k, v in rows))
    try:
        proc = subprocess.run(
            [famsa_bin, "-t", "1", str(src), str(dst)],
            capture_output=True, text=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(proc.stderr[-1000:])
        text = dst.read_text()
    finally:
        src.unlink(missing_ok=True)
        dst.unlink(missing_ok=True)
    aligned: dict[str, str] = {}
    name = None
    chunks: list[str] = []
    for line in text.splitlines():
        if line.startswith(">"):
            if name is not None:
                aligned[name] = "".join(chunks)
            name = line[1:].split()[0]
            chunks = []
        else:
            chunks.append(line.strip())
    if name is not None:
        aligned[name] = "".join(chunks)
    return aligned


def mafft(rows: list[tuple[str, str]], work: Path, tag: str) -> dict[str, str]:
    path = work / f"aln_{tag}.fa"
    path.write_text("".join(f">{k}\n{v}\n" for k, v in rows))
    proc = subprocess.run(
        ["mafft", "--auto", "--quiet", "--anysymbol", "--thread", "1", str(path)],
        capture_output=True, text=True,
    )
    path.unlink(missing_ok=True)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr[-1000:])
    aligned: dict[str, str] = {}
    name = None
    chunks: list[str] = []
    for line in proc.stdout.splitlines():
        if line.startswith(">"):
            if name is not None:
                aligned[name] = "".join(chunks)
            name = line[1:].split()[0]
            chunks = []
        else:
            chunks.append(line.strip())
    if name is not None:
        aligned[name] = "".join(chunks)
    return aligned


def backtranslate(aligned: str, cds: str) -> str | None:
    """Codon-expand an aligned protein row using its own CDS."""
    codons = [cds[i : i + 3] for i in range(0, len(cds) - 2, 3)]
    out: list[str] = []
    k = 0
    for residue in aligned:
        if residue == "-":
            out.append("---")
            continue
        if k >= len(codons):
            return None
        out.append(codons[k])
        k += 1
    if k != len(codons):
        return None
    return "".join(out)


def normalize_terminal_stop_x(tr: str, prot: str) -> str:
    """Strip a single trailing 'X' when ``03.asterisk2X.sh`` converted a stop codon to 'X'."""
    if prot.endswith("X") and len(prot) == len(tr) + 1:
        return prot[:-1]
    return prot


def align_group(payload) -> tuple[list[tuple[str, str]] | None, dict, int]:
    task, work, min_ident, min_cov, aligner, famsa_bin = payload
    human, cds_map, prot_map, meta = task
    local = {"dropped_translation": 0, "dropped_alignment": 0}

    rows: list[tuple[str, str]] = []
    trimmed: dict[str, str] = {}
    for sp, prot in prot_map.items():
        cds = cds_map[sp]
        tr = translate(cds).rstrip("*")
        prot = normalize_terminal_stop_x(tr, prot)
        if tr != prot:
            # Tolerate rare internal X/U/ambiguous-codon mismatches when length
            # matches exactly and >= 98% of residues agree.
            if len(tr) != len(prot) or len(prot) == 0:
                local["dropped_translation"] += 1
                continue
            matches = sum(
                1 for a, b in zip(tr, prot)
                if a == b or (a == "X" and b in {"U", "X"}) or (a == "*" and b == "U")
            )
            if matches / len(prot) < 0.98:
                local["dropped_translation"] += 1
                continue
        trimmed[sp] = cds[: len(prot) * 3]
        rows.append((sp, prot))
    if len(rows) < 4:
        return None, local, 0

    try:
        if aligner == "famsa":
            aligned = run_famsa(rows, work, human, famsa_bin=famsa_bin)
        else:
            aligned = mafft(rows, work, human)
    except Exception:
        local["dropped_alignment"] += 1
        return None, local, 0

    # Prefer Homo_sapiens as the QC representative when present; otherwise pick the
    # species whose protein length is closest to the group median (reference-free).
    ref_sp = "Homo_sapiens" if "Homo_sapiens" in aligned else None
    if ref_sp is None:
        lens = sorted((sum(1 for c in s if c != "-"), sp) for sp, s in aligned.items())
        if not lens:
            local["dropped_alignment"] += 1
            return None, local, 0
        ref_sp = lens[len(lens) // 2][1]
    ref_row = aligned.get(ref_sp)
    if ref_row is None:
        local["dropped_alignment"] += 1
        return None, local, 0
    ref_n = sum(1 for c in ref_row if c != "-")
    kept: list[str] = []
    for sp, _ in rows:
        row = aligned.get(sp)
        if row is None:
            continue
        pairs = sum(1 for a, b in zip(ref_row, row) if a != "-" and b != "-")
        if pairs == 0:
            continue
        ident = sum(1 for a, b in zip(ref_row, row) if a != "-" and a == b) / pairs
        cov = pairs / max(ref_n, 1)
        if ident >= min_ident and cov >= min_cov:
            kept.append(sp)
    if len(kept) < 4:
        return None, local, 0

    blocks: list[tuple[str, str]] = []
    length = None
    for sp in kept:
        row = aligned.get(sp)
        if row is None:
            continue
        nt = backtranslate(row, trimmed[sp])
        if nt is None:
            continue
        if length is None:
            length = len(nt)
        elif len(nt) != length:
            continue
        chrom, strand, start, end = meta[sp]
        blocks.append((f"{sp}.{chrom}{strand}:{start}-{end}", nt))
    if len(blocks) < 4:
        return None, local, 0
    return blocks, local, len(blocks)


# ---------------------------------------------------------------- driver


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--species", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--min-species", type=int, default=4)
    parser.add_argument("--min-ident", type=float, default=0.30)
    parser.add_argument("--min-cov", type=float, default=0.50)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--aligner", choices=("famsa", "mafft"), default="famsa",
                        help="protein MSA tool (famsa is ~10-20x faster than mafft --auto)")
    parser.add_argument("--famsa-bin", default="famsa")
    parser.add_argument("--tmp-dir", type=Path, default=None,
                        help="scratch dir for alignment temp files (defaults to /dev/shm if present)")
    parser.add_argument("--groups", type=Path, default=None,
                        help="orthogroup TSV; defaults to gene-symbol matching")
    parser.add_argument("--reference", default=None,
                        help="optional anchor species to filter groups by (default: none / reference-free)")
    args = parser.parse_args()

    args.work.mkdir(parents=True, exist_ok=True)
    species = [line.strip() for line in args.species.read_text().splitlines() if line.strip()]
    gff_dir = args.data / "Gff"
    pep_dir = args.data / "Pep"
    genome_dir = args.data / "rawGenomes"

    cache = args.work / "genes.pkl"
    if cache.exists():
        genes = pickle.loads(cache.read_bytes())
    else:
        genes = {}
        for sp in species:
            path = gff_dir / f"{sp}.gff"
            if not path.exists():
                print(f"WARNING: missing GFF for {sp}", file=sys.stderr)
                continue
            genes[sp] = parse_gff(path)
            print(f"  parsed {sp}: {len(genes[sp])} transcripts", flush=True)
        cache.write_bytes(pickle.dumps(genes))

    peps = {sp: parse_pep(pep_dir / f"{sp}.pep") for sp in genes}
    table = load_groups(args.groups, reference=args.reference) if args.groups else symbol_groups(genes, peps)

    if args.reference is None and args.groups is not None:
        groups = [(g, m) for g, m in table.items() if len(m) >= args.min_species]
    else:
        groups = [(h, m) for h, m in table.items() if len(m) + 1 >= args.min_species]
    groups.sort(key=lambda g: (-len(g[1]), g[0]))
    if args.limit:
        groups = groups[: args.limit]
    print(f"orthologue groups with >= {args.min_species} species: {len(groups)} (ref={args.reference or 'NONE'})", flush=True)

    jobs = []
    for sp in species:
        if sp not in genes:
            continue
        if args.reference is None and args.groups is not None:
            wanted = {m[sp] for _, m in groups if sp in m}
        elif sp == (args.reference or "Homo_sapiens"):
            wanted = {h for h, _ in groups}
        else:
            wanted = {m[sp] for _, m in groups if sp in m}
        if not wanted:
            continue
        genome = genome_dir / f"{sp}.fa.gz"
        if not genome.exists():
            print(f"WARNING: missing genome for {sp}", file=sys.stderr)
            continue
        jobs.append((sp, genes[sp], wanted, genome))

    cdss: dict[str, dict[str, str]] = {}
    with ProcessPoolExecutor(max_workers=min(len(jobs), args.workers)) as pool:
        futures = [(sp, pool.submit(extract_cds, genome, table, wanted)) for sp, table, wanted, genome in jobs]
        for sp, future in futures:
            cdss[sp] = future.result()
            print(f"  extracted CDS {sp}: {len(cdss[sp])}", flush=True)

    tasks = []
    for gkey, mapping in groups:
        cds_map: dict[str, str] = {}
        prot_map: dict[str, str] = {}
        meta: dict[str, tuple] = {}
        items = mapping.items() if (args.reference is None and args.groups is not None) else {args.reference or "Homo_sapiens": gkey, **mapping}.items()
        for sp, ident in items:
            cds = cdss.get(sp, {}).get(ident)
            if not cds:
                continue
            pep = peps[sp].get(ident, "")
            if not pep:
                continue
            entry = genes[sp][ident]
            cds_map[sp] = cds
            prot_map[sp] = pep.rstrip("*")
            meta[sp] = (
                entry["chrom"], entry["strand"],
                min(s for s, _, _ in entry["segs"]),
                max(e for _, e, _ in entry["segs"]),
            )
        if len(cds_map) < args.min_species:
            continue
        tasks.append((gkey, cds_map, prot_map, meta))

    stats = {
        "groups": len(groups),
        "attempted": len(tasks),
        "written": 0,
        "dropped_translation": 0,
        "dropped_alignment": 0,
        "species_hist": defaultdict(int),
        "lengths": [],
    }
    aln_work = args.tmp_dir if args.tmp_dir is not None else (
        Path("/dev/shm/gpn_exon_aln") if Path("/dev/shm").is_dir() else args.work
    )
    aln_work.mkdir(parents=True, exist_ok=True)
    print(f"aligning {len(tasks)} groups with {args.aligner} (workers={args.workers}, tmp={aln_work})", flush=True)
    payloads = [(t, aln_work, args.min_ident, args.min_cov, args.aligner, args.famsa_bin) for t in tasks]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as out_handle, ProcessPoolExecutor(max_workers=args.workers) as pool:
        done = 0
        for blocks, local, n in pool.map(align_group, payloads, chunksize=8):
            done += 1
            stats["dropped_translation"] += local["dropped_translation"]
            stats["dropped_alignment"] += local["dropped_alignment"]
            if blocks is not None:
                stats["written"] += 1
                stats["species_hist"][n] += 1
                stats["lengths"].append(len(blocks[0][1]))
                out_handle.write("###\n")
                for header, seq in blocks:
                    out_handle.write(f">{header}\n{seq}\n")
            if done % 1000 == 0:
                print(f"  aligned {done}/{len(tasks)} (written={stats['written']})", flush=True)

    lengths = np.array(stats["lengths"]) if stats["lengths"] else np.array([0])
    report = {
        "groups": stats["groups"],
        "attempted": stats["attempted"],
        "written": stats["written"],
        "dropped_translation": stats["dropped_translation"],
        "dropped_alignment": stats["dropped_alignment"],
        "species_hist": {str(k): v for k, v in sorted(stats["species_hist"].items())},
        "alignment_length": {
            "median": float(np.median(lengths)),
            "mean": float(lengths.mean()),
            "p90": float(np.percentile(lengths, 90)),
            "max": int(lengths.max()),
        },
    }
    (args.work / "exon_qa.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
