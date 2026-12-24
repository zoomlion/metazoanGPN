"""Lightweight CPU tests for data-prep scripts (no external binaries or large data)."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def _load_script(rel_path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_cnex_parse_contig_header():
    mod = _load_script("scripts/cnex_to_elements.py", "cnex_to_elements")
    assert mod.parse_contig_header("7.NC_000007.14:118762426-118762750(+)") == (
        "7",
        "NC_000007.14",
        "118762426",
        "118762750",
        "+",
    )
    assert mod.parse_contig_header("12.chr2:10-200(-)") == ("12", "chr2", "10", "200", "-")
    assert mod.parse_contig_header("malformed_header") is None


def test_cnex_exact_coords_and_lossless_default():
    mod = _load_script("scripts/cnex_to_elements.py", "cnex_to_elements")
    assert mod._MIN_COL_SPECIES == 0
    assert mod.refseq_to_chr("NC_000001.11") == "chr1"
    assert mod.refseq_to_chr("NC_000023.11") == "chrX"
    assert mod.refseq_to_chr("NC_000024.10") == "chrY"
    assert mod.refseq_to_chr("NT_187519.1") == "NT_187519.1"

    chrom = "A" * 100 + "ACGTACGTCCGGTTAA" + "T" * 100
    # Plus strand exact lookup (window intentionally wider than contig)
    res_p = mod.resolve_exact_coords("ACGTACGTCCGGTTAA", chrom, 80, 150, "+", pad=50)
    assert res_p == (101, 116, "+")
    assert res_p[1] - res_p[0] + 1 == 16
    # Minus strand exact lookup (CNEX stores sequence reverse-complemented)
    rc_q = mod.revcomp("ACGTACGTCCGGTTAA")
    res_m = mod.resolve_exact_coords(rc_q, chrom, 80, 150, "-", pad=50)
    assert res_m == (101, 116, "-")
    assert mod.resolve_exact_coords("GGGGGGGGGGGG", chrom, 80, 150, "+", pad=50) is None


def test_elements_to_windows_trim_and_gap_filter(tmp_path: Path):
    species = ["SpA", "SpB", "SpC", "SpD", "SpE", "SpF"]
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(
        json.dumps({"name": "Mini", "anchor": "SpA", "species": species, "layout": "packed"})
    )

    # Block 1: only 2 species present -> must be dropped completely (must not advance packer!)
    # Block 2: 20bp single-species overhang + 140bp core across all 6 species + 20bp overhang
    fas = tmp_path / "elements.fas"
    lines = [
        "###",
        ">SpA.chr1+:1-160",
        "A" * 160,
        ">SpB.chr1+:1-160",
        "C" * 160,
        "###",
        ">SpA.chr2+:1-180",
        "G" * 20 + "ACGT" * 35 + "T" * 20,
    ]
    for sp in species[1:]:
        lines.append(f">{sp}.chr2+:1-180")
        lines.append("-" * 20 + "ACGT" * 35 + "-" * 20)
    fas.write_text("\n".join(lines) + "\n")

    out_dir = tmp_path / "windows"
    env = {"PYTHONPATH": str(ROOT / "src")}
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/elements_to_windows.py"),
            "--elements",
            str(fas),
            "--spec",
            str(spec_path),
            "--out",
            str(out_dir),
            "--min-col-species",
            "4",
            "--drop-sparse-cols",
            "--max-gap-frac",
            "0.25",
            "--validation-frac",
            "0.0",
            "--force",
        ],
        env={**env, "PATH": ""},
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr

    manifest = json.loads((out_dir / "manifest.json").read_text())
    assert manifest["splits"]["train"]["elements"] == 1
    assert manifest["splits"]["train"]["windows"] == 2  # + and - strands of 140bp core
    assert manifest["mean_gap_frac"] == 0.0
    assert manifest["mean_species_per_col"] == 6.0

    arr = np.load(out_dir / "train.npy")
    assert arr.shape == (2, 128, 6)
    assert arr.dtype == np.uint8
    assert (arr != 0).all()

    meta = pd.read_parquet(out_dir / "train_meta.parquet")
    # Dropped Block 1 must NOT leave a phantom offset before Block 2.
    assert meta["start"].tolist() == [0, 0]
    assert meta["end"].tolist() == [128, 128]
    assert meta["strand"].tolist() == ["+", "-"]


def test_build_orthogroups_graph_bidirectional_cov(tmp_path: Path):
    species = ["SpA", "SpB", "SpC", "SpD"]
    sp_file = tmp_path / "species.txt"
    sp_file.write_text("\n".join(species) + "\n")

    pep_dir = tmp_path / "pep"
    pep_dir.mkdir()
    for sp in species:
        (pep_dir / f"{sp}.pep").write_text(
            f">g1\n{'M' * 100}\n>frag\n{'K' * 100}\n"
        )

    # Full 4-species clique of RBH hits for g1 (cov >= 0.8), plus an asymmetric
    # short-domain bridge from SpA|frag -> SpB|g1 (qcov=0.9, tcov=0.2) that must
    # be pruned by --min-cov 0.5.
    hits = tmp_path / "hits.m8"
    rows = []
    for sp in species:
        rows.append(f"{sp}|g1\t{sp}|g1\t100.0\t1.0\t1.0\t500\t0")
    for i, s1 in enumerate(species):
        for s2 in species[i + 1 :]:
            rows.append(f"{s1}|g1\t{s2}|g1\t85.0\t0.9\t0.9\t400\t1e-50")
            rows.append(f"{s2}|g1\t{s1}|g1\t85.0\t0.9\t0.9\t400\t1e-50")
    rows.append("SpA|frag\tSpB|g1\t90.0\t0.9\t0.2\t450\t1e-20")
    rows.append("SpB|g1\tSpA|frag\t90.0\t0.2\t0.9\t450\t1e-20")
    hits.write_text("\n".join(rows) + "\n")

    out_tsv = tmp_path / "orthogroups.tsv"
    report_json = tmp_path / "report.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/build_orthogroups_graph.py"),
            "--hits",
            str(hits),
            "--out",
            str(out_tsv),
            "--report",
            str(report_json),
            "--pep",
            str(pep_dir),
            "--species",
            str(sp_file),
            "--min-cov",
            "0.5",
            "--mcl-bin",
            "/nonexistent/mcl",
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    report = json.loads(report_json.read_text())
    assert report["filtered_cov"] == 2
    assert report["groups_kept"] == 1
    assert report["groups_with_paralog_ambiguity"] == 0
    assert report["dropped_too_large"] == 0


def test_exon_outlier_filter_and_flank_trim():
    sys.path.insert(0, str(ROOT / "scripts"))
    import build_exon_genomic_elements as be

    # 1. Outlier filter removes wrong-exon row while preserving orthologs
    core = {
        "SpA": "ATGCGTACGTAGCTAGCTAGCGTA",
        "SpB": "ATGCGTACGTAGCTAGCTAGCGTA",
        "SpC": "ATGCGTACGTAGCTAGCTAGCGTA",
        "SpD": "ATGCGTACGGAGCTAGCTAGCGTA",
        "Bad": "CCCCAACCGGTTAATTGGCCAATT",
    }
    kept = be._filter_core_outliers(core, min_ident=0.5, min_cov=0.5)
    assert set(kept.keys()) == {"SpA", "SpB", "SpC", "SpD"}

    # 2. Flank trimmer preserves proximal 14 bases and trims noisy outer tail on Bad
    good_flank = "ACGTACGTACGTACGTACGTACGT" + "GCTAGCTAGCTAGC"  # 38 bp
    bad_flank = "TTTTTTTTTTTTTTTTTTTTTTTT" + "GCTAGCTAGCTAGC"  # 24 bp outer mismatch + 14 bp conserved splice
    aln = {"SpA": good_flank, "SpB": good_flank, "SpC": good_flank, "SpD": good_flank, "Bad": bad_flank}
    trimmed, n_trim = be._trim_flank_row_counts(aln, "left", thr=0.5, protect_proximal=14, win=11)
    assert n_trim["SpA"] == 0 and n_trim["Bad"] > 0
    assert trimmed["Bad"].endswith("GCTAGCTAGCTAGC")  # proximal 14 bp intact
    assert sum(1 for c in trimmed["Bad"] if c != "-") >= 14

    # 3. Exon-edge consensus anchor helper + lossless stripping (fast path + gapped fallback)
    al = be._core_consensus_edge(core, "left", 9)
    ar = be._core_consensus_edge(core, "right", 9)
    assert al == "ATGCGTACG" and ar == "GCTAGCGTA"
    aln_l = {"SpA": "TTTTAG" + al, "SpB": "TT--AG" + al}
    assert be._strip_anchor(aln_l, al, "left") == {"SpA": "TTTTAG", "SpB": "TT--AG"}
    aln_r = {"SpA": ar + "GTAAAA", "SpB": ar + "GT--AA"}
    assert be._strip_anchor(aln_r, ar, "right") == {"SpA": "GTAAAA", "SpB": "GT--AA"}
    # Fallback when anchor contains an internal gap in one species
    aln_l_gap = {"SpA": "TTTAG" + al[:4] + "-" + al[4:], "SpB": "TTTAG" + al[:4] + "-" + al[4:]}
    assert be._strip_anchor(aln_l_gap, al, "left") == {"SpA": "TTTAG", "SpB": "TTTAG"}


def test_cnex_resolve_species_streaming_fixes_coords_and_strand(tmp_path: Path):
    sys.path.insert(0, str(ROOT / "scripts"))
    import cnex_to_elements as ce

    # Reference chr1 has known sequence; contig is on '-' strand (revcomp of ref slice)
    # while header falsely claims '+' strand and a coarse pre-trim window [1..120].
    chrom = "N" * 40 + "ATGCGTACGTAGCTAGCTAAGGCC" + "N" * 60  # motif at 1-based [41..64]
    rc_contig = ce.revcomp("ATGCGTACGTAGCTAGCTAAGGCC")
    fa = tmp_path / "SpX.fa"
    fa.write_text(f">chr1\n{chrom}\n")
    queries = {"chr1": [(0, 0, rc_contig, 1, 120, "+")]}
    sp, updates, matched, unmatched, flipped = ce._resolve_species_streaming(("SpX", str(fa), queries, 50))
    assert sp == "SpX" and matched == 1 and unmatched == 0 and flipped == 1
    assert updates == [(0, 0, "SpX.chr1-:41-64")]


def test_elements_to_windows_min_elem_len_and_drop_empty(tmp_path: Path):
    import numpy as np

    fas = tmp_path / "elements.fas"
    spec = tmp_path / "spec.json"
    out_dir = tmp_path / "windows"
    # 100 bp conserved CNE + 4 all-gap columns (should be dropped, then center-padded to 128!)
    seq = "A" * 50 + "----" + "C" * 50
    fas.write_text(
        "###\n"
        f">SpA.chr1+:1-100\n{seq}\n"
        f">SpB.chr1+:1-100\n{seq}\n"
    )
    spec.write_text(json.dumps({
        "name": "TestCNE", "anchor": "SpA", "species": ["SpA", "SpB"], "layout": "packed",
    }))
    proc = subprocess.run(
        [
            sys.executable, str(ROOT / "scripts/elements_to_windows.py"),
            "--elements", str(fas), "--spec", str(spec), "--out", str(out_dir),
            "--window", "128", "--step", "64", "--validation-frac", "0.0",
            "--drop-empty-cols", "--min-elem-len", "64", "--max-gap-frac", "0.85",
            "--single-strand", "--force",
        ],
        capture_output=True, text=True,
    )
    assert proc.returncode == 0, proc.stderr
    arr = np.load(out_dir / "train.npy")
    assert arr.shape == (1, 128, 2)
    # 14 GAPs on left, 50 'A'(1), 50 'C'(2), 14 GAPs on right
    assert (arr[0, :14] == 0).all()
    assert (arr[0, 14:64] == 1).all()
    assert (arr[0, 64:114] == 2).all()
    assert (arr[0, 114:] == 0).all()
    manifest = json.loads((out_dir / "manifest.json").read_text())
    assert manifest["cols_dropped"] == 4 and manifest["short_padded"] == 1


def test_vep_exon_block_reader_stops_at_separator(tmp_path: Path):
    """Ensure BlockReader never bleeds across an unindexed '###' block."""
    ve = _load_script("benchmark/scripts/vep_exon.py", "vep_exon")
    fas = tmp_path / "elements.fas"
    block1 = "###\n>Homo_sapiens.chr1+:1-10\nACGTACGTAA\n>Mus_musculus.chr1+:1-10\nACGTACGTAT\n"
    unindexed = "###\n>Mus_musculus.chr2+:1-20\nTTTTTTTTTTTTTTTTTTTT\n"
    block2 = "###\n>Homo_sapiens.chr1+:100-110\nGGCCGGCCAA\n"
    fas.write_text(block1 + unindexed + block2)

    off1 = 0
    off2 = len((block1 + unindexed).encode("ascii"))
    reader = ve.BlockReader(fas)
    try:
        rows = reader.read(off1, off2)
        assert rows == {
            "Homo_sapiens": b"ACGTACGTAA",
            "Mus_musculus": b"ACGTACGTAT",
        }
    finally:
        reader.close()


def test_exon64_recovers_stop_codon_last_exon_flush(tmp_path: Path):
    """Stop-codon 3-bp strip in elements_exon.fas must not drop last exons or create a 3-bp gap."""
    import gzip
    import pickle

    sps = ["SpA", "SpB", "SpC", "SpD"]
    data_dir = tmp_path / "data"
    raw_g = data_dir / "rawGenomes"
    raw_g.mkdir(parents=True)
    work = tmp_path / "work"
    work.mkdir()

    # + strand single-exon gene: 20bp flank + 12bp CDS (incl. TAA stop) + 20bp flank
    flank_l = "C" * 20
    cds_plus = "ATGGCAGGGTAA"  # 9bp coding + TAA stop
    flank_r = "G" * 20
    chrom_p = flank_l + cds_plus + flank_r  # len 52; exon is 1-based [21..32]

    # - strand single-exon gene: revcomp(flank_l + cds_plus + flank_r)
    comp = str.maketrans("ACGT", "TGCA")
    chrom_m = chrom_p.translate(comp)[::-1]  # exon is 1-based [21..32] on '-'

    genes = {}
    for sp in sps:
        with gzip.open(raw_g / f"{sp}.fa.gz", "wt") as fh:
            fh.write(f">chr1\n{chrom_p}\n>chr2\n{chrom_m}\n")
        genes[sp] = {
            "t_plus": {
                "chrom": "chr1", "strand": "+", "gene": "G1", "start": 21, "end": 32,
                "segs": [(21, 32, 0)],
            },
            "t_minus": {
                "chrom": "chr2", "strand": "-", "gene": "G2", "start": 21, "end": 32,
                "segs": [(21, 32, 0)],
            },
        }
    (work / "genes.pkl").write_bytes(pickle.dumps(genes))
    sp_file = tmp_path / "species.txt"
    sp_file.write_text("\n".join(sps) + "\n")

    # elements_exon.fas has the 3-bp stop codon stripped -> 9bp 'ATGGCAGGG'
    elem = tmp_path / "elements_exon.fas"
    lines = ["###"] + [f">{sp}.chr1+:21-32\nATGGCAGGG" for sp in sps]
    lines += ["###"] + [f">{sp}.chr2-:21-32\nATGGCAGGG" for sp in sps]
    elem.write_text("\n".join(lines) + "\n")

    out_fas = tmp_path / "out.fas"
    proc = subprocess.run(
        [
            sys.executable, str(ROOT / "scripts/build_exon_genomic_elements.py"),
            "--data", str(data_dir), "--elements", str(elem),
            "--species", str(sp_file), "--work", str(work),
            "--extend", "10", "--max-core-len-diff", "0",
            "--anchor-bp", "0", "--workers", "1", "--out", str(out_fas),
        ],
        capture_output=True, text=True,
    )
    assert proc.returncode == 0, proc.stderr
    text = out_fas.read_text().splitlines()
    assert text.count("###") == 2, f"Expected both + and - last exons, got:\n{text}"
    expected = ("C" * 10) + "ATGGCAGGGTAA" + ("G" * 7)
    seqs = [ln for ln in text if ln and not ln.startswith("#") and not ln.startswith(">")]
    assert len(seqs) == 8
    assert all(s == expected for s in seqs), f"Expected flush stop codon {expected}, got {seqs[:2]}"
    # Verify exact 1-based coords: + is [11..39], - is [14..42]
    assert ">SpA.chr1+:11-39" in text
    assert ">SpA.chr2-:14-42" in text


def test_normalize_terminal_stop_x():
    """Only strip a single trailing 'X' when len(prot) == len(tr) + 1 (03.asterisk2X artifact)."""
    mod = _load_script("scripts/build_exon_elements.py", "build_exon_elements")
    # 03.asterisk2X.sh turned terminal stop '*' into 'X' -> len(prot) == len(tr) + 1
    assert mod.normalize_terminal_stop_x("MAGK", "MAGKX") == "MAGK"
    # Genuine ambiguous C-terminal codon 'NNN' -> same length, keep trailing 'X'
    assert mod.normalize_terminal_stop_x("MAGX", "MAGX") == "MAGX"
    # Already clean protein
    assert mod.normalize_terminal_stop_x("MAGK", "MAGK") == "MAGK"
    # Mismatched length unrelated to stop-X -> untouched so QA still drops it
    assert mod.normalize_terminal_stop_x("MAGK", "MAGKXX") == "MAGKXX"


def test_cnex_quality_filters():
    """Verify low-complexity repeat and unrelated-cluster filtering in cnex_to_elements.py."""
    mod = _load_script("scripts/cnex_to_elements.py", "cnex_to_elements")
    # 1. Low-complexity simple tandem repeats are flagged; diverse real DNA is kept.
    assert mod.is_low_complexity("GTGGTGGTGGTGGTGGTGGTGGTGGTGGTGGTGGTGGTGGTGGTGGTGGTGGTGG")
    assert mod.is_low_complexity("GAAGAGAGAAAGAGAGAAAGAGAGAAAGAGAGAAAGAGAGAAAGAGAGAAAGAGAG")
    real_a = "AAGCAACATCCTGACCAATTATCCAAACCATCCAGACATCCCTGAATGGCCAGAGCGTAGCACACGGTCTGTAGGATTAAGAGGTTAACTCCTATAACTT"
    assert not mod.is_low_complexity(real_a)
    # 2. Largest homologous 11-mer cluster keeps the 4 true orthologs and drops the 2 unrelated contigs.
    real_b = "ACACAGAAATGAGTAGGAAGTCCATTGCATTCTTTCATTATTTTTGCTCGTGTTTGCCACTGATCATCCATAAATTGTTGGAAATGAGTGATTGAGGAAG"
    items = [
        ("sp1", real_a),
        ("sp2", real_a[:-3] + "GGG"),
        ("sp3", real_a[:40] + "A" + real_a[41:]),
        ("sp4", "CCC" + real_a[3:]),
        ("bad1", real_b),
        ("bad2", real_b[:-2] + "TT"),
    ]
    kept = mod.filter_homolog_cluster(items, k=11, min_shared=3)
    assert [h for h, _ in kept] == ["sp1", "sp2", "sp3", "sp4"]



