"""Build GPN-Star phylo assets from TimeTree when no species tree is available.

TimeTree reports pairwise *MRCA ages* (MYA), not patristic distances, so we turn
them into an ultrametric distance matrix::

    t_ij   = MRCA age of i and j (MYA)
    T_root = max_ij t_ij               # crown age of the clade
    d_ij   = 2 * (T_root - t_ij) * rate   # substitutions/site

``rate`` (default 0.002 subs/site/Myr) keeps the distances on the same scale as
the ``clade_thres``/``in_clade`` values used by GPN-Star checkpoints.  Species
that TimeTree cannot resolve fall back to their genus, then to the clade median;
everything is recorded in ``phylo_stats.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import networkx as nx
import numpy as np

from metazoangpn.data.specs import resolve_spec  # noqa: E402

ESEARCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
PAIRWISE = "https://api.timetree.org/pairwise/{a}/{b}"
USER_AGENT = "gpn-clade-pipeline/1.0"


def http_get(url: str, timeout: float = 30.0, retries: int = 3) -> str:
    last: Exception | None = None
    for attempt in range(retries):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.read().decode("utf-8", errors="replace")
        except (urllib.error.URLError, TimeoutError) as error:  # pragma: no cover
            last = error
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"request failed: {url}: {last}")


def esearch_taxid(name: str) -> int | None:
    query = urllib.parse.urlencode(
        {"db": "taxonomy", "term": name, "retmode": "json", "retmax": 1}
    )
    payload = json.loads(http_get(f"{ESEARCH}?{query}"))
    ids = payload.get("esearchresult", {}).get("idlist", [])
    return int(ids[0]) if ids else None


def timetree_age(taxid_a: int, taxid_b: int) -> float | None:
    text = http_get(PAIRWISE.format(a=taxid_a, b=taxid_b))
    lines = [line for line in text.splitlines() if line.strip()]
    if len(lines) < 2:
        return None
    header = lines[0].split(",")
    values = lines[1].split(",")
    row = dict(zip(header, values, strict=False))
    for key in ("adjusted_age", "precomputed_age"):
        try:
            age = float(row.get(key, "") or 0.0)
        except ValueError:
            continue
        if age > 0:
            return age
    return None


class Cache:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.data: dict[str, object] = {}
        if path.is_file():
            self.data = json.loads(path.read_text(encoding="utf-8"))
        self.data.setdefault("taxids", {})
        self.data.setdefault("ages", {})

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.data, indent=2) + "\n", encoding="utf-8")


def resolve_taxids(
    species: list[str], cache: Cache, workers: int, offline: bool
) -> dict[str, int]:
    taxids: dict[str, int] = dict(cache.data["taxids"])  # type: ignore[arg-type]
    missing = [name for name in species if name not in taxids]
    if missing and not offline:
        def lookup(name: str) -> tuple[str, int | None]:
            query_name = name.replace("_", " ")
            taxid = esearch_taxid(query_name)
            if taxid is None and "_" in name:
                taxid = esearch_taxid(name.split("_")[0])
            return name, taxid

        with ThreadPoolExecutor(max_workers=workers) as pool:
            for name, taxid in pool.map(lookup, missing):
                if taxid is not None:
                    taxids[name] = taxid
        cache.data["taxids"] = taxids
        cache.save()
    return taxids


def pair_key(a: str, b: str) -> str:
    return "__".join(sorted((a, b)))


def fetch_ages(
    species: list[str],
    taxids: dict[str, int],
    cache: Cache,
    workers: int,
    offline: bool,
) -> dict[str, float]:
    ages: dict[str, float] = dict(cache.data["ages"])  # type: ignore[arg-type]
    resolved = [name for name in species if name in taxids]
    pending: list[tuple[str, str, str]] = []
    for i, first in enumerate(resolved):
        for second in resolved[i + 1 :]:
            key = pair_key(first, second)
            if key not in ages:
                pending.append((key, first, second))

    if pending and not offline:
        def lookup(item: tuple[str, str, str]) -> tuple[str, float | None]:
            key, first, second = item
            try:
                return key, timetree_age(taxids[first], taxids[second])
            except RuntimeError:
                return key, None

        done = 0
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for key, age in pool.map(lookup, pending):
                if age is not None:
                    ages[key] = age
                done += 1
                if done % 20 == 0:
                    cache.data["ages"] = ages
                    cache.save()
        cache.data["ages"] = ages
        cache.save()
    return ages


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out_dir", type=Path, help="e.g. prepared-phylo-dist/<clade>")
    parser.add_argument("--clade", help="clade name (uses its CladeSpec)")
    parser.add_argument("--spec", type=Path, help="explicit CladeSpec JSON")
    parser.add_argument("--species-file", type=Path)
    parser.add_argument("--clade-thres", type=float, default=None)
    parser.add_argument("--rate", type=float, default=None, help="subs/site/Myr")
    parser.add_argument("--workers", type=int, default=6, help="parallel requests")
    parser.add_argument("--offline", action="store_true", help="use cache only")
    parser.add_argument("--cache", type=Path, help="default: <out_dir>/timetree_cache.json")
    args = parser.parse_args()

    if args.species_file:
        species = [
            line.strip()
            for line in args.species_file.read_text().splitlines()
            if line.strip()
        ]
        clade = args.clade or args.out_dir.name
        clade_thres = args.clade_thres if args.clade_thres is not None else 0.2
        rate = args.rate if args.rate is not None else 0.002
    else:
        if not args.clade and not args.spec:
            raise SystemExit("pass --clade, --spec or --species-file")
        spec = resolve_spec(args.clade or "", args.spec)
        species = spec.species
        clade = spec.name
        clade_thres = (
            args.clade_thres if args.clade_thres is not None else spec.clade_thres
        )
        rate = args.rate if args.rate is not None else spec.rate

    cache = Cache(args.cache or (args.out_dir / "timetree_cache.json"))
    taxids = resolve_taxids(species, cache, args.workers, args.offline)
    ages = fetch_ages(species, taxids, cache, args.workers, args.offline)

    resolved = [name for name in species if name in taxids]
    unresolved = [name for name in species if name not in taxids]

    known = [ages[pair_key(a, b)] for i, a in enumerate(resolved) for b in resolved[i + 1 :] if pair_key(a, b) in ages]
    if not known:
        raise SystemExit("No TimeTree pair resolved; check network or pass --species-file")
    median_age = float(np.median(known))

    n = len(species)
    mrcas = np.full((n, n), np.nan, dtype=np.float64)
    for i, first in enumerate(species):
        mrcas[i, i] = 0.0
        for j in range(i + 1, n):
            age = ages.get(pair_key(first, species[j]))
            if age is None:
                age = median_age
            mrcas[i, j] = mrcas[j, i] = age

    root_age = float(np.nanmax(mrcas))
    # Both species are extant, so each sits ``t_mrca`` Myr away from their MRCA:
    # patristic distance = 2 * t_mrca (not 2 * (root - t_mrca)).
    distances = 2.0 * mrcas * rate
    np.fill_diagonal(distances, 0.0)
    pairwise = distances.astype(np.float32)

    # clade components by the same rule the model uses
    graph = nx.Graph()
    graph.add_nodes_from(range(n))
    for i in range(n):
        for j in range(i + 1, n):
            if pairwise[i, j] <= clade_thres:
                graph.add_edge(i, j)
    components = [sorted(component) for component in nx.connected_components(graph)]
    components.sort(key=lambda component: (0 not in component, component))

    in_clade = np.zeros(n, dtype=np.float32)
    clade_summary = []
    for component in components:
        members = [species[index] for index in component]
        if len(component) == 1:
            t_clade = 0.0
        else:
            block = mrcas[np.ix_(component, component)]
            off_diagonal = block[~np.eye(len(component), dtype=bool)]
            t_clade = float(np.min(off_diagonal))
        value = t_clade * rate
        for index in component:
            in_clade[index] = value
        clade_summary.append({"members": members, "age_mya": t_clade})

    args.out_dir.mkdir(parents=True, exist_ok=True)
    np.save(args.out_dir / "pairwise.npy", pairwise)
    np.save(args.out_dir / "in_clade.npy", in_clade)
    (args.out_dir / "species.txt").write_text("\n".join(species) + "\n")

    off_diagonal = pairwise[~np.eye(n, dtype=bool)]
    summary = {
        "source": "timetree",
        "clade": clade,
        "rate": rate,
        "clade_thres": clade_thres,
        "species": n,
        "resolved_species": len(resolved),
        "unresolved_species": unresolved,
        "pair_age_median_mya": median_age,
        "root_age_mya": root_age,
        "max_evol_dist": float(off_diagonal.max()) if off_diagonal.size else 0.0,
        "zero_distance_pairs": int((off_diagonal == 0).sum() // 2),
        "n_clades": len(components),
        "clades": clade_summary,
    }
    (args.out_dir / "phylo_stats.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "clades"}, indent=2))
    for clade_entry in clade_summary:
        print("  ", clade_entry["members"])


if __name__ == "__main__":
    main()
