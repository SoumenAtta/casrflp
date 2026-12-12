"""Public benchmark acquisition, strict parsing, and reproducible adaptations."""

from collections import Counter
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path, PurePosixPath
from zipfile import ZipFile
import csv
import hashlib
import json
import random
import urllib.request

from .model import Instance, json_number, sha256

ROOT = Path(__file__).resolve().parents[1]
SOURCE_PAGE = "https://grafo.etsii.urjc.es/optsicom/srflp"
ARCHIVE_URL = SOURCE_PAGE + "/srflp_instances.zip"
FAMILIES = {"Amaral", "Anjos", "Anjos-large", "Sko", "Sko-large"}


def fetch():
    raw = ROOT / "data/raw/optsicom"
    raw.mkdir(parents=True, exist_ok=True)
    records = []
    for url, name in [(ARCHIVE_URL, "srflp_instances.zip")]:
        target = raw / name
        if not target.exists():
            request = urllib.request.Request(url, headers={"User-Agent": "CA-SRFLP-research/0.1"})
            temporary = target.with_suffix(target.suffix + ".part")
            try:
                with urllib.request.urlopen(request, timeout=90) as response, temporary.open("wb") as out:
                    while True:
                        block = response.read(1024*1024)
                        if not block:
                            break
                        out.write(block)
            except Exception:
                temporary.unlink(missing_ok=True)
                raise
            temporary.replace(target)
        records.append({"url": url, "file": str(target.relative_to(ROOT)),
                        "sha256": sha256(target), "bytes": target.stat().st_size})
    manifest_path = ROOT / "data/source_manifest.json"
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text())
        if old["downloads"] == records:
            return old
        raise ValueError("Downloaded files differ from the recorded source manifest")
    result = {"source_page": SOURCE_PAGE,
              "retrieved_utc": datetime.now(timezone.utc).isoformat(),
              "downloads": records,
              "license_note": "No explicit dataset license found on the source page; retain attribution and verify redistribution terms before public release."}
    manifest_path.write_text(json.dumps(result, indent=2)+"\n")
    return result


def parse_optsicom(text, name, metadata=None):
    tokens = text.split()
    if not tokens:
        raise ValueError("Empty benchmark")
    n = int(tokens[0])
    if n < 2 or len(tokens) != 1+n+n*n:
        raise ValueError(f"{name}: expected dimension, n lengths and n*n flows; found {len(tokens)} tokens")
    lengths = [Fraction(x) for x in tokens[1:1+n]]
    values = [Fraction(x) for x in tokens[1+n:]]
    weights = [values[i*n:(i+1)*n] for i in range(n)]
    return Instance.from_values(name, lengths, weights, metadata)


def _matrix(n, edges):
    result = [[0]*n for _ in range(n)]
    for i, j, w in edges:
        result[i][j] = result[j][i] = w
    return result


def _base_weights(instance):
    return [[w * instance.flow_unit for w in row] for row in instance.weights]


def adapt_lengths(instance, ratio, seed, dominant=False):
    """Fixed flow graph, exact ratio R, total length n in physical units."""
    rng = random.Random(seed)
    if ratio < 1 or not isinstance(ratio, int):
        raise ValueError("Length ratio must be a positive integer")
    if dominant:
        raw = [1]*instance.n
        raw[rng.randrange(instance.n)] = max(ratio, 4*instance.n)
        tag = "dominant"
    else:
        # Reuse the same seeded rank vector for every R. This controls
        # facility-length assignment as well as the flow graph across
        # the heterogeneity grid; R alone changes the contrast.
        ranks = list(range(instance.n))
        rng.shuffle(ranks)
        raw = [(instance.n-1)+(ratio-1)*rank for rank in ranks]
        tag = f"R{ratio}"
    lengths = [Fraction(x*instance.n, sum(raw)) for x in raw]
    metadata = {**instance.metadata, "adaptation": "fixed flows; normalized total length n",
                "kind": "benchmark_adapted" if instance.metadata.get("kind") == "benchmark" else instance.metadata.get("kind", "adapted"),
                "parent_name": instance.name, "adaptation_seed": seed,
                "length_generation": "one seeded rank vector, linearly scaled to ratio R; dominant variants change one facility",
                "length_ratio": str(Fraction(max(raw), min(raw))),
                "paired_block": instance.name, "dominant_facility": dominant,
                "tags": sorted(set(instance.metadata.get("tags", [])) | {"adapted", tag})}
    return Instance.from_values(instance.name+"__"+tag, lengths, _base_weights(instance), metadata)


def random_connected(n, density, seed):
    rng = random.Random(seed)
    edges = {}
    # A random spanning tree enforces connectedness; remaining pairs are
    # sampled independently. Thus density is an additional-edge parameter,
    # not an unconditional Erdos-Renyi density.
    order = list(range(n))
    rng.shuffle(order)
    for k in range(1, n):
        edge = tuple(sorted((order[k], order[rng.randrange(k)])))
        edges[edge] = rng.randint(1, 20)
    for i in range(n):
        for j in range(i):
            if (j, i) not in edges and rng.random() < density:
                edges[j, i] = rng.randint(1, 20)
    density_tag = str(density).replace(".", "p")
    name = f"random_n{n}_d{density_tag}_s{seed}"
    return Instance.from_values(name, [1]*n, _matrix(n, [(i,j,w) for (i,j),w in edges.items()]),
        {"kind": "synthetic", "seed": seed, "additional_edge_probability": str(density),
         "generator": "random spanning tree plus Bernoulli additional edges; weights uniform 1..20",
         "tags": ["synthetic", "random"], "paired_block": name})


def induced_connected(instance, n, seed):
    if n > instance.n or n < 2:
        raise ValueError("Invalid induced size")
    rng = random.Random(seed)
    vertices = [rng.randrange(instance.n)]
    selected = set(vertices)
    while len(vertices) < n:
        candidates = [v for v in range(instance.n) if v not in selected and
                      any(instance.weights[v][u] > 0 for u in vertices)]
        if not candidates:
            raise ValueError("Parent graph has no sufficiently large connected component")
        v = rng.choice(candidates)
        selected.add(v)
        vertices.append(v)
    name = instance.name + f"__induced_n{n}_s{seed}"
    return Instance.from_values(name,
        [instance.lengths[v]*instance.length_unit for v in vertices],
        [[instance.weights[i][j]*instance.flow_unit for j in vertices] for i in vertices],
        {**instance.metadata, "kind": "benchmark_derived", "parent_name": instance.name,
         "parent_vertices_zero_based": vertices, "seed": seed,
         "paired_block": name, "parent_block": instance.name,
         "derivation": "seeded connected induced subgraph; original flows retained",
         "tags": ["benchmark_derived", "induced"]})


def prepare():
    manifest = fetch()
    archive = ROOT / "data/raw/optsicom/srflp_instances.zip"
    inventory = []
    sampled_adaptations = {
        Path(line.split(maxsplit=1)[1]).stem
        for line in (ROOT / "input-checksums.sha256").read_text().splitlines()
        if line.split(maxsplit=1)[1].startswith("data/adapted/benchmarks/")
    }

    def save(instance, directory):
        target = ROOT / "data" / directory / (instance.name+".json")
        instance.save(target)
        metadata = instance.metadata
        inventory.append({"name": instance.name, "path": str(target.relative_to(ROOT)),
            "n": instance.n, "kind": metadata.get("kind", ""),
            "family": metadata.get("family", ""), "tags": ";".join(metadata.get("tags", [])),
            "seed": metadata.get("seed", metadata.get("adaptation_seed", "")),
            "parent_name": metadata.get("parent_name", ""),
            "paired_block": metadata.get("paired_block", instance.name),
            "parent_block": metadata.get("parent_block", ""),
            "length_ratio": str(Fraction(max(instance.lengths), min(instance.lengths))),
            "total_length": str(sum(instance.lengths)*instance.length_unit),
            "connected": instance.connected, "sha256": sha256(target)})

    with ZipFile(archive) as zipped:
        members = sorted((x for x in zipped.infolist() if not x.is_dir()), key=lambda x: x.filename)
        if sum(x.file_size for x in members) > 100*1024*1024:
            raise ValueError("Unexpected archive expansion size")
        for member in members:
            relative = PurePosixPath(member.filename)
            if relative.is_absolute() or ".." in relative.parts or len(relative.parts) != 2:
                raise ValueError("Unsafe or unexpected archive path")
            family = next((x for x in FAMILIES if x.lower() == relative.parts[0].lower()), None)
            if family is None or relative.suffix.lower() != ".txt":
                raise ValueError("Unexpected benchmark archive member")
            raw_bytes = zipped.read(member)
            name = family + "__" + relative.stem
            metadata = {"kind": "benchmark", "family": family, "source_url": ARCHIVE_URL,
                "archive_member": str(relative), "source_sha256": hashlib.sha256(raw_bytes).hexdigest(),
                "archive_sha256": manifest["downloads"][0]["sha256"],
                "tags": ["benchmark", family], "paired_block": name}
            instance = parse_optsicom(raw_bytes.decode("utf-8-sig"), name, metadata)
            save(instance, "processed/benchmarks")
            for ratio in (1, 10, 100, 10000):
                if f"{name}__R{ratio}" in sampled_adaptations:
                    save(adapt_lengths(instance, ratio, 30112026), "adapted/benchmarks")

    names = [row["name"] for row in inventory]
    if not sampled_adaptations.issubset(names):
        raise ValueError("Missing adapted input for a separator certificate")
    assert len(names) == len(set(names))
    inventory.sort(key=lambda row: row["name"])
    path_ = ROOT / "data/inventory.csv"
    with path_.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(inventory[0]))
        writer.writeheader()
        writer.writerows(inventory)
    summary = {"instances": len(inventory), "by_kind": dict(Counter(x["kind"] for x in inventory)),
               "inventory_sha256": sha256(path_), "source_manifest": "data/source_manifest.json",
               "normalization": "Adaptations have total length n. Original benchmarks retain their physical lengths."}
    (ROOT / "data/preparation_summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    return summary

