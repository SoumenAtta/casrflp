"""Recompute matched searches and peak and separator certificates."""

import argparse
import csv
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from functools import cache
from itertools import combinations
import json
from math import ceil
from pathlib import Path
from statistics import mean, median
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from casrflp.exact import subset_cuts
from casrflp.model import Instance, evaluate, evaluate_geometry, sha256
from ejor.data import seed_for
from ejor.recursion import construct
from ejor.search import improve

STUDY = ROOT / "results/observations"
ARCHIVED_CHECKS = ROOT / "results/checks"
DEFAULT_OUTPUT = ROOT / "results/recomputed/checks"
CHECKS = ("matched", "peak", "separators")


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, default=str, sort_keys=True) + "\n")
    temp.replace(path)


@cache
def input_index():
    rows = (ROOT / "input-checksums.sha256").read_text().splitlines()
    entries = [line.split(maxsplit=1) for line in rows]
    index = {Path(path).stem: (ROOT / path, digest) for digest, path in entries}
    assert len(index) == len(entries)
    return index


def checked_instance(name, expected_hash):
    path, digest = input_index()[name]
    assert digest == expected_hash and sha256(path) == digest, path
    return Instance.load(path)


def gain(base, test):
    return 100 * (base - test) / base


def matched_one(row, config, output):
    name = row["name"]
    path = output / "matched_instances" / (name + ".json")
    archived = json.loads((ARCHIVED_CHECKS / "matched_instances" / path.name).read_text())
    input_hash = archived["settings"]["input_sha256"]
    instance = checked_instance(name, input_hash)
    search = config["search"]
    recursion = config["recursive"]
    settings = {
        "input_sha256": input_hash,
        "seeds": search["seeds"],
        "evaluations": search["max_evaluations"],
        "restarts": search["restarts"],
        "watchdog_seconds": 60,
        "separator": recursion,
        "protocol": "matched-mass-v1",
    }
    if path.exists():
        saved = json.loads(path.read_text())
        if saved["settings"] == settings:
            return saved

    original = {(r["method"], r["seed"]): r for r in archived["searches"]}
    first_seed = search["seeds"][0]
    starts = {method: original[method, first_seed]["initial_permutation"]
              for method in ("CBRA", "LBRA")}
    for mass, guard in (("cardinality", "none"), ("length", "feasibility")):
        method = mass + "_matched"
        spec = dict(name=method, backend="hybrid", balance="1/4", components=True,
                    dominant=guard, mass=mass)
        start = construct(instance, spec, seed_for(config["seed"], name, "separator"),
                          restarts=recursion["separator_restarts"],
                          exact_max_n=recursion["exact_max_n"],
                          diagnostic_max_n=recursion["diagnostic_max_n"])
        starts[method] = start["permutation"]

    searches = []
    for method, start in starts.items():
        initial = evaluate(instance, start)
        assert initial == {**initial, **evaluate_geometry(instance, start)}, name
        for seed in search["seeds"]:
            result = improve(instance, start, 0, 1, seed,
                             seconds=settings["watchdog_seconds"],
                             max_evaluations=settings["evaluations"],
                             restarts=settings["restarts"])
            assert result["termination"] != "time_limit", (name, method, seed)
            record = dict(method=method, seed=seed, initial_c2=str(initial["c2"]),
                          final_c2=str(result["metrics"]["c2"]),
                          initial_permutation=start, final_permutation=result["permutation"],
                          evaluations=result["evaluations"], termination=result["termination"])
            if method in ("CBRA", "LBRA"):
                historical = original[method, seed]
                assert start == historical["initial_permutation"]
                record["saved_wall_budget_c2"] = historical["saved_wall_budget_c2"]
                record["saved_wall_budget_evaluations"] = historical["saved_wall_budget_evaluations"]
            searches.append(record)

    result = dict(name=name, family=row["family"], n=int(row["n"]),
                  settings=settings, searches=searches)
    write_json(path, result)
    return result


def matched(jobs, output):
    source = STUDY / "benchmarks"
    config = json.loads((source / "run_manifest.json").read_text())["config"]
    families = defaultdict(list)
    for row in read_csv(source / "runs.csv"):
        if (row["flow_source"], row["method"], row["objective"]) == (
                "benchmark", "LBRA", "quadratic"):
            families[row["family"]].append(row)
    selected = []
    for family in sorted(families):
        rows = sorted(families[family], key=lambda r: (int(r["n"]), r["name"]))
        selected.extend(rows[i] for i in (0, len(rows) // 2, len(rows) - 1))
    assert len(selected) == 15 and len({r["name"] for r in selected}) == 15

    with ThreadPoolExecutor(max_workers=jobs) as executor:
        futures = [executor.submit(matched_one, row, config, output) for row in selected]
        results = [future.result() for future in futures]

    comparisons = {}
    for first, second in (("CBRA", "LBRA"), ("cardinality_matched", "length_matched")):
        fields = ["initial_c2", "final_c2"]
        if first == "CBRA":
            fields.append("saved_wall_budget_c2")
        summary = {}
        for field in fields:
            effects = []
            for case in results:
                rows = {(r["method"], r["seed"]): r for r in case["searches"]}
                effects.append(mean(gain(Fraction(rows[first, seed][field]),
                                         Fraction(rows[second, seed][field]))
                                    for seed in config["search"]["seeds"]))
            summary[field] = {
                "mean_gain": float(mean(effects)),
                "median_gain": float(median(effects)),
                "positive": sum(x > 0 for x in effects),
                "zero": sum(x == 0 for x in effects),
            }
        comparisons[f"{second} vs {first}"] = summary

    terminations = Counter(r["termination"] for case in results for r in case["searches"])
    write_json(output / "matched.json",
               dict(selection="First, upper middle and last by (size, name) in each original benchmark family",
                    objective="C2", terminations=terminations, comparisons=comparisons,
                    cases=len(results)))


def predecessors(mask):
    pending = mask
    while pending:
        bit = pending & -pending
        yield bit.bit_length() - 1, mask ^ bit
        pending ^= bit


def baseline_peak_range(instance, cuts):
    """Minimize (C1,C2) and retain the min/max peak of tied prefixes."""
    best = [(0, 0, 0, 0)] + [None] * (len(cuts) - 1)
    for mask in range(1, len(cuts)):
        pair = None
        for facility, previous in predecessors(mask):
            x, y = cuts[previous], cuts[mask]
            c1, c2, low, high = best[previous]
            length = instance.lengths[facility]
            score = (c1 + length * (x + y), c2 + length * (x*x + y*y))
            if pair is None or score < pair:
                pair, lowest, highest = score, max(y, low), max(y, high)
            elif score == pair:
                lowest, highest = min(lowest, max(y, low)), max(highest, max(y, high))
        best[mask] = (*pair, lowest, highest)
    return best[-1]


def capped_minimum(instance, cuts, linear_cap, peak_cap):
    """Budget DP in raw integer units with states exceeding the peak cap removed."""
    front = [()] * len(cuts)
    front[0] = ((0, 0),)
    for mask in range(1, len(cuts)):
        y = cuts[mask]
        if y > peak_cap:
            continue
        best = {}
        for facility, previous in predecessors(mask):
            if not front[previous]:
                continue
            x = cuts[previous]
            length = instance.lengths[facility]
            d1, d2 = length * (x + y), length * (x*x + y*y)
            for c1, c2 in front[previous]:
                a, b = c1 + d1, c2 + d2
                if a <= linear_cap and (a not in best or b < best[a]):
                    best[a] = b
        frontier = []
        lowest = None
        for a, b in sorted(best.items()):
            if lowest is None or b < lowest:
                frontier.append((a, b))
                lowest = b
        front[mask] = tuple(frontier)
    return min(b for _, b in front[-1])


def peak(output):
    budget = Fraction(1, 10)
    rows = []
    archived = json.loads((ARCHIVED_CHECKS / "peak.json").read_text())["instances"]
    expected = {row["instance"]: row for row in archived}
    references = {row["name"]: row for row in read_csv(STUDY / "robustness/runs.csv")
                  if row["method"] == "classical_reference"}
    for row in read_csv(STUDY / "robustness/tradeoffs.csv"):
        if row["status"] != "optimal" or Fraction(row["budget"]) != budget:
            continue
        if Fraction(row["c2_reduction"]) <= 0:
            continue
        baseline = references[row["instance"]]
        if Fraction(row["peak"]) <= Fraction(baseline["peak"]):
            continue
        reference = expected[row["instance"]]
        instance = checked_instance(row["instance"], reference["input_sha256"])
        cuts = subset_cuts(instance)
        c1, c2, low, high = baseline_peak_range(instance, cuts)
        unit_c1 = instance.length_unit * instance.flow_unit / 2
        unit_c2 = unit_c1 * instance.flow_unit
        assert c1 * unit_c1 == Fraction(baseline["c1"])
        assert c2 * unit_c2 == Fraction(baseline["c2"])
        assert (c1, c2) == (reference["baseline_c1_raw"], reference["baseline_c2_raw"])
        peak_cap = Fraction(baseline["peak"]) / instance.flow_unit
        assert low <= peak_cap <= high
        linear_cap = c1 * (1 + budget)
        optimum = reference["optimum_c2_raw"]
        assert optimum * unit_c2 == Fraction(row["c2"])
        assert capped_minimum(instance, cuts, linear_cap, max(cuts)) == optimum
        max_baseline_capped = capped_minimum(instance, cuts, linear_cap, high)
        capped = max_baseline_capped if high == peak_cap else capped_minimum(
            instance, cuts, linear_cap, peak_cap)
        assert optimum <= max_baseline_capped <= capped <= c2
        rows.append(dict(instance=instance.name, source=baseline["flow_source"],
                         baseline_c1_raw=c1, baseline_c2_raw=c2, peak_cap_raw=peak_cap,
                         baseline_peak_min_raw=low, baseline_peak_max_raw=high,
                         optimum_c2_raw=optimum, capped_c2_raw=capped,
                         max_baseline_cap_c2_raw=max_baseline_capped,
                         input_sha256=reference["input_sha256"]))

    summary = {}
    for source in sorted({r["source"] for r in rows}):
        group = [r for r in rows if r["source"] == source]
        capped_gains = [gain(Fraction(r["baseline_c2_raw"]), r["capped_c2_raw"]) for r in group]
        uncapped_gains = [gain(Fraction(r["baseline_c2_raw"]), r["optimum_c2_raw"]) for r in group]
        summary[source] = dict(cases=len(group), strict_capped_improvement=sum(g > 0 for g in capped_gains),
                               peak_increase_required=sum(r["capped_c2_raw"] > r["optimum_c2_raw"]
                                                          for r in group),
                               above_all_tied_baselines=sum(r["max_baseline_cap_c2_raw"] > r["optimum_c2_raw"]
                                                            for r in group),
                               ties_with_distinct_peaks=sum(r["baseline_peak_min_raw"] != r["baseline_peak_max_raw"]
                                                            for r in group),
                               mean_uncapped_gain=float(mean(uncapped_gains)),
                               mean_capped_gain=float(mean(capped_gains)),
                               max_capped_gain=float(max(capped_gains)))
    assert len(rows) == 29 and {r["instance"] for r in rows} == set(expected)
    write_json(output / "peak.json", dict(budget=budget, summary=summary, instances=rows))


def spreading_bound(instance, vertices):
    """Solve the spreading LP numerically and certify a lower bound in raw flow units."""
    from scipy.optimize import linprog
    from scipy.sparse import csr_matrix

    size = len(vertices)
    pairs = list(combinations(range(size), 2))
    columns = {edge: col for col, edge in enumerate(pairs)}
    lengths = [instance.lengths[i] for i in vertices]
    total = sum(lengths)
    weights = [instance.weights[vertices[i]][vertices[j]] for i, j in pairs]
    scale = max(1, max(weights))

    # Use integer coefficients. Triangle rows have entries +-total;
    # spreading rows use the negative lengths of the other endpoints.
    exact_rows = []
    for i, j, k in combinations(range(size), 3):
        ij, ik, jk = (columns[e] for e in ((i, j), (i, k), (j, k)))
        for plus, minus1, minus2 in ((ij, ik, jk), (ik, ij, jk), (jk, ij, ik)):
            exact_rows.append(((plus, total), (minus1, -total), (minus2, -total)))
    tri_count = len(exact_rows)
    for i in range(size):
        exact_rows.append(tuple((columns[tuple(sorted((i, j)))], -lengths[j])
                                for j in range(size) if i != j))
    data, column_indices, offsets = [], [], [0]
    for row in exact_rows:
        for column, value in row:
            column_indices.append(column)
            data.append(float(Fraction(value, total)))
        offsets.append(len(data))
    matrix = csr_matrix((data, column_indices, offsets), shape=(len(exact_rows), len(pairs)))
    solution = linprog([w / scale for w in weights], A_ub=matrix,
                       b_ub=[0.0] * tri_count + [-5/16] * size,
                       bounds=(0, 1), method="highs")
    assert solution.success, solution.message

    # For any y >= 0, min_{0<=x<=1} (c + A^T y)^T x - b^T y
    # is a lower bound. Keep the reduced-cost correction exactly so a
    # floating-point LP tolerance cannot overstate the certified bound.
    denominator = 10**9
    multipliers = [(row, max(0, round(-value * scale * denominator)))
                   for row, value in enumerate(solution.ineqlin.marginals)]
    multipliers = [(row, value) for row, value in multipliers if value]
    reduced = [w * denominator * total for w in weights]
    spreading = 0
    for index, value in multipliers:
        for column, coefficient in exact_rows[index]:
            reduced[column] += coefficient * value
        if index >= tri_count:
            spreading += value
    lower = Fraction(5 * spreading, 16 * denominator) + Fraction(
        sum(min(0, x) for x in reduced), denominator * total)
    lower = max(Fraction(0), lower)
    return dict(lower=lower, multipliers=multipliers, multiplier_denominator=denominator,
                numerical_lp_value=solution.fun * scale)


def separators(output):
    records = []
    nodes = json.loads((ARCHIVED_CHECKS / "separators.json").read_text())["nodes"]
    archived = {(r["source"], r["instance"], r["node"]): r for r in nodes}
    for study in ("robustness", "benchmarks"):
        candidates = defaultdict(list)
        for row in read_csv(STUDY / study / "separator_candidates.csv"):
            candidates[row["flow_source"]].append(row)
        for source, pool in sorted(candidates.items()):
            parents = set()
            for row in sorted(pool, key=lambda r: (seed_for("revision-lp-v1", r["instance"], r["node"]),
                                                   r["instance"], int(r["node"]))):
                name = row["instance"]
                parent = row["cluster_id"]
                if parent in parents:
                    continue
                parents.add(parent)
                node = archived[source, name, int(row["node"])]
                instance = checked_instance(name, node["input_sha256"])
                assert node["parent"] == parent
                vertices = node["vertices"]
                assert 13 <= len(vertices) <= 24
                side = set(node["side"])
                total = sum(instance.lengths[i] for i in vertices)
                assert 4 * max(instance.lengths[i] for i in vertices) <= total
                assert total <= 4 * sum(instance.lengths[i] for i in side) <= 3 * total
                capacity = sum(instance.weights[i][j] for i in side for j in vertices if j not in side)
                assert capacity == node["capacity"] == int(row["capacity"])
                certificate = spreading_bound(instance, vertices)
                lower = certificate["lower"]
                records.append(dict(source=source, parent=parent, instance=name, node=node["node"],
                                    vertices=vertices, side=sorted(side), capacity=capacity,
                                    capacity_factor_upper=capacity / lower if lower else (1 if not capacity else None),
                                    input_sha256=node["input_sha256"], **certificate))
                if len(parents) == 6:
                    break
            assert len(parents) == 6, (study, source, len(parents))
    assert len(records) == len(archived) == 24
    summary = {}
    for source in sorted({r["source"] for r in records}):
        group = [r for r in records if r["source"] == source]
        factors = [float(r["capacity_factor_upper"]) for r in group if r["capacity_factor_upper"] is not None]
        summary[source] = dict(nodes=len(group), certified=len(factors),
                               median_factor=median(factors) if factors else None,
                               max_factor=max(factors) if factors else None)
    write_json(output / "separators.json",
               dict(selection="Six distinct parents per source in seeded node order, sizes 13 to 24",
                    summary=summary, nodes=records))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("check", choices=CHECKS)
    parser.add_argument("--jobs", type=int, default=4, help="Workers for the matched search only")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.check == "matched":
        matched(args.jobs, args.output)
    elif args.check == "peak":
        peak(args.output)
    else:
        separators(args.output)
    print(args.output / (args.check + ".json"))


if __name__ == "__main__":
    main()
