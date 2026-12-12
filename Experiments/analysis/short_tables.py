"""Recompute the computational tables from the archived observations."""

import csv
from collections import defaultdict
from fractions import Fraction
import json
from math import ceil
from pathlib import Path
from statistics import mean, median
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from casrflp.model import Instance, evaluate
from ejor.data import seed_for
from ejor.report import cluster_interval

STUDIES = ROOT / "results/observations"
CHECKS = ROOT / "results/checks"
SETS = (
    ("generated_synthetic", "Generated", "robustness"),
    ("generated_benchmark_derived", "Derived", "robustness"),
    ("benchmark", "Original", "benchmarks"),
)
COMPARATORS = ("CBRA_LS", "multistart")
BUDGETS = tuple(map(Fraction, ("0", "1/100", "1/50", "1/20", "1/10")))


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def read_json(path):
    return json.loads(path.read_text())


def rounded(value, digits=3):
    return round(float(value), digits)


def gain(base, test):
    return 100 * (1 - Fraction(test) / Fraction(base))


def parent_means(rows, value, name="name"):
    grouped = defaultdict(lambda: defaultdict(list))
    for row in rows:
        grouped[row["cluster_id"]][row[name]].append(value(row))
    return [mean(map(mean, instances.values())) for instances in grouped.values()]


def joint_ratio(row):
    return max(Fraction(row["c1"]) / Fraction(row["opt1"]),
               Fraction(row["c2"]) / Fraction(row["opt2"]))


def joint_table(rows, label):
    methods = ("CBRA", "LBRA")
    eligible = {m: [r for r in rows if r["method"] == m and r["opt1"] and r["opt2"]]
                for m in methods}
    by_name = {m: {r["name"]: joint_ratio(r) for r in eligible[m]} for m in methods}
    assert by_name["CBRA"].keys() == by_name["LBRA"].keys()
    output = []
    for method, other in (methods, methods[::-1]):
        selected = eligible[method]
        if not selected:
            continue
        ratios = sorted(by_name[method].values())
        output.append({
            "set": label, "cases": len(ratios), "construction": method,
            "mean": rounded(mean(parent_means(selected, joint_ratio))),
            "median": rounded(median(ratios)),
            "p95": rounded(ratios[ceil(Fraction(95, 100)*len(ratios)) - 1]),
            "maximum": rounded(ratios[-1]),
            "lower_ratio": sum(ratio < by_name[other][name]
                               for name, ratio in by_name[method].items()),
        })
    return output


def search_table(rows, source, label, study, settings):
    index = {(r["name"], r["method"], r["seed"]): r for r in rows}
    assert len(index) == len(rows)
    starts = [r for r in rows if r["method"] == "LBRA"]
    before = parent_means(starts,
                         lambda r: gain(index[r["name"], "CBRA", ""]["c2"], r["c2"]))
    record = {"set": label, "cases": len(starts), "before_search": rounded(mean(before))}
    searches = [r for r in rows if r["method"] == "LBRA_LS"]
    for comparator in COMPARATORS:
        effects = parent_means(searches, lambda r: gain(
            index[r["name"], comparator, r["seed"]]["c2"], r["c2"]))
        if study == "benchmarks":
            scheme = (study, source, "legacy", "legacy", "quadratic", comparator)
        else:
            scheme = ("pooled_manuscript", source, "quadratic", comparator)
        interval = cluster_interval(effects, settings["bootstrap_replicates"],
                                    seed_for(settings["bootstrap_seed"], *scheme))
        record[comparator] = {
            "gain": rounded(mean(effects)),
            "interval": list(map(rounded, interval)),
        }
    return record


def search_optimum_table(rows, label):
    output = {"set": label, "cases": 0}
    for method in ("CBRA_LS", "LBRA_LS", "multistart"):
        selected = [r for r in rows if r["method"] == method and r["opt2"]]
        names = {r["name"] for r in selected}
        assert len(selected) == 3 * len(names)
        output["cases"] = len(names)
        ratios = parent_means(selected, lambda r: Fraction(r["c2"]) / Fraction(r["opt2"]))
        output[method] = rounded(mean(ratios), digits=4)
    return output


def matched_table(cases):
    def field_gain(case, column, base="CBRA", test="LBRA"):
        index = {(r["method"], r["seed"]): r for r in case["searches"]}
        assert len(index) == len(case["searches"])
        return mean(gain(row[column], index[test, seed][column])
                    for (method, seed), row in index.items() if method == base)

    groups = [
        ("All selected", cases),
        ("Fewer than 500 facilities", [r for r in cases if r["n"] < 500]),
    ]
    for family in ("Anjos-large", "Sko-large"):
        group = [r for r in cases if r["n"] == 500 and r["family"].lower() == family.lower()]
        assert len(group) == 1
        groups.append((family, group))

    columns = ("saved_wall_budget_c2", "final_c2")
    results = [
        {"set": name, "cases": len(group),
         "original_time_limit": rounded(mean(field_gain(c, columns[0]) for c in group)),
         "equal_evaluations": rounded(mean(field_gain(c, columns[1]) for c in group))}
        for name, group in groups
    ]
    runs_at_500 = [r for case in cases if case["n"] == 500 for r in case["searches"]]
    ranges = {}
    for method in ("CBRA", "LBRA"):
        values = [r["saved_wall_budget_evaluations"] for r in runs_at_500 if r["method"] == method]
        ranges[method] = [min(values), max(values)]
    count_runs = sum(len(case["searches"]) for case in cases)
    assert all(row["evaluations"] == 200000 and row["termination"] == "evaluation_limit"
               for case in cases for row in case["searches"])
    companion = {
        "searches": count_runs,
        "matched_balance_before_search": rounded(mean(
            field_gain(c, "initial_c2", "cardinality_matched", "length_matched") for c in cases)),
        "matched_balance_after_search": rounded(mean(
            field_gain(c, "final_c2", "cardinality_matched", "length_matched") for c in cases)),
        "saved_evaluation_ranges_at_500": ranges,
    }
    return results, companion


def timing_table(rows, cases):
    methods = ("CBRA_LS", "LBRA_LS", "multistart")
    original = [row for row in rows
                if row["flow_source"] == "benchmark" and row["method"] in methods]
    largest = [row for row in original if int(row["n"]) == 500]
    groups = [("All original benchmarks", original), ("All with 500 facilities", largest)]
    for case in sorted(cases, key=lambda row: row["family"]):
        if case["n"] == 500:
            groups.append((case["family"] + ", matched",
                           [row for row in largest if row["name"] == case["name"]]))

    output = []
    for label, group in groups:
        instances = {row["name"] for row in group}
        record = {"set": label, "cases": len(instances)}
        for method in methods:
            selected = [row for row in group if row["method"] == method]
            assert len(selected) == 3 * len(instances)
            assert {row["cluster_id"] for row in selected} == instances

            def average(field):
                return rounded(mean(parent_means(selected, lambda row: float(row[field]))),
                               digits=2)

            record[method] = {"construction_seconds": average("construction_seconds"),
                              "charged_total_seconds": average("charged_algorithm_seconds")}
        output.append(record)
    return output


def construction_profiles(benchmark_rows):
    profiles = read_json(CHECKS / "benchmark_timing.json")["instances"]
    companion = read_json(CHECKS / "matched_rule_timing.json")["instances"]
    original = {(r["name"], r["method"]): float(r["construction_seconds"])
                for r in benchmark_rows if r["method"] in ("CBRA", "LBRA")}
    phases, differences, matched_rules = [], [], []
    for case in profiles:
        for method, profile in case["methods"].items():
            times = profile["median_seconds"]
            structure = profile["structure"]
            combined = median(s["components"] + s["singleton_cut"]
                              for s in profile["samples_seconds"])
            phases.append({
                "case": case["family"], "construction": method,
                "larger_root_child": max(structure["root_child_sizes"]),
                "total_seconds": rounded(times["construction"]),
                "root_seconds": rounded(times["heuristic_root"]),
                "below_root_seconds": rounded(times["heuristic_descendants"]),
                "components_and_singletons_seconds": rounded(combined),
                "heuristic_size_squares": structure["heuristic_size_squares"],
                "largest_singleton_split": structure["max_singleton_split_size"],
            })
            differences.append(times["construction"] - original[case["instance"], method])
    for case in companion:
        methods = case["methods"]
        def gap(test, base):
            return rounded(methods[test]["median_seconds"]["construction"] -
                           methods[base]["median_seconds"]["construction"], digits=2)
        matched_rules.append({
            "case": case["family"],
            "larger_root_child_count": max(methods["cardinality_matched"]["structure"]["root_child_sizes"]),
            "larger_root_child_length": max(methods["length_matched"]["structure"]["root_child_sizes"]),
            "original_gap_seconds": gap("LBRA", "CBRA"),
            "matched_gap_seconds": gap("length_matched", "cardinality_matched"),
        })
    return phases, matched_rules, [rounded(min(differences), 2), rounded(max(differences), 2)]


def budget_table(budget_rows, references):
    rows = []
    peak_candidates = set()
    for source, label, _ in SETS[:2]:
        for fraction in BUDGETS:
            selected = [r for r in budget_rows
                        if references[r["instance"]]["flow_source"] == source
                        and Fraction(r["budget"]) == fraction and r["status"] == "optimal"]
            reductions = [100 * Fraction(r["c2_reduction"]) for r in selected]
            if fraction == Fraction(1, 10):
                peak_candidates.update(
                    r["instance"] for r in selected if Fraction(r["c2_reduction"]) > 0
                    and Fraction(r["peak"]) > Fraction(references[r["instance"]]["peak"])
                )
            rows.append({
                "set": label, "allowance_pct": 100 * float(fraction), "cases": len(selected),
                "mean_C1_increase_pct": rounded(mean(parent_means(
                    selected, lambda r: 100 * Fraction(r["c1_increase"]), "instance"))),
                "mean_C2_reduction_pct": rounded(mean(parent_means(
                    selected, lambda r: 100 * Fraction(r["c2_reduction"]), "instance"))),
                "median_C2_reduction_pct": rounded(median(reductions)),
                "largest_C2_reduction_pct": rounded(max(reductions)),
                "improved": sum(x > 0 for x in reductions),
            })
    return rows, peak_candidates


def budget_example(budget_rows, references):
    selected = [r for r in budget_rows if r["status"] == "optimal"
                and Fraction(r["budget"]) == Fraction(1, 10)
                and references[r["instance"]]["flow_source"] == "generated_synthetic"]
    example = max(selected, key=lambda r: Fraction(r["c2_reduction"]))
    dominant = [r for r in selected if references[r["instance"]]["profile"] == "dominance_9/10"]
    instance = Instance.load(CHECKS / "budget_example_instance.json")
    assert instance.name == example["instance"] and example in dominant
    facility = max(range(instance.n), key=instance.lengths.__getitem__)
    assert instance.lengths[facility] == Fraction(9, 10) * sum(instance.lengths)
    assert instance.degree[facility] == max(instance.degree)
    layouts = {}
    with (STUDIES / "robustness" / "permutations.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            if row["instance"] == instance.name and row["method"] == "exact_budget":
                layouts[Fraction(row["objective"])] = row["permutation"]

    def metrics(budget):
        order = layouts[budget]
        values = evaluate(instance, order)
        position = order.index(facility)
        cuts = [0, *values["cuts_int"], 0]
        half_loads = [str(q * instance.flow_unit) for q in cuts[position:position + 2]]
        return values, half_loads

    baseline, baseline_loads = metrics(Fraction(0))
    optimum, optimum_loads = metrics(Fraction(1, 10))
    assert 1 - optimum["c2"] / baseline["c2"] == Fraction(example["c2_reduction"])
    assert optimum["c1"] / baseline["c1"] - 1 == Fraction(example["c1_increase"])
    return {
        "profile_cases": len(dominant),
        "profile_zero_reduction": sum(Fraction(r["c2_reduction"]) == 0 for r in dominant),
        "instance": instance.name,
        "C1_increase_pct": rounded(100 * Fraction(example["c1_increase"])),
        "C2_reduction_pct": rounded(100 * Fraction(example["c2_reduction"])),
        "long_facility_half_loads_baseline": baseline_loads,
        "long_facility_half_loads_budget": optimum_loads,
    }


def cap_table(peak_candidates):
    records = read_json(CHECKS / "peak.json")["instances"]
    assert {r["instance"] for r in records} == peak_candidates
    output = []
    for source, label, _ in SETS[:2]:
        selected = [r for r in records if r["source"] == source]
        capped = [gain(r["baseline_c2_raw"], r["capped_c2_raw"]) for r in selected]
        uncapped = [gain(r["baseline_c2_raw"], r["optimum_c2_raw"]) for r in selected]
        assert all(
            r["baseline_peak_min_raw"] == r["baseline_peak_max_raw"]
            and r["max_baseline_cap_c2_raw"] > r["optimum_c2_raw"]
            for r in selected
        )
        output.append({
            "set": label, "cases": len(selected),
            "uncapped_mean_reduction_pct": rounded(mean(uncapped)),
            "capped_mean_reduction_pct": rounded(mean(capped)),
            "improved_with_cap": sum(x > 0 for x in capped),
            "cases_with_varying_baseline_peaks": sum(
                r["baseline_peak_min_raw"] != r["baseline_peak_max_raw"] for r in selected),
            "higher_peak_required": sum(r["capped_c2_raw"] > r["optimum_c2_raw"] for r in selected),
        })
    return output


def separator_summary():
    records = read_json(CHECKS / "separators.json")["nodes"]
    output = {}
    for source in sorted({r["source"] for r in records}):
        selected = [r for r in records if r["source"] == source]
        ratios = [Fraction(r["capacity"]) / Fraction(r["lower"]) for r in selected]
        assert all(13 <= len(r["vertices"]) <= 24 for r in selected)
        assert len({r["parent"] for r in selected}) == len(selected)
        assert all(ratio == Fraction(r["capacity_factor_upper"])
                   for r, ratio in zip(selected, ratios))
        output[source] = {"cases": len(selected), "max_upper_bound": ceil(1000*max(ratios))/1000}
    return output


def main():
    runs = {study: read_csv(STUDIES / study / "runs.csv")
            for study in ("robustness", "benchmarks")}
    settings = {study: read_json(STUDIES / study / "run_manifest.json")["config"]["analysis"]
                for study in runs}
    references = {r["name"]: r for r in runs["robustness"]
                  if r["method"] == "classical_reference"}
    joint, search = [], []
    for source, label, study in SETS:
        rows = [r for r in runs[study] if r["flow_source"] == source]
        joint.extend(joint_table(rows, label))
        search.append(search_table(rows, source, label, study, settings[study]))

    search_optima = [search_optimum_table(
        [r for r in runs[study] if r["flow_source"] == source], label)
        for source, label, study in SETS[:2]]
    generated = [r for r in runs["robustness"] if r["flow_source"] == "generated_synthetic"]
    dominant = [r for r in generated if r["profile"] == "dominance_9/10"]
    remaining = [r for r in generated if r["profile"] != "dominance_9/10"]
    joint_by_profile = (
        joint_table(dominant, "One facility occupies 90% of the row")
        + joint_table(remaining, "Other length profiles")
    )

    cases = [read_json(path) for path in sorted((CHECKS / "matched_instances").glob("*.json"))]
    matched, companion = matched_table(cases)
    budget_rows = read_csv(STUDIES / "robustness/tradeoffs.csv")
    budgets, candidates = budget_table(budget_rows, references)
    assert all(r["cases"] == (880 if r["set"] == "Generated" else 301) for r in budgets)
    caps = cap_table(candidates)
    phases, matched_rules, timing_difference = construction_profiles(runs["benchmarks"])
    print(json.dumps({
        "table_1_joint": joint,
        "generated_joint_by_length_profile": [
            {k: row[k] for k in ("set", "cases", "construction", "mean")}
            for row in joint_by_profile],
        "table_2_panel_A": search,
        "table_2_panel_B": matched,
        "table_2_panel_C": timing_table(runs["benchmarks"], cases),
        "table_2_panel_D": search_optima,
        "table_3_panel_A": [r for r in budgets if r["allowance_pct"] == 10],
        "table_3_panel_B": caps,
        "budget_example": budget_example(budget_rows, references),
        "matched_search_details": companion,
        "sampled_separator_bounds": separator_summary(),
        "table_D5_panel_A": phases,
        "table_D5_panel_B": {
            "cases": len(cases),
            "before_search_gain": companion["matched_balance_before_search"],
            "equal_evaluations_gain": companion["matched_balance_after_search"],
            "runs_at_evaluation_limit": companion["searches"],
        },
        "table_D5_panel_C": matched_rules,
        "construction_profiling_difference_seconds": timing_difference,
    }, indent=2))


if __name__ == "__main__":
    main()
