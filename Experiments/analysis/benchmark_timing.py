"""Profile the saved recursive constructions on the two matched 500-facility cases."""

import argparse
from collections import defaultdict
from contextlib import ExitStack
import json
from pathlib import Path
import platform
from statistics import median
import sys
from time import perf_counter
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from casrflp.model import Instance, sha256
from ejor.data import seed_for
from ejor import recursion


def profile_construction(instance, spec, seed, settings, saved_layout):
    elapsed = defaultdict(list)

    def timed(function):
        def call(*args, **kwargs):
            start = perf_counter()
            result = function(*args, **kwargs)
            elapsed[function.__name__].append(perf_counter() - start)
            return result
        return call

    phases = ("heuristic_balanced_cut", "exact_balanced_cut",
              "connected_components", "cut_capacity")
    with ExitStack() as stack:
        for phase in phases:
            stack.enter_context(patch.object(recursion, phase, timed(getattr(recursion, phase))))
        construction = recursion.construct(
            instance, spec, seed,
            restarts=settings["separator_restarts"],
            exact_max_n=settings["exact_max_n"],
            diagnostic_max_n=settings["diagnostic_max_n"],
        )
    if tuple(construction["permutation"]) != tuple(saved_layout):
        raise ValueError(f"{instance.name}: {spec['name']} produced a different layout")

    nodes = construction["nodes"]
    sizes = [len(node["vertices"]) for node in nodes if node["kind"] == "heuristic_prefix"]
    singleton_sizes = [len(node["vertices"]) for node in nodes if node["kind"].startswith("dominant_")]
    if nodes[0]["kind"] != "heuristic_prefix" or len(sizes) != len(elapsed["heuristic_balanced_cut"]):
        raise ValueError("The timed heuristic calls do not match the recursion tree")
    return {
        "structure": {
            "root_child_sizes": [len(nodes[i]["vertices"]) for i in nodes[0]["children"]],
            "heuristic_calls": len(sizes),
            "heuristic_size_squares": sum(size * size for size in sizes),
            "max_singleton_split_size": max(singleton_sizes, default=0),
            "max_depth": construction["max_depth"],
        },
        "seconds": {
            "construction": construction["construction_seconds"],
            "heuristic_root": elapsed["heuristic_balanced_cut"][0],
            "heuristic_descendants": sum(elapsed["heuristic_balanced_cut"][1:]),
            "heuristic_total": sum(elapsed["heuristic_balanced_cut"]),
            "exhaustive_separator": sum(elapsed["exact_balanced_cut"]) - construction["diagnostic_seconds"],
            "components": sum(elapsed["connected_components"]),
            "singleton_cut": sum(elapsed["cut_capacity"]),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-directory", type=Path, default=ROOT / "data/processed/benchmarks")
    parser.add_argument("--repeats", type=int, default=5, help="Serial replays of each construction")
    parser.add_argument("--include-matched-rules", action="store_true",
                        help="Profile the matched-rule variants alongside the original constructions")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")

    benchmarks = ROOT / "results/observations/benchmarks"
    matched = ROOT / "results/checks/matched_instances"
    cases = [json.loads(path.read_text()) for path in sorted(matched.glob("*.json"))]
    config = json.loads((benchmarks / "run_manifest.json").read_text())["config"]
    methods = recursion.standard_specs()
    if args.include_matched_rules:
        methods += [dict(spec, name=spec["mass"] + "_matched", balance="1/4",
                         components=True,
                         dominant="feasibility" if spec["mass"] == "length" else "none")
                    for spec in methods]
    method_names = {spec["name"] for spec in methods}
    results = []
    for case in cases:
        if case["n"] != 500:
            continue
        path = args.input_directory / (case["name"] + ".json")
        if sha256(path) != case["settings"]["input_sha256"]:
            raise ValueError(f"{path}: checksum differs from the original input")
        instance = Instance.load(path)
        layouts = {run["method"]: run["initial_permutation"] for run in case["searches"]
                   if run["method"] in method_names}
        seed = seed_for(config["seed"], instance.name, "separator")
        observations = {spec["name"]: [] for spec in methods}
        for repeat in range(args.repeats):
            for spec in (methods if repeat % 2 == 0 else reversed(methods)):
                method = spec["name"]
                observations[method].append(profile_construction(
                    instance, spec, seed, config["recursive"], layouts[method],
                ))

        methods_summary = {}
        for method, runs in observations.items():
            structure = runs[0]["structure"]
            if any(run["structure"] != structure for run in runs):
                raise ValueError(f"{instance.name}: {method} changed recursion structure")
            samples = [run["seconds"] for run in runs]
            methods_summary[method] = {
                "structure": structure,
                "samples_seconds": samples,
                "median_seconds": {phase: median(sample[phase] for sample in samples)
                                   for phase in samples[0]},
            }
        results.append({"instance": instance.name, "family": case["family"],
                        "input_sha256": case["settings"]["input_sha256"],
                        "separator_seed": seed, "methods": methods_summary})

    if len(results) != 2:
        raise ValueError("Expected two matched 500-facility cases")
    print(json.dumps({
        "python": platform.python_version(),
        "platform": platform.platform(),
        "repeats_per_construction": args.repeats,
        "separator_settings": config["recursive"],
        "construction_specs": methods,
        "instances": results,
    }, indent=2))


if __name__ == "__main__":
    main()
