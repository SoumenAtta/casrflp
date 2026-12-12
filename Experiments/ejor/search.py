"""Exact-integer C++ insertion/swap search, checked in physical units."""
from pathlib import Path
import json
import subprocess
import time

from casrflp.exact import objective_coefficients
from casrflp.model import evaluate, evaluate_geometry, rational, validate_permutation

ROOT = Path(__file__).resolve().parents[1]


def improve(instance, initial, a, b, seed, seconds, max_evaluations=200000,
            restarts=20, probe_moves=None):
    initial = validate_permutation(instance, initial)
    a,b=rational(a),rational(b)
    aa, bb = objective_coefficients(instance, a, b)
    W = sum(instance.degree)//2
    L = sum(instance.lengths)
    if instance.n > 2000 or max(instance.lengths) >= 2**62 or W >= 2**60:
        raise ValueError("Local-search integer or dimension limit exceeded")
    if (aa*2*L*W + bb*2*L*W*W) >= 2**125:
        raise ValueError("Local-search exact score exceeds checked __int128 range")
    if seconds <= 0 or max_evaluations < 1 or restarts < 1:
        raise ValueError("Search budgets must be positive")
    lines = [f"{instance.n} {aa} {bb} {seed} {max_evaluations} {seconds} {restarts}",
             " ".join(map(str, instance.lengths))]
    lines += [" ".join(map(str, row)) for row in instance.weights]
    lines += [" ".join(map(str, initial))]
    executable = ROOT/"bin/local_search"
    if not executable.is_file():
        raise RuntimeError("Build first: make -C Experiments build")
    if probe_moves is not None:
        lines += [str(len(probe_moves))] + [f"{kind} {i} {j}" for kind,i,j in probe_moves]
    tick = time.perf_counter()
    run = subprocess.run([str(executable)]+(["--probe"] if probe_moves is not None else []),
                         input="\n".join(lines)+"\n", text=True, capture_output=True,
                         timeout=seconds+15)
    if run.returncode:
        raise RuntimeError(run.stderr.strip() or "Local search failed")
    result = json.loads(run.stdout)
    result["process_wall_seconds"] = time.perf_counter()-tick
    if probe_moves is None:
        metrics = evaluate(instance, result["permutation"])
        other = evaluate_geometry(instance, result["permutation"])
        assert all(metrics[k] == other[k] for k in ["c1", "c2", "peak"])
        assert metrics["c1_twice_int"] == int(result["raw1"])
        assert metrics["c2_twice_int"] == int(result["raw2"])
        original = evaluate(instance, initial)
        assert a*metrics["c1"]+b*metrics["c2"] <= a*original["c1"]+b*original["c2"]
        result["metrics"] = metrics
    return result
