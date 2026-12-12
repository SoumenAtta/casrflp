"""Exact scalar/lexicographic DP and Pareto DP for transportation budgets."""

from fractions import Fraction
from math import gcd, lcm
from pathlib import Path
import json
import subprocess
import time

from .model import evaluate, rational

ROOT = Path(__file__).resolve().parents[1]


def objective_coefficients(instance, a, b):
    a, b = rational(a), rational(b)
    if min(a, b) < 0 or a + b <= 0:
        raise ValueError("Objective coefficients must be nonnegative and not both zero")
    x, y = a * instance.flow_unit, b * instance.flow_unit**2
    denominator = lcm(x.denominator, y.denominator)
    aa, bb = int(x * denominator), int(y * denominator)
    divisor = gcd(aa, bb)
    return aa // divisor, bb // divisor


def subset_cuts(instance):
    cuts = [0] * (1 << instance.n)
    degree = instance.degree
    for mask in range(1, len(cuts)):
        bit = mask & -mask
        v = bit.bit_length() - 1
        previous = mask ^ bit
        bits, inside = previous, 0
        while bits:
            ubit = bits & -bits
            inside += instance.weights[v][ubit.bit_length()-1]
            bits ^= ubit
        cuts[mask] = cuts[previous] + degree[v] - 2*inside
    return cuts


def solve_exact(instance, a=1, b=0, lexicographic=False, backend="cpp",
                max_n=24, memory_mb=1024, time_limit=120):
    if max_n < 2 or memory_mb <= 0 or time_limit <= 0:
        raise ValueError("Invalid exact-solver limits")
    aa, bb = objective_coefficients(instance, a, b)
    if lexicographic and (aa != 1 or bb != 0):
        raise ValueError("Lexicographic mode minimizes (C1,C2); use a=1,b=0")
    if instance.n > max_n:
        return {"status": "size_limit", "certified": False}
    start = time.perf_counter()
    if backend == "cpp":
        executable = ROOT / "bin" / "exact_dp"
        if not executable.is_file():
            raise RuntimeError("Build the exact solver first: make -C Experiments build")
        lines = [f"{instance.n} {aa} {bb} {int(lexicographic)} {memory_mb} {time_limit}",
                 " ".join(map(str, instance.lengths))]
        lines.extend(" ".join(map(str, row)) for row in instance.weights)
        try:
            run = subprocess.run([str(executable)], input="\n".join(lines)+"\n", text=True,
                                 capture_output=True, timeout=time_limit+10)
        except subprocess.TimeoutExpired:
            return {"status": "time_limit", "certified": False, "wall_seconds": time.perf_counter()-start}
        if run.returncode:
            raise RuntimeError(run.stderr.strip() or "Exact solver failed")
        result = json.loads(run.stdout)
    elif backend == "python":
        # Python objects require more memory than the compact C++ arrays.
        required = (1 << instance.n) * (220 if lexicographic else 160)
        if required > memory_mb * 1024**2:
            result = {"status": "memory_limit", "estimated_bytes": required}
        else:
            result = _python_dp(instance, aa, bb, lexicographic, start, time_limit)
    else:
        raise ValueError("Exact backend must be cpp or python")
    result.update({"backend": backend, "wall_seconds": time.perf_counter()-start,
                   "certified": result["status"] == "optimal"})
    if result["certified"]:
        metrics = evaluate(instance, result["permutation"])
        assert aa*metrics["c1_twice_int"] + bb*metrics["c2_twice_int"] == int(result["objective_score"])
        result["metrics"] = metrics
    return result


def _python_dp(instance, aa, bb, lex, start, seconds):
    cuts = subset_cuts(instance)
    values = [None] * len(cuts)
    values[0] = (0, 0)
    parent = bytearray(len(cuts))
    for mask in range(1, len(cuts)):
        if mask % 256 == 0 and time.perf_counter() - start > seconds:
            return {"status": "time_limit"}
        bits, best = mask, None
        while bits:
            bit = bits & -bits
            v, previous = bit.bit_length()-1, mask ^ bit
            x, y = cuts[previous], cuts[mask]
            d1 = instance.lengths[v] * (x+y)
            d2 = instance.lengths[v] * (x*x+y*y)
            candidate = (values[previous][0] + aa*d1 + bb*d2,
                         values[previous][1] + d2 if lex else 0)
            if best is None or candidate < best:
                best, chosen = candidate, v
            bits ^= bit
        values[mask], parent[mask] = best, chosen
    mask, permutation = len(cuts)-1, []
    while mask:
        v = parent[mask]
        permutation.append(v)
        mask ^= 1 << v
    return {"status": "optimal", "objective_score": str(values[-1][0]),
            "permutation": list(reversed(permutation))}


def solve_budgets(instance, classical_optimum, budgets, max_n=12,
                  max_labels=500000, time_limit=60):
    """Exact nondominated-label DP; returns no certificate if interrupted.

    A state is a subset and a label stores the accumulated (2*C1,2*C2)
    in integer units. A common completion has identical increments for
    every label at that state, which justifies Pareto dominance pruning.
    """
    budgets = tuple(rational(x) for x in budgets)
    if not budgets or min(budgets) < 0:
        raise ValueError("Budget fractions must be nonnegative")
    if instance.n > max_n:
        return {"status": "size_limit", "certified": False, "solutions": []}
    if max_labels < 1 or time_limit <= 0:
        raise ValueError("Invalid Pareto solver limits")
    classical_optimum = rational(classical_optimum)
    unit1 = instance.length_unit * instance.flow_unit / 2
    thresholds = [classical_optimum * (1+x) / unit1 for x in budgets]
    cap = max(thresholds)
    started = time.perf_counter()
    cuts = subset_cuts(instance)
    fronts = [None] * len(cuts)
    fronts[0] = [(0, 0, ())]
    total_labels, largest = 1, 1
    for mask in range(1, len(cuts)):
        if time.perf_counter()-started > time_limit:
            return {"status": "time_limit", "certified": False, "solutions": []}
        candidates = {}
        bits = mask
        while bits:
            bit = bits & -bits
            v, previous = bit.bit_length()-1, mask ^ bit
            x, y = cuts[previous], cuts[mask]
            d1 = instance.lengths[v] * (x+y)
            d2 = instance.lengths[v] * (x*x+y*y)
            for c1, c2, permutation in fronts[previous]:
                next1, next2 = c1+d1, c2+d2
                if next1 <= cap and (next1 not in candidates or next2 < candidates[next1][0]):
                    candidates[next1] = (next2, permutation+(v,))
                if len(candidates) + total_labels > max_labels:
                    return {"status": "label_limit", "certified": False, "solutions": []}
            bits ^= bit
        frontier = []
        best_c2 = None
        for c1, (c2, permutation) in sorted(candidates.items()):
            if best_c2 is None or c2 < best_c2:
                frontier.append((c1, c2, permutation))
                best_c2 = c2
        fronts[mask] = frontier
        total_labels += len(frontier)
        largest = max(largest, len(frontier))
    solutions = []
    for budget, threshold in zip(budgets, thresholds):
        feasible = [x for x in fronts[-1] if x[0] <= threshold]
        if not feasible:
            raise ValueError("Supplied classical optimum is infeasible; cannot certify budgets")
        c1, c2, permutation = min(feasible, key=lambda x: (x[1], x[0]))
        solutions.append({"budget": budget, "permutation": permutation,
                          "metrics": evaluate(instance, permutation)})
    return {"status": "optimal", "certified": True, "solutions": solutions,
            "total_labels": total_labels, "largest_frontier": largest,
            "wall_seconds": time.perf_counter()-started}
