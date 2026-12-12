"""Recursive constructions and per-node separator diagnostics.

These are experimental algorithms, not implementations of the polynomial-time
spreading-metric/ARV oracles. The feasibility-only variant isolates a facility
only above 3/4 of the mass; the paper variant does so above 1/4.
"""
from fractions import Fraction as F
import time

from casrflp.algorithms import (connected_components, cut_capacity,
                                exact_balanced_cut, heuristic_balanced_cut)


def construct(instance, spec, seed, restarts=8, exact_max_n=14,
              diagnostic_max_n=12, cache=None):
    if spec["mass"] not in {"length", "cardinality"}:
        raise ValueError("Invalid mass definition")
    if spec["backend"] not in {"exact", "heuristic", "hybrid"}:
        raise ValueError("Invalid separator backend")
    if spec["dominant"] not in {"none", "quarter", "feasibility"}:
        raise ValueError("Invalid dominant-facility policy")
    if spec["mass"] == "length" and spec["dominant"] == "none":
        raise ValueError("Length balancing requires at least the feasibility guard")
    if min(exact_max_n, diagnostic_max_n) < 0 or max(exact_max_n, diagnostic_max_n) > 20:
        raise ValueError("Exhaustive separator limits must be between 0 and 20")
    if spec["backend"] == "exact" and instance.n > exact_max_n:
        raise ValueError("All-exact variant exceeds its declared separator size limit")
    masses = instance.lengths if spec["mass"] == "length" else (1,) * instance.n
    balance = F(spec.get("balance", "1/4"))
    if not 0 < balance <= F(1, 3):
        raise ValueError("Supported balance range is (0,1/3]")
    if spec["mass"] == "length" and balance != F(1, 4):
        raise ValueError("Length variants use the prespecified 1/4 balance")
    cache = {} if cache is None else cache
    nodes = []
    started = time.perf_counter()
    diagnostic_seconds = 0.0

    def exact(vertices):
        key = (tuple(vertices), spec["mass"], balance)
        if key not in cache:
            cache[key] = exact_balanced_cut(instance, vertices, masses, balance)
        return cache[key]

    def recurse(vertices, depth, light_depth):
        nonlocal diagnostic_seconds
        node = dict(id=len(nodes), vertices=list(vertices), depth=depth,
                    light_depth=light_depth, children=[])
        nodes.append(node)
        if len(vertices) == 1:
            node["kind"] = "leaf"
            return tuple(vertices), node["id"]
        total = sum(masses[v] for v in vertices)
        largest = min(vertices, key=lambda v: (-masses[v], v))
        threshold = F(1, 4) if spec["dominant"] == "quarter" else F(3, 4)
        guarded = spec["mass"] == "length" and masses[largest] > threshold * total
        if guarded:
            side = (largest,)
            capacity = cut_capacity(instance, vertices, side)
            node["kind"] = "dominant_" + spec["dominant"]
        else:
            use_exact = spec["backend"] == "exact" or (
                spec["backend"] == "hybrid" and len(vertices) <= exact_max_n)
            if use_exact:
                side, capacity = exact(vertices)
                node["kind"] = "exact_exhaustive"
            else:
                # Sorting by mass guarantees a feasible prefix whenever a
                # balanced bipartition exists under the feasibility guard.
                order = tuple(sorted(vertices, key=lambda v: (-masses[v], v)))
                side, capacity = heuristic_balanced_cut(
                    instance, order, masses, balance, seed + 104729 * node["id"], restarts)
                node["kind"] = "heuristic_prefix"
            mass = sum(masses[v] for v in side)
            assert balance * total <= mass <= (1 - balance) * total
            if len(vertices) <= diagnostic_max_n:
                tick = time.perf_counter()
                _, optimum = exact(vertices)
                diagnostic_seconds += time.perf_counter() - tick
                assert capacity >= optimum
                node.update(exact_capacity=optimum, capacity_excess=capacity-optimum,
                            capacity_ratio=str(F(capacity, optimum)) if optimum else
                            ("1" if capacity == 0 else ""),
                            zero_optimum_positive_capacity=bool(optimum == 0 and capacity > 0))
        node.update(capacity=capacity, side=list(side),
                    balanced=balance*total <= sum(masses[v] for v in side) <= (1-balance)*total)
        other = tuple(v for v in vertices if v not in set(side))
        groups = (tuple(sorted(side)), other)
        if spec["components"] and not guarded:
            groups = tuple(c for group in groups for c in connected_components(instance, group))
        heavy = min(range(len(groups)), key=lambda j: (-len(groups[j]), groups[j]))
        permutation = ()
        for j, group in enumerate(groups):
            child, child_id = recurse(group, depth+1, light_depth+(j != heavy))
            permutation += child
            node["children"].append(child_id)
        return permutation, node["id"]

    permutation, _ = recurse(tuple(range(instance.n)), 0, 0)
    elapsed = time.perf_counter()-started
    return dict(permutation=permutation, spec=spec, nodes=nodes,
                wall_seconds=elapsed, diagnostic_seconds=diagnostic_seconds,
                construction_seconds=max(0.0, elapsed-diagnostic_seconds),
                max_depth=max(x["depth"] for x in nodes),
                max_light_depth=max(x["light_depth"] for x in nodes),
                polynomial_oracle_implemented=False)


def standard_specs():
    return [dict(name="CBRA", mass="cardinality", dominant="none", components=False,
                 backend="hybrid", balance="1/3"),
            dict(name="LBRA", mass="length", dominant="quarter", components=True,
                 backend="hybrid", balance="1/4")]
