"""Recursive constructions with explicit separator provenance.

No ARV or spreading-metric approximation oracle is claimed here. Small
separators are optimized by exhaustive search; larger ones are heuristic.
"""

from fractions import Fraction
import random
import time


def cut_capacity(instance, vertices, side):
    side = set(side)
    return sum(instance.weights[i][j] for i in side for j in vertices if j not in side)


def connected_components(instance, vertices):
    remaining = set(vertices)
    components = []
    while remaining:
        v = min(remaining)
        remaining.remove(v)
        component, stack = [v], [v]
        while stack:
            u = stack.pop()
            adjacent = [x for x in remaining if instance.weights[u][x] > 0]
            for x in adjacent:
                remaining.remove(x)
                stack.append(x)
                component.append(x)
        components.append(tuple(sorted(component)))
    return components


def exact_balanced_cut(instance, vertices, masses, balance):
    """Minimum balanced bipartition, by Gray-code enumeration (exponential)."""
    vertices = tuple(vertices)
    m = len(vertices)
    total = sum(masses[v] for v in vertices)
    low = balance * total
    high = (1 - balance) * total
    degree = [sum(instance.weights[v][u] for u in vertices) for v in vertices]
    # Fix vertex 0 in A: each unordered partition is examined exactly once.
    inside = {0}
    mass = masses[vertices[0]]
    capacity = degree[0]
    best = None
    previous = 0
    for counter in range(1 << (m - 1)):
        gray = counter ^ (counter >> 1)
        if counter:
            flipped = (gray ^ previous).bit_length()
            v = vertices[flipped]
            connection = sum(instance.weights[v][vertices[j]] for j in inside)
            if flipped in inside:
                capacity += 2 * connection - degree[flipped]
                inside.remove(flipped)
                mass -= masses[v]
            else:
                capacity += degree[flipped] - 2 * connection
                inside.add(flipped)
                mass += masses[v]
        if low <= mass <= high and len(inside) < m:
            side = tuple(vertices[j] for j in sorted(inside))
            candidate = (capacity, side)
            if best is None or candidate < best:
                best = candidate
        previous = gray
    if best is None:
        raise ValueError("No feasible balanced bipartition")
    return best[1], best[0]


def heuristic_balanced_cut(instance, vertices, masses, balance, seed, restarts=4):
    """Best feasible prefix among deterministic/seeded greedy orderings."""
    vertices = tuple(vertices)
    total = sum(masses[v] for v in vertices)
    low, high = balance * total, (1 - balance) * total
    degree = {v: sum(instance.weights[v][u] for u in vertices) for v in vertices}
    rng = random.Random(seed)
    orders = [vertices, tuple(sorted(vertices, key=lambda v: (degree[v], v))),
              tuple(sorted(vertices, key=lambda v: (-degree[v], v)))]
    starts = [min(vertices, key=lambda v: (degree[v], v)),
              max(vertices, key=lambda v: (degree[v], -v))]
    starts.extend(rng.choice(vertices) for _ in range(restarts))
    for start in starts:
        remaining = set(vertices)
        connection = dict.fromkeys(vertices, 0)
        order = []
        v = start
        while remaining:
            remaining.remove(v)
            order.append(v)
            for u in remaining:
                connection[u] += instance.weights[v][u]
            if remaining:
                v = max(remaining, key=lambda u: (connection[u], -degree[u], -u))
        orders.append(tuple(order))
    for _ in range(restarts):
        order = list(vertices)
        rng.shuffle(order)
        orders.append(tuple(order))
    best = None
    for order in orders:
        placed, mass, capacity = set(), 0, 0
        for v in order[:-1]:
            capacity += degree[v] - 2 * sum(instance.weights[v][u] for u in placed)
            mass += masses[v]
            placed.add(v)
            if low <= mass <= high:
                candidate = (capacity, tuple(sorted(placed)))
                if best is None or candidate < best:
                    best = candidate
    if best is None:
        # For the LBRA no-dominant case every mass <= total/4, so a
        # feasible prefix exists. CBRA uses unit masses and balance=1/3.
        raise RuntimeError("No feasible heuristic cut; inspect balance and masses")
    return best[1], best[0]

