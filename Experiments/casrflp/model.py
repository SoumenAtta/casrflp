"""Exact data representation and independently checkable objective evaluation."""

from dataclasses import dataclass, field
from fractions import Fraction
from functools import reduce
from math import gcd, lcm
from pathlib import Path
import hashlib
import json


def rational(value):
    if isinstance(value, float):
        raise ValueError("Use decimal strings, not binary floats, for rational data")
    return Fraction(value)


def integer_scale(values):
    values = [rational(x) for x in values]
    denominator = lcm(*(x.denominator for x in values)) if values else 1
    integers = [x.numerator * (denominator // x.denominator) for x in values]
    divisor = reduce(gcd, integers, 0) or 1
    return tuple(x // divisor for x in integers), Fraction(divisor, denominator)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def json_number(value):
    value = Fraction(value)
    return value.numerator if value.denominator == 1 else str(value)


@dataclass(frozen=True)
class Instance:
    name: str
    lengths: tuple
    weights: tuple
    length_unit: Fraction = Fraction(1)
    flow_unit: Fraction = Fraction(1)
    metadata: dict = field(default_factory=dict, compare=False)

    def __post_init__(self):
        n = len(self.lengths)
        if n < 2 or len(self.weights) != n:
            raise ValueError("An instance needs at least two facilities and an n x n matrix")
        if self.length_unit <= 0 or self.flow_unit <= 0:
            raise ValueError("Data units must be positive")
        if any(not isinstance(x, int) or x <= 0 for x in self.lengths):
            raise ValueError("Scaled lengths must be positive integers")
        if any(len(row) != n for row in self.weights):
            raise ValueError("Matrix rows must all have length n")
        for i, row in enumerate(self.weights):
            if len(row) != n or row[i] != 0:
                raise ValueError("Invalid matrix dimensions or nonzero diagonal")
            for j, w in enumerate(row):
                if not isinstance(w, int) or w < 0 or w != self.weights[j][i]:
                    raise ValueError("Flows must be nonnegative and symmetric")

    @property
    def n(self):
        return len(self.lengths)

    @property
    def degree(self):
        return tuple(map(sum, self.weights))

    @property
    def connected(self):
        seen, stack = {0}, [0]
        while stack:
            u = stack.pop()
            for v, w in enumerate(self.weights[u]):
                if w > 0 and v not in seen:
                    seen.add(v)
                    stack.append(v)
        return len(seen) == self.n

    def to_dict(self):
        return {
            "schema": "ca-srflp-1", "name": self.name, "n": self.n,
            "lengths": [json_number(x * self.length_unit) for x in self.lengths],
            "weights": [[json_number(w * self.flow_unit) for w in row] for row in self.weights],
            "metadata": self.metadata,
        }

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), separators=(",", ":"), sort_keys=True) + "\n")

    @classmethod
    def from_values(cls, name, lengths, weights, metadata=None):
        lengths, length_unit = integer_scale(lengths)
        n = len(lengths)
        weights = tuple(tuple(row) for row in weights)
        if len(weights) != n or any(len(row) != n for row in weights):
            raise ValueError("Flow matrix must have exactly n rows and n columns")
        flat, flow_unit = integer_scale(x for row in weights for x in row)
        if len(flat) != n * n:
            raise ValueError("Wrong matrix size")
        matrix = tuple(flat[i*n:(i+1)*n] for i in range(n))
        return cls(name, lengths, matrix, length_unit, flow_unit, metadata or {})

    @classmethod
    def load(cls, path):
        d = json.loads(Path(path).read_text(), parse_float=str)
        if d.get("schema") != "ca-srflp-1":
            raise ValueError("Unknown instance schema")
        obj = cls.from_values(d["name"], d["lengths"], d["weights"], d.get("metadata"))
        if d.get("n", obj.n) != obj.n:
            raise ValueError("Declared dimension does not match data")
        return obj


def validate_permutation(instance, permutation):
    permutation = tuple(permutation)
    if len(permutation) != instance.n or set(permutation) != set(range(instance.n)):
        raise ValueError("Permutation must contain each zero-based facility exactly once")
    return permutation


def evaluate(instance, permutation):
    """Integer prefix-cut evaluation; the returned physical costs are Fractions."""
    permutation = validate_permutation(instance, permutation)
    remaining_degree = instance.degree
    placed = []
    cut = raw1 = raw2 = 0
    peak = 0
    cuts = []
    for v in permutation:
        next_cut = cut + remaining_degree[v] - 2 * sum(instance.weights[v][u] for u in placed)
        raw1 += instance.lengths[v] * (cut + next_cut)
        raw2 += instance.lengths[v] * (cut * cut + next_cut * next_cut)
        placed.append(v)
        cut = next_cut
        peak = max(peak, cut)
        cuts.append(cut)
    assert cut == 0
    return {"c1": Fraction(raw1, 2) * instance.length_unit * instance.flow_unit,
            "c2": Fraction(raw2, 2) * instance.length_unit * instance.flow_unit**2,
            "peak": peak * instance.flow_unit,
            "c1_twice_int": raw1, "c2_twice_int": raw2,
            "cuts_int": cuts[:-1]}


def evaluate_geometry(instance, permutation):
    """Independent pair-distance and physical event-sweep evaluation."""
    permutation = validate_permutation(instance, permutation)
    centers = [0] * instance.n
    position = 0
    for v in permutation:
        centers[v] = 2 * position + instance.lengths[v]
        position += instance.lengths[v]
    events = {x: 0 for x in centers}
    raw1 = 0
    for i in range(instance.n):
        for j in range(i):
            weight = instance.weights[i][j]
            lo, hi = sorted((centers[i], centers[j]))
            raw1 += weight * (hi - lo)
            events[lo] += weight
            events[hi] -= weight
    raw2 = load = peak = 0
    previous = min(events)
    for x in sorted(events):
        raw2 += (x - previous) * load**2
        load += events[x]
        peak = max(peak, load)
        previous = x
    assert load == 0
    return {"c1": Fraction(raw1, 2) * instance.length_unit * instance.flow_unit,
            "c2": Fraction(raw2, 2) * instance.length_unit * instance.flow_unit**2,
            "peak": peak * instance.flow_unit}


def lower_bounds(instance):
    """Valid local-load lower bounds, including disconnected instances."""
    degrees = instance.degree
    raw1 = sum(l * d for l, d in zip(instance.lengths, degrees))
    raw2 = sum(l * d*d for l, d in zip(instance.lengths, degrees))
    return {"c1": Fraction(raw1, 2) * instance.length_unit * instance.flow_unit,
            "c2": Fraction(raw2, 4) * instance.length_unit * instance.flow_unit**2}
