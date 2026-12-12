"""Output and validation helpers for the computational study."""

from fractions import Fraction
from pathlib import Path
import csv
import json
import os
import platform
import subprocess
import sys

from .model import evaluate, evaluate_geometry



def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True,
                                   default=lambda x: str(x) if isinstance(x, Fraction) else list(x))+"\n")
    temporary.replace(path)


def write_csv(path, rows):
    if not rows:
        return
    columns = list(dict.fromkeys(k for row in rows for k in row))
    path = Path(path)
    temporary = path.with_suffix(path.suffix+".tmp")
    with temporary.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def environment():
    try:
        compiler = subprocess.run(["g++", "--version"], text=True, capture_output=True, check=True).stdout.splitlines()[0]
    except (OSError, subprocess.CalledProcessError):
        compiler = "unavailable"
    cpu = "unknown"
    if Path("/proc/cpuinfo").exists():
        cpu = next((x.split(":",1)[1].strip() for x in Path("/proc/cpuinfo").read_text().splitlines()
                    if x.startswith("model name")), cpu)
    return {"python": sys.version, "platform": platform.platform(), "machine": platform.machine(),
            "cpu": cpu, "logical_cpus": os.cpu_count(), "compiler": compiler,
            "execution": "serial; exact DP is single-threaded",
            "thread_environment": {k: os.environ.get(k) for k in
                ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]}}


def verified_evaluate(instance, permutation):
    result = evaluate(instance, permutation)
    independent = evaluate_geometry(instance, permutation)
    assert all(result[k] == independent[k] for k in ["c1", "c2", "peak"]), "Independent evaluator mismatch"
    return result

