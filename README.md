# Computational supplement

*Simultaneous approximation of transportation cost and quadratic congestion in single-row facility layout with arbitrary lengths*

The package covers Section 5 and the computational results in Appendices C and D. It includes the 2,925 main cases, the candidate lists for separator sampling, and the records for the matched searches, timing runs, and certificates.

## Reproduce the published tables

Run from the archive root with Python 3.10 or later. This check uses the archived observations and the standard library. It needs no downloaded inputs.

```sh
sha256sum -c SHA256SUMS
python3 Experiments/analysis/short_tables.py > checked-tables.json
diff -u Experiments/results/short_tables.json checked-tables.json
```

The output reproduces Tables 1–3, C.4, and D.5. It also recomputes the two half-loads in the transportation-budget example and the difference between the original and profiling construction times in Section 5.4. Saved layouts accompany the main run records.

## Prepare the inputs and solvers

The programs retrieve the [OptSICOM benchmarks](https://grafo.etsii.urjc.es/optsicom/srflp) from their original source. Input preparation verifies the downloaded archive and regenerates the 2,200 synthetic cases, 602 benchmark-derived cases, and 172 rank-adapted cases used for separator sampling. The source manifest and input checksums identify the data used in the study.

```sh
python3 Experiments/run.py prepare
python3 Experiments/paper.py prepare
(cd Experiments && sha256sum -c input-checksums.sha256)
make -C Experiments build
```

The solvers require a C++17 compiler. The main experiments used Linux 6.8, Python 3.10.12, and GCC 11.4.0.

## Rerun the computations

The `robustness` run uses the generated and derived cases. The `benchmarks` run uses the 123 original benchmarks. The integer-conversion setting accommodates exact costs under Python 3.11 and later.

```sh
PYTHONINTMAXSTRDIGITS=100000 python3 Experiments/paper.py run --study robustness
PYTHONINTMAXSTRDIGITS=100000 python3 Experiments/paper.py run --study benchmarks
```

The results go to `Experiments/results/recomputed/`. The published wall-clock comparisons use the archived observations because a rerun can complete a different number of neighbor evaluations.

```sh
python3 Experiments/analysis/experiment_checks.py matched
python3 Experiments/analysis/experiment_checks.py peak
python3 Experiments/analysis/experiment_checks.py separators
```

The matched search uses the archived starting layouts at the original settings and recomputes the matched-rule variants. The peak check recomputes the 29 exact peak-cap certificates. The separator check selects the same 24 nodes from the archived candidate lists and uses SciPy 1.14.1 and NumPy 2.0.2 for the LP. It evaluates the resulting lower bounds in exact rational arithmetic.

For separate, construction-only measurements on the two 500-facility cases, run:

```sh
python3 Experiments/analysis/benchmark_timing.py
python3 Experiments/analysis/benchmark_timing.py --include-matched-rules
```

The timing script verifies the input checksums and reproduces the archived starting layouts. It runs each construction five times to completion. Table 2(C) uses the original construction and search times. Table D.5 uses the separate timing runs.
