"""Measure dense matrix utilities against NumPy and SciPy using Go's fixtures."""
import argparse
import csv
import os
from pathlib import Path
import re
from statistics import median
import subprocess
import sys
import tempfile
from time import perf_counter_ns

import numpy as np
from scipy import linalg
from threadpoolctl import threadpool_limits

SHAPES = {"small": (32, 16), "square": (192, 192), "tall": (2048, 48),
          "wide": (48, 2048), "onehot": (4096, 128)}


def measure(run, rounds):
    result = run()
    samples = []
    for _ in range(rounds):
        start = perf_counter_ns()
        value = run()
        samples.append(perf_counter_ns() - start)
        del value
    return result, median(samples)


def compare(args, directory):
    env = dict(os.environ, GOAI_SPECTRUM_DIR=str(directory), GOMAXPROCS=str(args.workers))
    subprocess.run([args.binary, "-test.run=^TestExport(Spectrum|MatrixNorms)$"],
                   env=env, stdout=subprocess.DEVNULL, check=True)
    raw = subprocess.check_output(
        [args.binary, "-test.run=^$", "-test.bench=^Benchmark(Spectrum|MatrixNorms)$",
         "-test.benchtime=120ms", f"-test.count={args.rounds}"], text=True, env=env)
    times = {}
    pattern = r"^Benchmark(?:Spectrum|MatrixNorms)/(\w+)/(\w+)(?:-\d+)?\s+\d+\s+([\d.]+) ns/op"
    for case, op, ns in re.findall(pattern, raw, re.M):
        times.setdefault((case, op), []).append(float(ns))

    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["case", "operation", "workers", "go_ns", "numpy_ns", "scipy_ns"])

    def report(case, op, numpy_ns, scipy_ns):
        if len(times[case, op]) != args.rounds:
            raise ValueError(f"missing samples for {case} {op}")
        writer.writerow([case, op, args.workers, median(times[case, op]), numpy_ns, scipy_ns])

    def check(a, b):
        np.testing.assert_allclose(a, b, rtol=2e-11, atol=1e-12)

    for name, (m, n) in SHAPES.items():
        def read(suffix):
            return np.fromfile(directory / f"{name}-{suffix}.bin", "<f8")

        x = read("a").reshape(m, n)
        s, u, v = read("s"), read("u").reshape(m, -1), read("v").reshape(n, -1)
        check((u * s) @ v.T, x)
        check(u.T @ u, np.eye(len(s)))
        check(v.T @ v, np.eye(len(s)))
        metrics = read("metrics")
        check(metrics, [np.linalg.matrix_rank(x), np.linalg.cond(x),
                        *[np.linalg.norm(x, k) for k in (2, 1, np.inf, "fro")]])
        for op in ("svd", "norm2"):
            durations = []
            for lib in (np.linalg, linalg):
                if op == "svd":
                    factors, ns = measure(lambda: lib.svd(x, full_matrices=False), args.rounds)
                    check(s, factors[1])
                else:
                    value, ns = measure(lambda: lib.norm(x, 2), args.rounds)
                    check(metrics[2], value)
                durations.append(ns)
            report(name, op, *durations)

    for m, n in [(64, 32), (4096, 256), (256, 4096)]:
        name = f"{m}x{n}"
        data = np.fromfile(directory / f"{name}.bin", "<f8")
        x = data[3:].reshape(m, n)
        for i, (op, order) in enumerate([("one", 1), ("inf", np.inf), ("fro", "fro")]):
            durations = []
            for lib in (np.linalg, linalg):
                value, ns = measure(lambda: lib.norm(x, order), args.rounds)
                check(data[i], value)
                durations.append(ns)
            report(name, op, *durations)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp, threadpool_limits(limits=args.workers):
        compare(args, Path(tmp))
