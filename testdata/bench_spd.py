"""Measure dense SPD factors and solves, plus explicitly packed SciPy controls."""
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

SHAPES = {"tiny": (16, 2), "tri": (1024, 1), "narrow": (513, 3), "broad": (1024, 16),
          "mid": (384, 3), "tail": (769, 16), "multi": (1024, 32),
          "small": (32, 1), "odd": (129, 5), "dense": (512, 8),
          "large": (1024, 1), "many": (256, 128), "band": (1024, 8), "diagonal": (1024, 1)}


def measure(run, rounds):
    result = run()
    samples = []
    for _ in range(rounds):
        start = perf_counter_ns()
        value = run()
        samples.append(perf_counter_ns() - start)
        del value
    return result, median(samples)


def relative(a, b):
    return np.linalg.norm(a - b) / np.linalg.norm(b)


def pack(a, bandwidth):
    ab = np.zeros((bandwidth + 1, len(a)))
    for i in range(bandwidth + 1):
        ab[i, :len(a)-i] = a.diagonal(-i)
    return ab


def compare(args, directory):
    env = dict(os.environ, GOAI_SPD_DIR=str(directory), GOMAXPROCS=str(args.workers))
    subprocess.run([args.binary, "-test.run=^(TestExportSPD|TestCholReuse)$"],
                   env=env, stdout=subprocess.DEVNULL, check=True)
    raw = subprocess.check_output(
        [args.binary, "-test.run=^$", "-test.bench=^BenchmarkSPD(Workload|Reuse)$",
         "-test.benchtime=140ms", f"-test.count={args.rounds}"], text=True, env=env)
    times = {}
    pattern = r"^BenchmarkSPD(?:Workload|Reuse)/(\w+)/(\w+)(?:-\d+)?\s+\d+\s+([\d.]+) ns/op"
    for case, op, ns in re.findall(pattern, raw, re.M):
        times.setdefault((case, op), []).append(float(ns))

    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["case", "operation", "workers", "go_ns", "numpy_ns", "scipy_ns",
                     "scipy_prepacked_ns", "max_relative_error"])
    for name, (n, cols) in SHAPES.items():
        def read(suffix):
            return np.fromfile(directory / f"{name}-{suffix}.bin", "<f8")

        a, b = read("a").reshape(n, n), read("b").reshape(n, cols)
        lower, x = read("l").reshape(n, n), read("x").reshape(n, cols)
        if np.any(np.triu(lower, 1)) or not np.all(lower.diagonal() > 0):
            raise ValueError(f"{name} invalid factor")
        band = {"tri": 1, "narrow": 5, "broad": 47, "band": 13, "diagonal": 0}.get(name)
        if band is not None:
            ab = pack(a, band)
        ops = ["factor", "solve", "reuse"]
        if band is not None:
            ops.append("packed")
        for op in ops:
            samples = times[name, op]
            if len(samples) != args.rounds:
                raise ValueError(f"missing samples for {name} {op}")
            packed_ns = ""
            if op == "factor":
                ln, tn = measure(lambda: np.linalg.cholesky(a), args.rounds)
                ls, ts = measure(lambda: linalg.cholesky(a, lower=True), args.rounds)
                errors = [relative(lower @ lower.T, a), relative(lower, ln), relative(lower, ls)]
                if band is not None:
                    lb, packed_ns = measure(lambda: linalg.cholesky_banded(ab, lower=True), args.rounds)
                    errors.append(relative(pack(lower, band), lb))
            elif op == "solve":
                xn, tn = measure(lambda: np.linalg.solve(a, b), args.rounds)
                xs, ts = measure(lambda: linalg.solve(a, b, assume_a="pos", lower=True), args.rounds)
                errors = [relative(a @ x, b), relative(x, xn), relative(x, xs)]
                if band is not None:
                    xb, packed_ns = measure(lambda: linalg.solveh_banded(ab, b, lower=True), args.rounds)
                    errors.append(relative(x, xb))
            elif op == "reuse":
                # TestCholReuse checks both Go factor paths against the exported x.
                factor = linalg.cho_factor(a, lower=True)
                xs, ts = measure(lambda: linalg.cho_solve(factor, b), args.rounds)
                tn = ""
                errors = [relative(a @ x, b), relative(x, xs)]
                if band is not None:
                    packed = linalg.cholesky_banded(ab, lower=True)
                    xb, packed_ns = measure(
                        lambda: linalg.cho_solve_banded((packed, True), b), args.rounds)
                    errors.append(relative(x, xb))
            else:
                # Both inputs already use lower band storage. Both calls
                # perform a fresh factorization and solve.
                tn = ts = ""
                xb, packed_ns = measure(lambda: linalg.solveh_banded(ab, b, lower=True), args.rounds)
                errors = [relative(a @ x, b), relative(x, xb)]
            if not all(value < 2e-11 for value in errors):
                raise ValueError(f"{name} {op} errors {errors}")
            writer.writerow([name, op, args.workers, median(samples), tn, ts, packed_ns, max(errors)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp, threadpool_limits(limits=args.workers):
        compare(args, Path(tmp))
