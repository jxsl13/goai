"""Measure symmetric eigensolvers on identical float64 matrices."""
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

SHAPES = {"small": (32, 4), "odd": (129, 9), "dense": (256, 16), "large": (512, 32),
          "clustered": (256, 12), "blocks": (512, 24), "diagonal": (512, 16),
          "tridiagonal": (512, 16),
          "uneven": (385, 13), "bridge": (385, 13)}


def measure(run, rounds):
    result = run()
    samples = []
    for _ in range(rounds):
        start = perf_counter_ns()
        value = run()
        samples.append(perf_counter_ns() - start)
        del value
    return result[0], median(samples)


def compare(args, directory):
    env = dict(os.environ, GOAI_EIGEN_DIR=str(directory), GOMAXPROCS=str(args.workers))
    subprocess.run([args.binary, "-test.run=^TestExportEigen$"],
                   env=env, stdout=subprocess.DEVNULL, check=True)
    raw = subprocess.check_output(
        [args.binary, "-test.run=^$", "-test.bench=^BenchmarkEigenWorkload$",
         "-test.benchtime=100ms", f"-test.count={args.rounds}"], text=True, env=env)
    times = {}
    pattern = r"^BenchmarkEigenWorkload/(\w+)/(\w+)(?:-\d+)?\s+\d+\s+([\d.]+) ns/op"
    for case, op, ns in re.findall(pattern, raw, re.M):
        times.setdefault((case, op), []).append(float(ns))

    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["case", "operation", "workers", "go_ns", "scipy_ns", "numpy_ns",
                     "scipy_tridiagonal_ns", "residual", "orthogonality_error"])
    for name, (n, k) in SHAPES.items():
        def read(suffix):
            return np.fromfile(directory / f"{name}-{suffix}.bin", "<f8")

        a = read("a").reshape(n, n)
        for op in ("full", "top"):
            samples = times[name, op]
            if len(samples) != args.rounds:
                raise ValueError(f"missing samples for {name} {op}")
            tn = tt = ""
            if op == "full":
                w, v = read("w"), read("v").reshape(n, n)
                wn, tn = measure(lambda: np.linalg.eigh(a), args.rounds)
                np.testing.assert_allclose(w, wn, atol=1e-11, rtol=1e-11)
                subset = None
            else:
                w, v = read("top")[::-1], read("vectors").reshape(k, n)[::-1].T
                subset = (n - k, n - 1)
            ws, ts = measure(lambda: linalg.eigh(a, subset_by_index=subset), args.rounds)
            np.testing.assert_allclose(w, ws, atol=1e-11, rtol=1e-11)
            if name == "tridiagonal":
                d, e = a.diagonal().copy(), a.diagonal(1).copy()
                opts = {} if subset is None else dict(select="i", select_range=subset)
                wt, tt = measure(lambda: linalg.eigh_tridiagonal(d, e, **opts), args.rounds)
                np.testing.assert_allclose(w, wt, atol=1e-11, rtol=1e-11)
            residual = np.linalg.norm(a @ v - v * w) / np.linalg.norm(a)
            ortho = np.linalg.norm(v.T @ v - np.eye(len(w)))
            if not (residual < 1e-10 and ortho < 1e-10):
                raise ValueError(f"{name} {op} residual {residual} orthogonality {ortho}")
            writer.writerow([name, op, args.workers, median(samples), ts, tn, tt, residual, ortho])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp, threadpool_limits(limits=args.workers):
        compare(args, Path(tmp))
