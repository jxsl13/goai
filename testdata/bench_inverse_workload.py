"""Compare reduced SVD and pseudoinverse on the exported Go matrices."""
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

SHAPES = {"odd": (129, 129), "large": (320, 320),
          "thin": (8192, 8), "panel": (1025, 25), "rect": (512, 96),
          "reverse": (96, 512), "edge": (256, 64), "small": (32, 16), "square": (192, 192), "tall": (2048, 48),
          "wide": (48, 2048), "onehot": (4096, 128), "sparse": (512, 128),
          "blocks": (512, 128), "dependent": (256, 64)}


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


def compare(args, directory):
    env = dict(os.environ, GOAI_INVERSE_DIR=str(directory), GOMAXPROCS=str(args.workers))
    subprocess.run([args.binary, "-test.run=^TestExportInverseWorkload$"],
                   env=env, stdout=subprocess.DEVNULL, check=True)
    raw = subprocess.check_output(
        [args.binary, "-test.run=^$", "-test.bench=^BenchmarkInverseWorkload$",
         "-test.benchtime=120ms", f"-test.count={args.rounds}"], text=True, env=env)
    times = {}
    pattern = r"^BenchmarkInverseWorkload/(\w+)/(\w+)(?:-\d+)?\s+\d+\s+([\d.]+) ns/op"
    for case, op, ns in re.findall(pattern, raw, re.M):
        times.setdefault((case, op), []).append(float(ns))

    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["case", "operation", "workers", "go_ns", "numpy_ns", "scipy_ns",
                     "relative_residual", "relative_numpy_error", "relative_scipy_error"])
    for name, (m, n) in SHAPES.items():
        def read(suffix):
            return np.fromfile(directory / f"{name}-{suffix}.bin", "<f8")

        x = read("a").reshape(m, n)
        s, u, v = read("s"), read("u").reshape(m, -1), read("v").reshape(n, -1)
        inverse = read("pinv").reshape(n, m)
        for op in ("svd", "pinv", "norm2"):
            samples = times[name, op]
            if len(samples) != args.rounds:
                raise ValueError(f"missing samples for {name} {op}")
            if op == "svd":
                a, ta = measure(lambda: np.linalg.svd(x, full_matrices=False), args.rounds)
                b, tb = measure(lambda: linalg.svd(x, full_matrices=False), args.rounds)
                residual = relative((u * s) @ v.T, x)
                errors = [relative(s, a[1]), relative(s, b[1])]
                tol = 2e-11
            elif op == "norm2":
                a, ta = measure(lambda: np.linalg.norm(x, ord=2), args.rounds)
                b, tb = measure(lambda: linalg.svdvals(x)[0], args.rounds)
                value = read("norm2")[0]
                residual = abs(value - s[0]) / s[0]
                errors = [abs(value - a) / a, abs(value - b) / b]
                tol = 2e-11
            else:
                a, ta = measure(lambda: np.linalg.pinv(x, rcond=1e-15), args.rounds)
                b, tb = measure(lambda: linalg.pinv(x, rtol=1e-15), args.rounds)
                residual = relative((x @ inverse) @ x if m <= n else x @ (inverse @ x), x)
                errors = [relative(inverse, a), relative(inverse, b)]
                # Near-dependent columns differ at scale 1e-8.
                tol = 1e-6 if name == "dependent" else 2e-11
            if not all(value <= tol for value in [residual, *errors]):
                raise ValueError(f"{name} {op} residual {residual} errors {errors}")
            writer.writerow([name, op, args.workers, median(samples), ta, tb, residual, *errors])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp, threadpool_limits(limits=args.workers):
        compare(args, Path(tmp))
