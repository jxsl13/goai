"""Measure dense pivoted LU, reused solves, fresh solves and inverses."""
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

SHAPES = {"pair": (96, 2), "triple": (384, 3), "tail": (513, 17), "block": (512, 64),
          "small": (32, 1), "odd": (131, 5), "dense": (512, 8),
          "large": (768, 1), "many": (256, 128), "band": (512, 16), "diagonal": (512, 1)}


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
    env = dict(os.environ, GOAI_LU_DIR=str(directory), GOMAXPROCS=str(args.workers))
    subprocess.run([args.binary, "-test.run=^TestExportLU$"],
                   env=env, stdout=subprocess.DEVNULL, check=True)
    raw = subprocess.check_output(
        [args.binary, "-test.run=^$", "-test.bench=^BenchmarkLUWorkload$",
         "-test.benchtime=100ms", f"-test.count={args.rounds}"], text=True, env=env)
    times = {}
    pattern = r"^BenchmarkLUWorkload/(\w+)/(\w+)(?:-\d+)?\s+\d+\s+([\d.]+) ns/op"
    for case, op, ns in re.findall(pattern, raw, re.M):
        times.setdefault((case, op), []).append(float(ns))

    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["case", "operation", "workers", "go_ns", "scipy_ns", "numpy_ns",
                     "scipy_prepacked_ns", "max_case_relative_error"])
    for name, (n, cols) in SHAPES.items():
        def read(suffix):
            return np.fromfile(directory / f"{name}-{suffix}.bin", "<f8")

        a = read("a").reshape(n, n)
        b = read("b").reshape(n, cols) if cols > 1 else read("b")
        x, inv = read("x").reshape(b.shape), read("inv").reshape(n, n)
        factors, tf = measure(lambda: linalg.lu_factor(a), args.rounds)
        reused, tr = measure(lambda: linalg.lu_solve(factors, b), args.rounds)
        xs, ts = measure(lambda: linalg.solve(a, b, assume_a="gen"), args.rounds)
        xn, tn = measure(lambda: np.linalg.solve(a, b), args.rounds)
        si, tsi = measure(lambda: linalg.inv(a), args.rounds)
        ni, tni = measure(lambda: np.linalg.inv(a), args.rounds)
        errors = [relative(a @ x, b), relative(a @ inv, np.eye(n)), relative(inv, si),
                  relative(inv, ni), relative(x, reused), relative(x, xs), relative(x, xn)]
        packed_ns = ""
        if name == "band":
            # Swapping adjacent input rows increases each half-bandwidth by one.
            ab = np.zeros((17, n))
            for k in range(-8, 9):
                ab[8-k, max(k, 0):n+min(k, 0)] = a.diagonal(k)
            xb, packed_ns = measure(lambda: linalg.solve_banded((8, 8), ab, b), args.rounds)
            errors.append(relative(x, xb))
        if not all(value < 2e-10 for value in errors):
            raise ValueError(f"{name} errors {errors}")
        for op, scipy_ns, numpy_ns in [("factor", tf, ""), ("reuse", tr, ""),
                                        ("solve", ts, tn), ("inverse", tsi, tni)]:
            samples = times[name, op]
            if len(samples) != args.rounds:
                raise ValueError(f"missing samples for {name} {op}")
            writer.writerow([name, op, args.workers, median(samples), scipy_ns, numpy_ns,
                             packed_ns if op == "solve" else "", max(errors)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp, threadpool_limits(limits=args.workers):
        compare(args, Path(tmp))
