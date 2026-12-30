"""Measure reduced QR and least squares on the exported Go matrices."""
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

SHAPES = {"small": (32, 16, 3), "square": (192, 192, 1), "tall": (2048, 48, 8),
          "many": (256, 64, 128), "odd": (513, 71, 29), "skinny": (8192, 8, 1)}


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
    env = dict(os.environ, GOAI_QR_DIR=str(directory), GOMAXPROCS=str(args.workers))
    subprocess.run([args.binary, "-test.run=^TestExportQRWorkload$"],
                   env=env, stdout=subprocess.DEVNULL, check=True)
    raw = subprocess.check_output(
        [args.binary, "-test.run=^$", "-test.bench=^BenchmarkQRWorkload$",
         "-test.benchtime=180ms", f"-test.count={args.rounds}"], text=True, env=env)
    times = {}
    pattern = r"^BenchmarkQRWorkload/(\w+)/(\w+)(?:-\d+)?\s+\d+\s+([\d.]+) ns/op"
    for case, op, ns in re.findall(pattern, raw, re.M):
        times.setdefault((case, op), []).append(float(ns))

    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["case", "operation", "workers", "go_ns", "numpy_ns", "scipy_ns",
                     "dgels_ns", "max_relative_error"])
    for name, (m, n, c) in SHAPES.items():
        def read(suffix):
            return np.fromfile(directory / f"{name}-{suffix}.bin", "<f8")

        a, b = read("a").reshape(m, n), read("b").reshape(m, c)
        q, r, x = read("q").reshape(m, n), read("r").reshape(n, n), read("x").reshape(n, c)
        for op in ("qr", "solve"):
            samples = times[name, op]
            if len(samples) != args.rounds:
                raise ValueError(f"missing samples for {name} {op}")
            if op == "qr":
                (qn, rn), tn = measure(lambda: np.linalg.qr(a, mode="reduced"), args.rounds)
                (qs, rs), ts = measure(lambda: linalg.qr(a, mode="economic"), args.rounds)
                tg = ""
                # Columns may have opposite signs in valid factorizations.
                errors = [relative(q @ r, a), relative(q.T @ q, np.eye(n)),
                          relative(q @ r, qn @ rn), relative(q @ r, qs @ rs)]
                if np.any(np.tril(r, -1)):
                    raise ValueError(f"{name} non-triangular R")
            else:
                xn, tn = measure(lambda: np.linalg.lstsq(a, b, rcond=None)[0], args.rounds)
                xs, ts = measure(lambda: linalg.lstsq(a, b, lapack_driver="gelsy")[0], args.rounds)
                (_, xg, info), tg = measure(lambda: linalg.lapack.dgels(a, b), args.rounds)
                if info:
                    raise ValueError(f"{name} dgels info={info}")
                errors = [relative(x, ref) for ref in (xn, xs, xg[:n])]
            if not all(value < 2e-11 for value in errors):
                raise ValueError(f"{name} {op} errors {errors}")
            writer.writerow([name, op, args.workers, median(samples), tn, ts, tg, max(errors)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp, threadpool_limits(limits=args.workers):
        compare(args, Path(tmp))
