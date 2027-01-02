"""Time NumPy with the exact block boundaries supplied before each solve."""
import argparse
import csv
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from threadpoolctl import threadpool_limits

from bench_eigen import measure, SHAPES


def solve(a, cuts, k):
    n = len(a)
    if len(cuts) == n + 1:
        indices = np.argsort(a.diagonal())[-k:]
        vectors = np.zeros((n, k))
        vectors[indices, np.arange(k)] = 1
        return a.diagonal()[indices], vectors
    blocks = [np.linalg.eigh(a[i:j, i:j]) for i, j in zip(cuts, cuts[1:])]
    values = np.concatenate([w for w, _ in blocks])
    indices = np.argsort(values)[-k:]
    vectors = np.zeros((n, k))
    for (start, end), (_, local) in zip(zip(cuts, cuts[1:]), blocks):
        cols = np.flatnonzero((start <= indices) & (indices < end))
        vectors[start:end, cols] = local[:, indices[cols] - start]
    return values[indices], vectors


def compare(args, directory):
    env = dict(os.environ, GOAI_EIGEN_DIR=str(directory), GOMAXPROCS=str(args.workers))
    subprocess.run([args.binary, "-test.run=^TestExportEigen$"],
                   env=env, stdout=subprocess.DEVNULL, check=True)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["case", "operation", "workers", "numpy_split_ns", "residual"])
    for name, cuts in (("blocks", range(0, 513, 32)), ("diagonal", range(513)),
                       ("uneven", [0, 1, 49, 56, 161, 162, 291, 338, 385])):
        n, k = SHAPES[name]
        a = np.fromfile(directory / f"{name}-a.bin", "<f8").reshape(n, n)
        for op, count in (("full", n), ("top", k)):
            suffix = "w" if op == "full" else "top"
            w = np.fromfile(directory / f"{name}-{suffix}.bin", "<f8")
            vals, v = solve(a, cuts, count)
            np.testing.assert_allclose(vals, np.sort(w), atol=1e-11, rtol=1e-11)
            residual = np.linalg.norm(a @ v - v * vals) / np.linalg.norm(a)
            if not residual < 1e-10:
                raise ValueError(f"{name} {op} residual {residual}")
            _, ns = measure(lambda: solve(a, cuts, count), args.rounds)
            writer.writerow([name, op, args.workers, ns, residual])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp, threadpool_limits(limits=args.workers):
        compare(args, Path(tmp))
