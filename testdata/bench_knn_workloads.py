"""Measure fitted uniform k-NN label prediction on exported Go fixtures."""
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
from scipy.spatial import cKDTree
from sklearn.neighbors import KNeighborsClassifier
from threadpoolctl import threadpool_limits


def measure(run, expected, rounds):
    np.testing.assert_array_equal(run(), expected)
    samples = []
    for _ in range(rounds):
        start = perf_counter_ns()
        result = run()
        samples.append(perf_counter_ns() - start)
        np.testing.assert_array_equal(result, expected)
    return median(samples)


def compare(args, directory):
    env = dict(os.environ, GOAI_KNN_WORKLOAD_DIR=str(directory), GOMAXPROCS=str(args.workers))
    subprocess.run([args.binary, "-test.run=^TestExportKNNWorkloads$"], env=env,
                   stdout=subprocess.DEVNULL, check=True)
    raw = subprocess.check_output(
        [args.binary, "-test.run=^$", "-test.bench=^BenchmarkKNNWorkload$/.*/^Predict$",
         "-test.benchtime=100ms", f"-test.count={args.rounds}"], env=env, text=True)
    times = {}
    for name, ns in re.findall(r"^BenchmarkKNNWorkload/(\w+)/Predict(?:-\d+)?\s+\d+\s+([\d.]+) ns/op", raw, re.M):
        times.setdefault(name, []).append(float(ns))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["case", "n", "d", "queries", "k", "p", "workers", "go_ns", "scipy_ns", "sklearn_auto_ns"])
    for path in sorted(directory.glob("*-x.csv")):
        name, k, p, _ = path.stem.split("-")
        base = str(path)[:-5]
        k, p = int(k), int(p)
        y = np.loadtxt(base + "y.csv", dtype=int)
        expected = np.loadtxt(base + "pred.csv", dtype=int)
        rows = np.loadtxt(path, delimiter=",", ndmin=2)
        x, q = rows[:len(y)], rows[len(y):]
        tree = cKDTree(x)
        model = KNeighborsClassifier(k, p=p, n_jobs=args.workers).fit(x, y)

        def predict():
            ids = tree.query(q, k=k, p=p, workers=args.workers)[1]
            labels = y[ids]
            if y.max() < 64:
                width = int(y.max()) + 1
                bins = labels + np.arange(len(q))[:, None] * width
                return np.bincount(bins.ravel(), minlength=len(q)*width).reshape(-1, width).argmax(axis=1)
            # Avoid a dense queries-by-classes matrix for sparse votes.
            votes = (labels[:, :, None] == labels[:, None, :]).sum(axis=2)
            return np.where(votes == votes.max(axis=1, keepdims=True), labels, len(y)).min(axis=1)

        if len(times[name]) != args.rounds:
            raise ValueError(f"missing Go timings for {name}")
        writer.writerow([name, len(y), x.shape[1], len(q), k, p, args.workers, median(times[name]),
                         measure(predict, expected, args.rounds),
                         measure(lambda: model.predict(q), expected, args.rounds)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp, threadpool_limits(limits=args.workers):
        compare(args, Path(tmp))
