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


def fit_time(build, rounds):
    build()
    samples = []
    for _ in range(rounds):
        start = perf_counter_ns()
        model = build()
        samples.append(perf_counter_ns() - start)
        del model
    return median(samples)


def compare(args, directory):
    suite = "KNNLine" if args.line else "KNNWorkload"
    env = dict(os.environ, GOAI_KNN_WORKLOAD_DIR=str(directory), GOMAXPROCS=str(args.workers))
    subprocess.run([args.binary, f"-test.run=^TestExport{suite}s$"], env=env,
                   stdout=subprocess.DEVNULL, check=True)
    ops = "(Predict|Fit)" if args.include_fit else "Predict"
    raw = subprocess.check_output(
        [args.binary, "-test.run=^$", f"-test.bench=^Benchmark{suite}$/.*/^{ops}$",
         "-test.benchtime=100ms", f"-test.count={args.rounds}"], env=env, text=True)
    times = {}
    for name, op, ns in re.findall(rf"^Benchmark{suite}/(\w+)/(Predict|Fit)(?:-\d+)?\s+\d+\s+([\d.]+) ns/op", raw, re.M):
        times.setdefault((name, op), []).append(float(ns))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    header = ["case", "n", "d", "queries", "k", "p", "workers", "go_ns", "scipy_ns", "sklearn_auto_ns"]
    if args.include_fit:
        header.extend(["go_fit_ns", "scipy_index_ns", "sklearn_fit_ns"])
    writer.writerow(header)
    if not times or {name for name, _ in times} != {p.name.split("-")[0] for p in directory.glob("*-x.csv")}:
        raise ValueError("fixture and benchmark names differ")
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
            labels = y[ids].reshape(len(q), k)
            if y.max() < 64:
                width = int(y.max()) + 1
                bins = labels + np.arange(len(q))[:, None] * width
                return np.bincount(bins.ravel(), minlength=len(q)*width).reshape(-1, width).argmax(axis=1)
            # Avoid a dense queries-by-classes matrix for sparse votes.
            votes = (labels[:, :, None] == labels[:, None, :]).sum(axis=2)
            return np.where(votes == votes.max(axis=1, keepdims=True), labels, len(y)).min(axis=1)

        if any(len(times[name, op]) != args.rounds for op in (["Predict", "Fit"] if args.include_fit else ["Predict"])):
            raise ValueError(f"missing Go timings for {name}")
        row = [name, len(y), x.shape[1], len(q), k, p, args.workers, median(times[name, "Predict"]),
               measure(predict, expected, args.rounds),
               measure(lambda: model.predict(q), expected, args.rounds)]
        if args.include_fit:
            # SciPy builds the spatial index only. Both classifiers also encode labels.
            row.extend([median(times[name, "Fit"]), fit_time(lambda: cKDTree(x), args.rounds),
                        fit_time(lambda: KNeighborsClassifier(k, p=p, n_jobs=args.workers).fit(x, y),
                                 args.rounds)])
        writer.writerow(row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--line", action="store_true", help="compare single-feature search")
    parser.add_argument("--include-fit", action="store_true", help="also measure classifier and index construction")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp, threadpool_limits(limits=args.workers):
        compare(args, Path(tmp))
