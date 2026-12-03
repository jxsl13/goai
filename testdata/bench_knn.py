#!/usr/bin/env python3
"""Compare GoAI k-NN with scikit-learn on the same held-out queries.

Build ./classic with go test -c, then pass the path to its test binary.
--baseline accepts a second binary built with the same comparison fixture.
--scipy includes cKDTree with exact Euclidean queries and uniform label voting.
"""
import argparse
import csv
import os
from pathlib import Path
import re
import statistics
import subprocess
import tempfile
import time

import numpy as np
import sklearn
from sklearn.neighbors import KNeighborsClassifier
from threadpoolctl import threadpool_limits

OPERATIONS = ("Fit", "Predict", "FitPredict")


def go_times(binary, iterations, env):
    output = subprocess.check_output(
        [binary, "-test.run=^$", "-test.bench=^BenchmarkKNNHeldOut$",
         f"-test.benchtime={iterations}x", "-test.count=1"], text=True, env=env)
    matches = re.findall(r"^BenchmarkKNNHeldOut/(\w+)(?:-\d+)?\s+(\d+)\s+([\d.]+) ns/op", output, re.M)
    times = {op: float(ns) for op, count, ns in matches if int(count) == iterations}
    if set(times) != set(OPERATIONS):
        raise ValueError(f"missing k-NN timings in {output!r}")
    return times


def estimator_times(make, x, y, queries, iterations):
    def fit():
        return make().fit(x, y)

    fitted = fit()
    operations = (fit, lambda: fitted.predict(queries), lambda: fit().predict(queries))
    times = {}
    for name, run in zip(OPERATIONS, operations):
        run()
        start = time.perf_counter_ns()
        for _ in range(iterations):
            run()
        times[name] = (time.perf_counter_ns() - start) / iterations
    return times


class SciPyKNN:
    def __init__(self, workers):
        self.workers = workers

    def fit(self, x, y):
        from scipy.spatial import cKDTree

        self.tree = cKDTree(x)
        self.classes, self.labels = np.unique(y, return_inverse=True)
        return self

    def votes(self, x):
        _, neighbors = self.tree.query(x, k=5, eps=0, p=2, workers=self.workers)
        classes = len(self.classes)
        offsets = np.arange(len(x))[:, None] * classes
        counts = np.bincount((offsets + self.labels[neighbors]).ravel(),
                             minlength=len(x) * classes)
        return counts.reshape(len(x), classes)

    def predict(self, x):
        return self.classes[self.votes(x).argmax(axis=1)]

    def predict_proba(self, x):
        return self.votes(x) / 5


def compare(args):
    env = {**os.environ, "GOMAXPROCS": str(args.workers)}
    binaries = {"goai": args.binary.resolve(strict=True)}
    if args.baseline:
        binaries["baseline"] = args.baseline.resolve(strict=True)
    predictors = {}
    with tempfile.TemporaryDirectory() as tmp:
        for name, binary in binaries.items():
            dest = Path(tmp) / name
            dest.mkdir()
            subprocess.run([binary, "-test.run=^TestExportKNNComparison$"],
                           env={**env, "GOAI_KNN_COMPARE_DIR": str(dest)}, check=True)
            predictors[name] = (np.loadtxt(dest / "pred.csv", dtype=int),
                                np.loadtxt(dest / "proba.csv", delimiter=","))
        dest = Path(tmp) / "goai"
        data = np.loadtxt(dest / "x.csv", delimiter=",")
        labels = np.loadtxt(dest / "y.csv", dtype=int)
        for name in binaries:
            path = Path(tmp) / name
            np.testing.assert_array_equal(np.loadtxt(path / "x.csv", delimiter=","), data)
            np.testing.assert_array_equal(np.loadtxt(path / "y.csv", dtype=int), labels)
    if data.shape != (4512, 20) or labels.shape != (4512,):
        raise ValueError("unexpected k-NN fixture dimensions")
    x, y, queries = data[:4000], labels[:4000], data[4000:]
    arms = {name: (lambda b=b: go_times(b, args.iterations, env)) for name, b in binaries.items()}
    for algo in ("auto", "ball_tree", "kd_tree"):
        def make(algo=algo):
            return KNeighborsClassifier(n_neighbors=5, algorithm=algo, n_jobs=args.workers)
        model = make().fit(x, y)
        name = f"sklearn-{algo}"
        predictors[name] = (model.predict(queries), model.predict_proba(queries))
        arms[name] = lambda make=make: estimator_times(make, x, y, queries, args.iterations)
        print(name, "fitted search method", model._fit_method, flush=True)
    if args.scipy:
        import scipy

        def make_scipy():
            return SciPyKNN(args.workers)

        model = make_scipy().fit(x, y)
        predictors["scipy-ckdtree"] = (model.predict(queries), model.predict_proba(queries))
        arms["scipy-ckdtree"] = lambda: estimator_times(make_scipy, x, y, queries, args.iterations)
        print("SciPy", scipy.__version__, "cKDTree", flush=True)
    for pred, proba in predictors.values():
        np.testing.assert_array_equal(pred, predictors["goai"][0])
        np.testing.assert_array_equal(proba, predictors["goai"][1])

    print("scikit-learn", sklearn.__version__, "NumPy", np.__version__, "workers", args.workers, flush=True)
    order = list(arms)
    rows = []
    for i in range(args.rounds):
        for arm in order:
            times = arms[arm]()
            rows.extend((i + 1, arm, args.workers, op, times[op]) for op in OPERATIONS)
        order = order[1:] + order[:1]
    if args.csv:
        with args.csv.open("w", newline="") as output:
            writer = csv.writer(output, lineterminator="\n")
            writer.writerow(("round", "engine", "workers", "operation", "ns_per_operation"))
            writer.writerows(rows)
    for arm in arms:
        print(arm, {op: round(statistics.median(r[-1] for r in rows if r[1] == arm and r[3] == op) / 1e6, 3)
                    for op in OPERATIONS}, "milliseconds")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--iterations", type=int, default=12)
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--scipy", action="store_true")
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    if min(args.workers, args.iterations, args.rounds) < 1:
        parser.error("workers, iterations and rounds must be positive")
    with threadpool_limits(limits=args.workers):
        compare(args)
