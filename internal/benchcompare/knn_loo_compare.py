"""Compare GoAI k-NN validation to scikit-learn's self-excluding queries."""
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
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from threadpoolctl import threadpool_limits


def timed(call):
    result = call()
    samples = []
    for _ in range(5):
        start = perf_counter_ns()
        result = call()
        samples.append(perf_counter_ns() - start)
    return result, median(samples)


def all_other(target, cls):
    if not cls:
        return (target.sum() - target) / (len(target)-1)
    classes, ids, counts = np.unique(target, return_inverse=True, return_counts=True)
    votes = np.broadcast_to(counts, (len(target), len(counts))).copy()
    votes[np.arange(len(target)), ids] -= 1
    return classes[votes.argmax(axis=1)]


def compare(args, directory):
    env = dict(os.environ, GOAI_KNN_LOO_DIR=str(directory), GOMAXPROCS=str(args.workers))
    subprocess.run([args.binary, "-test.run=^TestExportKNNLeaveOneOut$"], env=env,
                   stdout=subprocess.DEVNULL, check=True)
    raw = subprocess.check_output(
        [args.binary, "-test.run=^$", "-test.bench=^BenchmarkKNNLeaveOneOut$",
         "-test.benchtime=100ms", "-test.count=5"], text=True, env=env)
    samples = {}
    pattern = r"^BenchmarkKNNLeaveOneOut/(\w+)/(\w+)(?:-\d+)?\s+\d+\s+([\d.]+) ns/op"
    for name, kind, ns in re.findall(pattern, raw, re.M):
        samples.setdefault((name, kind), []).append(float(ns))

    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["case", "kind", "n", "d", "k", "metric", "weights", "workers",
                     "go_ns", "auto_ns", "brute_ns", "numpy_all_ns", "max_auto_error", "max_brute_error"])
    paths = sorted(directory.glob("*.bin"))
    if not paths or 2*len(paths) != len(samples):
        raise ValueError("incomplete exports")
    for path in paths:
        with path.open("rb") as f:
            n, d, k, metric, weight = map(int, np.fromfile(f, "<i8", 5))
            x = np.fromfile(f, "<f8", n*d).reshape(n, d)
            y, labels = np.fromfile(f, "<i8", 2*n).reshape(2, n)
            z, pred = np.fromfile(f, "<f8").reshape(2, n)
        metric = ("euclidean", "manhattan")[metric]
        weights = ("uniform", "distance")[weight]
        for kind, estimator, target, actual in (("cls", KNeighborsClassifier, y, labels),
                                                ("reg", KNeighborsRegressor, z, pred)):
            times = samples[path.stem, kind]
            if len(times) != 5:
                raise ValueError("incomplete timings")
            row = [path.stem, kind, n, d, k, metric, weights, args.workers, median(times)]
            results = []
            for algorithm in ("auto", "brute"):
                result, ns = timed(lambda: estimator(
                    n_neighbors=k, weights=weights, metric=metric, n_jobs=args.workers,
                    algorithm=algorithm).fit(x, target).predict(None))
                row.append(ns)
                results.append(result)
            direct = ""
            if k == n-1 and weights == "uniform":
                result, direct = timed(lambda: all_other(target, kind == "cls"))
                results.append(result)
            for index, ref in enumerate(results):
                if kind == "cls":
                    np.testing.assert_array_equal(actual, ref)
                elif index == 1 and path.stem == "line":
                    # For nearly identical 1D points, check any brute-force
                    # discrepancy independently using direct differences.
                    for i in np.flatnonzero(np.abs(actual-ref) > 1e-9):
                        dist = np.abs(x[:, 0] - x[i, 0])
                        dist[i] = np.inf
                        ids = np.argsort(dist, kind="stable")[:k]
                        expected = np.average(target[ids], weights=1/dist[ids])
                        np.testing.assert_allclose(actual[i], expected, rtol=0, atol=1e-12)
                    np.testing.assert_allclose(actual, ref, rtol=0, atol=1e-8)
                else:
                    np.testing.assert_allclose(actual, ref, rtol=1e-9, atol=1e-9)
            writer.writerow(row + [direct] + [np.max(np.abs(actual-r)) for r in results[:2]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp, threadpool_limits(limits=args.workers):
        compare(args, Path(tmp))
