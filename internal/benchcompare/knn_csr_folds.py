"""Check sparse k-NN folds with stable row ties and scikit-learn predictions."""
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
from scipy.sparse import csr_matrix
from sklearn.metrics import pairwise_distances
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from threadpoolctl import threadpool_limits


def measure(run, rounds):
    result = run()
    elapsed = []
    for _ in range(rounds):
        start = perf_counter_ns()
        result = run()
        elapsed.append(perf_counter_ns() - start)
    return result, median(elapsed)


def ordered(x, target, k, metric, weights, classify, exclude=True):
    # A full matrix is feasible for these fixtures. A stable sort
    # retains original row order at a tied neighborhood boundary.
    distances = pairwise_distances(x, metric=metric)
    if exclude:
        np.fill_diagonal(distances, np.inf)
    ids = np.argsort(distances, axis=1, kind="stable")[:, :k]
    d = np.take_along_axis(distances, ids, axis=1)
    w = np.ones_like(d)
    if weights == "distance":
        np.divide(1, d, out=w, where=d != 0)
        exact = (d[:, 0] == 0)
        w[exact] = d[exact] == 0
    values = target[ids]
    if classify:
        votes = np.zeros((len(target), int(target.max())+1))
        np.add.at(votes, (np.arange(len(target))[:, None], values), w)
        return votes.argmax(axis=1)
    return (w * values).sum(axis=1) / w.sum(axis=1)


def compare(args, directory):
    env = dict(os.environ, GOMAXPROCS=str(args.workers), GOAI_SPARSE_FOLDS=str(directory))
    subprocess.run([args.binary, "-test.run=^Test(ExportSparseFolds|KNNCSRMatchesDenseFolds)$"], env=env,
                   stdout=subprocess.DEVNULL, check=True)
    raw = subprocess.check_output(
        [args.binary, "-test.run=^$", "-test.bench=^BenchmarkCSRFolds$",
         "-test.benchtime=120ms", f"-test.count={args.rounds}"], text=True, env=env)
    samples = {}
    pattern = r"^BenchmarkCSRFolds/(\w+)/(\w+)(?:-\d+)?\s+\d+\s+([\d.]+) ns/op"
    for case, kind, ns in re.findall(pattern, raw, re.M):
        samples.setdefault((case, kind), []).append(float(ns))

    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["case", "kind", "n", "d", "nnz", "k", "metric", "weights", "workers",
                     "go_ns", "sklearn_ns", "stable_ns", "sklearn_differences", "stable_max_error"])
    paths = sorted(directory.glob("*.bin"))
    if not paths or 2*len(paths) != len(samples):
        raise ValueError("incomplete exports")
    for path in paths:
        with path.open("rb") as f:
            n, d, k, mode, weight, nnz = map(int, np.fromfile(f, "<i8", 6))
            ptr = np.fromfile(f, "<i8", n+1)
            cols = np.fromfile(f, "<i8", nnz)
            y, labels, ordinary = np.fromfile(f, "<i8", 3*n).reshape(3, n)
            x = csr_matrix((np.fromfile(f, "<f8", nnz), cols, ptr), shape=(n, d))
            z, pred = np.fromfile(f, "<f8").reshape(2, n)
        metric = ("euclidean", "manhattan")[mode]
        weights = ("uniform", "distance")[weight]
        np.testing.assert_array_equal(ordinary, ordered(x, y, k, metric, weights, True, False))
        # Verify that estimator disagreements occur only where the
        # neighborhood boundary is tied. Keep this check outside timing.
        dist = pairwise_distances(x, metric=metric)
        np.fill_diagonal(dist, np.inf)
        dist.partition((k-1, k), axis=1)
        tied = dist[:, k-1] == dist[:, k]
        del dist
        for kind, estimator, target, actual in (("cls", KNeighborsClassifier, y, labels),
                                                ("reg", KNeighborsRegressor, z, pred)):
            times = samples[path.stem, kind]
            if len(times) != args.rounds:
                raise ValueError("missing samples")
            stable, stable_ns = measure(
                lambda: ordered(x, target, k, metric, weights, kind == "cls"), args.rounds)
            if kind == "cls":
                np.testing.assert_array_equal(actual, stable)
            else:
                np.testing.assert_allclose(actual, stable, rtol=1e-9, atol=1e-9)
            # Public estimators can select different rows at an exact
            # distance tie. Report every disagreement separately.
            ref, ns = measure(lambda: estimator(
                n_neighbors=k, weights=weights, metric=metric, n_jobs=args.workers,
                algorithm="brute").fit(x, target).predict(None), args.rounds)
            mismatch = ~np.isclose(ref, actual, rtol=1e-9, atol=1e-9)
            different = np.count_nonzero(mismatch)
            if np.any(mismatch & ~tied):
                raise ValueError(f"{path.stem} {kind} differs at an untied cutoff")
            writer.writerow([path.stem, kind, n, d, nnz, k, metric, weights, args.workers,
                             median(times), ns, stable_ns, different, np.max(np.abs(actual-stable))])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--rounds", type=int, default=5)
    args = parser.parse_args()
    if args.rounds < 1 or args.workers < 1:
        parser.error("workers and rounds must be positive")
    with tempfile.TemporaryDirectory() as tmp, threadpool_limits(limits=args.workers):
        compare(args, Path(tmp))
