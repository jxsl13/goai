"""Measure GaussianNB leave-one-out labels against refits and vectorized downdates."""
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
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.naive_bayes import GaussianNB
from threadpoolctl import threadpool_limits


def downdate(x, y):
    """Vectorized reference for the fixture classes, each having at least two rows."""
    n = len(x)
    centered = x - x.mean(axis=0)
    dev = (centered * centered).sum(axis=0)
    epsilon = 1e-9 * (dev - centered * centered * n / (n-1)).max(axis=1) / (n-1)
    classes, ids, counts = np.unique(y, return_inverse=True, return_counts=True)
    scores = np.empty((n, len(classes)))
    for c, size in enumerate(counts):
        own = ids == c
        delta = x - x[own].mean(axis=0)
        squared = delta * delta
        dev = squared[own].sum(axis=0)
        variance = dev / size + epsilon[:, None]
        variance[own] = (dev - squared[own] * size / (size-1)) / (size-1) + epsilon[own, None]
        squared[own] *= (size / (size-1))**2
        scores[:, c] = np.log(size - own) - 0.5 * (np.log(variance) + squared / variance).sum(axis=1)
    return classes[scores.argmax(axis=1)]


def timed(call, rounds):
    result = call()
    samples = []
    for _ in range(rounds):
        start = perf_counter_ns()
        result = call()
        samples.append(perf_counter_ns() - start)
    return result, median(samples)


def compare(args, directory):
    env = dict(os.environ, GOAI_NB_LOO_DIR=str(directory), GOMAXPROCS=str(args.workers))
    subprocess.run([args.binary, "-test.run=^TestExportNBLeaveOneOut$"], env=env,
                   stdout=subprocess.DEVNULL, check=True)
    raw = subprocess.check_output(
        [args.binary, "-test.run=^$", "-test.bench=^BenchmarkNBLeaveOneOut$",
         "-test.benchtime=100ms", "-test.count=5"], text=True, env=env)
    samples = {}
    pattern = r"^BenchmarkNBLeaveOneOut/(\w+)(?:-\d+)?\s+\d+\s+([\d.]+) ns/op"
    for name, ns in re.findall(pattern, raw, re.M):
        samples.setdefault(name, []).append(float(ns))

    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["case", "n", "d", "classes", "workers", "go_ns", "numpy_ns",
                     "refit_ns", "numpy_agree", "refit_agree", "accuracy"])
    paths = sorted(directory.glob("*.bin"))
    if not paths or len(paths) != len(samples):
        raise ValueError("incomplete exports")
    for path in paths:
        with path.open("rb") as f:
            n, d = map(int, np.fromfile(f, "<i8", 2))
            x = np.fromfile(f, "<f8", n*d).reshape(n, d)
            y, pred = np.fromfile(f, "<i8").reshape(2, n)
        times = samples[path.stem]
        if len(times) != 5:
            raise ValueError("incomplete timings")
        labels, ns = timed(lambda: downdate(x, y), 5)
        np.testing.assert_array_equal(pred, labels)
        refit_ns = agree = ""
        if path.stem in ("tiny", "small", "medium", "tall", "wide", "odd"):
            refit, refit_ns = timed(lambda: cross_val_predict(
                GaussianNB(), x, y, cv=LeaveOneOut(), n_jobs=args.workers), 3)
            np.testing.assert_array_equal(pred, refit)
            agree = np.mean(pred == refit)
        writer.writerow([path.stem, n, d, len(np.unique(y)), args.workers, median(times),
                         ns, refit_ns, np.mean(pred == labels), agree, np.mean(pred == y)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp, threadpool_limits(limits=args.workers):
        compare(args, Path(tmp))
