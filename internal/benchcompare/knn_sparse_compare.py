"""Measure fit and prediction on identical preconverted CSR inputs."""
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
from sklearn.neighbors import KNeighborsClassifier
from threadpoolctl import threadpool_limits


def measure(run, rounds):
    result = run()
    times = []
    for _ in range(rounds):
        start = perf_counter_ns()
        value = run()
        times.append(perf_counter_ns() - start)
        del value
    return result, median(times)


def compare(args, directory):
    env = dict(os.environ, GOAI_KNN_SPARSE=str(directory), GOMAXPROCS=str(args.workers))
    subprocess.run([args.binary, "-test.run=^TestExportCSRNeighbors$"],
                   env=env, stdout=subprocess.DEVNULL, check=True)
    raw = subprocess.check_output(
        [args.binary, "-test.run=^$", "-test.bench=^BenchmarkCSRNeighbors$",
         "-test.benchtime=100ms", f"-test.count={args.rounds}"], text=True, env=env)
    times = {}
    pattern = r"^BenchmarkCSRNeighbors/(\w+)/(\w+)(?:-\d+)?\s+\d+\s+([\d.]+) ns/op"
    for case, op, ns in re.findall(pattern, raw, re.M):
        times.setdefault((case, op), []).append(float(ns))

    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["case", "n", "d", "k", "queries", "workers", "go_fit_ns",
                     "sklearn_fit_ns", "go_predict_ns", "sklearn_predict_ns"])
    paths = sorted(directory.glob("*.bin"))
    if not paths or len(paths)*2 != len(times):
        raise ValueError("fixture and benchmark names must match")
    for path in paths:
        name = path.stem
        with path.open("rb") as f:
            n, d, k, queries, metric = map(int, np.fromfile(f, "<i8", 5))
            train = csr_matrix(np.fromfile(f, "<f8", n*d).reshape(n, d))
            query = csr_matrix(np.fromfile(f, "<f8", queries*d).reshape(queries, d))
            labels = np.fromfile(f, "<i8", n)
            expected = np.fromfile(f, "<i8", queries)

        def fit():
            return KNeighborsClassifier(k, algorithm="brute", n_jobs=args.workers,
                                        metric=("euclidean", "manhattan")[metric]).fit(train, labels)

        model, fit_ns = measure(fit, args.rounds)
        predicted, predict_ns = measure(lambda: model.predict(query), args.rounds)
        np.testing.assert_array_equal(predicted, expected, err_msg=name)
        if any(len(times[name, op]) != args.rounds for op in ("fit", "predict")):
            raise ValueError(f"missing timings for {name}")
        writer.writerow([name, n, d, k, queries, args.workers, median(times[name, "fit"]),
                         fit_ns, median(times[name, "predict"]), predict_ns])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp, threadpool_limits(limits=args.workers):
        compare(args, Path(tmp))
