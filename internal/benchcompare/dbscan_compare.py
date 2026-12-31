"""Measure DBSCAN fit on exported float64 fixtures."""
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
from sklearn.cluster import DBSCAN
from threadpoolctl import threadpool_limits


def measure(run, rounds):
    result = run()
    samples = []
    for _ in range(rounds):
        start = perf_counter_ns()
        value = run()
        samples.append(perf_counter_ns() - start)
        del value
    return result, median(samples)


def compare(args, directory):
    env = dict(os.environ, GOAI_DBSCAN_DIR=str(directory), GOMAXPROCS=str(args.workers))
    subprocess.run([args.binary, "-test.run=^TestExportDBSCANWorkload$"],
                   env=env, stdout=subprocess.DEVNULL, check=True)
    raw = subprocess.check_output(
        [args.binary, "-test.run=^$", "-test.bench=^BenchmarkDBSCANWorkload$",
         "-test.benchtime=100ms", f"-test.count={args.rounds}"], text=True, env=env)
    times = {}
    pattern = r"^BenchmarkDBSCANWorkload/(\w+)(?:-\d+)?\s+\d+\s+([\d.]+) ns/op"
    for case, ns in re.findall(pattern, raw, re.M):
        times.setdefault(case, []).append(float(ns))

    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["case", "workers", "algorithm", "go_ns", "sklearn_ns", "core", "noise"])
    paths = sorted(directory.glob("*.bin"))
    if not paths or {p.stem for p in paths} != set(times):
        raise ValueError("fixture and benchmark names must match")
    for path in paths:
        name = path.stem
        data = np.fromfile(path, "<f8")
        n, d, eps, minimum, metric = data[:5]
        n, d = int(n), int(d)
        x, labels, core = np.split(data[5:], [n*d, n*d+n])
        x = x.reshape(n, d)
        if len(times[name]) != args.rounds:
            raise ValueError(f"missing samples for {name}")
        for algorithm in ("auto", "ball_tree", "kd_tree", "brute"):
            def fit():
                return DBSCAN(eps=eps, min_samples=int(minimum), algorithm=algorithm,
                              metric=("euclidean", "manhattan")[int(metric)],
                              n_jobs=args.workers).fit(x)

            model, ns = measure(fit, args.rounds)
            np.testing.assert_array_equal(labels, model.labels_)
            np.testing.assert_array_equal(np.flatnonzero(core), model.core_sample_indices_)
            writer.writerow([name, args.workers, algorithm, median(times[name]), ns,
                             int(core.sum()), int((labels == -1).sum())])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp, threadpool_limits(limits=args.workers):
        compare(args, Path(tmp))
