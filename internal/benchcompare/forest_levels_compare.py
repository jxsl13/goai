"""Measure fitted forests on the same held-out observations and report quality."""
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
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, r2_score
from threadpoolctl import threadpool_limits


def measure(model, query, jobs):
    model.set_params(n_jobs=jobs)
    value = model.predict(query)
    samples = []
    for _ in range(7):
        start = perf_counter_ns()
        value = model.predict(query)
        samples.append(perf_counter_ns()-start)
    return value, median(samples)


def compare(args, directory):
    env = dict(os.environ, GOAI_FOREST_BATCH=str(directory), GOMAXPROCS=str(args.workers))
    subprocess.run([args.binary, "-test.run=^TestExportForestBatch$"], env=env,
                   stdout=subprocess.DEVNULL, check=True)
    raw = subprocess.check_output(
        [args.binary, "-test.run=^$", "-test.bench=^BenchmarkForestBatch$",
         "-test.benchtime=100ms", "-test.count=5"], text=True, env=env)
    samples = {}
    pattern = r"^BenchmarkForestBatch/(\w+)/(\w+)(?:-\d+)?\s+\d+\s+([\d.]+) ns/op"
    for name, kind, ns in re.findall(pattern, raw, re.M):
        samples.setdefault((name, kind), []).append(float(ns))

    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["case", "kind", "trees", "depth", "classes", "workers", "go_ns",
                     "sklearn_1_ns", "sklearn_matched_ns", "go_quality", "sklearn_quality"])
    paths = sorted(directory.glob("*.bin"))
    if not paths or 2*len(paths) != len(samples):
        raise ValueError("incomplete exports")
    for path in paths:
        with path.open("rb") as f:
            trees, depth, classes = map(int, np.fromfile(f, "<i8", 3))
            x = np.fromfile(f, "<f8", 2048*16).reshape(2048, 16)
            labels = np.fromfile(f, "<i8", 2048)
            cls = np.fromfile(f, "<i8", 1024)
            y = np.fromfile(f, "<f8", 2048)
            reg = np.fromfile(f, "<f8").reshape(1024)
        for kind, estimator, target, actual, score in (
                ("cls", RandomForestClassifier, labels, cls, accuracy_score),
                ("reg", RandomForestRegressor, y, reg, r2_score)):
            times = samples[path.stem, kind]
            if len(times) != 5:
                raise ValueError("incomplete timings")
            model = estimator(n_estimators=trees, max_depth=None if depth < 0 else depth,
                              max_features=4 if kind == "cls" else 5, random_state=17)
            model.fit(x[:1024], target[:1024])
            single, ns = measure(model, x[1024:], 1)
            matched = ns
            if args.workers != 1:
                result, matched = measure(model, x[1024:], args.workers)
                np.testing.assert_allclose(single, result, atol=1e-12, rtol=1e-12)
            writer.writerow([path.stem, kind, trees, depth, classes, args.workers,
                             median(times), ns, matched, score(target[1024:], actual),
                             score(target[1024:], single)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp, threadpool_limits(limits=args.workers):
        compare(args, Path(tmp))
