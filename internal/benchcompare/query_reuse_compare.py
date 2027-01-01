"""Measure fitted estimators on repeated, distinct and small query batches."""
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
from sklearn.ensemble import GradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.mixture import GaussianMixture
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits


def predictors(x, y, z, jobs):
    forest = dict(n_estimators=48, max_depth=8, random_state=17, n_jobs=jobs)
    return {
        "knn": KNeighborsClassifier(n_jobs=jobs).fit(x, y).predict,
        "knnReg": KNeighborsRegressor(weights="distance", n_jobs=jobs).fit(x, z).predict,
        "svc": SVC(gamma=1/x.shape[1]).fit(x, y).decision_function,
        "forest": RandomForestClassifier(**forest).fit(x, y).predict,
        "forestReg": RandomForestRegressor(**forest, max_features=x.shape[1]//3).fit(x, z).predict,
        "gmm": GaussianMixture(n_components=4, covariance_type="diag", max_iter=5,
                               random_state=17).fit(x).score_samples,
        "boost": GradientBoostingRegressor(n_estimators=48, max_depth=3,
                                            random_state=17).fit(x, z).predict,
        "nb": GaussianNB().fit(x, (x[:, 0]*8).astype(int)).predict,
    }


def timed(call):
    value = call()
    samples = []
    for _ in range(5):
        start = perf_counter_ns()
        value = call()
        samples.append(perf_counter_ns()-start)
    return value, median(samples)


def grouped(predict, query):
    unique, ids = np.unique(query, axis=0, return_inverse=True)
    return predict(unique)[ids.reshape(-1)]


def compare(args, directory):
    env = dict(os.environ, GOAI_QUERY_DIR=str(directory), GOMAXPROCS=str(args.workers))
    subprocess.run([args.binary, "-test.run=^TestExportQueryReuse$"], env=env,
                   stdout=subprocess.DEVNULL, check=True)
    raw = subprocess.check_output(
        [args.binary, "-test.run=^$", "-test.bench=^BenchmarkQueryReuse$",
         "-test.benchtime=100ms", "-test.count=5"], text=True, env=env)
    samples = {}
    pattern = r"^BenchmarkQueryReuse/(\w+)/(\w+)(?:-\d+)?\s+\d+\s+([\d.]+) ns/op"
    for name, kind, ns in re.findall(pattern, raw, re.M):
        samples.setdefault((name, kind), []).append(float(ns))

    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["case", "operation", "rows", "features", "unique", "workers",
                     "go_ns", "sklearn_ns", "grouped_ns", "mean_abs_difference"])
    paths = sorted(directory.glob("*.bin"))
    if not paths or 8*len(paths) != len(samples):
        raise ValueError("incomplete exports")
    for path in paths:
        with path.open("rb") as f:
            n, d, q, distinct = map(int, np.fromfile(f, "<i8", 4))
            x = np.fromfile(f, "<f8", n*d).reshape(n, d)
            y = np.fromfile(f, "<i8", n)
            z = np.fromfile(f, "<f8", n)
            query = np.fromfile(f, "<f8", q*d).reshape(q, d)
            models = predictors(x, y, z, args.workers)
            for op, predict in models.items():
                values = np.fromfile(f, "<f8", q)
                times = samples[path.stem, op]
                if len(times) != 5 or not np.isfinite(values).all():
                    raise ValueError("invalid results")
                direct, sk_ns = timed(lambda: predict(query))
                packed, grouped_ns = timed(lambda: grouped(predict, query))
                np.testing.assert_allclose(direct, packed, rtol=1e-10, atol=1e-10)
                if op in ("knn", "knnReg", "nb"):
                    np.testing.assert_allclose(values, direct, rtol=1e-9, atol=1e-9)
                writer.writerow([path.stem, op, q, d, distinct, args.workers, median(times),
                                 sk_ns, grouped_ns, np.mean(np.abs(values-direct))])
            if f.read(1):
                raise ValueError("unexpected data")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp, threadpool_limits(limits=args.workers):
        compare(args, Path(tmp))
