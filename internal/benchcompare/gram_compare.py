"""Measure dense PCA and OLS fits on the same exported float64 inputs."""
import argparse
import csv
import os
from pathlib import Path
import re
from statistics import median
import subprocess
import sys
import tempfile

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from threadpoolctl import threadpool_limits

from ols_compare import measure, normal_equations


def covariance(x, k):
    mean = x.mean(axis=0)
    centered = x - mean
    val, vec = np.linalg.eigh((centered.T @ centered) / (len(x) - 1))
    return mean, val[:-k-1:-1], vec[:, :-k-1:-1].T


def compare(args, directory):
    env = dict(os.environ, GOAI_GRAM_DIR=str(directory), GOMAXPROCS=str(args.workers))
    subprocess.run([args.binary, "-test.run=^TestExportGramFit$"],
                   env=env, stdout=subprocess.DEVNULL, check=True)
    raw = subprocess.check_output(
        [args.binary, "-test.run=^$", "-test.bench=^BenchmarkGramFit$",
         "-test.benchtime=100ms", f"-test.count={args.rounds}"], text=True, env=env)
    times = {}
    pattern = r"^BenchmarkGramFit/(\w+)/(\w+)(?:-\d+)?\s+\d+\s+([\d.]+) ns/op"
    for case, op, ns in re.findall(pattern, raw, re.M):
        times.setdefault((case, op), []).append(float(ns))

    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["case", "operation", "n", "d", "k", "workers", "go_ns",
                     "sklearn_ns", "numpy_ns", "auto_ns", "auto_solver",
                     "max_abs_error", "min_abs_cosine", "auto_max_rel_variance_error"])
    paths = sorted(directory.glob("*.bin"))
    if not paths or len(paths)*2 != len(times):
        raise ValueError("incomplete benchmark exports")
    for path in paths:
        with path.open("rb") as f:
            n, d, k = map(int, np.fromfile(f, "<i8", 3))
            x = np.fromfile(f, "<f8", n*d).reshape(n, d)
            y = np.fromfile(f, "<f8", n)
            beta = np.fromfile(f, "<f8", d+1)
            mean = np.fromfile(f, "<f8", d)
            val = np.fromfile(f, "<f8", k)
            vec = np.fromfile(f, "<f8").reshape(k, d)
        for op in ("ols", "pca"):
            runs = times[path.stem, op]
            if len(runs) != args.rounds:
                raise ValueError(f"incomplete {path.stem}/{op} benchmark")
            auto_ns = solver = cosine = auto_err = ""
            if op == "ols":
                model, sk_ns = measure(lambda: LinearRegression().fit(x, y), args.rounds)
                control, np_ns = measure(lambda: normal_equations(x, y), args.rounds)
                actual = beta
                refs = [np.r_[model.coef_, model.intercept_], control]
            else:
                model, sk_ns = measure(lambda: PCA(k, svd_solver="full").fit(x), args.rounds)
                auto, auto_ns = measure(lambda: PCA(k, random_state=0).fit(x), args.rounds)
                solver = auto._fit_svd_solver
                auto_err = np.max(np.abs(auto.explained_variance_ / val - 1))
                (mu, eigen, vectors), np_ns = measure(lambda: covariance(x, k), args.rounds)
                actual = np.r_[mean, val]
                refs = [np.r_[model.mean_, model.explained_variance_], np.r_[mu, eigen]]
                np.testing.assert_allclose(vec @ vec.T, np.eye(k), atol=1e-9, rtol=0)
                cosine = min(np.min(np.abs(np.sum(vec * v, axis=1)))
                             for v in (model.components_, vectors))
                np.testing.assert_allclose(cosine, 1, atol=1e-9, rtol=0)
            for ref in refs:
                np.testing.assert_allclose(actual, ref, rtol=1e-9, atol=1e-9)
            error = max(np.max(np.abs(actual - ref)) for ref in refs)
            writer.writerow([path.stem, op, n, d, k if op == "pca" else "", args.workers,
                             median(runs), sk_ns, np_ns, auto_ns, solver, error, cosine, auto_err])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp, threadpool_limits(limits=args.workers):
        compare(args, Path(tmp))
