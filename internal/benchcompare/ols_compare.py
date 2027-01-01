"""Measure OLS fit and held-out prediction on exported Go fixtures."""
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
from sklearn.linear_model import LinearRegression
from threadpoolctl import threadpool_limits

SHAPES = {"flags": (4096, 64, 512), "oddflags": (8193, 127, 512),
          "denseflags": (4096, 256, 512), "sparseflags": (8192, 192, 512),
          "wideflags": (2048, 384, 512), "gaussian": (2048, 384, 512),
          "tiny": (32, 3, 1), "small": (256, 16, 128), "odd": (1027, 33, 513),
          "medium": (4096, 64, 2048), "tall": (20000, 100, 4096), "wide": (1024, 256, 256),
          "sparse": (8192, 128, 2048), "rare": (4096, 256, 1024)}


def measure(run, rounds):
    result = run()
    samples = []
    for _ in range(rounds):
        start = perf_counter_ns()
        value = run()
        samples.append(perf_counter_ns() - start)
        del value
    return result, median(samples)


def normal_equations(x, y):
    n, d = x.shape
    gram = np.empty((d + 1, d + 1))
    gram[:d, :d] = x.T @ x
    gram[:d, d] = gram[d, :d] = x.sum(axis=0)
    gram[d, d] = n
    rhs = np.empty(d + 1)
    rhs[:d] = x.T @ y
    rhs[d] = y.sum()
    return np.linalg.solve(gram, rhs)


def compare(args, directory):
    env = dict(os.environ, GOAI_OLS_DIR=str(directory), GOMAXPROCS=str(args.workers))
    subprocess.run([args.binary, "-test.run=^TestExportOLS$"],
                   env=env, stdout=subprocess.DEVNULL, check=True)
    raw = subprocess.check_output(
        [args.binary, "-test.run=^$", "-test.bench=^BenchmarkOLSWorkload$",
         "-test.benchtime=100ms", f"-test.count={args.rounds}"], text=True, env=env)
    times = {}
    pattern = r"^BenchmarkOLSWorkload/(\w+)/(\w+)(?:-\d+)?\s+\d+\s+([\d.]+) ns/op"
    for case, op, ns in re.findall(pattern, raw, re.M):
        times.setdefault((case, op), []).append(float(ns))

    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["case", "operation", "workers", "go_ns", "sklearn_ns", "numpy_ns",
                     "sklearn_csr_ns", "max_abs_error"])
    for name, (n, d, q) in SHAPES.items():
        data = np.fromfile(directory / (name + ".bin"), "<f8")
        x, y, query, beta, pred = np.split(data, [n*d, n*d+n, n*d+n+q*d, n*d+n+q*d+d+1])
        x, query = x.reshape(n, d), query.reshape(q, d)
        model, fit = measure(lambda: LinearRegression().fit(x, y), args.rounds)
        prediction, predict = measure(lambda: model.predict(query), args.rounds)
        coeffs, fit_np = measure(lambda: normal_equations(x, y), args.rounds)
        output, predict_np = measure(lambda: query @ coeffs[:-1] + coeffs[-1], args.rounds)
        fit_refs = [np.r_[model.coef_, model.intercept_], coeffs]
        predict_refs = [prediction, output]
        fit_csr = predict_csr = ""
        if name in ("sparse", "rare", "sparseflags"):
            features, heldout = csr_matrix(x), csr_matrix(query)
            sparse, fit_csr = measure(lambda: LinearRegression(tol=1e-12).fit(features, y), args.rounds)
            sparse_out, predict_csr = measure(lambda: sparse.predict(heldout), args.rounds)
            fit_refs.append(np.r_[sparse.coef_, sparse.intercept_])
            predict_refs.append(sparse_out)
        for op, actual, refs, sk, np_ns, csr in [
                ("fit", beta, fit_refs, fit, fit_np, fit_csr),
                ("predict", pred, predict_refs, predict, predict_np, predict_csr)]:
            samples = times[name, op]
            if len(samples) != args.rounds:
                raise ValueError(f"missing samples for {name} {op}")
            for ref in refs:
                np.testing.assert_allclose(actual, ref, rtol=1e-8, atol=1e-8)
            writer.writerow([name, op, args.workers, median(samples), sk, np_ns, csr,
                             max(np.max(np.abs(actual - ref)) for ref in refs)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp, threadpool_limits(limits=args.workers):
        compare(args, Path(tmp))
