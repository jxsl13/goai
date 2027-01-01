"""Measure unregularized logistic regression and held-out probabilities."""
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
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

SHAPES = {"tiny": (64, 3, 2, 1), "binary": (4096, 24, 2, 2048), "three": (4000, 20, 3, 1024),
          "odd": (1027, 17, 4, 513), "many": (2048, 12, 8, 1024), "wide": (2048, 64, 3, 2048),
          "large": (10000, 32, 5, 4096)}
SPARSE = {"sparse2": (8192, 128, 2, 1024), "sparse3": (4096, 96, 3, 1024),
          "sparse5": (4096, 64, 5, 1024), "mixed": (2048, 65, 3, 1024)}


LOCAL = {"binaryLocal": (8192, 256, 2, 1024), "wideLocal": (12288, 512, 2, 1024),
         "threeLocal": (6144, 128, 3, 1024), "fiveLocal": (5120, 96, 5, 1024),
         "blocks": (4096, 128, 4, 512), "sparse2": SPARSE["sparse2"],
         "sparse3": SPARSE["sparse3"], "mixed": SPARSE["mixed"], "wide": SHAPES["wide"]}


def measure(run, rounds):
    result = run()
    samples = []
    for _ in range(rounds):
        start = perf_counter_ns()
        value = run()
        samples.append(perf_counter_ns() - start)
        del value
    return result, median(samples)


def probabilities(x, w, b):
    logits = x @ w + b
    logits -= logits.max(axis=1, keepdims=True)
    np.exp(logits, out=logits)
    logits /= logits.sum(axis=1, keepdims=True)
    return logits


def compare(args, directory):
    suite = "SoftmaxCSR" if args.csr else "SoftmaxWorkload"
    env = dict(os.environ, GOAI_SOFTMAX_DIR=str(directory), GOMAXPROCS=str(args.workers))
    subprocess.run([args.binary, f"-test.run=^TestExport{suite}$"],
                   env=env, stdout=subprocess.DEVNULL, check=True)
    raw = subprocess.check_output(
        [args.binary, "-test.run=^$", f"-test.bench=^Benchmark{suite}$",
         "-test.benchtime=100ms", f"-test.count={args.rounds}"], text=True, env=env)
    times = {}
    pattern = rf"^Benchmark{suite}/(\w+)/(\w+)(?:-\d+)?\s+\d+\s+([\d.]+) ns/op"
    for case, op, ns in re.findall(pattern, raw, re.M):
        times.setdefault((case, op), []).append(float(ns))

    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["case", "operation", "workers", "go_ns", "lbfgs_ns", "newton_cholesky_ns",
                     "numpy_ns", "max_sklearn_error", "max_numpy_error", "max_gradient",
                     "csr_lbfgs_ns", "csr_newton_cholesky_ns"])
    for name, (n, d, k, q) in (LOCAL if args.csr else SHAPES | SPARSE).items():
        data = np.fromfile(directory / (name + ".bin"), "<f8")
        x, query, w, b, pred = np.split(data, np.cumsum([n*d, q*d, d*k, k]))
        x, query, w, pred = x.reshape(n, d), query.reshape(q, d), w.reshape(d, k), pred.reshape(q, k)
        y = np.arange(n) % k
        residual = probabilities(x, w, b)
        residual[np.arange(n), y] -= 1
        gradient = max(np.abs(x.T @ residual).max(), np.abs(residual.sum(axis=0)).max()) / n
        if not gradient < 1e-7:
            raise ValueError(f"{name} gradient {gradient}")
        direct, direct_ns = measure(lambda: probabilities(query, w, b), args.rounds)
        np.testing.assert_allclose(pred, direct, atol=1e-12, rtol=0)
        np.testing.assert_allclose(pred.sum(axis=1), 1, atol=1e-12, rtol=0)
        fit_times, pred_times, errors = [], [], []
        # Include prepacked CSR as a separate reference. Its conversion
        # cost is excluded on both sides when --csr is selected.
        inputs = [(x, query)]
        if args.csr or name in SPARSE:
            inputs.append((csr_matrix(x), csr_matrix(query)))
        for train, test in inputs:
            for solver in ("lbfgs", "newton-cholesky"):
                def fit():
                    return LogisticRegression(C=np.inf, solver=solver, tol=1e-10, max_iter=100).fit(train, y)

                model, fit_ns = measure(fit, args.rounds)
                output, pred_ns = measure(lambda: model.predict_proba(test), args.rounds)
                np.testing.assert_allclose(output, pred, rtol=0, atol=1e-5)
                errors.append(np.max(np.abs(output - pred)))
                fit_times.append(fit_ns)
                pred_times.append(pred_ns)
        for op, refs, numpy_ns in [("fit", fit_times, ""), ("proba", pred_times, direct_ns)]:
            samples = times[name, op]
            if len(samples) != args.rounds:
                raise ValueError(f"missing samples for {name} {op}")
            writer.writerow([name, op, args.workers, median(samples), *refs[:2], numpy_ns, max(errors),
                             np.max(np.abs(direct - pred)), gradient, *(refs[2:] or ["", ""])])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--csr", action="store_true", help="use compressed sparse rows and local fixtures")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp, threadpool_limits(limits=args.workers):
        compare(args, Path(tmp))
