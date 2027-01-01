"""Measure dense and CSR binary SVC with identical inputs and parameters."""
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
from sklearn.metrics.pairwise import pairwise_kernels
from sklearn.svm import SVC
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
    env = dict(os.environ, GOAI_SPARSE_SVC=str(directory), GOMAXPROCS=str(args.workers))
    subprocess.run([args.binary, "-test.run=^TestExportCSRSVC$"], env=env,
                   stdout=subprocess.DEVNULL, check=True)
    raw = subprocess.check_output(
        [args.binary, "-test.run=^$", "-test.bench=^Benchmark(Sparse|CSR)SVC$",
         "-test.benchtime=100ms", f"-test.count={args.rounds}"], text=True, env=env)
    times = {}
    pattern = r"^Benchmark(Sparse|CSR)SVC/(\w+)/(\w+)(?:-\d+)?\s+\d+\s+([\d.]+) ns/op"
    for suite, case, op, ns in re.findall(pattern, raw, re.M):
        times.setdefault((suite, case, op), []).append(float(ns))

    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["case", "format", "workers", "operation", "go_ns", "sklearn_ns",
                     "go_steps", "go_supports", "sklearn_supports", "go_accuracy",
                     "sklearn_accuracy", "different_labels", "max_score_gap", "expansion_error"])
    paths = sorted(directory.glob("*.bin"))
    if not paths or len(paths)*6 != len(times):
        raise ValueError("fixture and benchmark names must match")
    for path in paths:
        name = path.stem
        with path.open("rb") as f:
            n, d, kernel_id, q, steps, count = map(int, np.fromfile(f, "<i8", 6))
            x = np.fromfile(f, "<f8", n*d).reshape(n, d)
            query = np.fromfile(f, "<f8", q*d).reshape(q, d)
            sv = np.fromfile(f, "<f8", count*d).reshape(count, d)
            y = np.fromfile(f, "<f8", n)
            target = np.fromfile(f, "<f8", q)
            gamma, bias = np.fromfile(f, "<f8", 2)
            dual = np.fromfile(f, "<f8", count)
            scores = np.fromfile(f, "<f8", q)
            pred = np.fromfile(f, "<f8", q)
        kernel = ("linear", "rbf", "poly")[kernel_id]
        gram = pairwise_kernels(query, sv, metric=kernel, filter_params=True,
                                gamma=gamma, coef0=.5, degree=2)
        direct = gram @ dual + bias
        np.testing.assert_allclose(scores, direct, atol=1e-10, rtol=1e-10)
        np.testing.assert_array_equal(pred, np.where(scores >= 0, 1, -1))
        for suite, train, test in (("Sparse", x, query), ("CSR", csr_matrix(x), csr_matrix(query))):
            def fit():
                return SVC(kernel=kernel, gamma=gamma, degree=2, coef0=.5,
                           C=1, tol=1e-3).fit(train, y)

            model, fit_ns = measure(fit, args.rounds)
            margin, score_ns = measure(lambda: model.decision_function(test), args.rounds)
            labels, label_ns = measure(lambda: model.predict(test), args.rounds)
            for op, ns in (("fit", fit_ns), ("scores", score_ns), ("labels", label_ns)):
                samples = times[suite, name, op]
                if len(samples) != args.rounds:
                    raise ValueError(f"missing timings for {name}")
                writer.writerow([name, "dense" if suite == "Sparse" else "csr", args.workers,
                                 op, median(samples), ns, steps, count, len(model.support_),
                                 np.mean(pred == target), np.mean(labels == target),
                                 np.count_nonzero(pred != labels), np.max(abs(margin - scores)),
                                 np.max(abs(direct - scores))])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp, threadpool_limits(limits=args.workers):
        compare(args, Path(tmp))
