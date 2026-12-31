"""Generate held-out continuous SVC queries for latency measurements."""
import argparse
import csv
import json
from statistics import median
from time import perf_counter_ns
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

from bench_svc_working_sets import arrays, fit_sklearn, quality


def fixtures():
    rng = np.random.default_rng(1284)
    cases = []
    for name, n, d, kernel in [
        ("small", 128, 16, "rbf"), ("continuous", 512, 64, "rbf"),
        ("linear", 1024, 128, "linear"), ("poly", 513, 127, "poly"),
        ("medium", 1024, 256, "rbf"), ("image", 513, 784, "rbf"),
        ("wide", 1024, 1024, "rbf")]:
        x = rng.normal(size=(n+128, d))
        y = np.where(x[:, 0] + .5*x[:, 1] + rng.normal(size=len(x)) > 0, 1, -1)
        cases.append(dict(Name=name, Kernel=kernel, C=.01 if kernel == "linear" else 1.,
                          Gamma=1./d, X=x[:n].tolist(), Y=y[:n].tolist(),
                          Query=x[n:].tolist(), QueryY=y[n:].tolist()))
    return cases


def measure(run):
    times = []
    value = run()
    for _ in range(7):
        start = perf_counter_ns()
        value = run()
        times.append(perf_counter_ns() - start)
    return value, median(times)


def compare(cases, reports):
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["case", "queries", "go_supports", "sklearn_supports",
                     "sklearn_ns", "numpy_ns", "scipy_numpy_ns", "direct_max_error",
                     "sklearn_max_error", "sklearn_label_mismatches", "kkt_gap"])
    for case in cases:
        name, kernel, gamma = case["Name"], case["Kernel"], case["Gamma"]
        x, y, query, _ = arrays(case)
        model = fit_sklearn(case, x, y)
        report = json.loads((reports / (name + ".json")).read_text())
        metrics = quality(case, report)
        if metrics["kkt_gap"] > .001001 or metrics["dual_balance"] > 1e-8 or model.fit_status_:
            raise ValueError(f"{name} convergence: {metrics}")
        alpha = np.asarray(report["Alpha"])
        sv = x[alpha > 0]
        weights = (alpha*y)[alpha > 0]
        bias = report["Intercept"]
        norms = (sv*sv).sum(axis=1)
        primal = weights @ sv if kernel == "linear" else None
        for n in (1, 4, 16, 128):
            q = query[:n]
            expected = np.asarray(report["HeldOut"][:n])

            def direct():
                if kernel == "linear":
                    return q @ primal + bias
                product = q @ sv.T
                if kernel == "poly":
                    values = (gamma * product) ** 3
                else:
                    sq = (q*q).sum(axis=1)[:, None] + norms - 2*product
                    values = np.exp(-gamma*sq)
                return values @ weights + bias

            def distances():
                return np.exp(-gamma*cdist(q, sv, "sqeuclidean")) @ weights + bias

            scores, sk_ns = measure(lambda: model.decision_function(q))
            result, np_ns = measure(direct)
            scipy_ns = ""
            checks = [result]
            if kernel == "rbf":
                result, scipy_ns = measure(distances)
                checks.append(result)
            for values in checks:
                np.testing.assert_allclose(values, expected, rtol=1e-10, atol=1e-10)
            error = max(np.max(np.abs(values - expected)) for values in checks)
            writer.writerow([name, n, len(sv), len(model.support_), sk_ns, np_ns,
                             scipy_ns, error, np.max(np.abs(scores-expected)),
                             np.sum((scores >= 0) != (expected >= 0)), metrics["kkt_gap"]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path)
    parser.add_argument("--reports", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.reports is None:
        args.cases.write_text(json.dumps(fixtures()))
    else:
        with threadpool_limits(limits=args.workers):
            compare(json.loads(args.cases.read_text()), args.reports)
