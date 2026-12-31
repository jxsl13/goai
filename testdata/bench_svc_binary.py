"""Generate binary SVC fixtures and time identical data in scikit-learn."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter_ns

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

from bench_svc_working_sets import arrays, fit_sklearn, quality


def fixtures():
    cases = []

    def add(name, kernel, x, y, n, c):
        gamma = 1 / (x.shape[1] * x[:n].var())
        cases.append(dict(Name=name, Kernel=kernel, C=c, Gamma=gamma,
                          X=x[:n].tolist(), Y=y[:n].tolist(),
                          Query=x[n:].tolist(), QueryY=y[n:].tolist()))

    digits = load_digits()
    x = (digits.data >= 8).astype(np.uint8)
    y = np.where(digits.target % 2, 1, -1)
    train, test = train_test_split(np.arange(len(y)), test_size=256,
                                   random_state=47, stratify=y)
    order = np.concatenate((train, test))
    for kernel in ("rbf", "poly", "linear"):
        add("digits_" + kernel, kernel, x[order], y[order], len(train), 1.0 if kernel != "linear" else .1)
    rng = np.random.default_rng(1284)
    for name, n, d, p in [("tail", 513, 127, .5), ("dense", 1024, 256, .5),
                          ("sparse", 1024, 512, .04), ("wide", 512, 1024, .25)]:
        x = (rng.random((n + 129, d)) < p).astype(np.uint8)
        y = np.where(x[:, :16].sum(axis=1) + rng.normal(size=len(x)) > 16*p, 1, -1)
        add(name, "rbf", x, y, n, 1.)
        if name == "dense":
            add("mixed", "rbf", np.vstack((x[:n], x[n:] * .75)), y, n, 1.)
    x = rng.normal(size=(640, 64))
    add("continuous", "rbf", x, np.where(x[:, 0] > 0, 1, -1), 512, 1.)
    return cases


def measure(fn):
    result = fn()
    samples = []
    for _ in range(5):
        start = perf_counter_ns()
        result = fn()
        samples.append(perf_counter_ns() - start)
    return result, median(samples)


def compare(cases, reports):
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["case", "n", "d", "queries", "fit_ns", "scores_ns", "predict_ns",
                     "go_sv", "sklearn_sv", "go_steps", "kkt_gap", "balance",
                     "go_accuracy", "sklearn_accuracy", "agreement", "max_score_diff"])
    for case in cases:
        name = case["Name"]
        x, y, q, yq = arrays(case)
        model, fit_ns = measure(lambda: fit_sklearn(case, x, y))
        scores, scores_ns = measure(lambda: model.decision_function(q))
        labels, predict_ns = measure(lambda: model.predict(q))
        report = json.loads((reports / (name + ".json")).read_text())
        metrics = quality(case, report)
        if model.fit_status_ or metrics["kkt_gap"] > .001001 or metrics["dual_balance"] > 1e-8:
            raise ValueError(f"{name} did not converge: {metrics}")
        held = np.asarray(report["HeldOut"])
        writer.writerow([name, *x.shape, len(q), fit_ns, scores_ns, predict_ns,
                         metrics["supports"], len(model.support_), metrics["steps"],
                         metrics["kkt_gap"], metrics["dual_balance"], metrics["held_accuracy"],
                         np.mean(labels == yq), np.mean((held >= 0) == (labels > 0)),
                         np.max(np.abs(held - scores))])


def packed_scores(cases, reports, workers):
    import faiss

    faiss.omp_set_num_threads(workers)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["case", "workers", "faiss_numpy_ns", "numpy_ns", "max_error"])
    for case in cases:
        x, y, q, _ = arrays(case)
        if not (np.all((x == 0) | (x == 1)) and np.all((q == 0) | (q == 1))):
            continue
        name, kernel, gamma = case["Name"], case["Kernel"], case["Gamma"]
        report = json.loads((reports / (name + ".json")).read_text())
        a = np.asarray(report["Alpha"])
        sv, dual = x[a > 0], (a * y)[a > 0]
        bias = report["Intercept"]
        expected = np.asarray(report["HeldOut"])
        packed = np.packbits(sv != 0, axis=1)
        pop = sv.sum(axis=1, dtype=np.int32)
        table = np.arange(x.shape[1] + 1, dtype=np.float64)
        if kernel == "poly":
            table = (gamma * table) ** 3
        elif kernel == "rbf":
            table = np.exp(-gamma * table)

        def hamming():
            queries = np.packbits(q != 0, axis=1)
            dist = np.empty((len(q), len(sv)), dtype=np.int32)
            faiss.hammings(faiss.swig_ptr(queries), faiss.swig_ptr(packed),
                           len(q), len(sv), packed.shape[1], faiss.swig_ptr(dist))
            if kernel != "rbf":
                dist = (q.sum(axis=1, dtype=np.int32)[:, None] + pop - dist) // 2
            return table[dist] @ dual + bias

        primal = dual @ sv if kernel == "linear" else None

        def dense():
            if kernel == "linear":
                return q @ primal + bias
            indices = q @ sv.T
            if kernel == "rbf":
                indices = q.sum(axis=1)[:, None] + pop - 2 * indices
            return table[indices.astype(np.int32)] @ dual + bias

        errors, times = [], []
        for run in (hamming, dense):
            values, ns = measure(run)
            np.testing.assert_allclose(values, expected, atol=1e-10, rtol=1e-10)
            np.testing.assert_array_equal(values >= 0, expected >= 0)
            errors.append(np.max(np.abs(values - expected)))
            times.append(ns)
        writer.writerow([name, workers, *times, max(errors)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path)
    parser.add_argument("--reports", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--packed", action="store_true",
                        help="compare decision scores with FAISS and NumPy using GoAI parameters")
    args = parser.parse_args()
    if args.reports is None:
        args.cases.write_text(json.dumps(fixtures()))
    else:
        with threadpool_limits(limits=args.workers):
            cases = json.loads(args.cases.read_text())
            if args.packed:
                packed_scores(cases, args.reports, args.workers)
            else:
                compare(cases, args.reports)
