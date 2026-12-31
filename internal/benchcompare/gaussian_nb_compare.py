"""Measure GaussianNB on identical data, including a cached NumPy score control."""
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
from sklearn.naive_bayes import GaussianNB
from threadpoolctl import threadpool_limits

SHAPES = {"single": (128, 4, 2, 1), "short": (512, 8, 3, 128),
          "binary": (4096, 24, 2, 2048), "three": (4000, 20, 3, 4000),
          "odd": (1027, 33, 5, 513), "many": (4096, 16, 32, 2048),
          "tail": (1009, 17, 15, 1031), "medium": (4096, 48, 8, 2048),
          "large": (4096, 64, 64, 1024),
          "wide": (8192, 128, 4, 4096), "pixels": (2048, 784, 10, 1024)}


def measure(run, rounds):
    result = run()
    samples = []
    for _ in range(rounds):
        start = perf_counter_ns()
        value = run()
        samples.append(perf_counter_ns() - start)
        del value
    return result, median(samples)


def posterior(scores):
    scores -= scores.max(axis=1, keepdims=True)
    np.exp(scores, out=scores)
    scores /= scores.sum(axis=1, keepdims=True)
    return scores


def compare(args, directory):
    env = dict(os.environ, GOAI_NB_DIR=str(directory), GOMAXPROCS=str(args.workers))
    subprocess.run([args.binary, "-test.run=^TestExportNBWorkload$"],
                   env=env, stdout=subprocess.DEVNULL, check=True)
    if args.reuse:
        # The export is shared. Check the Into APIs against scalar scoring
        # on every exported fixture before timing the reusable buffers.
        subprocess.run([args.binary, "-test.run=^TestGaussianNBInto$"], check=True,
                       env=env, stdout=subprocess.DEVNULL)
    bench = "BenchmarkNBInto" if args.reuse else "BenchmarkNBWorkload"
    raw = subprocess.check_output(
        [args.binary, "-test.run=^$", f"-test.bench=^{bench}$",
         "-test.benchtime=100ms", f"-test.count={args.rounds}"], text=True, env=env)
    times = {}
    pattern = rf"^{bench}/(\w+)/(\w+)(?:-\d+)?\s+\d+\s+([\d.]+) ns/op"
    for case, op, ns in re.findall(pattern, raw, re.M):
        times.setdefault((case, op), []).append(float(ns))

    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["case", "operation", "workers", "go_ns", "sklearn_ns", "cached_numpy_ns",
                     "max_sklearn_error", "max_numpy_error"])
    for name, (n, d, k, q) in SHAPES.items():
        data = np.fromfile(directory / (name + ".bin"), "<f8")
        parts = np.split(data, np.cumsum([n*d, q*d, k*d, k*d, q*k, q*k, q]))
        x, query, mu, var, scores, prob, labels, eps = parts
        x, query = x.reshape(n, d), query.reshape(q, d)
        y = np.arange(n) % k * 7 - 13
        model, fit_ns = measure(lambda: GaussianNB().fit(x, y), args.rounds)
        expected = np.r_[model.theta_.ravel(), model.var_.ravel(), model.epsilon_]
        fitted = np.r_[mu, var, eps]
        np.testing.assert_allclose(fitted, expected, rtol=1e-12, atol=1e-12)
        # Expand the quadratic using parameters cached outside prediction.
        quad = (-0.5 / model.var_).T
        linear = (model.theta_ / model.var_).T
        const = np.log(model.class_prior_) - 0.5 * (
            np.log(2 * np.pi * model.var_) + model.theta_ ** 2 / model.var_).sum(axis=1)

        if args.reuse:
            squared = np.empty_like(query)
            result = np.empty((q, k))
            scratch = np.empty_like(result)
            column = np.empty((q, 1))
            ids = np.empty(q, dtype=np.intp)
            predicted = np.empty(q, dtype=model.classes_.dtype)

        def joint():
            if not args.reuse:
                return (query * query) @ quad + query @ linear + const
            np.square(query, out=squared)
            np.matmul(squared, quad, out=result)
            np.matmul(query, linear, out=scratch)
            np.add(result, scratch, out=result)
            return np.add(result, const, out=result)

        def classify():
            if not args.reuse:
                return model.classes_[joint().argmax(axis=1)]
            np.argmax(joint(), axis=1, out=ids)
            return np.take(model.classes_, ids, out=predicted, mode="clip")

        def probabilities():
            if not args.reuse:
                return posterior(joint())
            values = joint()
            np.max(values, axis=1, keepdims=True, out=column)
            np.subtract(values, column, out=values)
            np.exp(values, out=values)
            np.sum(values, axis=1, keepdims=True, out=column)
            return np.divide(values, column, out=values)

        for op, actual, sklearn_run, numpy_run in [
                ("fit", fitted, None, None),
                ("labels", labels, lambda: model.predict(query),
                 classify),
                ("joint", scores.reshape(q, k), lambda: model.predict_joint_log_proba(query), joint),
                ("proba", prob.reshape(q, k), lambda: model.predict_proba(query),
                 probabilities)]:
            if args.reuse and op == "fit":
                continue
            samples = times[name, op]
            if len(samples) != args.rounds:
                raise ValueError(f"missing samples for {name} {op}")
            ns, numpy_ns, err = fit_ns, "", ""
            if sklearn_run is not None:
                expected, ns = measure(sklearn_run, args.rounds)
                control, numpy_ns = measure(numpy_run, args.rounds)
                for ref in (expected, control):
                    if op == "labels":
                        np.testing.assert_array_equal(actual, ref)
                    else:
                        np.testing.assert_allclose(actual, ref, rtol=1e-10, atol=1e-10)
                err = np.max(np.abs(actual - control))
            writer.writerow([name, op, args.workers, median(samples), ns, numpy_ns,
                             np.max(np.abs(actual - expected)), err])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--reuse", action="store_true", help="reuse Go and NumPy output buffers")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp, threadpool_limits(limits=args.workers):
        compare(args, Path(tmp))
