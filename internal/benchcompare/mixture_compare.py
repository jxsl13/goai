"""Measure Gaussian mixture fit and evaluation on exported float64 fixtures."""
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
from scipy.linalg import solve_triangular
from scipy.sparse import csr_matrix
from sklearn.mixture import GaussianMixture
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


def sparse_evaluator(query, model):
    # Precompute both sparse inputs and parameter panels for the
    # expanded diagonal quadratic. Time only the two products and
    # normalization, reusing the score and label destinations.
    x = csr_matrix(query)
    x2 = x.power(2)
    precision = 1 / model.covariances_
    linear = (model.means_ * precision).T.copy()
    quadratic = (-0.5 * precision).T.copy()
    offset = np.log(model.weights_) - 0.5 * (
        query.shape[1] * np.log(2 * np.pi) + np.log(model.covariances_).sum(axis=1)
        + (model.means_ * model.means_ * precision).sum(axis=1))
    scores = np.empty(x.shape[0])
    labels = np.empty(x.shape[0], dtype=np.intp)

    def evaluate():
        joint = x @ linear
        joint += x2 @ quadratic
        joint += offset
        np.max(joint, axis=1, out=scores)
        joint -= scores[:, None]
        np.exp(joint, out=joint)
        sums = joint.sum(axis=1)
        joint /= sums[:, None]
        scores[:] += np.log(sums)
        joint.argmax(axis=1, out=labels)
        return scores, joint, labels

    return evaluate


def compare(args, directory):
    env = dict(os.environ, GOAI_MIXTURE_DIR=str(directory), GOMAXPROCS=str(args.workers))
    export = "TestExportMixtureCSR" if args.csr else "TestExportMixture"
    subprocess.run([args.binary, f"-test.run=^{export}$"],
                   env=env, stdout=subprocess.DEVNULL, check=True)
    bench = "MixtureCombined" if args.combined else "MixtureWorkload"
    if args.csr:
        bench = "MixtureCSR"
    raw = subprocess.check_output(
        [args.binary, "-test.run=^$", f"-test.bench=^Benchmark{bench}$",
         "-test.benchtime=100ms", f"-test.count={args.rounds}"], text=True, env=env)
    times = {}
    pattern = rf"^Benchmark{bench}/(\w+)/(\w+)(?:-\d+)?\s+\d+\s+([\d.]+) ns/op"
    for case, op, ns in re.findall(pattern, raw, re.M):
        times.setdefault((case, op), []).append(float(ns))

    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["case", "operation", "workers", "go_ns", "sklearn_ns", "max_abs_error",
                     "go_iterations", "sklearn_iterations", "go_query_ll", "sklearn_query_ll"]
                    + (["scipy_csr_ns", "scipy_max_abs_error", "matched_start_ll"] if args.csr else []))
    for path in sorted(directory.glob("*.bin")):
        name = path.stem
        data = np.fromfile(path, "<f8")
        n, d, k, q, iters = map(int, data[:5])
        kind = "diag" if args.csr or name in ("diag", "multi", "wide", "islands") else "full"
        cov_count = k*d if kind == "diag" else k*d*d
        sizes = [n*d, q*d, k*d, cov_count, q*k, k, q, iters]
        x, query, means, cov, prob, weights, scores, history, labels = np.split(
            data[5:], np.cumsum(sizes))
        x, query = x.reshape(n, d), query.reshape(q, d)
        np.testing.assert_allclose(weights.sum(), 1, atol=1e-12, rtol=0)
        np.testing.assert_allclose(prob.reshape(q, k).sum(axis=1), 1, atol=1e-12, rtol=0)
        if not (np.all(np.isfinite(history)) and np.all(np.diff(history) >= -1e-8)):
            raise ValueError(f"{name} invalid EM history {history}")

        def fit(**initial):
            return GaussianMixture(n_components=k, covariance_type=kind, max_iter=8,
                                   tol=1e-3, reg_covar=1e-6, n_init=1, random_state=1, **initial).fit(x)

        model, fit_ns = measure(fit, args.rounds)
        fitted_ll = model.score(query)
        # Match Go weights and parameter order for every evaluation operation.
        model.means_, model.weights_ = means.reshape(k, d), weights
        if kind == "diag":
            model.covariances_ = cov.reshape(k, d)
            model.precisions_cholesky_ = 1 / np.sqrt(model.covariances_)
        else:
            model.covariances_ = cov.reshape(k, d, d)
            model.precisions_cholesky_ = np.stack([
                solve_triangular(np.linalg.cholesky(c), np.eye(d), lower=True).T
                for c in model.covariances_])
        if args.combined or args.csr:
            # Use sklearn's internal one-pass calculation to avoid
            # evaluating the same densities in three public calls.
            def combined():
                logp, log_resp = model._estimate_log_prob_resp(query)
                post = np.exp(log_resp, out=log_resp)
                return logp, post, post.argmax(axis=1)

            (logp, post, winners), ns = measure(combined, args.rounds)
            np.testing.assert_array_equal(labels, winners)
            np.testing.assert_allclose(scores, logp, rtol=1e-9, atol=1e-9)
            np.testing.assert_allclose(prob.reshape(q, k), post, rtol=1e-9, atol=1e-9)
            err = max(np.max(np.abs(scores - logp)), np.max(np.abs(prob.reshape(q, k) - post)))
            if args.csr:
                (sp, pp, lp), csr_ns = measure(sparse_evaluator(query, model), args.rounds)
                np.testing.assert_array_equal(labels, lp)
                np.testing.assert_allclose(scores, sp, rtol=1e-9, atol=1e-9)
                np.testing.assert_allclose(prob.reshape(q, k), pp, rtol=1e-9, atol=1e-9)
                csr_err = max(np.max(np.abs(scores - sp)), np.max(np.abs(prob.reshape(q, k) - pp)))
                matched_ll = ""
                initial = path.with_suffix(".init")
                if initial.exists():
                    w, mu, var = np.split(np.fromfile(initial, "<f8"), [k, k + k*d])
                    matched = fit(weights_init=w, means_init=mu.reshape(k, d),
                                  precisions_init=1 / var.reshape(k, d))
                    matched_ll = matched.score(query)
                    for actual, expected in [(matched.means_.ravel(), means),
                                             (matched.weights_, weights),
                                             (matched.covariances_.ravel(), cov),
                                             (matched_ll, scores.mean())]:
                        np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-9)
                for op in ("denseFit", "fit", "denseEval", "eval"):
                    samples = times[name, op]
                    if len(samples) != args.rounds:
                        raise ValueError(f"missing samples for {name} {op}")
                    training = op.lower().endswith("fit")
                    writer.writerow([name, op, args.workers, median(samples),
                                     fit_ns if training else ns, "" if training else err,
                                     iters, model.n_iter_, scores.mean(), fitted_ll,
                                     "" if training else csr_ns, "" if training else csr_err, matched_ll])
                continue
            for op in ("allocate", "reuse"):
                samples = times[name, op]
                if len(samples) != args.rounds:
                    raise ValueError(f"missing samples for {name} {op}")
                writer.writerow([name, op, args.workers, median(samples), ns, err, iters,
                                 model.n_iter_, scores.mean(), fitted_ll])
            continue

        for op, actual, run in [("fit", None, None),
                                ("score", scores, lambda: model.score_samples(query)),
                                ("proba", prob.reshape(q, k), lambda: model.predict_proba(query)),
                                ("labels", labels, lambda: model.predict(query))]:
            samples = times[name, op]
            if len(samples) != args.rounds:
                raise ValueError(f"missing samples for {name} {op}")
            ns, err = fit_ns, ""
            if run is not None:
                expected, ns = measure(run, args.rounds)
                if op == "labels":
                    np.testing.assert_array_equal(actual, expected)
                else:
                    np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-9)
                err = np.max(np.abs(actual - expected))
            writer.writerow([name, op, args.workers, median(samples), ns, err, iters,
                             model.n_iter_, scores.mean(), fitted_ll])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--workers", type=int, default=1)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--csr", action="store_true", help="compare CSR and dense diagonal mixtures")
    mode.add_argument("--combined", action="store_true",
                        help="compare all three outputs in a single density pass")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp, threadpool_limits(limits=args.workers):
        compare(args, Path(tmp))
