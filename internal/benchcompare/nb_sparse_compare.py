"""Time GaussianNB on dense and compressed sparse inputs and check both models."""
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
from sklearn.naive_bayes import GaussianNB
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


def fit_sparse(x, y):
    classes, ids, counts = np.unique(y, return_inverse=True, return_counts=True)
    by_class = csr_matrix((np.ones(len(y)), (ids, np.arange(len(y)))),
                          shape=(len(classes), len(y)))
    first = (by_class @ x).toarray()
    second = (by_class @ x.multiply(x)).toarray()
    mu = first / counts[:, None]
    global_var = second.sum(axis=0)/len(y) - (first.sum(axis=0)/len(y))**2
    var = second / counts[:, None] - mu**2 + 1e-9 * global_var.max()
    const = np.log(counts/len(y)) - .5*(np.log(2*np.pi*var) + mu**2/var).sum(axis=1)
    return classes, mu, var, const, (mu/var).T.copy(), (-.5/var).T.copy()


def compare(args, directory):
    env = dict(os.environ, GOAI_SPARSE_NB=str(directory), GOMAXPROCS=str(args.workers))
    subprocess.run([args.binary, "-test.run=^TestExportCSRNB$"], env=env,
                   stdout=subprocess.DEVNULL, check=True)
    raw = subprocess.check_output(
        [args.binary, "-test.run=^$", "-test.bench=^Benchmark(Sparse|CSR)NB$",
         "-test.benchtime=100ms", f"-test.count={args.rounds}"], text=True, env=env)
    times = {}
    pattern = r"^Benchmark(Sparse|CSR)NB/(\w+)/(\w+)(?:-\d+)?\s+\d+\s+([\d.]+) ns/op"
    for suite, case, op, ns in re.findall(pattern, raw, re.M):
        times.setdefault((suite, case, op), []).append(float(ns))

    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["case", "n", "d", "classes", "queries", "workers", "operation",
                     "go_dense_ns", "go_csr_ns", "sklearn_dense_ns", "scipy_csr_ns",
                     "sklearn_max_error", "scipy_max_error"])
    paths = sorted(directory.glob("*.bin"))
    if not paths or len(paths)*6 != len(times):
        raise ValueError("incomplete observations")
    for path in paths:
        name = path.stem
        with path.open("rb") as f:
            n, d, k, q = map(int, np.fromfile(f, "<i8", 4))
            x = np.fromfile(f, "<f8", n*d).reshape(n, d)
            query = np.fromfile(f, "<f8", q*d).reshape(q, d)
            params = np.fromfile(f, "<f8", 2*k*d)
            probs = np.fromfile(f, "<f8", q*k).reshape(q, k)
            labels = np.fromfile(f, "<i8", q)
        y = np.arange(n) % k * 7 - 13
        train, test = csr_matrix(x), csr_matrix(query)
        model, sk_fit = measure(lambda: GaussianNB().fit(x, y), args.rounds)
        (classes, mu, var, bias, linear, quad), sp_fit = measure(
            lambda: fit_sparse(train, y), args.rounds)

        def joint():
            return test.multiply(test) @ quad + test @ linear + bias

        def posterior():
            out = joint()
            out -= out.max(axis=1, keepdims=True)
            np.exp(out, out=out)
            out /= out.sum(axis=1, keepdims=True)
            return out

        for op, actual, sk, sp in (
                ("fit", params, (np.r_[model.theta_.ravel(), model.var_.ravel()], sk_fit),
                 (np.r_[mu.ravel(), var.ravel()], sp_fit)),
                ("labels", labels, measure(lambda: model.predict(query), args.rounds),
                 measure(lambda: classes[joint().argmax(axis=1)], args.rounds)),
                ("proba", probs, measure(lambda: model.predict_proba(query), args.rounds),
                 measure(posterior, args.rounds))):
            for expected, _ in (sk, sp):
                if op == "labels":
                    np.testing.assert_array_equal(actual, expected, err_msg=name)
                else:
                    # Very small smoothed variances amplify score rounding on this fixture.
                    atol = 5e-6 if op == "proba" and name == "manySparse" else 1e-9
                    np.testing.assert_allclose(actual, expected, rtol=0, atol=atol,
                                               equal_nan=False, err_msg=name)
            samples = [times[suite, name, op] for suite in ("Sparse", "CSR")]
            if any(len(s) != args.rounds for s in samples):
                raise ValueError(f"missing timings for {name}")
            writer.writerow([name, n, d, k, q, args.workers, op, *map(median, samples), sk[1], sp[1],
                             np.max(abs(actual-sk[0])), np.max(abs(actual-sp[0]))])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp, threadpool_limits(limits=args.workers):
        compare(args, Path(tmp))
