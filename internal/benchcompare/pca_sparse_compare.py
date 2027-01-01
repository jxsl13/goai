"""Compare centered PCA fits on shared sparse data with scikit-learn and SciPy."""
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
from scipy.linalg import eigh
from scipy.sparse import csr_matrix
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits


def scipy_fit(x, k):
    n, d = x.shape
    mean = np.asarray(x.sum(axis=0)).ravel() / n
    # Subtract large offsets in highly populated columns before forming
    # the Gram matrix. These columns can become dense after translation.
    common = np.flatnonzero(np.bincount(x.indices, minlength=d) > n // 2)
    if len(common):
        if len(common) == d:
            x = x.toarray() - mean
        else:
            x = x - csr_matrix((np.tile(mean[common], n), np.tile(common, n),
                                np.arange(n+1)*len(common)), shape=x.shape)
        bias = mean.copy()
        bias[common] = 0
    else:
        bias = mean
    gram = x.T @ x if n >= d else x @ x.T
    if hasattr(gram, "toarray"):
        gram = gram.toarray()
    if n >= d:
        gram -= n * np.outer(bias, bias)
    else:
        shift = x @ bias
        gram += (bias @ bias - shift[:, None]) - shift
    r = min(n, d)
    vals, vecs = eigh(gram, subset_by_index=[r-k, r-1], overwrite_a=True)
    if n < d:
        vecs = x.T @ vecs - np.outer(bias, vecs.sum(axis=0))
        vecs /= np.linalg.norm(vecs, axis=0)
    return mean, vals[::-1] / (n-1), vecs.T[::-1]


def sklearn_fit(x, k):
    p = PCA(n_components=k, svd_solver="arpack", random_state=0).fit(x)
    return p.mean_, p.explained_variance_, p.components_


def read(path):
    with path.open("rb") as f:
        n, d, k = map(int, np.fromfile(f, "<i8", 3))
        x = np.fromfile(f, "<f8", n*d).reshape(n, d)
        fit = (np.fromfile(f, "<f8", d), np.fromfile(f, "<f8", k),
               np.fromfile(f, "<f8", k*d).reshape(k, d))
    return x, fit


def compare(fit, ref):
    mu, vals, vec = fit
    np.testing.assert_allclose(mu, ref[0], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(vec @ vec.T, np.eye(len(vals)), rtol=0, atol=1e-9)
    rel = np.max(np.abs(vals/ref[1] - 1))
    cosine = np.min(np.abs(np.sum(vec*ref[2], axis=1)))
    if not (rel < 1e-8 and cosine > 1-1e-8):
        raise ValueError((rel, cosine))
    return rel, cosine


def run(args, root):
    env = dict(os.environ, GOMAXPROCS=str(args.workers))
    for name, binary, suite in (("old", args.base, "Sparse"),
                                ("dense", args.binary, "Sparse"), ("csr", args.binary, "CSR")):
        folder = root / name
        folder.mkdir()
        subprocess.run([binary, f"-test.run=^TestExport{suite}PCA$"], check=True,
                       stdout=subprocess.DEVNULL, env=dict(env, GOAI_SPARSE_PCA=str(folder)))
    raw = subprocess.check_output(
        [args.binary, "-test.run=^$", "-test.bench=^Benchmark(Sparse|CSR)PCA$",
         "-test.benchtime=120ms", f"-test.count={args.rounds}"], text=True, env=env)
    times = {}
    pattern = r"^Benchmark(Sparse|CSR)PCA/(\w+)(?:-\d+)?\s+\d+\s+([\d.]+) ns/op"
    for suite, name, ns in re.findall(pattern, raw, re.M):
        times.setdefault((suite, name), []).append(float(ns))

    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["case", "n", "d", "k", "workers", "dense_ns", "csr_ns", "reference",
                     "reference_ns", "max_relative_error", "min_abs_cosine"])
    paths = sorted((root / "csr").glob("*.bin"))
    if not paths or len(paths)*2 != len(times):
        raise ValueError("incomplete observations")
    for path in paths:
        x, fit = read(path)
        k = len(fit[1])
        samples = [times[suite, path.stem] for suite in ("Sparse", "CSR")]
        if any(len(s) != args.rounds for s in samples):
            raise ValueError("incomplete timings")
        data = [path.stem, *x.shape, k, args.workers, *map(median, samples)]
        for name in ("old", "dense"):
            other, ref = read(root / name / path.name)
            np.testing.assert_array_equal(x, other)
            writer.writerow([*data, name, "", *compare(fit, ref)])
        train = csr_matrix(x)
        for name, solver in (("sklearn_arpack", sklearn_fit), ("scipy_gram", scipy_fit)):
            ref = solver(train, k)
            elapsed = []
            for _ in range(args.rounds):
                start = perf_counter_ns()
                result = solver(train, k)
                elapsed.append(perf_counter_ns() - start)
                del result
            writer.writerow([*data, name, median(elapsed), *compare(fit, ref)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base")
    parser.add_argument("binary")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp, threadpool_limits(limits=args.workers):
        run(args, Path(tmp))
