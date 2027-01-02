"""Measure DBSCAN fit on exported float64 fixtures."""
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
from sklearn.cluster import DBSCAN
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


def binary_fit(x, eps, minimum, metric, packed=None):
    import faiss
    from sklearn.cluster._dbscan_inner import dbscan_inner

    # FAISS uses a strict threshold on the count of differing bits.
    # Convert the inclusive Manhattan or squared Euclidean boundary.
    limit = int(eps if metric else eps * eps)
    if packed is None:
        packed = np.packbits(x != 0, axis=1)
    index = faiss.IndexBinaryFlat(8 * packed.shape[1])
    index.add(packed)
    offsets, _, indices = index.range_search(packed, limit + 1)
    core = (np.diff(offsets) >= minimum).astype(np.uint8)
    neighbors = np.empty(len(x), dtype=object)
    for i in range(len(x)):
        neighbors[i] = indices[offsets[i]:offsets[i+1]]
    labels = np.full(len(x), -1, dtype=np.intp)
    dbscan_inner(core, neighbors, labels)
    return labels, core


def compare(args, directory):
    if args.binary_features or args.sets:
        import faiss
        faiss.omp_set_num_threads(args.workers)
    workload = "BinaryDBSCAN" if args.binary_features else "DBSCANWorkload"
    if args.line:
        workload = "LineDBSCAN"
    if args.csr:
        workload = "DBSCANCSR"
    if args.sets:
        workload = "SetDBSCAN"
    env = dict(os.environ, GOAI_DBSCAN_DIR=str(directory), GOMAXPROCS=str(args.workers))
    subprocess.run([args.binary, f"-test.run=^TestExport{workload}$"],
                   env=env, stdout=subprocess.DEVNULL, check=True)
    raw = subprocess.check_output(
        [args.binary, "-test.run=^$", f"-test.bench=^Benchmark{workload}$",
         "-test.benchtime=100ms", f"-test.count={args.rounds}"], text=True, env=env)
    times = {}
    pattern = rf"^Benchmark{workload}/(\w+)(?:-\d+)?\s+\d+\s+([\d.]+) ns/op"
    for case, ns in re.findall(pattern, raw, re.M):
        times.setdefault(case, []).append(float(ns))

    writer = csv.writer(sys.stdout, lineterminator="\n")
    if args.sets:
        compare_sets(args, directory, raw, writer)
        return
    writer.writerow(["case", "workers", "algorithm", "go_ns", "sklearn_ns", "core", "noise"])
    paths = sorted(directory.glob("*.bin"))
    if not paths or {p.stem for p in paths} != set(times):
        raise ValueError("fixture and benchmark names must match")
    for path in paths:
        name = path.stem
        data = np.fromfile(path, "<f8")
        n, d, eps, minimum, metric = data[:5]
        n, d = int(n), int(d)
        x, labels, core = np.split(data[5:], [n*d, n*d+n])
        x = x.reshape(n, d)
        if len(times[name]) != args.rounds:
            raise ValueError(f"missing samples for {name}")
        if args.binary_features:
            (pred, flags), ns = measure(lambda: binary_fit(x, eps, minimum, metric), args.rounds)
            np.testing.assert_array_equal(labels, pred)
            np.testing.assert_array_equal(core, flags)
            writer.writerow([name, args.workers, "faiss", median(times[name]), ns,
                             int(core.sum()), int((labels == -1).sum())])
        if args.csr:
            x = csr_matrix(x)
        for algorithm in (("brute",) if args.csr else ("auto", "ball_tree", "kd_tree", "brute")):
            def fit():
                return DBSCAN(eps=eps, min_samples=int(minimum), algorithm=algorithm,
                              metric=("euclidean", "manhattan")[int(metric)],
                              n_jobs=args.workers).fit(x)

            model, ns = measure(fit, args.rounds)
            np.testing.assert_array_equal(labels, model.labels_)
            np.testing.assert_array_equal(np.flatnonzero(core), model.core_sample_indices_)
            writer.writerow([name, args.workers, algorithm, median(times[name]), ns,
                             int(core.sum()), int((labels == -1).sum())])


def onehot_fit(x, minimum):
    # For one active bit per row and a limit below two, the
    # connected components are categories meeting the count threshold.
    ids = x.indices
    n, d = x.shape
    counts = np.bincount(ids, minlength=d)
    first = np.full(d, n, dtype=np.intp)
    np.minimum.at(first, ids, np.arange(n))
    groups = np.flatnonzero(counts >= minimum)
    by_column = np.full(d, -1, dtype=np.intp)
    by_column[groups[first[groups].argsort()]] = np.arange(len(groups))
    return by_column[ids], counts[ids] >= minimum


def compare_sets(args, directory, raw, writer):
    times = {}
    pattern = r"^BenchmarkSetDBSCAN/(\w+)/(dense|csr)(?:-\d+)?\s+\d+\s+([\d.]+) ns/op"
    for case, kind, ns in re.findall(pattern, raw, re.M):
        times.setdefault((case, kind), []).append(float(ns))
    paths = sorted(directory.glob("*.bin"))
    if not paths or len(paths)*2 != len(times):
        raise ValueError("fixture and timing names differ")
    writer.writerow(["case", "workers", "n", "d", "eps", "metric", "core", "noise",
                     "go_dense_ns", "go_csr_ns", "sklearn_csr_ns", "faiss_ns", "faiss_packed_ns", "numpy_count_ns"])
    for path in paths:
        data = np.fromfile(path, "<f8")
        n, d, eps, minimum, metric = data[:5]
        n, d, metric = int(n), int(d), int(metric)
        x, labels, core = np.split(data[5:], [n*d, n*d+n])
        x = x.reshape(n, d)
        sparse = csr_matrix(x)
        packed = np.packbits(x != 0, axis=1)
        kind = ("euclidean", "manhattan")[metric]
        row = [path.stem, args.workers, n, d, eps, kind, int(core.sum()), int((labels == -1).sum())]
        for mode in ("dense", "csr"):
            samples = times[path.stem, mode]
            if len(samples) != args.rounds:
                raise ValueError(f"missing samples for {path.stem} {mode}")
            row.append(median(samples))

        def fit():
            return DBSCAN(eps=eps, min_samples=int(minimum), algorithm="brute",
                          metric=kind, n_jobs=args.workers).fit(sparse)

        model, ns = measure(fit, args.rounds)
        np.testing.assert_array_equal(labels, model.labels_)
        np.testing.assert_array_equal(np.flatnonzero(core), model.core_sample_indices_)
        row.append(ns)
        for bits in (None, packed):
            (pred, flags), ns = measure(
                lambda: binary_fit(x, eps, minimum, metric, bits), args.rounds)
            np.testing.assert_array_equal(labels, pred)
            np.testing.assert_array_equal(core, flags)
            row.append(ns)
        count_ns = ""
        if np.all(np.diff(sparse.indptr) == 1) and (eps if metric else eps*eps) < 2:
            (pred, flags), count_ns = measure(lambda: onehot_fit(sparse, minimum), args.rounds)
            np.testing.assert_array_equal(labels, pred)
            np.testing.assert_array_equal(core, flags)
        writer.writerow(row + [count_ns])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--workers", type=int, default=1)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--csr", action="store_true", help="use preconverted sparse inputs")
    mode.add_argument("--sets", action="store_true", help="compare sparse binary fits with FAISS and scikit-learn")
    mode.add_argument("--line", action="store_true", help="compare single-feature fits")
    mode.add_argument("--binary-features", action="store_true",
                        help="compare binary fixtures with FAISS and scikit-learn")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp, threadpool_limits(limits=args.workers):
        compare(args, Path(tmp))
