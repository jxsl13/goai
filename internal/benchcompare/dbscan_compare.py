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


def binary_fit(x, eps, minimum, metric):
    import faiss
    from sklearn.cluster._dbscan_inner import dbscan_inner

    # FAISS uses a strict threshold on the count of differing bits.
    # Convert the inclusive Manhattan or squared Euclidean boundary.
    limit = int(eps if metric else eps * eps)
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
    if args.binary_features:
        import faiss
        faiss.omp_set_num_threads(args.workers)
    workload = "BinaryDBSCAN" if args.binary_features else "DBSCANWorkload"
    if args.line:
        workload = "LineDBSCAN"
    if args.csr:
        workload = "DBSCANCSR"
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--workers", type=int, default=1)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--csr", action="store_true", help="use preconverted sparse inputs")
    mode.add_argument("--line", action="store_true", help="compare single-feature fits")
    mode.add_argument("--binary-features", action="store_true",
                        help="compare binary fixtures with FAISS and scikit-learn")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp, threadpool_limits(limits=args.workers):
        compare(args, Path(tmp))
