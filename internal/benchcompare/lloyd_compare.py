"""Measure k-means with identical initial centers and iteration limits."""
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
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits


def measure(x, init, steps, algorithm, rounds, weights=None, inverse=None):
    samples = []
    for _ in range(rounds + 1):
        start = perf_counter_ns()
        model = KMeans(n_clusters=len(init), init=init, n_init=1, algorithm=algorithm,
                       tol=0, max_iter=steps, random_state=0).fit(x, sample_weight=weights)
        if inverse is not None:
            model.labels_ = model.labels_[inverse]
        samples.append(perf_counter_ns() - start)
    return model, median(samples[1:])


def repeated_comparison(args, directory, raw):
    times = {}
    pattern = r"^BenchmarkLloydRepeated/(\w+)/(dense|csr)(?:-\d+)?\s+\d+\s+([\d.]+) ns/op"
    for case, kind, ns in re.findall(pattern, raw, re.M):
        times.setdefault((case, kind), []).append(float(ns))

    paths = sorted(directory.glob("*.bin"))
    if not paths or len(paths)*2 != len(times):
        raise ValueError("fixture and timing names differ")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["case", "n", "d", "k", "limit", "distinct", "workers", "go_dense_ns",
                     "go_csr_ns", "csr_lloyd_ns", "csr_elkan_ns", "weighted_lloyd_ns",
                     "weighted_elkan_ns", "max_center_error", "label_differences", "iterations"])
    for path in paths:
        data = np.fromfile(path, "<f8")
        n, d, k, limit = map(int, data[:4])
        x, centers, labels = np.split(data[4:], [n*d, (n+k)*d])
        x, centers, labels = x.reshape(n, d), centers.reshape(k, d), labels.astype(int)
        for c in range(k):
            np.testing.assert_allclose(x[labels == c].mean(axis=0), centers[c], rtol=1e-12, atol=1e-12)
        # Supply pregrouped rows in first-occurrence order for an
        # additional comparison excluding the cost of finding repeats.
        _, indices, inverse, counts = np.unique(
            x, axis=0, return_index=True, return_inverse=True, return_counts=True)
        order = indices.argsort()
        inverse = order.argsort()[inverse.reshape(-1)]
        sparse = csr_matrix(x)
        grouped = sparse[indices[order]]
        row = [path.stem, n, d, k, limit, len(indices), args.workers]
        for kind in ("dense", "csr"):
            samples = times[path.stem, kind]
            if len(samples) != args.rounds:
                raise ValueError(f"missing samples for {path.stem} {kind}")
            row.append(median(samples))
        runs = [measure(sparse, x[:k], limit, algo, args.rounds) for algo in ("lloyd", "elkan")]
        runs.extend(measure(grouped, x[:k], limit, algo, args.rounds, counts[order], inverse)
                    for algo in ("lloyd", "elkan"))
        for model, _ in runs:
            np.testing.assert_allclose(centers, model.cluster_centers_, atol=1e-10, rtol=1e-10)
            if model.n_iter_ < limit:
                np.testing.assert_array_equal(labels, model.labels_)
        writer.writerow(row + [ns for _, ns in runs] + [
            max(np.max(np.abs(centers - m.cluster_centers_)) for m, _ in runs),
            max(np.count_nonzero(labels != m.labels_) for m, _ in runs), runs[0][0].n_iter_])


def compare(args, directory):
    suite = "LloydLine" if args.line else "LloydWorkload"
    export = "LloydLine" if args.line else "Lloyd"
    if args.csr:
        suite = export = "LloydCSR"
    if args.repeated:
        suite = export = "LloydRepeated"
    env = dict(os.environ, GOAI_LLOYD_DIR=str(directory), GOMAXPROCS=str(args.workers))
    subprocess.run([args.binary, f"-test.run=^TestExport{export}$"],
                   env=env, stdout=subprocess.DEVNULL, check=True)
    raw = subprocess.check_output(
        [args.binary, "-test.run=^$", f"-test.bench=^Benchmark{suite}$",
         "-test.benchtime=100ms", f"-test.count={args.rounds}"], text=True, env=env)
    if args.repeated:
        return repeated_comparison(args, directory, raw)
    times = {}
    pattern = rf"^Benchmark{suite}/(\w+)(?:-\d+)?\s+\d+\s+([\d.]+) ns/op"
    for case, ns in re.findall(pattern, raw, re.M):
        times.setdefault(case, []).append(float(ns))

    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["case", "n", "d", "k", "limit", "workers", "go_ns", "lloyd_ns", "elkan_ns",
                     "iterations", "max_center_error", "label_differences", "relative_inertia_error",
                     "csr_lloyd_ns", "csr_elkan_ns", "weighted_lloyd_ns", "weighted_elkan_ns"]
                    + (["initial_ties", "dense_max_center_error", "dense_label_differences",
                        "dense_relative_inertia_error"] if args.csr else []))
    for path in sorted(directory.glob("*.bin")):
        name = path.stem
        samples = times[name]
        if len(samples) != args.rounds:
            raise ValueError(f"missing samples for {name}")
        data = np.fromfile(path, "<f8")
        n, d, k, limit = map(int, data[:4])
        x, centers, labels = np.split(data[4:], [n*d, (n+k)*d])
        x, centers, labels = x.reshape(n, d), centers.reshape(k, d), labels.astype(int)
        # Go returns the labels used to form the last means. sklearn
        # reassigns labels to those means when it hits the iteration cap.
        for c in range(k):
            np.testing.assert_allclose(x[labels == c].mean(axis=0), centers[c], rtol=1e-12, atol=1e-12)
        inertia = np.sum((x - centers[labels]) ** 2)
        algorithms = ("lloyd", "elkan")
        runs = [measure(x, x[:k], limit, algo, args.rounds) for algo in algorithms]
        if args.csr or name == "flags" or name.endswith("Bits"):
            # Time already converted sparse inputs. GoAI includes its
            # packing in dense mode. Both CSR inputs are preconverted.
            sparse = csr_matrix(x)
            runs.extend(measure(sparse, x[:k], limit, algo, args.rounds) for algo in algorithms)
            if name == "repeatBits":
                rows, reverse, counts = np.unique(x, axis=0, return_inverse=True, return_counts=True)
                runs.extend(measure(rows, x[:k], limit, algo, args.rounds,
                                    counts, reverse.reshape(-1)) for algo in algorithms)
        # CSR preserves the original coordinates. Dense sklearn centers
        # features internally, which can resolve exact ties differently.
        # Report dense discrepancies separately for the CSR experiment.
        checked = runs[2:] if args.csr else runs
        diagnostics = []
        if args.csr:
            initial = (x[:k] ** 2).sum(axis=1) - 2 * (x @ x[:k].T)
            ties = (initial == initial.min(axis=1, keepdims=True)).sum(axis=1) > 1
            diagnostics = [int(ties.sum()),
                           max(np.max(np.abs(centers - m.cluster_centers_)) for m, _ in runs[:2]),
                           max(np.count_nonzero(labels != m.labels_) for m, _ in runs[:2]),
                           max(abs(inertia / m.inertia_ - 1) for m, _ in runs[:2])]
        for model, _ in checked:
            np.testing.assert_allclose(centers, model.cluster_centers_, atol=1e-10, rtol=1e-10)
            if model.n_iter_ < limit:
                np.testing.assert_array_equal(labels, model.labels_)
        writer.writerow([name, n, d, k, limit, args.workers, median(samples), runs[0][1], runs[1][1],
                         checked[0][0].n_iter_, max(np.max(np.abs(centers - m.cluster_centers_)) for m, _ in checked),
                         max(np.count_nonzero(labels != m.labels_) for m, _ in checked),
                         max(abs(inertia / m.inertia_ - 1) for m, _ in checked),
                         *[ns for _, ns in runs[2:]], *([""] * (6 - len(runs))), *diagnostics])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--workers", type=int, default=1)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--csr", action="store_true", help="compare compressed sparse inputs")
    mode.add_argument("--repeated", action="store_true", help="compare CSR and pregrouped sparse fits")
    mode.add_argument("--line", action="store_true", help="compare single-feature fits")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp, threadpool_limits(limits=args.workers):
        compare(args, Path(tmp))
