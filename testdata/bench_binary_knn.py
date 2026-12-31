"""Compare GoAI binary k-NN classification with FAISS and SciPy."""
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

import faiss
import numpy as np
from scipy.spatial.distance import cdist


def measure(run, rounds, expected=None):
    value = run()
    if expected is not None:
        np.testing.assert_array_equal(value, expected)
    samples = []
    for _ in range(rounds):
        start = perf_counter_ns()
        value = run()
        samples.append(perf_counter_ns() - start)
        if expected is not None:
            np.testing.assert_array_equal(value, expected)
        del value
    return median(samples)


def compare(args, directory):
    faiss.omp_set_num_threads(args.workers)
    env = dict(os.environ, GOAI_BINARY_KNN_DIR=directory, GOMAXPROCS=str(args.workers))
    subprocess.run([args.binary, "-test.run=^TestExportBinaryKNN$"], check=True,
                   env=env, stdout=subprocess.DEVNULL)
    raw = subprocess.check_output([
        args.binary, "-test.run=^$", "-test.bench=^BenchmarkBinaryKNN$",
        "-test.benchtime=100ms", f"-test.count={args.rounds}"], text=True, env=env)
    times = {}
    pattern = r"^BenchmarkBinaryKNN/(\w+)/(\w+)(?:-\d+)?\s+\d+\s+([\d.]+) ns/op"
    for name, op, ns in re.findall(pattern, raw, re.M):
        times.setdefault((name, op), []).append(float(ns))

    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["case", "n", "d", "k", "queries", "p", "workers", "go_ns",
                     "faiss_ns", "faiss_packed_ns", "scipy_ns", "go_fit_ns",
                     "faiss_fit_ns", "faiss_add_ns"])
    for path in sorted(Path(directory).glob("*.bin")):
        name = path.stem
        with path.open("rb") as f:
            n, d, k, q, metric = map(int, np.fromfile(f, "<i8", 5))
            rows = np.fromfile(f, np.uint8, (n + q) * d).reshape(n + q, d).astype(np.float64)
            labels = np.fromfile(f, "<i4", n)
            expected = np.fromfile(f, "<i4", q)
            if f.read(1):
                raise ValueError(f"extra data in {path}")
        train, query = rows[:n], rows[n:]
        width = int(labels.max()) + 1
        offsets = np.arange(q)[:, None] * width

        def vote(indices):
            bins = labels[indices] + offsets
            return np.bincount(bins.ravel(), minlength=q * width).reshape(q, width).argmax(axis=1)

        def pack(x):
            return np.packbits(x != 0, axis=1)

        def build(x):
            index = faiss.IndexBinaryFlat(8 * x.shape[1])
            index.add(x)
            return index

        packed, queries = pack(train), pack(query)
        index = build(packed)

        def predict(x):
            return vote(index.search(x, k)[1])

        # Differing bits count L1 and squared L2 exactly. Stable sorting
        # keeps the original row order at a tied neighborhood boundary.
        def scipy_predict():
            distances = cdist(query, train, metric="hamming")
            return vote(np.argsort(distances, axis=1, kind="stable")[:, :k])

        for op in ("fit", "predict"):
            if len(times[name, op]) != args.rounds:
                raise ValueError(f"missing samples for {name} {op}")
        writer.writerow([name, n, d, k, q, 1 if metric else 2, args.workers,
                         median(times[name, "predict"]),
                         measure(lambda: predict(pack(query)), args.rounds, expected),
                         measure(lambda: predict(queries), args.rounds, expected),
                         measure(scipy_predict, args.rounds, expected),
                         median(times[name, "fit"]),
                         measure(lambda: build(pack(train)), args.rounds),
                         measure(lambda: build(packed), args.rounds)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--rounds", type=int, default=5)
    with tempfile.TemporaryDirectory() as tmp:
        compare(parser.parse_args(), tmp)
