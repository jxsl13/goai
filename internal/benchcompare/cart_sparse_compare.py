"""Check GoAI tree identity and compare CART fit times with scikit-learn."""
import argparse
import csv
import filecmp
import os
from pathlib import Path
import re
from statistics import median
import subprocess
import sys
import tempfile
from time import perf_counter_ns

import numpy as np
from scipy.sparse import csc_matrix
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits


def measure(x, y, query, criterion, depth, rounds):
    times = []
    for rep in range(rounds + 1):
        start = perf_counter_ns()
        model = DecisionTreeClassifier(criterion=criterion, max_depth=depth,
                                       random_state=0).fit(x, y)
        elapsed = perf_counter_ns() - start
        if rep:
            times.append(elapsed)
        nodes = model.tree_.node_count
        pred = model.predict(query)
        del model
    return median(times), nodes, pred


def run(args, root):
    env = dict(os.environ, GOMAXPROCS=str(args.workers))
    for name, binary, suite in (("old", args.base, "Sparse"),
                                ("dense", args.binary, "Sparse"), ("csr", args.binary, "CSR")):
        folder = root / name
        folder.mkdir()
        subprocess.run([binary, f"-test.run=^TestExport{suite}CART$"], check=True,
                       stdout=subprocess.DEVNULL, env=dict(env, GOAI_CART_SPARSE=str(folder)))
    paths = sorted((root / "old").glob("*.bin"))
    for name in ("dense", "csr"):
        for path in paths:
            if not filecmp.cmp(path, root / name / path.name, shallow=False):
                raise ValueError(f"{name} tree or predictions differ on {path.stem}")
    raw = subprocess.check_output(
        [args.binary, "-test.run=^$", "-test.bench=^Benchmark(Sparse|CSR)CART$",
         "-test.benchtime=120ms", f"-test.count={args.rounds}"], text=True, env=env)
    times = {}
    pattern = r"^Benchmark(Sparse|CSR)CART/(\w+)(?:-\d+)?\s+\d+\s+([\d.]+) ns/op"
    for suite, name, ns in re.findall(pattern, raw, re.M):
        times.setdefault((suite, name), []).append(float(ns))

    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["case", "n", "d", "queries", "depth", "criterion", "workers",
                     "dense_ns", "csr_ns", "sklearn_format", "sklearn_ns", "go_nodes",
                     "sklearn_nodes", "go_accuracy", "sklearn_accuracy", "different_labels"])
    if not paths or len(paths)*2 != len(times):
        raise ValueError("incomplete observations")
    for path in paths:
        with path.open("rb") as f:
            n, d, q, depth, code, size = map(int, np.fromfile(f, "<i8", 6))
            x = np.fromfile(f, "<f8", n*d).reshape(n, d)
            query = np.fromfile(f, "<f8", q*d).reshape(q, d)
            y = np.fromfile(f, "<i8", n)
            target = np.fromfile(f, "<i8", q)
            pred = np.fromfile(f, "<i8", q)
            if len(f.read()) != size*25:
                raise ValueError("unexpected tree length")
        criterion = ["gini", "entropy"][code]
        samples = [times[suite, path.stem] for suite in ("Sparse", "CSR")]
        if any(len(s) != args.rounds for s in samples):
            raise ValueError("incomplete timings")
        data = [path.stem, n, d, q, depth, criterion, args.workers, *map(median, samples)]
        # Supply sklearn's preferred fit formats and precision before timing.
        single = x.astype(np.float32)
        for fmt, train in (("dense", single), ("csc", csc_matrix(single))):
            ns, nodes, labels = measure(train, y, query, criterion, depth, args.rounds)
            writer.writerow([*data, fmt, ns, size, nodes, np.mean(pred == target),
                             np.mean(labels == target), np.count_nonzero(labels != pred)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base")
    parser.add_argument("binary")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp, threadpool_limits(limits=args.workers):
        run(args, Path(tmp))
