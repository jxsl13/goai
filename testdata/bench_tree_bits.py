"""Measure binary-feature CART and random forest fits with identical held-out rows."""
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
from scipy.sparse import csc_matrix
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits


def measure(x, y, test, criterion, forest, workers, rounds):
    samples = []
    for _ in range(rounds + 1):
        start = perf_counter_ns()
        if forest:
            model = RandomForestClassifier(n_estimators=16, max_depth=12, max_features="sqrt",
                                           criterion=criterion, n_jobs=workers, random_state=38)
        else:
            model = DecisionTreeClassifier(max_depth=12, criterion=criterion, random_state=38)
        model.fit(x, y)
        samples.append(perf_counter_ns() - start)
    return median(samples[1:]), model.predict(test)


def compare(args, directory):
    env = dict(os.environ, GOAI_BIT_TREE_DIR=directory, GOMAXPROCS=str(args.workers))
    subprocess.run([args.binary, "-test.run=^TestExportBitTree$"], env=env,
                   check=True, stdout=subprocess.DEVNULL)
    raw = subprocess.check_output([
        args.binary, "-test.run=^$", "-test.bench=^BenchmarkBitTree$",
        "-test.benchtime=100ms", f"-test.count={args.rounds}"], text=True, env=env)
    times = {}
    pattern = r"^BenchmarkBitTree/(\w+)/(\w+)(?:-\d+)?\s+\d+\s+([\d.]+) ns/op"
    for case, kind, ns in re.findall(pattern, raw, re.M):
        times.setdefault((case, kind), []).append(float(ns))

    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["case", "kind", "n", "d", "criterion", "workers", "go_ns",
                     "dense_ns", "csc_ns", "go_accuracy", "dense_accuracy", "csc_accuracy",
                     "tree_sha256"])
    for path in sorted(Path(directory).glob("*.bin")):
        with path.open("rb") as f:
            n, d, mode = map(int, np.fromfile(f, "<i8", 3))
            criterion = ("gini", "entropy")[mode]
            rows = np.fromfile(f, "<f8", (n + 512)*d).reshape(n + 512, d)
            labels = np.fromfile(f, "<i4", n + 512)
            x, test = rows[:n], rows[n:]
            y, held = labels[:n], labels[n:]
            sparse = csc_matrix(x, dtype=np.float32)
            for kind in ("tree", "forest"):
                pred = np.fromfile(f, "<i4", 512)
                digest = f.read(32)
                if len(digest) != 32 or not np.isin(pred, np.unique(y)).all():
                    raise ValueError(f"invalid Go result for {path.stem} {kind}")
                samples = times[path.stem, kind]
                if len(samples) != args.rounds:
                    raise ValueError(f"missing samples for {path.stem} {kind}")
                opts = (y, test, criterion, kind == "forest", args.workers, args.rounds)
                dense_ns, dense_pred = measure(x, *opts)
                sparse_ns, sparse_pred = measure(sparse, *opts)
                writer.writerow([path.stem, kind, n, d, criterion, args.workers,
                                 median(samples), dense_ns, sparse_ns, np.mean(pred == held),
                                 np.mean(dense_pred == held), np.mean(sparse_pred == held),
                                 digest.hex()])
            if f.read(1):
                raise ValueError(f"unexpected data in {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--rounds", type=int, default=5)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp, threadpool_limits(limits=args.workers):
        compare(args, tmp)
