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
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from threadpoolctl import threadpool_limits


def measure(x, y, test, forest, workers, rounds):
    samples = []
    for _ in range(rounds + 1):
        start = perf_counter_ns()
        if forest:
            model = RandomForestRegressor(n_estimators=8, max_depth=12, max_features=max(1, x.shape[1] // 3),
                                           n_jobs=workers, random_state=38)
        else:
            model = DecisionTreeRegressor(max_depth=12, random_state=38)
        model.fit(x, y)
        samples.append(perf_counter_ns() - start)
    return median(samples[1:]), model.predict(test)


def compare(args, directory):
    env = dict(os.environ, GOAI_BIT_REG_DIR=directory, GOMAXPROCS=str(args.workers))
    subprocess.run([args.binary, "-test.run=^TestExportBitRegression$"], env=env,
                   check=True, stdout=subprocess.DEVNULL)
    raw = subprocess.check_output([
        args.binary, "-test.run=^$", "-test.bench=^BenchmarkBitRegression$",
        "-test.benchtime=100ms", f"-test.count={args.rounds}"], text=True, env=env)
    times = {}
    pattern = r"^BenchmarkBitRegression/(\w+)/(\w+)(?:-\d+)?\s+\d+\s+([\d.]+) ns/op"
    for case, kind, ns in re.findall(pattern, raw, re.M):
        times.setdefault((case, kind), []).append(float(ns))

    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["case", "kind", "n", "d", "workers", "go_ns",
                     "dense_ns", "csc_ns", "go_rmse", "dense_rmse", "csc_rmse",
                     "tree_sha256"])
    for path in sorted(Path(directory).glob("*.bin")):
        with path.open("rb") as f:
            n, d = map(int, np.fromfile(f, "<i8", 2))
            rows = np.fromfile(f, "<f8", (n + 512)*d).reshape(n + 512, d)
            labels = np.fromfile(f, "<f8", n + 512)
            x, test = rows[:n], rows[n:]
            y, held = labels[:n], labels[n:]
            sparse = csc_matrix(x, dtype=np.float32)
            for kind in ("tree", "forest"):
                pred = np.fromfile(f, "<f8", 512)
                digest = f.read(32)
                if len(digest) != 32 or not np.isfinite(pred).all():
                    raise ValueError(f"invalid Go result for {path.stem} {kind}")
                samples = times[path.stem, kind]
                if len(samples) != args.rounds:
                    raise ValueError(f"missing samples for {path.stem} {kind}")
                opts = (y, test, kind == "forest", args.workers, args.rounds)
                dense_ns, dense_pred = measure(x, *opts)
                sparse_ns, sparse_pred = measure(sparse, *opts)
                writer.writerow([path.stem, kind, n, d, args.workers,
                                 median(samples), dense_ns, sparse_ns, np.sqrt(np.mean((pred - held)**2)),
                                 np.sqrt(np.mean((dense_pred - held)**2)), np.sqrt(np.mean((sparse_pred - held)**2)),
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
