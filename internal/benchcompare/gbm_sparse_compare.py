"""Compare exact or histogram boosting on zero-heavy features with independent tree libraries."""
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

import lightgbm
import numpy as np
from scipy.sparse import csc_matrix, csr_matrix
from sklearn import ensemble
from sklearn.metrics import accuracy_score, r2_score
from threadpoolctl import threadpool_limits
import xgboost


def build(lib, classification, depth, rounds, fraction, workers):
    suffix = "Classifier" if classification else "Regressor"
    params = dict(n_estimators=rounds, max_depth=depth, learning_rate=.1,
                  subsample=fraction, random_state=17)
    if lib == "sklearn_hist":
        return getattr(ensemble, "HistGradientBoosting" + suffix)(
            max_depth=depth, max_iter=rounds, learning_rate=.1, random_state=17,
            max_leaf_nodes=2**depth, min_samples_leaf=1, max_bins=255, early_stopping=False)
    if lib == "xgboost_hist":
        return getattr(xgboost, "XGB" + suffix)(
            **params, n_jobs=workers, tree_method="hist", max_bin=255)
    if lib.startswith("sklearn"):
        return getattr(ensemble, "GradientBoosting" + suffix)(**params)
    if lib == "xgboost":
        return getattr(xgboost, "XGB" + suffix)(**params, n_jobs=workers, tree_method="exact")
    return getattr(lightgbm, "LGBM" + suffix)(
        **params, n_jobs=workers, num_leaves=2**depth, min_child_samples=1,
        subsample_freq=int(fraction < 1), verbosity=-1)


def compare(args, directory):
    kind = "Histogram" if args.histogram else "Boost"
    suite = ("CSR" if args.csr else "Sparse") + kind
    env = dict(os.environ, GOMAXPROCS=str(args.workers))
    for phase, binary in (("old", args.base), ("new", args.binary)):
        folder = directory / phase
        folder.mkdir()
        exporter = "Sparse" + kind if phase == "old" else suite
        subprocess.run([binary, f"-test.run=^TestExport{exporter}$"],
                       env=dict(env, GOAI_BOOST_SPARSE=str(folder)),
                       stdout=subprocess.DEVNULL, check=True)
    paths = sorted((directory / "new").glob("*.bin"))
    for path in paths:
        if not filecmp.cmp(directory / "old" / path.name, path, shallow=False):
            raise ValueError(f"changed trees, losses or predictions on {path.stem}")
    raw = subprocess.check_output(
        [args.binary, "-test.run=^$", f"-test.bench=^Benchmark{suite}$",
         "-test.benchtime=120ms", f"-test.count={args.samples}"], text=True, env=env)
    times = {}
    pattern = rf"^Benchmark{suite}/(\w+)/(\w+)(?:-\d+)?\s+\d+\s+([\d.]+) ns/op"
    for case, op, ns in re.findall(pattern, raw, re.M):
        times.setdefault((case, op), []).append(float(ns))

    writer = csv.writer(sys.stdout, lineterminator="\n")
    libs = ["sklearn", "sklearn_csc", "xgboost", "lightgbm"]
    if args.histogram:
        libs = ["sklearn_hist", "sklearn_csc", "xgboost_hist", "lightgbm"]
    if args.csr:
        libs = ["sklearn_csc", "lightgbm_csr"]
    fields = [f"{lib}_{field}" for lib in libs for field in ("ns", "score")]
    writer.writerow(["case", "operation", "n", "d", "depth", "rounds", "fraction",
                     "workers", "go_ns", "go_score", *fields])
    if not paths or 2*len(paths) != len(times):
        raise ValueError("incomplete observations")
    for path in paths:
        with path.open("rb") as f:
            n, d, q, depth, rounds = map(int, np.fromfile(f, "<i8", 5))
            fraction = float(np.fromfile(f, "<f8", 1)[0])
            x = np.fromfile(f, "<f8", n*d).reshape(n, d).astype(np.float32)
            query = np.fromfile(f, "<f8", q*d).reshape(q, d).astype(np.float32)
            labels = [(np.fromfile(f, t, n), np.fromfile(f, t, q)) for t in ("<f8", "<i8")]
            sparse = csc_matrix(x)
            compressed = csr_matrix(x) if args.csr else None
            for op, (y, target) in zip(("reg", "cls"), labels):
                pred = np.fromfile(f, "<f8", q)
                cls = op == "cls"
                score = accuracy_score if cls else r2_score
                samples = times[path.stem, op]
                if len(samples) != args.samples or not np.isfinite(pred).all():
                    raise ValueError("missing samples or predictions")
                row = [path.stem, op, n, d, depth, rounds, fraction, args.workers,
                       median(samples), score(target, pred >= .5 if cls else pred)]
                for lib in libs:
                    if lib == "sklearn_hist" and fraction != 1:
                        # HistGradientBoosting has no corresponding row subsample setting.
                        row.extend(["", ""])
                        continue
                    train = sparse if lib == "sklearn_csc" else x
                    if lib == "lightgbm_csr":
                        train = compressed
                    runs = []
                    for _ in range(args.samples + 1):
                        start = perf_counter_ns()
                        model = build(lib, cls, depth, rounds, fraction, args.workers).fit(train, y)
                        runs.append(perf_counter_ns() - start)
                        prediction = model.predict(query)
                        del model
                    row.extend([median(runs[1:]), score(target, prediction)])
                writer.writerow(row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base")
    parser.add_argument("binary")
    parser.add_argument("--csr", action="store_true",
                        help="compare precompressed GoAI CSR, sklearn CSC and LightGBM CSR fits")
    parser.add_argument("--histogram", action="store_true")
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp, threadpool_limits(limits=args.workers):
        compare(args, Path(tmp))
