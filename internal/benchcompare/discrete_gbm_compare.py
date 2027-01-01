"""Time exact or histogram boosting fits on shared discrete and continuous features."""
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

import lightgbm
import numpy as np
from sklearn import ensemble
from sklearn.metrics import accuracy_score, r2_score
from threadpoolctl import threadpool_limits
import xgboost


def build(lib, classification, workers):
    suffix = "Classifier" if classification else "Regressor"
    params = dict(max_depth=3, learning_rate=0.1, random_state=17)
    if lib == "sklearn_exact":
        return getattr(ensemble, "GradientBoosting" + suffix)(**params, n_estimators=24)
    if lib == "xgboost_exact":
        return getattr(xgboost, "XGB" + suffix)(
            **params, n_estimators=24, n_jobs=workers, tree_method="exact")
    if lib == "sklearn":
        return getattr(ensemble, "HistGradientBoosting" + suffix)(
            **params, max_iter=24, max_bins=255, min_samples_leaf=1, early_stopping=False)
    params.update(n_estimators=24, max_bin=255, n_jobs=workers)
    if lib == "lightgbm":
        return getattr(lightgbm, "LGBM" + suffix)(
            **params, num_leaves=8, min_child_samples=1, verbosity=-1)
    return getattr(xgboost, "XGB" + suffix)(**params, tree_method="hist")


def compare(args, directory):
    env = dict(os.environ, GOAI_DISCRETE_GBM=str(directory), GOMAXPROCS=str(args.workers))
    env["GOAI_GBM_EXACT"] = "1" if args.exact else "0"
    bench = "BenchmarkExactGBM" if args.exact else "BenchmarkDiscreteGBM"
    subprocess.run([args.binary, "-test.run=^TestExportDiscreteGBM$"],
                   env=env, stdout=subprocess.DEVNULL, check=True)
    raw = subprocess.check_output(
        [args.binary, "-test.run=^$", f"-test.bench=^{bench}$",
         "-test.benchtime=100ms", f"-test.count={args.rounds}"], text=True, env=env)
    times = {}
    pattern = rf"^{bench}/(\w+)/(\w+)(?:-\d+)?\s+\d+\s+([\d.]+) ns/op"
    for case, op, ns in re.findall(pattern, raw, re.M):
        times.setdefault((case, op), []).append(float(ns))

    writer = csv.writer(sys.stdout, lineterminator="\n")
    libs = ["sklearn", "lightgbm", "xgboost"]
    if args.exact:
        libs.extend(["sklearn_exact", "xgboost_exact"])
    fields = [f"{lib}_{field}" for lib in libs for field in ("ns", "score")]
    writer.writerow(["case", "operation", "n", "d", "workers", "go_ns", "go_score",
                     *fields, "tree_loss_sha256"])
    paths = sorted(directory.glob("*.bin"))
    if not paths or 2*len(paths) != len(times):
        raise ValueError("incomplete exports")
    for path in paths:
        with path.open("rb") as f:
            n, d = map(int, np.fromfile(f, "<i8", 2))
            rows = np.fromfile(f, "<f8", (n+512)*d).reshape(n+512, d)
            y = np.fromfile(f, "<f8", n+512)
            x, query = rows[:n], rows[n:]
            for op in ("cls", "reg"):
                pred = np.fromfile(f, "<f8", 512)
                digest = f.read(32)
                if len(digest) != 32 or not np.isfinite(pred).all():
                    raise ValueError("invalid results")
                cls = op == "cls"
                target = (y > 0).astype(int) if cls else y
                score = accuracy_score if cls else r2_score
                samples = times[path.stem, op]
                if len(samples) != args.rounds:
                    raise ValueError("incomplete timings")
                result = [path.stem, op, n, d, args.workers, median(samples),
                          score(target[n:], pred >= .5 if cls else pred)]
                for lib in libs:
                    runs = []
                    for _ in range(args.rounds+1):
                        start = perf_counter_ns()
                        model = build(lib, cls, args.workers).fit(x, target[:n])
                        runs.append(perf_counter_ns()-start)
                    result.extend([median(runs[1:]), score(target[n:], model.predict(query))])
                writer.writerow(result + [digest.hex()])
            if f.read(1):
                raise ValueError("unexpected data")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--exact", action="store_true",
                        help="run exact GoAI boosting and include exact reference fits")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp, threadpool_limits(limits=args.workers):
        compare(args, Path(tmp))
