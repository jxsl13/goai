"""Check GoAI tree identity and compare CART or random forest fit times with scikit-learn."""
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
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from threadpoolctl import threadpool_limits


def measure(x, y, query, criterion, depth, rounds, trees, features, workers):
    times = []
    for rep in range(rounds + 1):
        start = perf_counter_ns()
        if trees:
            forest = RandomForestRegressor if criterion == "squared_error" else RandomForestClassifier
            model = forest(n_estimators=trees, criterion=criterion, max_depth=depth,
                           max_features=features, random_state=17, n_jobs=workers).fit(x, y)
        elif criterion == "squared_error":
            model = DecisionTreeRegressor(max_depth=depth, random_state=0).fit(x, y)
        else:
            model = DecisionTreeClassifier(criterion=criterion, max_depth=depth,
                                           random_state=0).fit(x, y)
        elapsed = perf_counter_ns() - start
        if rep:
            times.append(elapsed)
        nodes = (sum(t.tree_.node_count for t in model.estimators_) if trees
                 else model.tree_.node_count)
        pred = model.predict(query)
        del model
    return median(times), nodes, pred


def run(args, root):
    if args.regression:
        task, export = (("RegForest", "GOAI_REG_FOREST") if args.forest
                        else ("RegTree", "GOAI_REG_TREE"))
    else:
        task = "Forest" if args.forest else "CART"
        export = f"GOAI_{task.upper()}_SPARSE"
    env = dict(os.environ, GOMAXPROCS=str(args.workers))
    for name, binary, suite in (("old", args.base, "Sparse"),
                                ("dense", args.binary, "Sparse"), ("csr", args.binary, "CSR")):
        folder = root / name
        folder.mkdir()
        subprocess.run([binary, f"-test.run=^TestExport{suite}{task}$"], check=True,
                       stdout=subprocess.DEVNULL, env={**env, export: str(folder)})
    paths = sorted((root / "old").glob("*.bin"))
    for name in ("dense", "csr"):
        for path in paths:
            if not filecmp.cmp(path, root / name / path.name, shallow=False):
                raise ValueError(f"{name} tree or predictions differ on {path.stem}")
    raw = subprocess.check_output(
        [args.binary, "-test.run=^$", f"-test.bench=^Benchmark(Sparse|CSR){task}$",
         "-test.benchtime=120ms", f"-test.count={args.rounds}"], text=True, env=env)
    times = {}
    pattern = rf"^Benchmark(Sparse|CSR){task}/(\w+)(?:-\d+)?\s+\d+\s+([\d.]+) ns/op"
    for suite, name, ns in re.findall(pattern, raw, re.M):
        times.setdefault((suite, name), []).append(float(ns))

    writer = csv.writer(sys.stdout, lineterminator="\n")
    extra = ["trees", "features", "levels"] if args.forest else []
    metrics = (["go_rmse", "sklearn_rmse", "max_prediction_delta"] if args.regression
               else ["go_accuracy", "sklearn_accuracy", "different_labels"])
    writer.writerow(["case", "n", "d", "queries", "depth", "criterion", "workers", *extra,
                     "dense_ns", "csr_ns", "sklearn_format", "sklearn_ns", "go_nodes",
                     "sklearn_nodes", *metrics])
    if not paths or len(paths)*2 != len(times):
        raise ValueError("incomplete observations")
    for path in paths:
        with path.open("rb") as f:
            n, d, q, depth = map(int, np.fromfile(f, "<i8", 4))
            code = 2 if args.regression else int(np.fromfile(f, "<i8", 1)[0])
            size = int(np.fromfile(f, "<i8", 1)[0])
            settings = list(map(int, np.fromfile(f, "<i8", len(extra))))
            trees, features = settings[:2] if args.forest else (0, 0)
            x = np.fromfile(f, "<f8", n*d).reshape(n, d)
            query = np.fromfile(f, "<f8", q*d).reshape(q, d)
            dtype = "<f8" if args.regression else "<i8"
            y = np.fromfile(f, dtype, n)
            target = np.fromfile(f, dtype, q)
            pred = np.fromfile(f, dtype, q)
            if len(f.read()) != (trees*8 + size*16 if args.forest else size*25):
                raise ValueError("unexpected tree length")
        criterion = ["gini", "entropy", "squared_error"][code]
        samples = [times[suite, path.stem] for suite in ("Sparse", "CSR")]
        if any(len(s) != args.rounds for s in samples):
            raise ValueError("incomplete timings")
        data = [path.stem, n, d, q, depth, criterion, args.workers, *settings, *map(median, samples)]
        # Supply sklearn's preferred fit formats and precision before timing.
        single = x.astype(np.float32)
        for fmt, train in (("dense", single), ("csc", csc_matrix(single))):
            ns, nodes, labels = measure(train, y, query, criterion, depth, args.rounds,
                                        trees, features, args.workers)
            if args.regression:
                scores = [np.sqrt(np.mean((pred-target)**2)), np.sqrt(np.mean((labels-target)**2)),
                          np.max(np.abs(labels-pred))]
            else:
                scores = [np.mean(pred == target), np.mean(labels == target),
                          np.count_nonzero(labels != pred)]
            writer.writerow([*data, fmt, ns, size, nodes, *scores])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base")
    parser.add_argument("binary")
    parser.add_argument("--forest", action="store_true")
    parser.add_argument("--regression", action="store_true")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp, threadpool_limits(limits=args.workers):
        run(args, Path(tmp))
