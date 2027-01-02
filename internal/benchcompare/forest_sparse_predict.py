"""Measure fitted scikit-learn forests on the GoAI sparse query fixtures."""
import argparse
import csv
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
import tempfile
from time import perf_counter_ns

import numpy as np
from scipy.sparse import csc_matrix, csr_matrix
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from threadpoolctl import threadpool_limits


def measure(path, regression, writer):
    with path.open("rb") as f:
        n, d, q, depth = map(int, np.fromfile(f, "<i8", 4))
        code = 2 if regression else int(np.fromfile(f, "<i8", 1)[0])
        _, trees, features, _ = map(int, np.fromfile(f, "<i8", 4))
        train = csc_matrix(np.fromfile(f, "<f8", n*d).reshape(n, d).astype(np.float32))
        query = csr_matrix(np.fromfile(f, "<f8", q*d).reshape(q, d).astype(np.float32))
        dtype = "<f8" if regression else "<i8"
        y = np.fromfile(f, dtype, n)
        target = np.fromfile(f, dtype, q)
        go = np.fromfile(f, dtype, q)

    model = RandomForestRegressor if regression else RandomForestClassifier
    criterion = ["gini", "entropy", "squared_error"][code]
    with threadpool_limits(limits=1):
        fit = model(n_estimators=trees, max_depth=depth, criterion=criterion,
                    max_features=features, random_state=17, n_jobs=1).fit(train, y)
    for workers in (1, 12):
        with threadpool_limits(limits=workers):
            fit.set_params(n_jobs=workers)
            pred = fit.predict(query)
            samples = []
            for _ in range(7):
                start = perf_counter_ns()
                pred = fit.predict(query)
                samples.append(perf_counter_ns()-start)
        if regression:
            scores = [np.sqrt(np.mean((v-target)**2)) for v in (go, pred)]
        else:
            scores = [np.mean(v == target) for v in (go, pred)]
        writer.writerow(["regression" if regression else "classification",
                         path.stem, workers, q, trees, features, median(samples), *scores])


def run(binary, root):
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["task", "case", "workers", "queries", "trees", "features",
                     "sklearn_ns", "go_default_quality", "sklearn_quality"])
    for task, key in (("Forest", "GOAI_FOREST_SPARSE"), ("RegForest", "GOAI_REG_FOREST")):
        folder = root / task
        folder.mkdir()
        subprocess.run([binary, f"-test.run=^TestExportCSR{task}$"], check=True,
                       stdout=subprocess.DEVNULL, env={**os.environ, key: str(folder)})
        paths = sorted(folder.glob("*.bin"))
        if not paths:
            raise ValueError(f"missing exports for {task}")
        for path in paths:
            measure(path, task == "RegForest", writer)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        run(args.binary, Path(tmp))
