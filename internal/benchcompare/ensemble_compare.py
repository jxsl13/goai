"""Time whole fits and held-out predictions on shared tree fixtures.

Run from the repository root. --extra adds the scikit-learn interfaces
of LightGBM and XGBoost to the histogram comparison.
"""

import argparse
import os
from pathlib import Path
import statistics
import subprocess
import tempfile
import time

import numpy as np
import sklearn
from sklearn import ensemble, tree
from sklearn.metrics import accuracy_score, r2_score


def build(kind, classification, library, jobs):
    suffix = "Classifier" if classification else "Regressor"
    if kind == "tree":
        return getattr(tree, "DecisionTree" + suffix)(max_depth=12, random_state=17)
    if kind == "forest":
        return getattr(ensemble, "RandomForest" + suffix)(
            n_estimators=100, max_depth=12, max_features=4 if classification else 6,
            n_jobs=jobs, random_state=17)
    if kind == "boost":
        return getattr(ensemble, "GradientBoosting" + suffix)(
            n_estimators=100, max_depth=3, learning_rate=0.1, random_state=17)
    if kind != "hist":
        raise ValueError(kind)
    if library == "sklearn":
        return getattr(ensemble, "HistGradientBoosting" + suffix)(
            max_iter=100, max_depth=3, learning_rate=0.1, min_samples_leaf=1,
            max_bins=255, early_stopping=False, random_state=17)
    args = dict(n_estimators=100, max_depth=3, learning_rate=0.1,
                n_jobs=jobs, random_state=17, max_bin=255)
    if library == "LightGBM":
        import lightgbm
        return getattr(lightgbm, "LGBM" + suffix)(
            **args, num_leaves=8, min_child_samples=1, verbosity=-1)
    if library == "XGBoost":
        import xgboost
        return getattr(xgboost, "XGB" + suffix)(**args, tree_method="hist")
    raise ValueError(library)


def compare(directory, extra):
    output = subprocess.check_output(
        ["go", "test", "./classic", "-run", "^TestEnsembleCompare$", "-v", "-count=1"],
        env={**os.environ, "ENSEMBLE_COMPARE_DIR": str(directory)}, text=True)
    x = np.loadtxt(directory / "x.csv", delimiter=",")
    labels = np.loadtxt(directory / "classes.csv", dtype=int)
    targets = np.loadtxt(directory / "targets.csv", delimiter=",")
    train, query = x[:4000], x[4000:]
    print(f"scikit-learn {sklearn.__version__}, NumPy {np.__version__}, median of five warm runs")
    if extra:
        import lightgbm
        import xgboost
        print(f"LightGBM {lightgbm.__version__}, XGBoost {xgboost.__version__}")
    print("case         reference  jobs    Go fit  ref fit   ratio  Go pred ref pred   ratio   Go quality ref quality")
    for line in output.splitlines():
        if not line.startswith("ENSEMBLE "):
            continue
        _, name, fit_ns, predict_ns = line.split()
        kind, task = name.split("-")
        classification = task == "cls"
        target = labels if classification else targets
        y, expected = target[:4000], target[4000:]
        go = np.loadtxt(directory / (name + ".csv"), delimiter=",")
        np.testing.assert_equal(go.shape, expected.shape)
        score = accuracy_score if classification else r2_score
        go_quality = score(expected, go)
        refs = [("sklearn", 1), ("sklearn", -1)] if kind == "forest" else [("sklearn", None)]
        if extra and kind == "hist":
            refs.extend((lib, jobs) for lib in ("LightGBM", "XGBoost") for jobs in (1, -1))
        for library, jobs in refs:
            fit, pred = [], []
            for rep in range(6):
                start = time.perf_counter_ns()
                model = build(kind, classification, library, jobs).fit(train, y)
                train_ns = time.perf_counter_ns() - start
                start = time.perf_counter_ns()
                result = model.predict(query)
                query_ns = time.perf_counter_ns() - start
                if rep:
                    fit.append(train_ns)
                    pred.append(query_ns)
                del model
            f, p = statistics.median(fit), statistics.median(pred)
            ref_quality = score(expected, result)
            print(f"{name:12} {library:10} {jobs or '-':>4} {int(fit_ns)/1e6:9.3f} {f/1e6:8.3f}"
                  f" {f/int(fit_ns):6.2f}x {int(predict_ns)/1e6:8.3f} {p/1e6:8.3f}"
                  f" {p/int(predict_ns):6.2f}x {go_quality:11.6f} {ref_quality:11.6f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extra", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        compare(Path(tmp), args.extra)
