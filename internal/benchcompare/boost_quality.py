"""Measure fit time, probability prediction, accuracy and log loss at fixed tree counts."""
import argparse
import csv
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
import tempfile
from time import perf_counter_ns

import numpy as np
from sklearn.datasets import load_breast_cancer, load_digits
from sklearn.metrics import accuracy_score, log_loss
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

from ensemble_compare import build


def fixtures():
    cases = []
    for name, load in (("cancer", load_breast_cancer), ("digits", load_digits)):
        x, y = load(return_X_y=True)
        if name == "digits":
            y = y % 2
        train, test = train_test_split(np.arange(len(y)), test_size=0.25,
                                       stratify=y, random_state=17)
        order = np.concatenate((train, test))
        cases.append(dict(Name=name, X=x[order].astype(np.float32).tolist(),
                          Y=y[order].tolist(), Train=len(train)))
    return cases


def reference(kind, library, jobs, rounds, x, y, query):
    fit, predict = [], []
    iterations = "max_iter" if library == "sklearn" and kind == "hist" else "n_estimators"
    for rep in range(6):
        start = perf_counter_ns()
        model = build(kind, True, library, jobs).set_params(**{iterations: rounds})
        model.fit(x, y)
        ft = perf_counter_ns() - start
        start = perf_counter_ns()
        prob = model.predict_proba(query)[:, 1]
        pt = perf_counter_ns() - start
        if rep:
            fit.append(ft)
            predict.append(pt)
    return median(fit), median(predict), prob


def compare(args, directory):
    (directory / "cases.json").write_text(json.dumps(fixtures()))
    env = dict(os.environ, GOAI_BOOST_DIR=str(directory), GOMAXPROCS=str(args.workers))
    subprocess.run([args.binary, "-test.run=^TestBoostQuality$"], env=env,
                   stdout=subprocess.DEVNULL, check=True)
    data = json.loads((directory / "shared.json").read_text())
    reports = json.loads((directory / "go.json").read_text())
    index = {(r["Case"], r["Kind"], r["Rounds"], r["Leaves"]): r for r in reports}
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["case", "kind", "rounds", "library", "workers", "fit_ns",
                     "proba_ns", "accuracy", "log_loss"])
    for case in data:
        name, n = case["Name"], case["Train"]
        x, y = np.asarray(case["X"]), np.asarray(case["Y"])
        for kind in ("boost", "hist"):
            models = ["GoAI-mean", "GoAI-newton", "sklearn"]
            if args.extra and kind == "hist":
                models.extend(["LightGBM", "XGBoost"])
            for rounds in (30, 100):
                for library in models:
                    if library.startswith("GoAI-"):
                        r = index[name, kind, rounds, library.split("-")[1]]
                        fit, predict, prob = r["FitNS"], r["PredictNS"], np.asarray(r["Prob"])
                    else:
                        jobs = None if library == "sklearn" else args.workers
                        fit, predict, prob = reference(kind, library, jobs, rounds,
                                                       x[:n], y[:n], x[n:])
                    if prob.shape != y[n:].shape or not np.all((prob >= 0) & (prob <= 1)):
                        raise ValueError(f"{name} {library} invalid probabilities")
                    writer.writerow([name, kind, rounds, library, args.workers, fit, predict,
                                     accuracy_score(y[n:], prob >= .5), log_loss(y[n:], prob.astype(np.float64))])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--extra", action="store_true", help="include LightGBM and XGBoost")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp, threadpool_limits(limits=args.workers):
        compare(args, Path(tmp))
