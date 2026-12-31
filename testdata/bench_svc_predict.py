"""Compare GoAI SVC label and score latency with sklearn on held-out data.

Run with a compiled classic test binary. To check for changes to model
parameters and decisions, build --previous with svc_prediction_compare_test.go
copied into a checkout of the preceding revision.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import statistics
import subprocess
import tempfile
import time

import numpy as np
import sklearn
from bench_svc_working_sets import arrays, fit_sklearn, make_fixtures


def fixtures(binary, directory):
    cases = make_fixtures(binary, directory, extended_linear=True, small_rbf=True)
    rng = np.random.default_rng(1284)
    for n in (4096, 8192):
        x = rng.normal(size=(n + 2048, 8))
        y = np.where(x[:, 0] + .5*x[:, 1] + rng.normal(size=len(x)) > 0, 1., -1.)
        cases.append(dict(Name=f"noisy-{n}-linear", Kernel="linear", C=.025,
                          Gamma=.125, X=x[:n].tolist(), Y=y[:n].tolist(),
                          Query=x[n:].tolist(), QueryY=y[n:].tolist()))
    # Exercise partial query panels and widths above the original 128-feature limit.
    rng = np.random.default_rng(931)
    for n, d, q in [(512, 128, 257), (320, 257, 129), (224, 784, 97), (128, 1025, 65)]:
        x = rng.normal(size=(n + q, d))
        y = np.where(x[:, 0] + x[:, 1] + rng.normal(size=len(x)) > 0, 1., -1.)
        cases.append(dict(Name=f"wide-{d}-rbf", Kernel="rbf", C=1.0,
                          Gamma=1.0/d, X=x[:n].tolist(), Y=y[:n].tolist(),
                          Query=x[n:].tolist(), QueryY=y[n:].tolist()))
    return cases


def go_run(binary, path, dest):
    dest.mkdir()
    output = subprocess.check_output(
        [binary, "-test.run=^TestSVCPredictionReport$", "-test.v"],
        env={**os.environ, "GOAI_SVC_CASES": str(path),
             "GOAI_SVC_PREDICTIONS": str(dest)}, text=True)
    records = {}
    for line in output.splitlines():
        if line.startswith("SVC_RESULT "):
            _, name, *numbers = line.split()
            records[name] = tuple(map(int, numbers))
    return records


def timed(run):
    times = []
    batch = 1
    for rep in range(6):
        start = time.perf_counter_ns()
        for _ in range(batch):
            value = run()
        elapsed = time.perf_counter_ns() - start
        if rep:
            times.append(elapsed // batch)
        else:
            batch = min(4096, max(1, 2_000_000 // max(1, elapsed)))
    return value, statistics.median(times)


def reference(c):
    x, y, q, yq = arrays(c)
    model = fit_sklearn(c, x, y)
    if model.fit_status_ != 0:
        raise ValueError(f"{c['Name']} failed to converge")
    labels, predict = timed(lambda: model.predict(q))
    scores, decision = timed(lambda: model.decision_function(q))
    primal = ""
    if c["Kernel"] == "linear":
        # Include the matrix-vector product, bias and label mapping.
        w, b = model.coef_[0].copy(), model.intercept_[0]
        lo, hi = model.classes_
        direct, primal = timed(lambda: np.where(q @ w + b >= 0, hi, lo))
        np.testing.assert_array_equal(direct, labels)
    return labels, scores, yq, len(model.support_), predict, decision, primal


def compare(args, directory):
    cases = fixtures(args.current, directory)
    path = directory / "cases.json"
    path.write_text(json.dumps(cases, allow_nan=False))
    args.output.mkdir(parents=True, exist_ok=True)
    if args.save_cases:
        args.save_cases.write_bytes(path.read_bytes())
    print(f"Go workers {os.environ.get('GOMAXPROCS', 'default')}, "
          f"scikit-learn {sklearn.__version__}, NumPy {np.__version__}")
    engines = {"go": args.current, "sklearn": None}
    if args.previous:
        engines["previous"] = args.previous
    with (args.output / "predictions.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["round", "case", "n", "d", "queries", "go_sv", "sk_sv",
                         "steps", "go_predict_ns", "go_score_ns", "old_predict_ns",
                         "old_score_ns", "sk_predict_ns", "sk_score_ns", "numpy_linear_ns",
                         "go_accuracy", "sk_accuracy", "disagreements", "max_score_delta"])
        order = list(engines)
        for rep in range(args.rounds):
            result = {}
            for arm in order:
                if arm == "sklearn":
                    result[arm] = {c["Name"]: reference(c) for c in cases}
                else:
                    result[arm] = go_run(engines[arm], path, directory / f"{rep}-{arm}")
            for c in cases:
                name = c["Name"]
                sv, steps, predict, decision = result["go"][name]
                raw = (directory / f"{rep}-go" / (name + ".json")).read_bytes()
                if rep and raw != (directory / "0-go" / (name + ".json")).read_bytes():
                    raise ValueError(f"nondeterministic Go results for {name}")
                old_p = old_s = ""
                if args.previous:
                    prev = (directory / f"{rep}-previous" / (name + ".json")).read_bytes()
                    old_sv, old_steps, old_p, old_s = result["previous"][name]
                    if prev != raw or (sv, steps) != (old_sv, old_steps):
                        raise ValueError(f"model, labels, scores or iteration count changed for {name}")
                go = json.loads(raw)
                labels, scores, expected, sk_sv, sk_p, sk_s, primal = result["sklearn"][name]
                go_labels, go_scores = np.asarray(go["Labels"]), np.asarray(go["Scores"])
                np.testing.assert_equal(go_scores.shape, scores.shape)
                np.testing.assert_equal(go_labels.shape, labels.shape)
                writer.writerow([rep+1, name, len(c["X"]), len(c["X"][0]), len(expected),
                                 sv, sk_sv, steps, predict, decision, old_p, old_s,
                                 sk_p, sk_s, primal, np.mean(go_labels == expected),
                                 np.mean(labels == expected), np.sum(go_labels != labels),
                                 np.max(np.abs(go_scores-scores))])
            stream.flush()
            print(f"Finished round {rep+1} ({len(cases)} fixtures)", flush=True)
            order = order[1:] + order[:1]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--current", type=lambda p: Path(p).resolve(), required=True)
    parser.add_argument("--previous", type=lambda p: Path(p).resolve())
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--save-cases", type=Path, help="optionally export cases for Go benchmarks")
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    with tempfile.TemporaryDirectory() as tmp:
        compare(args, Path(tmp))
