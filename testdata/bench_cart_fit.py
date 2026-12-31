"""Measure fresh CART fits with matched inputs, worker budgets and held-out predictions."""

import argparse
import csv
import hashlib
import itertools
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import time

import numpy as np
from sklearn.datasets import (
    load_breast_cancer, load_diabetes, load_digits, load_wine, make_classification,
)
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from threadpoolctl import threadpool_limits


def fixtures(directory, binary):
    subprocess.run(
        [binary, "-test.run=^TestExportCARTFixture$"],
        env={**os.environ, "GOAI_CART_EXPORT_DIR": str(directory)}, check=True,
        stdout=subprocess.DEVNULL,
    )
    x = np.loadtxt(directory / "x.csv", delimiter=",")
    y = np.loadtxt(directory / "y.csv", dtype=int)
    yield "historical", "gini", x[:4000], x[4000:], y[:4000], y[4000:]

    def split(name, criterion, data, size=0.25):
        x, y = data
        parts = train_test_split(x, y, test_size=size, random_state=42,
                                 stratify=None if criterion == "mse" else y)
        return name, criterion, *parts

    for name, load in (("digits", load_digits), ("wine", load_wine),
                       ("breast-cancer", load_breast_cancer)):
        yield split(name, "gini", load(return_X_y=True))
    yield split("digits-entropy", "entropy", load_digits(return_X_y=True))
    yield split("diabetes", "mse", load_diabetes(return_X_y=True))
    rng = np.random.default_rng(7053)
    x = rng.normal(size=(5000, 20))
    labels = np.arange(len(x)) % 32
    x[np.arange(len(x)), labels % 20] += 2
    x = x.astype(np.float32).astype(np.float64)
    yield split("many-entropy", "entropy", (x, labels), size=0.2)
    quantized = np.clip(np.rint(x), -3, 4)
    yield split("quantized", "gini", (quantized, labels), size=0.2)
    yield split("quantized-entropy", "entropy", (quantized, labels), size=0.2)
    target = x[:, 0] + 0.75*x[:, 1] + x[:, 2]*x[:, 3] + 0.1*rng.normal(size=len(x))
    yield split("continuous-mse", "mse", (x, target), size=0.2)
    yield split("quantized-mse", "mse", (quantized, target), size=0.2)
    for name, n, d, sep in (("separated", 5000, 20, 4), ("overlap", 5000, 20, 0.6),
                             ("wide", 10240, 64, 0.6), ("narrow", 4096, 4, 0.6)):
        data = make_classification(n_samples=n, n_features=d, n_informative=min(d, 10),
                                   n_redundant=0, n_classes=3, class_sep=sep, random_state=42)
        yield split(name, "gini", data, size=0.2)


def go_fit(binary, path, mode, workers, repeats):
    env = {**os.environ, "GOMAXPROCS": str(workers), "GOAI_CART_FIXTURE": str(path),
           "GOAI_CART_CRITERION": mode, "GOAI_CART_REPEATS": str(repeats)}
    stdout = subprocess.check_output(
        [binary, "-test.v", "-test.run=^TestCARTFitComparison$"], env=env, text=True,
    )
    record, = (json.loads(s.removeprefix("CART_FIT ")) for s in stdout.splitlines()
               if s.startswith("CART_FIT "))
    return record["Timings"], record["Tree"], np.asarray(record["Predictions"], dtype="<f8")


def sklearn_fit(x, y, test, mode, repeats):
    estimator = DecisionTreeRegressor if mode == "mse" else DecisionTreeClassifier
    criterion = "squared_error" if mode == "mse" else mode
    timings = []
    for _ in range(repeats + 1):
        start = time.perf_counter_ns()
        model = estimator(max_depth=12, criterion=criterion, random_state=42)
        model.fit(x, y)
        timings.append(time.perf_counter_ns() - start)
    return timings[1:], "", np.asarray(model.predict(test), dtype="<f8")


def compare(args, directory):
    orders = list(itertools.permutations(("previous", "current", "sklearn")))
    with args.output.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("case", "criterion", "train", "held_out", "features", "workers", "round",
                         "engine", "sample", "ns", "quality", "predictions_sha256", "tree_sha256",
                         "fixture_sha256"))
        for case, mode, x, test, y, held in fixtures(directory, args.current):
            path = directory / "fixture.bin"
            with path.open("wb") as f:
                f.write(struct.pack("<III", len(x), len(test), x.shape[1]))
                np.vstack((x, test)).astype("<f8").tofile(f)
                np.concatenate((y, held)).astype("<f8").tofile(f)
            with path.open("rb") as f:
                fixture_hash = hashlib.file_digest(f, "sha256").hexdigest()
            expected = {}
            for workers in args.workers:
                with threadpool_limits(limits=workers):
                    for campaign in range(args.rounds):
                        for engine in orders[campaign % len(orders)]:
                            if engine == "sklearn":
                                timings, tree, pred = sklearn_fit(x, y, test, mode, args.repeats)
                            else:
                                timings, tree, pred = go_fit(getattr(args, engine), path, mode,
                                                             workers, args.repeats)
                            if (len(timings) != args.repeats or min(timings) <= 0
                                    or pred.shape != held.shape or not np.isfinite(pred).all()):
                                raise ValueError(f"incomplete {engine} result on {case}")
                            digest = hashlib.sha256(pred.tobytes()).hexdigest()
                            key = "sklearn" if engine == "sklearn" else "go"
                            if expected.setdefault(key, (tree, digest)) != (tree, digest):
                                raise ValueError(f"{engine} fitted tree or predictions changed on {case}")
                            quality = (np.sqrt(np.mean((pred - held) ** 2)) if mode == "mse"
                                       else np.mean(pred == held))
                            for sample, ns in enumerate(timings, 1):
                                writer.writerow((case, mode, len(x), len(test), x.shape[1], workers,
                                                 campaign + 1, engine, sample, ns, quality, digest,
                                                 tree, fixture_hash))
                stream.flush()
            print(f"{case} passed", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--current", required=True, type=Path)
    parser.add_argument("--previous", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", required=True, type=int, nargs="+")
    parser.add_argument("--rounds", default=6, type=int)
    parser.add_argument("--repeats", default=5, type=int)
    args = parser.parse_args()
    args.current, args.previous = args.current.resolve(strict=True), args.previous.resolve(strict=True)
    if min(*args.workers, args.rounds, args.repeats) < 1:
        parser.error("workers, rounds and repeats must be positive")
    with tempfile.TemporaryDirectory() as tmp:
        compare(args, Path(tmp))
