"""Measure prediction on preconverted sparse queries for fitted boosters."""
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
from scipy.sparse import csr_matrix
from sklearn.metrics import accuracy_score, r2_score
from threadpoolctl import threadpool_limits

from gbm_sparse_compare import build


def expand(rows, width):
    a = csr_matrix(rows.astype(np.float32))
    if width == a.shape[1]:
        return a
    stride = (width - 1) // (a.shape[1] - 1)
    return csr_matrix((a.data, a.indices * stride, a.indptr), shape=(len(rows), width))


def measure(path, suite, writer):
    with path.open("rb") as f:
        n, d, q, depth, rounds = map(int, np.fromfile(f, "<i8", 5))
        fraction = float(np.fromfile(f, "<f8", 1)[0])
        x = np.fromfile(f, "<f8", n*d).reshape(n, d)
        query = np.fromfile(f, "<f8", q*d).reshape(q, d)
        labels = [(np.fromfile(f, t, n), np.fromfile(f, t, q)) for t in ("<f8", "<i8")]
        outputs = np.fromfile(f, "<f8", 2*q).reshape(2, q)
    widths = [] if suite == "deep" else [d]
    if path.stem == "wide" and suite != "hist":
        widths += [2049, 16384]
    for width in widths:
        train, test = expand(x, width), expand(query, width)
        for cls, (y, target) in enumerate(labels):
            score = accuracy_score if cls else r2_score
            pred = outputs[cls]
            stats = [suite if width == d else "width", path.stem, width, depth,
                     "cls" if cls else "reg", score(target, pred >= .5 if cls else pred)]
            for lib in ("sklearn_csc", "lightgbm_csr"):
                model = build(lib, bool(cls), depth, rounds, fraction, 1)
                model.fit(train.tocsc() if lib == "sklearn_csc" else train, y)
                predict = model.predict_proba if cls else model.predict
                predict(test)
                samples = []
                for _ in range(11):
                    start = perf_counter_ns()
                    result = predict(test)
                    samples.append(perf_counter_ns()-start)
                if cls:
                    result = result[:, 1]
                if not np.isfinite(result).all():
                    raise ValueError(f"{lib} returned nonfinite predictions")
                stats.extend([median(samples), score(target, result >= .5 if cls else result)])
            writer.writerow(stats)


def run(binary, root):
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["suite", "case", "width", "depth", "operation", "go_quality",
                     "sklearn_ns", "sklearn_quality", "lightgbm_ns", "lightgbm_quality"])
    for suite, name in (("exact", "CSRBoost"), ("hist", "CSRHistogram"),
                        ("deep", "BoostQueryDeep")):
        folder = root / suite
        folder.mkdir()
        env = dict(os.environ, GOAI_BOOST_SPARSE=str(folder), GOMAXPROCS="1")
        subprocess.run([binary, f"-test.run=^TestExport{name}$"], env=env,
                       stdout=subprocess.DEVNULL, check=True)
        paths = sorted(folder.glob("*.bin"))
        if not paths:
            raise ValueError(f"missing exports for {name}")
        for path in paths:
            measure(path, suite, writer)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp, threadpool_limits(limits=1):
        run(args.binary, Path(tmp))
