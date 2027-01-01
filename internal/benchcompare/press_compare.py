"""Check leave-one-out predictions and time full QR and ridge controls."""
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
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from threadpoolctl import threadpool_limits


def timed(call, rounds):
    result = call()
    samples = []
    for _ in range(rounds):
        start = perf_counter_ns()
        result = call()
        samples.append(perf_counter_ns() - start)
    return result, median(samples)


def qr_predictions(x, y):
    centered = x - x.mean(axis=0)
    centered -= centered.mean(axis=0)
    target = y - y.mean()
    target -= target.mean()
    q, _ = np.linalg.qr(centered, mode="reduced")
    leverage = np.einsum("ij,ij->i", q, q) + 1 / len(y)
    return y - (target - q @ (q.T @ target)) / (1 - leverage)


def export(binary, directory, workers):
    env = dict(os.environ, GOAI_PRESS_DIR=str(directory), GOMAXPROCS=str(workers))
    subprocess.run([binary, "-test.run=^TestExportPRESS$"], env=env,
                   stdout=subprocess.DEVNULL, check=True)


def compare(args, directory):
    base = directory / "base"
    base.mkdir()
    export(args.previous, base, args.workers)
    export(args.current, directory, args.workers)
    paths = sorted(directory.glob("*.bin"))
    if not paths or {p.name for p in paths} != {p.name for p in base.glob("*.bin")}:
        raise ValueError("incomplete exports")
    samples = {}
    if not args.check_only:
        raw = subprocess.check_output(
            [args.current, "-test.run=^$", "-test.bench=^BenchmarkPRESS$",
             "-test.benchtime=100ms", f"-test.count={args.rounds}"], text=True,
            env=dict(os.environ, GOMAXPROCS=str(args.workers)))
        for name, ns in re.findall(r"^BenchmarkPRESS/(\w+)(?:-\d+)?\s+\d+\s+([\d.]+) ns/op", raw, re.M):
            samples.setdefault(name, []).append(float(ns))

    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["case", "n", "d", "workers", "max_previous_error", "go_ns",
                     "numpy_qr_ns", "max_qr_error", "ridge_ns", "refit_ns", "max_refit_error"])
    for path in paths:
        n, d = map(int, np.fromfile(path, "<i8", 2))
        old = np.fromfile(base / path.name, "<f8", offset=16)
        data = np.fromfile(path, "<f8", offset=16)
        np.testing.assert_array_equal(old[:-n], data[:-n])
        x, y, pred = data[:n*d].reshape(n, d), data[n*d:-n], data[-n:]
        if not np.isfinite(pred).all():
            raise ValueError(f"nonfinite predictions in {path.stem}")
        np.testing.assert_allclose(pred, old[-n:], atol=1e-9, rtol=0)
        row = [path.stem, n, d, args.workers, np.max(np.abs(pred-old[-n:]))]
        if args.check_only:
            writer.writerow(row + [""] * 6)
            continue
        if len(samples[path.stem]) != args.rounds:
            raise ValueError(f"missing samples for {path.stem}")
        qr, qr_ns = timed(lambda: qr_predictions(x, y), args.rounds)
        np.testing.assert_allclose(pred, qr, atol=1e-9, rtol=1e-10)
        _, ridge_ns = timed(lambda: RidgeCV(alphas=[1e-9], store_cv_results=True).fit(x, y),
                            args.rounds)
        refit_ns = refit_error = ""
        if path.stem in ("tiny", "small", "medium", "tall", "wide"):
            refit, refit_ns = timed(lambda: cross_val_predict(
                LinearRegression(), x, y, cv=LeaveOneOut(), n_jobs=args.workers), 3)
            refit_error = np.max(np.abs(pred-refit))
            np.testing.assert_allclose(pred, refit, atol=1e-9, rtol=0)
        writer.writerow(row + [median(samples[path.stem]), qr_ns, np.max(np.abs(qr-pred)),
                               ridge_ns, refit_ns, refit_error])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous")
    parser.add_argument("current")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp, threadpool_limits(limits=args.workers):
        compare(args, Path(tmp))
