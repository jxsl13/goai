"""Measure wide PCA fits and validate positive and null components."""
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
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits


def measure(x, k, solver, rounds):
    samples = []
    for _ in range(rounds + 1):
        start = perf_counter_ns()
        model = PCA(n_components=k, svd_solver=solver, random_state=0).fit(x)
        samples.append(perf_counter_ns() - start)
    return model, median(samples[1:])


def compare(args, directory):
    env = dict(os.environ, GOAI_PCA_WIDE_DIR=str(directory), GOMAXPROCS=str(args.workers))
    subprocess.run([args.binary, "-test.run=^TestExportPCAWide$"],
                   env=env, stdout=subprocess.DEVNULL, check=True)
    raw = subprocess.check_output(
        [args.binary, "-test.run=^$", "-test.bench=^BenchmarkPCAWide$",
         "-test.benchtime=140ms", f"-test.count={args.rounds}"], text=True, env=env)
    times = {}
    pattern = r"^BenchmarkPCAWide/(\w+)/n\d+_d\d+_k\d+(?:-\d+)?\s+\d+\s+([\d.]+) ns/op"
    for case, ns in re.findall(pattern, raw, re.M):
        times.setdefault(case, []).append(float(ns))

    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["case", "n", "d", "k", "workers", "go_ns", "full_ns", "auto_ns",
                     "auto_solver", "full_var_err", "auto_var_err", "residual", "orthogonality"])
    for path in sorted(directory.glob("*.x")):
        name = path.stem
        samples = times[name]
        if len(samples) != args.rounds:
            raise ValueError(f"missing samples for {name}")
        x = np.loadtxt(path, delimiter=",")
        means = np.loadtxt(path.with_suffix(".mean"), delimiter=",")
        values = np.loadtxt(path.with_suffix(".var"), delimiter=",")
        v = np.loadtxt(path.with_suffix(".v"), delimiter=",", ndmin=2)
        n, d = x.shape
        k = len(values)
        centered = x - means
        cv = ((v @ centered.T) @ centered) / (n - 1)
        residual = np.linalg.norm(cv - v * values[:, None]) / np.linalg.norm(values)
        ortho = np.linalg.norm(v @ v.T - np.eye(k))
        if not (residual < 1e-9 and ortho < 1e-9):
            raise ValueError(f"{name} residual {residual} orthogonality {ortho}")
        # sklearn limits k to min(n, d). Only time equivalent requests.
        full, ft = measure(x, min(k, n), "full", args.rounds)
        np.testing.assert_allclose(means, full.mean_, rtol=1e-10, atol=1e-10)
        expected = np.pad(full.explained_variance_, (0, max(0, k - n)))
        np.testing.assert_allclose(values, expected, rtol=1e-9, atol=1e-10)
        positive = expected[:n] > expected[0] * 1e-10
        cos = np.sum(v[:n][positive] * full.components_[positive], axis=1)
        np.testing.assert_allclose(np.abs(cos), 1, atol=1e-9, rtol=0)
        err = np.linalg.norm(values - expected) / np.linalg.norm(expected)
        at = solver = auto_err = ""
        if k <= n:
            auto, at = measure(x, k, "auto", args.rounds)
            solver = auto._fit_svd_solver
            auto_err = np.linalg.norm(values - auto.explained_variance_) / np.linalg.norm(values)
        else:
            ft = ""
        writer.writerow([name, n, d, k, args.workers, median(samples), ft, at, solver,
                         err, auto_err, residual, ortho])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp, threadpool_limits(limits=args.workers):
        compare(args, Path(tmp))
