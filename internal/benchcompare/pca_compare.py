"""Compare GoAI PCA with scikit-learn full and automatic solvers."""

import os
from pathlib import Path
import statistics
import subprocess
import tempfile
import time

import numpy as np
import sklearn
from sklearn.decomposition import PCA


def compare(directory):
    output = subprocess.check_output(
        ["go", "test", "./classic", "-run", "^TestPCACompare$", "-v", "-count=1"],
        env={**os.environ, "PCA_COMPARE_DIR": str(directory)},
        text=True,
    )
    print(f"scikit-learn {sklearn.__version__}, NumPy {np.__version__}, median of nine warm fits")
    print("case              solver           GoAI ms  sklearn ms   ratio   max rel var err   min |cos|")
    for line in output.splitlines():
        if not line.startswith("PCA_MEDIAN "):
            continue
        _, name, k, go_ns = line.split()
        k, go_ns = int(k), int(go_ns)
        prefix = directory / name
        x = np.loadtxt(prefix.with_suffix(".x"), delimiter=",")
        means = np.loadtxt(prefix.with_suffix(".mean"), delimiter=",")
        variances = np.loadtxt(prefix.with_suffix(".var"), delimiter=",")
        vectors = np.loadtxt(prefix.with_suffix(".v"), delimiter=",", ndmin=2)
        np.testing.assert_allclose(vectors @ vectors.T, np.eye(k), rtol=0, atol=1e-9)
        for solver in ("full", "auto"):
            times = []
            for rep in range(10):
                start = time.perf_counter_ns()
                model = PCA(n_components=k, svd_solver=solver, random_state=0).fit(x)
                elapsed = time.perf_counter_ns() - start
                if rep:
                    times.append(elapsed)
            ns = statistics.median(times)
            np.testing.assert_allclose(means, model.mean_, rtol=1e-10, atol=1e-10)
            cos = np.abs(np.sum(vectors * model.components_, axis=1))
            var_err = np.abs(variances / model.explained_variance_ - 1)
            if solver == "full":
                np.testing.assert_allclose(variances, model.explained_variance_, rtol=1e-9, atol=1e-12)
                np.testing.assert_allclose(cos, 1, atol=1e-9, rtol=0)
            print(f"{name:16} {model._fit_svd_solver:16} {go_ns/1e6:7.3f} {ns/1e6:10.3f}"
                  f" {ns/go_ns:7.2f}x {np.max(var_err):16.3g} {np.min(cos):11.8f}")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        compare(Path(tmp))
