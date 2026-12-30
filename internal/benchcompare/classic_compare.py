"""Run from the repo root with NumPy and scikit-learn installed."""

from functools import partial
import os
from pathlib import Path
import statistics
import subprocess
import tempfile
import time

import numpy as np
import sklearn
from sklearn.cluster import DBSCAN, KMeans
from sklearn.linear_model import LinearRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import KNeighborsClassifier


def compare(directory):
    output = subprocess.check_output(
        ["go", "test", "./classic", "-run", "^TestClassicCompare$", "-v", "-count=1"],
        env={**os.environ, "CLASSIC_COMPARE_DIR": str(directory)},
        text=True,
    )

    def read(name):
        return np.loadtxt(directory / name, delimiter=",")

    def integers(name):
        return np.fromstring((directory / name).read_text(), dtype=int, sep=" ")

    features = read("features.csv")
    queries = read("queries.csv")
    target = integers("target.csv")
    regression_target = target.astype(float)
    print(f"scikit-learn {sklearn.__version__}, median of 9 timed runs after warmup")
    print("case              GoAI ms   sklearn ms   sklearn/GoAI")
    for line in output.splitlines():
        if not line.startswith("FIT_MEDIAN "):
            continue
        _, name, eps, go_ns = line.split()
        radius = float(eps)
        if radius:
            x = np.loadtxt(directory / (name + ".csv"), delimiter=",", ndmin=2)
            fit = lambda: DBSCAN(eps=radius).fit(x)
        elif name == "KNN-fit-query":
            fit = lambda: KNeighborsClassifier(n_neighbors=5).fit(features, target).predict(queries)
        elif name == "GaussianNB":
            fit = lambda: GaussianNB().fit(features, target)
        elif name == "OLS":
            fit = lambda: LinearRegression().fit(features, regression_target)
        elif name == "KMeans":
            fit = lambda: KMeans(
                n_clusters=8, init=features[:8], n_init=1, tol=0, algorithm="lloyd"
            ).fit(features)
        elif name.startswith("GMM-"):
            key, action = name.rsplit("-", 1)
            cov = key.split("-")[1]
            mixture = GaussianMixture(n_components=8, covariance_type=cov)
            mixture.weights_ = read(key + ".weights")
            mixture.means_ = read(key + ".means")
            mixture.n_features_in_ = mixture.means_.shape[1]
            matrices = read(key + ".cov")
            if cov == "diag":
                mixture.covariances_ = matrices
                mixture.precisions_cholesky_ = 1 / np.sqrt(matrices)
            else:
                matrices = matrices.reshape(8, mixture.n_features_in_, -1)
                mixture.covariances_ = matrices
                factors = np.linalg.cholesky(matrices)
                mixture.precisions_cholesky_ = np.linalg.inv(factors).transpose(0, 2, 1)
            method = {"score": mixture.score_samples, "proba": mixture.predict_proba,
                      "label": mixture.predict}[action]
            fit = partial(method, queries)
        else:
            raise ValueError(name)
        times = []
        for rep in range(10):
            start = time.perf_counter_ns()
            model = fit()
            elapsed = time.perf_counter_ns() - start
            if rep:
                times.append(elapsed)
            if rep == 9:
                break
            del model

        def check(actual, file):
            np.testing.assert_allclose(actual, read(file), rtol=1e-8, atol=1e-10)

        if radius:
            np.testing.assert_array_equal(model.labels_, integers(name + ".labels"))
            np.testing.assert_array_equal(model.core_sample_indices_, integers(name + ".core"))
            name = "DBSCAN/" + name
        elif name == "KNN-fit-query":
            np.testing.assert_array_equal(model, integers("predicted.csv"))
        elif name == "GaussianNB":
            check(model.theta_, "means.csv")
            check(model.var_, "variance.csv")
        elif name == "OLS":
            check(np.r_[model.coef_, model.intercept_], "beta.csv")
        elif name.startswith("GMM-"):
            if name.endswith("-label"):
                np.testing.assert_array_equal(model, integers(name))
            else:
                check(model, name)
        else:
            check(model.cluster_centers_, "centers.csv")
            np.testing.assert_array_equal(model.labels_, integers("clusters.csv"))
        sk = statistics.median(times)
        go = int(go_ns)
        print(f"{name:16} {go/1e6:8.3f} {sk/1e6:12.3f} {sk/go:12.2f}x")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        compare(Path(tmp))
