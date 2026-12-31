"""One-row prediction latency. Run from the repo root with NumPy and scikit-learn.

scikit-learn fits every model. Trees, forests, boosted trees and linear
coefficients are handed to GoAI, so both libraries evaluate identical models.
Naive Bayes, nearest neighbors and the RBF SVC are deterministic and are fitted
by each library on the same rows. All predictions are compared.
"""

import json
import os
from pathlib import Path
import statistics
import subprocess
import tempfile
import time

import numpy as np
import sklearn
from sklearn.ensemble import (
    GradientBoostingClassifier, GradientBoostingRegressor,
    RandomForestClassifier, RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

ROWS, QUERIES, WIDTH, GAMMA = 4096, 512, 20, 0.05


def export(tree, classifier=False):
    t = tree.tree_
    out = {
        "Left": t.children_left.tolist(), "Right": t.children_right.tolist(),
        "Feature": t.feature.tolist(), "Threshold": t.threshold.tolist(),
        "Value": t.value[:, 0, 0].tolist(),
    }
    if classifier:
        out["Class"] = t.value[:, 0, :].argmax(axis=1).tolist()
    return out


def per_call(predict, queries, passes):
    """Median over whole passes, each row passed in a separate call."""
    rows = [queries[i:i + 1] for i in range(len(queries))]
    for q in rows[:32]:
        predict(q)
    times = []
    for _ in range(passes):
        start = time.perf_counter_ns()
        for q in rows:
            predict(q)
        times.append((time.perf_counter_ns() - start) / len(rows))
    return statistics.median(times)


def main():
    rng = np.random.default_rng(20261231)
    y = np.arange(ROWS + QUERIES) % 2
    x = rng.normal(size=(len(y), WIDTH)) + y[:, None] * 0.5
    # scikit-learn trees compare float32 inputs. Use values both types hold exactly.
    x = x.astype(np.float32).astype(np.float64)
    target = 2 * x[:, 0] + x[:, 1] * x[:, 2] + 0.1 * rng.normal(size=len(y))
    x, queries = x[:ROWS], x[ROWS:].copy()
    y, target = y[:ROWS], target[:ROWS]

    ols = LinearRegression().fit(x, target)
    logit = LogisticRegression().fit(x, y)
    tree = DecisionTreeClassifier(random_state=1).fit(x, y)
    tree_reg = DecisionTreeRegressor(random_state=1).fit(x, target)
    forest = RandomForestClassifier(100, random_state=1).fit(x, y)
    forest_reg = RandomForestRegressor(100, max_features=WIDTH // 3, random_state=1).fit(x, target)
    boost = GradientBoostingClassifier(random_state=1).fit(x, y)
    boost_reg = GradientBoostingRegressor(random_state=1).fit(x, target)
    prior = y.mean()
    svc = SVC(gamma=GAMMA, tol=1e-6).fit(x, y)
    models = {
        "OLS": ols.predict,
        "Logistic-proba": logit.predict_proba,
        "GaussianNB": GaussianNB().fit(x, y).predict,
        "KNN-5": KNeighborsClassifier(5).fit(x, y).predict,
        "SVC-rbf": svc.decision_function,
        "Tree": tree.predict,
        "Tree-reg": tree_reg.predict,
        "Forest-100": forest.predict,
        "Forest-reg-100": forest_reg.predict,
        "Boosting-proba": boost.predict_proba,
        "Boosting-reg": boost_reg.predict,
    }
    with tempfile.TemporaryDirectory() as tmp:
        payload = {
            "X": x.tolist(), "Queries": queries.tolist(), "Labels": y.tolist(),
            "Signs": (2.0 * y - 1).tolist(), "Gamma": GAMMA,
            "Coef": ols.coef_.tolist(), "Intercept": float(ols.intercept_),
            "LogitCoef": logit.coef_[0].tolist(), "LogitIntercept": float(logit.intercept_[0]),
            "Tree": export(tree, True), "TreeReg": export(tree_reg),
            "Forest": [export(t, True) for t in forest.estimators_],
            "ForestReg": [export(t) for t in forest_reg.estimators_],
            "Boosted": [export(t) for t in boost.estimators_[:, 0]],
            "BoostedReg": [export(t) for t in boost_reg.estimators_[:, 0]],
            "BoostedInit": float(np.log(prior / (1 - prior))),
            "BoostedReg0": float(target.mean()),
            "LearningRate": boost.learning_rate,
        }
        Path(tmp, "models.json").write_text(json.dumps(payload))
        binary = os.environ.get("ONLINE_COMPARE_BINARY")
        command = [binary] if binary else ["go", "test", "./classic"]
        prefix = "-test." if binary else "-"
        command += [f"{prefix}run=^TestOnlineCompare$", f"{prefix}v", f"{prefix}count=1"]
        output = subprocess.check_output(
            command, env={**os.environ, "ONLINE_COMPARE_DIR": tmp}, text=True,
            cwd="classic" if binary else None,
        )
        results = json.loads(Path(tmp, "results.json").read_text())

    print(f"scikit-learn {sklearn.__version__}, NumPy {np.__version__}, {ROWS} training rows, {WIDTH} features")
    print("one row per call: ns, tuned = assume_finite and skip_parameter_validation")
    print(f"{'model':15} {'GoAI':>9} {'sklearn':>11} {'tuned':>11} {'ratio':>8} {'tuned/Go':>9} | "
          f"{'batch Go':>9} {'batch sk':>9} {'ratio':>6}")
    for line in output.splitlines():
        if not line.startswith("ONLINE "):
            continue
        _, name, go, go_batch = line.split()
        go, go_batch, predict = float(go), float(go_batch), models[name]
        want = predict(queries)
        if want.ndim == 2:
            want = want[:, 1]
        got = np.asarray(results[name])
        if name in ("GaussianNB", "KNN-5", "Tree", "Forest-100"):
            np.testing.assert_array_equal(got, want, err_msg=name)
        else:
            # Each SVC solver stops at a 1e-6 KKT gap. Other models are identical.
            tol = 1e-4 if name == "SVC-rbf" else 1e-10
            np.testing.assert_allclose(got, want, rtol=tol, atol=tol, err_msg=name)
        passes = 3 if name.startswith("Forest") else 11
        default = per_call(predict, queries, passes)
        with sklearn.config_context(assume_finite=True, skip_parameter_validation=True):
            tuned = per_call(predict, queries, passes)
        batches = []
        for _ in range(21):
            start = time.perf_counter_ns()
            predict(queries)
            batches.append((time.perf_counter_ns() - start) / len(queries))
        batch = statistics.median(batches)
        print(f"{name:15} {go:9.1f} {default:11.0f} {tuned:11.0f} {default/go:7.0f}x {tuned/go:8.0f}x | "
              f"{go_batch:9.1f} {batch:9.1f} {batch/go_batch:5.1f}x")

    # Not a public prediction path: call each tree's Cython walk directly,
    # skipping validation, joblib dispatch and probability averaging.
    for name, model in (("Forest-100", forest), ("Forest-reg-100", forest_reg)):
        walks = [t.tree_.predict for t in model.estimators_]
        direct = per_call(lambda q: sum(walk(q) for walk in walks), queries.astype(np.float32), 5)
        print(f"{name:15} direct Cython trees {direct:9.0f} ns per row")


if __name__ == "__main__":
    main()
