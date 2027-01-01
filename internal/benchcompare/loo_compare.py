"""Compare leave-one-out predictions with scikit-learn.

Run from the repository root. scikit-learn refits the model for every row. The
ridge rows are its own shortcut, a closed form that needs a positive penalty.
"""

import json
import os
import platform
import statistics
import subprocess
import tempfile
import time

import numpy as np
import sklearn
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.naive_bayes import GaussianNB

SIZES = ((256, 8), (1024, 20), (4096, 20), (1024, 100))


def median_ms(call, repeats):
    call()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        result = call()
        times.append((time.perf_counter() - start) * 1e3)
    return statistics.median(times), result


def main():
    print(f"python {platform.python_version()} scikit-learn {sklearn.__version__} numpy {np.__version__}", flush=True)
    jobs = int(os.environ.get("LOO_JOBS", "1"))
    cases = []
    for n, d in SIZES:
        rng = np.random.default_rng(n + d)
        x = rng.normal(size=(n, d))
        y = x @ rng.normal(size=d) + 2 * rng.normal(size=n)
        labels = (y > 0).astype(int)
        case = {"X": x.tolist(), "Y": y.tolist(), "Labels": labels.tolist()}
        for name, key, model, target in (
            ("linear", "Linear", LinearRegression(), y),
            ("nb", "NB", GaussianNB(), labels),
        ):
            ms, out = median_ms(lambda: cross_val_predict(model, x, target, cv=LeaveOneOut(), n_jobs=jobs), 3)
            case[key] = out.tolist()
            print(f"sklearn-jobs{jobs} {name} {n}x{d} {ms:.5f} ms", flush=True)
        ms, _ = median_ms(lambda: RidgeCV(alphas=[1e-9], store_cv_results=True).fit(x, y), 25)
        print(f"sklearn-ridge linear {n}x{d} {ms:.5f} ms", flush=True)
        cases.append(case)
    with tempfile.NamedTemporaryFile("w", suffix=".json") as data:
        json.dump(cases, data)
        data.flush()
        for workers in ("1", str(os.cpu_count())):
            print(f"GOMAXPROCS={workers}", flush=True)
            subprocess.run(
                ["go", "test", "./classic", "-count=1", "-run", "^TestLeaveOneOutCompare$", "-v"],
                env={**os.environ, "GOAI_LOO_DATA": data.name, "GOMAXPROCS": workers},
                check=True,
            )


if __name__ == "__main__":
    main()
