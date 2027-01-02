"""Compare one-search classification on identical exported k-NN inputs."""
import argparse
import csv
from pathlib import Path
from statistics import median
import sys
from time import perf_counter_ns

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from threadpoolctl import threadpool_limits


def measure(run, rounds):
    result = run()
    elapsed = []
    for _ in range(rounds):
        start = perf_counter_ns()
        value = run()
        elapsed.append(perf_counter_ns() - start)
        del value
    return result, median(elapsed)


def compare(args):
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["case", "workers", "queries", "unique", "sklearn_combined_ns",
                     "sklearn_known_groups_ns", "sklearn_labels_ns", "sklearn_reg_ns"])
    for path in sorted(args.directory.glob("*.bin")):
        with path.open("rb") as f:
            n, d, k, q, metric, classes, sparse = map(int, np.fromfile(f, "<i8", 7))
            x = np.fromfile(f, "<f8", n*d).reshape(n, d)
            query = np.fromfile(f, "<f8", q*d).reshape(q, d)
            probs = np.fromfile(f, "<f8", q*classes).reshape(q, classes)
            y = np.fromfile(f, "<i8", n)
            labels = np.fromfile(f, "<i8", q)
            targets = np.fromfile(f, "<f8", q)
        # Give the reference an additional best-case comparison with
        # grouping and compression done outside the timed section.
        unique, index = np.unique(query, axis=0, return_inverse=True)
        count = len(unique)
        if sparse:
            x, query, unique = map(csr_matrix, (x, query, unique))
        opts = dict(n_neighbors=k, n_jobs=args.workers,
                    metric=("euclidean", "manhattan")[metric])
        model = KNeighborsClassifier(**opts).fit(x, y)
        reg = KNeighborsRegressor(**opts).fit(x, y)

        def combined():
            p = model.predict_proba(query)
            return p, model.classes_[p.argmax(axis=1)]

        def grouped():
            p = model.predict_proba(unique)
            return p[index], model.classes_[p.argmax(axis=1)][index]

        (p, predicted), joint = measure(combined, args.rounds)
        np.testing.assert_array_equal(predicted, labels, err_msg=path.stem)
        np.testing.assert_allclose(p, probs, rtol=1e-14, atol=0)
        known = ""
        if count < q:
            (p, predicted), known = measure(grouped, args.rounds)
            np.testing.assert_array_equal(predicted, labels)
            np.testing.assert_allclose(p, probs, rtol=1e-14, atol=0)
        predicted, label_time = measure(lambda: model.predict(query), args.rounds)
        np.testing.assert_array_equal(predicted, labels)
        values, reg_time = measure(lambda: reg.predict(query), args.rounds)
        np.testing.assert_allclose(values, targets, rtol=1e-14, atol=0)
        writer.writerow([path.stem, args.workers, q, count, joint, known, label_time, reg_time])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    with threadpool_limits(limits=args.workers):
        compare(args)
