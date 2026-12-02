#!/usr/bin/env python3
"""Compare RBF SVC fits using the Go scorecard's 4000 x 20 dataset.

Build the current binary with go test -c -o /tmp/classic.test ./classic, then
run this script with /tmp/classic.test. Supply --baseline for a second Go
binary built from the revision under comparison. GOMAXPROCS controls Go's
worker count. scikit-learn's binary libsvm fit is single-threaded.
"""
import argparse
import os
import re
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import sklearn
from sklearn.svm import SVC


def go_fit(binary, fits):
    output = subprocess.check_output(
        [binary, "-test.run=^$", "-test.bench=^BenchmarkSVCFit$/^n4000_rbf$",
         f"-test.benchtime={fits}x", "-test.count=1", "-test.benchmem"],
        text=True,
    )
    match = re.search(
        rf"^BenchmarkSVCFit/n4000_rbf(?:-\d+)?\s+{fits}\s+([\d.]+) ns/op\b",
        output, re.MULTILINE,
    )
    if match is None:
        raise ValueError(f"missing SVC fit timing in {output!r}")
    return float(match[1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    binary = args.binary.resolve(strict=True)
    with tempfile.TemporaryDirectory() as directory:
        subprocess.run(
            [binary, "-test.run=^TestPerfCompareVsSklearn$"],
            env={**os.environ, "PERF_CSV_DIR": directory}, check=True,
            stdout=subprocess.DEVNULL,
        )
        x = np.loadtxt(Path(directory) / "perf_X.csv", delimiter=",")
        y = np.loadtxt(Path(directory) / "perf_y.csv") != 0
    assert x.shape == (4000, 20) and y.shape == (4000,)

    fits = 40
    def sklearn_fit():
        start = time.perf_counter_ns()
        for _ in range(fits):
            SVC(kernel="rbf").fit(x, y)
        return (time.perf_counter_ns() - start) / fits

    arms = [("GoAI", lambda: go_fit(binary, fits)), ("scikit-learn", sklearn_fit)]
    if args.baseline:
        baseline = args.baseline.resolve(strict=True)
        arms.append(("baseline", lambda: go_fit(baseline, fits)))
    print("scikit-learn", sklearn.__version__, "NumPy", np.__version__,
          "GOMAXPROCS", os.environ.get("GOMAXPROCS", "default"), flush=True)
    samples = {name: [] for name, _ in arms}
    for _, run in arms:
        run()
    # Six rotations balance each arm across the timing order for 2 or 3 arms.
    for batch in range(6):
        for name, run in arms:
            ns = run()
            samples[name].append(ns)
            print(f"batch {batch + 1} {name} {ns:.0f} ns/fit", flush=True)
        arms = arms[1:] + arms[:1]
    for name, values in samples.items():
        print(f"median {name} {statistics.median(values):.0f} ns/fit")


if __name__ == "__main__":
    main()
