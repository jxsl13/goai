"""Check bootstrap forest identity and measure accuracy at several feature budgets."""
import argparse
import csv
import filecmp
import os
from pathlib import Path
import re
from statistics import median
import subprocess
import sys
import tempfile
from time import perf_counter_ns

import numpy as np
from scipy.sparse import csc_matrix
from sklearn.ensemble import RandomForestClassifier
from threadpoolctl import threadpool_limits


def timings(log):
    samples = {}
    for line in log.read_text().splitlines():
        if line in ("before", "after"):
            phase = line
        match = re.match(r"BenchmarkForestCandidates/(\w+)/(\d+)(?:-\d+)?\s+\d+\s+([\d.]+) ns/op", line)
        if match:
            name, width, ns = match.groups()
            samples.setdefault((name, int(width), phase), []).append(float(ns))
    if not samples or any(len(s) != 3 for s in samples.values()):
        raise ValueError("expected three paired timing samples")
    return {key: median(s) for key, s in samples.items()}


def run(args, root):
    times = timings(args.log)
    for name, binary in (("before", args.base), ("after", args.binary)):
        folder = root / name
        folder.mkdir()
        env = dict(os.environ, GOMAXPROCS=str(args.workers), GOAI_FOREST_CANDIDATES=str(folder))
        subprocess.run([binary, "-test.run=^TestExportForestCandidates$"], check=True,
                       stdout=subprocess.DEVNULL, env=env)
    paths = sorted((root / "after").glob("*.bin"))
    if len(paths) != len(times)//2 * 5:
        raise ValueError("unexpected number of exports")
    for path in paths:
        if not filecmp.cmp(root / "before" / path.name, path, shallow=False):
            raise ValueError(f"changed forest or labels on {path.stem}")
    subprocess.run([args.binary, "-test.run=^TestExportCSRForest$"], check=True,
                   stdout=subprocess.DEVNULL,
                   env=dict(os.environ, GOMAXPROCS=str(args.workers), GOAI_FOREST_SPARSE=str(root)))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["case", "workers", "features", "seed", "go_nodes", "go_accuracy",
                     "sklearn_accuracy", "before_ns", "after_ns", "sklearn_ns"])
    for fixture in sorted(root.glob("*.bin")):
        name = fixture.stem
        with fixture.open("rb") as f:
            n, d, q, depth, code, _, trees, _, _ = map(int, np.fromfile(f, "<i8", 9))
            train = csc_matrix(np.fromfile(f, "<f8", n*d).reshape(n, d).astype(np.float32))
            query = np.fromfile(f, "<f8", q*d).reshape(q, d)
            y = np.fromfile(f, "<i8", n)
            target = np.fromfile(f, "<i8", q)
        for path in sorted((root / "after").glob(f"{name}-*.bin")):
            features, seed = map(int, path.stem.split("-")[1:])
            with path.open("rb") as f:
                count, _ = np.fromfile(f, "<i8", 2)
                pred = np.fromfile(f, "<i8", q)
                if len(f.read()) != trees*8 + count*16:
                    raise ValueError("unexpected forest length")
            row = [name, args.workers, features, seed, count, np.mean(pred == target)]
            if args.verify_only:
                writer.writerow([*row, "", "", "", ""])
                continue
            elapsed = []
            for _ in range(4 if seed == 17 else 1):
                start = perf_counter_ns()
                model = RandomForestClassifier(n_estimators=trees, max_depth=depth,
                                               criterion=["gini", "entropy"][code],
                                               max_features=features, random_state=seed,
                                               n_jobs=args.workers).fit(train, y)
                elapsed.append(perf_counter_ns() - start)
            acc = np.mean(model.predict(query) == target)
            if seed == 17:
                writer.writerow([*row, acc, times[name, features, "before"],
                                 times[name, features, "after"], median(elapsed[1:])])
            else:
                writer.writerow([*row, acc, "", "", ""])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base")
    parser.add_argument("binary")
    parser.add_argument("log", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp, threadpool_limits(limits=args.workers):
        run(args, Path(tmp))
