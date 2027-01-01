"""Time standalone CART prediction using the same splits and leaves."""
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
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, _tree


def load_tree(stream, width, classes):
    """Only prediction fields matter. Go exports original relative child offsets."""
    count = int(np.fromfile(stream, "<i8", 1)[0])
    records = np.fromfile(stream, [("value", "<f8"), ("left", "<u4"),
                                   ("feature", "<u4")], count)
    nodes = np.zeros(count, dtype=_tree.NODE_DTYPE)
    values = np.zeros((count, 1, max(1, classes)))
    depth = np.zeros(count, dtype=int)
    for i, (value, offset, feature) in enumerate(records):
        if offset:
            left = i + int(offset)
            nodes[i]["left_child"] = left
            nodes[i]["right_child"] = left + 1
            nodes[i]["feature"] = feature
            nodes[i]["threshold"] = value
            depth[left:left+2] = depth[i] + 1
        else:
            nodes[i]["left_child"] = nodes[i]["right_child"] = _tree.TREE_LEAF
            nodes[i]["feature"] = _tree.TREE_UNDEFINED
            if classes:
                values[i, 0, int(value)] = 1
            else:
                values[i, 0, 0] = value
    model = DecisionTreeClassifier() if classes else DecisionTreeRegressor()
    model.n_features_in_ = width
    model.n_outputs_ = 1
    if classes:
        model.n_classes_ = classes
        model.classes_ = np.arange(classes)
    model.tree_ = _tree.Tree(width, np.array([max(1, classes)], dtype=np.intp), 1)
    model.tree_.__setstate__(dict(max_depth=int(depth.max()), node_count=count,
                                 nodes=nodes, values=values))
    return model


def timed_predict(model, x, expected):
    np.testing.assert_array_equal(model.predict(x), expected)
    samples = []
    for _ in range(21):
        start = perf_counter_ns()
        actual = model.predict(x)
        samples.append(perf_counter_ns() - start)
        np.testing.assert_array_equal(actual, expected)
    return median(samples)


def compare(args, directory):
    env = dict(os.environ, GOAI_CART_BATCH=str(directory), GOMAXPROCS=str(args.workers))
    subprocess.run([args.binary, "-test.run=^TestExportTreeBatch$"], env=env,
                   stdout=subprocess.DEVNULL, check=True)
    raw = subprocess.check_output(
        [args.binary, "-test.run=^$", "-test.bench=^BenchmarkTreeBatch$",
         "-test.benchtime=100ms", "-test.count=3"], env=env, text=True)
    samples = {}
    pattern = r"^BenchmarkTreeBatch/(\w+)/(\w+)(?:-\d+)?\s+\d+\s+([\d.]+) ns/op"
    for name, kind, ns in re.findall(pattern, raw, re.M):
        samples.setdefault((name, kind), []).append(float(ns))

    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["case", "kind", "rows", "depth", "nodes", "workers", "go_ns", "sklearn_ns"])
    paths = sorted(directory.glob("*.bin"))
    if not paths or len(samples) != 2 * len(paths):
        raise ValueError("incomplete exports")
    for path in paths:
        with path.open("rb") as f:
            n, d, classes = map(int, np.fromfile(f, "<i8", 3))
            x = np.fromfile(f, "<f8", n*d).reshape(n, d).astype(np.float32)
            clf = load_tree(f, d, classes)
            reg = load_tree(f, d, 0)
            for kind, model, dtype in (("cls", clf, "<i8"), ("reg", reg, "<f8")):
                times = samples[path.stem, kind]
                if len(times) != 3:
                    raise ValueError("incomplete timings")
                ns = timed_predict(model, x, np.fromfile(f, dtype, n))
                writer.writerow([path.stem, kind, n, model.tree_.max_depth,
                                 model.tree_.node_count, args.workers, median(times), ns])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary")
    parser.add_argument("--workers", type=int, default=1)
    with tempfile.TemporaryDirectory() as tmp:
        compare(parser.parse_args(), Path(tmp))
