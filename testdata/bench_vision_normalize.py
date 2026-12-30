"""Measure NCHW normalization with a fresh contiguous output on identical views."""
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


def compare(binary, workers, rounds, directory):
    env = dict(os.environ, GOAI_VISION_COMPARE_DIR=str(directory), GOMAXPROCS=str(workers))
    subprocess.run([binary, "-test.run=^TestExportVision(Preprocess|Normalize)$"],
                   env=env, check=True, stdout=subprocess.DEVNULL)
    output = subprocess.check_output(
        [binary, "-test.run=^$", "-test.bench=^BenchmarkVisionNormalize$",
         "-test.benchtime=120ms", f"-test.count={rounds}"], text=True, env=env)
    times = {}
    pattern = r"^BenchmarkVisionNormalize/(f32|f64)/(\w+)(?:-\d+)?\s+\d+\s+([\d.]+) ns/op"
    for kind, view, ns in re.findall(pattern, output, re.M):
        times.setdefault((kind, view), []).append(float(ns))

    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["dtype", "view", "workers", "go_ns", "numpy_ns"])
    source = np.fromfile(directory / "rgba.f32", "<f4").reshape(1, 3, 720, 1280)
    for kind, dtype in [("f32", "<f4"), ("f64", "<f8")]:
        x = source.astype(dtype, copy=False)
        mean = np.array([.485, .456, .406], dtype=dtype).reshape(1, 3, 1, 1)
        std = np.array([.229, .224, .225], dtype=dtype).reshape(1, 3, 1, 1)
        for name, view in [("full", x), ("crop", x[:, :, 40:680, 80:1200]),
                           ("transpose", x.swapaxes(2, 3))]:
            expected = np.fromfile(directory / f"{kind}-{name}.bin", dtype).reshape(view.shape)
            samples = []
            for _ in range(rounds + 1):
                start = perf_counter_ns()
                result = np.subtract(view, mean, order="C")
                np.divide(result, std, out=result)
                samples.append(perf_counter_ns() - start)
                np.testing.assert_array_equal(result, expected)
                del result
            go = times[kind, name]
            if len(go) != rounds:
                raise ValueError(f"missing samples for {kind} {name}")
            writer.writerow([kind, name, workers, median(go), median(samples[1:])])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        compare(args.binary, args.workers, args.rounds, Path(tmp))
