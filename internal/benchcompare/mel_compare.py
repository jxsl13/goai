"""Compare CPU log-mel extraction on the same mono float32 inputs."""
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
from threadpoolctl import threadpool_limits
import torch
from transformers import WhisperFeatureExtractor


def compare(args, directory):
    env = dict(os.environ, GOAI_MEL_DIR=str(directory), GOMAXPROCS=str(args.workers))
    subprocess.run([args.binary, "-test.run=^TestExportMelWorkload$"],
                   env=env, stdout=subprocess.DEVNULL, check=True)
    raw = subprocess.check_output(
        [args.binary, "-test.run=^$", "-test.bench=^BenchmarkMelWorkload$",
         "-test.benchtime=150ms", f"-test.count={args.rounds}"], text=True, env=env)
    times = {}
    pattern = r"^BenchmarkMelWorkload/(\w+)(?:-\d+)?\s+\d+\s+([\d.]+) ns/op"
    for case, ns in re.findall(pattern, raw, re.M):
        times.setdefault(case, []).append(float(ns))

    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["case", "workers", "backend", "go_ns", "reference_ns", "max_error", "rms"])
    if not times or set(times) != {p.stem for p in directory.glob("*.out")}:
        raise ValueError("fixture and timing names differ")
    for case, samples in sorted(times.items()):
        if len(samples) != args.rounds:
            raise ValueError(f"missing samples for {case}")
        name, width = re.fullmatch(r"([a-z]+)(80|128)", case).groups()
        x = np.fromfile(directory / (name + ".in"), "<f4")[None, :]
        got = np.fromfile(directory / (case + ".out"), "<f4").reshape(int(width), -1)
        extractor = WhisperFeatureExtractor(feature_size=int(width))
        for backend, run in [("torch", extractor._torch_extract_fbank_features),
                             ("numpy", extractor._np_extract_fbank_features)]:
            reference = run(x, "cpu")[0]
            elapsed = []
            for _ in range(args.rounds):
                start = perf_counter_ns()
                result = run(x, "cpu")
                elapsed.append(perf_counter_ns() - start)
                del result
            np.testing.assert_equal(got.shape, reference.shape)
            if not np.isfinite(got).all() or not np.isfinite(reference).all():
                raise ValueError("nonfinite features")
            delta = got.astype(np.float64) - reference
            writer.writerow([case, args.workers, backend, median(samples), median(elapsed),
                             np.abs(delta).max(), np.sqrt(np.mean(delta**2))])
            # PyTorch forms the spectrum in single precision. The NumPy
            # path uses double precision for the transform, like GoAI.
            atol = 1e-5 if backend == "numpy" else 1e-4
            np.testing.assert_allclose(got, reference, rtol=0, atol=atol)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    torch.set_num_threads(args.workers)
    with tempfile.TemporaryDirectory() as tmp, threadpool_limits(limits=args.workers):
        compare(args, Path(tmp))
